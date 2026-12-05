"""Intel XPU backend: hardware-free registration/codegen checks and on-device numerics."""

import pytest
import torch

import tilelang
import tilelang.testing
from tilelang.backend import create_backend_context
from tilelang.xpu import language as T
from tvm.target import Target


def _vadd(N=1024, block=256, dtype=T.float32):
    @T.prim_func
    def main(A: T.Tensor((N,), dtype), B: T.Tensor((N,), dtype), C: T.Tensor((N,), dtype)):
        with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
            for i in T.Parallel(block):
                C[bx * block + i] = A[bx * block + i] + B[bx * block + i]

    return main


def _softmax(M=64, N=1024, BM=4, threads=256):
    @T.prim_func
    def main(A: T.Tensor((M, N), T.float16), B: T.Tensor((M, N), T.float16)):
        with T.Kernel(T.ceildiv(M, BM), threads=threads) as bx:
            F = T.alloc_fragment((BM, N), T.float32)
            mx = T.alloc_fragment((BM,), T.float32)
            sm = T.alloc_fragment((BM,), T.float32)
            T.copy(A[bx * BM, 0], F)
            T.reduce_max(F, mx, dim=1)
            for i, j in T.Parallel(BM, N):
                F[i, j] = T.exp(F[i, j] - mx[i])
            T.reduce_sum(F, sm, dim=1)
            for i, j in T.Parallel(BM, N):
                F[i, j] = F[i, j] / sm[i]
            T.copy(F, B[bx * BM, 0])

    return main


def _gemm(M, N, K, BM, BN, BK, dtype, stages=2, threads=128):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared((BM, BK), dtype)
            Bs = T.alloc_shared((BK, BN), dtype)
            Cl = T.alloc_fragment((BM, BN), T.float32)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
                T.copy(A[by * BM, k * BK], As)
                T.copy(B[k * BK, bx * BN], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by * BM, bx * BN])

    return main


# ---------------------------------------------------------------------------
# Hardware-free
# ---------------------------------------------------------------------------


def test_xpu_target_kind():
    target = Target({"kind": "xpu", "arch": "bmg"})
    assert target.kind.name == "xpu"
    assert target.get_target_device_type() == 14  # kDLOneAPI
    assert int(target.attrs["thread_warp_size"]) == 16
    assert "gpu" in target.keys


def test_xpu_target_arch_limits():
    generic = Target("xpu")
    assert int(generic.attrs["max_shared_memory_per_block"]) == 64 * 1024
    assert int(generic.attrs["max_num_threads"]) == 1024
    bmg = Target({"kind": "xpu", "arch": "bmg"})
    assert int(bmg.attrs["max_shared_memory_per_block"]) == 128 * 1024
    assert int(bmg.attrs["max_threads_per_block"]) == 1024
    # Explicit values win over the per-arch table.
    small = Target({"kind": "xpu", "arch": "bmg", "max_shared_memory_per_block": 32768, "max_threads_per_block": 512})
    assert int(small.attrs["max_shared_memory_per_block"]) == 32768
    assert int(small.attrs["max_num_threads"]) == 512
    # Export round-trips.
    assert Target(bmg.export()).export() == bmg.export()


def test_xpu_context_resolution():
    context = create_backend_context(Target({"kind": "xpu", "arch": "bmg"}))
    assert context.module.name == "xpu"
    assert context.execution_backend.name == "tvm_ffi"


def test_xpu_dialect_exports():
    assert T.__tilelang_dialect__ == "xpu"
    assert hasattr(T, "Kernel") and hasattr(T, "copy") and hasattr(T, "gemm")


def _lower_source(func):
    target = Target({"kind": "xpu", "arch": "bmg"})
    with target:
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def test_xpu_source_codegen():
    src = _lower_source(_softmax())
    assert "TL_XPU_KERNEL(16) void main_kernel(" in src
    assert "#include <tl_templates/xpu/common.h>" in src
    assert "tl::AllReduce<tl::MaxOp" in src
    assert "__tl_item.get_group(2)" in src and "__tl_item.get_local_id(2)" in src
    # Math lowers to the SPIR-V built-in wrappers, never C library names.
    assert "tl::exp(" in src and "expf(" not in src


def test_xpu_shared_memory_codegen():
    src = _lower_source(_gemm(128, 128, 64, 64, 64, 32, T.float16))
    assert "group_local_memory_for_overwrite<tl::slm_word<" in src
    assert "sycl::group_barrier(__tl_item.get_group());" in src


# ---------------------------------------------------------------------------
# On device
# ---------------------------------------------------------------------------


@tilelang.testing.requires_xpu
def test_xpu_vector_add():
    N = 1 << 20
    kernel = tilelang.compile(_vadd(N), target="xpu", out_idx=[2])
    a = torch.randn(N, device="xpu")
    b = torch.randn(N, device="xpu")
    torch.testing.assert_close(kernel(a, b), a + b)


@tilelang.testing.requires_xpu
def test_xpu_softmax():
    kernel = tilelang.compile(_softmax(256, 1024), target="xpu", out_idx=[1])
    a = torch.randn(256, 1024, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), torch.softmax(a.float(), 1).half(), atol=1e-3, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16), (T.float32, torch.float32)])
def test_xpu_gemm_fma(dtype, tdtype):
    M, N, K = 256, 256, 128
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, dtype), target="xpu", out_idx=[2])
    a = torch.randn(M, K, device="xpu", dtype=tdtype)
    b = torch.randn(K, N, device="xpu", dtype=tdtype)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
def test_xpu_uses_current_stream_and_device():
    N = 1 << 16
    kernel = tilelang.compile(_vadd(N), target="xpu", out_idx=[2])
    stream = torch.xpu.Stream()
    with torch.xpu.stream(stream):
        a = torch.randn(N, device="xpu") * 2
        b = torch.randn(N, device="xpu")
        c = kernel(a, b) * 2
    stream.synchronize()
    torch.testing.assert_close(c, (a + b) * 2)
    if torch.xpu.device_count() > 1:
        a1 = torch.randn(N, device="xpu:1")
        c1 = kernel(a1, a1)
        assert c1.device == a1.device
        torch.testing.assert_close(c1, a1 * 2)


@tilelang.testing.requires_xpu
def test_xpu_output_only_kernel_allocates_on_xpu():
    N = 4096

    @T.prim_func
    def main(B: T.Tensor((N,), T.float32)):
        with T.Kernel(T.ceildiv(N, 256), threads=256) as bx:
            for i in T.Parallel(256):
                B[bx * 256 + i] = 2.0

    kernel = tilelang.compile(main, target="xpu", out_idx=[0])
    out = kernel()
    assert out.device.type == "xpu"
    torch.testing.assert_close(out, torch.full((N,), 2.0, device="xpu"))


if __name__ == "__main__":
    tilelang.testing.main()
