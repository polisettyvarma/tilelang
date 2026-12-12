"""Intel XPU backend: hardware-free registration/codegen checks and on-device numerics."""

import ctypes
import os
import re
import struct
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch

import tilelang
import tilelang.testing
from tilelang import tvm as tvm
from tilelang.backend import create_backend_context
from tilelang.xpu import language as T
from tvm import tirx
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


def _gemm(
    M,
    N,
    K,
    BM,
    BN,
    BK,
    dtype,
    stages=2,
    threads=128,
    trans_A=False,
    trans_B=False,
    a_regs=False,
    b_regs=False,
    accum=T.float32,
    staged_out=False,
    policy=T.GemmWarpPolicy.Square,
):
    """C = A @ B; ``a_regs``/``b_regs`` keep that operand in registers instead of shared memory,
    ``staged_out`` stores C through a shared buffer."""
    a_shape, a_tile = ((K, M), (BK, BM)) if trans_A else ((M, K), (BM, BK))
    b_shape, b_tile = ((N, K), (BN, BK)) if trans_B else ((K, N), (BK, BN))

    @T.prim_func
    def main(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor((M, N), accum)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_fragment(a_tile, dtype) if a_regs else T.alloc_shared(a_tile, dtype)
            Bs = T.alloc_fragment(b_tile, dtype) if b_regs else T.alloc_shared(b_tile, dtype)
            Cl = T.alloc_fragment((BM, BN), accum)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
                if trans_A:
                    T.copy(A[k * BK, by * BM], As)
                else:
                    T.copy(A[by * BM, k * BK], As)
                if trans_B:
                    T.copy(B[bx * BN, k * BK], Bs)
                else:
                    T.copy(B[k * BK, bx * BN], Bs)
                T.gemm(As, Bs, Cl, transpose_A=trans_A, transpose_B=trans_B, policy=policy)
            if staged_out:
                Cs = T.alloc_shared((BM, BN), accum)
                T.copy(Cl, Cs)
                T.copy(Cs, C[by * BM, bx * BN])
            else:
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


# Global operands are on by default; tests of the shared-memory path turn
# them off.
SHARED_OPERANDS = {"tl.xpu_gemm_global_operands": False}

# Kernels without GEMMs get 32-lane sub-groups by default; tests of the
# 16-lane form turn that off.
KEEP_16_LANES = {"tl.xpu_auto_sub_group_size": False}


def _lower_source(func, pass_configs=None):
    target = Target({"kind": "xpu", "arch": "bmg"})
    with target, tvm.transform.PassContext(config=pass_configs or {}):
        return tilelang.lower(func, target=target, enable_device_compile=False).kernel_source


def test_xpu_source_codegen():
    src = _lower_source(_softmax())
    # No GEMM: compiled with 32-lane sub-groups (tl.xpu_auto_sub_group_size).
    assert "TL_XPU_KERNEL(32) void main_kernel(" in src
    assert "#include <tl_templates/xpu/common.h>" in src
    assert "#include <tl_templates/xpu/debug.h>" in src
    assert "tl::AllReduce<tl::MaxOp" in src
    assert "__tl_item.get_group(2)" in src and "__tl_item.get_local_id(2)" in src
    # Math lowers to the SPIR-V built-in wrappers, never C library names.
    assert "tl::exp(" in src and "expf(" not in src


@pytest.mark.parametrize(
    "dtype,accum,intrin",
    [
        (T.float16, T.float32, "tl::dpas_m8n16k16("),
        (T.bfloat16, T.float32, "tl::dpas_m8n16k16("),
        (T.float16, T.float16, "tl::dpas_m8n16k16("),
        (T.bfloat16, T.bfloat16, "tl::dpas_m8n16k16("),
        (T.int8, T.int32, "tl::dpas_m8n16k32("),
        (T.float32, T.float32, None),
        (T.float64, T.float64, None),
    ],
)
def test_xpu_gemm_instruction_selection(dtype, accum, intrin):
    # fp16/bf16/int8 go to the XMX engines; fp32 and fp64 stay on FMA.
    src = _lower_source(_gemm(128, 128, 64, 64, 64, 32, dtype, accum=accum))
    assert ("tl::dpas_m8n16k" in src) == (intrin is not None)
    if intrin is not None:
        assert intrin in src


def test_xpu_zebin_spill_size():
    from tilelang.contrib import ocloc

    def elf(sections):
        # Minimal little-endian ELF64 image: header, section data, then the
        # section header table with a string table as the last section.
        names = b"\0" + b"".join(n + b"\0" for n, _ in sections) + b".shstrtab\0"
        body, offsets, name_offsets, pos, cursor = b"", [], [], 64, 1
        for n, d in sections:
            offsets.append(pos + len(body))
            name_offsets.append(cursor)
            body += d
            cursor += len(n) + 1
        str_off = pos + len(body)
        body += names
        shoff = pos + len(body)
        shdrs = b"\0" * 64
        for (_, d), off, noff in zip(sections, offsets, name_offsets):
            shdrs += struct.pack("<IIQQQQIIQQ", noff, 1, 0, 0, off, len(d), 0, 0, 1, 0)
        shdrs += struct.pack("<IIQQQQIIQQ", cursor, 3, 0, 0, str_off, len(names), 0, 0, 1, 0)
        header = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
        header += struct.pack("<HHIQQQIHHHHHH", 1, 0xCD, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(sections) + 2, len(sections) + 1)
        return header + body + shdrs

    info = b"kernels:\n  - name: a\n    execution_env:\n      spill_size: 96\n  - name: b\n    execution_env:\n      spill_size: 5312\n"
    assert ocloc.zebin_spill_size(elf([(b".text.a", b"\0" * 16), (b".ze_info", info)])) == 5312
    assert ocloc.zebin_spill_size(elf([(b".ze_info", b"kernels:\n  - name: a\n")])) == 0
    assert ocloc.zebin_spill_size(b"\x03\x02\x23\x07 not an ELF") == 0


@pytest.mark.parametrize(
    "grf_mode, threads, spills, builds",
    [
        ("auto", 256, False, [["auto"]]),
        # Any spill rebuilds with 256 registers (a small spill miscompiled attention).
        ("auto", 256, True, [["auto"], ["256"]]),
        # 1024 work-items do not fit 256 registers: IGC's choice would not launch.
        ("auto", 1024, True, [[]]),
        ("auto", -1, True, [[]]),
        ("128", 256, True, [[]]),
        ("256", 512, False, [["256"]]),
    ],
)
def test_xpu_grf_mode_policy(monkeypatch, grf_mode, threads, spills, builds):
    from tilelang.contrib import ocloc

    flags = {ocloc.AUTO_GRF_FLAG: "auto", ocloc.LARGE_GRF_FLAG: "256"}
    seen = []

    def fake_compile(spirv, device, options=(), verbose=False):
        seen.append([flags.get(o, o) for o in options])
        return b"zebin"

    monkeypatch.setattr(ocloc, "compile_spirv_to_zebin", fake_compile)
    monkeypatch.setattr(ocloc, "zebin_spill_size", lambda zebin: 192 if spills else 0)
    ocloc.build_native(b"spirv", "bmg", threads, grf_mode=grf_mode)
    assert seen == builds


def test_xpu_grf_mode_rejects_large_work_groups():
    from tilelang.contrib import ocloc

    with pytest.raises(ValueError, match="up to 512 work-items"):
        ocloc.build_native(b"spirv", "bmg", 1024, grf_mode="256")
    with pytest.raises(ValueError, match="must be one of"):
        ocloc.build_native(b"spirv", "bmg", 256, grf_mode="192")


@pytest.mark.parametrize(
    "flags, expected",
    [
        ([], []),
        (["-g"], ["-g"]),
        (["-gline-tables-only"], ["-g"]),
        (["-O0"], ["-cl-opt-disable"]),
        (["-g", "-O0"], ["-g", "-cl-opt-disable"]),
        # The last -O flag wins, as in icpx.
        (["-O0", "-O2"], []),
        (["-O2", "-O0"], ["-cl-opt-disable"]),
        (["-ffast-math"], []),
    ],
)
def test_xpu_igc_debug_options(flags, expected):
    from tilelang.contrib import icpx

    assert icpx.igc_debug_options(flags) == expected


def test_xpu_spirv_build_options_carry_debug_flags():
    # The SPIR-V path (no arch) is built by the driver when the module loads,
    # so a debug build's IGC options travel with the module.
    options = tilelang.xpu.backend.tilelang_callback_xpu_spirv_build_options
    assert options({"tl.device_compile_flags": ["-g -O0"], "tl.enable_fast_math": True}) == "-g -cl-opt-disable"
    assert options({"tl.enable_fast_math": True}) == ""


@tilelang.testing.requires_xpu
def test_xpu_debug_build_keeps_source_and_debug_info(monkeypatch, tmp_path):
    # -g -O0 reach ocloc as -g -cl-opt-disable, so the native binary keeps its
    # DWARF line table, and xpu.kernels_output_dir keeps the SYCL source and
    # SPIR-V that the debug information refers to.
    from tilelang.contrib import ocloc

    builds = []
    build = ocloc.compile_spirv_to_zebin

    def spy(spv, dev, options=()):
        zebin = build(spv, dev, options)
        builds.append((list(options), ocloc._elf_section(zebin, b".debug_line") is not None))
        return zebin

    monkeypatch.setattr(ocloc, "compile_spirv_to_zebin", spy)
    cache_was_enabled = tilelang.is_cache_enabled()
    tilelang.disable_cache()  # a cached kernel would skip the build
    try:
        kernel = tilelang.compile(
            _vadd(1024),
            target="xpu",
            out_idx=[2],
            compile_flags=["-g", "-O0"],
            pass_configs={"xpu.kernels_output_dir": str(tmp_path)},
        )
    finally:
        if cache_was_enabled:
            tilelang.enable_cache()
    assert builds
    for options, has_line_table in builds:
        assert "-g" in options and "-cl-opt-disable" in options, options
        assert has_line_table
    sources = sorted(tmp_path.glob("tilelang_xpu_kernel_*.cpp"))
    assert len(sources) == 1
    assert sources[0].with_suffix(".spv").is_file()
    assert sources[0].read_text() == kernel.get_kernel_source()
    a = torch.randn(1024, device="xpu")
    b = torch.randn(1024, device="xpu")
    torch.testing.assert_close(kernel(a, b), a + b)


def test_xpu_shared_memory_codegen():
    src = _lower_source(_gemm(128, 128, 64, 64, 64, 32, T.float16), SHARED_OPERANDS)
    assert "group_local_memory_for_overwrite<tl::slm_word<" in src
    # The kernel reads A and B and only writes C, so its barriers need not
    # order global memory: they fence shared local memory alone.
    assert "__tl_item.barrier(sycl::access::fence_space::local_space);" in src
    assert "sycl::group_barrier(__tl_item.get_group());" not in src


def _bool_bitwise_not():
    @T.prim_func
    def main(A: T.Tensor((2,), "bool"), B: T.Tensor((2,), "int32")):
        with T.Kernel(1, threads=1):
            for i in T.serial(2):
                B[i] = T.Cast("int32", ~A[i])

    return main


def test_xpu_bool_bitwise_not_codegen():
    """~ on a bool is a logical not: C++ would promote the bool to int and
    give -1/-2."""
    assert "~" not in _lower_source(_bool_bitwise_not()).split("B[i] =")[1].splitlines()[0]


@tilelang.testing.requires_xpu
def test_xpu_bool_bitwise_not():
    kernel = tilelang.compile(_bool_bitwise_not(), out_idx=[1], target="xpu")
    a = torch.tensor([False, True], device="xpu")
    torch.testing.assert_close(kernel(a), (~a).to(torch.int32))


def test_xpu_barrier_fences_global_memory_read_back():
    # Threads hand data to each other through a global tensor across
    # T.sync_threads(): that barrier must order global memory too.
    N = 128

    @T.prim_func
    def main(X: T.Tensor((N,), T.float32), Y: T.Tensor((N,), T.float32)):
        with T.Kernel(1, threads=N):
            tx = T.get_thread_binding()
            X[tx] = X[tx] * 2
            T.sync_threads()
            Y[tx] = X[N - 1 - tx]

    src = _lower_source(main)
    assert "sycl::group_barrier(__tl_item.get_group());" in src
    assert "local_space" not in src


def _pipelined_loop_body(src):
    start = src.index("for (int k = 0;")
    depth, i = 0, src.index("{", start)
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j]
    raise AssertionError("unterminated loop")


@pytest.mark.parametrize("stages", [2, 3])
def test_xpu_pipelined_copies_stage_through_registers(stages):
    # The next stage's global loads go to registers before the GEMM and to
    # shared memory after it, and one barrier per iteration remains.
    src = _lower_source(_gemm(256, 256, 288, 64, 64, 32, T.float16, stages=stages), SHARED_OPERANDS)
    body = _pipelined_loop_body(src)
    assert "As_stage" in body and "Bs_stage" in body
    assert body.index("As_stage") < body.index("tl::dpas_m8n16k16") < body.rindex("As_stage")
    assert body.count("barrier(") == 1


def test_xpu_bf16_vector_copies_print_as_bits():
    # bfloat16xN is an aggregate; register arrays copied through it ended up
    # in private memory, so plain bf16 copies move 16-bit integer vectors.
    body = _pipelined_loop_body(_lower_source(_gemm(256, 256, 256, 64, 64, 32, T.bfloat16), SHARED_OPERANDS))
    assert "*(ushort8*)(As_stage" in body and "bfloat16x8" not in body


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("trans_B", [False, True])
def test_xpu_pipelined_copies_staged_gemm(stages, trans_B):
    # 9 K tiles: an odd count, so the stage parity changes over the loop.
    M, N, K = 256, 192, 288
    kernel = tilelang.compile(
        _gemm(M, N, K, 64, 64, 32, T.float16, stages=stages, trans_B=trans_B), target="xpu", pass_configs=SHARED_OPERANDS
    )
    assert "_stage" in kernel.get_kernel_source()
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(N, K, device="xpu", dtype=torch.float16)
    c = torch.empty(M, N, device="xpu", dtype=torch.float32)
    kernel(a, b if trans_B else b.t().contiguous(), c)
    torch.testing.assert_close(c, a.float() @ b.float().t(), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "dtype, accum, BK, trans_A, trans_B, a_read, b_read",
    [
        (T.float16, T.float32, 32, False, False, "slm_block_read<uint16_t, 8>", "slm_block_read_vnni<2, 16>"),
        (T.float16, T.float32, 32, False, True, "slm_block_read<uint16_t, 8>", "slm_lane_read<32>"),
        (T.bfloat16, T.float32, 32, True, False, "slm_lane_read<16>", "slm_block_read_vnni<2, 16>"),
        (T.float16, T.float32, 32, True, True, "slm_lane_read<16>", "slm_lane_read<32>"),
        (T.int8, T.int32, 64, False, False, "slm_block_read<uint16_t, 8>", "slm_block_read_vnni<1, 32>"),
        (T.int8, T.int32, 64, False, True, "slm_block_read<uint16_t, 8>", "slm_lane_read<32>"),
        # int8 A^T would need two rows per lane: read element by element.
        (T.int8, T.int32, 64, True, True, None, "slm_lane_read<32>"),
        # int4: as int8 with twice the K per tile, except B, which would
        # need nibbles of eight rows per VNNI word.
        (T.int4, T.int32, 128, False, True, "slm_block_read<uint16_t, 8>", "slm_lane_read<32>"),
        (T.int4, T.int32, 128, False, False, "slm_block_read<uint16_t, 8>", None),
        (T.int4, T.int32, 128, True, True, None, "slm_lane_read<32>"),
    ],
)
def test_xpu_gemm_shared_operand_reads(dtype, accum, BK, trans_A, trans_B, a_read, b_read):
    # Shared operands get tile-contiguous layouts and one SLM read per DPAS
    # tile. The reads are read-only accesses: no barrier before each one.
    src = _lower_source(_gemm(128, 128, 128, 64, 64, BK, dtype, accum=accum, trans_A=trans_A, trans_B=trans_B), SHARED_OPERANDS)
    reads = [line.strip() for line in src.splitlines() if "tl::slm_" in line and "slm_word" not in line]
    if b_read is None:
        assert not any("(B_local" in r for r in reads)
        assert "B_local[" in src
    else:
        assert any(f"tl::{b_read}(B_local" in r for r in reads)
    if a_read is None:
        assert not any("(A_local" in r for r in reads)
        assert "A_local[" in src
    else:
        assert any(f"tl::{a_read}(A_local" in r for r in reads)
    lines = [line.strip() for line in src.splitlines() if line.strip()]
    for prev, line in zip(lines, lines[1:]):
        assert not (line in reads and "group_barrier" in prev), line


# ---------------------------------------------------------------------------
# On device
# ---------------------------------------------------------------------------


def _shared_by_two_gemms(N=64, dtype=T.float16):
    """C1 = X @ W1 and C2 = W2 @ X with one shared copy of X, the A of the
    first GEMM and the B of the second."""

    @T.prim_func
    def main(
        X: T.Tensor((N, N), dtype),
        W1: T.Tensor((N, N), dtype),
        W2: T.Tensor((N, N), dtype),
        C1: T.Tensor((N, N), T.float32),
        C2: T.Tensor((N, N), T.float32),
    ):
        with T.Kernel(1, threads=128):
            Xs = T.alloc_shared((N, N), dtype)
            W1s = T.alloc_shared((N, N), dtype)
            W2s = T.alloc_shared((N, N), dtype)
            C1l = T.alloc_fragment((N, N), T.float32)
            C2l = T.alloc_fragment((N, N), T.float32)
            T.copy(X, Xs)
            T.copy(W1, W1s)
            T.copy(W2, W2s)
            T.gemm(Xs, W1s, C1l, clear_accum=True)
            T.gemm(W2s, Xs, C2l, clear_accum=True)
            T.copy(C1l, C1)
            T.copy(C2l, C2)

    return main


@tilelang.testing.requires_xpu
def test_xpu_gemm_shared_operand_used_twice():
    # Xs can have only one layout: the GEMM that does not get its own reads
    # it element by element through the other's.
    N = 64
    kernel = tilelang.compile(_shared_by_two_gemms(N), target="xpu", out_idx=[3, 4], pass_configs=SHARED_OPERANDS)
    src = kernel.get_kernel_source()
    assert "slm_block_read<uint16_t, 8>(A_local" in src and "slm_block_read_vnni<2, 16>(B_local" in src
    x, w1, w2 = (torch.randn(N, N, device="xpu", dtype=torch.float16) for _ in range(3))
    c1, c2 = kernel(x, w1, w2)
    torch.testing.assert_close(c1, x.float() @ w1.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(c2, w2.float() @ x.float(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
def test_xpu_gemm_shared_operand_both_operands():
    # One buffer as both A and B (X @ X^T) cannot take both layouts.
    N = 64

    @T.prim_func
    def main(X: T.Tensor((N, N), T.float16), C: T.Tensor((N, N), T.float32)):
        with T.Kernel(1, threads=128):
            Xs = T.alloc_shared((N, N), T.float16)
            Cl = T.alloc_fragment((N, N), T.float32)
            T.copy(X, Xs)
            T.gemm(Xs, Xs, Cl, transpose_B=True, clear_accum=True)
            T.copy(Cl, C)

    kernel = tilelang.compile(main, target="xpu", out_idx=[1], pass_configs=SHARED_OPERANDS)
    src = kernel.get_kernel_source()
    assert "slm_block_read" not in src and "slm_lane_read" not in src
    x = torch.randn(N, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(x), x.float() @ x.float().t(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
def test_xpu_gemm_shared_operand_annotated_layout():
    # A user layout on a shared operand is kept and read element by element.
    M = N = K = 128
    BM = BN = 64
    BK = 32

    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            As = T.alloc_shared((BM, BK), T.float16)
            Bs = T.alloc_shared((BK, BN), T.float16)
            Cl = T.alloc_fragment((BM, BN), T.float32)
            T.annotate_layout({As: T.Layout((BM, BK), lambda i, k: [i, (k + i) % BK])})
            T.clear(Cl)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(A[by * BM, k * BK], As)
                T.copy(B[k * BK, bx * BN], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by * BM, bx * BN])

    kernel = tilelang.compile(main, target="xpu", out_idx=[2], pass_configs=SHARED_OPERANDS)
    src = kernel.get_kernel_source()
    assert "(A_local" not in src and "slm_block_read_vnni<2, 16>(B_local" in src
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


def test_xpu_shared_memory_limit():
    # 256 x 256 fp32 is 256 KB of SLM; BMG has 128 KB per work-group. The
    # driver would only report a module build failure at load time.
    @T.prim_func
    def main(A: T.Tensor((256, 256), T.float32), B: T.Tensor((256, 256), T.float32)):
        with T.Kernel(1, threads=256):
            S = T.alloc_shared((256, 256), T.float32)
            T.copy(A, S)
            T.copy(S, B)

    with pytest.raises(ValueError) as err:
        _lower_source(main)
    msg = str(err.value)
    assert "needs 262144 bytes of shared local memory, 131072 more than the 131072 a work-group has on bmg." in msg
    assert "\n  S: float32[256, 256], 262144 bytes\n" in msg
    assert "Check failed" not in msg


def test_xpu_shared_memory_limit_lists_pipelined_buffers():
    # Each pipelined buffer keeps one copy per stage; the message lists the
    # buffers largest first with their staged shapes.
    @T.prim_func
    def main(A: T.Tensor((1024, 1024), T.float16), B: T.Tensor((1024, 1024), T.float16), C: T.Tensor((1024, 1024), T.float32)):
        with T.Kernel(4, 4, threads=256) as (bx, by):
            A_s = T.alloc_shared((256, 64), T.float16)
            B_s = T.alloc_shared((64, 256), T.float16)
            Q_s = T.alloc_shared((128, 128), T.float32)
            C_l = T.alloc_fragment((256, 256), T.float32)
            T.clear(C_l)
            for k in T.Pipelined(16, num_stages=3):
                T.copy(A[by * 256, k * 64], A_s)
                T.copy(B[k * 64, bx * 256], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l[0:128, 0:128], Q_s)
            T.copy(Q_s, C[by * 256, bx * 256])

    with pytest.raises(ValueError) as err:
        _lower_source(main, pass_configs=SHARED_OPERANDS)
    msg = str(err.value)
    assert "needs 196608 bytes of shared local memory, 65536 more than the 131072" in msg
    lines = [line.strip() for line in msg.splitlines() if line.startswith("  ")]
    assert [line.split(":")[0] for line in lines] == ["A_s", "B_s", "Q_s"]
    assert lines[0].startswith("A_s: float16[3, ") and lines[0].endswith("98304 bytes")
    assert "fewer pipeline stages" in msg


def _swizzled_copy(M, N, BM, BN, panel, order):
    @T.prim_func
    def main(A: T.Tensor((M, N), T.float32), B: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            T.use_swizzle(panel_size=panel, order=order)
            for i, j in T.Parallel(BM, BN):
                B[by * BM + i, bx * BN + j] = A[by * BM + i, bx * BN + j] + by * 1000 + bx

    return main


@pytest.mark.parametrize("order, func", [("row", "rasterization2DRow"), ("column", "rasterization2DColumn")])
def test_xpu_swizzle_codegen(order, func):
    src = _lower_source(_swizzled_copy(256, 256, 32, 32, 4, order))
    assert f"const tl::BlockIndex __tl_block = tl::{func}<4>(__tl_item);" in src
    # Work-group indices below the attribute come from the swizzle.
    body = src[src.index("__tl_block =") :]
    assert "__tl_block.x" in body and "__tl_block.y" in body and "get_group(" not in body


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("order", ["row", "column"])
def test_xpu_swizzle(order):
    # A 5 x 7 grid of tiles: the last panel of 4 is partial either way.
    M, N, BM, BN = 160, 224, 32, 32
    kernel = tilelang.compile(_swizzled_copy(M, N, BM, BN, 4, order), target="xpu")
    a = torch.randn(M, N, device="xpu")
    b = torch.empty_like(a)
    kernel(a, b)
    rows = torch.arange(M, device="xpu")[:, None] // BM
    cols = torch.arange(N, device="xpu")[None, :] // BN
    torch.testing.assert_close(b, a + rows * 1000 + cols)


@tilelang.testing.requires_xpu
def test_xpu_vector_add():
    N = 1 << 20
    kernel = tilelang.compile(_vadd(N), target="xpu", out_idx=[2])
    a = torch.randn(N, device="xpu")
    b = torch.randn(N, device="xpu")
    torch.testing.assert_close(kernel(a, b), a + b)


def _debug_print(dtype):
    import tilelang.language as TL  # T.print comes from the default facade.

    @T.prim_func
    def main(A: T.Tensor((4,), dtype)):
        with T.Kernel(2, threads=16) as bx:
            S = T.alloc_shared((4,), dtype)
            T.copy(A, S)
            TL.print(S)
            if T.get_thread_binding() == 0:
                TL.print(bx, msg="bx")
                TL.print(msg="hello")

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,name", [(T.float16, "half_t"), (T.bfloat16, "bfloat16_t"), (T.int32, "int")])
def test_xpu_debug_print(capfd, dtype, name):
    kernel = tilelang.compile(_debug_print(dtype), target="xpu")
    kernel(torch.tensor([0, 1, 2, 3], dtype=getattr(torch, str(dtype)), device="xpu"))
    # The driver prints at a stream (or event) synchronize, not at the
    # device-wide torch.xpu.synchronize(), and through C stdio, so flush it.
    torch.xpu.current_stream().synchronize()
    ctypes.CDLL(None).fflush(None)
    out = capfd.readouterr().out
    value = "3" if dtype == T.int32 else "3.000000"
    for bx in range(2):
        assert f"msg='buffer<S, {dtype}>' BlockIdx=({bx}, 0, 0), ThreadIdx=(0, 0, 0): buffer=S, index=3, dtype={name} value={value}" in out
        assert f"msg='bx' BlockIdx=({bx}, 0, 0), ThreadIdx=(0, 0, 0): dtype=int value={bx}" in out
        assert f"msg='hello' BlockIdx=({bx}, 0, 0), ThreadIdx=(0, 0, 0)" in out


@tilelang.testing.requires_xpu
def test_xpu_drops_nvcc_only_compile_flags():
    # The warning comes from the build, so a kernel cached by an earlier run
    # would not emit it.
    cache_was_enabled = tilelang.is_cache_enabled()
    tilelang.disable_cache()
    try:
        with pytest.warns(UserWarning, match="--use_fast_math"):
            kernel = tilelang.compile(_vadd(1024), target="xpu", out_idx=[2], compile_flags=["--use_fast_math"])
    finally:
        if cache_was_enabled:
            tilelang.enable_cache()
    a = torch.randn(1024, device="xpu")
    b = torch.randn(1024, device="xpu")
    torch.testing.assert_close(kernel(a, b), a + b)


def _div_sqrt(N):
    @T.prim_func
    def main(
        x: T.Tensor((N,), T.float32),
        y: T.Tensor((N,), T.float32),
        q: T.Tensor((N,), T.float32),
        r: T.Tensor((N,), T.float32),
        c: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(N // 256, threads=256) as bx:
            for i in T.Parallel(256):
                q[bx * 256 + i] = x[bx * 256 + i] / y[bx * 256 + i]
                r[bx * 256 + i] = T.sqrt(x[bx * 256 + i])
                c[bx * 256 + i] = x[bx * 256 + i] / T.float32(448)

    return main


_CUDA_HELPERS = r"""
__device__ __forceinline__ float warp_max(float x) {
  for (int offset = 16; offset > 0; offset /= 2) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
  }
  return x;
}
"""


def _cuda_spellings(N=64):
    @T.prim_func
    def main(
        F: T.Tensor((N,), T.float32),
        U: T.Tensor((N,), T.uint32),
        V: T.Tensor((N,), T.uint32),
        W: T.Tensor((N,), T.uint64),
        mx: T.Tensor((N,), T.float32),
        perm: T.Tensor((N,), T.uint32),
        bits: T.Tensor((N,), T.int32),
        rev: T.Tensor((N,), T.uint32),
        hi: T.Tensor((N,), T.uint64),
        q: T.Tensor((N,), T.float32),
    ):
        with T.Kernel(1, threads=N):
            T.import_source(_CUDA_HELPERS)
            i = T.get_thread_binding()
            mx[i] = T.call_extern(T.float32, "warp_max", F[i])
            perm[i] = T.call_extern(T.uint32, "__byte_perm", U[i], V[i], T.uint32(0x5140))
            bits[i] = T.call_extern(T.int32, "__popc", U[i]) + T.call_extern(T.int32, "__clz", T.cast(V[i], T.int32))
            rev[i] = T.call_extern(T.uint32, "__brev", U[i])
            hi[i] = T.call_pure_extern(T.uint64, "__umul64hi", W[i], T.uint64(0x7E3779B97F4A7C15))
            q[i] = T.call_extern(T.float32, "__fdividef", F[i], T.float32(3))

    return main


@tilelang.testing.requires_xpu
def test_xpu_cuda_device_spellings():
    # CUDA helper source brought in with T.import_source (__device__,
    # __forceinline__, __shfl_xor_sync) and CUDA intrinsics called by name
    # compile on XPU (tl_templates/xpu/cuda_compat.h); kernels without GEMMs
    # get 32-lane sub-groups, CUDA's warp.
    N = 64
    kernel = tilelang.compile(_cuda_spellings(N), target="xpu")
    g = torch.Generator().manual_seed(0)
    f = torch.randn(N, generator=g)
    u = torch.randint(0, 1 << 31, (N,), generator=g, dtype=torch.int64)
    v = torch.randint(1, 1 << 31, (N,), generator=g, dtype=torch.int64)
    w = torch.randint(0, 1 << 62, (N,), generator=g, dtype=torch.int64)
    dev = [x.xpu() for x in (f, u.to(torch.uint32), v.to(torch.uint32), w.to(torch.uint64))]
    outs = [
        torch.empty(N, device="xpu", dtype=dt)
        for dt in (torch.float32, torch.uint32, torch.int32, torch.uint32, torch.uint64, torch.float32)
    ]
    kernel(*dev, *outs)
    mx, perm, bits, rev, hi, q = (o.cpu() for o in outs)
    assert torch.equal(mx, f.view(2, 32).max(1).values.repeat_interleave(32))
    for k in range(N):
        a, b = int(u[k]), int(v[k])
        both = (b << 32) | a
        assert int(perm[k]) == sum(((both >> (8 * ((0x5140 >> (4 * n)) & 7))) & 0xFF) << (8 * n) for n in range(4))
        assert int(bits[k]) == bin(a).count("1") + (32 - b.bit_length())
        assert int(rev[k]) == int(f"{a:032b}"[::-1], 2)
        assert int(hi[k]) & ((1 << 64) - 1) == (int(w[k]) * 0x7E3779B97F4A7C15) >> 64
    torch.testing.assert_close(q, f / 3, rtol=1e-6, atol=0)


def test_xpu_cuda_warp_functions_need_32_lanes():
    # CUDA warp code assumes 32 lanes; at 16 it is a compile error, not
    # shuffles that silently stay within half a warp.
    with pytest.raises(RuntimeError, match="CUDA warp functions assume 32-lane warps"):
        tilelang.compile(_cuda_spellings(), target="xpu", pass_configs=KEEP_16_LANES)


def _cancel(N):
    @T.prim_func
    def main(x: T.Tensor((N,), T.float32), s: T.Tensor((N,), T.float32)):
        with T.Kernel(N // 256, threads=256) as bx:
            for i in T.Parallel(256):
                s[bx * 256 + i] = (x[bx * 256 + i] + T.float32(1e8)) + T.float32(-1e8)

    return main


@tilelang.testing.requires_xpu
def test_xpu_no_reassociation_unless_fast_math():
    # As nvcc, icpx keeps the source's order of operations unless fast math
    # is on; its default fast model folded (x + 1e8) - 1e8 into x. The flag
    # is in the set fast math drops (tilelang_callback_xpu_compile).
    N = 1 << 16
    x = torch.rand(N, generator=torch.Generator().manual_seed(0))
    big = torch.tensor(1e8, dtype=torch.float32)
    rounded = (x + big) - big
    kernel = tilelang.compile(_cancel(N), target="xpu")
    s = torch.empty(N, device="xpu")
    kernel(x.xpu(), s)
    assert torch.equal(s.cpu(), rounded)
    assert torch.equal(rounded, x) is False
    # Fast math leaves the flag out, as nvcc's --use_fast_math allows reassociation.
    assert "-fno-associative-math" in tilelang.xpu.backend._EXACT_DIV_SQRT_ICPX_FLAGS


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("spirv", [False, True], ids=["zebin", "spirv"])
def test_xpu_fp32_div_sqrt_exact_unless_fast_math(monkeypatch, fast_math, spirv):
    # As on CUDA, fp32 `/` and sqrt are correctly rounded unless fast math is
    # on. Without the option IGC's `/` is off by an ulp for about a third of
    # these inputs, and sqrt for about a tenth; without -fno-reciprocal-math
    # icpx turns `/ 448` into a multiply by 1/448, off for about half. The
    # SPIR-V path (no arch) is compiled by the driver when the module loads,
    # so it carries the option.
    from tilelang.contrib import ocloc

    if spirv:
        monkeypatch.setattr(tilelang.xpu.backend, "target_get_arch", lambda target: None)
    ocloc_options = []
    build = ocloc.compile_spirv_to_zebin
    monkeypatch.setattr(
        ocloc, "compile_spirv_to_zebin", lambda spv, dev, options=(): ocloc_options.append(list(options)) or build(spv, dev, options)
    )
    cache_was_enabled = tilelang.is_cache_enabled()
    tilelang.disable_cache()  # the cache key does not see the patched arch
    try:
        kernel = tilelang.compile(_div_sqrt(1 << 16), target="xpu", pass_configs={"tl.enable_fast_math": fast_math})
    finally:
        if cache_was_enabled:
            tilelang.enable_cache()
    assert len(ocloc_options) == (0 if spirv else 1)
    flag = "-cl-fp32-correctly-rounded-divide-sqrt"
    assert all((flag in options) != fast_math for options in ocloc_options)
    assert tilelang.xpu.backend.tilelang_callback_xpu_spirv_build_options({"tl.enable_fast_math": fast_math}) == ("" if fast_math else flag)
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(1 << 16, generator=g, dtype=torch.float64) * 1e3 + 1e-3).float()
    y = (torch.rand(1 << 16, generator=g, dtype=torch.float64) * 1e3 + 1e-3).float()
    q = torch.empty(1 << 16, device="xpu")
    r = torch.empty(1 << 16, device="xpu")
    c = torch.empty(1 << 16, device="xpu")
    kernel(x.xpu(), y.xpu(), q, r, c)
    exact_q = (x.double() / y.double()).float()
    exact_r = torch.sqrt(x.double()).float()
    exact_c = (x.double() / 448).float()
    if fast_math:  # approximate, within an ulp or so
        torch.testing.assert_close(q.cpu(), exact_q, rtol=1e-6, atol=0)
        torch.testing.assert_close(r.cpu(), exact_r, rtol=1e-6, atol=0)
        torch.testing.assert_close(c.cpu(), exact_c, rtol=1e-6, atol=0)
    else:
        assert (q.cpu() != exact_q).sum().item() == 0
        assert (r.cpu() != exact_r).sum().item() == 0
        assert (c.cpu() != exact_c).sum().item() == 0


def _rsqrt_rows(M, N, store_sum):
    # A norm-style row scale (no products to contract into FMAs); storing the raw sum from one thread is the
    # branch that made IGC build rsqrt from two instructions in one kernel
    # and fuse it into one in the other.
    @T.prim_func
    def main(x: T.Tensor((M, N), T.float32), s: T.Tensor((M,), T.float32), y: T.Tensor((M, N), T.float32)):
        with T.Kernel(M, threads=N) as bx:
            tx = T.get_thread_binding()
            acc = T.alloc_var(T.float32)
            acc = 0
            for i in T.serial(N):
                acc += x[bx, i]
            if store_sum:  # noqa: SIM102 (Python-level choice of kernel variant)
                if tx == 0:
                    s[bx] = acc
            y[bx, tx] = x[bx, tx] * T.rsqrt(acc / N + T.float32(1e-6))

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("fast_math", [False, True])
def test_xpu_rsqrt_same_in_every_kernel_unless_fast_math(fast_math):
    # Without fast math T.rsqrt is 1 / sqrt(x) from a correctly rounded sqrt
    # and divide, so a fused kernel and its unfused parts agree bit for bit.
    # IGC's rsqrt builtin rounded differently with and without the branch.
    M, N = 4096, 32
    x = torch.rand(M, N, generator=torch.Generator().manual_seed(0)) + 0.5
    acc = torch.zeros(M)
    for i in range(N):  # the kernel's order
        acc = acc + x[:, i]
    ms = acc / N + torch.tensor(1e-6, dtype=torch.float32)
    expected = x * (1 / torch.sqrt(ms.double()).float().double()).float()[:, None]
    outs = []
    for store_sum in (False, True):
        kernel = tilelang.compile(_rsqrt_rows(M, N, store_sum), target="xpu", pass_configs={"tl.enable_fast_math": fast_math})
        s = torch.empty(M, device="xpu")
        y = torch.empty(M, N, device="xpu")
        kernel(x.xpu(), s, y)
        outs.append(y.cpu())
    for y in outs:
        if fast_math:  # the builtin, within a couple of ulp
            torch.testing.assert_close(y, expected, rtol=4e-7, atol=1e-30)
        else:
            assert torch.equal(y, expected)


def _bf16_strided_rows(N):
    s0 = T.dynamic("s0", "int64")

    @T.prim_func
    def main(X: T.StridedTensor((N, 8), (s0, 1), T.bfloat16), Y: T.Tensor((N, 8), T.bfloat16)):
        with T.Kernel(1, threads=N):
            T.assume(s0 % 8 == 0)
            tx = T.get_thread_binding()
            x_local = T.alloc_local((8,), T.bfloat16)
            for v in T.vectorized(8):
                x_local[v] = X[tx, v]
            for v in T.vectorized(8):
                Y[tx, v] = x_local[v]

    return main


@tilelang.testing.requires_xpu
def test_xpu_bf16_vector_copy_from_unaligned_rows():
    # A bf16 vector copied between buffers is printed as a ushortN copy, but a
    # load whose alignment codegen cannot prove (the runtime row stride here,
    # as in TileKernels' rope) is printed element by element as a bfloat16xN,
    # and the ushortN store did not compile.
    kernel = tilelang.compile(_bf16_strided_rows(128), target="xpu")
    x = torch.randn(128, 16, device="xpu", dtype=torch.bfloat16)[:, :8]
    y = torch.empty(128, 8, device="xpu", dtype=torch.bfloat16)
    kernel(x, y)
    assert torch.equal(y, x)


def _cp_async_rows(N, vec):
    @T.prim_func
    def main(X: T.Tensor((N, vec), T.float16), Y: T.Tensor((N, vec), T.float16)):
        with T.Kernel(1, threads=N):
            tx = T.get_thread_binding()
            s = T.alloc_shared((N, vec), T.float16)
            T.ptx_cp_async(T.access_ptr(s[tx, 0], "w", vec), T.access_ptr(X[tx, 0], "r", vec), vec, tx % 3 != 0)
            T.ptx_commit_group()
            T.ptx_wait_group(0)
            T.sync_threads()
            for v in T.serial(vec):
                Y[tx, v] = s[(tx + 1) % N, v]

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("vec", [2, 4, 8])
def test_xpu_ptx_cp_async(vec):
    # T.ptx_cp_async copies synchronously on XPU (no async global-to-SLM copy),
    # zero-filling when the predicate is false; commit and wait print nothing.
    kernel = tilelang.compile(_cp_async_rows(128, vec), target="xpu")
    assert "tl::cp_async_gs_conditional<" + str(vec * 2) + ">(" in kernel.get_kernel_source()
    x = torch.randn(128, vec, device="xpu", dtype=torch.float16)
    y = torch.empty_like(x)
    kernel(x, y)
    keep = (torch.arange(128, device="xpu") % 3 != 0)[:, None]
    ref = torch.where(keep, x, torch.zeros_like(x)).roll(-1, 0)
    assert torch.equal(y, ref)


@tilelang.testing.requires_xpu
def test_xpu_softmax():
    kernel = tilelang.compile(_softmax(256, 1024), target="xpu", out_idx=[1])
    a = torch.randn(256, 1024, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(a), torch.softmax(a.float(), 1).half(), atol=1e-3, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16), (T.float32, torch.float32)])
@pytest.mark.parametrize("trans_A,trans_B", [(False, False), (True, False), (False, True), (True, True)])
def test_xpu_gemm(dtype, tdtype, trans_A, trans_B):
    # fp16/bf16 run on DPAS, fp32 on FMA (see test_xpu_gemm_instruction_selection).
    M, N, K = 256, 256, 128
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, dtype, trans_A=trans_A, trans_B=trans_B), target="xpu", out_idx=[2])
    a = torch.randn((K, M) if trans_A else (M, K), device="xpu", dtype=tdtype)
    b = torch.randn((N, K) if trans_B else (K, N), device="xpu", dtype=tdtype)
    ref = (a.t() if trans_A else a).float() @ (b.t() if trans_B else b).float()
    torch.testing.assert_close(kernel(a, b), ref, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("trans_A,trans_B", [(False, False), (True, False), (False, True), (True, True)])
def test_xpu_fp64_gemm(trans_A, trans_B):
    # DPAS has no fp64 form: the GEMM runs on the FMA path and accumulates in fp64.
    M, N, K = 256, 256, 128
    func = _gemm(M, N, K, 64, 64, 32, T.float64, trans_A=trans_A, trans_B=trans_B, accum=T.float64)
    kernel = tilelang.compile(func, target="xpu", out_idx=[2])
    a = torch.randn((K, M) if trans_A else (M, K), device="xpu", dtype=torch.float64)
    b = torch.randn((N, K) if trans_B else (K, N), device="xpu", dtype=torch.float64)
    ref = (a.t() if trans_A else a) @ (b.t() if trans_B else b)
    torch.testing.assert_close(kernel(a, b), ref, atol=1e-12, rtol=1e-12)


def _classify_kernel(n, dtype):
    @T.prim_func
    def main(A: T.Tensor((n,), dtype), Out: T.Tensor((3, n), T.int32)):
        with T.Kernel(1, threads=n):
            for i in T.Parallel(n):
                Out[0, i] = T.Cast(T.int32, T.isfinite(A[i]))
                Out[1, i] = T.Cast(T.int32, T.isinf(A[i]))
                Out[2, i] = T.Cast(T.int32, T.isnan(A[i]))

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_xpu_isfinite_isinf_isnan(dtype):
    """T.isfinite / T.isinf / T.isnan classify every kind of value, including
    subnormals (which BMG's float32 arithmetic flushes to zero) and NaNs of
    both signs. (TVM's builders reject bfloat16 on every target.)"""
    tdtype = getattr(torch, dtype)
    info = torch.finfo(tdtype)
    values = [0.0, -0.0, 1.0, -2.5, info.max, -info.max, info.tiny, info.tiny / 4, -info.tiny / 4]
    values += [float("inf"), -float("inf"), float("nan"), -float("nan")]
    n = 32
    a = torch.tensor(values + [1.0] * (n - len(values)), dtype=tdtype)
    # Set the NaN sign by bits: a conversion may canonicalize it.
    int_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    a.view(int_dtype)[len(values) - 1] |= torch.iinfo(int_dtype).min
    assert a[7] != 0, "the subnormal test value must not round to zero"
    kernel = tilelang.compile(_classify_kernel(n, dtype), target="xpu", out_idx=[1])
    out = kernel(a.to("xpu")).cpu()
    expected = torch.stack([torch.isfinite(a), torch.isinf(a), torch.isnan(a)]).to(torch.int32)
    assert torch.equal(out, expected), (a.tolist(), out.tolist())


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize("a_regs,b_regs", [(True, False), (False, True), (True, True)])
def test_xpu_gemm_register_operands(dtype, tdtype, a_regs, b_regs):
    M, N, K = 256, 256, 128
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, dtype, a_regs=a_regs, b_regs=b_regs), target="xpu", out_idx=[2])
    assert "tl::dpas_m8n16k16(" in kernel.get_kernel_source()
    a = torch.randn(M, K, device="xpu", dtype=tdtype)
    b = torch.randn(K, N, device="xpu", dtype=tdtype)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "kw", [{}, {"trans_A": True}, {"trans_B": True}, {"trans_A": True, "trans_B": True}, {"a_regs": True}, {"b_regs": True}]
)
@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_xpu_gemm_int8(kw, dtype):
    """int8 and uint8 GEMMs with an int32 accumulator run on DPAS, exactly."""
    M, N, K = 256, 256, 256
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 64, dtype, accum=T.int32, **kw), target="xpu", out_idx=[2])
    assert ("tl::dpas_m8n16k32(" if dtype == "int8" else "tl::dpas_m8n16k32<false>(") in kernel.get_kernel_source()
    lo, hi = (-128, 128) if dtype == "int8" else (0, 256)
    tdtype = getattr(torch, dtype)
    a = torch.randint(lo, hi, (K, M) if kw.get("trans_A") else (M, K), dtype=tdtype, device="xpu")
    b = torch.randint(lo, hi, (N, K) if kw.get("trans_B") else (K, N), dtype=tdtype, device="xpu")
    ref = (a.t() if kw.get("trans_A") else a).cpu().int() @ (b.t() if kw.get("trans_B") else b).cpu().int()
    assert torch.equal(kernel(a, b).cpu(), ref)


def test_xpu_gemm_uint8_selection():
    """uint8 runs the 8-bit DPAS without its signed operand flags."""
    src = _lower_source(_gemm(128, 128, 128, 64, 64, 64, T.uint8, accum=T.int32, trans_B=True))
    assert "tl::dpas_m8n16k32<false>(" in src
    assert "tl::dpas_m8n16k32(" in _lower_source(_gemm(128, 128, 128, 64, 64, 64, T.int8, accum=T.int32, trans_B=True))


def test_xpu_gemm_int4_selection():
    # int4 in memory runs on DPAS; in registers (one value per byte, not the
    # packed operand) it stays on FMA.
    assert "tl::dpas_m8n16k64(" in _lower_source(_gemm(128, 128, 128, 64, 64, 64, T.int4, accum=T.int32, trans_B=True))
    src = _lower_source(_gemm(128, 128, 128, 64, 64, 64, T.int4, accum=T.int32, a_regs=True))
    assert "tl::dpas_m8n16k" not in src


@pytest.mark.parametrize(
    "trans_A, trans_B, a_global, b_global",
    [
        (False, True, True, True),
        # int4 B and A^T would need nibbles of several rows per word: they
        # stay in shared memory, read element by element.
        (False, False, True, False),
        (True, True, False, True),
    ],
)
def test_xpu_gemm_int4_global_operands(trans_A, trans_B, a_global, b_global):
    """Packed int4 A and B^T read global memory with 2D block loads of
    bytes: 64 K are 32 bytes, transposed loads take eight K per word."""
    src = _lower_source(_gemm(256, 256, 512, 128, 128, 128, T.int4, accum=T.int32, trans_A=trans_A, trans_B=trans_B))
    assert "tl::dpas_m8n16k64(" in src
    assert ("tl::block_load_2d<1, 32, 32, 1>(A_local" in src) == a_global
    assert ("tl::block_load_2d_transpose<8, 16>(B_local" in src) == b_global
    # A shared buffer remains only for an operand left in shared memory.
    assert ("* As = (" in src) != a_global
    assert ("* Bs = (" in src) != b_global


def _single_tile_gemm(M, N, K, dtype, accum, c_shared=False, a_offset=(0, 0), b_offset=(0, 0), trans_B=False):
    """C = A @ B (or A @ B^T) on one work-group of 128 threads, the operands
    copied whole into shared memory and the GEMM run on the slices of them at
    ``a_offset`` / ``b_offset``; ``c_shared`` accumulates in shared memory."""
    a_rows, a_cols = M + a_offset[0], K + a_offset[1]
    b_rows, b_cols = (N, K) if trans_B else (K, N)
    b_rows, b_cols = b_rows + b_offset[0], b_cols + b_offset[1]

    @T.prim_func
    def main(A: T.Tensor((a_rows, a_cols), dtype), B: T.Tensor((b_rows, b_cols), dtype), C: T.Tensor((M, N), accum)):
        with T.Kernel(1, threads=128):
            As = T.alloc_shared((a_rows, a_cols), dtype)
            Bs = T.alloc_shared((b_rows, b_cols), dtype)
            Cl = T.alloc_shared((M, N), accum) if c_shared else T.alloc_fragment((M, N), accum)
            T.copy(A, As)
            T.copy(B, Bs)
            T.clear(Cl)
            T.gemm(
                As[a_offset[0] : a_offset[0] + M, a_offset[1] : a_offset[1] + K],
                Bs[b_offset[0] : b_rows, b_offset[1] : b_cols],
                Cl,
                transpose_B=trans_B,
            )
            T.copy(Cl, C)

    return main


@pytest.mark.parametrize(
    "M, N, K, dtype, accum, c_shared, reason",
    [
        (72, 48, 32, T.float16, T.float32, True, "C is in shared"),
        (72, 48, 24, T.float16, T.float32, False, "is not a multiple of 8 x 16 x 16"),
        (72, 48, 32, T.int8, T.float32, False, "int8 inputs need a int32 accumulator"),
        (72, 48, 32, T.float16, T.bfloat16, False, "float32 or same-type accumulator"),
        # No DPAS form: FMA without a warning.
        (72, 48, 32, T.float32, T.float32, False, None),
        (72, 48, 32, T.int32, T.int32, False, None),
        (72, 48, 32, T.float64, T.float64, False, None),
    ],
)
def test_xpu_gemm_fma_fallback_warning(M, N, K, dtype, accum, c_shared, reason, capfd):
    """A GEMM whose dtypes DPAS takes but that cannot use it says why it runs
    on FMA; dtypes without a DPAS form stay quiet."""
    src = _lower_source(_single_tile_gemm(M, N, K, dtype, accum, c_shared=c_shared))
    assert "tl::dpas_m8n16k" not in src
    err = capfd.readouterr().err
    if reason is None:
        assert "runs on scalar FMA" not in err
    else:
        assert f"T.gemm {M}x{N}x{K} (" in err and "runs on scalar FMA instead of DPAS" in err and reason in err


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "dtype, accum, tdtype",
    [(T.float16, T.float32, torch.float16), (T.float32, T.float32, torch.float32), (T.int32, T.int32, torch.int32)],
)
def test_xpu_gemm_fma_fallbacks(dtype, accum, tdtype):
    """GEMMs on FMA: a shared-memory accumulator (any dtype), and int32 or
    float32 inputs, which have no DPAS form."""
    M, N, K = 64, 64, 32
    for c_shared in (True, False):
        kernel = tilelang.compile(_single_tile_gemm(M, N, K, dtype, accum, c_shared=c_shared), target="xpu", out_idx=[2])
        if tdtype == torch.int32:
            a = torch.randint(-100, 100, (M, K), dtype=tdtype)
            b = torch.randint(-100, 100, (K, N), dtype=tdtype)
            assert torch.equal(kernel(a.xpu(), b.xpu()).cpu(), a @ b)
        else:
            a = torch.randn(M, K).to(tdtype)
            b = torch.randn(K, N).to(tdtype)
            torch.testing.assert_close(kernel(a.xpu(), b.xpu()).cpu(), a.float() @ b.float(), atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype, tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize("trans_B", [False, True])
def test_xpu_gemm_shared_slices(dtype, tdtype, trans_B):
    """T.gemm on slices of larger shared buffers, at row and column offsets
    (as in testing/python/metal/test_metal_gemm_region_offsets.py), runs on
    DPAS and addresses the buffers' own axes."""
    M, N, K = 32, 32, 32
    a_off, b_off = (8, 16), (24, 8)
    kernel = tilelang.compile(
        _single_tile_gemm(M, N, K, dtype, T.float32, a_offset=a_off, b_offset=b_off, trans_B=trans_B), target="xpu", out_idx=[2]
    )
    assert "tl::dpas_m8n16k16(" in kernel.get_kernel_source()
    a = torch.randn(M + a_off[0], K + a_off[1]).to(tdtype)
    b = torch.randn(*((N + b_off[0], K + b_off[1]) if trans_B else (K + b_off[0], N + b_off[1]))).to(tdtype)
    a_tile = a[a_off[0] :, a_off[1] :].float()
    b_tile = b[b_off[0] :, b_off[1] :].float()
    expected = a_tile @ (b_tile.T if trans_B else b_tile)
    torch.testing.assert_close(kernel(a.xpu(), b.xpu()).cpu(), expected, atol=1e-2, rtol=1e-2)


def _pack_int4(values):
    """Pack int8 tensor ``values`` in -8..7 two per byte along the last
    dimension, the even element in the low nibble."""
    v = values.to(torch.int16) & 0xF
    return (v[..., ::2] | (v[..., 1::2] << 4)).to(torch.uint8).view(torch.int8)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("kw", [{}, {"trans_A": True}, {"trans_B": True}, {"trans_A": True, "trans_B": True}])
@pytest.mark.parametrize("BK", [64, 128])
@pytest.mark.parametrize("configs", [{}, SHARED_OPERANDS], ids=["global", "shared"])
def test_xpu_gemm_int4(kw, BK, configs):
    """Packed int4 operands: 2D block loads (A, B^T) or SLM block reads
    where the layout allows, per-element reads otherwise, exact results."""
    M, N, K = 256, 256, 512
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, BK, T.int4, accum=T.int32, **kw), target="xpu", out_idx=[2], pass_configs=configs)
    assert "tl::dpas_m8n16k64(" in kernel.get_kernel_source()
    a = torch.randint(-8, 8, (K, M) if kw.get("trans_A") else (M, K), dtype=torch.int8)
    b = torch.randint(-8, 8, (N, K) if kw.get("trans_B") else (K, N), dtype=torch.int8)
    ref = (a.t() if kw.get("trans_A") else a).int() @ (b.t() if kw.get("trans_B") else b).int()
    out = kernel(_pack_int4(a).to("xpu"), _pack_int4(b).to("xpu"))
    assert torch.equal(out.cpu(), ref)


def _tf32(x):
    """``x`` (fp32) as DPAS reads it as tf32: the low 13 mantissa bits dropped."""
    return (x.view(torch.int32) & ~0x1FFF).view(torch.float32)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "kw", [{}, {"trans_A": True}, {"trans_B": True}, {"trans_A": True, "trans_B": True}, {"a_regs": True}, {"b_regs": True}]
)
def test_xpu_gemm_tf32(kw):
    """tfloat32 operands (fp32 tensors) run on DPAS, which truncates them to
    tf32: the result matches a truncated reference far more closely than the
    fp32 product."""
    M, N, K = 256, 256, 256
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, T.tfloat32, **kw), target="xpu", out_idx=[2])
    assert "tl::dpas_m8n16k8(" in kernel.get_kernel_source()
    a = torch.randn((K, M) if kw.get("trans_A") else (M, K), device="xpu")
    b = torch.randn((N, K) if kw.get("trans_B") else (K, N), device="xpu")
    a_mat, b_mat = (a.t() if kw.get("trans_A") else a), (b.t() if kw.get("trans_B") else b)
    out = kernel(a, b).double()
    assert (out - _tf32(a_mat).double() @ _tf32(b_mat).double()).abs().max() < 1e-3
    assert (out - a_mat.double() @ b_mat.double()).abs().max() > 1e-2


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("trans_A,trans_B", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("offset", [0, 3])
def test_xpu_gemm_tf32_global(trans_A, trans_B, offset):
    """tfloat32 GEMM on global operands: 32-bit 2D block loads where they fit,
    per-element loads for A^T and for a base that is not 64-byte aligned."""
    M, N, K = 256, 256, 256
    kernel = tilelang.compile(_gemm_global(M, N, K, 128, 64, 16, T.tfloat32, T.float32, trans_A=trans_A, trans_B=trans_B), target="xpu")
    a = torch.randn(M * K + offset, device="xpu")[offset:].view((K, M) if trans_A else (M, K))
    b = torch.randn((N, K) if trans_B else (K, N), device="xpu")
    c = torch.empty(M, N, device="xpu")
    kernel(a, b, c)
    ref = _tf32(a.t() if trans_A else a).double() @ _tf32(b.t() if trans_B else b).double()
    assert (c.double() - ref).abs().max() < 1e-3


def test_xpu_gemm_tf32_codegen():
    """A tf32 8 x 8 A tile is what a 2D block load of 8-value rows gives each
    lane; B needs no VNNI packing. Plain float32 GEMMs keep FMA."""
    src = _lower_source(_gemm_global(256, 256, 256, 128, 64, 16, T.tfloat32, T.float32))
    assert "tl::dpas_m8n16k8(" in src
    assert "tl::block_load_2d<4, 8, 16, 1>" in src and "tl::block_load_2d<4, 16, 8, 1>" in src
    assert "block_load_2d_vnni" not in src
    assert "float A_local[" in src and "float B_local[" in src
    assert "tl::block_load_2d_transpose<8, 16>" in _lower_source(
        _gemm_global(256, 256, 256, 128, 64, 16, T.tfloat32, T.float32, trans_B=True)
    )
    assert "tl::dpas_" not in _lower_source(_gemm_global(256, 256, 256, 128, 64, 16, T.float32, T.float32))
    # An 8 x 8 transposed load of A^T is already the tf32 DPAS register.
    src = _lower_source(_gemm(256, 256, 256, 64, 64, 32, T.tfloat32, trans_A=True))
    assert "tl::block_load_2d_tf32_a_t(" in src and "tl::block_load_2d<4, 16, 8, 1>" in src
    # Kept in shared memory, A^T is stored K fastest so one block read gives
    # the register.
    src = _lower_source(_gemm(256, 256, 256, 64, 64, 32, T.tfloat32, trans_A=True), {"tl.xpu_gemm_global_operands": False})
    assert "tl::slm_block_read<uint32_t, 4>" in src and "tl::slm_block_read<uint32_t, 8>" in src


def _int4_values(packed, signed):
    """The logical int4 / uint4 values of a packed uint8 tensor (even element
    in the low nibble)."""
    v = torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2).to(torch.int32)
    return torch.where(v >= 8, v - 16, v) if signed else v


def _int4_copies(dtype, M=64, N=128):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), B: T.Tensor((M, N), dtype), G: T.Tensor((M, N // 2), dtype), S: T.Tensor((M, N), dtype)):
        with T.Kernel(1, threads=N):
            sh = T.alloc_shared((M, N), dtype)
            T.copy(A, sh)
            T.copy(sh, B)
            for i, j in T.Parallel(M, N // 2):
                G[i, j] = A[i, 2 * j + 1]
            # One element per thread: neighbouring threads store the two
            # nibbles of one byte.
            for i in T.serial(M):
                tx = T.get_thread_binding()
                S[i, tx] = A[i, N - 1 - tx]

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_xpu_int4_copies(dtype):
    """Packed int4 / uint4 in global and shared memory: vector copies, a
    strided gather, and scalar stores that share bytes across threads (a
    plain byte read-modify-write loses some of them on BMG)."""
    M, N = 64, 128
    kernel = tilelang.compile(_int4_copies(dtype, M, N), target="xpu")
    a = torch.randint(0, 256, (M, N // 2), dtype=torch.uint8, device="xpu")
    b, s = torch.zeros_like(a), torch.zeros_like(a)
    g = torch.zeros(M, N // 4, dtype=torch.uint8, device="xpu")
    kernel(a, b, g, s)
    values = _int4_values(a.cpu(), dtype == "int4")
    assert torch.equal(b.cpu(), a.cpu())
    assert torch.equal(_int4_values(g.cpu(), dtype == "int4"), values[:, 1::2])
    assert torch.equal(_int4_values(s.cpu(), dtype == "int4"), values.flip(1))


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_xpu_int4_compute(dtype):
    """int4 values convert to float, compute in 8 bits and wrap to 4 bits
    when cast back; T.fill packs a constant; a local array (one value per
    byte) round-trips them."""
    M, N = 64, 128
    signed = dtype == "int4"
    fill_value = 3 if signed else 9

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), F: T.Tensor((M, N), T.float32), W: T.Tensor((M, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(M, threads=128) as bx:
            for j in T.Parallel(N):
                F[bx, j] = T.Cast(T.float32, A[bx, j]) * 0.5
                W[bx, j] = T.Cast(dtype, T.Cast(T.int32, A[bx, j]) + 5)
            loc = T.alloc_local((N,), dtype)
            if T.get_thread_binding() == 0:
                for j in T.serial(N):
                    loc[j] = A[bx, j]
                for j in T.serial(N):
                    C[bx, j] = loc[N - 1 - j]

    @T.prim_func
    def fill(B: T.Tensor((M, N), dtype)):
        with T.Kernel(1, threads=128):
            T.fill(B, fill_value)

    a = torch.randint(0, 256, (M, N // 2), dtype=torch.uint8, device="xpu")
    f = torch.empty(M, N, device="xpu")
    w, c, filled = torch.zeros_like(a), torch.zeros_like(a), torch.zeros_like(a)
    tilelang.compile(main, target="xpu")(a, f, w, c)
    tilelang.compile(fill, target="xpu")(filled)
    values = _int4_values(a.cpu(), signed)
    wrapped = values + 5
    wrapped = (wrapped + 8) % 16 - 8 if signed else wrapped % 16
    assert torch.equal(f.cpu(), values.float() * 0.5)
    assert torch.equal(_int4_values(w.cpu(), signed), wrapped)
    assert torch.equal(_int4_values(c.cpu(), signed), values.flip(1))
    assert bool((_int4_values(filled.cpu(), signed) == fill_value).all())


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["int4", "uint4"])
def test_xpu_int4_reinterpret(dtype):
    """int4x8 <-> int32 reinterprets pack and unpack the nibbles."""

    @T.prim_func
    def main(A: T.Tensor((128,), dtype), W: T.Tensor((16,), T.int32), B: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=16):
            tx = T.get_thread_binding()
            W[tx] = T.reinterpret(A[tirx.Ramp(tx * 8, 1, 8)], "int32")
            B[tirx.Ramp(tx * 8, 1, 8)] = T.reinterpret(W[tx] ^ 0x11111111, f"{dtype}x8")

    kernel = tilelang.compile(main, target="xpu")
    a = torch.randint(0, 256, (64,), dtype=torch.uint8, device="xpu")
    w = torch.zeros(16, dtype=torch.int32, device="xpu")
    b = torch.zeros_like(a)
    kernel(a, w, b)
    assert torch.equal(w.cpu(), a.cpu().view(torch.int32))
    assert torch.equal(b.cpu(), a.cpu() ^ 0x11)


def test_xpu_int4_codegen():
    """Packed buffers move whole bytes with aligned vector accesses and single
    nibbles with tl::int4_load / tl::int4_store; shared buffers take half a
    byte per value."""
    src = _lower_source(_int4_copies("int4"))
    assert "signed char* __restrict__ A" in src
    assert "tl::int4_load_vec<true, 32>(" in src and "tl::int4_store_vec<32>(" in src
    assert "tl::int4_load<true>(" in src and "tl::int4_store(" in src
    assert "tl::slm_word<0>[256]" in src  # 64 x 128 int4 = 4 KB


def _cast_kernel(n, src, dst, per_thread):
    """dst[i] = cast(src[i]) for n elements, per_thread of them per work-item
    (vectorized when more than one)."""
    threads = 128

    @T.prim_func
    def main(A: T.Tensor((n,), src), B: T.Tensor((n,), dst)):
        with T.Kernel(n // (threads * per_thread), threads=threads) as bx:
            for i in T.Parallel(threads * per_thread):
                B[bx * threads * per_thread + i] = T.Cast(dst, A[bx * threads * per_thread + i])

    return main


def _fp8_test_values():
    """Every fp16 value and every bf16 value as float32, wide-range random
    values, and the boundaries of the fp8 formats."""
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    special = [
        0.0,
        -0.0,
        float("inf"),
        float("-inf"),
        float("nan"),
        448,
        464,
        464.1,
        480,
        57344,
        61440,
        61440.1,
        6,
        6.5,
        7,
        2.5,
        0.25,
        0.75,
    ]
    special += [2.0**-9, 2.0**-10, 3 * 2.0**-11, 2.0**-16, 2.0**-17, 3 * 2.0**-18, 2.0**-127, 2.0**-128, 1e-45]
    g = torch.Generator().manual_seed(0)
    random = torch.randn(1 << 16, generator=g) * torch.exp2(torch.randint(-140, 128, (1 << 16,), generator=g).float())
    x = torch.cat([bits.view(torch.float16).float(), bits.view(torch.bfloat16).float(), random, torch.tensor(special)])
    x = torch.cat([x, -x])
    return torch.cat([x, torch.zeros((-len(x)) % 1024)])


def _e8m0_reference(x):
    """cutlass float_ue8m0_t's conversion: the exponent rounded up unless x is a
    power of two, NaN and inf to 0xff, the sign ignored."""
    u = x.view(torch.int32)
    exp, mant = (u >> 23) & 0xFF, u & 0x7FFFFF
    up = (mant > 0) & (exp != 0xFE) & ~((exp == 0) & (mant <= 0x400000))
    return torch.where(exp == 0xFF, 0xFF, exp + up.int()).to(torch.uint8)


_E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1_reference(x):
    """Round to nearest even onto the e2m1 grid, saturating at 6 (cutlass's
    float_e2m1_t; NaN, which e2m1 cannot hold, gives 6 with its sign)."""
    a = x.abs().nan_to_num(nan=6.0).clamp(max=6.0)
    dist = (a[:, None] - _E2M1_VALUES[None, :]).abs()
    best = dist.min(1, keepdim=True).values
    ties = dist == best
    # On a tie, the even code (the one whose mantissa bit is 0).
    even = ties & (torch.arange(8) % 2 == 0)
    code = torch.where(even.any(1), even.int().argmax(1), ties.int().argmax(1))
    return (code | (torch.signbit(x).int() << 3)).to(torch.uint8)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("per_thread", [1, 8])
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_xpu_fp8_conversions(dtype, per_thread):
    """float32, float16 and bfloat16 to fp8 round to nearest even and saturate
    (inf too), NaN to 0x7f, as CUDA's backend; every fp8 value converts back
    exactly."""
    tdt = getattr(torch, dtype)
    fmax = torch.finfo(tdt).max
    x = _fp8_test_values()
    for src, tsrc in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        xs = x.to(tsrc)
        out = torch.empty(len(x), dtype=tdt, device="xpu")
        tilelang.compile(_cast_kernel(len(x), src, dtype, per_thread), target="xpu")(xs.to("xpu"), out)
        ref = xs.float().clamp(-fmax, fmax).to(tdt).view(torch.uint8)
        ref[xs.isnan()] = 0x7F
        got = out.view(torch.uint8).cpu()
        bad = (got != ref).nonzero().flatten()[:4].tolist()
        assert not bad, [(xs[i].item(), hex(got[i]), hex(ref[i])) for i in bad]
    codes = torch.arange(256, dtype=torch.int32).repeat(4).to(torch.uint8).view(tdt)
    for dst, tdst in (("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        out = torch.empty(1024, dtype=tdst, device="xpu")
        tilelang.compile(_cast_kernel(1024, dtype, dst, per_thread), target="xpu")(codes.to("xpu"), out)
        ref = codes.to(tdst)
        torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0, equal_nan=True)
        # (torch's float -> bfloat16 drops the sign of NaN, so NaNs are left out.)
        assert torch.equal(torch.signbit(out.cpu())[~ref.isnan()], torch.signbit(ref)[~ref.isnan()])


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("per_thread", [1, 8])
def test_xpu_e8m0_e2m1_conversions(per_thread):
    """float32 to float8_e8m0fnu rounds up to a power of two, and to
    float4_e2m1fn rounds to nearest even and saturates (cutlass); both convert
    back exactly. fp4 travels packed two per byte."""
    x = _fp8_test_values()
    out = torch.empty(len(x), dtype=torch.float8_e8m0fnu, device="xpu")
    tilelang.compile(_cast_kernel(len(x), "float32", "float8_e8m0fnu", per_thread), target="xpu")(x.to("xpu"), out)
    assert torch.equal(out.view(torch.uint8).cpu(), _e8m0_reference(x))

    codes = torch.arange(256, dtype=torch.int32).repeat(4).to(torch.uint8)
    back = torch.empty(1024, device="xpu")
    tilelang.compile(_cast_kernel(1024, "float8_e8m0fnu", "float32", per_thread), target="xpu")(
        codes.view(torch.float8_e8m0fnu).to("xpu"), back
    )
    ref = torch.where(codes == 0xFF, float("nan"), torch.exp2(codes.float() - 127))
    torch.testing.assert_close(back.cpu(), ref, rtol=0, atol=0, equal_nan=True)

    packed = torch.empty(len(x) // 2, dtype=torch.uint8, device="xpu")
    tilelang.compile(_cast_kernel(len(x), "float32", "float4_e2m1fn", per_thread), target="xpu")(x.to("xpu"), packed)
    ref = _e2m1_reference(x)
    assert torch.equal(packed.cpu(), ref[0::2] | (ref[1::2] << 4))

    nibbles = torch.arange(16, dtype=torch.int32).repeat(64).to(torch.uint8)
    back = torch.empty(1024, device="xpu")
    tilelang.compile(_cast_kernel(1024, "float4_e2m1fn", "float32", per_thread), target="xpu")(
        (nibbles[0::2] | (nibbles[1::2] << 4)).to("xpu"), back
    )
    ref = torch.cat([_E2M1_VALUES, -_E2M1_VALUES])[nibbles.long()]
    assert torch.equal(back.cpu(), ref) and torch.equal(torch.signbit(back.cpu()), torch.signbit(ref))


@tilelang.testing.requires_xpu
def test_xpu_fp4_copies():
    """Packed fp4 moves through global and shared memory like int4: vector
    copies, a strided gather, and per-thread nibble stores into shared bytes."""
    M, N = 64, 128
    kernel = tilelang.compile(_int4_copies("float4_e2m1fn", M, N), target="xpu")
    a = torch.randint(0, 256, (M, N // 2), dtype=torch.uint8, device="xpu")
    b, s = torch.zeros_like(a), torch.zeros_like(a)
    g = torch.zeros(M, N // 4, dtype=torch.uint8, device="xpu")
    kernel(a, b, g, s)
    nibbles = _int4_values(a.cpu(), False)
    assert torch.equal(b.cpu(), a.cpu())
    assert torch.equal(_int4_values(g.cpu(), False), nibbles[:, 1::2])
    assert torch.equal(_int4_values(s.cpu(), False), nibbles.flip(1))


def test_xpu_fp8_codegen():
    """fp8 and fp4 are the fp8.h structs; float8_e4m3 shares e4m3fn's, as on
    CUDA; e5m2's infinities are codes; round="rs" lowers to the fp8.h
    helpers, other rounding modes are rejected."""
    src = _lower_source(_cast_kernel(1024, "float32", "float8_e4m3", 8))
    assert "#include <tl_templates/xpu/fp8.h>" in src and "fp8_e4_t* __restrict__ B" in src
    src = _lower_source(_cast_kernel(1024, "float4_e2m1fn", "float32", 8))
    assert re.search(r"fp4_e2x(\d+) \w+ = __builtin_bit_cast\(fp4_e2x\1, tl::int4_load_vec<false, \1>\(", src)

    @T.prim_func
    def inf(B: T.Tensor((128,), "float8_e5m2")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = T.infinity("float8_e5m2")

    assert "fp8_e5_t::from_bits(0x7c)" in _lower_source(inf)

    @T.prim_func
    def rs(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float8_e4m3fn")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = T.cast(A[i], "float8_e4m3fn", round="rs", rbits=T.uint32(7))

    assert "fp8_e4_t::from_bits(tl::f32_to_e4m3_rs<false>(" in _lower_source(rs)

    @T.prim_func
    def rz(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float8_e4m3fn")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = T.cast(A[i], "float8_e4m3fn", round="rz")

    with pytest.raises(Exception, match="round 'rz' is not supported for a cast from float32 to float8_e4m3fn"):
        _lower_source(rz)


def _rs_per_element(M, dtype, src_dtype="float32", round="rs", sat=True):
    """B = A cast to dtype with stochastic rounding, one rbits word per element."""

    @T.prim_func
    def main(A: T.Tensor((M,), src_dtype), R: T.Tensor((M,), "uint32"), B: T.Tensor((M,), dtype)):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                rbits = R[bx * 128 + i] if round == "rs" else None
                B[bx * 128 + i] = T.cast(A[bx * 128 + i], dtype, round=round, sat=sat, rbits=rbits)

    return main


def _rs_shared_word(M, dtype, word):
    """A vectorized stochastically rounded cast whose lanes share one rbits word."""

    @T.prim_func
    def main(A: T.Tensor((M,), "float32"), B: T.Tensor((M,), dtype)):
        with T.Kernel(1, threads=32):
            A_local = T.alloc_fragment((M,), "float32")
            B_local = T.alloc_fragment((M,), dtype)
            T.copy(A, A_local)
            for i in T.Parallel(M):
                B_local[i] = T.cast(A_local[i], dtype, round="rs", rbits=T.uint32(word))
            T.copy(B_local, B)

    return main


def _rs_reference(a, rbits, dtype):
    """PTX cvt.rs.satfinite.{f16,bf16}.f32 on float32 array a and per-lane random
    bits: rbits is added to the dropped mantissa bits (13 for float16, at the
    top of what a subnormal drops; 16 for bfloat16), a carry rounds away from
    zero, overflow saturates and NaN becomes 0x7fff. Returns the uint16 codes."""
    bits = a.view(np.uint32).astype(np.uint64)
    rbits = rbits.astype(np.uint64)
    sign = (bits >> 16) & 0x8000
    magnitude = bits & 0x7FFFFFFF
    if dtype == "bfloat16":
        code = np.minimum((magnitude + (rbits & 0xFFFF)) >> 16, 0x7F7F)
    else:
        rbits = rbits & 0x1FFF
        exponent = (magnitude >> 23).astype(np.int64)
        normal = np.minimum((magnitude - (112 << 23) + rbits) >> 13, 0x7BFF)
        shift = np.clip(113 - exponent, 0, 63).astype(np.uint64)
        scaled = np.where(shift < 32, ((magnitude & 0x7FFFFF) | 0x800000) >> shift, 0)
        code = np.where(exponent >= 113, normal, (scaled + rbits) >> 13)
    return np.where(magnitude > 0x7F800000, 0x7FFF, sign | code).astype(np.uint16)


def test_xpu_stochastic_round_source():
    """round="rs" from float32 to float16 / bfloat16 lowers to the tl helpers;
    vector lanes take alternate halves of a shared rbits word, as CUDA's
    packed cvt.rs; sat=False and other rounded casts are rejected."""
    for dtype, helper in (("float16", "tl::cvt_f32_to_f16_rs("), ("bfloat16", "tl::cvt_f32_to_bf16_rs(")):
        assert helper in _lower_source(_rs_per_element(1024, dtype))
        src = _lower_source(_rs_shared_word(256, dtype, 0x12345678))
        assert re.search(re.escape(helper) + r"[^;]*>> 16\)", src) and "__builtin_convertvector" not in src
        with pytest.raises(Exception, match="sat=false is not supported for stochastic rounding"):
            _lower_source(_rs_per_element(1024, dtype, sat=False))
        with pytest.raises(Exception, match=f"round 'rs' is not supported for a cast from float64 to {dtype}"):
            _lower_source(_rs_per_element(1024, dtype, src_dtype="float64"))
        with pytest.raises(Exception, match=f"round 'rz' is not supported for a cast from float32 to {dtype}"):
            _lower_source(_rs_per_element(1024, dtype, round="rz"))


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_xpu_stochastic_round(dtype):
    """Stochastic rounding gives PTX cvt.rs.satfinite's codes for every class of
    float (random bit patterns, values around float16's subnormals, inf, NaN,
    signed zero, the overflow boundary), and averages to the rounded value."""
    rng = np.random.default_rng(0)
    M = 1 << 20
    a = rng.integers(0, 2**32, M, dtype=np.uint64).astype(np.uint32).view(np.float32).copy()
    a[:8] = [np.nan, np.inf, -np.inf, 0.0, -0.0, 65504.0, 65520.0, 3e38]
    a[8 : 8 + 65536] = rng.standard_normal(65536) * np.exp2(rng.integers(-30, 20, 65536))
    rbits = rng.integers(0, 2**32, M, dtype=np.uint64).astype(np.uint32)
    kernel = tilelang.compile(_rs_per_element(M, dtype), target="xpu", out_idx=[2])

    def run(a, rbits):
        r = torch.from_numpy(rbits.view(np.int32)).xpu().view(torch.uint32)
        return kernel(torch.from_numpy(a).xpu(), r).cpu().view(torch.uint16).numpy()

    np.testing.assert_array_equal(run(a, rbits), _rs_reference(a, rbits, dtype))

    # Lanes of a vectorized cast alternate between the word's two halves.
    word = 0xFEDC1234
    a = rng.standard_normal(256).astype(np.float32)
    shared = tilelang.compile(_rs_shared_word(256, dtype, word), target="xpu", out_idx=[1])
    halves = np.where(np.arange(256) % 2 == 0, word & 0xFFFF, word >> 16)
    out = shared(torch.from_numpy(a).xpu()).cpu().view(torch.uint16).numpy()
    np.testing.assert_array_equal(out, _rs_reference(a, halves, dtype))

    # Unbiased: x lies a quarter + a sixteenth of an ulp above 1.
    ulp = 2.0**-10 if dtype == "float16" else 2.0**-7
    x = np.float32(1 + ulp * (0.25 + 0.0625))
    a = np.full(M, x, np.float32)
    mean = run(a, rbits).view(np.float16 if dtype == "float16" else np.uint16)
    values = mean.astype(np.float32) if dtype == "float16" else (mean.astype(np.uint32) << 16).view(np.float32)
    assert abs(values.mean() - x) < ulp * 0.01


# (mantissa bits, exponent bias, largest finite value or None, sign bit) of
# the formats a float64 or wide integer narrows to through float.
_NARROW_FORMATS = {
    "bfloat16": (7, 127, None, 15),
    "float8_e4m3fn": (3, 7, 448.0, 7),
    "float8_e5m2": (2, 15, 57344.0, 7),
    "float4_e2m1fn": (1, 1, 6.0, 3),
}


def _round_once_reference(values, dtype):
    """The codes of exact (Fraction) values rounded once to dtype: nearest
    even, saturating at the largest finite value; e8m0 rounds up to a power
    of two."""
    from fractions import Fraction

    codes = []
    for v in values:
        v = Fraction(v)
        if dtype == "float8_e8m0fnu":
            k = 0
            while Fraction(2) ** k < v:
                k += 1
            while Fraction(2) ** (k - 1) >= v:
                k -= 1
            codes.append(min(max(k + 127, 0), 0xFE))
            continue
        mant, bias, largest, sign_bit = _NARROW_FORMATS[dtype]
        a = abs(v)
        if largest is not None and a >= largest:
            rounded = Fraction(largest)
        else:
            e = 1 - bias
            while a >= Fraction(2) ** (e + 1):
                e += 1
            step = Fraction(2) ** (e - mant)
            n, r = divmod(a, step)
            n = int(n) + (1 if r > step / 2 or (r == step / 2 and n % 2) else 0)
            rounded = n * step
        if dtype == "bfloat16":
            code = int(np.array(float(rounded), np.float32).view(np.uint32)) >> 16
        else:
            e2 = 0 if rounded < Fraction(2) ** (1 - bias) else 1
            while rounded >= Fraction(2) ** (e2 - bias + 1):
                e2 += 1
            if e2 == 0:
                code = int(rounded / Fraction(2) ** (1 - bias - mant))
            else:
                code = (e2 << mant) | int((rounded / Fraction(2) ** (e2 - bias) - 1) * 2**mant)
        codes.append(code | ((1 << sign_bit) if v < 0 else 0))
    return np.array(codes)


def _narrow_inputs(rng, dtype, src):
    """Values within dtype's range: format midpoints (exact ties, and a
    hair above and below them) and random values; integers for integer
    sources."""
    if src.startswith("int"):
        bits = 31 if src == "int32" else 62
        base = [2**25 + 2**17 + 1, 2**25 + 2**17 - 1, 2**25 + 2**17, 2**25 + 3 * 2**17, (2**24 + 1) * 4 + 1]
        base += rng.integers(-(2**bits), 2**bits, 251, dtype=np.int64).tolist()
        if dtype != "bfloat16":
            base = [abs(b) for b in base] if dtype == "float8_e8m0fnu" else base
        return [b if src == "int64" else max(min(b, 2**31 - 1), -(2**31)) for b in base]
    if dtype == "float8_e8m0fnu":
        values = [2.0 * (1 + 2**-40), 2.0, 2.0 * (1 - 2**-40), 3.0 * 2**-100, 2.0**-126 * (1 + 2**-45)]
        return values + (np.exp2(rng.uniform(-120, 120, 251))).tolist()
    mant, bias, largest, _ = _NARROW_FORMATS[dtype]
    values = []
    for e in range(1 - bias, (int(np.log2(largest)) if largest else 120)):
        mid = 2.0**e * (1 + 2.0**-mant * (rng.integers(0, 2**mant) + 0.5))
        values += [mid, mid * (1 + 2**-40), mid * (1 - 2**-40), -mid * (1 + 2**-41)]
    values += [2.0 ** (1 - bias - mant) * 0.5 * (1 + 2**-40), 2.0 ** (1 - bias - mant) * 1.5]
    hi = largest if largest else 2.0**100
    values += (rng.uniform(-1, 1, 64) * np.exp2(rng.uniform(-bias - mant, np.log2(hi), 64))).tolist()
    return values[:256] + [0.0] * max(0, 256 - len(values))


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn", "float8_e5m2", "float4_e2m1fn", "float8_e8m0fnu"])
@pytest.mark.parametrize("src", ["float64", "int32", "int64"])
def test_xpu_narrow_cast_rounds_once(dtype, src):
    """float64 and 32- / 64-bit integers convert to bfloat16, fp8, fp4 and
    e8m0 with one rounding, as CUDA's direct conversions do: through a
    round-to-odd float, not a rounded one (1.25 + 2^-40 is 1.5 in e2m1, not
    1.0), in scalar and vectorized casts."""
    if src != "float64" and dtype not in ("bfloat16", "float8_e8m0fnu"):
        pytest.skip("integers beyond 2^24 saturate the fp8 / fp4 formats")
    rng = np.random.default_rng(7)
    values = _narrow_inputs(rng, dtype, src)
    n = len(values)
    n = (n + 255) // 256 * 256
    values = values + [0] * (n - len(values))
    expected = _round_once_reference(values, dtype)
    a = torch.tensor(values, dtype=getattr(torch, src))
    for vectorize in (True, False):

        @T.prim_func
        def main(A: T.Tensor((n,), src), B: T.Tensor((n,), dtype)):
            with T.Kernel(n // 256, threads=128) as bx:
                for i in T.Parallel(256):
                    B[bx * 256 + i] = T.Cast(dtype, A[bx * 256 + i])

        kernel = tilelang.compile(main, target="xpu", pass_configs={"tirx.disable_vectorize": not vectorize})
        assert "(float)(A" not in kernel.get_kernel_source()
        if dtype == "float4_e2m1fn":
            out = torch.zeros(n // 2, dtype=torch.uint8, device="xpu")
            kernel(a.xpu(), out)
            codes = _int4_values(out.cpu(), False).numpy()
        else:
            width = torch.uint16 if dtype == "bfloat16" else torch.uint8
            out = torch.zeros(n, dtype=width, device="xpu")
            kernel(a.xpu(), out.view(getattr(torch, dtype)))
            codes = out.cpu().numpy().astype(np.int64)
        np.testing.assert_array_equal(codes, expected, err_msg=f"vectorize={vectorize}")


# (mantissa bits, exponent bias, largest finite value and its code, NaN's
# code, sign bit) of the stochastically rounded fp8 / fp4 formats.
_RS_SMALL_FORMATS = {
    "float8_e4m3fn": (3, 7, 448.0, 0x7E, 0x7F, 7),
    "float8_e5m2": (2, 15, 57344.0, 0x7B, 0x7F, 7),
    "float4_e2m1fn": (1, 1, 6.0, 0x7, 0x7, 3),
}


def _rs_small_random_bits(rbits, dtype, high):
    """The 16 random bits PTX cvt.rs.satfinite.{e4m3x4,e5m2x4,e2m1x4} gives an
    a / b lane (high) or an e / f lane."""
    rbits = rbits.astype(np.uint64)
    if dtype != "float4_e2m1fn":
        return (rbits >> 16) & 0xFFFF if high else rbits & 0xFFFF
    if high:
        return (((rbits >> 24) & 0xFF) << 8) | ((rbits >> 8) & 0xFF)
    return (((rbits >> 16) & 0xFF) << 8) | (rbits & 0xFF)


def _rs_small_reference(a, r16, dtype):
    """Stochastic rounding of float32 a to fp8 / fp4 with 16 random bits per
    lane, from the value grid: the 16 highest bits of a's fraction of a step
    above the grid point below it, plus the random bits, carry to the next
    point; beyond the largest value saturates, NaN gives NaN's code."""
    mant, bias, largest, max_code, nan_code, sign_bit = _RS_SMALL_FORMATS[dtype]
    values = {}
    for code in range(max_code + 1):
        e, m = code >> mant, code & ((1 << mant) - 1)
        values[(m * 2.0 ** (1 - bias - mant)) if e == 0 else (1 + m / 2**mant) * 2.0 ** (e - bias)] = code
    with np.errstate(invalid="ignore"):  # signaling NaN bit patterns
        x = a.astype(np.float64)
    finite = np.isfinite(x) & (np.abs(x) < largest)
    ax = np.where(finite, np.abs(x), 0.0)
    _, exp = np.frexp(np.where(ax > 0, ax, 1.0))
    step = np.exp2(np.maximum(exp - 1, 1 - bias) - mant)
    below = np.floor(ax / step)
    up = np.floor((ax / step - below) * 65536) + r16.astype(np.float64) >= 65536
    rounded = np.where(finite, (below + up) * step, largest)
    codes = np.array([values[v] for v in rounded.tolist()], dtype=np.uint8)
    codes |= (np.signbit(x).astype(np.uint8) << sign_bit).astype(np.uint8)
    return np.where(np.isnan(x), nan_code, codes).astype(np.uint8)


def _rs_small_inputs(rng, M, dtype):
    """Random float32 bit patterns, values around the format's subnormals and
    largest value, and the special values."""
    mant, bias, largest = _RS_SMALL_FORMATS[dtype][:3]
    a = rng.integers(0, 2**32, M, dtype=np.uint64).astype(np.uint32).view(np.float32).copy()
    a[:8] = [np.nan, np.inf, -np.inf, 0.0, -0.0, largest, np.nextafter(np.float32(largest), np.float32(np.inf)), -3e38]
    near = rng.standard_normal(M // 2) * np.exp2(rng.integers(-bias - mant - 2, int(np.log2(largest)) + 2, M // 2))
    a[8 : 8 + M // 2] = near.astype(np.float32)
    return a


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", list(_RS_SMALL_FORMATS))
def test_xpu_stochastic_round_fp8_fp4(dtype):
    """round="rs" to fp8 / fp4 gives the codes of PTX
    cvt.rs.satfinite.{e4m3x4,e5m2x4,e2m1x4}: a scalar cast takes the e / f
    random bits of its word; lanes 2 and 3 of each four of a vectorized cast
    take the a / b bits; the rounding is unbiased."""
    rng = np.random.default_rng(1)
    M = 1 << 18
    a = _rs_small_inputs(rng, M, dtype)
    rbits = rng.integers(0, 2**32, M, dtype=np.uint64).astype(np.uint32)
    kernel = tilelang.compile(_rs_per_element(M, dtype), target="xpu", out_idx=[2])
    assert "_rs<false>(" in kernel.get_kernel_source()

    def codes(out):
        # fp4 is packed two per byte in global memory.
        out = out.cpu().view(torch.uint8)
        return (_int4_values(out, False).to(torch.uint8) if dtype == "float4_e2m1fn" else out).numpy()

    def run(a, rbits):
        r = torch.from_numpy(rbits.view(np.int32)).xpu().view(torch.uint32)
        return codes(kernel(torch.from_numpy(a).xpu(), r))

    expected = _rs_small_reference(a, _rs_small_random_bits(rbits, dtype, False), dtype)
    np.testing.assert_array_equal(run(a, rbits), expected)

    word = 0xFEDC1234
    a = rng.standard_normal(256).astype(np.float32)
    shared = tilelang.compile(_rs_shared_word(256, dtype, word), target="xpu", out_idx=[1])
    src = shared.get_kernel_source()
    assert "_rs<true>(" in src and "_rs<false>(" in src, src
    high = np.arange(256) % 4 >= 2
    words = np.full(256, word, np.uint32)
    r16 = np.where(high, _rs_small_random_bits(words, dtype, True), _rs_small_random_bits(words, dtype, False))
    out = codes(shared(torch.from_numpy(a).xpu()))
    np.testing.assert_array_equal(out, _rs_small_reference(a, r16, dtype))

    # Unbiased: 1.3 is between two grid points of every format.
    mean = run(np.full(M, 1.3, np.float32), rbits)
    mant, bias = _RS_SMALL_FORMATS[dtype][:2]
    step = 2.0**-mant
    lo = _rs_small_reference(np.array([1.3], np.float32), np.zeros(1, np.uint64), dtype)[0]
    p_up = np.mean(mean != lo)
    assert abs(1 + (np.floor(0.3 / step) + p_up) * step - np.float32(1.3)) < step * 0.01


def test_xpu_stochastic_round_fp8_fp4_rejects():
    """sat=False and non-float32 sources are rejected, as on CUDA."""
    with pytest.raises(Exception, match="sat=false is not supported for stochastic rounding f32 -> float8_e4m3fn"):
        _lower_source(_rs_per_element(1024, "float8_e4m3fn", sat=False))
    with pytest.raises(Exception, match="round 'rs' is not supported for a cast from float16 to float4_e2m1fn"):
        _lower_source(_rs_per_element(1024, "float4_e2m1fn", src_dtype="float16"))


_IEEE_OPS = ("add", "sub", "mul", "fmaf", "fdiv", "frcp", "fsqrt", "frsqrt", "fma", "fmul")


def _ieee_ops_kernel(M, dtype, mode, ops, abs_roots=True):
    """Out[k] = op k of (A, B, C) with the rounding mode, for each op in ops.
    Square roots take |A| unless abs_roots is False."""

    def apply(op, x, y, z):
        if op == "fma":
            return T.fma(x, y, z)
        if op == "fmul":
            return T.fmul(x, y)
        if op == "frsqrt":
            return T.ieee_frsqrt(T.abs(x) if abs_roots else x)
        if op == "fsqrt":
            return T.ieee_fsqrt(T.abs(x) if abs_roots else x, mode)
        if op == "frcp":
            return T.ieee_frcp(x, mode)
        if op == "fmaf":
            return T.ieee_fmaf(x, y, z, mode)
        return getattr(T, f"ieee_{op}")(x, y, mode)

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), B: T.Tensor((M,), dtype), C: T.Tensor((M,), dtype), Out: T.Tensor((len(ops), M), dtype)):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                for k, op in enumerate(ops):
                    Out[k, bx * 128 + i] = apply(op, A[bx * 128 + i], B[bx * 128 + i], C[bx * 128 + i])

    return main


# Positive finite values of each type, ordered by their bit patterns.
_IEEE_GRID = {
    "float16": (np.float16, np.uint16, 0x7BFF),
    "bfloat16": (np.float32, np.uint32, 0x7F7F),
    "float32": (np.float32, np.uint32, 0x7F7FFFFF),
    "float64": (np.float64, np.uint64, 0x7FEFFFFFFFFFFFFF),
}


def _ieee_value(bits, dtype):
    t, u, _ = _IEEE_GRID[dtype]
    if dtype == "bfloat16":
        return float(np.array([bits << 16], np.uint32).view(np.float32)[0])
    return float(np.array([bits], u).view(t)[0])


def _ieee_bits(x, dtype):
    t, u, top = _IEEE_GRID[dtype]
    with np.errstate(over="ignore"):
        b = int(np.array([x], t).view(u)[0])
    return min(b >> 16 if dtype == "bfloat16" else b, top)


def _ieee_round(cmp, approx, mode, dtype):
    """Rounds the exact value v to dtype in the mode, from cmp(q) = sign(v - q)
    and an estimate of v."""
    from fractions import Fraction

    s0 = cmp(Fraction(0))
    if s0 == 0:
        return 0.0
    if s0 < 0:  # round -v with the directed modes mirrored
        mirrored = {"ru": "rd", "rd": "ru"}.get(mode, mode)
        return -_ieee_round(lambda q: -cmp(-q), -approx, mirrored, dtype)
    top = _IEEE_GRID[dtype][2]
    val = lambda b: Fraction(_ieee_value(b, dtype))  # noqa: E731
    b = _ieee_bits(abs(approx), dtype)
    while b > 0 and cmp(val(b)) < 0:
        b -= 1
    while b < top and cmp(val(b + 1)) >= 0:
        b += 1
    if cmp(val(b)) == 0:
        return _ieee_value(b, dtype)
    if b == top:  # v is above the largest finite value
        overflow = mode == "ru" or (mode == "rn" and cmp(val(top) + (val(top) - val(top - 1)) / 2) >= 0)
        return np.inf if overflow else _ieee_value(top, dtype)
    if mode in ("rd", "rz"):
        return _ieee_value(b, dtype)
    if mode == "ru":
        return _ieee_value(b + 1, dtype)
    s = cmp((val(b) + val(b + 1)) / 2)
    return _ieee_value(b + 1 if s > 0 or (s == 0 and b % 2) else b, dtype)


def _ieee_reference(op, mode, dtype, a, b, c):
    """The correctly rounded result of op on finite a, b, c, or None where it
    is not a finite real number."""
    from fractions import Fraction as F

    sgn = lambda x: (x > 0) - (x < 0)  # noqa: E731
    if op in ("fsqrt", "frsqrt"):
        a = abs(a)
    fa, fb, fc = F(a), F(b), F(c)
    if (op == "fdiv" and b == 0) or (op == "frcp" and a == 0) or (op == "frsqrt" and a == 0):
        return None
    if op == "fsqrt":
        if a == 0:
            return 0.0
        return _ieee_round(lambda q: 1 if q < 0 else sgn(fa - q * q), np.sqrt(a), mode, dtype)
    if op == "frsqrt":
        return _ieee_round(lambda q: 1 if q <= 0 else sgn(1 - q * q * fa), 1 / np.sqrt(a), "rn", dtype)
    v = {"add": fa + fb, "sub": fa - fb, "mul": fa * fb, "fmul": fa * fb, "fmaf": fa * fb + fc, "fma": fa * fb + fc}.get(op)
    if v is None:
        v = fa / fb if op == "fdiv" else 1 / fa
    try:
        approx = float(v)
    except OverflowError:
        approx = sgn(v) * np.inf
    return _ieee_round(lambda q: sgn(v - q), approx, "rn" if op in ("fma", "fmul") else mode, dtype)


def _ieee_inputs(dtype, M, rng):
    """Random finite inputs: random bit patterns, values close in magnitude
    (cancellation), and values whose products and quotients are subnormal."""
    t, u, top = _IEEE_GRID[dtype]
    nbits = 16 if dtype == "bfloat16" else np.dtype(u).itemsize * 8
    bits = rng.integers(0, top + 1, (3, M), dtype=np.uint64)
    sign = rng.integers(0, 2, (3, M), dtype=np.uint64) << np.uint64(nbits - 1)
    bits = (bits | sign).astype(u)
    x = (bits.astype(np.uint32) << 16).view(np.float32) if dtype == "bfloat16" else bits.view(t)
    x = x.astype(np.float64)
    if dtype in ("float32", "float64"):
        small = -140 if dtype == "float32" else -1060
        q = M // 4
        x[:, q : 2 * q] = rng.standard_normal((3, q)) * np.exp2(rng.integers(-24, 24, (3, q)))
        x[1, q : 2 * q] = x[0, q : 2 * q] * (1 + rng.standard_normal(q) * 1e-6)
        x[0, 2 * q : 3 * q] = rng.standard_normal(q) * np.exp2(rng.integers(small, small + 30, q))
        x = x.astype(t).astype(np.float64)
    return x


def test_xpu_ieee_math_source():
    """T.ieee_* take their rounding mode as a template argument of the tl
    helpers; T.fma / T.fmul round to nearest; T.fast_rcp, T.round ties-away
    and T.pow with an integer exponent lower to tl helpers; rounding modes and
    dtypes without an implementation are rejected."""
    src = _lower_source(_ieee_ops_kernel(256, "float32", "rz", _IEEE_OPS))
    for name in ("add", "sub", "mul", "fmaf", "fdiv", "frcp", "fsqrt"):
        assert f"tl::ieee_{name}<tl::Round::rz>(" in src, name
    assert "tl::ieee_frsqrt<tl::Round::rn>(" in src
    assert src.count("tl::ieee_fmaf<tl::Round::rn>(") == 1 and "tl::ieee_mul<tl::Round::rn>(" in src

    @T.prim_func
    def misc(A: T.Tensor((128,), "float32"), B: T.Tensor((3, 128), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[0, i] = T.fast_rcp(A[i])
                B[1, i] = T.round(A[i], "ties-away-from-zero")
                B[2, i] = T.pow(A[i], 3)

    src = _lower_source(misc)
    assert "tl::fast_rcp(" in src and "tl::round_ties_away(" in src and "tl::pow_of_int<3>(" in src

    for dtype in ("float16", "bfloat16"):
        with pytest.raises(Exception, match="Only rounding mode 'rn' is available for half precision"):
            _lower_source(_ieee_ops_kernel(256, dtype, "ru", ("add",)))
    with pytest.raises(Exception, match="frsqrt is not supported for float64"):
        _lower_source(_ieee_ops_kernel(256, "float64", "rn", ("frsqrt",)))
    with pytest.raises(Exception, match="T.fast_rcp supports float32 only"):

        @T.prim_func
        def rcp64(A: T.Tensor((128,), "float64"), B: T.Tensor((128,), "float64")):
            with T.Kernel(1, threads=128):
                for i in T.Parallel(128):
                    B[i] = T.fast_rcp(A[i])

        _lower_source(rcp64)
    with pytest.raises(Exception, match="T.ieee_add needs floating-point operands"):
        _lower_source(_ieee_ops_kernel(256, "int32", "rn", ("add",)))


_IEEE_CASES = [(d, m) for d in ("float32", "float64") for m in ("rn", "rz", "ru", "rd")] + [("float16", "rn"), ("bfloat16", "rn")]


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,mode", _IEEE_CASES)
def test_xpu_ieee_math(dtype, mode):
    """T.ieee_* give the correctly rounded result in each rounding mode,
    including subnormal results, which BMG's float32 arithmetic flushes, and
    T.fma / T.fmul round to nearest even."""
    ops = tuple(op for op in _IEEE_OPS if not (op == "frsqrt" and dtype == "float64"))
    M = 1024
    x = _ieee_inputs(dtype, M, np.random.default_rng(_IEEE_CASES.index((dtype, mode))))
    a, b, c = (torch.tensor(v, dtype=torch.float64).to(getattr(torch, dtype)).xpu() for v in x)
    kernel = tilelang.compile(_ieee_ops_kernel(M, dtype, mode, ops), target="xpu", out_idx=[3])
    out = kernel(a, b, c).double().cpu().numpy()
    for k, op in enumerate(ops):
        for i in range(M):
            want = _ieee_reference(op, mode, dtype, *x[:, i])
            if want is not None:
                assert out[k, i] == want, (op, mode, dtype, *x[:, i].tolist(), out[k, i], want)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_xpu_ieee_special_values(dtype):
    """Infinities, NaN, signed zeros and overflow in each rounding mode: an
    exact zero sum is -0 when rounding down, overflow goes to the largest
    finite value when rounding toward it."""
    big = float(np.finfo(dtype).max)
    nan, inf = np.nan, np.inf
    # (op, mode, a, b, c, expected)
    cases = [
        ("fdiv", "rn", 1.0, 0.0, 0.0, inf),
        ("fdiv", "rz", -1.0, 0.0, 0.0, -inf),
        ("fdiv", "rn", 0.0, 0.0, 0.0, nan),
        ("fdiv", "ru", inf, 2.0, 0.0, inf),
        ("frcp", "rn", -0.0, 0.0, 0.0, -inf),
        ("frcp", "rd", inf, 0.0, 0.0, 0.0),
        ("add", "rn", inf, -inf, 0.0, nan),
        ("add", "rn", 1.0, -1.0, 0.0, 0.0),
        ("add", "rd", 1.0, -1.0, 0.0, -0.0),
        ("sub", "rd", 2.0, 2.0, 0.0, -0.0),
        ("sub", "ru", -0.0, 0.0, 0.0, -0.0),
        ("fmaf", "rd", 1.0, 1.0, -1.0, -0.0),
        ("fmaf", "rz", 1.0, 1.0, -1.0, 0.0),
        ("fmaf", "rn", nan, 1.0, 1.0, nan),
        ("mul", "rn", big, 2.0, 0.0, inf),
        ("mul", "ru", big, 2.0, 0.0, inf),
        ("mul", "rz", big, 2.0, 0.0, big),
        ("mul", "rd", big, 2.0, 0.0, big),
        ("mul", "ru", -big, 2.0, 0.0, -big),
        ("mul", "rd", -big, 2.0, 0.0, -inf),
        ("add", "rz", big, big, 0.0, big),
        ("fsqrt", "rn", -1.0, 0.0, 0.0, nan),
        ("fsqrt", "rd", -0.0, 0.0, 0.0, -0.0),
        ("fsqrt", "ru", inf, 0.0, 0.0, inf),
    ]
    if dtype == "float32":
        cases += [("frsqrt", "rn", 0.0, 0.0, 0.0, inf), ("frsqrt", "rn", -1.0, 0.0, 0.0, nan), ("frsqrt", "rn", 4.0, 0.0, 0.0, 0.5)]
    ops = tuple(dict.fromkeys(case[0] for case in cases))
    for mode in ("rn", "rz", "ru", "rd"):
        chosen = [case for case in cases if case[1] == mode]
        x = np.array([case[2:5] for case in chosen], dtype).T.copy()
        kernel = tilelang.compile(_ieee_ops_kernel(128, dtype, mode, ops, abs_roots=False), target="xpu", out_idx=[3])
        a, b, c = (torch.from_numpy(np.resize(v, 128)).xpu() for v in x)
        out = kernel(a, b, c).cpu().numpy()
        for i, (op, _, *args, want) in enumerate(chosen):
            got = out[ops.index(op), i]
            ok = np.isnan(got) if np.isnan(want) else got == want and np.signbit(got) == np.signbit(want)
            assert ok, (op, mode, *args, got, want)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float64"])
def test_xpu_round_ties_away_pow_fast_rcp(dtype):
    """T.round ties-away rounds halves away from zero, T.pow with an integer
    exponent multiplies as CUDA's pow_of_int does, and T.fast_rcp (float32
    only, as on CUDA) is within a few ulps of 1 / x."""
    M = 4096
    fast = dtype == "float32"

    @T.prim_func
    def main(A: T.Tensor((M,), dtype), B: T.Tensor((3, M), dtype)):
        with T.Kernel(T.ceildiv(M, 128), threads=128) as bx:
            for i in T.Parallel(128):
                B[0, bx * 128 + i] = T.round(A[bx * 128 + i], "ties-away-from-zero")
                B[1, bx * 128 + i] = T.pow(A[bx * 128 + i], 3)
                if fast:
                    B[2, bx * 128 + i] = T.fast_rcp(A[bx * 128 + i])

    rng = np.random.default_rng(1)
    x = rng.standard_normal(M) * 100
    x[: M // 4] = rng.integers(-200, 200, M // 4) + 0.5  # ties
    x[M // 4 : M // 4 + 4] = [0.49999997, -2.5, 0.0, -0.0]
    a = torch.tensor(x, dtype=getattr(torch, dtype))
    kernel = tilelang.compile(main, target="xpu", out_idx=[1])
    out = kernel(a.xpu()).cpu()
    xa = a.double()
    torch.testing.assert_close(out[0].double(), torch.sign(xa) * torch.floor(xa.abs() + 0.5), rtol=0, atol=0)
    torch.testing.assert_close(out[1], a * a * a, rtol=0, atol=0)
    if fast:
        nonzero = xa != 0
        rel = (out[2].double() * xa - 1).abs()[nonzero]
        assert rel.max() <= 4 * torch.finfo(torch.float32).eps, rel.max()
        assert torch.equal(out[2][~nonzero], 1 / a[~nonzero])  # +-inf


def _binary_math_kernel(op, dtype, rhs_dtype, N=128, rhs=None):
    fn = getattr(T, op)

    @T.prim_func
    def main(A: T.Tensor((N,), dtype), C: T.Tensor((N,), rhs_dtype), B: T.Tensor((N,), dtype)):
        with T.Kernel(1, threads=N):
            i = T.get_thread_binding()
            B[i] = fn(A[i], C[i] if rhs is None else rhs)

    return main


def test_xpu_binary_math_mixed_operands_source():
    """A float32 (or constant) second operand of a half or bfloat16 atan2,
    hypot, copysign or nextafter is passed as float32, not rounded to the
    first operand's type; CUDA source kernels and non-float clamp_symmetric
    are rejected."""
    for op in ("atan2", "hypot", "copysign", "nextafter"):
        src = _lower_source(_binary_math_kernel(op, "float16", "float32"))
        assert re.search(rf"tl::{op}\(A\[[^\]]*\], C\[", src), (op, src)

    with pytest.raises(Exception, match="T.clamp_symmetric requires float16, bfloat16, or float32"):

        @T.prim_func
        def clamp_int(A: T.Tensor((128,), "int32"), B: T.Tensor((128,), "int32")):
            with T.Kernel(1, threads=128):
                for i in T.Parallel(128):
                    B[i] = T.clamp_symmetric(A[i], 3)

        _lower_source(clamp_int)

    import tilelang.language as TL

    n = TL.dynamic("n")

    @TL.prim_func
    def cuda_source(A: TL.Tensor((n,), "float32"), B: TL.Tensor((n,), "float32")):
        TL.CUDASourceCodeKernel(
            TL.ceildiv(n, 128),
            threads=128,
            source_code_or_path='extern "C" __global__ void external_copy(float* A, float* B, int n) {}',
            entry_name="external_copy",
        )

    with pytest.raises(Exception, match="T.CUDASourceCodeKernel launches a CUDA source kernel"):
        _lower_source(cuda_source)


def test_xpu_bfloat16_vector_broadcast_initializer_source():
    """A bfloat16 vector's constant initializer repeats the constant: a
    temporary declared for it would split the declaration."""

    @T.prim_func
    def main(A: T.Tensor((2,), "bfloat16"), B: T.Tensor((2,), "bfloat16")):
        with T.Kernel(1, threads=1):
            packed = T.alloc_var(T.bfloat16x2)
            packed = T.bfloat16x2(A[0], A[1])
            B[0] = T.extract_lane(packed, 0)
            B[1] = T.extract_lane(packed, 1)

    src = _lower_source(main)
    decl = next(line for line in src.splitlines() if "bfloat16x2 packed =" in line)
    assert decl.rstrip().endswith(";") and "v_" not in decl, decl


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_xpu_binary_math_mixed_operands(dtype):
    """atan2, hypot and copysign with a float32 or constant second operand
    match float32 math rounded once; copysign keeps NaN payloads; extract_lane
    on a bfloat16 vector runs."""
    torch_dtype = getattr(torch, dtype)
    idx = torch.arange(128, dtype=torch.float32)
    a = ((idx - 64) * 0.25).to(torch_dtype)
    c = ((idx % 9) - 4) * 2.0 + 0.0001
    for op, ref in (("atan2", torch.atan2), ("hypot", torch.hypot), ("copysign", torch.copysign)):
        for rhs in (None, -1.0001):
            kernel = tilelang.compile(_binary_math_kernel(op, dtype, "float32", rhs=rhs), target="xpu", out_idx=[2])
            cc = c if rhs is None else torch.full_like(c, rhs)
            out = kernel(a.xpu(), cc.xpu()).cpu()
            want = ref(a.float(), cc).to(torch_dtype)
            torch.testing.assert_close(out.float(), want.float(), atol=2e-2, rtol=2e-2, msg=f"{op} rhs={rhs}")

    # copysign on the bits: magnitudes and NaN payloads (signaling ones
    # included) are kept, the sign comes from C.
    inf, quiet = (0x7C00, 0x0200) if dtype == "float16" else (0x7F80, 0x0040)
    mags = [0, 1, inf - 1, inf, inf | 1, inf | quiet, inf | quiet | 1, quiet]
    bits = torch.tensor([m + s for m in mags for s in (0, -(1 << 15))] * 8, dtype=torch.int16)
    a = bits.view(torch_dtype)
    for rhs_dtype in (dtype, "float32"):
        c = bits.view(torch_dtype).roll(3).to(getattr(torch, rhs_dtype)) if rhs_dtype == dtype else torch.randn(128)
        kernel = tilelang.compile(_binary_math_kernel("copysign", dtype, rhs_dtype), target="xpu", out_idx=[2])
        out = kernel(a.xpu(), c.xpu()).cpu().view(torch.int16)
        assert torch.equal(out & 0x7FFF, bits & 0x7FFF), rhs_dtype
        assert torch.equal(out < 0, torch.signbit(c.float()) if rhs_dtype != dtype else c.view(torch.int16) < 0), rhs_dtype

    @T.prim_func
    def lanes(A: T.Tensor((2,), dtype), B: T.Tensor((2,), dtype)):
        with T.Kernel(1, threads=1):
            vec = T.bfloat16x2 if dtype == "bfloat16" else T.float16x2
            packed = T.alloc_var(vec)
            packed = vec(A[0], A[1])
            B[0] = T.extract_lane(packed, 0)
            B[1] = T.extract_lane(packed, 1)

    x = torch.tensor([1.25, -2.5], dtype=torch_dtype)
    torch.testing.assert_close(tilelang.compile(lanes, target="xpu", out_idx=[1])(x.xpu()).cpu(), x)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("rhs_dtype", [None, "float32", "float64"])
def test_xpu_nextafter_steps_16bit_encoding(dtype, rhs_dtype):
    """nextafter on half and bfloat16 steps one 16-bit encoding toward the
    target (computing it in float32 would round back to x), through signed
    zeros, subnormals, the largest finite value and infinities; x == y gives
    y."""
    torch_dtype = getattr(torch, dtype)
    N = 128
    idx = torch.arange(N, dtype=torch.float32)
    a = ((idx - 64) * 0.25).to(torch_dtype)
    c = (((idx % 9) - 4) * 2.0).to(torch_dtype)
    inf, nan = float("inf"), float("nan")
    big = torch.finfo(torch_dtype).max
    tiny = torch.tensor([1], dtype=torch.int16).view(torch_dtype).item()
    edge_a = [0.0, -0.0, 0.0, -0.0, tiny, -tiny, big, -big, inf, -inf, nan, 1.0, tiny, 2.0]
    edge_c = [1.0, -1.0, -0.0, 0.0, -1.0, 1.0, inf, -inf, 0.0, 0.0, 1.0, nan, tiny, 2.0]
    a[: len(edge_a)] = torch.tensor(edge_a, dtype=torch_dtype)
    c[: len(edge_c)] = torch.tensor(edge_c, dtype=torch_dtype)
    if rhs_dtype is not None:
        # One step of the wider type away from A: the result must still move.
        wide = getattr(torch, rhs_dtype)
        direction = torch.where(idx % 2 == 0, inf, -inf).to(wide)
        c = torch.nextafter(a.to(wide), direction)
        c[2], c[3], c[10], c[11] = -0.0, 0.0, 1.0, nan
    kernel = tilelang.compile(_binary_math_kernel("nextafter", dtype, rhs_dtype or dtype), target="xpu", out_idx=[2])
    out = kernel(a.xpu(), c.xpu()).cpu()

    wa, wc = a.double(), c.double()
    ref = torch.nextafter(a, torch.where(wa < wc, inf, -inf).to(torch_dtype))
    ref = torch.where(wa == wc, c.to(torch_dtype), ref)
    nans = torch.isnan(wa) | torch.isnan(wc)
    assert torch.equal(torch.isnan(out), nans)
    assert torch.equal(out.view(torch.int16)[~nans], ref.view(torch.int16)[~nans])


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_xpu_clamp_symmetric(dtype):
    """T.clamp_symmetric(x, limit) clips x to [-limit, limit] keeping signed
    zeros and subnormals (limit included), and gives NaN for a NaN operand,
    as CUDA's min.NaN.xorsign.abs."""

    @T.prim_func
    def main(A: T.Tensor((128,), dtype), B: T.Tensor((128,), dtype), C: T.Tensor((128,), dtype)):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                C[i] = T.clamp_symmetric(A[i], B[i])

    kernel = tilelang.compile(main, target="xpu", out_idx=[2])
    torch_dtype = getattr(torch, dtype)
    sub = torch.finfo(torch_dtype).tiny / 2
    values = [0.0, -0.0, 0.5, -0.5, 4.0, -4.0, float("inf"), -float("inf"), float("nan"), sub, -sub, 3 * sub]
    a = torch.tensor(values, dtype=torch_dtype).repeat(11)[:128].contiguous()
    for limit in (2.0, sub, float("inf")):
        b = torch.full_like(a, limit)
        b[2::12] = float("nan")
        out = kernel(a.xpu(), b.xpu()).cpu()
        ref = torch.clamp(a.float(), -b.float(), b.float())
        torch.testing.assert_close(out.float(), ref, equal_nan=True, atol=0, rtol=0)
        numeric = ~torch.isnan(ref)
        assert torch.equal(torch.signbit(out[numeric]), torch.signbit(ref[numeric]))


def test_xpu_default_swizzle_for_large_gemms():
    """GEMMs without T.use_swizzle whose B (streamed by blockIdx.x) is over
    16 MB rasterize their work-groups in row panels of 4; smaller ones, fp8
    ones, ones that choose an order, and tl.xpu_default_swizzle=False keep
    theirs."""
    raster = "tl::rasterization2DRow<4>(__tl_item)"
    # B 4096 x 4096 fp16: 32 MB.
    big = _gemm(4096, 4096, 4096, 256, 256, 32, T.float16, threads=512)
    assert raster in _lower_source(big)
    assert "rasterization2D" not in _lower_source(big, {"tl.xpu_default_swizzle": False})
    # B 2048 x 2048: 8 MB; and 4096 x 2048 (N x K) bf16: 16 MB, not over.
    assert "rasterization2D" not in _lower_source(_gemm(2048, 2048, 2048, 128, 128, 32, T.float16, threads=256))
    assert "rasterization2D" not in _lower_source(_gemm(8192, 2048, 4096, 256, 256, 32, T.bfloat16, threads=512))
    # Kernels streaming by one block index only (softmax) are left alone, and
    # so are fp8 GEMMs, bound by their conversion.
    assert "rasterization2D" not in _lower_source(_softmax())
    assert "rasterization2D" not in _lower_source(_gemm(8192, 8192, 8192, 128, 128, 64, "float8_e5m2"))
    assert raster in _lower_source(_gemm(8192, 8192, 8192, 128, 128, 64, T.int8, accum=T.int32))
    # B read only by block loads and guarded per-element loads (no buffer
    # left to give its size): sized from the block loads' surface.
    src = _lower_source(_gemm(8064, 8000, 8064, 128, 128, 32, T.float16))
    assert "tl::load_guarded_2d_cold(B" in src and raster in src


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("trans_A", [False, True])
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
def test_xpu_fma_gemm_half_accumulator_sums_in_fp32(dtype, tdtype, trans_A):
    """The FMA fallback (here: a transposed operand in registers, B^T or
    A^T, with an fp16 / bf16 accumulator) sums each T.gemm's K in fp32 and
    rounds once per call, as DPAS does. Rounding after every product had 5x
    the mean error (fp16 0.078 against 0.014 for this 768-deep product, bf16
    0.63 against 0.11) and put 13% of the fp16 outputs outside 1e-2."""
    M, N, K = 128, 128, 768
    func = _gemm(M, N, K, 64, 64, 32, dtype, trans_A=trans_A, trans_B=not trans_A, a_regs=trans_A, b_regs=not trans_A, accum=dtype)
    assert "tl::dpas_" not in _lower_source(func)
    kernel = tilelang.compile(func, target="xpu", out_idx=[2])
    torch.manual_seed(0)
    a = torch.randn(M, K, device="xpu", dtype=tdtype)
    b = torch.randn(K, N, device="xpu", dtype=tdtype)
    ref = a.float() @ b.float()
    c = kernel(a.T.contiguous() if trans_A else a, b if trans_A else b.T.contiguous()).float()
    assert (c - ref).abs().mean().item() < (0.03 if dtype == T.float16 else 0.25)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("trans_A,trans_B", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_xpu_fp8_gemm(dtype, trans_A, trans_B):
    """fp8 T.gemm with an fp32 accumulator runs on fp16 DPAS, from shared
    memory (_gemm) and straight from global memory (_gemm_global)."""
    M = N = K = 256
    tdt = getattr(torch, dtype)
    a = (torch.randn(M, K) * 4).to(tdt)
    b = (torch.randn(K, N) * 4).to(tdt)
    ref = a.float() @ b.float()
    a_in = (a.T.contiguous() if trans_A else a).to("xpu")
    b_in = (b.T.contiguous() if trans_B else b).to("xpu")
    for func in (
        _gemm(M, N, K, 128, 128, 64, dtype, trans_A=trans_A, trans_B=trans_B),
        _gemm_global(M, N, K, 128, 128, 64, dtype, T.float32, trans_A=trans_A, trans_B=trans_B),
    ):
        kernel = tilelang.compile(func, target="xpu")
        assert "tl::fp8_a_to_half<" in kernel.get_kernel_source()
        c = torch.empty(M, N, device="xpu")
        kernel(a_in, b_in, c)
        torch.testing.assert_close(c.cpu(), ref, rtol=1e-5, atol=1e-3)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_xpu_fp8_gemm_operand_values(dtype):
    """Every fp8 code, NaN and subnormals included, reaches the DPAS as its
    value, through the A and the B conversion: one nonzero per row of A (or
    column of B) against ones."""
    tdt = getattr(torch, dtype)
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(tdt)
    values = codes.float()
    a = torch.zeros(256, 32, dtype=tdt)
    a[torch.arange(256), torch.arange(256) % 32] = codes
    c = torch.empty(256, 16, device="xpu")
    tilelang.compile(_gemm(256, 16, 32, 256, 16, 32, dtype), target="xpu")(a.to("xpu"), torch.ones(32, 16).to(tdt).to("xpu"), c)
    torch.testing.assert_close(c.cpu(), values[:, None].expand(256, 16), rtol=0, atol=0, equal_nan=True)
    b = torch.zeros(32, 256, dtype=tdt)
    b[torch.arange(256) % 32, torch.arange(256)] = codes
    c = torch.empty(16, 256, device="xpu")
    tilelang.compile(_gemm(16, 256, 32, 16, 256, 32, dtype), target="xpu")(torch.ones(16, 32).to(tdt).to("xpu"), b.to("xpu"), c)
    torch.testing.assert_close(c.cpu(), values[None, :].expand(16, 256), rtol=0, atol=0, equal_nan=True)


def test_xpu_fp8_gemm_codegen():
    """fp8 tiles are staged as int8 is and converted once per tile to fp16
    operands; fp8 with other accumulators, or in registers, keeps FMA."""
    src = _lower_source(_gemm(256, 256, 256, 128, 128, 64, "float8_e5m2"))
    assert "tl::fp8_a_to_half<false>(" in src and "tl::fp8_b_to_half<false>(" in src
    assert "tl::dpas_m8n16k16(" in src and "block_load_2d_vnni<1," in src
    # e4m3 with at most 64 accumulator values per lane (32x32 per sub-group)
    # is converted without the multiply by 2^8, the accumulator scaled by
    # 2^-16 before the K steps and by 2^16 after; larger accumulators keep
    # the multiply (IGC spills around the scaling).
    src = _lower_source(_gemm(256, 256, 256, 128, 128, 64, "float8_e4m3fn", threads=256))
    assert "tl::fp8_a_to_half<true, false>(" in src and "tl::fp8_b_to_half<true, false>(" in src
    assert re.search(r"dpas_scale_accumulator\(Cl, 0, 64, 1\.52587890625\d*e-05f\);\s*tl::block_prefetch", src)
    assert re.search(r"\}\s*tl::dpas_scale_accumulator\(Cl, 0, 64, 6\.5536\d*e\+04f\);\s*\}", src)
    src = _lower_source(_gemm(256, 256, 256, 128, 128, 64, "float8_e4m3fn"))
    assert "tl::fp8_a_to_half<true>(" in src and "dpas_scale_accumulator" not in src
    assert "tl::dpas_" not in _lower_source(_gemm(256, 256, 256, 128, 128, 64, "float8_e4m3fn", accum=T.float16))
    assert "tl::dpas_" not in _lower_source(_gemm(256, 256, 256, 128, 128, 64, "float8_e4m3fn", a_regs=True))


def _fp8_gemm_accumulated(M, N, K, BK, clear_accum):
    """C = A @ B^T over K / BK T.gemm calls: into one accumulator, or with
    clear_accum into a per-block one added to the result."""

    @T.prim_func
    def main(A: T.Tensor((M, K), "float8_e4m3fn"), B: T.Tensor((N, K), "float8_e4m3fn"), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(1, 1, threads=128):
            As = T.alloc_shared((M, BK), "float8_e4m3fn")
            Bs = T.alloc_shared((N, BK), "float8_e4m3fn")
            Cl = T.alloc_fragment((M, N), T.float32)
            Cb = T.alloc_fragment((M, N), T.float32)
            T.clear(Cl)
            for k in T.serial(K // BK):
                T.copy(A[0, k * BK], As)
                T.copy(B[0, k * BK], Bs)
                if clear_accum:
                    T.gemm(As, Bs, Cb, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(M, N):
                        Cl[i, j] += Cb[i, j]
                else:
                    T.gemm(As, Bs, Cl, transpose_B=True)
            T.copy(Cl, C)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("clear_accum", [False, True])
def test_xpu_e4m3_gemm_exact_across_calls(clear_accum):
    # The e4m3 conversion leaves out its multiply by 2^8 and the GEMM scales
    # its accumulator by 2^-16 and 2^16 around the DPAS instead: exact, so
    # sums that fit fp32 exactly come out exactly, over every finite e4m3
    # code (subnormals included) and several T.gemm calls. With B in
    # {-1, 0, 1}, each output sums at most 128 multiples of 2^-9 up to 448:
    # 24 bits.
    M, N, K, BK = 64, 64, 128, 32
    g = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 254, (M, K), generator=g, dtype=torch.int32)
    a = torch.where(codes >= 0x7F, codes + 1, codes).to(torch.uint8).view(torch.float8_e4m3fn)
    b = torch.randint(-1, 2, (N, K), generator=g).float().to(torch.float8_e4m3fn)
    ref = a.double() @ b.double().T
    c = torch.empty(M, N, device="xpu")
    tilelang.compile(_fp8_gemm_accumulated(M, N, K, BK, clear_accum), target="xpu")(a.to("xpu"), b.to("xpu"), c)
    torch.testing.assert_close(c.cpu().double(), ref, rtol=0, atol=0)


E2M1_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def _pack_fp4(codes):
    """fp4 codes packed two per byte along the last dim, the even one low."""
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("operands", ["global", "shared"])
@pytest.mark.parametrize("trans_A,trans_B", [(False, False), (False, True), (True, False), (True, True)])
def test_xpu_fp4_gemm(trans_A, trans_B, operands):
    """fp4 (e2m1) T.gemm with an fp32 accumulator runs on fp16 DPAS, exactly,
    from global and from shared memory, for every code."""
    M, N, K = 256, 256, 512
    ca = torch.randint(0, 16, (K, M) if trans_A else (M, K))
    cb = torch.randint(0, 16, (N, K) if trans_B else (K, N))
    a = E2M1_VALUES[ca].T if trans_A else E2M1_VALUES[ca]
    b = E2M1_VALUES[cb].T if trans_B else E2M1_VALUES[cb]
    kernel = tilelang.compile(
        _gemm(M, N, K, 64, 64, 64, T.float4_e2m1fn, trans_A=trans_A, trans_B=trans_B),
        target="xpu",
        pass_configs=SHARED_OPERANDS if operands == "shared" else None,
    )
    assert "tl::fp4_a_to_half(" in kernel.get_kernel_source()
    c = torch.empty(M, N, device="xpu")
    kernel(_pack_fp4(ca).to("xpu"), _pack_fp4(cb).to("xpu"), c)
    torch.testing.assert_close(c.cpu(), a @ b, rtol=0, atol=0)


def test_xpu_fp4_gemm_codegen():
    """fp4 tiles are staged packed, block loaded from global and read from
    shared memory with sub-group reads, and converted once per tile to fp16
    operands; fp4 with an fp16 accumulator keeps FMA."""
    src = _lower_source(_gemm(256, 256, 256, 128, 128, 64, T.float4_e2m1fn, trans_B=True))
    assert "tl::fp4_a_to_half(" in src and "tl::fp4_b_to_half(" in src and "tl::dpas_m8n16k16(" in src
    assert "tl::block_load_2d<1, 16, 32, 1>(" in src and "tl::block_load_2d_transpose<4, 16>(" in src
    src = _lower_source(_gemm(256, 256, 256, 128, 128, 64, T.float4_e2m1fn, trans_B=True), SHARED_OPERANDS)
    assert "tl::slm_block_read<" in src and "tl::slm_lane_read<" in src
    assert "tl::dpas_" not in _lower_source(_gemm(256, 256, 256, 128, 128, 64, T.float4_e2m1fn, accum=T.float16))


def _blockscaled_gemm(
    M,
    N,
    K,
    bm,
    bn,
    bk,
    dtype,
    sf_dtype,
    gran_a,
    gran_b,
    trans_B=True,
    sf_shared=True,
    threads=128,
    k_start_offset=0,
    sf_scope="shared",
    annotations=None,
):
    """C = (A * SFA) @ (B * SFB) with T.gemm_blockscaled, A and B copied to
    shared memory (and fed from global by GemmGlobalOperands), SFA / SFB
    copied to shared memory or passed as global regions starting at the
    scale of the tile's k_start (CUDA's row-major contract)."""
    per = 4 if sf_dtype == "uint32" else 1

    def cols(g):
        return (K // g + per - 1) // per

    def words(g):
        return max(1, bk // (g * per))

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K) if trans_B else (K, N), dtype),
        SFA: T.Tensor((M, cols(gran_a)), sf_dtype),
        SFB: T.Tensor((N, cols(gran_b)), sf_dtype),
        C: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(N // bn, M // bm, threads=threads) as (bx, by):
            As = T.alloc_shared((bm, bk), dtype)
            Bs = T.alloc_shared((bn, bk) if trans_B else (bk, bn), dtype)
            SAs = T.alloc_shared((bm, words(gran_a)), sf_dtype, scope=sf_scope)
            SBs = T.alloc_shared((bn, words(gran_b)), sf_dtype, scope=sf_scope)
            Cl = T.alloc_fragment((bm, bn), T.float32)
            T.clear(Cl)
            for ko in T.Pipelined(K // bk, num_stages=2):
                T.copy(A[by * bm, ko * bk], As)
                if trans_B:
                    T.copy(B[bx * bn, ko * bk], Bs)
                else:
                    T.copy(B[ko * bk, bx * bn], Bs)
                wa = (ko * bk) // (gran_a * per)
                wb = (ko * bk) // (gran_b * per)
                if sf_shared:
                    T.copy(SFA[by * bm, wa], SAs)
                    T.copy(SFB[bx * bn, wb], SBs)
                    T.gemm_blockscaled(
                        As,
                        Bs,
                        Cl,
                        SAs,
                        SBs,
                        transpose_B=trans_B,
                        k_start=ko * bk + k_start_offset,
                        sf_a_granularity_k=gran_a,
                        sf_b_granularity_k=gran_b,
                        annotations=annotations,
                    )
                else:
                    T.gemm_blockscaled(
                        As,
                        Bs,
                        Cl,
                        SFA[by * bm : (by + 1) * bm, wa : wa + words(gran_a)],
                        SFB[bx * bn : (bx + 1) * bn, wb : wb + words(gran_b)],
                        transpose_B=trans_B,
                        k_start=ko * bk + k_start_offset,
                        sf_a_granularity_k=gran_a,
                        sf_b_granularity_k=gran_b,
                        annotations=annotations,
                    )
            T.copy(Cl, C[by * bm, bx * bn])

    return main


def _ue4m3_values(codes, signed=False):
    """The values of e4m3 scale bytes: CUDA's ue4m3 (bit 7 ignored, 0x7F NaN),
    or float8_e4m3fn."""
    magnitude = codes & 0x7F
    exp, man = magnitude >> 3, (magnitude & 7).double()
    values = torch.where(exp == 0, man / 8 * 2.0**-6, (1 + man / 8) * torch.pow(2.0, exp.double() - 7)).float()
    values[magnitude == 0x7F] = float("nan")
    return torch.where((codes & 0x80) != 0, -values, values) if signed else values


def _nvfp4_scales(codes, sf_dtype):
    """(scale tensor, values) of nvfp4 scale bytes as uint32 words (four per
    word, the lowest first), uint8 or float8_e4m3fn."""
    values = _ue4m3_values(codes, signed=sf_dtype == "float8_e4m3fn")
    if sf_dtype == "uint32":
        codes = torch.cat([codes, torch.full((codes.shape[0], (-codes.shape[1]) % 4), 0x38)], 1)
        words = codes[:, 0::4] | (codes[:, 1::4] << 8) | (codes[:, 2::4] << 16) | (codes[:, 3::4] << 24)
        return words.to(torch.uint32), values
    sf = codes.to(torch.uint8)
    return (sf.view(torch.float8_e4m3fn) if sf_dtype == "float8_e4m3fn" else sf), values


def _blockscaled_inputs(M, N, K, dtype, sf_dtype, gran_a, gran_b, trans_B):
    """Device inputs and the fp32 reference of a block-scaled GEMM."""
    if dtype == "float4_e2m1fn":
        ca, cb = torch.randint(0, 16, (M, K)), torch.randint(0, 16, (N, K))
        a, bt = E2M1_VALUES[ca], E2M1_VALUES[cb]
        a_in, b_in = _pack_fp4(ca), _pack_fp4(cb if trans_B else cb.T.contiguous())
    else:
        tdt = getattr(torch, dtype)
        a8, b8 = (torch.randn(M, K) * 2).to(tdt), (torch.randn(N, K) * 2).to(tdt)
        a, bt = a8.float(), b8.float()
        a_in, b_in = a8, (b8 if trans_B else b8.T.contiguous())

    def scales(rows, gran):
        blocks = K // gran
        if gran == 16:
            # nvfp4: ue4m3 bytes (sign ignored, as on CUDA), or float8_e4m3fn
            # with its sign.
            codes = torch.randint(0x18, 0x50, (rows, blocks))
            if sf_dtype == "float8_e4m3fn":
                codes |= torch.randint(0, 2, (rows, blocks)) << 7
            return _nvfp4_scales(codes, sf_dtype)
        if sf_dtype in ("float32", "float16", "bfloat16"):
            sf = (torch.rand(rows, blocks) + 0.5).to(getattr(torch, sf_dtype))
            return sf, sf.float()
        codes = torch.randint(120, 134, (rows, blocks))
        values = torch.pow(2.0, codes - 127.0)
        if sf_dtype == "uint32":
            codes = torch.cat([codes, torch.full((rows, (-blocks) % 4), 127)], 1)
            words = codes[:, 0::4] | (codes[:, 1::4] << 8) | (codes[:, 2::4] << 16) | (codes[:, 3::4] << 24)
            return words.to(torch.uint32), values
        sf = codes.to(torch.uint8)
        return (sf.view(torch.float8_e8m0fnu) if sf_dtype == "float8_e8m0fnu" else sf), values

    sfa, sa = scales(M, gran_a)
    sfb, sb = scales(N, gran_b)
    a_scaled = a * sa.repeat_interleave(gran_a, 1)
    b_scaled = bt * sb.repeat_interleave(gran_b, 1)
    return [x.to("xpu") for x in (a_in, b_in, sfa, sfb)], a_scaled @ b_scaled.T


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "dtype,sf_dtype,gran_a,gran_b,bk,trans_B,sf_shared",
    [
        ("float8_e4m3fn", "uint32", 32, 32, 64, True, True),
        ("float8_e5m2", "uint8", 32, 32, 64, False, False),
        ("float4_e2m1fn", "float8_e8m0fnu", 32, 32, 128, True, False),
        ("float4_e2m1fn", "uint32", 32, 32, 64, False, True),
        ("float8_e4m3fn", "float32", 128, 128, 128, True, True),
        ("float8_e5m2", "bfloat16", 128, 128, 64, True, False),
        ("float4_e2m1fn", "float32", 64, 64, 128, False, True),
        ("float8_e4m3fn", "uint8", 32, 128, 128, True, False),
        # One uint32 word of e8m0 exponents per 512 K, as CUDA's SM100 mxfp8 GEMM.
        ("float8_e4m3fn", "uint32", 128, 128, 128, True, False),
        ("float4_e2m1fn", "uint32", 128, 128, 128, False, True),
    ],
)
def test_xpu_gemm_blockscaled(dtype, sf_dtype, gran_a, gran_b, bk, trans_B, sf_shared):
    """T.gemm_blockscaled on fp8 / fp4 DPAS: each scale format, granularity
    (one DPAS step per scale block, several, different for A and B), B
    layout and scale location."""
    M, N, K = 256, 256, 512
    inputs, ref = _blockscaled_inputs(M, N, K, dtype, sf_dtype, gran_a, gran_b, trans_B)
    kernel = tilelang.compile(_blockscaled_gemm(M, N, K, 128, 128, bk, dtype, sf_dtype, gran_a, gran_b, trans_B, sf_shared), target="xpu")
    c = torch.empty(M, N, device="xpu")
    kernel(*inputs, c)
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item())


@tilelang.testing.requires_xpu
def test_xpu_gemm_blockscaled_e8m0_codes():
    """e8m0 code 0 scales by 2^-127 and 0xFF is NaN, as on CUDA: one row of A
    each against ones."""
    M, N, K = 128, 16, 64
    a = torch.ones(M, K).to(torch.float8_e4m3fn)
    b = torch.ones(N, K).to(torch.float8_e4m3fn)
    sfa = torch.full((M, K // 32), 127, dtype=torch.uint8)
    sfa[1], sfa[2], sfa[3, 1] = 0, 255, 128
    sfb = torch.full((N, K // 32), 127, dtype=torch.uint8)
    kernel = tilelang.compile(_blockscaled_gemm(M, N, K, 128, 16, 64, "float8_e4m3fn", "uint8", 32, 32, sf_shared=False), target="xpu")
    c = torch.empty(M, N, device="xpu")
    kernel(a.to("xpu"), b.to("xpu"), sfa.to("xpu"), sfb.to("xpu"), c)
    c = c.cpu()
    assert (c[0] == 64).all() and (c[1] == 64 * 2.0**-127).all() and c[2].isnan().all() and (c[3] == 32 + 64).all()


def test_xpu_gemm_blockscaled_codegen():
    """One DPAS step per scale block scales each tile's products into C at
    once; longer blocks accumulate a partial of C per block. A and B come
    from global memory (GemmGlobalOperands)."""
    src = _lower_source(_blockscaled_gemm(256, 256, 512, 128, 128, 64, "float8_e4m3fn", "uint32", 32, 32))
    assert "tl::dpas_m8n16k32_converted_scaled(" in src and "tl::e8m0_scale(" in src
    assert "tl::dpas_scale_accumulate(" not in src and "tl::block_load_2d_transpose<" in src
    src = _lower_source(_blockscaled_gemm(256, 256, 512, 128, 128, 128, "float4_e2m1fn", "float32", 128, 128))
    assert "tl::dpas_scale_accumulate(" in src and "tl::dpas_m8n16k32_converted_scaled(" not in src


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"dtype": "float16"}, "needs A and B of one fp8"),
        ({"gran_a": 48, "gran_b": 48}, "multiples of 32"),
        ({"gran_a": 16, "gran_b": 16}, "16 K per scale only for nvfp4"),
        ({"dtype": "float4_e2m1fn", "gran_a": 16, "gran_b": 32}, "16 K per scale only for nvfp4"),
        ({"dtype": "float4_e2m1fn", "gran_a": 16, "gran_b": 16, "sf_dtype": "float8_e8m0fnu"}, "nvfp4 T.gemm_blockscaled takes SFA"),
        ({"dtype": "float4_e2m1fn", "gran_a": 16, "gran_b": 16, "k_start_offset": 8}, "k_start .* multiple of 16"),
        ({"annotations": {"sf_layout": "blockscaled_chunk_kmajor"}}, "chunk_kmajor' takes nvfp4"),
        (
            {"dtype": "float4_e2m1fn", "gran_a": 16, "gran_b": 16, "annotations": {"sf_layout": "blockscaled_chunk_kmajor"}},
            "128 rows x 4 words",
        ),
        ({"annotations": {"sf_layout": "colmajor"}}, "supports sf_layout='rowmajor'"),
        ({"k_start_offset": 32, "gran_a": 64, "gran_b": 64}, "k_start .* multiple of 64"),
        ({"sf_dtype": "int16"}, "takes SFA as uint32"),
        ({"sf_scope": "local.fragment"}, "from shared or global memory"),
    ],
)
def test_xpu_gemm_blockscaled_rejects(kwargs, match):
    """Unsupported block-scaled GEMMs fail with the reason; none falls back
    to a GEMM that would drop the scales."""
    args = {
        "dtype": "float8_e4m3fn",
        "sf_dtype": "uint32",
        "gran_a": 32,
        "gran_b": 32,
        "k_start_offset": 0,
        "sf_scope": "shared",
        "annotations": None,
    }
    args.update(kwargs)
    func = _blockscaled_gemm(
        256,
        256,
        512,
        128,
        128,
        64,
        args["dtype"],
        args["sf_dtype"],
        args["gran_a"],
        args["gran_b"],
        k_start_offset=args["k_start_offset"],
        sf_scope=args["sf_scope"],
        annotations=args["annotations"],
    )
    with pytest.raises(Exception, match=match):
        _lower_source(func)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "sf_dtype,bk,trans_B,sf_shared",
    [
        ("uint32", 64, True, True),
        ("uint32", 128, False, False),
        ("uint8", 64, False, True),
        ("uint8", 128, True, False),
        ("float8_e4m3fn", 64, True, False),
        ("float8_e4m3fn", 128, False, True),
    ],
)
def test_xpu_gemm_blockscaled_nvfp4(sf_dtype, bk, trans_B, sf_shared):
    """nvfp4: fp4 with an e4m3 scale per 16 K, in each scale format, B layout
    and scale location. The scaled fp16 operands are exact."""
    M, N, K = 256, 256, 512
    inputs, ref = _blockscaled_inputs(M, N, K, "float4_e2m1fn", sf_dtype, 16, 16, trans_B)
    func = _blockscaled_gemm(M, N, K, 128, 128, bk, "float4_e2m1fn", sf_dtype, 16, 16, trans_B, sf_shared)
    kernel = tilelang.compile(func, target="xpu")
    c = torch.empty(M, N, device="xpu")
    kernel(*inputs, c)
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item())


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("sf_dtype", ["uint32", "uint8", "float8_e4m3fn"])
def test_xpu_gemm_blockscaled_nvfp4_codes(sf_dtype):
    """Special e4m3 scale codes, one row of A each against ones: zero, the
    smallest subnormal, the largest finite (448), NaN (0x7F, and 0xFF, whose
    sign ue4m3 ignores), and a negative float8_e4m3fn scale."""
    M, N, K = 128, 16, 64
    a = torch.full((M, K // 2), 0x22, dtype=torch.uint8)  # fp4 1.0 pairs
    b = torch.full((N, K // 2), 0x22, dtype=torch.uint8)
    codes_a = torch.full((M, K // 16), 0x38)  # 1.0
    codes_a[1], codes_a[2, 0], codes_a[3, 1], codes_a[4, 2], codes_a[5, 3] = 0, 0x01, 0x7E, 0x7F, 0xFF
    codes_a[6, 0] = 0xB8  # -1.0 for float8_e4m3fn, 1.0 for ue4m3
    sfa, va = _nvfp4_scales(codes_a, sf_dtype)
    sfb, _ = _nvfp4_scales(torch.full((N, K // 16), 0x38), sf_dtype)
    func = _blockscaled_gemm(M, N, K, 128, 16, 64, "float4_e2m1fn", sf_dtype, 16, 16, sf_shared=False)
    kernel = tilelang.compile(func, target="xpu")
    c = torch.empty(M, N, device="xpu")
    kernel(a.to("xpu"), b.to("xpu"), sfa.to("xpu"), sfb.to("xpu"), c)
    ref = (va.repeat_interleave(16, 1).sum(1, keepdim=True)).expand(M, N)
    torch.testing.assert_close(c.cpu(), ref, rtol=0, atol=0, equal_nan=True)
    assert c[2, 0].item() == 48 + 16 * 2.0**-9 and c[3, 0].item() == 48 + 16 * 448
    assert c[4].isnan().all() and c[5].isnan().all()
    assert c[6, 0].item() == (32 if sf_dtype == "float8_e4m3fn" else 64)


def test_xpu_gemm_blockscaled_nvfp4_codegen():
    """nvfp4 scales the converted fp16 operands before the DPAS: no partial
    products or per-step scaling."""
    src = _lower_source(_blockscaled_gemm(256, 256, 512, 128, 128, 64, "float4_e2m1fn", "uint32", 16, 16))
    assert "tl::fp4_scale_a_half(" in src and "tl::fp4_scale_b_half(" in src and "tl::e4m3_scale_half<false>(" in src
    assert "tl::dpas_scale_accumulate(" not in src and "tl::dpas_m8n16k32_converted_scaled(" not in src
    src = _lower_source(_blockscaled_gemm(256, 256, 512, 128, 128, 64, "float4_e2m1fn", "float8_e4m3fn", 16, 16))
    assert "tl::e4m3_scale_half<true>(" in src


def _fp4_byte_roundtrip(n=16):
    """Scalar fp4 to and from a byte, as examples/dequantize_gemm/quantize/
    nvfp4.py packs fp4 codes: codes[i] = reinterpret(cast(x[i], fp4)), and
    y[i] = reinterpret(codes[i] & 0xF, fp4) as float32."""

    @T.prim_func
    def main(X: T.Tensor((n,), T.float32), Codes: T.Tensor((n,), T.uint8), Y: T.Tensor((n,), T.float32)):
        with T.Kernel(1, threads=n):
            tx = T.get_thread_binding()
            Codes[tx] = T.reinterpret(T.cast(X[tx], T.float4_e2m1fn), T.uint8)
            Y[tx] = T.cast(T.reinterpret(Codes[tx], T.float4_e2m1fn), T.float32)

    return main


def test_xpu_fp4_byte_reinterpret_codegen():
    src = _lower_source(_fp4_byte_roundtrip())
    assert ".bits)" in src and "fp4_e2_t::from_bits(" in src


@tilelang.testing.requires_xpu
def test_xpu_fp4_byte_reinterpret():
    """Every fp4 value goes to its e2m1 code and back."""
    x = E2M1_VALUES.clone()
    kernel = tilelang.compile(_fp4_byte_roundtrip(), target="xpu")
    codes = torch.empty(16, dtype=torch.uint8, device="xpu")
    y = torch.empty(16, device="xpu")
    kernel(x.to("xpu"), codes, y)
    assert torch.equal(codes.cpu()[:8], torch.arange(8, dtype=torch.uint8))
    assert torch.equal(codes.cpu()[9:], torch.arange(9, 16, dtype=torch.uint8))
    assert torch.equal(y.cpu(), x)


def _grid_sync_rounds(groups, threads=128, rounds=8):
    """Each round, every work-group adds the value the next work-group
    wrote in the previous round: wrong unless T.sync_grid orders all of
    the grid's global memory."""

    @T.prim_func
    def main(X: T.Tensor((2, groups * threads), T.int32)):
        with T.Kernel(groups, threads=threads) as bx:
            tx = T.get_thread_binding()
            i = bx * threads + tx
            X[0, i] = i
            T.sync_grid()
            for r in T.serial(rounds):
                src = r % 2
                X[1 - src, i] = X[src, i] + X[src, ((bx + 1) % groups) * threads + tx]
                T.sync_grid()

    return main


def _grid_sync_reference(groups, threads=128, rounds=8):
    x = torch.arange(groups * threads, dtype=torch.int64)
    for _ in range(rounds):
        x = x + x.view(groups, threads).roll(-1, 0).reshape(-1)
    return x


def test_xpu_sync_grid_codegen():
    """T.sync_grid is a barrier over the root group, the whole grid."""
    src = _lower_source(_grid_sync_rounds(4))
    assert "sycl::group_barrier(sycl::ext::oneapi::experimental::this_work_item::get_root_group<3>());" in src
    assert "#include <sycl/ext/oneapi/experimental/root_group.hpp>" in src
    assert "root_group" not in _lower_source(_softmax())


@tilelang.testing.requires_xpu
def test_xpu_sync_grid():
    """A root-sync launch keeps the whole grid resident: a grid that fills
    the device exchanges data across work-groups at every barrier, and a
    grid larger than the device holds is rejected rather than hanging."""
    groups = 64
    kernel = tilelang.compile(_grid_sync_rounds(groups), target="xpu")
    x = torch.zeros(2, groups * 128, dtype=torch.int32, device="xpu")
    kernel(x)
    assert torch.equal(x[0].cpu().long(), _grid_sync_reference(groups))
    big = tilelang.compile(_grid_sync_rounds(100000, rounds=1), target="xpu")
    with pytest.raises(RuntimeError, match="must be resident at once"):
        big(torch.zeros(2, 100000 * 128, dtype=torch.int32, device="xpu"))


@tilelang.testing.requires_xpu
def test_xpu_sync_grid_with_shared_memory():
    """A grid-synced kernel that also uses shared memory launches: the
    root-sync tag goes before the dynamic shared memory tag, which the
    runtime requires to be last."""
    groups, threads = 16, 128

    @T.prim_func
    def main(X: T.Tensor((2, groups * threads), T.int32)):
        with T.Kernel(groups, threads=threads) as bx:
            S = T.alloc_shared((threads,), T.int32)
            tx = T.get_thread_binding()
            S[tx] = bx * threads + tx
            T.sync_threads()
            X[0, bx * threads + tx] = S[threads - 1 - tx]
            T.sync_grid()
            X[1, bx * threads + tx] = X[0, ((bx + 1) % groups) * threads + tx]

    kernel = tilelang.compile(main, target="xpu")
    x = torch.zeros(2, groups * threads, dtype=torch.int32, device="xpu")
    kernel(x)
    ref = torch.arange(groups * threads, dtype=torch.int32).view(groups, threads).flip(1)
    assert torch.equal(x[0].cpu(), ref.reshape(-1))
    assert torch.equal(x[1].cpu(), ref.roll(-1, 0).reshape(-1))


@tilelang.testing.requires_xpu
def test_xpu_sync_grid_rejects_graph_capture():
    """Level Zero graphs cannot hold a root-sync launch, so capturing one is
    rejected at the launch; the kernel still runs outside the graph."""
    groups = 16
    kernel = tilelang.compile(_grid_sync_rounds(groups), target="xpu")
    x = torch.zeros(2, groups * 128, dtype=torch.int32, device="xpu")
    graph = torch.xpu.XPUGraph()
    with pytest.raises(Exception, match=r"T.sync_grid\) cannot be captured in an XPU graph"), torch.xpu.graph(graph):
        kernel(x)
    kernel(x)
    assert torch.equal(x[0].cpu().long(), _grid_sync_reference(groups))


def _philox4x32_10(ctr, key):
    """Philox4x32-10 of four 32-bit counter words and two key words."""
    mask = 0xFFFFFFFF
    k0, k1 = key
    for _ in range(10):
        p0, p1 = 0xD2511F53 * ctr[0], 0xCD9E8D57 * ctr[2]
        ctr = [((p1 >> 32) ^ ctr[1] ^ k0) & mask, p1 & mask, ((p0 >> 32) ^ ctr[3] ^ k1) & mask, p0 & mask]
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    return ctr


def _curand_philox_words(seed, seq, off, count):
    """The first ``count`` curand(&state) values after
    curand_init(seed, seq, off, &state) with curandStatePhilox4_32_10_t."""
    key = (seed & 0xFFFFFFFF, seed >> 32)
    block, pos = (seq << 64) + off // 4, off % 4
    words = []
    while len(words) < count:
        out = _philox4x32_10([(block >> (32 * i)) & 0xFFFFFFFF for i in range(4)], key)
        words += out[pos:]
        block, pos = block + 1, 0
    return words[:count]


def _rng_kernel(M, per, seed, generator="curandStatePhilox4_32_10_t"):
    @T.prim_func
    def main(A: T.Tensor((M,), "uint32"), B: T.Tensor((M,), "float32"), C: T.Tensor((M,), "float32")):
        with T.Kernel(M // per, threads=1) as bx:
            T.rng_init(seed, 0, bx * per, generator=generator)
            for j in T.Parallel(per):
                A[bx * per + j] = T.rng_rand()
            for j in T.Parallel(per):
                B[bx * per + j] = T.rng_rand_float()
            for j in T.Parallel(per):
                C[bx * per + j] = T.rng_rand_float(dist="normal")

    return main


@tilelang.testing.requires_xpu
def test_xpu_rng_matches_curand_philox():
    """T.rng_init / T.rng_rand / T.rng_rand_float run curand's Philox4x32-10:
    integers and uniform floats match it bit for bit, normals (Box-Muller on
    the same words) to a few ulps. Seed 0 gives Random123's known answer."""
    M, per, seed = 512, 128, 123
    kernel = tilelang.compile(_rng_kernel(M, per, seed), target="xpu")
    src = kernel.get_kernel_source()
    # Vectorized draws use curand's vector forms, as on CUDA.
    assert "tl::philox_state" in src and "tl::rng_rand4(" in src and "tl::rng_normal4(" in src
    a = torch.empty(M, dtype=torch.uint32, device="xpu")
    b = torch.empty(M, dtype=torch.float32, device="xpu")
    c = torch.empty(M, dtype=torch.float32, device="xpu")
    kernel(a, b, c)
    words, uniform, normal = [], [], []
    for blk in range(M // per):
        w = _curand_philox_words(seed, 0, blk * per, 3 * per)
        words += w[:per]
        uniform += w[per : 2 * per]
        # curand_normal4: Box-Muller pairs from each block of four words.
        for x, y in zip(w[2 * per :: 2], w[2 * per + 1 :: 2]):
            u = torch.tensor(x, dtype=torch.float64) * 2.3283064365386963e-10 + 2.3283064365386963e-10 / 2
            v = torch.tensor(y, dtype=torch.float64) * (2.3283064365386963e-10 * 6.283185307179586)
            normal += [(torch.sqrt(-2 * torch.log(u)) * f(v)).item() for f in (torch.sin, torch.cos)]
    assert a.cpu().to(torch.int64).tolist() == words
    expected = torch.tensor(uniform, dtype=torch.float32) * 2.3283064e-10 + 2.3283064e-10 / 2
    assert torch.equal(b.cpu(), expected)
    torch.testing.assert_close(c.cpu().double(), torch.tensor(normal, dtype=torch.float64), rtol=1e-5, atol=1e-5)

    @T.prim_func
    def first_block(A: T.Tensor((4,), "uint32")):
        with T.Kernel(1, threads=1):
            T.rng_init(0, 0, 0)
            for j in T.serial(4):
                A[j] = T.rng_rand()

    out = torch.empty(4, dtype=torch.uint32, device="xpu")
    tilelang.compile(first_block, target="xpu")(out)
    assert out.cpu().to(torch.int64).tolist() == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


def test_xpu_rng_other_generators_are_rejected():
    with pytest.raises(Exception, match="Philox4x32-10"):
        _lower_source(_rng_kernel(256, 128, 1, generator="curandStateXORWOW_t"))


def _gemm_global(M, N, K, BM, BN, BK, dtype, accum, threads=128, trans_A=False, trans_B=False):
    """T.gemm straight on global tensor regions, without staging copies."""
    a_shape = (K, M) if trans_A else (M, K)
    b_shape = (N, K) if trans_B else (K, N)

    @T.prim_func
    def main(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor((M, N), accum)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            C_local = T.alloc_fragment((BM, BN), accum)
            T.clear(C_local)
            for k in T.serial(T.ceildiv(K, BK)):
                rows, ks, cols = slice(by * BM, (by + 1) * BM), slice(k * BK, (k + 1) * BK), slice(bx * BN, (bx + 1) * BN)
                T.gemm(
                    A[(ks, rows) if trans_A else (rows, ks)],
                    B[(cols, ks) if trans_B else (ks, cols)],
                    C_local,
                    transpose_A=trans_A,
                    transpose_B=trans_B,
                )
            T.copy(C_local, C[by * BM, bx * BN])

    return main


def _prefetches(src):
    """The distinct prefetch calls of a kernel. Kernels versioned on block-load
    alignment hold two copies of the body, the second with renamed loop
    variables (k_1, ...)."""
    return {re.sub(r"\b([a-z]+)_\d+\b", r"\1", line.strip()) for line in src.splitlines() if "tl::block_prefetch_2d<" in line}


@pytest.mark.parametrize(
    "dtype,accum,a_load,b_load,prefetch",
    [
        (
            T.float16,
            T.float32,
            "tl::block_load_2d<2, 16, 32, 1>",
            "tl::block_load_2d_vnni<2, 16, 16, 1>",
            "tl::block_prefetch_2d<2, 16, 8, 2>(A",
        ),
        (
            T.int8,
            T.int32,
            "tl::block_load_2d<1, 32, 32, 1>",
            "tl::block_load_2d_vnni<1, 16, 32, 1>",
            "tl::block_prefetch_2d<1, 32, 8, 2>(A",
        ),
    ],
)
def test_xpu_gemm_global_operands_codegen(dtype, accum, a_load, b_load, prefetch):
    func = _gemm_global(256, 256, 256, 64, 64, 64, dtype, accum)
    src = _lower_source(func)
    assert "#include <tl_templates/xpu/block_io.h>" in src
    assert a_load in src and b_load in src and prefetch in src
    # Prefetches target the next iteration of the K loop, each sub-group
    # sharing A's tile taking a slice of its rows.
    prefetches = _prefetches(src)
    assert prefetches and all("(k * 64)" in line and "+ 64)" in line for line in prefetches)
    # Runtime fallback to per-element loads for a misaligned base, chosen
    # once per GEMM (a kernel with one GEMM is not versioned as a whole).
    assert src.count("if (tl::block_io_aligned(A) && tl::block_io_aligned(B)) {") == 1
    assert src.index("for (int k = 0;") < src.index("tl::block_io_aligned(A)")
    if dtype == T.int8:
        # int8 staging is packed into the DPAS register form.
        assert "short A_local[" in src and "int B_local[" in src
    # tl.xpu_prefetch_distance=0 turns prefetching off.
    assert "block_prefetch_2d" not in _lower_source(func, {"tl.xpu_prefetch_distance": 0})


@pytest.mark.parametrize(
    "dtype,accum,BK,trans_A,trans_B,a_load,b_load,prefetches",
    [
        # Transposed 32-bit loads read A^T / B^T straight into the DPAS layout.
        (
            T.float16,
            T.float32,
            32,
            True,
            True,
            "tl::block_load_2d_transpose<8, 16>(A_local",
            "tl::block_load_2d_transpose<8, 16>(B_local",
            2,
        ),
        (T.int8, T.int32, 64, False, True, "tl::block_load_2d<1, 32, 32, 1>(A_local", "tl::block_load_2d_transpose<8, 16>(B_local", 2),
        # int8 A^T needs bytes of two K rows per word: per-element loads.
        # (B's 16-column sub-group slice is narrower than an 8-bit prefetch.)
        (T.int8, T.int32, 64, True, False, None, "tl::block_load_2d_vnni<1, 16, 32, 1>(B_local", 0),
    ],
)
def test_xpu_gemm_global_operands_transposed_codegen(dtype, accum, BK, trans_A, trans_B, a_load, b_load, prefetches):
    src = _lower_source(_gemm_global(256, 256, 256, 64, 64, BK, dtype, accum, trans_A=trans_A, trans_B=trans_B))
    assert "tl::dpas_m8n16k" in src
    assert b_load in src
    # Block-loaded bases are checked for 64-byte alignment once, at run time.
    assert "tl::block_io_aligned(" in src
    if a_load is None:
        assert not re.search(r"tl::block_load_2d\w*<[^>]*>\(A_local", src)
    else:
        assert a_load in src
    # Transposed operands are prefetched too.
    assert len(_prefetches(src)) == prefetches


def test_xpu_gemm_prefetch_distance_per_operand_codegen():
    func = _gemm_global(256, 256, 256, 64, 64, 64, T.float16, T.float32)

    def prefetched(configs):
        lines = _prefetches(_lower_source(func, configs))
        return {which: [line for line in lines if f"({which}," in line] for which in "AB"}

    # tl.xpu_prefetch_distance_b moves B's prefetches 3 K tiles ahead; A's
    # stay at the common distance (1).
    p = prefetched({"tl.xpu_prefetch_distance_b": 3})
    assert p["A"] and all("+ 64)" in line and "+ 192)" not in line for line in p["A"])
    assert p["B"] and all("+ 192)" in line for line in p["B"])
    # 0 drops that operand's prefetches only.
    p = prefetched({"tl.xpu_prefetch_distance_b": 0})
    assert p["A"] and not p["B"]
    # A per-operand distance overrides the common one, also when it is 0.
    p = prefetched({"tl.xpu_prefetch_distance": 0, "tl.xpu_prefetch_distance_a": 2})
    assert p["A"] and all("+ 128)" in line for line in p["A"]) and not p["B"]


@pytest.mark.parametrize("key", ["tl.xpu_prefetch_distance", "tl.xpu_prefetch_distance_a", "tl.xpu_prefetch_distance_b"])
def test_xpu_gemm_rejects_negative_prefetch_distance(key):
    with pytest.raises(Exception, match=f"{key} must be >= 0"):
        _lower_source(_gemm_global(256, 256, 256, 64, 64, 32, T.float16, T.float32), {key: -1})


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "dtype,accum,tdtype",
    [(T.float16, T.float32, torch.float16), (T.bfloat16, T.float32, torch.bfloat16), (T.int8, T.int32, torch.int8)],
)
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"trans_A": True},
        {"trans_B": True},
        {"trans_A": True, "trans_B": True},
        # Bases off the 64-byte block-load alignment, by 1 or 2 elements:
        # the per-element fallback, plain and transposed.
        {"misaligned": 1},
        {"misaligned": 1, "trans_B": True},
        {"misaligned": 2, "trans_A": True, "trans_B": True},
        {"prefetch": 0},
        {"tl.xpu_prefetch_distance_b": 3},
        {"tl.xpu_prefetch_distance_a": 0, "tl.xpu_prefetch_distance_b": 2},
    ],
)
def test_xpu_gemm_global_operands(dtype, accum, tdtype, kw):
    M, N, K = 256, 256, 256
    trans_A, trans_B = kw.get("trans_A", False), kw.get("trans_B", False)
    BK = 64 if tdtype == torch.int8 else 32
    pass_configs = {key: value for key, value in kw.items() if key.startswith("tl.")}
    if "prefetch" in kw:
        pass_configs["tl.xpu_prefetch_distance"] = kw["prefetch"]
    func = _gemm_global(M, N, K, 64, 64, BK, dtype, accum, trans_A=trans_A, trans_B=trans_B)
    kernel = tilelang.compile(func, target="xpu", out_idx=[2], pass_configs=pass_configs)
    shape_a = (K, M) if trans_A else (M, K)
    shape_b = (N, K) if trans_B else (K, N)

    def make(shape, extra=0):
        n = shape[0] * shape[1] + extra
        if tdtype == torch.int8:
            return torch.randint(-128, 128, (n,), dtype=tdtype, device="xpu")
        return torch.randn(n, dtype=tdtype, device="xpu")

    skew = kw.get("misaligned", 0)
    a = make(shape_a, skew)[skew:].view(shape_a)
    b = make(shape_b, skew)[skew:].view(shape_b)
    ref_a = a.t() if trans_A else a
    ref_b = b.t() if trans_B else b
    out = kernel(a, b)
    if tdtype == torch.int8:
        assert torch.equal(out.cpu(), ref_a.cpu().int() @ ref_b.cpu().int())
    else:
        torch.testing.assert_close(out, ref_a.float() @ ref_b.float(), atol=1e-2, rtol=1e-2)


GLOBAL_OPERANDS = {"tl.xpu_gemm_global_operands": True}


def test_xpu_gemm_global_operands_pass():
    func = _gemm(256, 256, 256, 64, 64, 32, T.float16, stages=3)
    # Off: operands go through shared memory.
    src = _lower_source(func, SHARED_OPERANDS)
    assert "group_local_memory" in src and "block_load_2d" not in src
    # On, the default: no shared memory, 2D block loads from A and B.
    src = _lower_source(func, GLOBAL_OPERANDS)
    assert "group_local_memory" not in src
    assert "tl::block_load_2d<2, 16, 32, 1>(A_local" in src and "tl::block_load_2d_vnni<2, 16, 16, 1>(B_local" in src
    assert _lower_source(func) == src


def test_xpu_direct_output_copies():
    # Once the operands come from global memory, the C staging buffer is the
    # only shared memory left: C is stored straight from the fragment.
    src = _lower_source(_gemm(256, 256, 256, 64, 64, 32, T.float16, staged_out=True))
    assert "group_local_memory" not in src
    assert src == _lower_source(_gemm(256, 256, 256, 64, 64, 32, T.float16))
    # With shared operands the kernel has shared memory anyway: C stays staged.
    src = _lower_source(_gemm(256, 256, 256, 64, 64, 32, T.float16, staged_out=True), SHARED_OPERANDS)
    assert "* Cs = " in src


def _row_reads(case, M=256, N=256):
    """Out = X + a row of Bias read from shared memory, as attention backward
    reads lse; ``case`` picks a variant the pass must decline."""
    BM = 64
    BN = 512 if case == "large" else 64
    bias_dtype = T.float16 if case == "cast" else T.float32

    @T.prim_func
    def main(
        X: T.Tensor((M, N), T.float32),
        Bias: T.Tensor((4, N), bias_dtype),
        Out: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            row = T.alloc_shared((BN,), T.float32)
            acc = T.alloc_fragment((BM, BN), T.float32)
            T.copy(X[by * BM, bx * BN], acc)
            T.copy(Bias[1, bx * BN : (bx + 1) * BN], row)  # float16 -> float32 for cast
            if case == "source_written":
                Bias[0, bx] = 0
            if case == "rewritten":
                row[0] = 1
            if case == "tile_read":
                row_l = T.alloc_fragment((BN,), T.float32)
                T.copy(row, row_l)
                for i, j in T.Parallel(BM, BN):
                    acc[i, j] += row_l[j]
            elif case == "into_shared":
                row_s = T.alloc_shared((BN,), T.float32)
                for j in T.Parallel(BN):
                    row_s[j] = row[j]
                for i, j in T.Parallel(BM, BN):
                    acc[i, j] += row_s[j]
            else:
                for i, j in T.Parallel(BM, BN):
                    acc[i, j] += row[j]
            T.copy(acc, Out[by * BM, bx * BN])

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("case", ["plain", "cast", "partial_tile"])
def test_xpu_direct_global_reads(case):
    # The row is read from global memory: no shared buffer, no barrier. A
    # tile that may run past the tensor (N = 200, 64-column tiles) reads the
    # columns past its end as zero, as the copy does.
    N = 200 if case == "partial_tile" else 256
    kernel = tilelang.compile(_row_reads(case, N=N), target="xpu")
    src = kernel.get_kernel_source()
    assert "group_local_memory" not in src and "group_barrier" not in src
    x = torch.randn(256, N, device="xpu")
    bias = torch.randn(4, N, device="xpu").to(torch.float16 if case == "cast" else torch.float32)
    out = torch.empty_like(x)
    kernel(x, bias, out)
    torch.testing.assert_close(out, x + bias[1].float()[None, :])


@pytest.mark.parametrize("case", ["large", "source_written", "rewritten", "tile_read", "into_shared"])
def test_xpu_direct_global_reads_declines(case):
    # 2 KB is past the size limit; a write to the source or the buffer
    # between the copy and the reads, a tile op reading the buffer, or reads
    # stored to another shared buffer keep the copy.
    assert " row = " in _lower_source(_row_reads(case))


def _staged_epilogue(case):
    M = N = K = 256
    BM = BN = 64
    out_dtype = T.float16 if case == "cast_out" else T.float32
    bias_cols = 2048 if case == "large_other_shared" else BN

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        B: T.Tensor((K, N), T.float16),
        Bias: T.Tensor((N // BN, bias_cols), T.float32),
        C: T.Tensor((M, N), out_dtype),
        D: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            bias = T.alloc_shared((bias_cols,), T.float32)
            Cl = T.alloc_fragment((BM, BN), T.float32)
            Cs = T.alloc_shared((BM, BN), T.float32)
            T.gemm(A[by * BM : (by + 1) * BM, 0:K], B[0:K, bx * BN : (bx + 1) * BN], Cl, clear_accum=True)
            # Shared memory for more than staging: 256 B, or 8 KB beside the 16 KB staging buffer.
            # Through a fragment, so the bias stays in shared memory
            # (DirectGlobalReads would read element reads from global).
            bias_l = T.alloc_fragment((BN,), T.float32)
            T.copy(Bias[bx, 0:bias_cols], bias)
            T.copy(bias[0:BN], bias_l)
            for i, j in T.Parallel(BM, BN):
                Cl[i, j] += bias_l[j]
            T.copy(Cl, Cs)
            if case == "atomic_out":
                T.atomic_add(C[by * BM : (by + 1) * BM, bx * BN : (bx + 1) * BN], Cs)
            else:
                T.copy(Cs, C[by * BM, bx * BN])  # float32 -> float16 for cast_out
            if case == "second_reader":
                T.copy(Cs, D[by * BM, bx * BN])

    return main


@pytest.mark.parametrize("case", ["small_other_shared", "atomic_out"])
def test_xpu_direct_output_copies_beside_small_shared(case):
    # The staging buffer is most of the kernel's shared memory: it goes, the
    # 256-byte bias buffer stays (as dK/dV staging beside dS in attention
    # backward). An atomic add out of the buffer (GQA backward) reads the
    # fragment instead.
    src = _lower_source(_staged_epilogue(case))
    assert "* Cs = " not in src and "bias" in src and "group_local_memory" in src


@tilelang.testing.requires_xpu
def test_xpu_direct_output_copies_atomic_add():
    kernel = tilelang.compile(_staged_epilogue("atomic_out"), target="xpu")
    assert "Cs" not in kernel.get_kernel_source()
    a = torch.randn(256, 256, device="xpu", dtype=torch.float16)
    b = torch.randn(256, 256, device="xpu", dtype=torch.float16)
    bias = torch.randn(4, 64, device="xpu", dtype=torch.float32)
    c = torch.ones(256, 256, device="xpu", dtype=torch.float32)
    d = torch.zeros(256, 256, device="xpu", dtype=torch.float32)
    kernel(a, b, bias, c, d)
    # Column n of tile bx = n // 64 adds Bias[bx, n % 64]; C starts at 1, so the add accumulates.
    ref = 1 + a.float() @ b.float() + bias.flatten()[None, :]
    torch.testing.assert_close(c, ref, atol=0.5, rtol=1e-2)


@pytest.mark.parametrize("case", ["large_other_shared", "second_reader", "cast_out"])
def test_xpu_direct_output_copies_declines(case):
    src = _lower_source(_staged_epilogue(case))
    assert "Cs" in src


@tilelang.testing.requires_xpu
def test_xpu_direct_output_copies_partial_tile():
    # 200 rows: the last row tile stores past the end of C only if the
    # direct copy loses the staged copy's bounds checks.
    M, N, K = 200, 256, 256
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, T.float16, staged_out=True), target="xpu", out_idx=[2])
    assert "group_local_memory" not in kernel.get_kernel_source()
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=0.5, rtol=1e-2)


@pytest.mark.parametrize(
    "case,a_global,b_global",
    [
        ("int8_trans_A", False, True),  # int8 A^T cannot use block loads: keeps its shared buffer
        ("fp32", False, False),  # FMA GEMM
    ],
)
def test_xpu_gemm_global_operands_pass_declines(case, a_global, b_global):
    kw = {"int8_trans_A": {"trans_A": True, "accum": T.int32}}.get(case, {})
    N = 256
    dtype = {"fp32": T.float32, "int8_trans_A": T.int8}.get(case, T.float16)
    BK = 64 if dtype == T.int8 else 32
    src = _lower_source(_gemm(256, N, 256, 64, 64, BK, dtype, **kw), GLOBAL_OPERANDS)
    assert ("block_load_2d<" in src) == a_global
    assert ("block_load_2d_vnni<" in src) == b_global
    assert "group_local_memory" in src


def test_xpu_gemm_b_groups_use_own_slots():
    # Two sub-groups per column of C, so B^T is staged one tile per group:
    # with block loads each group gets its own registers, so its loads need
    # not wait for the previous group's DPAS; the per-element fallback keeps
    # reusing the first tile.
    func = _gemm(256, 256, 256, 64, 128, 32, T.float16, threads=128, trans_B=True)
    src = _lower_source(func, {"tl.xpu_dpas_software_pipeline": False})
    assert re.search(r"block_load_2d_transpose<8, 16>\(B_local, \(\w+ \* 16\)", src)
    assert re.search(r"dpas_m8n16k16\(Cl, [^;]*, B_local, \(\w+ \* 16\)\);", src)
    assert re.search(r"dpas_m8n16k16\(Cl, [^;]*, B_local, 0\);", src)


SOFTWARE_PIPELINE = {"tl.xpu_dpas_software_pipeline": True}


def test_xpu_gemm_software_pipeline_source():
    # Step 0 is staged before the unrolled K loop; each step stages the next
    # one into the other half of the staging arrays before its DPAS.
    func = _gemm(256, 256, 256, 64, 128, 32, T.float16, threads=128)
    off = _lower_source(func, {"tl.xpu_dpas_software_pipeline": False})
    assert "A_local[32]" in off and "#pragma unroll\n      for (int ki" not in off
    src = _lower_source(func, SOFTWARE_PIPELINE)
    assert "A_local[64]" in src and "B_local[64]" in src
    loop = src[src.index("for (int ki = 0; ki < 2; ++ki)") :]
    assert src[: src.index("for (int ki = 0; ki < 2; ++ki)")].rstrip().endswith("#pragma unroll")
    assert re.search(r"if \(ki < 1\) \{\s*tl::block_load_2d<2, 16, 32, 1>\(A_local, \(\(ki \* 32\) \+ 32\)", loop)
    assert re.search(r"dpas_m8n16k16\(Cl, [^;]*, A_local, \(\(ki \* 32\) \+ \(\w+ \* 8\)\), B_local, \(\(ki \* 32\) \+", loop)


@pytest.mark.parametrize(
    "BM, BN, BK, threads, pipelined",
    [
        # 2 work-groups per Xe core x (16 + 8) KB of A and B tiles: 48 KB.
        (256, 128, 32, 256, True),
        # 4 work-groups per core x (8 + 8) KB: 64 KB, at the limit.
        (128, 128, 32, 128, True),
        # 4 work-groups per core x (16 + 16) KB: 128 KB, past the L1 rule.
        (128, 128, 64, 128, False),
    ],
)
def test_xpu_gemm_software_pipeline_default(BM, BN, BK, threads, pipelined):
    # Unset, the option pipelines a GEMM when its loop's loop-varying tiles
    # take at most 64 KB of L1 per Xe core; set, it forces the choice.
    func = _gemm(1024, 1024, 1024, BM, BN, BK, T.float16, threads=threads)
    default, off, on = (_lower_source(func, cfg) for cfg in (None, {"tl.xpu_dpas_software_pipeline": False}, SOFTWARE_PIPELINE))
    assert off != on
    assert default == (on if pipelined else off)


@pytest.mark.parametrize("dtype", [T.float8_e4m3fn, T.float8_e5m2])
def test_xpu_gemm_software_pipeline_default_off_for_fp8(dtype):
    # Within the L1 rule, but fp8 GEMMs are bound by the conversion to fp16,
    # which pipelining only adds to: unset leaves them unpipelined.
    func = _gemm(1024, 1024, 1024, 128, 128, 64, dtype, threads=256, trans_B=True)
    default, off, on = (_lower_source(func, cfg) for cfg in (None, {"tl.xpu_dpas_software_pipeline": False}, SOFTWARE_PIPELINE))
    assert off != on
    assert default == off


def _two_gemms(M, N, K, BM, BN, BK, threads):
    """C1 = A @ B1 and C2 = A @ B2, both GEMMs in one K loop."""

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        B1: T.Tensor((K, N), T.float16),
        B2: T.Tensor((K, N), T.float16),
        C1: T.Tensor((M, N), T.float32),
        C2: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared((BM, BK), T.float16)
            B1s = T.alloc_shared((BK, BN), T.float16)
            B2s = T.alloc_shared((BK, BN), T.float16)
            C1l = T.alloc_fragment((BM, BN), T.float32)
            C2l = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C1l)
            T.clear(C2l)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=1):
                T.copy(A[by * BM, k * BK], As)
                T.copy(B1[k * BK, bx * BN], B1s)
                T.copy(B2[k * BK, bx * BN], B2s)
                T.gemm(As, B1s, C1l)
                T.gemm(As, B2s, C2l)
            T.copy(C1l, C1[by * BM, bx * BN])
            T.copy(C2l, C2[by * BM, bx * BN])

    return main


@pytest.mark.parametrize(
    "BM, BN, BK, threads, pipelined",
    [
        # 4 work-groups per core x (8 + 8 + 8) KB of A, B1 and B2 tiles:
        # 96 KB, though each GEMM alone has 64 KB.
        (64, 64, 64, 128, False),
        # 2 work-groups per core x (16 + 4 + 4) KB, A counted once: 48 KB
        # (80 KB if each GEMM counted A).
        (256, 64, 32, 256, True),
    ],
)
def test_xpu_gemm_software_pipeline_loop_footprint(BM, BN, BK, threads, pipelined):
    # The rule sums the tiles of all GEMMs in the loop, each buffer once.
    func = _two_gemms(1024, 1024, 1024, BM, BN, BK, threads)
    default, off, on = (_lower_source(func, cfg) for cfg in (None, {"tl.xpu_dpas_software_pipeline": False}, SOFTWARE_PIPELINE))
    assert off != on
    assert default == (on if pipelined else off)


@pytest.mark.parametrize(
    "BM, BN, threads, trans_B, full_rows",
    [
        # Tall tile, row-major B, 4 work-groups per Xe core: whole rows.
        (128, 128, 128, False, True),
        (128, 64, 128, False, True),
        # B transposed, a short tile, or 2 work-groups per core: Square.
        (128, 128, 128, True, False),
        (64, 128, 128, False, False),
        (256, 128, 256, False, False),
    ],
)
def test_xpu_gemm_square_split(BM, BN, threads, trans_B, full_rows):
    # With the Square policy, a tall tile on a row-major B gives each
    # sub-group whole rows of the tile when 4 or more work-groups share a core.
    def source(policy):
        return _lower_source(_gemm(1024, 1024, 1024, BM, BN, 32, T.float16, threads=threads, trans_B=trans_B, policy=policy))

    square, full_row = source(T.GemmWarpPolicy.Square), source(T.GemmWarpPolicy.FullRow)
    assert (square == full_row) == full_rows


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_xpu_gemm_square_split_device(dtype):
    M = N = K = 512
    kernel = tilelang.compile(_gemm(M, N, K, 128, 128, 32, dtype, threads=128), target="xpu")
    tdt = getattr(torch, str(dtype).split(".")[-1])
    a = torch.randn(M, K, device="xpu", dtype=tdt)
    b = torch.randn(K, N, device="xpu", dtype=tdt)
    c = torch.empty(M, N, device="xpu", dtype=torch.float32)
    kernel(a, b, c)
    torch.testing.assert_close(c, a.float() @ b.float(), atol=1e-2, rtol=1e-2)


def _block_loops(N, trips):
    """Out[b] = A[0:trips(b)].sum(0): work-group b loops trips(b) times."""

    @T.prim_func
    def main(A: T.Tensor((N, 16), T.float32), Out: T.Tensor((N, 16), T.float32)):
        with T.Kernel(N, threads=16) as bx:
            acc = T.alloc_fragment((16,), T.float32)
            T.clear(acc)
            for k in T.serial(trips(bx)):
                for j in T.Parallel(16):
                    acc[j] += A[k, j]
            T.copy(acc, Out[bx, :])

    return main


LONGEST_FIRST_OFF = {"tl.xpu_longest_work_groups_first": False}


@pytest.mark.parametrize(
    "trips, reversed_",
    [
        # Longer with the block index (causal attention): renumbered.
        (lambda bx: bx + 1, True),
        # Shorter with it (the attention backward), or constant: unchanged.
        (lambda bx: 64 - bx, False),
        (lambda bx: 64, False),
    ],
)
def test_xpu_longest_work_groups_first_source(trips, reversed_):
    func = _block_loops(64, trips)
    default, off = (_lower_source(func, cfg) for cfg in (None, LONGEST_FIRST_OFF))
    assert (default != off) == reversed_


@tilelang.testing.requires_xpu
def test_xpu_longest_work_groups_first():
    N = 64
    kernel = tilelang.compile(_block_loops(N, lambda bx: bx + 1), target="xpu")
    assert (
        kernel.get_kernel_source()
        != tilelang.compile(_block_loops(N, lambda bx: bx + 1), target="xpu", pass_configs=LONGEST_FIRST_OFF).get_kernel_source()
    )
    a = torch.randn(N, 16, device="xpu", dtype=torch.float32)
    out = torch.empty_like(a)
    kernel(a, out)
    torch.testing.assert_close(out, a.cumsum(0), atol=1e-4, rtol=1e-4)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("trans_B", [False, True])
def test_xpu_gemm_software_pipeline(dtype, trans_B):
    # 3 K steps per tile, so the halves alternate unevenly.
    M, N, K = 256, 192, 288
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 48, dtype, trans_B=trans_B), target="xpu", pass_configs=SOFTWARE_PIPELINE)
    assert "A_local[" in kernel.get_kernel_source()
    tdt = getattr(torch, str(dtype).split(".")[-1])
    a = torch.randn(M, K, device="xpu", dtype=tdt)
    b = torch.randn(N, K, device="xpu", dtype=tdt)
    c = torch.empty(M, N, device="xpu", dtype=torch.float32)
    kernel(a, b if trans_B else b.t().contiguous(), c)
    torch.testing.assert_close(c, a.float() @ b.float().t(), atol=1e-2, rtol=1e-2)


def test_xpu_gemm_global_operands_pass_unpipelines_loop():
    # Once the GEMM reads global memory, the loop's other copies (a bias row
    # here) are not multi-buffered: num_stages is dropped.
    M = N = K = 256
    BM, BN, BK = 64, 64, 32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        B: T.Tensor((K, N), T.float16),
        Bias: T.Tensor((K // BK, N), T.float32),
        C: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(N // BN, M // BM, threads=128) as (bx, by):
            As = T.alloc_shared((BM, BK), T.float16)
            Bs = T.alloc_shared((BK, BN), T.float16)
            bias = T.alloc_shared((BN,), T.float32)
            Cl = T.alloc_fragment((BM, BN), T.float32)
            T.clear(Cl)
            for k in T.Pipelined(K // BK, num_stages=2):
                T.copy(A[by * BM, k * BK], As)
                T.copy(B[k * BK, bx * BN], Bs)
                T.copy(Bias[k, bx * BN : (bx + 1) * BN], bias)
                T.gemm(As, Bs, Cl)
                for i, j in T.Parallel(BM, BN):
                    Cl[i, j] += bias[j]
            T.copy(Cl, C[by * BM, bx * BN])

    assert "(k & 1)" in _lower_source(main, SHARED_OPERANDS)
    src = _lower_source(main, GLOBAL_OPERANDS)
    assert "block_load_2d<" in src and "& 1)" not in src


def test_xpu_gemm_global_operands_pass_keeps_shared_with_other_uses():
    M = N = K = 256

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float32), D: T.Tensor((M, K), T.float16)
    ):
        with T.Kernel(N // 64, M // 64, threads=128) as (bx, by):
            As = T.alloc_shared((64, 32), T.float16)
            Bs = T.alloc_shared((32, 64), T.float16)
            Cl = T.alloc_fragment((64, 64), T.float32)
            T.clear(Cl)
            for k in T.Pipelined(K // 32, num_stages=2):
                T.copy(A[by * 64, k * 32], As)
                T.copy(B[k * 32, bx * 64], Bs)
                T.gemm(As, Bs, Cl)
                T.copy(As, D[by * 64, k * 32])  # As has a reader besides the GEMM
            T.copy(Cl, C[by * 64, bx * 64])

    src = _lower_source(main, GLOBAL_OPERANDS)
    assert "block_load_2d<" not in src and "block_load_2d_vnni<" in src


def _scores(B=2, H=2, S=256, D=64, BM=64, BN=32, write_q=False, bshd=False):
    """S[b, h] = Q[b, h] @ K[b, h]^T, attention-shaped: 4D tensors, the Q tile
    copied once before the loop over K tiles. With write_q the loop also
    writes Q, so the hoisted copy must stay. With bshd, Q and K are
    [batch, seq, heads, dim]: a tile's rows are H * D elements apart."""
    shape = (B, S, H, D) if bshd else (B, H, S, D)

    def tile(X, b, h, s0, rows):
        return X[b, s0 : s0 + rows, h, :] if bshd else X[b, h, s0 : s0 + rows, :]

    @T.prim_func
    def main(Q: T.Tensor(shape, T.float16), K: T.Tensor(shape, T.float16), Out: T.Tensor((B, H, S, S), T.float32)):
        with T.Kernel(S // BM, H, B, threads=128) as (bx, by, bz):
            Q_shared = T.alloc_shared((BM, D), T.float16)
            K_shared = T.alloc_shared((BN, D), T.float16)
            acc = T.alloc_fragment((BM, BN), T.float32)
            T.copy(tile(Q, bz, by, bx * BM, BM), Q_shared)
            for n in T.Pipelined(S // BN, num_stages=1):
                T.copy(tile(K, bz, by, n * BN, BN), K_shared)
                T.gemm(Q_shared, K_shared, acc, transpose_B=True, clear_accum=True)
                T.copy(acc, Out[bz, by, bx * BM : (bx + 1) * BM, n * BN : (n + 1) * BN])
                if write_q:
                    T.copy(tile(K, bz, by, n * BN, BN), tile(Q, bz, by, n * BN, BN))

    return main


def test_xpu_gemm_global_operands_pass_batched_hoisted():
    src = _lower_source(_scores(), GLOBAL_OPERANDS)
    # Q (copied before the loop) and K (in it) both come from global memory:
    # Q with plain block loads, K^T with transposed ones.
    assert "tl::block_load_2d<2, 16, 16, 1>(A_local" in src
    assert "tl::block_load_2d_transpose<8, 16>(B_local" in src
    assert "group_local_memory" not in src
    # Only K is prefetched, at the next K tile (n + 1), 4 rows per sub-group;
    # Q does not change across the loop.
    assert "tl::block_prefetch_2d<2, 16, 4, 2>((&(K[" in src and "+ 32))" in src
    assert "block_prefetch_2d<2, 16, 4, 2>((&(Q[" not in src and len(_prefetches(src)) == 1
    # The loop writes Q, so the hoisted Q copy stays; K still goes direct.
    src = _lower_source(_scores(write_q=True), GLOBAL_OPERANDS)
    assert "block_load_2d<" not in src and "block_load_2d_transpose<" in src
    assert "group_local_memory" in src


def _qk_pv(S=256, D=64, BM=64, BN=32):
    """O = (Q @ K^T) @ V per 64-row block, unnormalized: attention's two GEMMs
    on global operands, without the softmax."""

    @T.prim_func
    def main(
        Q: T.Tensor((S, D), T.float16), K: T.Tensor((S, D), T.float16), V: T.Tensor((S, D), T.float16), O: T.Tensor((S, D), T.float32)
    ):
        with T.Kernel(S // BM, threads=128) as bx:
            s = T.alloc_fragment((BM, BN), T.float32)
            p = T.alloc_fragment((BM, BN), T.float16)
            o = T.alloc_fragment((BM, D), T.float32)
            T.clear(o)
            for n in T.serial(S // BN):
                T.gemm(
                    Q[bx * BM : (bx + 1) * BM, :],
                    K[n * BN : (n + 1) * BN, :],
                    s,
                    transpose_B=True,
                    clear_accum=True,
                    policy=T.GemmWarpPolicy.FullRow,
                )
                T.copy(s, p)
                T.gemm(p, V[n * BN : (n + 1) * BN, :], o, policy=T.GemmWarpPolicy.FullRow)
            T.copy(o, O[bx * BM, 0])

    return main


def test_xpu_unswitch_block_io_alignment():
    # Two checked GEMMs in the loop: one combined check, above the loop,
    # selects between two copies of the kernel body.
    src = _lower_source(_qk_pv())
    check = "if ((tl::block_io_aligned(Q) && tl::block_io_aligned(K)) && tl::block_io_aligned(V)) {"
    assert src.count("tl::block_io_aligned(Q)") == 1 and check in src
    assert src.index(check) < src.index("for (int n = 0;")


def test_xpu_register_array_stores():
    # Vector stores into 32-bit register arrays are written per element
    # (the fp32 accumulators o and s); 16-bit ones keep the vector store
    # (the fp16 P operand).
    src = _lower_source(_qk_pv())
    assert not re.search(r"\*\(float4\*\)\((o|s) \+ [^;]*\) =", src)
    assert re.search(r"\bo\[v__\d+ \+ 3\] = v_\w*\[3\];", src)
    assert "*(half4*)(p + (i_2 * 4)) = __builtin_convertvector(" in src


@tilelang.testing.requires_xpu
def test_xpu_misaligned_vector_argument_raises():
    # Intel GPUs do not fault on misaligned vector accesses; they round the
    # address down. The launch checks the alignment the vector copies of Q into
    # shared memory need, instead of returning wrong results.
    S, D = 256, 64
    kernel = tilelang.compile(_offset_scores(S, D), target="xpu", out_idx=[3], pass_configs=SHARED_OPERANDS)
    k = torch.randn(S, D, dtype=torch.float16, device="xpu")
    start = torch.zeros(1, dtype=torch.int32, device="xpu")
    storage = torch.randn(S * D + 8, dtype=torch.float16, device="xpu")
    with pytest.raises(ValueError, match="argument Q .* not 16-byte aligned"):
        kernel(storage[1 : 1 + S * D].view(S, D), k, start)
    q = storage[8:].view(S, D)  # 16-byte offset: aligned
    torch.testing.assert_close(kernel(q, k, start), q.float() @ k.float().t(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("skew", [0, 1])
def test_xpu_unswitch_block_io_alignment_runs(skew):
    S, D = 256, 64
    kernel = tilelang.compile(_qk_pv(S, D), target="xpu", out_idx=[3])
    q, k = (torch.randn(S, D, dtype=torch.float16, device="xpu") / 4 for _ in range(2))
    # skew = 1: V one element off the 64-byte alignment runs the fallback copy.
    v = (torch.randn(S * D + skew, dtype=torch.float16, device="xpu") / 4)[skew:].view(S, D)
    ref = torch.zeros(S, D, device="xpu")
    for b in range(S // 64):
        rows = slice(b * 64, (b + 1) * 64)
        for n in range(S // 32):
            cols = slice(n * 32, (n + 1) * 32)
            ref[rows] += (q[rows].float() @ k[cols].float().t()).half().float() @ v[cols].float()
    torch.testing.assert_close(kernel(q, k, v), ref, atol=2e-2, rtol=2e-2)


def test_xpu_gemm_global_operands_pass_strided_rows():
    # [batch, seq, heads, dim]: the surface is seq x dim with a pitch of
    # heads * dim elements (2 * 64 fp16 = 256 bytes, rows of 128 bytes), and
    # the head index folds into the base pointer.
    src = _lower_source(_scores(bshd=True), GLOBAL_OPERANDS)
    assert "group_local_memory" not in src
    assert re.search(r"tl::block_load_2d<2, 16, 16, 1>\(A_local[^;]*, 128, 256, 256,", src)
    assert re.search(r"tl::block_load_2d_transpose<8, 16>\(B_local[^;]*, 128, 256, 256,", src)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("bshd", [False, True])
def test_xpu_gemm_global_operands_pass_batched_hoisted_runs(bshd):
    B, H, S, D = 2, 2, 256, 64
    kernel = tilelang.compile(_scores(B, H, S, D, bshd=bshd), target="xpu", out_idx=[2], pass_configs=GLOBAL_OPERANDS)
    q = torch.randn(B, H, S, D, dtype=torch.float16, device="xpu")
    k = torch.randn(B, H, S, D, dtype=torch.float16, device="xpu")
    ref = q.float() @ k.float().transpose(-1, -2)
    if bshd:
        q, k = (x.transpose(1, 2).contiguous() for x in (q, k))
    torch.testing.assert_close(kernel(q, k), ref, atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "dtype,accum,tdtype,BK",
    [(T.float16, T.float32, torch.float16, 32), (T.bfloat16, T.float32, torch.bfloat16, 32), (T.int8, T.int32, torch.int8, 64)],
)
@pytest.mark.parametrize("kw", [{}, {"trans_A": True}, {"trans_B": True}, {"a_regs": True}, {"M": 200}])
def test_xpu_gemm_global_operands_pass_runs(dtype, accum, tdtype, BK, kw):
    kw = dict(kw)
    M, N, K = kw.pop("M", 256), 256, 256
    trans_A, trans_B = kw.get("trans_A", False), kw.get("trans_B", False)
    kernel = tilelang.compile(
        _gemm(M, N, K, 64, 64, BK, dtype, stages=3, accum=accum, **kw), target="xpu", out_idx=[2], pass_configs=GLOBAL_OPERANDS
    )
    shape_a = (K, M) if trans_A else (M, K)
    shape_b = (N, K) if trans_B else (K, N)
    if tdtype == torch.int8:
        a = torch.randint(-128, 128, shape_a, dtype=tdtype, device="xpu")
        b = torch.randint(-128, 128, shape_b, dtype=tdtype, device="xpu")
    else:
        a = torch.randn(shape_a, dtype=tdtype, device="xpu")
        b = torch.randn(shape_b, dtype=tdtype, device="xpu")
    ref_a = a.t() if trans_A else a
    ref_b = b.t() if trans_B else b
    out = kernel(a, b)
    if tdtype == torch.int8:
        assert torch.equal(out.cpu(), ref_a.cpu().int() @ ref_b.cpu().int())
    else:
        torch.testing.assert_close(out, ref_a.float() @ ref_b.float(), atol=1e-2, rtol=1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize("kw", [{}, {"a_regs": True}, {"global_operands": True}])
def test_xpu_gemm_16bit_accumulator(dtype, tdtype, kw):
    # C accumulates in the input type. Entries in {-1, 0, 1} keep every
    # partial sum an integer of magnitude <= K = 128, exact in fp16 and bf16.
    kw = dict(kw)
    pass_configs = GLOBAL_OPERANDS if kw.pop("global_operands", False) else None
    M, N, K = 256, 256, 128
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, dtype, accum=dtype, **kw), target="xpu", out_idx=[2], pass_configs=pass_configs)
    src = kernel.get_kernel_source()
    assert "tl::dpas_m8n16k16(" in src
    if pass_configs:
        assert "block_load_2d" in src
    a = torch.randint(-1, 2, (M, K), device="xpu").to(tdtype)
    b = torch.randint(-1, 2, (K, N), device="xpu").to(tdtype)
    out = kernel(a, b)
    assert out.dtype == tdtype
    assert torch.equal(out.float().cpu(), a.float().cpu() @ b.float().cpu())


def _attention_pv(S, D, BM, BN, dtype, threads=128):
    """O = (Q @ K^T) @ V without softmax: P = cast(S) feeds the second GEMM from registers."""

    @T.prim_func
    def main(Q: T.Tensor((S, D), dtype), K: T.Tensor((S, D), dtype), V: T.Tensor((S, D), dtype), O: T.Tensor((S, D), T.float32)):
        with T.Kernel(T.ceildiv(S, BM), threads=threads) as bx:
            Qs = T.alloc_shared((BM, D), dtype)
            Ks = T.alloc_shared((BN, D), dtype)
            Vs = T.alloc_shared((BN, D), dtype)
            Sl = T.alloc_fragment((BM, BN), T.float32)
            P = T.alloc_fragment((BM, BN), dtype)
            Ol = T.alloc_fragment((BM, D), T.float32)
            T.copy(Q[bx * BM, 0], Qs)
            T.clear(Ol)
            for n in T.serial(T.ceildiv(S, BN)):
                T.copy(K[n * BN, 0], Ks)
                T.copy(V[n * BN, 0], Vs)
                T.gemm(Qs, Ks, Sl, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(Sl, P)
                T.gemm(P, Vs, Ol, policy=T.GemmWarpPolicy.FullRow)
            T.copy(Ol, O[bx * BM, 0])

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("D", [64, 128])
def test_xpu_attention_pv_in_registers(D):
    S = 256
    kernel = tilelang.compile(_attention_pv(S, D, 64, 64, T.float16), target="xpu", out_idx=[3])
    q, k, v = (torch.randn(S, D, device="xpu", dtype=torch.float16) * 0.3 for _ in range(3))
    ref = (q.float() @ k.float().t()).half().float() @ v.float()
    torch.testing.assert_close(kernel(q, k, v), ref, atol=2e-2, rtol=2e-2)


@tilelang.testing.requires_xpu
def test_xpu_disk_cache_reuses_native_binary(tmp_path):
    # A second process must load the cached zebin without running icpx or ocloc,
    # and the argument alignments with it.
    script = tmp_path / "run.py"
    script.write_text(
        textwrap.dedent(
            """
            import torch, tilelang
            from tilelang.contrib import icpx, ocloc
            from tilelang.xpu import language as T
            calls = []
            for mod, name in ((icpx, "compile_sycl_to_spirv"), (ocloc, "compile_spirv_to_zebin")):
                f = getattr(mod, name)
                setattr(mod, name, lambda *a, _f=f, _n=name, **k: (calls.append(_n), _f(*a, **k))[1])
            N = 4096
            @T.prim_func
            def main(A: T.Tensor((N,), T.float32), B: T.Tensor((N,), T.float32)):
                with T.Kernel(T.ceildiv(N, 1024), threads=256) as bx:
                    for i in T.Parallel(1024):
                        B[bx * 1024 + i] = A[bx * 1024 + i] * 3.0
            kernel = tilelang.compile(main, target="xpu", out_idx=[1])
            a = torch.randn(N, device="xpu")
            assert torch.allclose(kernel(a), a * 3.0)
            try:
                kernel(torch.randn(N + 1, device="xpu")[1:])
                print("ALIGNMENT unchecked")
            except ValueError:
                print("ALIGNMENT checked")
            print("CALLS", len(calls))
            """
        )
    )
    env = {**os.environ, "TILELANG_CACHE_DIR": str(tmp_path / "cache")}
    env.pop("TILELANG_DISABLE_CACHE", None)
    runs = [subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=600) for _ in range(2)]
    counts = []
    for run in runs:
        assert run.returncode == 0, run.stderr[-2000:]
        counts.append(int(run.stdout.split("CALLS")[-1].split()[0]))
        assert "ALIGNMENT checked" in run.stdout
    assert counts[0] >= 1 and counts[1] == 0


def _causal_attention(S, D, BM, BN, threads, dtype=T.float16, stages=1):
    """Causal flash attention over [1, 2, S, D], as in examples/flash_attention."""
    scale = (1.0 / D) ** 0.5 * 1.44269504
    shape = (1, 2, S, D)

    @T.prim_func
    def main(Q: T.Tensor(shape, dtype), K: T.Tensor(shape, dtype), V: T.Tensor(shape, dtype), O: T.Tensor(shape, dtype)):
        with T.Kernel(T.ceildiv(S, BM), 2, 1, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([BM, D], dtype)
            K_shared = T.alloc_shared([BN, D], dtype)
            V_shared = T.alloc_shared([BN, D], dtype)
            acc_s = T.alloc_fragment([BM, BN], T.float32)
            acc_s_cast = T.alloc_fragment([BM, BN], dtype)
            acc_o = T.alloc_fragment([BM, D], T.float32)
            m = T.alloc_fragment([BM], T.float32)
            m_prev = T.alloc_fragment([BM], T.float32)
            rescale = T.alloc_fragment([BM], T.float32)
            row_sum = T.alloc_fragment([BM], T.float32)
            logsum = T.alloc_fragment([BM], T.float32)
            T.copy(Q[bz, by, bx * BM : (bx + 1) * BM, :], Q_shared)
            T.fill(acc_o, 0)
            T.fill(logsum, 0)
            T.fill(m, -T.infinity(T.float32))
            for k in T.Pipelined(T.ceildiv((bx + 1) * BM, BN), num_stages=stages):
                T.copy(K[bz, by, k * BN : (k + 1) * BN, :], K_shared)
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.if_then_else(bx * BM + i >= k * BN + j, 0, -T.infinity(T.float32))
                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m, m_prev)
                T.fill(m, -T.infinity(T.float32))
                T.reduce_max(acc_s, m, dim=1, clear=False)
                for i in T.Parallel(BM):
                    m[i] = T.max(m[i], m_prev[i])
                for i in T.Parallel(BM):
                    rescale[i] = T.exp2(m_prev[i] * scale - m[i] * scale)
                for i, j in T.Parallel(BM, BN):
                    acc_s[i, j] = T.exp2(acc_s[i, j] * scale - m[i] * scale)
                T.reduce_sum(acc_s, row_sum, dim=1)
                for i in T.Parallel(BM):
                    logsum[i] = logsum[i] * rescale[i] + row_sum[i]
                T.copy(acc_s, acc_s_cast)
                for i, j in T.Parallel(BM, D):
                    acc_o[i, j] *= rescale[i]
                T.copy(V[bz, by, k * BN : (k + 1) * BN, :], V_shared)
                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(BM, D):
                acc_o[i, j] /= logsum[i]
            T.copy(acc_o, O[bz, by, bx * BM : (bx + 1) * BM, :])

    return main


@tilelang.testing.requires_xpu
def test_xpu_causal_attention_small_spill():
    # At 128 registers this kernel spilled 192 bytes and IGC produced NaN for
    # row 1 of every sub-group's 8 rows; the build now avoids any spill.
    # Built without reassociation it came out wrong after the first K/V tile
    # at 256 registers until it got the sub-group max broadcast (reduce.h).
    S, D = 128, 128
    kernel = tilelang.compile(
        _causal_attention(S, D, 64, 32, 128), target="xpu", out_idx=[3], pass_configs={"tl.xpu_gemm_global_operands": True}
    )
    q, k, v = (torch.randn(1, 2, S, D, dtype=torch.float16, device="xpu") for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(kernel(q, k, v), ref, atol=2e-2, rtol=2e-2)


def _loop_headers(src):
    """Each loop header with whether `#pragma unroll` precedes it."""
    lines = [line.strip() for line in src.splitlines() if line.strip()]
    return [(line, prev == "#pragma unroll") for prev, line in zip(lines, lines[1:]) if line.startswith("for (")]


def test_xpu_register_array_loops_unroll():
    # An 8-wide vectorized loop over a float array becomes two float4
    # iterations of a serial loop. Left rolled, it indexes the array
    # dynamically and IGC moves the array to private memory (attention
    # backward: 3 KB per thread, 2x slower).
    N = 128

    @T.prim_func
    def main(X: T.Tensor((N, 8), T.float32), Y: T.Tensor((N, 8), T.float32)):
        with T.Kernel(1, threads=N):
            tx = T.get_thread_binding()
            a = T.alloc_local((8,), T.float32)
            for i in T.vectorized(8):
                a[i] = X[tx, i]
            for i in T.vectorized(8):
                a[i] = T.exp2(a[i] * 0.5 - X[tx, i])
            for i in T.vectorized(8):
                Y[tx, i] = a[i]

    headers = _loop_headers(_lower_source(main))
    assert len(headers) == 3 and all(unrolled for _, unrolled in headers), headers


def test_xpu_gemm_k_loops_stay_rolled():
    # Without software pipelining, the Q @ K^T K loop (8 steps over D = 128)
    # reads its operands from global memory into registers at fixed offsets,
    # so it stays rolled: unrolled alone, such loops made attention backward
    # slower.
    src = _lower_source(
        _causal_attention(512, 128, 128, 32, 256),
        pass_configs={"tl.xpu_gemm_global_operands": True, "tl.xpu_dpas_software_pipeline": False},
    )
    k_loops = [unrolled for line, unrolled in _loop_headers(src) if line.startswith("for (int ki") and "< 8;" in line]
    assert k_loops and not any(k_loops)


def _row_sums(stream_by_x, GX=3, GY=5, S=2048, threads=128):
    """Y[g, by, t] = sum over k of X[g, k * threads + t], where the streamed row
    g is blockIdx.x (stream_by_x) or blockIdx.y."""
    rows = GX if stream_by_x else GY

    @T.prim_func
    def main(X: T.Tensor((rows, S), T.float32), Y: T.Tensor((GX, GY, threads), T.float32)):
        with T.Kernel(GX, GY, threads=threads) as (bx, by):
            tx = T.get_thread_binding()
            acc = T.alloc_local((1,), T.float32)
            acc[0] = 0
            for k in T.serial(S // threads):
                acc[0] += X[bx if stream_by_x else by, k * threads + tx]
            Y[bx, by, tx] = acc[0]

    return main


def test_xpu_work_group_order():
    # Work-groups that stream data selected by blockIdx.x only (attention
    # backward's Q and dO, by head) are numbered blockIdx.y first, so that
    # those running together share it in L2. Others keep the launch order.
    assert "__tl_group" in _lower_source(_row_sums(True))
    assert "__tl_group" not in _lower_source(_row_sums(False))
    assert "__tl_group" not in _lower_source(_gemm(512, 512, 512, 128, 128, 32, T.float16))


@tilelang.testing.requires_xpu
def test_xpu_work_group_order_covers_grid():
    GX, GY, S, threads = 3, 5, 2048, 128
    kernel = tilelang.compile(_row_sums(True, GX, GY, S, threads), target="xpu")
    assert "__tl_group" in kernel.get_kernel_source()
    x = torch.randn(GX, S, device="xpu")
    y = torch.zeros(GX, GY, threads, device="xpu")
    kernel(x, y)
    ref = x.view(GX, S // threads, threads).sum(1)[:, None, :].expand(GX, GY, threads)
    torch.testing.assert_close(y, ref, atol=1e-3, rtol=1e-4)


def test_xpu_subgroup_max_broadcast_with_barriers_in_loops_or_without_fast_math():
    # IGC miscompiles sub-group max reductions in loops over shared-memory
    # tiles behind barriers, and, built without reassociation (no fast
    # math), in attention without them. The workaround costs attention 4-17%,
    # so fast-math kernels without such barriers go without it.
    define = "#define TL_XPU_BROADCAST_SUBGROUP_MAX"
    fast = {"tl.enable_fast_math": True}
    assert define in _lower_source(_causal_attention(512, 128, 128, 32, 256, stages=2), {**SHARED_OPERANDS, **fast})
    global_operands = {"tl.xpu_gemm_global_operands": True}
    src = _lower_source(_causal_attention(512, 128, 128, 32, 256), pass_configs={**global_operands, **fast})
    assert "barrier(" not in _pipelined_loop_body(src) and define not in src
    assert define in _lower_source(_causal_attention(512, 128, 128, 32, 256), pass_configs=global_operands)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_xpu_shared_causal_attention_row_max(dtype):
    # Shared K/V tiles, 32 columns, 2 stages: without the broadcast in
    # reduce.h, rows 1-7 of each sub-group's 8 came out NaN.
    S, D = 512, 128
    kernel = tilelang.compile(
        _causal_attention(S, D, 128, 32, 256, dtype=dtype, stages=2), target="xpu", out_idx=[3], pass_configs=SHARED_OPERANDS
    )
    tdt = torch.float16 if dtype == T.float16 else torch.bfloat16
    q, k, v = (torch.randn(1, 2, S, D, dtype=tdt, device="xpu") for _ in range(3))
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
    torch.testing.assert_close(kernel(q, k, v).float(), ref, atol=2e-2, rtol=2e-2)


@tilelang.testing.requires_xpu
def test_xpu_gemm_dpas_large_grf():
    # 128 threads on a 128x128 tile spill at the default register file, so the
    # build switches to the 256-register mode; the result must stay correct.
    M = N = K = 512
    kernel = tilelang.compile(_gemm(M, N, K, 128, 128, 32, T.float16, threads=128), target="xpu", out_idx=[2], pass_configs=SHARED_OPERANDS)
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


def _dpas_tile(dtype):
    """One 8x16x16 DPAS tile on one sub-group, using the tl::dpas_m8n16k16 layout."""

    @T.prim_func
    def main(A: T.Tensor((8, 16), dtype), B: T.Tensor((16, 16), dtype), C: T.Tensor((8, 16), T.float32)):
        with T.Kernel(1, threads=16) as _:
            tx = T.get_thread_binding()
            a = T.alloc_local((8,), dtype)
            b = T.alloc_local((16,), dtype)
            c = T.alloc_local((8,), T.float32)
            for m in T.serial(8):
                a[m] = A[m, tx]
                c[m] = 0
            for k in T.serial(16):
                b[k] = B[k, tx]
            T.call_extern("handle", "tl::dpas_m8n16k16", T.address_of(c[0]), T.address_of(a[0]), T.address_of(b[0]))
            for m in T.serial(8):
                C[m, tx] = c[m]

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
def test_xpu_dpas_tile(dtype, tdtype):
    kernel = tilelang.compile(_dpas_tile(dtype), target="xpu", out_idx=[2])
    a = torch.randn(8, 16, device="xpu", dtype=tdtype)
    b = torch.randn(16, 16, device="xpu", dtype=tdtype)
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("backend", ["event", "xpugraph", "wall"])
def test_xpu_profiler(backend):
    M = N = K = 256
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, T.float16), target="xpu", out_idx=[2])
    profiler = kernel.get_profiler()
    # Generated inputs must be XPU tensors, or the launch rejects them.
    profiler.assert_allclose(lambda a, b: a.float() @ b.float(), atol=1e-2, rtol=1e-2)
    latency = profiler.do_bench(backend=backend, warmup=5, rep=10, device=torch.device("xpu", torch.xpu.current_device()))
    assert 0 < latency < 1000


@tilelang.testing.requires_xpu
def test_xpu_profiler_xpugraph_matches_event_timing():
    # One graph replays n_repeat launches, so the per-call time excludes the
    # launch overhead events include; it should not exceed event timing by
    # much, nor be far below it for a kernel well above launch cost.
    M = N = K = 2048
    kernel = tilelang.compile(_gemm(M, N, K, 128, 128, 32, T.float16), target="xpu", out_idx=[2])
    profiler = kernel.get_profiler()
    device = torch.device("xpu", torch.xpu.current_device())
    event = profiler.do_bench(backend="event", warmup=20, rep=100, device=device, return_mode="median")
    graph = profiler.do_bench(backend="xpugraph", warmup=20, rep=100, device=device, return_mode="median")
    assert 0.5 * event < graph < 1.5 * event, (event, graph)


@tilelang.testing.requires_xpu
def test_xpu_profiler_rejects_cuda_only_backends():
    kernel = tilelang.compile(_vadd(1024), target="xpu", out_idx=[2])
    with pytest.raises(ValueError, match='use "event", "xpugraph", or "wall" for XPU'):
        kernel.get_profiler().do_bench(backend="cudagraph", device=torch.device("xpu", 0))


@tilelang.testing.requires_xpu
def test_xpu_autotune():
    from tilelang.autotuner import autotune

    M = N = K = 512

    @autotune(configs=[{"BM": 64, "BN": 64}, {"BM": 128, "BN": 128}], warmup=3, rep=5)
    @tilelang.jit(out_idx=[2], target="xpu")
    def tuned(BM=64, BN=64):
        return _gemm(M, N, K, BM, BN, 32, T.float16, threads=128)

    result = tuned()  # the best JITKernel, with .config and .latency
    assert result.config in ({"BM": 64, "BN": 64}, {"BM": 128, "BN": 128})
    assert result.latency > 0
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(result(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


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
@pytest.mark.parametrize("bits,float_dtype", [(16, T.float16), (16, T.bfloat16), (8, T.float8_e4m3fn)])
def test_xpu_reinterpret_narrow_integer_expression(bits, float_dtype):
    # Arithmetic on uint16 / uint8 is done in int in C++, so the expression
    # reinterpreted here is 4 bytes wide unless cast back first
    # (examples/dequantize_gemm fp4_hopper builds fp16 bits this way).
    udtype = f"uint{bits}"
    N = 256

    @T.prim_func
    def main(A: T.Tensor((N,), udtype), B: T.Tensor((N,), float_dtype)):
        with T.Kernel(1, threads=N):
            tx = T.get_thread_binding()
            B[tx] = T.reinterpret((A[tx] & T.cast(0x7F, udtype)) | T.cast(0x10, udtype), float_dtype)

    kernel = tilelang.compile(main, target="xpu")
    tdtype = {16: torch.uint16, 8: torch.uint8}[bits]
    raw = torch.randint(0, 1 << bits, (N,), dtype=torch.int32)
    out = torch.empty(N, dtype=getattr(torch, str(float_dtype)), device="xpu")
    kernel(raw.to(tdtype).to("xpu"), out)
    expected = ((raw & 0x7F) | 0x10).to(tdtype)
    assert torch.equal(out.cpu().view(tdtype), expected)


@tilelang.testing.requires_xpu
def test_xpu_gemm_on_tensors_from_pointer_table():
    # T.make_tensor over an address loaded from a pointer table: the pointer
    # is declared with its element type, which the DPAS global-operand block
    # loads deduce (examples/grouped_gemm fwd_ptr).
    G, M, N, K, BM, BN, BK = 2, 64, 64, 64, 64, 64, 32

    @T.prim_func
    def main(A_ptrs: T.Tensor((G,), T.ptr), B: T.Tensor((K, N), T.float16), C: T.Tensor((G, M, N), T.float32)):
        with T.Kernel(G, threads=128) as g:
            A = T.make_tensor(A_ptrs[g], (M, K), T.float16)
            A_s = T.alloc_shared((BM, BK), T.float16)
            B_s = T.alloc_shared((BK, BN), T.float16)
            C_l = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C_l)
            for k in T.Pipelined(K // BK, num_stages=1):
                T.copy(A[0, k * BK], A_s)
                T.copy(B[k * BK, 0], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[g, 0, 0])

    kernel = tilelang.compile(main, target="xpu")
    a = [torch.randn(M, K, dtype=torch.float16, device="xpu") for _ in range(G)]
    # XPU device addresses have the top bit set: store the bits as int64.
    ptrs = torch.tensor([p - (1 << 64) if p >= 1 << 63 else p for p in (t.data_ptr() for t in a)], dtype=torch.int64, device="xpu")
    b = torch.randn(K, N, dtype=torch.float16, device="xpu")
    c = torch.empty(G, M, N, dtype=torch.float32, device="xpu")
    kernel(ptrs, b, c)
    torch.testing.assert_close(c, torch.stack([t.float() @ b.float() for t in a]), rtol=1e-2, atol=1e-2)
    assert "half_t* A" in kernel.get_kernel_source()


@tilelang.testing.requires_xpu
def test_xpu_graph_capture_and_replay():
    # Launches go to the current queue, so torch.xpu.graph records them.
    N = 1 << 16
    kernel = tilelang.compile(_vadd(N), target="xpu")
    a = torch.randn(N, device="xpu")
    b = torch.randn(N, device="xpu")
    c = torch.empty(N, device="xpu")
    kernel(a, b, c)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        kernel(a, b, c)
    for _ in range(2):
        a.normal_()
        c.fill_(-1)
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(c, a + b)


@tilelang.testing.requires_xpu
def test_xpu_graph_capture_rejects_global_workspaces():
    N = 4096

    @T.prim_func
    def two_pass(X: T.Tensor((N,), T.float32), Y: T.Tensor((N,), T.float32)):
        W = T.alloc_global((N,), T.float32)
        with T.Kernel(N // 256, threads=256) as bx:
            for i in T.Parallel(256):
                W[bx * 256 + i] = X[bx * 256 + i] * 2
        with T.Kernel(N // 256, threads=256) as bx:
            for i in T.Parallel(256):
                Y[bx * 256 + i] = W[bx * 256 + i] + 1

    kernel = tilelang.compile(two_pass, target="xpu")
    x = torch.ones(N, device="xpu")
    y = torch.empty_like(x)
    kernel(x, y)
    torch.testing.assert_close(y, torch.full_like(x, 3))
    graph = torch.xpu.XPUGraph()
    with pytest.raises(Exception, match="cannot be captured in an XPU graph"), torch.xpu.graph(graph):
        kernel(x, y)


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


def _offset_scores(S=256, D=64, BM=64, BN=32):
    """Out = Q[start + rows] @ K^T with the row offset read from memory, as in
    varlen attention: the last Q tile reaches past the tensor, and T.copy
    reads those rows as zero."""

    @T.prim_func
    def main(
        Q: T.Tensor((S, D), T.float16), K: T.Tensor((S, D), T.float16), Start: T.Tensor((1,), T.int32), Out: T.Tensor((S, S), T.float32)
    ):
        with T.Kernel(S // BM, threads=128) as bx:
            Q_shared = T.alloc_shared((BM, D), T.float16)
            K_shared = T.alloc_shared((BN, D), T.float16)
            acc = T.alloc_fragment((BM, BN), T.float32)
            start = Start[0]
            T.copy(Q[start + bx * BM : start + bx * BM + BM, :], Q_shared)
            for n in T.serial(S // BN):
                T.copy(K[n * BN : (n + 1) * BN, :], K_shared)
                T.gemm(Q_shared, K_shared, acc, transpose_B=True, clear_accum=True)
                T.copy(acc, Out[bx * BM : (bx + 1) * BM, n * BN : (n + 1) * BN])

    return main


def test_xpu_gemm_global_operands_pass_unbounded_rows():
    # Q's tile start is unknown, so its rows may leave the tensor: still
    # rewritten (block loads read such rows as zero), and the per-element
    # fallback guards them. K's tile is in bounds and unguarded.
    # The GEMM is the kernel's only one, so its fallback stays in the loop
    # and reads out of line (tl::load_guarded_cold).
    src = _lower_source(_offset_scores(), GLOBAL_OPERANDS)
    assert "group_local_memory" not in src
    assert "tl::block_load_2d<2, 16, 16, 1>(A_local" in src
    assert "tl::load_guarded_cold(Q, 64, 256," in src
    assert "tl::load_guarded" not in src.replace("tl::load_guarded_cold(Q", "")
    # Likewise a GEMM whose last row tile is partial (M = 200), and one whose
    # last column tile is (N = 200): B's columns are guarded too.
    src = _lower_source(_gemm(200, 256, 256, 64, 64, 32, T.float16), GLOBAL_OPERANDS)
    assert "tl::block_load_2d<" in src and "tl::load_guarded_cold(A, 256, 200," in src
    src = _lower_source(_gemm(256, 200, 256, 64, 64, 32, T.float16), GLOBAL_OPERANDS)
    assert "group_local_memory" not in src and "tl::block_load_2d_vnni<" in src
    assert "tl::load_guarded_2d_cold(B, 200, 256, 200," in src


def _dyn_gemm(dtype=T.float16, accum=T.float32, trans_A=False, trans_B=False, BM=128, BN=128, BK=32, threads=128):
    """C = A @ B with symbolic M, N and K, as in examples/dynamic_shape."""
    M, N, K = T.dynamic("m"), T.dynamic("n"), T.dynamic("k")
    a_shape, a_tile = ((K, M), (BK, BM)) if trans_A else ((M, K), (BM, BK))
    b_shape, b_tile = ((N, K), (BN, BK)) if trans_B else ((K, N), (BK, BN))

    @T.prim_func
    def main(A: T.Tensor(a_shape, dtype), B: T.Tensor(b_shape, dtype), C: T.Tensor((M, N), accum)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=threads) as (bx, by):
            As = T.alloc_shared(a_tile, dtype)
            Bs = T.alloc_shared(b_tile, dtype)
            Cl = T.alloc_fragment((BM, BN), accum)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
                if trans_A:
                    T.copy(A[k * BK, by * BM], As)
                else:
                    T.copy(A[by * BM, k * BK], As)
                if trans_B:
                    T.copy(B[bx * BN, k * BK], Bs)
                else:
                    T.copy(B[k * BK, bx * BN], Bs)
                T.gemm(As, Bs, Cl, transpose_A=trans_A, transpose_B=trans_B)
            T.copy(Cl, C[by * BM, bx * BN])

    return main


def _few_row_attention(threads, H=16, N=32, D=128):
    """softmax(Q K^T) V for H = 16 rows, as sparse MLA with 16 heads: with 8
    or more sub-groups, the 16 x 32 scores have fewer DPAS tiles than
    sub-groups, while the 16 x 128 output, which shares their rows, does
    not."""

    @T.prim_func
    def main(
        Q: T.Tensor((H, D), T.float16),
        K: T.Tensor((N, D), T.float16),
        V: T.Tensor((N, D), T.float16),
        O: T.Tensor((H, D), T.float32),
        L: T.Tensor((H,), T.float32),
    ):
        with T.Kernel(1, threads=threads) as _:
            Qs = T.alloc_shared((H, D), T.float16)
            Ks = T.alloc_shared((N, D), T.float16)
            Vs = T.alloc_shared((N, D), T.float16)
            Ps = T.alloc_shared((H, N), T.float16)
            s = T.alloc_fragment((H, N), T.float32)
            o = T.alloc_fragment((H, D), T.float32)
            m = T.alloc_fragment((H,), T.float32)
            row_sum = T.alloc_fragment((H,), T.float32)
            T.copy(Q, Qs)
            T.copy(K, Ks)
            T.copy(V, Vs)
            T.clear(s)
            T.gemm(Qs, Ks, s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
            T.reduce_max(s, m, dim=1)
            for i, j in T.Parallel(H, N):
                s[i, j] = T.exp(s[i, j] - m[i])
            T.reduce_sum(s, row_sum, dim=1)
            T.copy(s, Ps)
            T.clear(o)
            T.gemm(Ps, Vs, o, policy=T.GemmWarpPolicy.FullRow)
            for i, j in T.Parallel(H, D):
                o[i, j] = o[i, j] / row_sum[i]
            T.copy(o, O)
            for i in T.Parallel(H):
                L[i] = m[i] + T.log(row_sum[i])

    return main


def test_xpu_gemm_replicated_tiles_codegen():
    # 8 sub-groups for 4 score tiles: both GEMMs use DPAS, sub-groups past
    # the score's tiles repeating one, so its rows stay on the threads of the
    # output's rows (with FMA, the row max and sum conflicted with them).
    src = _lower_source(_few_row_attention(128))
    assert src.count("tl::dpas_m8n16k16(") >= 2


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("threads", [64, 128, 256])
def test_xpu_gemm_replicated_tiles(threads):
    # Row sums over the replicated scores count each column once.
    kernel = tilelang.compile(_few_row_attention(threads), target="xpu", out_idx=[3, 4])
    q = torch.randn(16, 128, device="xpu", dtype=torch.float16) / 4
    k = torch.randn(32, 128, device="xpu", dtype=torch.float16) / 4
    v = torch.randn(32, 128, device="xpu", dtype=torch.float16)
    o, lse = kernel(q, k, v)
    s = q.float() @ k.float().t()
    p = torch.softmax(s, dim=1)
    torch.testing.assert_close(o, p.half().float() @ v.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, torch.logsumexp(s, dim=1), atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_xpu
def test_xpu_gemm_replicated_tiles_atomic_add():
    # A 16 x 16 C on 8 sub-groups is held four times; an atomic add out of
    # it still adds each element once.
    M = N = K = 16

    @T.prim_func
    def main(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(1, threads=128) as _:
            As = T.alloc_shared((M, K), T.float16)
            Bs = T.alloc_shared((K, N), T.float16)
            acc = T.alloc_fragment((M, N), T.float32)
            T.copy(A, As)
            T.copy(B, Bs)
            T.clear(acc)
            T.gemm(As, Bs, acc)
            T.atomic_add(C, acc)

    kernel = tilelang.compile(main, target="xpu")
    assert "tl::dpas_m8n16k16(" in kernel.get_kernel_source()
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    c = torch.ones(M, N, device="xpu", dtype=torch.float32)
    kernel(a, b, c)
    torch.testing.assert_close(c, 1 + a.float() @ b.float(), atol=1e-2, rtol=1e-2)


def test_xpu_gemm_global_operands_pass_symbolic_shapes():
    # Symbolic M, N and K: the operands still come from global memory. The
    # kernel checks the surfaces' sizes as it starts (tl::block_io_ok), once,
    # choosing between a copy of the body with block loads and one with
    # guarded per-element loads; prefetches check the sizes themselves.
    src = _lower_source(_dyn_gemm())
    assert "group_local_memory" not in src
    check = "if (tl::block_io_ok(A, (k * 2), m, (k * 2)) && tl::block_io_ok(B, (n * 2), k, (n * 2))) {"
    assert src.count(check) == 1 and src.index(check) < src.index("for (int k_1 = 0;")
    assert "tl::block_load_2d<2, 16, 16, 1>(A_local, 0, A, (k * 2), m, (k * 2)," in src
    assert "tl::block_load_2d_vnni<2, 16, 16, 2>(B_local" in src
    assert "tl::block_prefetch_2d_sized<" in src and "tl::block_prefetch_2d<" not in src
    # Both rows and columns of each operand may leave the tensor.
    assert re.search(r"< m\) & \([^;]*< k\)\)\) \{\n\s*condval = A\[", src)
    assert re.search(r"< k\) & \([^;]*< n\)\)\) \{\n\s*condval_1 = B\[", src)
    # B's size is symbolic: the kernel rasterizes in row panels only when it
    # is over 16 MB.
    assert "> (int64_t)16777216)) ? tl::rasterization2DRow<4>(__tl_item) : tl::BlockIndex{" in src
    # A transposed operand, and int8.
    src = _lower_source(_dyn_gemm(trans_A=True, trans_B=True))
    assert "tl::block_load_2d_transpose<" in src and "tl::block_io_ok(A, (m * 2), k, (m * 2))" in src
    src = _lower_source(_dyn_gemm(T.int8, T.int32, trans_B=True, BK=64))
    assert "tl::block_load_2d<1," in src and "tl::block_io_ok(B, k, n, k)" in src


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "dtype,accum,trans_A,trans_B",
    [
        (T.float16, T.float32, False, False),
        (T.bfloat16, T.float32, False, False),
        (T.float16, T.float32, True, False),
        (T.bfloat16, T.float32, False, True),
        (T.float16, T.float32, True, True),
        (T.int8, T.int32, False, True),
    ],
)
def test_xpu_gemm_symbolic_shapes_runs(dtype, accum, trans_A, trans_B):
    # Block loads where the sizes allow them, per-element loads where they do
    # not: K = 36 gives a 72-byte pitch, not a multiple of 16; K = 8 rows of
    # 16 bytes, under 64; skew = 1 misaligns A.
    int8 = dtype == T.int8
    kernel = tilelang.compile(_dyn_gemm(dtype, accum, trans_A, trans_B, BK=64 if int8 else 32), target="xpu")
    tdtype = {T.float16: torch.float16, T.bfloat16: torch.bfloat16, T.int8: torch.int8}[dtype]

    def rand(shape, skew=0):
        n = shape[0] * shape[1]
        if int8:
            flat = torch.randint(-4, 4, (n + skew,), device="xpu", dtype=torch.int8)
        else:
            flat = torch.randn(n + skew, device="xpu", dtype=tdtype)
        return flat[skew:].view(shape)

    for M, N, K, skew in [(256, 256, 256, 0), (1000, 776, 336, 0), (129, 130, 36, 0), (64, 64, 8, 0), (300, 256, 64, 1)]:
        a = rand((K, M) if trans_A else (M, K), skew)
        b = rand((N, K) if trans_B else (K, N))
        c = torch.empty(M, N, device="xpu", dtype=torch.int32 if int8 else torch.float32)
        kernel(a, b, c)
        ref = (a.t() if trans_A else a).float() @ (b.t() if trans_B else b).float()
        torch.testing.assert_close(c.float(), ref, atol=0 if int8 else 0.1, rtol=0 if int8 else 1e-2)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("skew", [0, 8])
@pytest.mark.parametrize("trans_B", [False, True])
def test_xpu_gemm_global_operands_pass_unbounded_cols_runs(skew, trans_B):
    # N = 200 and K = 72: tiles run past B's (and, with K, A's) columns. skew
    # = 8 elements moves A and B off the 64-byte alignment of block loads, so
    # the out-of-line per-element fallback runs.
    M, N, K = 256, 200, 72
    kernel = tilelang.compile(_gemm(M, N, K, 64, 64, 32, T.float16, trans_B=trans_B), target="xpu", out_idx=[2])
    assert "group_local_memory" not in kernel.get_kernel_source()
    b_shape = (N, K) if trans_B else (K, N)
    a = torch.randn(M * K + skew, device="xpu", dtype=torch.float16)[skew:].view(M, K)
    b = torch.randn(b_shape[0] * b_shape[1] + skew, device="xpu", dtype=torch.float16)[skew:].view(b_shape)
    ref = a.float() @ (b.t() if trans_B else b).float()
    torch.testing.assert_close(kernel(a, b), ref, atol=0.1, rtol=1e-2)


def _gemm_strided_b(M, N, K, ldb, dtype, b_last_stride=1):
    """128x128x32 GEMM whose B rows are `ldb` elements apart (padded rows)."""

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.StridedTensor((K, N), (ldb, b_last_stride), dtype), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(N, 128), T.ceildiv(M, 128), threads=128) as (bx, by):
            As = T.alloc_shared((128, 32), dtype)
            Bs = T.alloc_shared((32, 128), dtype)
            Cl = T.alloc_fragment((128, 128), T.float32)
            T.clear(Cl)
            for k in T.Pipelined(T.ceildiv(K, 32), num_stages=2):
                T.copy(A[by * 128, k * 32], As)
                T.copy(B[k * 32, bx * 128], Bs)
                T.gemm(As, Bs, Cl)
            T.copy(Cl, C[by * 128, bx * 128])

    return main


def test_xpu_gemm_global_operands_strided_codegen():
    # Padded rows: B is block-loaded with the padded pitch (B60: a B of 6144
    # columns with rows 6208 apart runs at 85 TFLOPS, 46 unpadded).
    src = _lower_source(_gemm_strided_b(512, 384, 256, 448, T.float16))
    assert "group_local_memory" not in src
    assert re.search(r"tl::block_load_2d_vnni<[^>]*>\(B_local, [^;]*B, 768, 256, 896,", src)
    # A symbolic row stride is checked as the kernel runs.
    src = _lower_source(_gemm_strided_b(512, 384, 256, T.dynamic("ldb"), T.float16))
    assert "tl::block_io_ok(B, 768, 256, (ldb * 2))" in src
    # Rows closer than their width overlap, and a strided last dimension is
    # not a row: B goes through shared memory.
    for ldb, last in ((256, 1), (384 * 2, 2)):
        src = _lower_source(_gemm_strided_b(512, 384, 256, ldb, T.float16, last))
        assert not re.search(r"tl::block_load_2d\w*<[^>]*>\(B_local", src)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype,tdtype", [(T.float16, torch.float16), (T.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize("symbolic", [False, True])
def test_xpu_gemm_global_operands_strided_runs(dtype, tdtype, symbolic):
    M, N, K, pad = 512, 384, 256, 64
    kernel = tilelang.compile(_gemm_strided_b(M, N, K, T.dynamic("ldb") if symbolic else N + pad, dtype), target="xpu")
    a = torch.randn(M, K, device="xpu", dtype=tdtype)
    # A symbolic stride takes any padding; one that breaks the 16-byte pitch
    # rule (3 elements) runs the per-element fallback.
    for p in (pad, 8, 3, 0) if symbolic else (pad,):
        b = torch.randn(K, N + p, device="xpu", dtype=tdtype)[:, :N]
        c = torch.empty(M, N, device="xpu", dtype=torch.float32)
        kernel(a, b, c)
        torch.testing.assert_close(c, a.float() @ b.float(), atol=0.1, rtol=1e-2)


def test_xpu_short_circuit_codegen():
    # && and || evaluate both sides when both are cheap and cannot fault, so
    # IGC predicates instead of branching; a load keeps the short circuit.
    N = 1024

    @T.prim_func
    def main(A: T.Tensor((N,), T.float32), B: T.Tensor((N,), T.float32), C: T.Tensor((N,), T.float32), n: T.int32, m: T.int32):
        with T.Kernel(N // 256, threads=256) as bx:
            for i in T.Parallel(256):
                B[bx * 256 + i] = T.if_then_else(bx * 256 + i >= n or bx * 256 + i < m, 0.0, A[bx * 256 + i])
                C[bx * 256 + i] = T.if_then_else(bx * 256 + i < n and A[bx * 256 + i] > 0, 1.0, 0.0)

    src = _lower_source(main)
    assert re.search(r"\(n <= [^;]*\) \| \(", src)
    assert re.search(r"< n\) && \(0\.0+e\+00f < A\[", src)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("skew", [0, 1])
def test_xpu_gemm_global_operands_pass_unbounded_rows_runs(skew):
    # skew = 1 misaligns Q, so the per-element fallback runs.
    S, D = 256, 64
    kernel = tilelang.compile(_offset_scores(S, D), target="xpu", out_idx=[3], pass_configs=GLOBAL_OPERANDS)
    q = (torch.randn(S * D + skew, dtype=torch.float16, device="xpu"))[skew:].view(S, D)
    k = torch.randn(S, D, dtype=torch.float16, device="xpu")
    for start in (0, 40):
        rows = torch.zeros(S, D, dtype=torch.float32, device="xpu")
        rows[: S - start] = q[start:].float()
        out = kernel(q, k, torch.tensor([start], dtype=torch.int32, device="xpu"))
        torch.testing.assert_close(out, rows @ k.float().t(), atol=1e-2, rtol=1e-2)


def _convert(src_dtype, dst_dtype, N=1 << 16):
    @T.prim_func
    def main(A: T.Tensor((N,), src_dtype), B: T.Tensor((N,), dst_dtype)):
        with T.Kernel(N // 1024, threads=256) as bx:
            for i in T.Parallel(1024):
                B[bx * 1024 + i] = A[bx * 1024 + i]

    return main


def test_xpu_bf16_vector_convert_codegen():
    # float <-> bf16 vectors convert in one call, not element by element.
    src = _lower_source(_convert(T.float32, T.bfloat16))
    assert "= tl::bf16_from_float(*(float4*)" in src
    src = _lower_source(_convert(T.bfloat16, T.float32))
    assert "= tl::float_from_bf16(*(bfloat16x4*)" in src


@tilelang.testing.requires_xpu
def test_xpu_bf16_vector_convert():
    N = 1 << 16
    to_bf16 = tilelang.compile(_convert(T.float32, T.bfloat16, N), target="xpu", out_idx=[1])
    to_f32 = tilelang.compile(_convert(T.bfloat16, T.float32, N), target="xpu", out_idx=[1])
    # Random finite bit patterns, half of them exact ties (low half 0x8000),
    # so round-to-nearest-even is checked bit for bit against torch.
    bits = torch.randint(0, 0x7F7FFFFF, (N,), dtype=torch.int32)
    bits[::2] = (bits[::2] & ~0xFFFF) | 0x8000
    bits[1::4] |= -0x80000000
    a = bits.view(torch.float32).to("xpu")
    assert torch.equal(to_bf16(a).view(torch.int16), a.bfloat16().view(torch.int16))
    b = torch.randint(0, 0x7F80, (N,), dtype=torch.int16).view(torch.bfloat16).to("xpu")
    assert torch.equal(to_f32(b), b.float())


def _addx_return_prev(lanes, dtype):
    atomic = T.atomic_addx2 if lanes == 2 else T.atomic_addx4

    @T.prim_func
    def main(Dst: T.Tensor((lanes,), dtype), Val: T.Tensor((lanes,), dtype), Prev: T.Tensor((lanes,), dtype)):
        with T.Kernel(1, threads=1):
            Prev[0:lanes] = atomic(Dst[0:lanes], Val[0:lanes], return_prev=True)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "lanes,dtype",
    [(2, T.float32), (4, T.float32), (2, T.float16), (2, T.bfloat16), (4, T.float16), (4, T.bfloat16)],
)
def test_xpu_atomic_addx_return_prev(lanes, dtype):
    kernel = tilelang.compile(_addx_return_prev(lanes, dtype), target="xpu")
    assert f"AtomicAddx{lanes}Ret<" in kernel.get_kernel_source()
    tdtype = getattr(torch, str(dtype))
    dst = torch.arange(1, lanes + 1, dtype=tdtype, device="xpu")
    val = 10 * dst
    expected_prev, expected_dst = dst.clone(), dst + val
    prev = torch.zeros_like(dst)
    kernel(dst, val, prev)
    torch.testing.assert_close(prev, expected_prev)
    torch.testing.assert_close(dst, expected_dst)


def _launch_sized_shared():
    length = T.dynamic("len", dtype=T.int32)

    @T.prim_func
    def main(A: T.Tensor[(length,), T.int32], B: T.Tensor[(length,), T.int32]):
        with T.Kernel(1, threads=64):
            S = T.alloc_shared((length,), T.int32, scope="shared.dyn")
            T.copy(A, S)
            for i in T.Parallel(length):
                B[i] = S[length - 1 - i]

    return main


def test_xpu_launch_sized_shared_memory_codegen():
    # The buffer comes from a trailing work_group_memory argument.
    src = _lower_source(_launch_sized_shared())
    assert "work_group_memory<unsigned char[]> __tl_dyn_smem) {" in src
    assert "(&__tl_dyn_smem[0])" in src and "group_local_memory" not in src


@tilelang.testing.requires_xpu
def test_xpu_launch_sized_shared_memory():
    # Each launch sizes the shared buffer anew, larger and smaller again.
    kernel = tilelang.compile(_launch_sized_shared(), target="xpu")
    for n in (100, 6000, 200, 100):
        a = torch.randint(0, 1000, (n,), dtype=torch.int32, device="xpu")
        b = torch.empty_like(a)
        kernel(a, b)
        torch.testing.assert_close(b, a.flip(0))


def _pipelined_cumsum(M=4, N=256, BN=64):
    # The row reaches S_shared through A_shared, and the in-place cumsum
    # writes S_shared again in the same iteration.
    @T.prim_func
    def main(A: T.Tensor((M, N), T.float32), B: T.Tensor((M, N), T.float32)):
        with T.Kernel(M, threads=128) as bx:
            A_shared = T.alloc_shared((BN,), T.float32)
            S_shared = T.alloc_shared((BN,), T.float32)
            for k in T.Pipelined(N // BN, num_stages=2):
                T.copy(A[bx, k * BN], A_shared)
                for i in T.Parallel(BN):
                    S_shared[i] = A_shared[i]
                T.cumsum(src=S_shared, dim=0)
                for i in T.Parallel(BN):
                    B[bx, k * BN + i] = S_shared[i]

    return main


@tilelang.testing.requires_xpu
def test_xpu_pipelined_cumsum_keeps_shared_copy():
    # DirectGlobalReads keeps A_shared: reading A directly would make the
    # S_shared store a stage-0 copy that conflicts with the stage-1 cumsum.
    kernel = tilelang.compile(_pipelined_cumsum(), target="xpu", out_idx=-1)
    assert " A_shared = " in kernel.get_kernel_source()
    a = torch.randn(4, 256, device="xpu")
    torch.testing.assert_close(kernel(a), a.view(4, 4, 64).cumsum(-1).view(4, 256), atol=1e-3, rtol=1e-3)


@tilelang.testing.requires_xpu
def test_xpu_kernel_without_tensor_arguments():
    # No XPU tensor means no torch.xpu stream: the runtime's own queue runs it.
    @T.prim_func
    def main():
        with T.Kernel(1, threads=128):
            tid = T.get_thread_binding()
            T.device_assert(tid == tid)

    kernel = tilelang.compile(main, target="xpu")
    kernel()
    kernel()


def _any_all(scope, N=8, dtype=T.bool):
    @T.prim_func
    def main(Mask: T.Tensor((4, N), dtype), Out: T.Tensor((4, 2), T.int32)):
        with T.Kernel(4, threads=16) as bx:
            if scope == "global":
                any_v = T.any_of(Mask[bx, 0:N])
                all_v = T.all_of(Mask[bx, 0:N])
            else:
                buf = T.alloc_shared((N,), dtype) if scope == "shared" else T.alloc_local((N,), dtype)
                T.copy(Mask[bx, 0:N], buf)
                any_v = T.any_of(buf)
                all_v = T.all_of(buf)
            if T.get_thread_binding() == 0:
                Out[bx, 0] = T.Cast(T.int32, any_v)
                Out[bx, 1] = T.Cast(T.int32, all_v)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "scope,dtype",
    [("global", T.bool), ("shared", T.bool), ("local", T.bool), ("global", T.uint8), ("shared", T.uint8), ("local", T.uint8)],
)
def test_xpu_any_all_of(scope, dtype):
    kernel = tilelang.compile(_any_all(scope, dtype=dtype), target="xpu")
    src = kernel.get_kernel_source()
    assert "tl::Any(" in src and "tl::All(" in src
    # Rows: none, some, and all set, and a single element set.
    mask = torch.zeros(4, 8, dtype=torch.bool, device="xpu")
    mask[1, :3] = True
    mask[2] = True
    mask[3, 7] = True
    out = torch.zeros(4, 2, dtype=torch.int32, device="xpu")
    kernel(mask if dtype == T.bool else mask.to(torch.uint8), out)
    expected = torch.stack([mask.any(1), mask.all(1)], 1).int()
    torch.testing.assert_close(out, expected)


def _alloc_global(N=4096, BN=256):
    # A T.alloc_global workspace written by one kernel and read by the next.
    @T.prim_func
    def main(A: T.Tensor((N,), T.float32), B: T.Tensor((N,), T.float32)):
        W = T.alloc_global((N,), T.float32)
        with T.Kernel(T.ceildiv(N, BN), threads=BN) as bx:
            for i in T.Parallel(BN):
                W[bx * BN + i] = A[bx * BN + i] * 2
        with T.Kernel(T.ceildiv(N, BN), threads=BN) as bx:
            for i in T.Parallel(BN):
                B[bx * BN + i] = W[N - 1 - (bx * BN + i)] + 1

    return main


@tilelang.testing.requires_xpu
def test_xpu_alloc_global():
    # The host allocates the workspace for each call and frees it once the
    # queue is idle, so back-to-back calls stay correct.
    kernel = tilelang.compile(_alloc_global(), target="xpu", out_idx=[1])
    assert "TVMBackendAllocWorkspace(14," in kernel.get_host_source()
    for _ in range(20):
        a = torch.randn(4096, device="xpu")
        torch.testing.assert_close(kernel(a), (a * 2).flip(0) + 1)


def _bool_vector_loops(case, N=64):
    @T.prim_func
    def main(X: T.Tensor((N,), T.float32), M: T.Tensor((N,), T.bool), O: T.Tensor((N,), T.bool), OI: T.Tensor((N,), T.int32)):
        with T.Kernel(1, threads=8):
            buf = T.alloc_local((8,), T.bool)
            for t in T.serial(N // 8):
                for i in T.vectorized(8):
                    buf[i] = M[t * 8 + i]
                for i in T.vectorized(8):
                    if case == "copy":
                        O[t * 8 + i] = buf[i]
                    elif case == "compare":
                        O[t * 8 + i] = X[t * 8 + i] > 0
                    elif case == "not":
                        O[t * 8 + i] = not buf[i]
                    elif case == "and":
                        O[t * 8 + i] = buf[i] and (X[t * 8 + i] > 0)
                    else:
                        OI[t * 8 + i] = T.Cast(T.int32, buf[i])

    return main


def _vector_constructor(vector_dtype):
    dtype, lanes = vector_dtype.split("x")
    lanes = int(lanes)

    @T.prim_func
    def main(A: T.Tensor((lanes,), dtype), B: T.Tensor((lanes,), dtype)):
        with T.Kernel(1, threads=1):
            v = T.alloc_local((1,), vector_dtype)
            # T.<dtype>x<N>(...) builds the vector with a Shuffle.
            v[0] = getattr(T, vector_dtype)(*[A[lanes - 1 - j] + T.cast(1, dtype) for j in range(lanes)])
            B_vec = T.Tensor((1,), vector_dtype, B.data)
            B_vec[0] = v[0]

    return main


@pytest.mark.parametrize(
    "vector_dtype,constructor",
    [("float32x4", "(float4{(A[3] + "), ("int8x4", "(char4{((signed char)((A[3] + "), ("bfloat16x2", "(bfloat16x2{{(A[1] + ")],
)
def test_xpu_vector_constructor_source(vector_dtype, constructor):
    # A clang vector type takes float4{a, b, ...}, not float4(a, b, ...).
    src = _lower_source(_vector_constructor(vector_dtype))
    assert f"v[0] = {constructor}" in src


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("vector_dtype", ["float32x4", "float16x2", "bfloat16x2", "int32x4", "int8x4", "uint8x4"])
def test_xpu_vector_constructor(vector_dtype):
    dtype, lanes = vector_dtype.split("x")
    kernel = tilelang.compile(_vector_constructor(vector_dtype), target="xpu")
    a = torch.arange(int(lanes), device="xpu").to(getattr(torch, dtype))
    b = torch.empty_like(a)
    kernel(a, b)
    assert torch.equal(b, a.flip(0) + 1)


@pytest.mark.parametrize("case", ["copy", "compare", "not", "and", "cast"])
def test_xpu_bool_vector_loops_source(case):
    # ScalarizeBoolVectorLoops leaves no vector of bool (stored as signed
    # char): each bool lane is its own access in an unrolled loop.
    src = _lower_source(_bool_vector_loops(case))
    body = src[src.index("void main_kernel(") :]
    assert not re.search(r"\b(u?char|bool)\d+\b", body)
    assert "for (int vec = 0; vec < 8; ++vec)" in body
    assert "buf[vec] = ((signed char)(((bool)(M[((t * 8) + vec)]))));" in body


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("case", ["copy", "compare", "not", "and", "cast"])
def test_xpu_bool_vector_loops(case):
    # Vectorized loops converting to or from bool would need bool vectors;
    # ScalarizeBoolVectorLoops unrolls them instead.
    kernel = tilelang.compile(_bool_vector_loops(case), target="xpu")
    x = torch.randn(64, device="xpu")
    m = torch.rand(64, device="xpu") > 0.5
    o = torch.zeros(64, dtype=torch.bool, device="xpu")
    oi = torch.zeros(64, dtype=torch.int32, device="xpu")
    kernel(x, m, o, oi)
    if case == "cast":
        torch.testing.assert_close(oi, m.int())
        return
    expected = {"copy": m, "compare": x > 0, "not": ~m, "and": m & (x > 0)}[case]
    assert torch.equal(o, expected)
    # Stored bools are 0 or 1, never the -1 of a vector comparison.
    assert int(o.view(torch.uint8).max()) <= 1


SUB_GROUP_32 = {"kind": "xpu", "arch": "bmg", "thread_warp_size": 32}


def test_xpu_sub_group_size_must_be_16_or_32():
    with pytest.raises(ValueError, match="must be 16 or 32"):
        Target({"kind": "xpu", "arch": "bmg", "thread_warp_size": 8})


def test_xpu_sub_group_32_codegen():
    target = Target(SUB_GROUP_32)
    with target:
        src = tilelang.lower(_softmax(), target=target, enable_device_compile=False).kernel_source
    assert "TL_XPU_KERNEL(32) void main_kernel(" in src
    # The reduce, scan and warp templates read the size from this macro.
    assert src.index("#define TL_XPU_SUB_GROUP_SIZE 32") < src.index("#include <tl_templates/xpu/common.h>")
    assert "TL_XPU_SUB_GROUP_SIZE" not in _lower_source(_softmax(), KEEP_16_LANES)


def _lanes(threads):
    @T.prim_func
    def main(A: T.Tensor((threads,), T.int32)):
        with T.Kernel(1, threads=threads):
            A[T.get_thread_binding()] = T.get_lane_idx()

    return main


@pytest.mark.parametrize(
    "func,configs,lanes",
    [
        (_lanes(128), None, 32),
        (_lanes(128), KEEP_16_LANES, 16),
        (_lanes(48), None, 16),  # not a multiple of 32
        (_softmax(), None, 32),
        (_gemm(128, 128, 64, 64, 64, 32, T.float16, threads=128), None, 16),  # DPAS
    ],
    ids=["no-gemm", "kept-16", "48-threads", "softmax", "gemm"],
)
def test_xpu_auto_sub_group_size(func, configs, lanes):
    # Kernels without GEMMs, whose thread count is a multiple of 32, get
    # 32-lane sub-groups; DPAS and 2D block I/O keep GEMM kernels at 16.
    assert f"TL_XPU_KERNEL({lanes}) void main_kernel(" in _lower_source(func, configs)


def _sub_group_ops(M=64, N=256, BM=4, threads=128):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), T.float32),
        RowMax: T.Tensor((M,), T.float32),
        RowSum: T.Tensor((M,), T.float32),
        Scan: T.Tensor((M, N), T.float32),
        Lanes: T.Tensor((threads,), T.float32),
    ):
        with T.Kernel(M // BM, threads=threads) as bx:
            F = T.alloc_fragment((BM, N), T.float32)
            mx = T.alloc_fragment((BM,), T.float32)
            sm = T.alloc_fragment((BM,), T.float32)
            S = T.alloc_shared((BM, N), T.float32)
            T.copy(A[bx * BM, 0], F)
            T.reduce_max(F, mx, dim=1)
            T.reduce_sum(F, sm, dim=1)
            T.copy(mx, RowMax[bx * BM])
            T.copy(sm, RowSum[bx * BM])
            T.copy(A[bx * BM, 0], S)
            T.cumsum(src=S, dim=1)
            T.copy(S, Scan[bx * BM, 0])
            tx = T.get_thread_binding()
            if bx == 0:
                Lanes[tx] = T.warp_reduce_sum(T.Cast(T.float32, tx))

    return main


@tilelang.testing.requires_xpu
def test_xpu_sub_group_32_ops():
    # Reductions, scans and warp reductions run on 32-lane sub-groups.
    kernel = tilelang.compile(_sub_group_ops(), target=SUB_GROUP_32)
    assert "TL_XPU_KERNEL(32)" in kernel.get_kernel_source()
    a = torch.randn(64, 256, device="xpu")
    row_max, row_sum = torch.empty(64, device="xpu"), torch.empty(64, device="xpu")
    scan, lanes = torch.empty_like(a), torch.empty(128, device="xpu")
    kernel(a, row_max, row_sum, scan, lanes)
    torch.testing.assert_close(row_max, a.amax(1))
    torch.testing.assert_close(row_sum, a.sum(1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(scan, a.cumsum(1), rtol=1e-4, atol=1e-4)
    tid = torch.arange(128, device="xpu", dtype=torch.float32)
    expected = (tid // 32 * 32 * 32 + 31 * 32 / 2).to(torch.float32)
    torch.testing.assert_close(lanes, expected)


def _rescaled_accumulator(accumulator, dtype=T.float16):
    # A flash-attention-shaped accumulator: rescaled between the GEMMs that
    # accumulate onto it, then read once more after the loop.
    @T.prim_func
    def main(
        A: T.Tensor((4, 128, 64), dtype),
        B: T.Tensor((4, 64, 64), dtype),
        Scale: T.Tensor((4,), T.float32),
        C: T.Tensor((128, 64), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_shared = T.alloc_shared((128, 64), dtype)
            B_shared = T.alloc_shared((64, 64), dtype)
            C_acc = accumulator((128, 64), T.float32)
            C_frag = T.alloc_fragment((128, 64), T.float32)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k, 0, 0], A_shared)
                T.copy(B[k, 0, 0], B_shared)
                if k > 0:
                    T.copy(C_acc, C_frag)
                    for i, j in T.Parallel(128, 64):
                        C_frag[i, j] *= Scale[k]
                    T.copy(C_frag, C_acc)
                T.gemm(A_shared, B_shared, C_acc, transpose_B=True, clear_accum=k == 0)
            T.copy(C_acc, C_frag)
            T.copy(C_frag, C)

    return main


def _alloc_scopes(func):
    scopes = []
    tirx.stmt_functor.post_order_visit(
        func.body, lambda n: scopes.extend(b.scope() for b in n.alloc_buffers) if isinstance(n, tirx.SBlock) else None
    )
    return scopes


def test_xpu_tensor_memory_becomes_fragment():
    # Tensor memory is a work-group-wide GEMM accumulator, which on XPU lives
    # in registers: LegalizeCUDAScopes makes it a fragment, so the kernel
    # compiles as if written with T.alloc_fragment.
    func = _rescaled_accumulator(T.alloc_tmem)
    assert "shared.tmem" in _alloc_scopes(func)
    mod = tilelang.xpu.transform.LegalizeCUDAScopes()(tvm.IRModule({"main": func}))
    scopes = _alloc_scopes(mod["main"])
    assert "shared.tmem" not in scopes and scopes.count("local.fragment") == 2
    assert _lower_source(func) == _lower_source(_rescaled_accumulator(T.alloc_fragment))


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_xpu_tensor_memory_accumulator(dtype):
    kernel = tilelang.compile(_rescaled_accumulator(T.alloc_tmem, dtype), target="xpu", out_idx=[3])
    a = torch.randn((4, 128, 64), device="xpu", dtype=dtype.as_torch())
    b = torch.randn((4, 64, 64), device="xpu", dtype=dtype.as_torch())
    scale = torch.rand((4,), device="xpu") + 0.5
    expected = torch.zeros((128, 64), device="xpu")
    for k in range(4):
        expected = expected * scale[k] + a[k].float() @ b[k].float().T
    torch.testing.assert_close(kernel(a, b, scale), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "alloc,match",
    [
        (
            tilelang.language.alloc_barrier,
            r"T\.alloc_barrier \(CUDA mbarrier, buffer bar\) is not supported by the XPU backend: XPU has no mbarriers",
        ),
        (tilelang.language.alloc_cluster_barrier, r"T\.alloc_cluster_barrier \(buffer bar\) is not supported by the XPU backend"),
    ],
)
def test_xpu_mbarriers_are_rejected(alloc, match):
    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), C: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            s = T.alloc_shared((128,), T.float32)
            bar = alloc(128)
            s[tx] = A[tx]
            tilelang.language.mbarrier_arrive(bar[0])
            tilelang.language.mbarrier_wait_parity(bar[0], 0)
            C[tx] = s[127 - tx]

    with pytest.raises(ValueError, match=match):
        _lower_source(main)


def _shuffle(op, lane, width):
    @T.prim_func
    def main(A: T.Tensor((32,), T.float32), B: T.Tensor((32,), T.float32)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            B[tx] = getattr(T, op)(A[tx], lane, width=width)

    return main


@pytest.mark.parametrize(
    "op,lane,width,fits",
    [
        # An xor mask below 16 stays inside each 16-lane half of a 32-lane warp.
        ("shfl_xor", 8, 32, True),
        ("shfl_down", 0, 32, True),
        ("shfl_down", 4, 16, True),
        ("shfl_sync", 3, 16, True),
        ("shfl_xor", 16, 32, False),
        ("shfl_down", 1, 32, False),
        ("shfl_up", 2, 32, False),
        ("shfl_sync", 0, 32, False),
    ],
)
def test_xpu_shuffle_must_fit_sub_group(op, lane, width, fits):
    # A sub-group shuffle cannot read another sub-group's lanes, so a shuffle
    # that would on a CUDA warp of its width is rejected instead of returning
    # unspecified values; 32-lane sub-groups compile it.
    func = _shuffle(op, lane, width)
    if fits:
        _lower_source(func, KEEP_16_LANES)
    else:
        with pytest.raises(ValueError, match=rf"T\.{op} with width 32 can read lanes outside the 16-lane XPU sub-group"):
            _lower_source(func, KEEP_16_LANES)
    with Target(SUB_GROUP_32) as target:
        tilelang.lower(func, target=target, enable_device_compile=False)
    # Without a GEMM the kernel gets 32-lane sub-groups by default.
    assert "TL_XPU_KERNEL(32)" in _lower_source(func)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("op,lane", [("shfl_xor", 16), ("shfl_down", 3), ("shfl_up", 5), ("shfl_sync", 21)])
def test_xpu_sub_group_32_shuffles(op, lane):
    kernel = tilelang.compile(_shuffle(op, lane, 32), target=SUB_GROUP_32)
    a = torch.arange(32, device="xpu", dtype=torch.float32)
    b = torch.empty_like(a)
    kernel(a, b)
    src = {
        "shfl_xor": [i ^ lane for i in range(32)],
        "shfl_down": [i + lane if i + lane < 32 else i for i in range(32)],
        "shfl_up": [i - lane if i >= lane else i for i in range(32)],
        "shfl_sync": [lane] * 32,
    }[op]
    assert b.tolist() == [float(i) for i in src]


@tilelang.testing.requires_xpu
def test_xpu_sub_group_32_gemm_uses_fma():
    # DPAS needs 16-lane sub-groups, so T.gemm falls back to FMA.
    kernel = tilelang.compile(_gemm(128, 128, 64, 64, 64, 32, T.float16, threads=128), target=SUB_GROUP_32, out_idx=[2])
    assert "tl::dpas_" not in kernel.get_kernel_source()
    a = torch.randn(128, 64, dtype=torch.float16, device="xpu")
    b = torch.randn(64, 128, dtype=torch.float16, device="xpu")
    torch.testing.assert_close(kernel(a, b), a.float() @ b.float(), rtol=1e-2, atol=1e-2)


# Misaligned arguments. Intel GPUs do not fault on a misaligned vector access,
# as CUDA does; they read or write the aligned block below the address. So
# every kernel given a tensor that starts inside its storage (a view such as
# x[1:]) must either compute the right result or have the launch reject it.
# These kernels cover the ways global memory is read and written: vectorized
# element-wise copies, copies into shared memory and fragments, 2D block loads
# of GEMM operands, scans and atomics.

_TORCH_DTYPES = {T.float16: torch.float16, T.bfloat16: torch.bfloat16, T.float32: torch.float32}


def _misaligned_copy(dtype, N=4096, B=1024):
    @T.prim_func
    def main(A: T.Tensor((N,), dtype), Out: T.Tensor((N,), dtype)):
        with T.Kernel(N // B, threads=128) as bx:
            for i in T.Parallel(B):
                Out[bx * B + i] = A[bx * B + i] * 2

    return main, lambda a: [a * 2]


def _misaligned_cumsum(dtype, M=64, N=128, BM=4):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)):
        with T.Kernel(M // BM, threads=128) as bx:
            # An fp32 scan: in bf16, the running sums of 128 elements round off.
            S = T.alloc_shared((BM, N), T.float32)
            T.copy(A[bx * BM, 0], S)
            T.cumsum(src=S, dim=1)
            T.copy(S, Out[bx * BM, 0])

    return main, lambda a: [a.float().cumsum(1).to(a.dtype)]


def _misaligned_atomic(dtype, M=64, N=128, BM=16):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((N,), T.float32)):
        with T.Kernel(M // BM, threads=128) as bx:
            F = T.alloc_fragment((BM, N), T.float32)
            T.copy(A[bx * BM, 0], F)
            for i, j in T.Parallel(BM, N):
                T.atomic_add(Out[j], F[i, j])

    return main, lambda a: [a.float().sum(0)]


def _misaligned_softmax(dtype, M=64, N=256, BM=4):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)):
        with T.Kernel(M // BM, threads=128) as bx:
            F = T.alloc_fragment((BM, N), T.float32)
            mx = T.alloc_fragment((BM,), T.float32)
            T.copy(A[bx * BM, 0], F)
            T.reduce_max(F, mx, dim=1)
            for i, j in T.Parallel(BM, N):
                F[i, j] = F[i, j] - mx[i]
            T.copy(F, Out[bx * BM, 0])

    return main, lambda a: [(a.float() - a.float().amax(1, keepdim=True)).to(a.dtype)]


def _misaligned_gemm(dtype, M=128, N=128, K=64):
    return _gemm(M, N, K, 64, 64, 32, dtype, threads=128), lambda a, b: [a.float() @ b.float()]


_MISALIGNED_KERNELS = {
    "copy": (_misaligned_copy, [(4096,)], [(4096,)], {}),
    "cumsum": (_misaligned_cumsum, [(64, 128)], [(64, 128)], {}),
    "atomic": (_misaligned_atomic, [(64, 128)], [(128,)], {}),
    "softmax": (_misaligned_softmax, [(64, 256)], [(64, 256)], {}),
    "gemm_shared": (_misaligned_gemm, [(128, 64), (64, 128)], [(128, 128)], SHARED_OPERANDS),
    "gemm_global": (_misaligned_gemm, [(128, 64), (64, 128)], [(128, 128)], GLOBAL_OPERANDS),
}


def _view_at(shape, dtype, offset_bytes, fill):
    """A tensor of `shape` that starts `offset_bytes` into its storage."""
    numel = 1
    for extent in shape:
        numel *= extent
    offset = offset_bytes // torch.tensor([], dtype=dtype).element_size()
    storage = torch.zeros(numel + offset, dtype=dtype, device="xpu")
    view = storage[offset : offset + numel].view(shape)
    if fill:
        view.copy_(torch.randn(shape, device="xpu").to(dtype))
    return view


def _misaligned_out_dtype(name, tdtype):
    return torch.float32 if name.startswith("gemm") or name == "atomic" else tdtype


# Only offsets that are a whole number of elements of the shifted tensor.
_MISALIGNED_CASES = [
    pytest.param(name, dtype, offset_bytes, which, id=f"{which}-{offset_bytes}-{dtype}-{name}")
    for which in ("inputs", "outputs")
    for offset_bytes in (0, 2, 4, 8, 16)
    for dtype in (T.float16, T.bfloat16, T.float32)
    for name in _MISALIGNED_KERNELS
    if offset_bytes % (_TORCH_DTYPES[dtype] if which == "inputs" else _misaligned_out_dtype(name, _TORCH_DTYPES[dtype])).itemsize == 0
]


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(("name", "dtype", "offset_bytes", "which"), _MISALIGNED_CASES)
def test_xpu_misaligned_arguments_never_corrupt(name, dtype, offset_bytes, which):
    make, in_shapes, out_shapes, pass_configs = _MISALIGNED_KERNELS[name]
    tdtype = _TORCH_DTYPES[dtype]
    out_dtype = _misaligned_out_dtype(name, tdtype)
    func, reference = make(dtype)
    kernel = tilelang.compile(func, target="xpu", pass_configs=pass_configs)
    inputs = [_view_at(shape, tdtype, offset_bytes if which == "inputs" else 0, True) for shape in in_shapes]
    expected = reference(*inputs)
    outputs = [_view_at(shape, out_dtype, offset_bytes if which == "outputs" else 0, False) for shape in out_shapes]
    try:
        kernel(*inputs, *outputs)
        torch.xpu.synchronize()
    except ValueError as err:
        # Rejecting is only right for an address the kernel's vector accesses
        # cannot use, and the message must say which alignment they need.
        match = re.search(r"not (\d+)-byte aligned", str(err))
        assert match, err
        assert offset_bytes % int(match.group(1)) != 0, err
        return
    for got, want in zip(outputs, expected):
        tol = 1e-2 if tdtype == torch.float32 else 5e-2
        torch.testing.assert_close(got.float(), want.float(), atol=tol, rtol=tol)


# Partial tiles. Shapes that are not multiples of the kernel's tiles leave the
# last tiles partly outside the tensors: those reads must give zeros (or be
# skipped) and those writes must be dropped. Each output sits between guard
# bands holding a sentinel, so a write past the tensor is caught as well as a
# wrong value.

_GUARD_ELEMS = 256
_SENTINEL = 777.0


def _edge_copy(dtype, M, N, BM=32, BN=64):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            F = T.alloc_fragment((BM, BN), dtype)
            T.copy(A[by * BM, bx * BN], F)
            for i, j in T.Parallel(BM, BN):
                F[i, j] = F[i, j] * 2
            T.copy(F, Out[by * BM, bx * BN])

    return main, lambda a: [a * 2]


def _edge_shared_copy(dtype, M, N, BM=32, BN=64):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            S = T.alloc_shared((BM, BN), dtype)
            T.copy(A[by * BM, bx * BN], S)
            T.copy(S, Out[by * BM, bx * BN])

    return main, lambda a: [a]


def _edge_row_sum(dtype, M, N, BM=4, BN=128):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M,), T.float32)):
        with T.Kernel(T.ceildiv(M, BM), threads=128) as bx:
            F = T.alloc_fragment((BM, BN), T.float32)
            s = T.alloc_fragment((BM,), T.float32)
            T.clear(s)
            for n in T.serial(T.ceildiv(N, BN)):
                T.copy(A[bx * BM, n * BN], F)
                T.reduce_sum(F, s, dim=1, clear=False)
            T.copy(s, Out[bx * BM])

    return main, lambda a: [a.float().sum(1)]


def _edge_cumsum(dtype, M, N, BM=4, BN=128):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(M, BM), threads=128) as bx:
            S = T.alloc_shared((BM, BN), T.float32)
            T.copy(A[bx * BM, 0], S)
            T.cumsum(src=S, dim=1)
            T.copy(S, Out[bx * BM, 0])

    return main, lambda a: [a.float().cumsum(1)]


def _edge_atomic(dtype, M, N, BM=16, BN=64):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((N,), T.float32)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            F = T.alloc_fragment((BM, BN), T.float32)
            T.copy(A[by * BM, bx * BN], F)
            for i, j in T.Parallel(BM, BN):
                if by * BM + i < M and bx * BN + j < N:
                    T.atomic_add(Out[bx * BN + j], F[i, j])

    return main, lambda a: [a.float().sum(0)]


def _edge_gemm(staged_out=False):
    def make(dtype, M, N, K):
        func = _gemm(M, N, K, 64, 64, 32, dtype, threads=128, staged_out=staged_out)
        return func, lambda a, b: [a.float() @ b.float()]

    return make


# name: (kernel, shapes as (M, N) or (M, N, K), output dtype, pass configs)
_EDGE_KERNELS = {
    "copy": (_edge_copy, [(70, 64), (70, 100)], None, {}),
    "shared_copy": (_edge_shared_copy, [(70, 64), (70, 100)], None, {}),
    "row_sum": (_edge_row_sum, [(70, 256), (70, 300)], torch.float32, {}),
    "cumsum": (_edge_cumsum, [(70, 128), (70, 100)], torch.float32, {}),
    "atomic": (_edge_atomic, [(70, 64), (70, 100)], torch.float32, {}),
    "gemm_shared": (_edge_gemm(), [(200, 128, 64), (200, 136, 72)], torch.float32, SHARED_OPERANDS),
    "gemm_global": (_edge_gemm(), [(200, 128, 64), (200, 136, 72)], torch.float32, GLOBAL_OPERANDS),
    "gemm_staged_out": (_edge_gemm(staged_out=True), [(200, 128, 64), (200, 136, 72)], torch.float32, {}),
}


def _guarded(shape, dtype):
    """A zeroed tensor of `shape` between two bands of _SENTINEL, and the storage."""
    numel = 1
    for extent in shape:
        numel *= extent
    storage = torch.full((numel + 2 * _GUARD_ELEMS,), _SENTINEL, dtype=dtype, device="xpu")
    view = storage[_GUARD_ELEMS : _GUARD_ELEMS + numel].view(shape)
    view.zero_()
    return view, storage


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("name", list(_EDGE_KERNELS))
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.float32])
@pytest.mark.parametrize("shape_index", [0, 1], ids=["rows_partial", "all_partial"])
def test_xpu_partial_tiles_stay_inside_tensors(name, dtype, shape_index):
    make, shapes, out_dtype, pass_configs = _EDGE_KERNELS[name]
    tdtype = _TORCH_DTYPES[dtype]
    out_dtype = out_dtype or tdtype
    shape = shapes[shape_index]
    func, reference = make(dtype, *shape)
    kernel = tilelang.compile(func, target="xpu", pass_configs=pass_configs)
    if name.startswith("gemm"):
        M, N, K = shape
        inputs = [torch.randn(M, K, device="xpu").to(tdtype), torch.randn(K, N, device="xpu").to(tdtype)]
        out_shapes = [(M, N)]
    else:
        M, N = shape
        inputs = [torch.randn(M, N, device="xpu").to(tdtype)]
        out_shapes = {"row_sum": [(M,)], "atomic": [(N,)]}.get(name, [(M, N)])
    outputs = [_guarded(s, out_dtype) for s in out_shapes]
    kernel(*inputs, *[view for view, _ in outputs])
    torch.xpu.synchronize()
    for (view, storage), want in zip(outputs, reference(*inputs)):
        guards = torch.cat([storage[:_GUARD_ELEMS], storage[-_GUARD_ELEMS:]])
        assert bool((guards == _SENTINEL).all()), "the kernel wrote outside its output"
        tol = 1e-2 if tdtype == torch.float32 and not name.startswith("gemm") else 5e-2
        torch.testing.assert_close(view.float(), want.float(), atol=tol, rtol=tol)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("view", ["transposed", "every_other_column", "column_slice"])
def test_xpu_strided_views_are_rejected(view):
    # Kernels take packed tensors; a strided view must fail at the call, not
    # be read as if it were packed.
    func, _ = _edge_copy(T.float16, 64, 64)
    kernel = tilelang.compile(func, target="xpu")
    base = torch.randn(64, 128, device="xpu").half()
    a = {"transposed": base[:, :64].t(), "every_other_column": base[:, ::2], "column_slice": base[:, :64]}[view]
    with pytest.raises(RuntimeError, match="strides"):
        kernel(a, torch.zeros(64, 64, device="xpu").half())


@tilelang.testing.requires_xpu
def test_xpu_argument_mismatch_messages():
    # "expected" is the kernel's declared value, "got" the tensor's.
    func, _ = _edge_copy(T.float16, 64, 64)
    kernel = tilelang.compile(func, target="xpu")
    out = torch.zeros(64, 64, device="xpu").half()
    with pytest.raises(RuntimeError, match=r"A shape\[1\] .*expected: 64, got: 32"):
        kernel(torch.zeros(64, 32, device="xpu").half(), out)
    with pytest.raises(RuntimeError, match=r"A strides\[0\] .*expected: 64, got: 128"):
        kernel(torch.zeros(64, 128, device="xpu").half()[:, :64], out)


# Dynamic shapes. The same kernel runs at sizes that are whole tiles, partial
# tiles, less than one tile and a single element, with guard bands around the
# outputs.


def _dynamic_copy(dtype, BM=32, BN=64):
    M, N = T.dynamic("M", dtype=T.int32), T.dynamic("N", dtype=T.int32)

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
            F = T.alloc_fragment((BM, BN), dtype)
            T.copy(A[by * BM, bx * BN], F)
            for i, j in T.Parallel(BM, BN):
                F[i, j] = F[i, j] * 2
            T.copy(F, Out[by * BM, bx * BN])

    return main


def _dynamic_row_sum(dtype, BM=4, BN=128):
    M, N = T.dynamic("M", dtype=T.int32), T.dynamic("N", dtype=T.int32)

    @T.prim_func
    def main(A: T.Tensor((M, N), dtype), Out: T.Tensor((M,), T.float32)):
        with T.Kernel(T.ceildiv(M, BM), threads=128) as bx:
            F = T.alloc_fragment((BM, BN), T.float32)
            s = T.alloc_fragment((BM,), T.float32)
            T.clear(s)
            for n in T.serial(T.ceildiv(N, BN)):
                T.copy(A[bx * BM, n * BN], F)
                T.reduce_sum(F, s, dim=1, clear=False)
            T.copy(s, Out[bx * BM])

    return main


def _dynamic_gemm(dtype, BM=64, BN=64, BK=32, stages=2):
    M, N, K = T.dynamic("M", dtype=T.int32), T.dynamic("N", dtype=T.int32), T.dynamic("K", dtype=T.int32)

    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(T.ceildiv(N, BN), T.ceildiv(M, BM), threads=128) as (bx, by):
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


_DYNAMIC_SIZES = {
    "whole_tiles": (128, 256, 64),
    "partial_tiles": (70, 100, 72),
    "under_one_tile": (5, 7, 9),
    "single_element": (1, 1, 1),
}


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.float32])
@pytest.mark.parametrize("name", ["copy", "row_sum", "gemm_shared", "gemm_global"])
def test_xpu_dynamic_shapes_stay_inside_tensors(name, dtype):
    tdtype = _TORCH_DTYPES[dtype]
    if name == "copy":
        func, configs = _dynamic_copy(dtype), {}
    elif name == "row_sum":
        func, configs = _dynamic_row_sum(dtype), {}
    else:
        func, configs = _dynamic_gemm(dtype), SHARED_OPERANDS if name == "gemm_shared" else GLOBAL_OPERANDS
    kernel = tilelang.compile(func, target="xpu", pass_configs=configs)
    for size, (M, N, K) in _DYNAMIC_SIZES.items():
        if name.startswith("gemm"):
            inputs = [torch.randn(M, K, device="xpu").to(tdtype), torch.randn(K, N, device="xpu").to(tdtype)]
            want, out_shape, out_dtype = inputs[0].float() @ inputs[1].float(), (M, N), torch.float32
        else:
            inputs = [torch.randn(M, N, device="xpu").to(tdtype)]
            if name == "copy":
                want, out_shape, out_dtype = inputs[0] * 2, (M, N), tdtype
            else:
                want, out_shape, out_dtype = inputs[0].float().sum(1), (M,), torch.float32
        view, storage = _guarded(out_shape, out_dtype)
        kernel(*inputs, view)
        torch.xpu.synchronize()
        guards = torch.cat([storage[:_GUARD_ELEMS], storage[-_GUARD_ELEMS:]])
        assert bool((guards == _SENTINEL).all()), f"{size}: the kernel wrote outside its output"
        tol = 1e-2 if tdtype == torch.float32 else 5e-2
        torch.testing.assert_close(view.float(), want.float(), atol=tol, rtol=tol, msg=lambda m, size=size: f"{size}: {m}")


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("stages", [1, 2, 3])
@pytest.mark.parametrize("operands", ["shared", "global"])
@pytest.mark.parametrize("trans_B", [False, True])
def test_xpu_pipelined_gemm_partial_tiles(dtype, stages, operands, trans_B):
    # Pipelined K loops whose last K, M and N tiles are partial.
    M, N, K = 200, 136, 104
    tdtype = _TORCH_DTYPES[dtype]
    func = _gemm(M, N, K, 64, 64, 32, dtype, stages=stages, trans_B=trans_B)
    kernel = tilelang.compile(func, target="xpu", pass_configs=SHARED_OPERANDS if operands == "shared" else GLOBAL_OPERANDS)
    a = torch.randn(M, K, device="xpu").to(tdtype)
    b = torch.randn(N, K, device="xpu").to(tdtype) if trans_B else torch.randn(K, N, device="xpu").to(tdtype)
    view, storage = _guarded((M, N), torch.float32)
    kernel(a, b, view)
    torch.xpu.synchronize()
    guards = torch.cat([storage[:_GUARD_ELEMS], storage[-_GUARD_ELEMS:]])
    assert bool((guards == _SENTINEL).all()), "the kernel wrote outside its output"
    want = a.float() @ (b.float().t() if trans_B else b.float())
    torch.testing.assert_close(view, want, atol=5e-2, rtol=5e-2)


@tilelang.testing.requires_xpu
def test_xpu_autotune_pass_configs():
    # Tuning over XPU pass configurations, as the user guide suggests for
    # tl.xpu_grf_mode, must return a correct kernel and the config it used.
    from tilelang.autotuner import autotune

    M = N = K = 512
    configs = [
        {"BM": 128, "pass_configs": {"tl.xpu_grf_mode": "128"}},
        {"BM": 128, "pass_configs": {"tl.xpu_grf_mode": "256"}},
        {"BM": 64, "pass_configs": {"tl.xpu_gemm_global_operands": False}},
    ]

    @autotune(configs=configs, warmup=3, rep=5)
    @tilelang.jit(out_idx=[2], target="xpu")
    def tuned(BM=64):
        return _gemm(M, N, K, BM, 128, 32, T.float16, threads=256)

    result = tuned()
    assert result.config in configs
    a = torch.randn(M, K, device="xpu", dtype=torch.float16)
    b = torch.randn(K, N, device="xpu", dtype=torch.float16)
    torch.testing.assert_close(result(a, b), a.float() @ b.float(), atol=1e-2, rtol=1e-2)


def _row_max_min(dtype, width, nan_propagate=False):
    @T.prim_func
    def main(A: T.Tensor((4, width), dtype), Max: T.Tensor((4,), dtype), Min: T.Tensor((4,), dtype), EMax: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=width) as _:
            F = T.alloc_fragment((4, width), dtype)
            mx = T.alloc_fragment((4,), dtype)
            mn = T.alloc_fragment((4,), dtype)
            T.copy(A, F)
            T.reduce_max(F, mx, dim=1, nan_propagate=nan_propagate)
            T.reduce_min(F, mn, dim=1, nan_propagate=nan_propagate)
            T.copy(mx, Max)
            T.copy(mn, Min)
            for i in T.Parallel(4):
                EMax[i] = T.max(A[i, 0], A[i, 1])

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16])
@pytest.mark.parametrize("width", [16, 64])
def test_xpu_max_min_ignore_nan(dtype, width):
    # As CUDA's fmaxf / __hmax: max and min skip NaN. Row 0 is NaN but for one
    # 3.0. Row 3 is all NaN: T.max of two NaNs is NaN, and the reductions give
    # their identity, -inf for max and +inf for min, as on CUDA.
    tdtype = _TORCH_DTYPES[dtype]
    a = torch.zeros(4, width, device="xpu")
    a[0] = float("nan")
    a[0, 1] = 3.0
    a[1, 0], a[1, 1] = float("inf"), -float("inf")
    a[2] = -0.0
    a[3] = float("nan")
    a = a.to(tdtype)
    kernel = tilelang.compile(_row_max_min(dtype, width), target="xpu")
    mx, mn, emax = (torch.empty(4, dtype=tdtype, device="xpu") for _ in range(3))
    kernel(a, mx, mn, emax)
    nan = float("nan")
    torch.testing.assert_close(mx.float().cpu(), torch.tensor([3.0, float("inf"), 0.0, -float("inf")]), rtol=0, atol=0)
    torch.testing.assert_close(mn.float().cpu(), torch.tensor([3.0, -float("inf"), 0.0, float("inf")]), equal_nan=True, rtol=0, atol=0)
    assert bool(torch.signbit(mx[2]))  # max(-0.0, -0.0) stays -0.0
    torch.testing.assert_close(emax.float().cpu(), torch.tensor([3.0, float("inf"), 0.0, nan]), equal_nan=True, rtol=0, atol=0)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_xpu_max_min_nan_propagate(dtype):
    # nan_propagate=True (CUDA's __hmax_nan): any NaN makes the result NaN.
    tdtype = _TORCH_DTYPES[dtype]
    a = torch.randn(4, 64, device="xpu").to(tdtype)
    a[0, 5] = float("nan")
    kernel = tilelang.compile(_row_max_min(dtype, 64, nan_propagate=True), target="xpu")
    mx, mn, emax = (torch.empty(4, dtype=tdtype, device="xpu") for _ in range(3))
    kernel(a, mx, mn, emax)
    assert bool(mx[0].isnan()) and bool(mn[0].isnan())
    torch.testing.assert_close(mx[1:], a[1:].amax(1), rtol=0, atol=0)
    torch.testing.assert_close(mn[1:], a[1:].amin(1), rtol=0, atol=0)


def test_xpu_max_min_nan_propagate_needs_16bit_output():
    # As on CUDA, only float16 / bfloat16 reductions have the NaN-propagating
    # form; float32 is a compile error, not a silent fallback.
    with pytest.raises(ValueError, match="requires float16 or bfloat16 output, got float32"):
        tilelang.compile(_row_max_min(T.float32, 16, nan_propagate=True), target={"kind": "xpu", "arch": "bmg"})


def _sub_range_reduce(op, width, thread_offset, batch, rows=4):
    # Work-items thread_offset .. thread_offset + width - 1 own the rows; the
    # others, below them, take no part, so the reduction runs under an if.
    @T.prim_func
    def main(A: T.Tensor((rows, width, 1), T.int32), Out: T.Tensor((rows, 1), T.int32)):
        with T.Kernel(1, threads=max(32, width + thread_offset)):
            src = T.alloc_fragment((rows, width, 1), T.int32)
            dst = T.alloc_fragment((rows, 1), T.int32)
            T.annotate_layout(
                {
                    src: T.Fragment(src.shape, forward_fn=lambda r, c, g: (thread_offset + c + g, r)),
                    dst: T.Fragment(dst.shape, forward_fn=lambda r, g, rep: (thread_offset + rep + g, r), replicate=width),
                }
            )
            T.copy(A, src)
            getattr(T, "reduce_" + op)(src, dst, dim=1, batch=batch)
            T.copy(dst, Out)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("op", ["sum", "max"])
@pytest.mark.parametrize(
    ("width", "thread_offset", "batch"),
    [(64, 32, 1), (32, 16, 1), (64, 64, 1), (128, 32, 1), (64, 32, 2), (256, 256, 4), (64, 0, 1), (256, 0, 1)],
)
def test_xpu_reduce_thread_sub_range(op, width, thread_offset, batch):
    # The steps across sub-groups synchronize with named barriers over the
    # participating work-items, as CUDA's use bar.sync with a thread count. A
    # work-group barrier under the if hung, or gave wrong sums every run.
    kernel = tilelang.compile(_sub_range_reduce(op, width, thread_offset, batch), out_idx=-1, target="xpu")
    source = kernel.get_kernel_source()
    assert f"{thread_offset}, {width}" in source  # the AllReduce's range
    if thread_offset and batch == 1:
        # ThreadSync's barrier between the rows' reductions is under the if
        # too, so it is a named barrier as well.
        assert "tl::named_barrier_wait" in source
    assert f"tl::make_named_barrier<{width}>" in source
    a = torch.randint(-1000, 1000, (4, width, 1), dtype=torch.int32, device="xpu")
    expected = (a.sum(1) if op == "sum" else a.amax(1)).to(torch.int32)
    for _ in range(5):
        torch.testing.assert_close(kernel(a), expected, rtol=0, atol=0)


def test_xpu_reduce_thread_sub_range_needs_whole_sub_groups():
    # A named barrier counts sub-groups, so the range must start on one.
    with pytest.raises(Exception, match="requires a warp-aligned participating thread range, got base 8"):
        tilelang.compile(_sub_range_reduce("sum", 64, 8, 1), out_idx=-1, target={"kind": "xpu", "arch": "bmg"})


def _divergent_scan(threads, part, steps):
    # A suffix scan by work-items 0 .. part - 1 under an if, between named
    # barriers (T.sync_threads(id, count)), with an if that diverges within a
    # sub-group between them, as in examples/deepseek_v32/topk_selector.py.
    @T.prim_func
    def main(A: T.Tensor((threads,), T.int32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            s = T.alloc_shared((threads,), T.int32)
            v = T.alloc_var(T.int32)
            s[tx] = 1
            T.sync_threads()
            if tx < part:
                for i in T.serial(steps):
                    T.sync_threads(3, part)
                    if tx + (1 << i) < part:
                        v = s[tx] + s[tx + (1 << i)]
                    T.sync_threads(3, part)
                    if tx + (1 << i) < part:
                        s[tx] = v
            T.sync_threads()
            A[tx] = s[tx]

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(("threads", "part", "steps"), [(1024, 256, 8), (256, 256, 8), (64, 32, 2)])
def test_xpu_named_barriers_around_divergent_code(threads, part, steps):
    # IGC copied inline-asm named barriers into both sides of a branch that
    # diverges within a sub-group; the sub-group signaled twice and the kernel
    # hung. IGC's own named barriers are convergent.
    kernel = tilelang.compile(_divergent_scan(threads, part, steps), target="xpu")
    assert f"tl::make_named_barrier<{part}>" in kernel.get_kernel_source()
    a = torch.zeros(threads, dtype=torch.int32, device="xpu")
    kernel(a)
    expected = torch.ones(threads, dtype=torch.int32)
    expected[:part] = torch.clamp(part - torch.arange(part), max=1 << steps).int()
    torch.testing.assert_close(a.cpu(), expected, rtol=0, atol=0)


def _many_sub_group_reductions(count):
    @T.prim_func
    def main(A: T.Tensor((count, 64), T.float32), O: T.Tensor((count,), T.float32)):
        with T.Kernel(1, threads=64):
            f = T.alloc_fragment((1, 64), T.float32)
            r = T.alloc_fragment((1,), T.float32)
            for i in T.unroll(count, explicit=True):
                T.copy(A[i : i + 1, :], f)
                T.reduce_sum(f, r, dim=1)
                O[i] = r[0]

    return main


@tilelang.testing.requires_xpu
def test_xpu_reductions_share_a_named_barrier():
    # IGC gives each named_barrier_init call its own hardware barrier, of 31.
    # Reductions over the same thread range share one, made at kernel entry,
    # so 40 of them fit.
    kernel = tilelang.compile(_many_sub_group_reductions(40), target="xpu")
    source = kernel.get_kernel_source()
    assert source.count("tl::make_named_barrier<") == 1
    a = torch.randn(40, 64, device="xpu")
    o = torch.empty(40, device="xpu")
    kernel(a, o)
    torch.testing.assert_close(o, a.sum(1), rtol=1e-5, atol=1e-4)


def _distinct_partial_syncs(count):
    @T.prim_func
    def main(A: T.Tensor((64,), T.int32)):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            if tx < 32:
                for i in T.unroll(count, explicit=True):
                    T.sync_threads(i + 1, 32)
            A[tx] = tx

    return main


def test_xpu_named_barrier_limit():
    # A work-group has 31 named barriers; IGC crashed on a 32nd.
    xpu = {"kind": "xpu", "arch": "bmg"}
    tilelang.compile(_distinct_partial_syncs(31), target=xpu)
    with pytest.raises(ValueError, match="needs 32 named barriers, more than the 31 of a work-group"):
        tilelang.compile(_distinct_partial_syncs(32), target=xpu)


def _row_group_syncs(group, threads=256):
    """Each group of ``group`` threads exchanges values through shared memory
    behind its own barrier, whose id is computed from the thread index."""

    @T.prim_func
    def main(A: T.Tensor((threads,), T.int32), B: T.Tensor((threads,), T.int32)):
        with T.Kernel(1, threads=threads):
            S = T.alloc_shared((threads,), T.int32)
            tid = T.get_thread_binding()
            base = tid // group * group
            S[tid] = A[tid]
            T.sync_threads(tid // group + 1, group)
            B[tid] = S[base + group - 1 - (tid - base)]

    return main


@tilelang.testing.requires_xpu
def test_xpu_sync_threads_runtime_barrier_id():
    # One named barrier per id the expression can take (1..4), picked at run
    # time by a switch; TileKernels' norm_backward syncs each row's threads
    # this way.
    kernel = tilelang.compile(_row_group_syncs(64), target="xpu")
    source = kernel.get_kernel_source()
    assert source.count("tl::make_named_barrier<64>") == 4
    assert "switch (" in source
    a = torch.randint(0, 1 << 20, (256,), dtype=torch.int32, device="xpu")
    b = torch.empty_like(a)
    kernel(a, b)
    assert torch.equal(b.cpu(), a.cpu().view(4, 64).flip(1).reshape(-1))


def test_xpu_sync_threads_unbounded_barrier_id():
    @T.prim_func
    def main(A: T.Tensor((64,), T.int32)):
        with T.Kernel(1, threads=64):
            tx = T.get_thread_binding()
            T.sync_threads(A[0], 64)
            A[tx] = tx

    with pytest.raises(ValueError, match="barrier id with at most 31 values the compiler can bound"):
        _lower_source(main)


def _kernel_asserts(limit):
    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
        with T.Kernel(1, threads=128):
            tid = T.get_thread_binding()
            T.device_assert(tid < limit)
            T.device_assert(A[tid] >= 0, "A must be nonnegative")
            assert tid < limit, "tid out of range"
            B[tid] = A[tid] + T.float32(1)

    return main


@tilelang.testing.requires_xpu
def test_xpu_kernel_asserts_hold():
    # T.device_assert and a plain assert in the kernel body print debug.h's
    # device checks; the host error call CodeGenC prints for an AssertStmt
    # does not compile in a kernel.
    kernel = tilelang.compile(_kernel_asserts(128), target="xpu", out_idx=[1])
    source = kernel.get_kernel_source()
    assert "device_assert_with_msg(" in source
    assert "A must be nonnegative" in source
    assert '"tid out of range"' in source
    assert "TVMFFIErrorSetRaisedFromCStrParts" not in source
    a = torch.arange(128, dtype=torch.float32, device="xpu")
    torch.testing.assert_close(kernel(a), a + 1)


@tilelang.testing.requires_xpu
def test_xpu_failing_kernel_assert_aborts(tmp_path):
    # A failing device assert reports its message and work-item ids, and the
    # SYCL runtime later aborts the process (after the synchronize here, at
    # exit); run it in a child.
    script = tmp_path / "fail.py"
    script.write_text(
        textwrap.dedent(
            """
            import torch, tilelang
            from tilelang.xpu import language as T

            @T.prim_func
            def main(A: T.Tensor((128,), T.float32), B: T.Tensor((128,), T.float32)):
                with T.Kernel(1, threads=128):
                    tid = T.get_thread_binding()
                    T.device_assert(A[tid] >= 0, "A must be nonnegative")
                    B[tid] = A[tid]

            kernel = tilelang.compile(main, target="xpu")
            a = torch.arange(128, dtype=torch.float32, device="xpu") - 64
            kernel(a, torch.empty_like(a))
            torch.xpu.synchronize()
            """
        )
    )
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=600)
    assert run.returncode != 0, run.stdout[-2000:]
    assert "A must be nonnegative" in run.stdout + run.stderr, (run.stdout + run.stderr)[-2000:]


def _conditional_atomic():
    @T.prim_func
    def main(A: T.Tensor((128,), T.float32), B: T.Tensor((1,), T.float32)):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                T.atomic_add(B[0], T.if_then_else(A[i] > 0, A[i], -A[i]))

    return main


@tilelang.testing.requires_xpu
def test_xpu_shared_atomic_add_return_prev():
    """int32 T.atomic_add on shared memory returns the previous value: a
    per-bucket histogram whose returned positions are each bucket's 0..15
    (as in testing/python/metal/test_metal_int32_atomics.py)."""

    @T.prim_func
    def histogram(indices: T.Tensor((64,), T.int32), counts: T.Tensor((4,), T.int32), positions: T.Tensor((64,), T.int32)):
        with T.Kernel(1, threads=64):
            lane = T.get_thread_binding(0)
            shared = T.alloc_shared((4,), T.int32)
            if lane < 4:
                shared[lane] = 0
            T.sync_threads()
            bucket = indices[lane]
            positions[lane] = T.atomic_add(shared[bucket], 1, return_prev=True)
            T.sync_threads()
            if lane < 4:
                counts[lane] = shared[lane]

    kernel = tilelang.compile(histogram, target="xpu")
    indices = torch.arange(64, dtype=torch.int32, device="xpu") % 4
    counts = torch.empty(4, dtype=torch.int32, device="xpu")
    positions = torch.empty(64, dtype=torch.int32, device="xpu")
    kernel(indices, counts, positions)
    assert counts.cpu().tolist() == [16] * 4
    for bucket in range(4):
        assert sorted(positions.cpu()[bucket::4].tolist()) == list(range(16))


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("num_stages", [0, 2, 3])
def test_xpu_persistent_num_stages(num_stages):
    """T.Persistent with num_stages (as the Ascend examples use it): 10 tiles
    over 4 work-groups, each tile copied through shared memory and scaled."""
    tiles, rows, cols, groups = 10, 16, 64, 4

    @T.prim_func
    def scale(x: T.Tensor((tiles * rows, cols), T.float32), y: T.Tensor((tiles * rows, cols), T.float32)):
        with T.Kernel(groups, threads=128) as bid:
            xs = T.alloc_shared((rows, cols), T.float32)
            for (t,) in T.Persistent([tiles], groups, bid, num_stages=num_stages):
                T.copy(x[t * rows, 0], xs)
                for i, j in T.Parallel(rows, cols):
                    y[t * rows + i, j] = xs[i, j] * 3 + t

    kernel = tilelang.compile(scale, target="xpu")
    # Integers: x * 3 + t is exact with or without a fused multiply-add.
    x = torch.randint(-1000, 1000, (tiles * rows, cols), device="xpu").float()
    y = torch.full_like(x, -1)
    kernel(x, y)
    expected = x * 3 + torch.arange(tiles, device="xpu").repeat_interleave(rows)[:, None]
    torch.testing.assert_close(y, expected, atol=0, rtol=0)


@tilelang.testing.requires_xpu
def test_xpu_atomic_of_conditional_value():
    # if_then_else prints a temporary and an if; they must come before the
    # atomic that adds the temporary.
    kernel = tilelang.compile(_conditional_atomic(), target="xpu")
    source = kernel.get_kernel_source()
    assert source.index("condval =") < source.index("AtomicAdd(")
    a = torch.randn(128, device="xpu")
    b = torch.zeros(1, device="xpu")
    kernel(a, b)
    torch.testing.assert_close(b, a.abs().sum(dim=0, keepdim=True))


def _vectorized_atomic(dtype):
    @T.prim_func
    def main(X: T.Tensor((64,), dtype), Out: T.Tensor((64,), dtype)):
        with T.Kernel(1, threads=32):
            T.atomic_add(Out[0:64], X[0:64])

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_xpu_vectorized_atomic_add_of_a_vector(dtype):
    # A vectorized T.atomic_add passes AtomicAddx2 the value as a vector, not
    # a pointer, as on CUDA.
    kernel = tilelang.compile(_vectorized_atomic(dtype), target="xpu")
    assert re.search(r"AtomicAddx2\(\(&\(Out\[.*\]\)\), \*\(", kernel.get_kernel_source())
    tdtype = getattr(torch, str(dtype))
    x = torch.randn(64, device="xpu").to(tdtype)
    out = torch.ones(64, device="xpu", dtype=tdtype)
    kernel(x, out)
    torch.testing.assert_close(out, x + 1, atol=1e-2, rtol=1e-2)


def _int8_iota():
    @T.prim_func
    def main(B: T.Tensor((64,), T.int8)):
        with T.Kernel(1, threads=16):
            for t in T.thread_binding(16, "threadIdx.x"):
                for v in T.vectorized(4):
                    B[t * 4 + v] = T.cast(t * 4 + v, T.int8)

    return main


@tilelang.testing.requires_xpu
def test_xpu_int8_ramp():
    # A ramp of 8-bit integers casts each element: their arithmetic is int,
    # which the char4{...} initializer may not narrow.
    kernel = tilelang.compile(_int8_iota(), target="xpu")
    assert "char4{((signed char)(" in kernel.get_kernel_source()
    b = torch.zeros(64, dtype=torch.int8, device="xpu")
    kernel(b)
    assert torch.equal(b.cpu(), torch.arange(64, dtype=torch.int8))


def _dp4a(n):
    @T.prim_func
    def main(A: T.Tensor((n, 4), T.int8), B: T.Tensor((n, 4), T.int8), C: T.Tensor((n,), T.int32)):
        with T.Kernel(1, threads=n):
            tid = T.get_thread_binding()
            a = T.alloc_local((4,), T.int8)
            b = T.alloc_local((4,), T.int8)
            c = T.alloc_local((1,), T.int32)
            for i in T.serial(4):
                a[i] = A[tid, i]
                b[i] = B[tid, i]
            c[0] = C[tid]
            T.dp4a(a[0], b[0], c[0])
            C[tid] = c[0]

    return main


@tilelang.testing.requires_xpu
def test_xpu_dp4a():
    # Signed 8-bit products, added to the accumulator with 32-bit wrap-around.
    n = 64
    kernel = tilelang.compile(_dp4a(n), target="xpu")
    assert "DP4A(" in kernel.get_kernel_source()
    a = torch.randint(-128, 128, (n, 4), dtype=torch.int8)
    b = torch.randint(-128, 128, (n, 4), dtype=torch.int8)
    c = torch.randint(-(2**31), 2**31 - 1, (n,), dtype=torch.int32)
    c[:4] = 2**31 - 1
    a[:4] = 127
    b[:4] = 127
    expected = ((c.long() + (a.long() * b.long()).sum(1) + 2**31) % 2**32 - 2**31).int()
    out = c.to("xpu")
    kernel(a.to("xpu"), b.to("xpu"), out)
    assert torch.equal(out.cpu(), expected)


def _warp_info(threads, warp_size, warps_per_group):
    @T.prim_func
    def main(Out: T.Tensor((6, threads), T.int32)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            Out[0, tx] = T.get_lane_idx(warp_size)
            Out[1, tx] = T.get_warp_idx(warp_size)
            Out[2, tx] = T.get_warp_idx_sync(warp_size)
            Out[3, tx] = T.get_warp_group_idx(warp_size, warps_per_group)
            Out[4, tx] = T.Cast(T.int32, T.shuffle_elect(64))
            Out[5, tx] = T.Cast(T.int32, T.shuffle_elect(0))

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "target,configs,warp_size,warps_per_group",
    [
        ("xpu", KEEP_16_LANES, None, None),
        ("xpu", None, None, None),  # no GEMM: 32-lane sub-groups
        (SUB_GROUP_32, None, None, None),
        ("xpu", KEEP_16_LANES, 20, 5),
        ("xpu", KEEP_16_LANES, 64, None),
    ],
)
def test_xpu_warp_info(target, configs, warp_size, warps_per_group):
    # The warp defaults to the sub-group, as it defaults to the wavefront on
    # HIP; a warp group to four warps.
    threads = 320
    kernel = tilelang.compile(_warp_info(threads, warp_size, warps_per_group), target=target, out_idx=-1, pass_configs=configs)
    out = kernel().cpu()
    sub_group = 16 if configs is KEEP_16_LANES else 32
    warp = warp_size or sub_group
    tid = torch.arange(threads, dtype=torch.int32)
    assert torch.equal(out[0], tid % warp)
    assert torch.equal(out[1], tid // warp)
    assert torch.equal(out[2], tid // warp)
    assert torch.equal(out[3], tid // (warp * (warps_per_group or 4)))
    assert torch.equal(out[4], (tid % 64 == 0).int())
    assert torch.equal(out[5], (tid == 0).int())


def _bit_search(n):
    @T.prim_func
    def main(
        Masks: T.Tensor((n,), T.uint32),
        Wide: T.Tensor((n,), T.uint64),
        Bases: T.Tensor((n,), T.uint32),
        Offsets: T.Tensor((n,), T.int32),
        Out: T.Tensor((3, n), T.int64),
    ):
        with T.Kernel(1, threads=n):
            tx = T.get_thread_binding()
            Out[0, tx] = T.Cast(T.int64, T.__ffs(Masks[tx]))
            Out[1, tx] = T.Cast(T.int64, T.__ffs(Wide[tx]))
            Out[2, tx] = T.Cast(T.int64, T.__fns(Masks[tx], Bases[tx], Offsets[tx]))

    return main


def _fns_reference(mask, base, offset):
    if offset == 0:
        return base if mask >> base & 1 else 0xFFFFFFFF
    bits = range(base, 32) if offset > 0 else range(base, -1, -1)
    hits = [b for b in bits if mask >> b & 1]
    return hits[abs(offset) - 1] if len(hits) >= abs(offset) else 0xFFFFFFFF


@tilelang.testing.requires_xpu
def test_xpu_ffs_fns():
    # CUDA's __ffs / __ffsll (one-based, 0 for 0) and __fns (base included,
    # upwards for a positive offset, downwards for a negative one).
    n = 256
    gen = torch.Generator().manual_seed(0)
    masks = torch.randint(0, 2**32, (n,), generator=gen, dtype=torch.int64)
    masks[:8] = torch.tensor([0, 1, 0x80000000, 0xFFFFFFFF, 0b1010, 0x00010000, 0b1000, 0b0001])
    wide = masks * 2**32
    wide[0] = 0
    wide[1] = 1
    bases = torch.randint(0, 32, (n,), generator=gen, dtype=torch.int64)
    bases[:8] = torch.tensor([0, 0, 31, 31, 1, 16, 3, 0])
    offsets = torch.randint(-6, 7, (n,), generator=gen, dtype=torch.int64)
    offsets[:8] = torch.tensor([1, 1, -1, -32, 2, 0, -1, 0])
    out = torch.empty(3, n, dtype=torch.int64, device="xpu")
    kernel = tilelang.compile(_bit_search(n), target="xpu")

    def to_xpu(t, dtype):
        return t.to(dtype).to("xpu") if dtype != torch.uint32 else t.to(torch.int32).view(torch.uint32).to("xpu")

    kernel(
        masks.to(torch.int32).to("xpu").view(torch.uint32),
        wide.to("xpu").view(torch.uint64),
        bases.to(torch.int32).to("xpu").view(torch.uint32),
        offsets.to(torch.int32).to("xpu"),
        out,
    )
    out = out.cpu()

    def ffs(x):
        return (x & -x).bit_length()

    m, w, b, o = masks.tolist(), wide.tolist(), bases.tolist(), offsets.tolist()
    assert out[0].tolist() == [ffs(x) for x in m]
    assert out[1].tolist() == [ffs(x % 2**64) for x in w]
    assert out[2].tolist() == [_fns_reference(m[i], b[i], o[i]) for i in range(n)]


def _match(threads):
    @T.prim_func
    def main(Keys: T.Tensor((threads,), T.int32), Out: T.Tensor((5, threads), T.int64)):
        with T.Kernel(1, threads=threads):
            tx = T.get_thread_binding()
            key = Keys[tx]
            Out[0, tx] = T.Cast(T.int64, T.match_any_sync(key))
            # Values that differ only above bit 31 must not match.
            Out[1, tx] = T.Cast(T.int64, T.match_any_sync(T.Cast(T.int64, key) * T.int64(2**32)))
            Out[2, tx] = T.Cast(T.int64, T.match_any_sync(T.Cast(T.float32, key) * T.float32(0.5)))
            Out[3, tx] = T.Cast(T.int64, T.match_all_sync(key))
            Out[4, tx] = T.Cast(T.int64, T.match_any_sync(key, T.uint32(0x5555)))

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("target,configs", [("xpu", KEEP_16_LANES), ("xpu", None), (SUB_GROUP_32, None)])
def test_xpu_match_sync(target, configs):
    # The lanes of the sub-group whose value equals this lane's, bit for bit;
    # match_all gives the mask when all are equal, else 0.
    threads = 64
    sub_group = 16 if configs is KEEP_16_LANES else 32
    keys = torch.randint(0, 3, (threads,), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    keys[sub_group : 2 * sub_group] = 7  # one sub-group all equal
    kernel = tilelang.compile(_match(threads), target=target, out_idx=-1, pass_configs=configs)
    out = kernel(keys.to("xpu")).cpu().tolist()
    full = 2**sub_group - 1
    for t in range(threads):
        first = t // sub_group * sub_group
        group = keys[first : first + sub_group].tolist()
        same = sum(1 << i for i, k in enumerate(group) if k == keys[t])
        assert out[0][t] == out[1][t] == out[2][t] == same
        assert out[3][t] == (full if len(set(group)) == 1 else 0)
        assert out[4][t] == same & 0x5555


def _raw_bits_copy(n):
    @T.prim_func
    def main(X: T.Tensor((n,), T.float32), Y: T.Tensor((5, n), T.float32)):
        with T.Kernel(1, threads=n // 8):
            tx = T.get_thread_binding()
            S = T.alloc_shared((n,), T.float32)
            base = tx * 8
            T.stg32(Y[0, base], T.ldg32(X[base]))
            T.stg64(Y[0, base + 2 : base + 4], T.ldg64(X[base + 2 : base + 4]))
            T.stg128(Y[0, base + 4 : base + 8], T.ldg128(X[base + 4 : base + 8]))
            T.stg256(Y[1, base : base + 8], T.ldg256(X[base : base + 8]))
            # Predicated: odd threads load nothing (0) and store nothing.
            odd = tx % 2 == 1
            T.stg128(Y[2, base : base + 4], T.ldg128(X[base : base + 4], pred=odd == 0))
            T.stg128(Y[2, base + 4 : base + 8], T.ldg128(X[base + 4 : base + 8]), pred=odd == 0)
            T.sts32(S[base], T.ldg32(X[base]))
            T.sts64(S[base + 2 : base + 4], T.ldg64(X[base + 2 : base + 4]))
            T.sts128(S[base + 4 : base + 8], T.ldg128(X[base + 4 : base + 8]))
            T.stg32(Y[3, base], T.lds32(S[base]))
            T.stg64(Y[3, base + 2 : base + 4], T.lds64(S[base + 2 : base + 4]))
            T.stg128(Y[3, base + 4 : base + 8], T.lds128(S[base + 4 : base + 8]))
            for i in T.serial(8):
                Y[4, base + i] = T.__ldg(X[base + i])

    return main


@tilelang.testing.requires_xpu
def test_xpu_raw_bit_loads_and_stores():
    # T.ldg* / stg* / lds* / sts*, 32 to 256 bits, and T.__ldg, as plain
    # loads and stores.
    n = 256
    x = torch.randn(n, device="xpu")
    y = torch.full((5, n), -1.0, device="xpu")
    kernel = tilelang.compile(_raw_bits_copy(n), target="xpu")
    source = kernel.get_kernel_source()
    for name in ("load_global_256", "store_global_128_conditional", "load_global_128_conditional", "load_shared_64"):
        assert f"tl::{name}(" in source
    kernel(x, y)
    y = y.cpu()
    xs = x.cpu()
    for row in (1, 4):
        assert torch.equal(y[row], xs)
    # Rows 0 and 3 copy 32, 64 and 128 bits of each 8 words: word 1 is left.
    want = xs.clone().view(-1, 8)
    want[:, 1] = -1.0
    for row in (0, 3):
        assert torch.equal(y[row], want.view(-1))
    want = xs.clone().view(-1, 8)
    want[1::2, :4] = 0.0
    want[1::2, 4:] = -1.0
    assert torch.equal(y[2], want.view(-1))


def _arrive():
    from tilelang.language.builtin import named_barrier_arrive

    @T.prim_func
    def main(A: T.Tensor((128,), T.int32)):
        with T.Kernel(1, threads=128):
            tx = T.get_thread_binding()
            if tx < 64:
                named_barrier_arrive(1, 128)
            else:
                T.sync_threads(1, 128)
            A[tx] = tx

    return main


def test_xpu_named_barrier_arrive_is_rejected():
    with pytest.raises(Exception, match="named_barrier_arrive is not supported by the XPU backend"):
        tilelang.compile(_arrive(), target="xpu")


def _fill_ones(static_blocks):
    n = T.dynamic("n")

    @T.prim_func
    def main(out: T.Tensor[(n,), T.float32]):
        with T.Kernel(n if static_blocks is None else static_blocks, threads=1) as pid:
            out[pid] = T.float32(1.0)

    return main


@tilelang.testing.requires_xpu
def test_xpu_empty_grid_raises():
    # A zero grid dimension is an error, as on CUDA (issue #1993), not a
    # silent no-op: it usually means an empty input the host did not guard.
    kernel = tilelang.compile(_fill_ones(None), target="xpu")
    out = torch.zeros(4, device="xpu")
    kernel(out)
    assert out.eq(1).all()
    with pytest.raises(ValueError, match="launched with an empty grid"):
        kernel(torch.zeros(0, device="xpu"))
    kernel = tilelang.compile(_fill_ones(0), target="xpu")
    out = torch.zeros(4, device="xpu")
    with pytest.raises(ValueError, match="launched with an empty grid"):
        kernel(out)
    assert out.eq(0).all()


def _expression_shaped_outputs():
    m = T.dynamic("m")
    k = T.dynamic("k")

    @T.prim_func
    def main(
        A: T.Tensor((m,), T.float32),
        D: T.Tensor((k,), T.float32),
        B: T.Tensor((m * 2 + 1,), T.float32),
        C: T.Tensor((T.ceildiv(m, 4), k), T.float32),
    ):
        with T.Kernel(1, threads=1):
            for i in T.serial(m * 2 + 1):
                B[i] = A[i % m] + 1.0
            for i, j in T.grid(T.ceildiv(m, 4), k):
                C[i, j] = T.Cast(T.float32, i * 10 + j)

    return main


@tilelang.testing.requires_xpu
def test_xpu_outputs_shaped_by_expressions():
    # Outputs allocated by the adapter may have dimensions computed from the
    # symbolic ones (m * 2 + 1, ceildiv(m, 4)).
    kernel = tilelang.compile(_expression_shaped_outputs(), target="xpu", out_idx=[2, 3])
    a = torch.arange(37, dtype=torch.float32, device="xpu")
    b, c = kernel(a, torch.zeros(3, device="xpu"))
    assert b.shape == (75,) and c.shape == (10, 3)
    torch.testing.assert_close(b, a.repeat(3)[:75] + 1.0)
    torch.testing.assert_close(c, (torch.arange(10)[:, None] * 10 + torch.arange(3)).float().to("xpu"))


def _vector_select(dtype, lanes):
    @T.prim_func
    def main(A: T.Tensor((lanes,), dtype), B: T.Tensor((lanes,), dtype), C: T.Tensor((2, lanes), dtype)):
        with T.Kernel(1, threads=1):
            for i in T.vectorized(lanes):
                a = A[i]
                b = B[i]
                C[0, i] = T.Select(a > b, a, b + T.cast(1, dtype))
                C[1, i] = T.Select(T.And(a > T.cast(0, dtype), b > T.cast(0, dtype)), a, b)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float32, T.float16, T.bfloat16, T.int32, T.int8])
@pytest.mark.parametrize("lanes", [4, 8])
def test_xpu_vectorized_select(dtype, lanes):
    # A vectorized T.Select has a vector condition, which has no XPU type of
    # its own; it is selected lane by lane (issue #2682).
    if lanes == 8 and dtype in (T.int32, T.float32):
        # Two 4-lane 32-bit selects with an add on one branch, at sub-group
        # size 16: IGC 2.38 compiles them, IGC 2.40 and later crash.
        pytest.skip("IGC 2.40+ crashes (internal compiler error) compiling 8-lane 32-bit selects")
    kernel = tilelang.compile(_vector_select(dtype, lanes), target="xpu")
    assert "auto _cond" in kernel.get_kernel_source()
    tdtype = getattr(torch, str(dtype))
    gen = torch.Generator().manual_seed(lanes)
    a = (torch.randn(lanes, generator=gen) * 4).to(tdtype).to("xpu")
    b = (torch.randn(lanes, generator=gen) * 4).to(tdtype).to("xpu")
    c = torch.empty(2, lanes, dtype=tdtype, device="xpu")
    kernel(a, b, c)
    assert torch.equal(c[0], torch.where(a > b, a, b + 1))
    assert torch.equal(c[1], torch.where((a > 0) & (b > 0), a, b))


def _single_block_gemm(M, N, threads, dtype, policy):
    @T.prim_func
    def main(A: T.Tensor((M, 32), dtype), B: T.Tensor((32, N), dtype), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(1, threads=threads):
            A_shared = T.alloc_shared((M, 32), dtype)
            B_shared = T.alloc_shared((32, N), dtype)
            C_local = T.alloc_fragment((M, N), T.float32)
            T.clear(C_local)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.gemm(A_shared, B_shared, C_local, policy=policy)
            T.copy(C_local, C)

    return main


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("dtype", [T.float16, T.float32])
@pytest.mark.parametrize("M,N", [(16, 104), (48, 64), (288, 8), (16, 16), (8, 16), (96, 40)])
@pytest.mark.parametrize("threads", [64, 224, 256, 384])
def test_xpu_gemm_partitions_cover_or_raise(dtype, M, N, threads):
    # Issue #2537 on XPU: every warp partition either covers the whole tile
    # or is rejected with a clear error, never leaving rows or columns
    # unwritten.
    from tilelang.language import GemmWarpPolicy

    for policy in (GemmWarpPolicy.Square, GemmWarpPolicy.FullRow, GemmWarpPolicy.FullCol):
        try:
            kernel = tilelang.compile(_single_block_gemm(M, N, threads, dtype, policy), target="xpu", out_idx=[2])
        except Exception as err:  # noqa: PERF203
            assert re.search(r"cannot split a \d+x\d+ tile among|FMA fallback .* do not divide", str(err)), str(err)[-500:]
            continue
        tdtype = getattr(torch, str(dtype))
        a = torch.randint(0, 3, (M, 32), dtype=tdtype, device="xpu")
        b = torch.randint(0, 3, (32, N), dtype=tdtype, device="xpu")
        assert torch.equal(kernel(a, b), a.float() @ b.float())


def test_xpu_analyzer_device_info_per_product():
    from tilelang.tools.Analyzer import DeviceInfo

    b580 = DeviceInfo.for_xpu("bmg", "Intel(R) Arc(TM) B580 Graphics", 160)
    assert (b580.clock_ghz, b580.num_cores, b580.bandwidth[1] / 1000) == (2.67, 20, 456)
    b50 = DeviceInfo.for_xpu("bmg", "Intel(R) Arc(TM) Pro B50 Graphics", 128)
    assert (b50.clock_ghz, b50.num_cores, b50.bandwidth[1] / 1000) == (2.6, 16, 224)
    # A product without a table entry keeps its own core count.
    other = DeviceInfo.for_xpu("bmg", "Intel(R) Arc(TM) Pro B70 Graphics", 256)
    assert (other.clock_ghz, other.num_cores) == (None, 32)


@tilelang.testing.requires_xpu
def test_xpu_analyzer_gemm():
    from tilelang.tools.Analyzer import Analyzer, DeviceInfo

    M = N = K = 1024

    @T.prim_func
    def gemm(A: T.Tensor((M, K), T.float16), B: T.Tensor((K, N), T.float16), C: T.Tensor((M, N), T.float32)):
        with T.Kernel(N // 128, M // 128, threads=256) as (bx, by):
            A_s = T.alloc_shared((128, 32), T.float16)
            B_s = T.alloc_shared((32, 128), T.float16)
            C_l = T.alloc_fragment((128, 128), T.float32)
            T.clear(C_l)
            for k in T.Pipelined(K // 32, num_stages=2):
                T.copy(A[by * 128, k * 32], A_s)
                T.copy(B[k * 32, bx * 128], B_s)
                T.gemm(A_s, B_s, C_l)
            T.copy(C_l, C[by * 128, bx * 128])

    device = DeviceInfo.from_current_device()
    assert device.compute_capability in ("bmg", "cri")
    result = Analyzer.analysis(gemm, device)
    assert result.total_flops == 2 * M * N * K
    assert result.expected_tflops > 0 and result.expected_bandwidth_GBps == device.bandwidth[1] / 1000


def _two_gemm_row_sums(policy=T.GemmWarpPolicy.Square):
    # 64x64 and 64x32 GEMMs split 2x4 and 4x2 among 8 sub-groups (Square),
    # so their row sums sit on different threads and the loop adding them has
    # no layout. The pipeline retries with whole-row splits
    # (GemmFullRowSplits), which both GEMMs share.
    M, N1, N2, K = 64, 64, 32, 64

    @T.prim_func
    def row_sums(
        A: T.Tensor((M, K), T.float16),
        B1: T.Tensor((K, N1), T.float16),
        B2: T.Tensor((K, N2), T.float16),
        Out: T.Tensor((M,), T.float32),
    ):
        with T.Kernel(1, threads=128):
            A_s = T.alloc_shared((M, K), T.float16)
            B1_s = T.alloc_shared((K, N1), T.float16)
            B2_s = T.alloc_shared((K, N2), T.float16)
            C1 = T.alloc_fragment((M, N1), T.float32)
            C2 = T.alloc_fragment((M, N2), T.float32)
            s1 = T.alloc_fragment((M,), T.float32)
            s2 = T.alloc_fragment((M,), T.float32)
            T.copy(A, A_s)
            T.copy(B1, B1_s)
            T.copy(B2, B2_s)
            T.gemm(A_s, B1_s, C1, clear_accum=True, policy=policy)
            T.gemm(A_s, B2_s, C2, clear_accum=True, policy=policy)
            T.reduce_sum(C1, s1, dim=1)
            T.reduce_sum(C2, s2, dim=1)
            for i in T.Parallel(M):
                Out[i] = s1[i] + s2[i]

    return row_sums


@pytest.mark.parametrize("policy", ["Square", "FullRow"])
def test_xpu_full_row_split_retry_source(monkeypatch, policy):
    # Only the Square kernel fails layout inference and is retried with
    # GemmFullRowSplits; the retry gives the same code as FullRow.
    retries = []
    full_row_splits = tilelang.xpu.transform.GemmFullRowSplits

    def counted():
        retries.append(policy)
        return full_row_splits()

    monkeypatch.setattr(tilelang.xpu.transform, "GemmFullRowSplits", counted)
    src = _lower_source(_two_gemm_row_sums(getattr(T.GemmWarpPolicy, policy)))
    assert len(retries) == (policy == "Square")
    monkeypatch.undo()
    assert src == _lower_source(_two_gemm_row_sums(T.GemmWarpPolicy.FullRow))


def _attention_rows(H, BI, DV, threads, s_policy, tail_policy):
    # One block of attention: S = Q K^T (+ a tail GEMM into S), row max and
    # sum, O = P V. With more sub-groups than S has DPAS tiles along a
    # dimension, S and O first get different row splits, so m (from S) and
    # alpha (applied to O) conflict; the retry gives every GEMM the same
    # M-only split.
    D, DT, NB = 64, 32, 2

    @T.prim_func
    def attn(
        Q: T.Tensor((H, D), T.bfloat16),
        QT: T.Tensor((H, DT), T.bfloat16),
        K: T.Tensor((NB * BI, D), T.bfloat16),
        KT: T.Tensor((NB * BI, DT), T.bfloat16),
        V: T.Tensor((NB * BI, DV), T.bfloat16),
        O: T.Tensor((H, DV), T.float32),
    ):
        with T.Kernel(1, threads=threads):
            q = T.alloc_shared((H, D), T.bfloat16)
            qt = T.alloc_shared((H, DT), T.bfloat16)
            k = T.alloc_shared((BI, D), T.bfloat16)
            kt = T.alloc_shared((BI, DT), T.bfloat16)
            v = T.alloc_shared((BI, DV), T.bfloat16)
            p = T.alloc_shared((H, BI), T.bfloat16)
            s = T.alloc_fragment((H, BI), T.float32)
            o = T.alloc_fragment((H, DV), T.float32)
            m = T.alloc_fragment((H,), T.float32)
            m_prev = T.alloc_fragment((H,), T.float32)
            alpha = T.alloc_fragment((H,), T.float32)
            l = T.alloc_fragment((H,), T.float32)
            l_i = T.alloc_fragment((H,), T.float32)
            T.copy(Q, q)
            T.copy(QT, qt)
            T.fill(o, 0)
            T.fill(m, -T.infinity(T.float32))
            T.fill(l, 0)
            for b in T.serial(NB):
                T.copy(K[b * BI, 0], k)
                T.copy(KT[b * BI, 0], kt)
                T.copy(V[b * BI, 0], v)
                T.gemm(q, k, s, transpose_B=True, clear_accum=True, policy=s_policy)
                T.gemm(qt, kt, s, transpose_B=True, policy=tail_policy)
                T.copy(m, m_prev)
                T.reduce_max(s, m, dim=1, clear=False)
                for h in T.Parallel(H):
                    alpha[h] = T.exp(m_prev[h] - m[h])
                for h, j in T.Parallel(H, BI):
                    s[h, j] = T.exp(s[h, j] - m[h])
                T.reduce_sum(s, l_i, dim=1)
                for h in T.Parallel(H):
                    l[h] = l[h] * alpha[h] + l_i[h]
                for h, j in T.Parallel(H, DV):
                    o[h, j] = o[h, j] * alpha[h]
                T.copy(s, p)
                T.gemm(p, v, o, policy=s_policy)
            for h, j in T.Parallel(H, DV):
                o[h, j] = o[h, j] / l[h]
            T.copy(o, O)

    return attn


@tilelang.testing.requires_xpu
@pytest.mark.parametrize(
    "H, BI, DV, threads, s_policy, tail_policy",
    [
        # FullCol S (4 column tiles) and O on 8 and 16 sub-groups.
        (64, 64, 512, 128, "FullCol", "FullCol"),
        (64, 64, 512, 256, "FullCol", "FullCol"),
        # 16 rows on 8 sub-groups, Square GEMMs and a FullCol tail into S
        # (sglang's DSA fp8 decode partial).
        (16, 32, 128, 128, "Square", "FullCol"),
    ],
)
def test_xpu_gemms_sharing_rows_agree_after_retry(H, BI, DV, threads, s_policy, tail_policy):
    attn = _attention_rows(H, BI, DV, threads, getattr(T.GemmWarpPolicy, s_policy), getattr(T.GemmWarpPolicy, tail_policy))
    kernel = tilelang.compile(attn, target="xpu")
    D, DT, NB = 64, 32, 2
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).to("xpu")

    q, qt, k, kt, v = rand(H, D), rand(H, DT), rand(NB * BI, D), rand(NB * BI, DT), rand(NB * BI, DV)
    out = torch.empty(H, DV, dtype=torch.float32, device="xpu")
    kernel(q, qt, k, kt, v, out)
    scores = q.float() @ k.float().T + qt.float() @ kt.float().T
    ref = torch.softmax(scores, dim=-1) @ v.float()
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@tilelang.testing.requires_xpu
def test_xpu_gemms_with_different_n_share_row_layout():
    M, N1, N2, K = 64, 64, 32, 64
    row_sums = _two_gemm_row_sums()
    kernel = tilelang.compile(row_sums, target="xpu")
    a = torch.randn(M, K, dtype=torch.float16, device="xpu")
    b1 = torch.randn(K, N1, dtype=torch.float16, device="xpu")
    b2 = torch.randn(K, N2, dtype=torch.float16, device="xpu")
    out = torch.empty(M, dtype=torch.float32, device="xpu")
    kernel(a, b1, b2, out)
    ref = (a.float() @ b1.float()).sum(1) + (a.float() @ b2.float()).sum(1)
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-2)
    assert "xpu_full_row_split" not in str(row_sums)


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("full_row", [True, False], ids=["FullRow", "FullCol"])
def test_xpu_full_row_col_split_depends_on_shared_dim(full_row):
    # 16 rows cannot go to all 4 sub-groups, so FullRow splits them as far as
    # the tile allows (2 ways) for both GEMMs, as on CUDA and ROCm. Picking
    # the most square split instead gave 2x2 for 16x32 and 1x4 for 16x512:
    # the scale, laid out by the 16x512 loop, then could not be computed from
    # the 16x32 row sums (deepseek_v32 sparse_mla_fwd with 64 threads).
    # FullCol likewise, by columns.
    small, large, K = 32, 512, 32
    policy = T.GemmWarpPolicy.FullRow if full_row else T.GemmWarpPolicy.FullCol

    def shape(n):
        return (16, n) if full_row else (n, 16)

    dim = 1 if full_row else 0

    @T.prim_func
    def scaled(
        A1: T.Tensor((shape(small)[0], K), T.float16),
        B1: T.Tensor((K, shape(small)[1]), T.float16),
        A2: T.Tensor((shape(large)[0], K), T.float16),
        B2: T.Tensor((K, shape(large)[1]), T.float16),
        Out: T.Tensor(shape(large), T.float32),
    ):
        with T.Kernel(1, threads=64):
            A1_s = T.alloc_shared(shape(small)[0:1] + (K,), T.float16)
            B1_s = T.alloc_shared((K,) + shape(small)[1:], T.float16)
            A2_s = T.alloc_shared(shape(large)[0:1] + (K,), T.float16)
            B2_s = T.alloc_shared((K,) + shape(large)[1:], T.float16)
            C1 = T.alloc_fragment(shape(small), T.float32)
            C2 = T.alloc_fragment(shape(large), T.float32)
            s1 = T.alloc_fragment((16,), T.float32)
            scale = T.alloc_fragment((16,), T.float32)
            T.copy(A1, A1_s)
            T.copy(B1, B1_s)
            T.copy(A2, A2_s)
            T.copy(B2, B2_s)
            T.gemm(A1_s, B1_s, C1, clear_accum=True, policy=policy)
            T.gemm(A2_s, B2_s, C2, clear_accum=True, policy=policy)
            T.reduce_sum(C1, s1, dim=dim)
            for i in T.Parallel(16):
                scale[i] = s1[i] * 0.5
            for i, j in T.Parallel(*shape(large)):
                C2[i, j] = C2[i, j] * (scale[i] if full_row else scale[j])
            T.copy(C2, Out)

    kernel = tilelang.compile(scaled, target="xpu")
    a1 = torch.randn(shape(small)[0], K, dtype=torch.float16, device="xpu")
    b1 = torch.randn(K, shape(small)[1], dtype=torch.float16, device="xpu")
    a2 = torch.randn(shape(large)[0], K, dtype=torch.float16, device="xpu")
    b2 = torch.randn(K, shape(large)[1], dtype=torch.float16, device="xpu")
    out = torch.empty(shape(large), dtype=torch.float32, device="xpu")
    kernel(a1, b1, a2, b2, out)
    scale = (a1.float() @ b1.float()).sum(dim) * 0.5
    ref = (a2.float() @ b2.float()) * (scale[:, None] if full_row else scale[None, :])
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=5e-2)


def _thread_allreduce_kernel(reduce_threads, groups, combine, init):
    @T.prim_func
    def kernel(X: T.Tensor((groups, reduce_threads), T.float32), Y: T.Tensor((groups,), T.float32)):
        with T.Kernel(1, threads=(reduce_threads, groups)):
            value = T.alloc_local((1,), T.float32)
            result = T.alloc_local((1,), T.float32)
            kr = T.thread_binding(0, reduce_threads, thread="threadIdx.x")
            g = T.thread_binding(0, groups, thread="threadIdx.y")
            value[0] = X[g, kr]
            with T.attr(
                T.comm_reducer(combine, [T.float32(init)]),
                "reduce_scope",
                T.reinterpret(T.uint64(0), dtype="handle"),
            ):
                T.evaluate(T.tvm_thread_allreduce(T.uint32(1), value[0], True, result[0], kr, dtype="handle"))
            if kr == 0:
                Y[g] = result[0]

    return kernel


@tilelang.testing.requires_xpu
@pytest.mark.parametrize("target", ["xpu", SUB_GROUP_32], ids=["sg16", "sg32"])
@pytest.mark.parametrize("reduce_threads,groups", [(8, 4), (16, 8), (32, 4), (64, 2), (256, 1)])
@pytest.mark.parametrize("op", ["sum", "max"])
def test_xpu_thread_allreduce_uses_sub_group_shuffles(target, reduce_threads, groups, op):
    # tvm_thread_allreduce lowers to sub-group shuffles (across sub-groups
    # through a shared staging buffer) instead of the shared-memory tree,
    # whose sub-group steps sat in a branch ThreadSync could not lower.
    combine = (lambda x, y: x + y) if op == "sum" else (lambda x, y: T.max(x, y))
    init = 0.0 if op == "sum" else -float("inf")
    kernel = tilelang.compile(_thread_allreduce_kernel(reduce_threads, groups, combine, init), target=target)
    assert "tl::shfl" in kernel.get_kernel_source()
    x = torch.randn(groups, reduce_threads, dtype=torch.float32, device="xpu")
    y = torch.empty(groups, dtype=torch.float32, device="xpu")
    kernel(x, y)
    ref = x.sum(1) if op == "sum" else x.amax(1)
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    tilelang.testing.main()
