"""Direct GPU access to explicit, mapped host tensor parameters."""

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.utils.device import IS_CUDA

# CUDA, or XPU, whose pinned host memory is USM host memory that kernels
# address directly; XPU launches only through tvm_ffi.
DEV = "cuda" if IS_CUDA else "xpu"
dev = torch.get_device_module(DEV)
requires_gpu = tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)
BACKENDS = [pytest.param("cython", marks=tilelang.testing.requires_cuda.marks()), "tvm_ffi"]


def _graph():
    """A CUDA graph or an XPU graph, for ``dev.graph``."""
    return torch.cuda.CUDAGraph() if DEV == "cuda" else torch.xpu.XPUGraph()


@tilelang.testing.requires_cuda
def test_host_mapped_cuda_stub_pointer_query():
    import ctypes

    from tilelang.libinfo import find_lib_path

    try:
        stub_path = find_lib_path("stub_cuda")
    except RuntimeError:
        pytest.skip("requires a CUDA stub build")

    # Call the stub explicitly: ELF symbol interposition can otherwise route
    # the runtime helper directly to an already-loaded CUDA driver library.
    stub = ctypes.CDLL(stub_path)
    get_pointer = stub.cuMemHostGetDevicePointer_v2
    get_pointer.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
    get_pointer.restype = ctypes.c_int

    torch.empty(1, device="cuda")  # Ensure a CUDA context is current.
    storage = torch.empty(128, pin_memory=True)
    base_pointer = ctypes.c_uint64()
    status = get_pointer(ctypes.byref(base_pointer), ctypes.c_void_p(storage.data_ptr()), 0)
    assert status == 0, f"CUDA stub mapping failed with error {status}"
    assert base_pointer.value != 0

    view = storage[4:]
    view_pointer = ctypes.c_uint64()
    status = get_pointer(ctypes.byref(view_pointer), ctypes.c_void_p(view.data_ptr()), 0)
    assert status == 0, f"CUDA stub view mapping failed with error {status}"
    assert view_pointer.value == base_pointer.value + 4 * storage.element_size()


def _affine(n=4099, stride=1, annotated=True):
    @T.prim_func
    def kernel(src: T.Tensor((n,), T.float32), dst: T.StridedTensor((n,), (stride,), T.float32)):
        if annotated:
            T.annotate_host_mapped_buffers(dst)
        with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
            for lane in T.Parallel(128):
                i = block * 128 + lane
                if i < n:
                    dst[i] = src[i] * 2 + 1

    return kernel


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("stride", [1, 2])
@requires_gpu
def test_host_mapped_eager_and_graph(backend, stride):
    n = 4099
    kernel = tilelang.compile(_affine(n, stride), target=DEV, execution_backend=backend)
    base = torch.arange(n, dtype=torch.float32)
    src = base.to(DEV)
    sentinel = -777.0
    storage = torch.full((n * stride + 8,), sentinel, pin_memory=True)
    dst = storage[4 : 4 + n * stride : stride]
    guard = torch.ones_like(storage, dtype=torch.bool)
    guard[4 : 4 + n * stride : stride] = False

    def check(expected):
        torch.testing.assert_close(dst, expected, rtol=0, atol=0)
        assert bool((storage[guard] == sentinel).all())

    stream = dev.Stream()
    stream.wait_stream(dev.current_stream())
    with dev.stream(stream):
        kernel(src, dst)
    stream.synchronize()
    check(base * 2 + 1)

    graph = _graph()
    with dev.graph(graph, stream=stream):
        kernel(src, dst)
    for replay in range(3):
        values = base + (replay + 1) * 17
        src.copy_(values)
        dev.synchronize()
        storage.fill_(sentinel)
        graph.replay()
        dev.synchronize()
        check(values * 2 + 1)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_mapped_preserves_validation(backend):
    n = 33
    kernel = tilelang.compile(_affine(n), target=DEV, execution_backend=backend)
    src = torch.arange(n, dtype=torch.float32, device=DEV)
    good = torch.empty(n, pin_memory=True)
    invalid_outputs = [
        (torch.empty(n), "registered|pinned|mapped"),
        (torch.empty(n, device=DEV), "device|host|Host"),
        (torch.empty(n, dtype=torch.int32, pin_memory=True), "dtype"),
        (torch.empty(n - 1, pin_memory=True), "shape"),
        (torch.empty((1, n), pin_memory=True), "shape|ndim|dimensions"),
        (torch.empty(n * 2, pin_memory=True)[::2], "stride|contiguous"),
    ]
    for dst, message in invalid_outputs:
        with pytest.raises((ValueError, TypeError, RuntimeError), match=message):
            kernel(src, dst)
    with pytest.raises((ValueError, TypeError, RuntimeError), match="device"):
        kernel(src.cpu(), good)

    # The opt-in applies only to the annotated parameter of this function.
    normal = tilelang.compile(_affine(n, annotated=False), target=DEV, execution_backend=backend)
    with pytest.raises((ValueError, TypeError, RuntimeError), match="device"):
        normal(src, good)
    device_dst = torch.empty_like(src)
    normal(src, device_dst)
    torch.testing.assert_close(device_dst, src * 2 + 1, rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_mapped_first_parameter_and_host_only(backend):
    @T.prim_func
    def host_first(dst: T.Tensor((33,), T.float32), src: T.Tensor((33,), T.float32)):
        T.annotate_host_mapped_buffers(dst)
        with T.Kernel(1, threads=64):
            for i in T.Parallel(33):
                dst[i] = src[i] + 1

    @T.prim_func
    def host_only(dst: T.Tensor((33,), T.float32), src: T.Tensor((33,), T.float32)):
        T.annotate_host_mapped_buffers(dst, src)
        with T.Kernel(1, threads=64):
            for i in T.Parallel(33):
                dst[i] = src[i] + 2

    src = torch.arange(33, dtype=torch.float32, pin_memory=True)
    dst = torch.empty_like(src, pin_memory=True)
    first = tilelang.compile(host_first, target=DEV, execution_backend=backend)
    device_src = src.to(DEV)
    first(dst, device_src)
    dev.synchronize()
    torch.testing.assert_close(dst, src + 1, rtol=0, atol=0)
    only = tilelang.compile(host_only, target=DEV, execution_backend=backend)
    stream = dev.Stream()
    with dev.stream(stream):
        only(dst, src)
    stream.synchronize()
    torch.testing.assert_close(dst, src + 2, rtol=0, atol=0)

    # With no device tensor argument, the launcher must still use Torch's stream.
    graph = _graph()
    with dev.graph(graph, stream=stream):
        only(dst, src)
    dev.synchronize()
    src.add_(17)
    dst.fill_(-777)
    graph.replay()
    dev.synchronize()
    torch.testing.assert_close(dst, src + 2, rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_mapped_eager_jit(backend):
    @tilelang.jit(target=DEV, execution_backend=backend)
    def kernel(src, dst):
        src: T.Tensor((33,), T.float32)
        dst: T.Tensor((33,), T.float32)
        T.annotate_host_mapped_buffers(dst)
        with T.Kernel(1, threads=64):
            for i in T.Parallel(33):
                dst[i] = src[i] + 3

    src = torch.arange(33, dtype=torch.float32, device=DEV)
    dst = torch.empty(33, pin_memory=True)
    kernel(src, dst)
    dev.synchronize()
    torch.testing.assert_close(dst, src.cpu() + 3, rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_input_with_automatic_device_output(backend):
    @T.prim_func
    def kernel(src: T.Tensor((33,), T.float32), dst: T.Tensor((33,), T.float32)):
        T.annotate_host_mapped_buffers(src)
        with T.Kernel(1, threads=64):
            for i in T.Parallel(33):
                dst[i] = src[i] + 4

    compiled = tilelang.compile(kernel, out_idx=[1], target=DEV, execution_backend=backend)
    src = torch.arange(33, dtype=torch.float32, pin_memory=True)
    dst = compiled(src)
    assert dst.device.type == DEV
    torch.testing.assert_close(dst.cpu(), src + 4, rtol=0, atol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_mapping_uses_execution_device(backend):
    if dev.device_count() < 2:
        pytest.skip(f"requires two {DEV.upper()} devices")
    with dev.device(0):
        dst = torch.empty(33, pin_memory=True)
    with dev.device(1):
        kernel = tilelang.compile(_affine(33), target=DEV, execution_backend=backend)
        src = torch.arange(33, dtype=torch.float32, device=f"{DEV}:1")
        kernel(src, dst)
        dev.synchronize()
        torch.testing.assert_close(dst, src.cpu() * 2 + 1, rtol=0, atol=0)
    with dev.device(0), pytest.raises((ValueError, RuntimeError), match="device"):
        kernel(src, dst)


@pytest.mark.parametrize("backend", BACKENDS)
@requires_gpu
def test_host_mapped_disk_cache(backend, tmp_path, monkeypatch):
    from tilelang.backend import create_backend_context
    from tilelang.cache import _dispatch_map
    from tilelang.env import env
    from tilelang import tvm
    from tilelang.jit.kernel import JITKernel

    monkeypatch.setattr(env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    func = _affine(33)
    kernel = JITKernel(func, target=DEV, execution_backend=backend)
    cache = _dispatch_map[backend]
    key = "host-mapped-round-trip"
    cache._save_kernel_to_disk(key, kernel)
    restored_func = tvm.ir.load_json(tvm.ir.save_json(func))
    restored = cache._load_kernel_from_disk(
        key,
        backend_context=create_backend_context(DEV, execution_backend=backend),
        out_idx=[],
        pass_configs=None,
        compile_flags=None,
        func=restored_func,
    )
    assert restored is not None
    src = torch.arange(33, dtype=torch.float32, device=DEV)
    dst = torch.empty(33, pin_memory=True)
    restored(src, dst)
    dev.synchronize()
    torch.testing.assert_close(dst, src.cpu() * 2 + 1, rtol=0, atol=0)
    with pytest.raises((ValueError, RuntimeError), match="registered|pinned|mapped"):
        restored(src, torch.empty(33))
