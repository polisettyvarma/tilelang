from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec

# XPU kernels run through TVM-FFI only: the runtime module launches on the
# sycl::queue PyTorch installs through the DLPack exchange API.
EXECUTION_BACKENDS = [
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True),
]
