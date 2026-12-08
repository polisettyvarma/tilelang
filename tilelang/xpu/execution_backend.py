from __future__ import annotations

from tilelang.backend.execution_backend import ExecutionBackendSpec

# XPU kernels run through TVM-FFI only: the runtime module launches on the
# sycl::queue PyTorch installs through the DLPack exchange API.
#
# Outputs stay caller-allocated (no supports_callee_allocated_outputs): the
# host code would allocate them with TVMFFIEnvTensorAlloc, and PyTorch's
# DLPack allocator cannot place a kDLOneAPI tensor from the device id alone
# ("Can't get ATen device for XPU without XPU data", torch 2.14), so the
# adapter allocates them with torch instead.
EXECUTION_BACKENDS = [
    ExecutionBackendSpec("tvm_ffi", enable_host_codegen=True, enable_device_compile=True),
]
