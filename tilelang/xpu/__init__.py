"""Intel XPU backend package (SYCL / SPIR-V on Intel GPUs)."""

from . import target  # noqa: F401
from . import op  # noqa: F401
from . import transform  # noqa: F401
from . import backend as backend  # noqa: F401


def _register_current_device():
    """``tl.xpu.current_device``: PyTorch's current XPU device, on which a
    kernel with host-mapped buffers (T.annotate_host_mapped_buffers) runs, as
    on CUDA. The host stub calls it only for such kernels; libtilelang cannot
    ask PyTorch itself."""
    import tvm_ffi

    def current_device() -> int:
        import torch

        return torch.xpu.current_device()

    tvm_ffi.register_global_func("tl.xpu.current_device", f=current_device, override=True)


_register_current_device()
