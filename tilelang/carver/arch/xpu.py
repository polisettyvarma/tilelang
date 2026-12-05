"""Carver device model for Intel XPU (Xe2 BMG, Xe3P CRI)."""

from __future__ import annotations

from tvm.target import Target

from .arch_base import TileDevice
from .cuda import TensorInstruction

# Every XPU kernel runs with sub-group size 16 (TL_XPU_KERNEL); DPAS on Xe2
# computes an 8x16 output tile per sub-group instruction.
_XPU_SUB_GROUP_SIZE = 16
_XPU_DPAS = TensorInstruction("dpas", [8, 16])

# Per-architecture values used when no device is visible: Xe-core count, SLM
# per Xe-core, last-level cache.
_XPU_ARCH_DEFAULTS = {
    "bmg": {"xe_cores": 20, "slm": 128 * 1024, "l2": 18 * 1024 * 1024},
}
_XPU_FALLBACK_DEFAULTS = {"xe_cores": 20, "slm": 64 * 1024, "l2": 0}

# Each Xe-core has 8 vector engines x 8 hardware threads x 128 GRFs of 64
# bytes, counted here in 32-bit registers like the CUDA model.
_XPU_REGS_PER_XE_CORE = 8 * 8 * 128 * 64 // 4

# (input, accumulator) dtype pairs the DPAS GEMM lowers.
_XPU_DPAS_PRECISIONS = {
    ("float16", "float32"),
    ("float16", "float16"),
    ("bfloat16", "float32"),
    ("bfloat16", "bfloat16"),
    ("int8", "int32"),
}


def is_xpu_arch(arch: TileDevice) -> bool:
    return isinstance(arch, XPU)


def is_xpu_dpas_supported_precision(in_dtype: str, accum_dtype: str) -> bool:
    return (str(in_dtype), str(accum_dtype)) in _XPU_DPAS_PRECISIONS


def _device_properties():
    try:
        import torch

        if torch.xpu.is_available():
            return torch.xpu.get_device_properties(torch.xpu.current_device())
    except Exception:
        pass
    return None


class XPU(TileDevice):
    def __init__(self, target: Target | str):
        super().__init__()
        if isinstance(target, str):
            from tilelang.backend.target import determine_target

            target = determine_target(target, return_object=True)
        self.target = target
        self.arch: str = str(target.attrs.get("arch", "") or "")
        self.platform: str = "XPU"
        self.compute_capability: str = self.arch or "unknown"
        defaults = _XPU_ARCH_DEFAULTS.get(self.arch, _XPU_FALLBACK_DEFAULTS)

        # Use the local device's numbers only when it is the target's arch.
        from tilelang.xpu.target import arch_from_ip_version

        props = _device_properties()
        if props is not None and arch_from_ip_version(getattr(props, "version", None)) != self.arch:
            props = None

        self.smem_cap = int(target.attrs.get("max_shared_memory_per_block", defaults["slm"]))
        self.compute_max_core = int(getattr(props, "gpu_subslice_count", 0) or defaults["xe_cores"])
        self.l2_cache_size_bytes = int(getattr(props, "last_level_cache_size", 0) or defaults["l2"])
        self.warp_size = _XPU_SUB_GROUP_SIZE
        self.sm_partition = 8  # vector engines per Xe-core
        self.reg_cap = _XPU_REGS_PER_XE_CORE
        self.max_smem_usage = self.smem_cap
        self.transaction_size = [64, 64]  # cache line, in bytes
        # Same units as the CUDA model; only the ratio matters to the roller.
        self.bandwidth = [750, 12080]
        self.available_tensor_instructions = [_XPU_DPAS]

    def get_avaliable_tensorintrin_shapes(self):
        return [t.shape for t in self.available_tensor_instructions]

    def __repr__(self):
        return f"XPU({self.target})"


__all__ = [
    "is_xpu_arch",
    "is_xpu_dpas_supported_precision",
    "XPU",
]
