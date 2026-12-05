"""Intel XPU GEMM registrations.

Phase 1 uses the scalar FMA lowering. It is target-neutral TileLang IR (a
per-thread K loop over shared or staged operands), so the CUDA FMA fallback
class is reused explicitly rather than duplicated.
"""

from __future__ import annotations

from tilelang.cuda.op.gemm.gemm_fma import GemmFMA
from tilelang.tileop.gemm.registry import register_gemm_impl
from tilelang.xpu.target import target_is_xpu

# Must match kXPUFMA in src/xpu/op/gemm.cc.
GEMM_INST_XPU_FMA = "xpu.fma"


class GemmXPUFMA(GemmFMA):
    """Scalar FMA GEMM on the XPU vector engines."""


register_gemm_impl("xpu.fma", GEMM_INST_XPU_FMA, target_is_xpu, GemmXPUFMA)
