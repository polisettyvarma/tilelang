"""Intel XPU GEMM registrations.

``xpu.dpas`` uses the XMX engines (gemm_dpas.py). ``xpu.fma`` is the scalar
fallback; it is target-neutral TileLang IR (a per-thread K loop over shared or
staged operands), so the CUDA FMA class is reused rather than duplicated.
src/xpu/op/gemm.cc picks between them.
"""

from __future__ import annotations

from tilelang.cuda.op.gemm.gemm_fma import GemmFMA
from tilelang.tileop.gemm.registry import register_gemm_impl
from tilelang.xpu.target import target_is_xpu

from .gemm_dpas import GEMM_INST_XPU_DPAS, GemmXPUDpas

# Must match kXPUFMA in src/xpu/op/gemm.cc.
GEMM_INST_XPU_FMA = "xpu.fma"


class GemmXPUFMA(GemmFMA):
    """Scalar FMA GEMM on the XPU vector engines."""


register_gemm_impl("xpu.fma", GEMM_INST_XPU_FMA, target_is_xpu, GemmXPUFMA)
register_gemm_impl("xpu.dpas", GEMM_INST_XPU_DPAS, target_is_xpu, GemmXPUDpas)
