"""Intel XPU GEMM registrations.

``xpu.dpas`` uses the XMX engines (gemm_dpas.py); ``xpu.dpas.blockscaled``
runs T.gemm_blockscaled on them (gemm_dpas_blockscaled.py). ``xpu.fma`` is the scalar
fallback; it is target-neutral TileLang IR (a per-thread K loop over shared or
staged operands), so the CUDA FMA class is reused rather than duplicated.
src/xpu/op/gemm.cc picks between them.
"""

from __future__ import annotations

from tilelang.cuda.op.gemm.gemm_fma import GemmFMA
from tilelang.utils.language import is_fragment
from tilelang.tileop.gemm.registry import register_gemm_impl
from tilelang.xpu.target import target_is_xpu

from .gemm_dpas import GEMM_INST_XPU_DPAS, GemmXPUDpas
from .gemm_dpas_blockscaled import GEMM_INST_XPU_DPAS_BLOCK_SCALED, GemmXPUDpasBlockScaled

# Must match kXPUFMA in src/xpu/op/gemm.cc.
GEMM_INST_XPU_FMA = "xpu.fma"


class GemmXPUFMA(GemmFMA):
    """Scalar FMA GEMM on the XPU vector engines."""

    def sum_dtype(self) -> str:
        # fp16 and bf16 accumulators sum each T.gemm's K in fp32 and round
        # once, as DPAS (and CUDA's MMA) do inside an instruction; rounding
        # after every product loses about log2(K) bits.
        if str(self.accum_dtype) in ("float16", "bfloat16"):
            return "float32"
        return self.accum_dtype

    def infer_layout(self, target, thread_nums: int):
        # The fallback deals fragment elements round-robin over the
        # work-items (_linear_fragment), which is only a layout when there are
        # no more of them than work-items or they divide evenly; otherwise
        # layout inference fails with an opaque "not bijective" error.
        for buf in (self.A, self.B, self.C):
            if not is_fragment(buf):
                continue
            elems = 1
            for dim in buf.shape:
                elems *= int(dim)
            if elems > thread_nums and elems % thread_nums != 0:
                shape = "x".join(str(int(d)) for d in buf.shape)
                raise ValueError(
                    f"T.gemm uses the FMA fallback for this shape and dtype, which spreads the "
                    f"{shape} fragment {buf.name} evenly over the work-items: its {elems} elements "
                    f"do not divide among {thread_nums}. Use a thread count that divides it."
                )
        return super().infer_layout(target, thread_nums)


register_gemm_impl("xpu.fma", GEMM_INST_XPU_FMA, target_is_xpu, GemmXPUFMA)
register_gemm_impl("xpu.dpas", GEMM_INST_XPU_DPAS, target_is_xpu, GemmXPUDpas)
register_gemm_impl("xpu.dpas_blockscaled", GEMM_INST_XPU_DPAS_BLOCK_SCALED, target_is_xpu, GemmXPUDpasBlockScaled)
