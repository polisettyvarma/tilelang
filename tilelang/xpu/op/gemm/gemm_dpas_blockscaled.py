"""Block-scaled GEMM (T.gemm_blockscaled) on XPU DPAS.

``C (+)= (A * SFA) @ (B * SFB)`` for fp8 (e4m3, e5m2) and fp4 (e2m1) A and
B with an fp32 fragment C. BMG has no scaled DPAS, so the GEMM runs on the
fp8 / fp4 path of ``xpu.dpas``, with the DPAS of each scale segment (the K
steps within one A and one B scale block) accumulating into an fp32
partial, which is then added to C times its rows' A scale and its columns'
B scale. src/xpu/op/gemm_blockscaled.cc checks the contract.

Scales follow CUDA's row-major contract: SFA is (rows of A) x (scale
columns) and SFB (rows of B^T, i.e. columns of C) x (scale columns), each a
region in shared or global memory that starts at the scale holding
``k_start``. A uint32 scale packs four e8m0 exponents, the lowest byte
first; uint8 and float8_e8m0fnu hold one exponent; float32, float16 and
bfloat16 hold the scale itself.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from tilelang import language as T
from tilelang.tileop.gemm_blockscaled.gemm_blockscaled_base import GemmBlockScaledMixin
from tvm import tirx

from .gemm_dpas import GemmXPUDpas

# Must match kXPUDPASBlockScaled in src/xpu/op/gemm.h.
GEMM_INST_XPU_DPAS_BLOCK_SCALED = "xpu.dpas.blockscaled"


@dataclass
class BlockScale:
    """How GemmXPUDpas applies the scales (see its lower()).

    segment_steps: K steps (of 32) that share one A and one B scale block.
    per_step: whether each step's tile products are scaled into C at once
        (an 8-register partial per tile) rather than accumulated over the
        segment into a partial of the whole C.
    load(SA, SB, ki): reads the scales of step ki's segment.
    flush(C, P, SA, SB): C += SA * SB * P and P = 0 (per segment).
    """

    segment_steps: int
    per_step: bool
    load: Callable
    flush: Callable


def _region_parts(region: tirx.BufferRegion):
    """(buffer, leading indices, row base, scale-column base)."""
    return region.buffer, [r.min for r in region.region[:-2]], region.region[-2].min, region.region[-1].min


class GemmXPUDpasBlockScaled(GemmBlockScaledMixin, GemmXPUDpas):
    """fp8 / fp4 DPAS with per-segment scaling of the partial products."""

    def _scale_value(self, region: tirx.BufferRegion, row, k, granularity: int):
        """The scale of `row` for local K `k` (k_start + k globally)."""
        buf, lead, base_row, base_col = _region_parts(region)
        dtype = str(buf.dtype)
        per_element = 4 if dtype == "uint32" else 1
        block = (self.sf_k_start % (granularity * per_element) + k) // granularity
        raw = buf[tuple(lead) + (base_row + row, base_col + block // per_element)]
        if dtype == "uint32":
            return T.call_extern("float32", "tl::e8m0_scale", raw >> (T.uint32(8) * T.Cast("uint32", block % 4)))
        if dtype == "uint8":
            return T.call_extern("float32", "tl::e8m0_scale", T.Cast("uint32", raw))
        if dtype == "float8_e8m0fnu":
            return T.call_extern("float32", "tl::e8m0_scale", T.call_extern("uint32", "tl::small_float_code", raw))
        return T.Cast("float32", raw)

    def _block_scale(self, emitter):
        if self.sf_layout != "rowmajor":
            raise ValueError(f"T.gemm_blockscaled on XPU supports sf_layout='rowmajor' only, got {self.sf_layout!r}")
        step_k = emitter.micro_size_k
        gran_a, gran_b = self.sf_a_granularity_k, self.sf_b_granularity_k
        segment = math.gcd(gran_a, gran_b, self.chunk)
        assert segment % step_k == 0, "checked by src/xpu/op/gemm_blockscaled.cc"
        warp_rows, warp_cols, lc = emitter.warp_rows, emitter.warp_cols, emitter.local_size_out
        m_dim, n_dim = emitter.M_DIM, emitter.N_DIM
        sfa, sfb = self.SFARegion, self.SFBRegion
        sg = emitter.SUB_GROUP_SIZE
        rows = warp_rows * m_dim
        sa_size = (rows + sg - 1) // sg

        @T.macro
        def load(SA, SB, ki):
            lane, warp_m, warp_n = emitter.extract_thread_binding(emitter.get_thread_binding())
            k = ki * step_k
            # Lane l holds the scales of the sub-group's rows l, l + 16, ...
            for q in T.unroll(sa_size):
                row = q * sg + lane
                if rows % sg == 0:
                    SA[q] = self._scale_value(sfa, warp_m * emitter.warp_row_tiles + row, k, gran_a)
                else:
                    SA[q] = T.if_then_else(
                        row < rows, self._scale_value(sfa, warp_m * emitter.warp_row_tiles + T.min(row, rows - 1), k, gran_a), T.float32(0)
                    )
            for j in T.unroll(warp_cols):
                SB[j] = self._scale_value(sfb, warp_n * emitter.warp_col_tiles + j * n_dim + lane, k, gran_b)

        @T.macro
        def flush(C_buf, P, SA, SB):
            for i in T.unroll(warp_rows):
                for j in T.unroll(warp_cols):
                    T.call_extern(
                        "handle",
                        "tl::dpas_scale_accumulate",
                        C_buf.data,
                        (i * warp_cols + j) * lc,
                        P.data,
                        (i * warp_cols + j) * lc,
                        SA.data,
                        i * m_dim,
                        SB[j],
                    )

        # One step per segment (mx, 32 K per scale): scale each tile's two
        # DPAS at once. Longer segments accumulate a partial of C and scale it
        # once per segment, which measured faster than scaling every step
        # (4096^3, 128x128x128 tiles, 128 K per scale: e5m2 32.2 against 23.8
        # TFLOPS, fp4 21.4 against 15.7).
        return BlockScale(segment // step_k, segment == step_k, load, flush)
