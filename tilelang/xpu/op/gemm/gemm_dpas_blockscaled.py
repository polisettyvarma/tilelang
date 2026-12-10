"""Block-scaled GEMM (T.gemm_blockscaled) on XPU DPAS.

``C (+)= (A * SFA) @ (B * SFB)`` for fp8 (e4m3, e5m2) and fp4 (e2m1) A and
B with an fp32 fragment C. BMG has no scaled DPAS, so the GEMM runs on the
fp8 / fp4 path of ``xpu.dpas``, with the DPAS of each scale segment (the K
steps within one A and one B scale block) accumulating into an fp32
partial, which is then added to C times its rows' A scale and its columns'
B scale. nvfp4 (fp4 with an e4m3 scale per 16 K) instead scales the
converted fp16 operands, exactly, before the DPAS.
src/xpu/op/gemm_blockscaled.cc checks the contract.

Scales follow CUDA's row-major contract: SFA is (rows of A) x (scale
columns) and SFB (rows of B^T, i.e. columns of C) x (scale columns), each a
region in shared or global memory that starts at the scale holding
``k_start``. A uint32 scale packs four e8m0 exponents (ue4m3 scales for
nvfp4), the lowest byte first; uint8 and float8_e8m0fnu hold one exponent
(uint8 one ue4m3 byte for nvfp4); float32, float16, bfloat16 and
float8_e4m3fn hold the scale itself. nvfp4 scales may also come in CUTLASS's
``blockscaled_chunk_kmajor`` order, as CUDA's SM120 GEMM takes them.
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

    mode: "step" scales each K step's tile products into C at once (an
        8-register partial per tile); "partial" accumulates a segment's
        products into a partial of the whole C and scales it per segment;
        "operands" scales the converted fp16 A and B tiles (nvfp4).
    segment_steps: K steps (of 32) that share one A and one B scale block.
    load(SA, SB, ki): reads the scales of step ki's segment ("step",
        "partial").
    flush(C, P, SA, SB): C += SA * SB * P and P = 0 ("partial").
    scale_a(A_half, half_base, ki) / scale_b(B_half, slot, n_tiles, j_start,
        ki): scale converted operand tiles ("operands").
    """

    mode: str
    segment_steps: int = 1
    load: Callable | None = None
    flush: Callable | None = None
    scale_a: Callable | None = None
    scale_b: Callable | None = None


def _region_parts(region: tirx.BufferRegion):
    """(buffer, leading indices, row base, scale-column base)."""
    return region.buffer, [r.min for r in region.region[:-2]], region.region[-2].min, region.region[-1].min


class GemmXPUDpasBlockScaled(GemmBlockScaledMixin, GemmXPUDpas):
    """fp8 / fp4 DPAS with per-segment scaling of the partial products."""

    def _scale_value(self, region: tirx.BufferRegion, row, k, granularity: int):
        """The scale of `row` for local K `k` (k_start + k globally): float32,
        or float16 for nvfp4 (granularity 16)."""
        buf, lead, base_row, base_col = _region_parts(region)
        dtype = str(buf.dtype)
        per_element = 4 if dtype == "uint32" else 1
        block = (self.sf_k_start % (granularity * per_element) + k) // granularity
        word = block // per_element
        if self.sf_layout == "blockscaled_chunk_kmajor":
            # CUTLASS BlockScaledBasicChunk K-major, per 128-row tile of 4
            # words: rows 32a + b at flat word w * 128 + b * 4 + a, the region
            # read as rows of 4 words (examples/dequantize_gemm/quantize/
            # nvfp4.py, blockscaled_chunk_kmajor_word_offset).
            flat = word * 128 + (row % 32) * 4 + row // 32
            raw = buf[tuple(lead) + (base_row + flat // 4, base_col + flat % 4)]
        else:
            raw = buf[tuple(lead) + (base_row + row, base_col + word)]
        if granularity == 16:
            if dtype == "uint32":
                code = (raw >> (T.uint32(8) * T.Cast("uint32", block % 4))) & T.uint32(0xFF)
            elif dtype == "uint8":
                code = T.Cast("uint32", raw)
            else:
                code = T.call_extern("uint32", "tl::small_float_code", raw)
            # CUDA's ue4m3 bytes ignore the sign; float8_e4m3fn keeps it.
            signed = "true" if dtype == "float8_e4m3fn" else "false"
            return T.call_extern("float16", f"tl::e4m3_scale_half<{signed}>", code)
        if dtype == "uint32":
            return T.call_extern("float32", "tl::e8m0_scale", raw >> (T.uint32(8) * T.Cast("uint32", block % 4)))
        if dtype == "uint8":
            return T.call_extern("float32", "tl::e8m0_scale", T.Cast("uint32", raw))
        if dtype == "float8_e8m0fnu":
            return T.call_extern("float32", "tl::e8m0_scale", T.call_extern("uint32", "tl::small_float_code", raw))
        return T.Cast("float32", raw)

    def _check_layout(self):
        layout = self.sf_layout
        if layout == "rowmajor":
            return
        if layout != "blockscaled_chunk_kmajor":
            raise ValueError(
                f"T.gemm_blockscaled on XPU supports sf_layout='rowmajor' and, for nvfp4, 'blockscaled_chunk_kmajor', got {layout!r}"
            )
        for name, region, rows in (("SFA", self.SFARegion, self.M), ("SFB", self.SFBRegion, self.N)):
            if (
                self.sf_a_granularity_k != 16
                or str(region.buffer.dtype) != "uint32"
                or int(rows) != 128
                or int(region.region[-1].extent) != 4
                or int(region.region[-2].extent) != 128
            ):
                raise ValueError(
                    "sf_layout='blockscaled_chunk_kmajor' takes nvfp4 (16 K per scale) uint32 scale tiles of 128 rows x 4 "
                    f"words for a 128x128 GEMM tile, as CUDA's SM120 GEMM; {name} is {region.buffer.dtype} "
                    f"{[int(r.extent) for r in region.region[-2:]]} for {int(rows)} rows"
                )

    def _block_scale(self, emitter):
        self._check_layout()
        step_k = emitter.micro_size_k
        gran_a, gran_b = self.sf_a_granularity_k, self.sf_b_granularity_k
        sfa, sfb = self.SFARegion, self.SFBRegion
        warp_rows, warp_cols, lc = emitter.warp_rows, emitter.warp_cols, emitter.local_size_out
        m_dim, n_dim = emitter.M_DIM, emitter.N_DIM
        sg = emitter.SUB_GROUP_SIZE
        if gran_a == 16:
            return self._operand_scales(emitter)
        segment = math.gcd(gran_a, gran_b, self.chunk)
        assert segment % step_k == 0, "checked by src/xpu/op/gemm_blockscaled.cc"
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
        return BlockScale("step" if segment == step_k else "partial", segment // step_k, load, flush)

    def _operand_scales(self, emitter):
        """nvfp4: each converted tile times its scales before the DPAS. In
        a 32-K step, A lane l holds K 2l and 2l + 1 (16-K block l // 8) of
        each of its tile's rows; B lane l holds its column's whole step,
        VNNI words 0-3 of each DPAS in the first block, 4-7 in the second."""
        step_k, ha, hb = emitter.micro_size_k, emitter.half_size_a, emitter.half_size_b
        m_dim, n_dim, sg = emitter.M_DIM, emitter.N_DIM, emitter.SUB_GROUP_SIZE
        sfa, sfb = self.SFARegion, self.SFBRegion
        assert sg == 2 * m_dim, "an A tile's 8 rows x 2 blocks are one scale per lane"

        @T.macro
        def scale_a(A_half, half_base, ki):
            lane, warp_m, warp_n = emitter.extract_thread_binding(emitter.get_thread_binding())
            # Lane l reads row l % 8's scale of 16-K block l / 8; the helper
            # hands each lane its rows' scales.
            k = ki * step_k + (lane // m_dim) * 16
            for i in T.unroll(emitter.warp_rows):
                row = warp_m * emitter.warp_row_tiles + i * m_dim + lane % m_dim
                T.call_extern("handle", "tl::fp4_scale_a_half", A_half.data, half_base + i * ha, self._scale_value(sfa, row, k, 16))

        @T.macro
        def scale_b(B_half, slot, n_tiles, j_start, ki):
            lane, warp_m, warp_n = emitter.extract_thread_binding(emitter.get_thread_binding())
            for j in T.unroll(n_tiles):
                col = warp_n * emitter.warp_col_tiles + (j_start + j) * n_dim + lane
                T.call_extern(
                    "handle",
                    "tl::fp4_scale_b_half",
                    B_half.data,
                    (slot + j) * hb,
                    self._scale_value(sfb, col, ki * step_k, 16),
                    self._scale_value(sfb, col, ki * step_k + 16, 16),
                )

        return BlockScale("operands", scale_a=scale_a, scale_b=scale_b)
