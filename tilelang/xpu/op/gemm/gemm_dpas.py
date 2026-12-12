"""GEMM on Intel XMX engines through 8x16x16 DPAS tiles."""

from __future__ import annotations

import functools

from tilelang import language as T
from tilelang import tvm as tvm
from tilelang.transform.pass_config import PassConfigKey
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment, is_full_region, is_shared
from tilelang.xpu.intrinsics import DpasIntrinEmitter
from tvm import tirx
from tvm.ir import Range
from tvm.target import Target

# Must match kXPUDPAS in src/xpu/op/gemm.cc.
GEMM_INST_XPU_DPAS = "xpu.dpas"

# K tiles of look-ahead for 2D block prefetches of global operands. 1 is the
# best measured on BMG (4096^3 fp16: 70 TFLOPS against 48 without, and 2-4
# are slower than 1); see PassConfigKey.TL_XPU_PREFETCH_DISTANCE.
DEFAULT_PREFETCH_DISTANCE = 1


# Software pipelining a GEMM's K steps pays only while the L1 has room for
# the loads issued early: up to this many bytes per Xe core of loop-varying
# global operand tiles, summed over the GEMMs of the loop (_streamed_l1_bytes,
# GemmLoopFootprint). Measured on BMG, fp16 and bf16: 4096^3 GEMMs at
# 128x128x32/128 (64 KB, +21%, +57% with B transposed) and 256x128/256
# (48 KB, +2%, +14%), the attention backward kernel (64 KB, 2-4%) and forward
# attention at 128x64/256 (64 KB, up to +23% causal) gain; forward attention
# at 64x64/128 and 128x128/256 (K and V tiles, 128 KB) and GEMMs with 64-deep
# K tiles (96-128 KB) lose up to 36%. See
# docs/compiler_internals/xpu_backend_design.md.
PIPELINE_L1_BYTES = 64 * 1024

# Largest accumulator, in fp32 values per lane, for which e4m3 GEMMs convert
# their operands without the multiply by 2^8 and scale the accumulator
# instead (see GemmDPAS lower). 64 values (32x32 per sub-group) gain 46-52%
# at 4096 x 4096 x 7168; 128 (64x32) spill and lose two thirds.
UNSCALED_E4M3_MAX_ACCUMULATOR = 64

# Hardware threads per Xe core with 128 and 256 registers per thread.
_THREADS_PER_CORE = {"128": 64, "256": 32}


def _uses_var(expr, var) -> bool:
    used = []
    tirx.stmt_functor.post_order_visit(expr, lambda n: used.append(n) if isinstance(n, tirx.Var) and n.same_as(var) else None)
    return bool(used)


def _streamed_l1_bytes(regions, loop_var, threads, grf_mode, loop_bytes=None) -> int:
    """Bytes per Xe core of global operand tiles that change with the
    enclosing loop (all of them outside a loop): one work-group's tiles times
    the work-groups per core. `loop_bytes` is the work-group's sum over all
    GEMMs of the loop (GemmLoopFootprint; -1 if unknown); without it, this
    GEMM's `regions` count. "auto" GRF mode counts as 256 registers, which
    IGC picks for kernels of this size. Unknown sizes count as too large.
    """
    too_large = PIPELINE_L1_BYTES + 1
    threads = threads.value if isinstance(threads, tirx.IntImm) else None
    per_core = _THREADS_PER_CORE.get(grf_mode, 32)
    if threads is None or threads % 16:
        return too_large
    groups = max(1, per_core // (threads // 16))
    if loop_bytes is not None:
        return too_large if loop_bytes < 0 else loop_bytes * groups
    total = 0
    for region in regions:
        if region.buffer.scope() != "global":
            continue
        if loop_var is not None and not any(_uses_var(r.min, loop_var) for r in region.region):
            continue
        # In bits: int4 is packed two per byte.
        size = tvm.DataType(region.buffer.dtype).bits
        for r in region.region:
            if not isinstance(r.extent, tirx.IntImm):
                return too_large
            size *= r.extent.value
        total += size // 8
    return total * groups


def _whole_matrix(region) -> bool:
    """Whether ``region`` is its buffer's whole trailing matrix: the last two
    dimensions in full, one index of each leading one (a pipeline stage)."""
    ranges, shape = region.region, region.buffer.shape
    if len(ranges) < 2:
        return False

    def is_const(e, value):
        return isinstance(e, tirx.IntImm) and int(e) == value

    leading, matrix = ranges[:-2], ranges[-2:]
    return all(is_const(r.extent, 1) for r in leading) and all(
        is_const(r.min, 0) and isinstance(d, tirx.IntImm) and is_const(r.extent, int(d)) for r, d in zip(matrix, shape[-2:])
    )


class GemmXPUDpas(GemmBase):
    """fp16/bf16 (fp32 or same-type accumulator), int8 (int32) or tfloat32
    (fp32) GEMM.

    A and B may each be in global memory (loaded with 2D block loads when
    possible and prefetched ahead, see ``tl.xpu_prefetch_distance``), shared
    memory, or, untransposed, in registers. src/xpu/op/gemm.cc selects this
    only for those combinations; anything else uses ``xpu.fma``.
    """

    def _warp_partition(self, target: Target, thread_nums: int) -> tuple[int, int]:
        """Sub-groups along M and N. The policy's split, except for the
        Square policy on a row-major global B in a tall tile (at least 128
        rows, no wider than tall) with 4 or more work-groups per Xe core:
        there each sub-group takes whole rows of the tile, so that all of
        them read the same B rows. Measured on BMG, 4096^3, fp16 / bf16:
        128x128x32/128 77 -> 85% / 78 -> 93% of torch, 128x64x32/64 +7
        points, 128x64x32/128 +2-3, 128x128x64/128 +0-1; with fewer
        work-groups per core, shorter tiles or B transposed, the Square split
        is as fast or faster. See docs/compiler_internals/xpu_backend_design.md.

        ``xpu_full_row_split`` (GemmFullRowSplits, set when layout inference
        failed with the first splits) makes GEMMs sharing rows agree: every
        policy then splits M as far as its row tiles allow and N with the
        remaining sub-groups.
        """
        m_warp, n_warp = self.policy.compute_warp_partition(self.M, self.N, thread_nums, target, GEMM_INST_XPU_DPAS)
        policy = getattr(self.policy, "policy_type", None)
        threads = int(thread_nums)
        warps = m_warp * n_warp
        annotations = getattr(self.gemm_node, "annotations", None) or {}
        if bool(annotations.get("xpu_full_row_split", False)):
            # As many sub-groups along M as its row tiles allow, the rest
            # along N (repeating column tiles if needed), whatever the
            # policy: the row split then depends on M only.
            tiles_m, tiles_n = self.M // DpasIntrinEmitter.M_DIM, self.N // DpasIntrinEmitter.N_DIM
            m = max(d for d in range(1, warps + 1) if warps % d == 0 and tiles_m % d == 0)
            n = warps // m
            if tiles_n % n == 0 or n % tiles_n == 0:
                return m, n
        if policy != 0 or self.trans_B or self.B.scope() != "global" or threads % 16 or warps != threads // 16:
            return m_warp, n_warp
        config = tvm.transform.PassContext.current().config
        per_core = _THREADS_PER_CORE.get(str(config.get(PassConfigKey.TL_XPU_GRF_MODE, "auto")), 32)
        tall = self.M >= 128 and self.M >= self.N and self.M % (warps * 8) == 0
        if tall and per_core // warps >= 4:
            return warps, 1
        return m_warp, n_warp

    def _make_emitter(self, target: Target, thread_nums: int, thread_var=None) -> DpasIntrinEmitter:
        m_warp, n_warp = self._warp_partition(target, thread_nums)
        # More sub-groups than DPAS tiles along a dimension: one tile each,
        # repeated (ComputeDpasWarpPartition).
        tiles_m, tiles_n = self.M // DpasIntrinEmitter.M_DIM, self.N // DpasIntrinEmitter.N_DIM
        tile_row_warps = m_warp if tiles_m % m_warp == 0 else tiles_m
        tile_col_warps = n_warp if tiles_n % n_warp == 0 else tiles_n
        return DpasIntrinEmitter(
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            accum_dtype=self.accum_dtype,
            a_transposed=self.trans_A,
            b_transposed=self.trans_B,
            block_row_warps=m_warp,
            block_col_warps=n_warp,
            warp_row_tiles=self.M // tile_row_warps,
            warp_col_tiles=self.N // tile_col_warps,
            chunk=self.chunk,
            thread_var=thread_var,
            tile_row_warps=tile_row_warps,
            tile_col_warps=tile_col_warps,
        )

    def _slm_layouts(self, emitter: DpasIntrinEmitter) -> dict:
        """{"A" / "B": (buffer, layout)}: the block-read layouts
        (DpasIntrinEmitter.make_slm_layout) of the shared operands this GEMM
        reads whole. None when A and B are one buffer, which cannot have
        both."""
        if self.A.same_as(self.B):
            return {}
        layouts = {}
        for name, buf, region in (("A", self.A, self.ARegion), ("B", self.B, self.BRegion)):
            if is_shared(buf) and _whole_matrix(region):
                layout = emitter.make_slm_layout(buf, name)
                if layout is not None:
                    layouts[name] = (buf, layout)
        return layouts

    def _block_scale(self, emitter: DpasIntrinEmitter):
        """None for a dense GEMM; a BlockScale for T.gemm_blockscaled
        (GemmXPUDpasBlockScaled)."""
        return None

    def infer_layout(self, target: Target, thread_nums: int):
        # A shared operand already laid out (an annotation, or another GEMM
        # that reads it as the other operand) keeps its layout: see
        # ReuseExistingSharedLayout in src/xpu/op/gemm.cc.
        emitter = self._make_emitter(target, thread_nums)
        layouts = {self.C: emitter.make_dpas_store_layout(self.C)}
        if is_fragment(self.A):
            layouts[self.A] = emitter.make_dpas_load_layout(self.A, "A")
        if is_fragment(self.B):
            layouts[self.B] = emitter.make_dpas_load_layout(self.B, "B")
        layouts.update(self._slm_layouts(emitter).values())
        return layouts

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        a_in_regs, b_in_regs = is_fragment(self.A), is_fragment(self.B)
        if (a_in_regs and self.trans_A) or (b_in_regs and self.trans_B):
            raise ValueError("xpu.dpas does not support transposed register operands")
        for name, buf, in_regs in (("A", self.A, a_in_regs), ("B", self.B, b_in_regs)):
            if not in_regs and not is_shared(buf) and buf.scope() != "global":
                raise ValueError(f"xpu.dpas needs {name} in global memory, shared memory or registers, got {buf.scope()}")
        emitter = self._make_emitter(target, thread_bounds.extent, thread_var=thread_var)
        # GemmGlobalOperands marks operands whose tile may reach past the
        # tensor's rows (varlen attention) or columns (symbolic sizes): their
        # per-element fallback must read those elements as zero, as block
        # loads and T.copy do.
        annotations = getattr(self.gemm_node, "annotations", None) or {}
        for which in ("a", "b"):
            for dim in ("rows", "cols"):
                setattr(emitter, f"zero_fill_{dim}_{which}", bool(annotations.get(f"xpu_unbounded_{dim}_{which}", False)))
        # Block reads only where layout inference kept this GEMM's layout.
        for name, (buf, layout) in self._slm_layouts(emitter).items():
            kept = layout_map.get(buf)
            if kept is not None and layout.is_equal(kept):
                setattr(emitter, f"slm_block_{name.lower()}", True)
        A_region, B_region, C_region = self.ARegion, self.BRegion, self.CRegion
        A_buf, B_buf, C_buf = A_region.buffer, B_region.buffer, C_region.buffer
        assert is_full_region(C_region), "Fragment output C must be a full region"
        if a_in_regs:
            assert is_full_region(A_region), "Fragment input A must be a full region"
        if b_in_regs:
            assert is_full_region(B_region), "Fragment input B must be a full region"

        # Per-K-step staging arrays for memory operands (packed for int8);
        # unused, and removed, for register operands.
        a_dtype, b_dtype = emitter.stage_a_dtype, emitter.stage_b_dtype
        # B is staged and consumed in groups of tiles (emitter.b_group_tiles);
        # the array has room for all of them.
        a_size = emitter.warp_rows * emitter.stage_size_a
        b_size = emitter.warp_cols * emitter.stage_size_b
        checks = emitter.block_io_checks(None if a_in_regs else A_region, None if b_in_regs else B_region)
        # Pure, so LoopUnswitching can lift the check out of enclosing loops.
        aligned = functools.reduce(tirx.And, checks) if checks else None
        k_steps = emitter.k_tiles
        clear_accum = self.clear_accum
        # Block-scaled: the DPAS accumulate a segment of K steps into P.
        bs = self._block_scale(emitter)
        # Scales applied per K step to each tile's products, per segment to
        # a partial accumulator P of the whole C, or to the converted
        # operands (nvfp4).
        mode = None if bs is None else bs.mode
        per_step, partial, scaled_operands = mode == "step", mode == "partial", mode == "operands"
        c_size = emitter.warp_rows * emitter.warp_cols * emitter.local_size_out
        # e4m3 operands converted without the conversion's multiply by 2^8,
        # about half its instructions, which bound these GEMMs: the products
        # come out 2^-16 times too small, so the accumulator is taken to
        # 2^-16 times its value before the DPAS and back after, both exact
        # and bit-identical to the multiply (4096 x 4096 x 7168, 32x32 per
        # sub-group: 25.4 -> 37.2 TFLOPS). Only for accumulators of at most
        # 64 values per lane: with 128 (64x32 per sub-group) IGC keeps a
        # second copy of the accumulator around the scaling, spilling 8 KB
        # (22.2 -> 7.3 TFLOPS). Block-scaled GEMMs keep the multiply.
        unscaled_e4m3 = emitter.fp8 and emitter.fp8_e4m3 == "true" and bs is None and c_size <= UNSCALED_E4M3_MAX_ACCUMULATOR
        emitter.fp8_times256 = not unscaled_e4m3
        # A register operand is indexed by the K step, so unroll the K loop to
        # keep those indices constant; otherwise IGC may move the fragment to
        # private memory.
        k_loop = T.unroll if (a_in_regs or b_in_regs) else T.serial

        config = tvm.transform.PassContext.current().config
        prefetch_distance = int(config.get(PassConfigKey.TL_XPU_PREFETCH_DISTANCE, DEFAULT_PREFETCH_DISTANCE))
        if prefetch_distance < 0:
            raise ValueError(f"{PassConfigKey.TL_XPU_PREFETCH_DISTANCE.value} must be >= 0, got {prefetch_distance}")
        # Per-operand distances override the common one.
        prefetch_distances = {}
        for which, key in (("A", PassConfigKey.TL_XPU_PREFETCH_DISTANCE_A), ("B", PassConfigKey.TL_XPU_PREFETCH_DISTANCE_B)):
            prefetch_distances[which] = int(config.get(key, prefetch_distance))
            if prefetch_distances[which] < 0:
                raise ValueError(f"{key.value} must be >= 0, got {prefetch_distances[which]}")

        # LowerTileOp derives mbar_phase_expr from the variable of the nearest
        # enclosing serial loop; prefetches target that loop's next iteration.
        loop_vars = []
        if mbar_phase_expr is not None:
            tirx.stmt_functor.post_order_visit(mbar_phase_expr, lambda n: loop_vars.append(n) if isinstance(n, tirx.Var) else None)
        loop_var = loop_vars[0] if len({v.name for v in loop_vars}) == 1 else None

        # Software pipelining: stage K step ki + 1 while step ki's DPAS run,
        # in a second half of the staging arrays. Only for loops of memory
        # operands (register operands need no loads). Unset, it is on when
        # the L1 has room for the loads issued early (see _streamed_l1_bytes),
        # except for fp8 operands.
        setting = config.get(PassConfigKey.TL_XPU_DPAS_SOFTWARE_PIPELINE, None)
        if setting is None and not any(r.buffer.scope() == "global" for r in (A_region, B_region)):
            # Operands in SLM only: not measured, so not pipelined.
            setting = False
        if setting is None and emitter.fp8:
            # The conversion to fp16 bounds fp8 GEMMs, and a second set of
            # staging and converted arrays only adds to it: at 4096 x 4096 x
            # 7168, e4m3 at 32x32 per sub-group drops from 25.4 to 17.1
            # TFLOPS and e5m2 at 64x32 from 74-77 to 57-59, while tiles that
            # spill either way gain at most 7%.
            setting = False
        if setting is None:
            grf_mode = str(config.get(PassConfigKey.TL_XPU_GRF_MODE, "auto"))
            loop_bytes = annotations.get("xpu_loop_streamed_bytes", None)
            loop_bytes = None if loop_bytes is None else int(loop_bytes)
            setting = _streamed_l1_bytes((A_region, B_region), loop_var, thread_bounds.extent, grf_mode, loop_bytes) <= PIPELINE_L1_BYTES
        pipelined = bool(setting) and not (a_in_regs or b_in_regs) and k_steps > 1
        stages = 2 if pipelined else 1

        def b_group(block_io, fallback):
            if b_in_regs:
                return emitter.warp_cols
            # A fallback next to the block-load loop stages one tile at a
            # time: IGC allocates registers across both loops, and a full
            # per-element slab made the attention example spill.
            return 1 if fallback else emitter.b_group_tiles(B_region, block_io=block_io)

        warp_cols = emitter.warp_cols
        # fp8 and fp4 operands are converted to fp16 once loaded.
        fp8 = emitter.converted
        # fp8 tiles are converted to fp16 DPAS operands once loaded, into
        # these arrays (the same tile slots, two fp16 operands per tile).
        a_half_size = emitter.warp_rows * emitter.half_size_a
        b_half_size = emitter.warp_cols * emitter.half_size_b

        @T.macro
        def load_a(A_local, A_half, ki, half, block_io):
            emitter.ldmatrix_a(A_local, A_region, ki, block_io=block_io, base_offset=half * a_size)
            if fp8:
                emitter.fp8_to_half_a(A_local, half * a_size, A_half, half * a_half_size)
            if scaled_operands:
                bs.scale_a(A_half, half * a_half_size, ki)

        @T.macro
        def load_b(B_local, B_half, ki, j_start, group, block_io, slot):
            emitter.ldmatrix_b(B_local, B_region, ki, j_start, group, block_io=block_io, slot=slot)
            if fp8:
                emitter.fp8_to_half_b(B_local, slot, group, B_half)
            if scaled_operands:
                bs.scale_b(B_half, slot, group, j_start, ki)

        def a_base(half):
            return half * (a_half_size if fp8 else a_size)

        # The arrays DPAS reads. Not bound to a name inside a macro, which
        # would rename the allocation in the generated code.
        def mma(local, half_buf):
            return half_buf if fp8 else local

        # Software pipelining: stage K step ki in half `half` of the staging
        # arrays, and multiply with it.
        @T.macro
        def stage(A_local, B_local, A_half, B_half, ki, half, block_io, group):
            load_a(A_local, A_half, ki, half, block_io)
            for g in T.unroll(warp_cols // group):
                load_b(B_local, B_half, ki, g * group, group, block_io, half * warp_cols + g * group)

        @T.macro
        def multiply(A_mma, B_mma, acc, ki, half, group, scales):
            if scales is not None:
                # One call over all tile columns, rows outermost: per tile
                # row, the 8 row scales broadcast from SA are live only for
                # its columns (column groups outermost kept all of them live:
                # 10 KB of spill at 256x128 tiles).
                emitter.dpas(A_mma, B_mma, acc, ki, 0, warp_cols, b_slot=half * warp_cols, a_offset_base=a_base(half), scales=scales)
            else:
                for g in T.unroll(warp_cols // group):
                    emitter.dpas(A_mma, B_mma, acc, ki, g * group, group, b_slot=half * warp_cols + g * group, a_offset_base=a_base(half))

        # Block-scaled: SA / SB hold the scales of the segment of step ki.
        @T.macro
        def start_of_step(SA, SB, ki):
            # A Python flag, then a TIR condition: kept apart.
            if per_step:  # noqa: SIM102
                if ki % bs.segment_steps == 0:
                    bs.load(SA, SB, ki)

        @T.macro
        def end_of_step(P, SA, SB, ki):
            if partial:  # noqa: SIM102
                if (ki + 1) % bs.segment_steps == 0:
                    bs.load(SA, SB, ki + 1 - bs.segment_steps)
                    bs.flush(C_buf, P, SA, SB)

        def acc_buf(P):
            return P if partial else C_buf

        def scales(SA, SB):
            return (SA, SB) if per_step else None

        @T.macro
        def k_steps_loop(A_local, B_local, A_half, B_half, P, SA, SB, block_io, fallback):
            group = b_group(block_io, fallback)
            # Block loads stage each group in its own slots, so a group's
            # loads need not wait for the previous group's DPAS to read the
            # registers (attention Q K^T at 64-column tiles: +5%). The
            # per-element fallback reuses the first slots (see b_group).
            distinct = not fallback

            if pipelined and distinct:
                # Unrolled, so each half is a constant register range.
                stage(A_local, B_local, A_half, B_half, 0, 0, block_io, group)
                for ki in T.unroll(k_steps):
                    if ki + 1 < k_steps:
                        stage(A_local, B_local, A_half, B_half, ki + 1, (ki + 1) % 2, block_io, group)
                    start_of_step(SA, SB, ki)
                    multiply(mma(A_local, A_half), mma(B_local, B_half), acc_buf(P), ki, ki % 2, group, scales(SA, SB))
                    end_of_step(P, SA, SB, ki)
            else:
                for ki in k_loop(k_steps):
                    if not a_in_regs:
                        load_a(A_local, A_half, ki, 0, block_io)
                    start_of_step(SA, SB, ki)
                    for g in T.unroll(emitter.warp_cols // group):
                        slot = g * group if distinct else 0
                        if not b_in_regs:
                            load_b(B_local, B_half, ki, g * group, group, block_io, slot)
                        emitter.dpas(
                            A_buf if a_in_regs else mma(A_local, A_half),
                            B_buf if b_in_regs else mma(B_local, B_half),
                            acc_buf(P),
                            ki,
                            g * group,
                            group,
                            b_slot=slot,
                            scales=scales(SA, SB),
                        )
                    end_of_step(P, SA, SB, ki)

        @T.prim_func
        def _gemm() -> None:
            A_local = T.alloc_local((stages * a_size,), a_dtype)
            B_local = T.alloc_local((stages * b_size,), b_dtype)
            # Unused, and removed, unless the operands are fp8.
            A_half = T.alloc_local((stages * a_half_size,), "float16")
            B_half = T.alloc_local((stages * b_half_size,), "float16")
            # Unused, and removed, unless the GEMM is block-scaled: the
            # partial accumulator and the A (row) and B (column) scales.
            P = T.alloc_local((c_size,), "float32")
            SA = T.alloc_local(((emitter.warp_rows * emitter.M_DIM + 15) // 16,), "float32")
            SB = T.alloc_local((emitter.warp_cols,), "float32")
            if clear_accum:
                T.clear(C_buf)
            elif unscaled_e4m3:
                T.call_extern("handle", "tl::dpas_scale_accumulator", C_buf.data, 0, c_size, T.float32(2.0**-16))
            if partial:
                for x in T.unroll(c_size):
                    P[x] = T.float32(0)
            if any(prefetch_distances.values()):
                emitter.prefetch(A_region, B_region, prefetch_distances, loop_var)
            # Any runtime check runs once, choosing between two whole K loops:
            # a check per load splits the loop into basic blocks, and IGC
            # then waits for each load before its DPAS (fp16 4096^3: 77 vs
            # 84 TFLOPS).
            if aligned is None:
                k_steps_loop(A_local, B_local, A_half, B_half, P, SA, SB, False, False)
            elif aligned:
                k_steps_loop(A_local, B_local, A_half, B_half, P, SA, SB, True, False)
            else:
                k_steps_loop(A_local, B_local, A_half, B_half, P, SA, SB, False, True)
            if unscaled_e4m3:
                T.call_extern("handle", "tl::dpas_scale_accumulator", C_buf.data, 0, c_size, T.float32(2.0**16))

        return _Simplify(_gemm, inline_let=True)
