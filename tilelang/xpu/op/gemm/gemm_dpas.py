"""GEMM on Intel XMX engines through 8x16x16 DPAS tiles."""

from __future__ import annotations

from tilelang import language as T
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_full_region
from tilelang.xpu.intrinsics import DpasIntrinEmitter
from tvm import tirx
from tvm.ir import Range
from tvm.target import Target

# Must match kXPUDPAS in src/xpu/op/gemm.cc.
GEMM_INST_XPU_DPAS = "xpu.dpas"


class GemmXPUDpas(GemmBase):
    """fp16/bf16 GEMM with shared A and B and an fp32 fragment accumulator.

    src/xpu/op/gemm.cc selects this only for that combination; other operand
    placements and dtypes use ``xpu.fma``.
    """

    def _make_emitter(self, target: Target, thread_nums: int, thread_var=None) -> DpasIntrinEmitter:
        m_warp, n_warp = self.policy.compute_warp_partition(self.M, self.N, thread_nums, target, GEMM_INST_XPU_DPAS)
        return DpasIntrinEmitter(
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            accum_dtype=self.accum_dtype,
            a_transposed=self.trans_A,
            b_transposed=self.trans_B,
            block_row_warps=m_warp,
            block_col_warps=n_warp,
            warp_row_tiles=self.M // m_warp,
            warp_col_tiles=self.N // n_warp,
            chunk=self.chunk,
            thread_var=thread_var,
        )

    def infer_layout(self, target: Target, thread_nums: int):
        # Shared operands keep their default layout; loads index them directly.
        return {self.C: self._make_emitter(target, thread_nums).make_dpas_store_layout(self.C)}

    def lower(
        self,
        layout_map: dict,
        target: Target,
        thread_bounds: Range,
        thread_var: tirx.Var,
        mbar_phase_expr: tirx.PrimExpr | None = None,
    ):
        if not self.is_gemm_ss():
            raise ValueError(f"xpu.dpas needs A and B in shared memory, got A: {self.A.scope()}, B: {self.B.scope()}")
        emitter = self._make_emitter(target, thread_bounds.extent, thread_var=thread_var)
        A_region, B_region, C_region = self.ARegion, self.BRegion, self.CRegion
        C_buf = C_region.buffer
        assert is_full_region(C_region), "Fragment output C must be a full region"

        a_dtype, b_dtype = self.a_dtype, self.b_dtype
        a_size = emitter.warp_rows * emitter.local_size_a
        b_size = emitter.warp_cols * emitter.local_size_b
        k_steps = self.chunk // emitter.micro_size_k
        clear_accum = self.clear_accum

        @T.prim_func
        def _gemm_ssr() -> None:
            A_local = T.alloc_local((a_size,), a_dtype)
            B_local = T.alloc_local((b_size,), b_dtype)
            if clear_accum:
                T.clear(C_buf)
            for ki in T.serial(k_steps):
                emitter.ldmatrix_a(A_local, A_region, ki)
                emitter.ldmatrix_b(B_local, B_region, ki)
                emitter.dpas(A_local, B_local, C_buf)

        return _Simplify(_gemm_ssr, inline_let=True)
