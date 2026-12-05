"""GEMM on Intel XMX engines through 8x16x16 DPAS tiles."""

from __future__ import annotations

from tilelang import language as T
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment, is_full_region, is_shared
from tilelang.xpu.intrinsics import DpasIntrinEmitter
from tvm import tirx
from tvm.ir import Range
from tvm.target import Target

# Must match kXPUDPAS in src/xpu/op/gemm.cc.
GEMM_INST_XPU_DPAS = "xpu.dpas"


class GemmXPUDpas(GemmBase):
    """fp16/bf16 (fp32 accumulator) or int8 (int32 accumulator) GEMM.

    A and B may each be in shared memory or, untransposed, in registers
    (ss, rs, sr, rr). src/xpu/op/gemm.cc selects this only for those
    combinations; anything else uses ``xpu.fma``.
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
        emitter = self._make_emitter(target, thread_nums)
        layouts = {self.C: emitter.make_dpas_store_layout(self.C)}
        if is_fragment(self.A):
            layouts[self.A] = emitter.make_dpas_load_layout(self.A, "A")
        if is_fragment(self.B):
            layouts[self.B] = emitter.make_dpas_load_layout(self.B, "B")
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
            if not in_regs and not is_shared(buf):
                raise ValueError(f"xpu.dpas needs {name} in shared memory or registers, got {buf.scope()}")
        emitter = self._make_emitter(target, thread_bounds.extent, thread_var=thread_var)
        A_region, B_region, C_region = self.ARegion, self.BRegion, self.CRegion
        A_buf, B_buf, C_buf = A_region.buffer, B_region.buffer, C_region.buffer
        assert is_full_region(C_region), "Fragment output C must be a full region"
        if a_in_regs:
            assert is_full_region(A_region), "Fragment input A must be a full region"
        if b_in_regs:
            assert is_full_region(B_region), "Fragment input B must be a full region"

        a_dtype, b_dtype = self.a_dtype, self.b_dtype
        # Staging arrays for shared operands; never allocated for register ones.
        a_size = emitter.warp_rows * emitter.local_size_a
        b_size = emitter.warp_cols * emitter.local_size_b
        k_steps = emitter.k_tiles
        clear_accum = self.clear_accum
        # A register operand is indexed by the K step, so unroll the K loop to
        # keep those indices constant; otherwise IGC may move the fragment to
        # private memory.
        k_loop = T.unroll if (a_in_regs or b_in_regs) else T.serial

        @T.prim_func
        def _gemm() -> None:
            A_local = T.alloc_local((a_size,), a_dtype)
            B_local = T.alloc_local((b_size,), b_dtype)
            if clear_accum:
                T.clear(C_buf)
            for ki in k_loop(k_steps):
                if not a_in_regs:
                    emitter.ldmatrix_a(A_local, A_region, ki)
                if not b_in_regs:
                    emitter.ldmatrix_b(B_local, B_region, ki)
                emitter.dpas(A_buf if a_in_regs else A_local, B_buf if b_in_regs else B_local, C_buf, ki)

        return _Simplify(_gemm, inline_let=True)
