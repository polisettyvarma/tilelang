"""DPAS (XMX) emitter for Intel Xe2 GPUs.

One instruction, ``tl::dpas_m8n16k16`` (src/tl_templates/xpu/dpas.h),
computes C[8x16] += A[8x16] * B[16x16] on one 16-lane sub-group with fp16 or
bf16 inputs and fp32 accumulation. For lane ``l``:

* ``a[m] = A[m][l]`` for m in 0..7 (the lane picks the K column),
* ``b[k] = B[k][l]`` for k in 0..15 (the lane picks the N column),
* ``c[m] = C[m][l]`` for m in 0..7 (the lane picks the N column).

Sub-groups are numbered ``warp_m`` fastest: thread ``t`` is lane ``t % 16``
of sub-group ``t // 16 = warp_n * block_row_warps + warp_m``. Each sub-group
owns a ``warp_row_tiles x warp_col_tiles`` block of C, made of
``warp_rows x warp_cols`` DPAS tiles.
"""

from __future__ import annotations

import tilelang.language.common as T
from tilelang import tvm as tvm
from tvm import tirx
from tvm.ir import Range
from tvm.tirx import Buffer, BufferLoad, BufferRegion, PrimExpr, Var

from tilelang.language.utils import get_buffer_region_from_load
from tilelang.utils import is_fragment


class DpasIntrinEmitter:
    """Emit shared-to-register loads and DPAS calls for one GEMM tile."""

    M_DIM = 8
    N_DIM = 16
    K_DIM = 16
    SUB_GROUP_SIZE = 16

    def __init__(
        self,
        a_dtype: str,
        b_dtype: str,
        accum_dtype: str,
        a_transposed: bool,
        b_transposed: bool,
        block_row_warps: int,
        block_col_warps: int,
        warp_row_tiles: int,
        warp_col_tiles: int,
        chunk: int,
        thread_var: Var | None = None,
    ):
        assert str(a_dtype) in ("float16", "bfloat16") and str(a_dtype) == str(b_dtype), (
            f"DPAS needs fp16/bf16 inputs, got {a_dtype}, {b_dtype}"
        )
        assert str(accum_dtype) == "float32", f"DPAS accumulates in float32, got {accum_dtype}"
        assert warp_row_tiles % self.M_DIM == 0 and warp_col_tiles % self.N_DIM == 0
        assert chunk % self.K_DIM == 0

        self.a_dtype = a_dtype
        self.b_dtype = b_dtype
        self.accum_dtype = accum_dtype
        self.a_transposed = a_transposed
        self.b_transposed = b_transposed
        self.block_row_warps = block_row_warps
        self.block_col_warps = block_col_warps
        self.warp_row_tiles = warp_row_tiles
        self.warp_col_tiles = warp_col_tiles
        self.chunk = chunk
        self.thread_var = thread_var

        self.micro_size_k = self.K_DIM
        self.local_size_a = self.M_DIM
        self.local_size_b = self.K_DIM
        self.local_size_out = self.M_DIM
        self.warp_rows = warp_row_tiles // self.M_DIM
        self.warp_cols = warp_col_tiles // self.N_DIM

    # Thread binding -----------------------------------------------------

    def get_thread_binding(self) -> PrimExpr:
        if self.thread_var is not None:
            return self.thread_var
        frame = T.KernelLaunchFrame.Current()
        assert frame is not None, "Must be called inside T.Kernel"
        return frame.get_thread_binding()

    def extract_thread_binding(self, thread_id):
        """Return (lane, warp_m, warp_n)."""
        sg = self.SUB_GROUP_SIZE
        lane = thread_id % sg
        warp_m = (thread_id // sg) % self.block_row_warps
        warp_n = (thread_id // (sg * self.block_row_warps)) % self.block_col_warps
        return lane, warp_m, warp_n

    # Shared -> registers ------------------------------------------------

    def ldmatrix_a(self, A_local_buf: Buffer, A_shared, ki: PrimExpr):
        """A_local[i * 8 + m] = A[warp row tile i, row m][K column = lane]."""
        warp_rows, local_size_a = self.warp_rows, self.local_size_a
        warp_row_tiles, micro_k = self.warp_row_tiles, self.micro_size_k
        transposed = self.a_transposed
        region = self._legalize_to_buffer_region(A_shared)
        buf = region.buffer
        base0, base1 = region.region[-2].min, region.region[-1].min
        other = tuple(r.min for r in region.region[:-2])
        thread_binding = self.get_thread_binding()

        @T.macro
        def _ldmatrix_a(A_local_buf, thread_binding, ki):
            lane, warp_m, _ = self.extract_thread_binding(thread_binding)
            for i in T.unroll(warp_rows):
                for m in T.unroll(local_size_a):
                    row = warp_m * warp_row_tiles + i * local_size_a + m
                    col = ki * micro_k + lane
                    if transposed:
                        A_local_buf[i * local_size_a + m] = buf[other + (base0 + col, base1 + row)]
                    else:
                        A_local_buf[i * local_size_a + m] = buf[other + (base0 + row, base1 + col)]

        return _ldmatrix_a(A_local_buf, thread_binding, ki)

    def ldmatrix_b(self, B_local_buf: Buffer, B_shared, ki: PrimExpr):
        """B_local[j * 16 + k] = B[K row k][warp column tile j, column = lane]."""
        warp_cols, local_size_b = self.warp_cols, self.local_size_b
        warp_col_tiles, n_dim, micro_k = self.warp_col_tiles, self.N_DIM, self.micro_size_k
        transposed = self.b_transposed
        region = self._legalize_to_buffer_region(B_shared)
        buf = region.buffer
        base0, base1 = region.region[-2].min, region.region[-1].min
        other = tuple(r.min for r in region.region[:-2])
        thread_binding = self.get_thread_binding()

        @T.macro
        def _ldmatrix_b(B_local_buf, thread_binding, ki):
            lane, _, warp_n = self.extract_thread_binding(thread_binding)
            for j in T.unroll(warp_cols):
                for k in T.unroll(local_size_b):
                    row = ki * micro_k + k
                    col = warp_n * warp_col_tiles + j * n_dim + lane
                    if transposed:
                        B_local_buf[j * local_size_b + k] = buf[other + (base0 + col, base1 + row)]
                    else:
                        B_local_buf[j * local_size_b + k] = buf[other + (base0 + row, base1 + col)]

        return _ldmatrix_b(B_local_buf, thread_binding, ki)

    # DPAS ---------------------------------------------------------------

    def dpas(self, A_local_buf: Buffer, B_local_buf: Buffer, C_local_buf: Buffer):
        """C tile (i, j) += A tile i * B tile j for every tile of this sub-group."""
        warp_rows, warp_cols = self.warp_rows, self.warp_cols
        la, lb, lc = self.local_size_a, self.local_size_b, self.local_size_out

        @T.macro
        def _dpas(A_local_buf, B_local_buf, C_local_buf):
            for i in T.unroll(warp_rows):
                for j in T.unroll(warp_cols):
                    # Base pointers plus offsets: layout lowering would remap
                    # an offset folded into a pointer to the C fragment.
                    T.call_extern(
                        "handle",
                        "tl::dpas_m8n16k16",
                        C_local_buf.data,
                        (i * warp_cols + j) * lc,
                        A_local_buf.data,
                        i * la,
                        B_local_buf.data,
                        j * lb,
                    )

        return _dpas(A_local_buf, B_local_buf, C_local_buf)

    # Layouts ------------------------------------------------------------

    def make_dpas_store_layout(self, local_buf: Buffer) -> T.Fragment:
        """Fragment layout of the block's C accumulator."""
        assert is_fragment(local_buf), "C must be a fragment"
        m_dim, n_dim, sg = self.M_DIM, self.N_DIM, self.SUB_GROUP_SIZE
        warp_row_tiles, warp_col_tiles = self.warp_row_tiles, self.warp_col_tiles
        warp_cols, block_row_warps, lc = self.warp_cols, self.block_row_warps, self.local_size_out

        def forward_thread(i, j):
            warp_m = i // warp_row_tiles
            warp_n = j // warp_col_tiles
            return (warp_n * block_row_warps + warp_m) * sg + j % n_dim

        def forward_index(i, j):
            tile_i = (i % warp_row_tiles) // m_dim
            tile_j = (j % warp_col_tiles) // n_dim
            return (tile_i * warp_cols + tile_j) * lc + i % m_dim

        return T.Fragment(local_buf.shape, forward_thread_fn=forward_thread, forward_index_fn=forward_index)

    # Helpers ------------------------------------------------------------

    @staticmethod
    def _legalize_to_buffer_region(obj) -> BufferRegion:
        if isinstance(obj, BufferRegion):
            return obj
        if isinstance(obj, Buffer):
            ranges = [Range.from_min_extent(tirx.IntImm("int32", 0), e) for e in obj.shape]
            return BufferRegion(obj, ranges)
        if isinstance(obj, BufferLoad):
            region = get_buffer_region_from_load(obj)
            if region is not None:
                return region
            ranges = [Range.from_min_extent(m, tirx.IntImm("int32", 1)) for m in obj.indices]
            return BufferRegion(obj.buffer, ranges)
        raise ValueError(f"Unsupported argument type: {type(obj)}")
