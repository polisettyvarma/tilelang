"""DPAS (XMX) emitter for Intel Xe2 GPUs.

One instruction (src/tl_templates/xpu/dpas.h) computes C[8x16] += A[8xK] *
B[Kx16] on one 16-lane sub-group:

* ``tl::dpas_m8n16k16``: fp16/bf16 inputs, fp32 (or same-type) accumulation,
  K = 16;
* ``tl::dpas_m8n16k32``: int8 inputs, int32 accumulation, K = 32.

Each lane holds ``a_pack = K // 16`` consecutive K values of every A row.
For lane ``l``:

* ``a[m * a_pack + t] = A[m][l * a_pack + t]`` for m in 0..7,
* ``b[k] = B[k][l]`` for k in 0..K-1 (the lane picks the N column),
* ``c[m] = C[m][l]`` for m in 0..7 (the lane picks the N column).

Sub-groups are numbered ``warp_m`` fastest: thread ``t`` is lane ``t % 16``
of sub-group ``t // 16 = warp_n * block_row_warps + warp_m``. Each sub-group
owns a ``warp_row_tiles x warp_col_tiles`` block of C, made of
``warp_rows x warp_cols`` DPAS tiles.

For int8 the per-step staging arrays are packed (see ``stage_*``): A as
``a16[i * 8 + m] = A[m][2l] | A[m][2l + 1] << 8`` and B as
``b32[j * 8 + q] = B[4q][l] | ... | B[4q + 3][l] << 24``.

A or B may also live in registers (a fragment). Their per-thread order is
tile-major, then K tile, then the values of one DPAS operand; for 16-bit A,
``A[i][k] -> ((i_tile * k_tiles + k // 16) * 8 + i % 8)`` on lane ``k % 16``.
With one sub-group per row of C (``block_col_warps == 1``) that equals the
C accumulator layout, so a C fragment converted to fp16/bf16 feeds the next
GEMM as A without data movement (P @ V in attention).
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
    SUB_GROUP_SIZE = 16

    # input dtype -> (accumulator dtypes, K per instruction, template function).
    # fp32 is the usual fp16/bf16 accumulator; same-type accumulation is what
    # a kernel gets when it declares a 16-bit C fragment.
    SUPPORTED = {
        "float16": (("float32", "float16"), 16, "tl::dpas_m8n16k16"),
        "bfloat16": (("float32", "bfloat16"), 16, "tl::dpas_m8n16k16"),
        "int8": (("int32",), 32, "tl::dpas_m8n16k32"),
    }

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
        assert str(a_dtype) in self.SUPPORTED and str(a_dtype) == str(b_dtype), (
            f"DPAS needs fp16/bf16/int8 inputs, got {a_dtype}, {b_dtype}"
        )
        accums, k_dim, intrin = self.SUPPORTED[str(a_dtype)]
        assert str(accum_dtype) in accums, f"DPAS with {a_dtype} inputs accumulates in {' or '.join(accums)}, got {accum_dtype}"
        assert warp_row_tiles % self.M_DIM == 0 and warp_col_tiles % self.N_DIM == 0
        assert chunk % k_dim == 0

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

        self.intrin = intrin
        self.micro_size_k = k_dim
        self.a_pack = k_dim // self.SUB_GROUP_SIZE
        self.local_size_a = self.M_DIM * self.a_pack
        self.local_size_b = k_dim
        self.local_size_out = self.M_DIM
        self.warp_rows = warp_row_tiles // self.M_DIM
        self.warp_cols = warp_col_tiles // self.N_DIM
        self.k_tiles = chunk // k_dim
        # Per-K-step staging arrays (filled by ldmatrix_a/b). int8 operands are
        # staged packed, one int16 per two K values of A and one int32 per
        # four of B (the DPAS register form), so the 2D block loads land in
        # place; a byte array would make IGC shuffle every byte.
        self.packed = str(a_dtype) == "int8"
        self.stage_a_dtype = "int16" if self.packed else str(a_dtype)
        self.stage_b_dtype = "int32" if self.packed else str(b_dtype)
        self.stage_size_a = self.M_DIM
        self.stage_size_b = k_dim // 4 if self.packed else k_dim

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

    # Operand loads ------------------------------------------------------
    #
    # A and B come from shared memory or, when T.gemm is given global tensor
    # regions, straight from global memory. Untransposed global operands that
    # satisfy the 2D block I/O limits use one block load per tile group
    # (src/tl_templates/xpu/block_io.h); everything else, and a global base
    # that turns out not to be 64-byte aligned at run time, uses per-element
    # loads.

    @staticmethod
    def _block_io_params(region: BufferRegion, transposed: bool):
        """(element bytes, width bytes, height, pitch bytes) for a 2D block load, or None."""
        buf = region.buffer
        if buf.scope() != "global" or transposed or len(buf.shape) != 2:
            return None
        if not all(isinstance(d, tirx.IntImm) for d in buf.shape):
            return None
        rows, cols = (int(d) for d in buf.shape)
        # Row-major and contiguous: no strides, or exactly (cols, 1).
        strides = list(buf.strides)
        if strides and not (all(isinstance(st, tirx.IntImm) for st in strides) and [int(st) for st in strides] == [cols, 1]):
            return None
        esize = tvm.DataType(buf.dtype).bits // 8
        width = cols * esize
        if esize not in (1, 2) or width < 64 or width % 16 != 0 or width >= 1 << 24 or rows >= 1 << 24:
            return None
        return esize, width, rows, width

    @staticmethod
    def _largest_divisor(n: int, options: tuple[int, ...]) -> int:
        return next(o for o in options if n % o == 0)

    @staticmethod
    def _pack_bytes(values, dtype: str) -> PrimExpr:
        """Little-endian pack of int8 `values` into one `dtype` word."""
        word = None
        for t, v in enumerate(values):
            byte = tirx.Cast("uint32", v) & tirx.const(0xFF, "uint32")
            if t:
                byte = byte << tirx.const(8 * t, "uint32")
            word = byte if word is None else word | byte
        return tirx.Cast(dtype, word)

    def ldmatrix_a(self, A_local_buf: Buffer, A_shared, ki: PrimExpr):
        """Fill this K step's A staging array (see the module docstring)."""
        warp_rows, stage_a, m_dim, a_pack = self.warp_rows, self.stage_size_a, self.M_DIM, self.a_pack
        packed, stage_dtype = self.packed, self.stage_a_dtype
        warp_row_tiles, micro_k = self.warp_row_tiles, self.micro_size_k
        transposed = self.a_transposed
        region = self._legalize_to_buffer_region(A_shared)
        buf = region.buffer
        base0, base1 = region.region[-2].min, region.region[-1].min
        other = tuple(r.min for r in region.region[:-2])
        thread_binding = self.get_thread_binding()

        def element(row, col):
            if transposed:
                return buf[other + (base0 + col, base1 + row)]
            return buf[other + (base0 + row, base1 + col)]

        block_io = self._block_io_params(region, transposed)
        if block_io is not None:
            esize, width, height, pitch = block_io
            # Rows per load: lane l gets row r of the group at dst[r * a_pack].
            rows_per_load = self._largest_divisor(warp_row_tiles, (32, 16, 8))
            loads = warp_row_tiles // rows_per_load
            load = f"tl::block_load_2d<{esize}, {16 * a_pack}, {rows_per_load}, 1>"

        @T.macro
        def _scalar_a(A_local_buf, thread_binding, ki):
            lane, warp_m, _ = self.extract_thread_binding(thread_binding)
            for i in T.unroll(warp_rows):
                for m in T.unroll(m_dim):
                    row = warp_m * warp_row_tiles + i * m_dim + m
                    col = ki * micro_k + lane * a_pack
                    if packed:
                        A_local_buf[i * stage_a + m] = self._pack_bytes([element(row, col + t) for t in range(a_pack)], stage_dtype)
                    else:
                        A_local_buf[i * stage_a + m] = element(row, col)

        @T.macro
        def _block_a(A_local_buf, thread_binding, ki):
            _, warp_m, _ = self.extract_thread_binding(thread_binding)
            if T.call_extern("bool", "tl::block_io_aligned", buf.data):
                for c in T.unroll(loads):
                    T.call_extern(
                        "handle",
                        load,
                        A_local_buf.data,
                        c * rows_per_load,
                        buf.data,
                        width,
                        height,
                        pitch,
                        base1 + ki * micro_k,
                        base0 + warp_m * warp_row_tiles + c * rows_per_load,
                    )
            else:
                _scalar_a(A_local_buf, thread_binding, ki)

        if block_io is None:
            return _scalar_a(A_local_buf, thread_binding, ki)
        return _block_a(A_local_buf, thread_binding, ki)

    def ldmatrix_b(self, B_local_buf: Buffer, B_shared, ki: PrimExpr):
        """Fill this K step's B staging array (see the module docstring)."""
        warp_cols, stage_b, packed, stage_dtype = self.warp_cols, self.stage_size_b, self.packed, self.stage_b_dtype
        per_word = self.local_size_b // stage_b
        warp_col_tiles, n_dim, micro_k = self.warp_col_tiles, self.N_DIM, self.micro_size_k
        transposed = self.b_transposed
        region = self._legalize_to_buffer_region(B_shared)
        buf = region.buffer
        base0, base1 = region.region[-2].min, region.region[-1].min
        other = tuple(r.min for r in region.region[:-2])
        thread_binding = self.get_thread_binding()

        def element(row, col):
            if transposed:
                return buf[other + (base0 + col, base1 + row)]
            return buf[other + (base0 + row, base1 + col)]

        block_io = self._block_io_params(region, transposed)
        if block_io is not None:
            esize, width, height, pitch = block_io
            # Up to 64 bytes of row per load: 2 tiles of 16-bit, 4 of 8-bit.
            tiles_per_load = self._largest_divisor(warp_cols, (4, 2, 1) if esize == 1 else (2, 1))
            loads = warp_cols // tiles_per_load
            load = f"tl::block_load_2d_vnni<{esize}, {n_dim}, {micro_k}, {tiles_per_load}>"

        @T.macro
        def _scalar_b(B_local_buf, thread_binding, ki):
            lane, _, warp_n = self.extract_thread_binding(thread_binding)
            for j in T.unroll(warp_cols):
                for q in T.unroll(stage_b):
                    row = ki * micro_k + q * per_word
                    col = warp_n * warp_col_tiles + j * n_dim + lane
                    if packed:
                        B_local_buf[j * stage_b + q] = self._pack_bytes([element(row + t, col) for t in range(per_word)], stage_dtype)
                    else:
                        B_local_buf[j * stage_b + q] = element(row, col)

        @T.macro
        def _block_b(B_local_buf, thread_binding, ki):
            _, _, warp_n = self.extract_thread_binding(thread_binding)
            if T.call_extern("bool", "tl::block_io_aligned", buf.data):
                for c in T.unroll(loads):
                    T.call_extern(
                        "handle",
                        load,
                        B_local_buf.data,
                        c * tiles_per_load * stage_b,
                        buf.data,
                        width,
                        height,
                        pitch,
                        base1 + warp_n * warp_col_tiles + c * tiles_per_load * n_dim,
                        base0 + ki * micro_k,
                    )
            else:
                _scalar_b(B_local_buf, thread_binding, ki)

        if block_io is None:
            return _scalar_b(B_local_buf, thread_binding, ki)
        return _block_b(B_local_buf, thread_binding, ki)

    def prefetch(self, A_region, B_region, distance: int):
        """Prefetch this sub-group's A rows and B columns `distance` K tiles ahead.

        Assumes the enclosing loop walks K in steps of this GEMM's K extent,
        as a standard tiled GEMM does; any other access pattern only wastes
        the prefetch. Only untransposed global operands that qualify for 2D
        block loads are prefetched.
        """
        chunk = self.chunk
        calls = []
        for which, obj, transposed in (("A", A_region, self.a_transposed), ("B", B_region, self.b_transposed)):
            region = self._legalize_to_buffer_region(obj)
            params = self._block_io_params(region, transposed)
            if params is None:
                continue
            esize, width, height, pitch = params
            base0, base1 = region.region[-2].min, region.region[-1].min
            if which == "A":
                rows, cols = self.warp_row_tiles, chunk
            else:
                rows, cols = chunk, self.warp_col_tiles
            # One prefetch covers up to 32 rows x 64 bytes: 16-bit 16 x 2
            # blocks, 8-bit 32 x 2; one block when the width needs it.
            w_elems = 16 if esize == 2 else 32
            if cols % w_elems != 0:
                continue
            count = 2 if cols % (2 * w_elems) == 0 else 1
            tile_cols = w_elems * count
            h = self._largest_divisor(rows, (32, 16, 8, 4, 2, 1))
            calls.append(
                (
                    which,
                    region.buffer,
                    esize,
                    width,
                    height,
                    pitch,
                    base0,
                    base1,
                    rows // h,
                    cols // tile_cols,
                    h,
                    w_elems,
                    count,
                    tile_cols,
                )
            )
        thread_binding = self.get_thread_binding()
        warp_row_tiles, warp_col_tiles = self.warp_row_tiles, self.warp_col_tiles

        # One macro per operand, with the buffer captured by the closure: a
        # macro loop variable bound to a Buffer would rename the buffer.
        def make(which, buf, esize, width, height, pitch, base0, base1, n_r, n_c, h, w_elems, count, tile_cols):
            fn = f"tl::block_prefetch_2d<{esize}, {w_elems}, {h}, {count}>"

            @T.macro
            def _prefetch(thread_binding):
                _, warp_m, warp_n = self.extract_thread_binding(thread_binding)
                # No alignment branch: tl::block_prefetch_2d aligns the base
                # itself, and a branch here costs ~5% of fp16 throughput.
                for r in T.unroll(n_r):
                    for c in T.unroll(n_c):
                        if which == "A":
                            x = base1 + distance * chunk + c * tile_cols
                            y = base0 + warp_m * warp_row_tiles + r * h
                        else:
                            x = base1 + warp_n * warp_col_tiles + c * tile_cols
                            y = base0 + distance * chunk + r * h
                        T.call_extern("handle", fn, buf.data, width, height, pitch, x, y)

            return _prefetch

        for call in calls:
            make(*call)(thread_binding)

    # DPAS ---------------------------------------------------------------

    def dpas(self, A_buf: Buffer, B_buf: Buffer, C_local_buf: Buffer, ki: PrimExpr = 0):
        """C tile (i, j) += A tile i * B tile j for every tile of this sub-group.

        A and B are either the per-K-step arrays filled by ldmatrix_a/b or
        whole-K fragments (see the module docstring); ``ki`` selects the K
        tile of a fragment.
        """
        warp_rows, warp_cols, k_tiles = self.warp_rows, self.warp_cols, self.k_tiles
        la, lb, lc = self.local_size_a, self.local_size_b, self.local_size_out
        sa, sb = self.stage_size_a, self.stage_size_b
        a_is_fragment, b_is_fragment = is_fragment(A_buf), is_fragment(B_buf)
        intrin = self.intrin

        def a_offset(i):
            return (i * k_tiles + ki) * la if a_is_fragment else i * sa

        def b_offset(j):
            return (j * k_tiles + ki) * lb if b_is_fragment else j * sb

        @T.macro
        def _dpas(A_buf, B_buf, C_local_buf):
            for i in T.unroll(warp_rows):
                for j in T.unroll(warp_cols):
                    # Base pointers plus offsets: layout lowering would remap
                    # an offset folded into a pointer to a fragment.
                    T.call_extern(
                        "handle",
                        intrin,
                        C_local_buf.data,
                        (i * warp_cols + j) * lc,
                        A_buf.data,
                        a_offset(i),
                        B_buf.data,
                        b_offset(j),
                    )

        return _dpas(A_buf, B_buf, C_local_buf)

    # Layouts ------------------------------------------------------------

    def make_dpas_load_layout(self, local_buf: Buffer, matrix: str) -> T.Fragment:
        """Fragment layout of a register A (M x K) or B (K x N) operand.

        Sub-groups that share the operand hold replicated copies: A is
        replicated over ``warp_n``, B over ``warp_m``.
        """
        assert is_fragment(local_buf), f"{matrix} must be a fragment"
        assert matrix in ("A", "B")
        m_dim, n_dim, k_dim, sg = self.M_DIM, self.N_DIM, self.micro_size_k, self.SUB_GROUP_SIZE
        k_tiles, block_row_warps, a_pack, la = self.k_tiles, self.block_row_warps, self.a_pack, self.local_size_a

        if matrix == "A":
            warp_row_tiles = self.warp_row_tiles
            replicate = self.block_col_warps

            def forward_thread(i, k, rep):
                return (rep * block_row_warps + i // warp_row_tiles) * sg + (k % k_dim) // a_pack

            def forward_index(i, k):
                return (((i % warp_row_tiles) // m_dim) * k_tiles + k // k_dim) * la + (i % m_dim) * a_pack + k % a_pack

        else:
            warp_col_tiles = self.warp_col_tiles
            replicate = self.block_row_warps

            def forward_thread(k, j, rep):
                return ((j // warp_col_tiles) * block_row_warps + rep) * sg + j % n_dim

            def forward_index(k, j):
                return (((j % warp_col_tiles) // n_dim) * k_tiles + k // k_dim) * k_dim + k % k_dim

        if replicate == 1:
            thread_fn = lambda a, b: forward_thread(a, b, 0)  # noqa: E731
        else:
            thread_fn = forward_thread
        return T.Fragment(local_buf.shape, forward_thread_fn=thread_fn, replicate=replicate, forward_index_fn=forward_index)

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
