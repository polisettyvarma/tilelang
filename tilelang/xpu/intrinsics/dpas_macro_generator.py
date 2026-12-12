"""DPAS (XMX) emitter for Intel Xe2 GPUs.

One instruction (src/tl_templates/xpu/dpas.h) computes C[8x16] += A[8xK] *
B[Kx16] on one 16-lane sub-group:

* ``tl::dpas_m8n16k16``: fp16/bf16 inputs, fp32 (or same-type) accumulation,
  K = 16;
* ``tl::dpas_m8n16k32``: int8 inputs (uint8 with ``<false>``), int32 accumulation, K = 32;
* ``tl::dpas_m8n16k64``: int4 inputs, int32 accumulation, K = 64;
* ``tl::dpas_m8n16k8``: tfloat32 inputs (fp32 storage), fp32 accumulation,
  K = 8.

For 16-bit, int8 and int4 inputs each lane holds ``a_pack = K // 16`` consecutive
K values of every A row. For lane ``l``:

* ``a[m * a_pack + t] = A[m][l * a_pack + t]`` for m in 0..7 (tfloat32:
  ``a[j] = A[2j + l // 8][l % 8]`` for j in 0..3, two rows per 16 lanes),
* ``b[k] = B[k][l]`` for k in 0..K-1 (the lane picks the N column),
* ``c[m] = C[m][l]`` for m in 0..7 (the lane picks the N column).

Sub-groups are numbered ``warp_m`` fastest: thread ``t`` is lane ``t % 16``
of sub-group ``t // 16 = warp_n * block_row_warps + warp_m``. Each sub-group
owns a ``warp_row_tiles x warp_col_tiles`` block of C, made of
``warp_rows x warp_cols`` DPAS tiles.

For int8 the per-step staging arrays are packed (see ``stage_*``): A as
``a16[i * 8 + m] = A[m][2l] | A[m][2l + 1] << 8`` and B as
``b32[j * 8 + q] = B[4q][l] | ... | B[4q + 3][l] << 24``; for int4 likewise
with four (A) and eight (B) nibbles per word, the even K in the low one.

A or B may also live in registers (a fragment). Their per-thread order is
tile-major, then K tile, then the values of one DPAS operand; for 16-bit A,
``A[i][k] -> ((i_tile * k_tiles + k // 16) * 8 + i % 8)`` on lane ``k % 16``.
With one sub-group per row of C (``block_col_warps == 1``) that equals the
C accumulator layout, so a C fragment converted to fp16/bf16 feeds the next
GEMM as A without data movement (P @ V in attention).
"""

from __future__ import annotations

import functools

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
        # Unsigned operands: the same instruction without the signed flags.
        "uint8": (("int32",), 32, "tl::dpas_m8n16k32<false>"),
        # Packed two per byte in global and shared memory, as for T.int4.
        "int4": (("int32",), 64, "tl::dpas_m8n16k64"),
        # T.tfloat32, a TVM custom type.
        "custom[tfloat32]": (("float32",), 8, "tl::dpas_m8n16k8"),
        # fp8 is staged like int8, 32 K per step, and converted to two fp16
        # DPAS operands per tile (tl::fp8_a_to_half / tl::fp8_b_to_half).
        "float8_e4m3fn": (("float32",), 32, "tl::dpas_m8n16k16"),
        "float8_e4m3": (("float32",), 32, "tl::dpas_m8n16k16"),
        "float8_e5m2": (("float32",), 32, "tl::dpas_m8n16k16"),
        # fp4 (e2m1) likewise, packed two per byte (tl::fp4_a_to_half /
        # tl::fp4_b_to_half).
        "float4_e2m1fn": (("float32",), 32, "tl::dpas_m8n16k16"),
    }
    FP8 = ("float8_e4m3fn", "float8_e4m3", "float8_e5m2")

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
        tile_row_warps: int | None = None,
        tile_col_warps: int | None = None,
    ):
        """``block_row_warps x block_col_warps`` sub-groups split the tile
        (ComputeDpasWarpPartition, src/xpu/op/gemm.cc). ``tile_row_warps``
        (``tile_col_warps``), by default the same, is the number of distinct
        row (column) blocks of C: with fewer DPAS tiles than sub-groups along
        a dimension, ``block_row_warps // tile_row_warps`` sub-groups compute
        each block, and C is a replicated fragment."""
        assert str(a_dtype) in self.SUPPORTED and str(a_dtype) == str(b_dtype), (
            f"DPAS needs fp16/bf16/int8/uint8/int4/tfloat32/fp8 inputs, got {a_dtype}, {b_dtype}"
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
        self.tile_row_warps = tile_row_warps or block_row_warps
        self.tile_col_warps = tile_col_warps or block_col_warps
        assert block_row_warps % self.tile_row_warps == 0 and block_col_warps % self.tile_col_warps == 0
        self.row_replicas = block_row_warps // self.tile_row_warps
        self.col_replicas = block_col_warps // self.tile_col_warps
        self.warp_row_tiles = warp_row_tiles
        self.warp_col_tiles = warp_col_tiles
        self.chunk = chunk
        self.thread_var = thread_var

        self.fp8 = str(a_dtype) in self.FP8
        self.fp4 = str(a_dtype) == "float4_e2m1fn"
        # Operands converted to fp16 DPAS operands once loaded.
        self.converted = self.fp8 or self.fp4
        self.fp8_e4m3 = "true" if str(a_dtype) != "float8_e5m2" else "false"
        # False converts e4m3 operands to 2^-8 times their values, without
        # the conversion's multiply; the GEMM then scales its accumulator
        # (tl::fp8_high_bytes_to_half2, tl::dpas_scale_accumulator).
        self.fp8_times256 = True
        # fp16 values per tile and lane of the converted fp8 operands: two
        # fp16 DPAS operands of 8 (A) and 16 (B) values.
        self.half_size_a = 2 * self.M_DIM
        self.half_size_b = 2 * self.N_DIM
        self.intrin = intrin
        self.micro_size_k = k_dim
        # tf32 A tiles are 8 x 8: each lane holds one K of every other row.
        self.tf32 = str(a_dtype) == "custom[tfloat32]"
        self.a_pack = max(1, k_dim // self.SUB_GROUP_SIZE)
        self.local_size_a = self.M_DIM * k_dim // self.SUB_GROUP_SIZE
        self.local_size_b = k_dim
        self.local_size_out = self.M_DIM
        self.warp_rows = warp_row_tiles // self.M_DIM
        self.warp_cols = warp_col_tiles // self.N_DIM
        self.k_tiles = chunk // k_dim
        # Per-K-step staging arrays (filled by ldmatrix_a/b). int8 operands are
        # staged packed, one int16 per two K values of A and one int32 per
        # four of B (the DPAS register form), so the 2D block loads land in
        # place; a byte array would make IGC shuffle every byte.
        # fp8 is loaded and staged exactly like int8, int4 with twice the
        # values per word.
        self.int4 = str(a_dtype) == "int4"
        self.packed = str(a_dtype) in ("int8", "uint8") or self.fp8 or self.int4 or self.fp4
        self.value_bits = 4 if self.int4 or self.fp4 else 8
        # fp4 A holds one byte (two K) per row and lane: 32 K per step.
        self.stage_a_dtype = ("uint8" if self.fp4 else "int16") if self.packed else str(a_dtype)
        self.stage_b_dtype = "int32" if self.packed else str(b_dtype)
        a_word_bits = 8 if self.fp4 else 16
        self.stage_size_a = self.local_size_a * self.value_bits // a_word_bits if self.packed else self.local_size_a
        self.stage_size_b = k_dim * self.value_bits // 32 if self.packed else k_dim

    # Thread binding -----------------------------------------------------

    def get_thread_binding(self) -> PrimExpr:
        if self.thread_var is not None:
            return self.thread_var
        frame = T.KernelLaunchFrame.Current()
        assert frame is not None, "Must be called inside T.Kernel"
        return frame.get_thread_binding()

    def extract_thread_binding(self, thread_id):
        """Return (lane, warp_m, warp_n): the sub-group's block of C. The
        copies of a replicated C (see __init__) get the same block."""
        sg = self.SUB_GROUP_SIZE
        lane = thread_id % sg
        warp_m = (thread_id // sg) % self.block_row_warps
        warp_n = (thread_id // (sg * self.block_row_warps)) % self.block_col_warps
        if self.row_replicas > 1:
            warp_m = warp_m % self.tile_row_warps
        if self.col_replicas > 1:
            warp_n = warp_n % self.tile_col_warps
        return lane, warp_m, warp_n

    # Operand loads ------------------------------------------------------
    #
    # A and B come from shared memory or, when T.gemm is given global tensor
    # regions, straight from global memory. Global operands that satisfy the
    # 2D block I/O limits use one block load per tile group
    # (src/tl_templates/xpu/block_io.h): plain loads for A, VNNI loads for B
    # and, for a transposed operand, transposed 32-bit loads, which read a
    # row-major A^T or B^T straight into the DPAS layout (16-bit A and B, int8
    # and int4 B). int4 surfaces are in bytes (A and B^T only). Shared operands in the GEMM's own layout use one SLM read per tile
    # (see "Shared operands" below). Everything else, and a global base that
    # turns out not to be 64-byte aligned at run time, uses per-element loads.

    @staticmethod
    def _row_dim(region: BufferRegion):
        """The dimension of ``region`` that holds the tile's rows, or None.

        The tile's columns are the buffer's last dimension and its rows the
        one other dimension the region spans (the second-to-last when the
        region spans only the last). Every other dimension (batch, head, ...)
        must have extent 1: in a [batch, seq, heads, dim] tensor a tile
        Q[b, s0 : s0 + BM, h, :] has its rows in dimension 1.
        """
        ndim = len(region.region)
        spanned = [d for d, r in enumerate(region.region[:-1]) if not (isinstance(r.extent, tirx.IntImm) and int(r.extent) == 1)]
        if len(spanned) > 1 or ndim < 2:
            return None
        return spanned[0] if spanned else ndim - 2

    # Set by the GEMM lowering for operands the global-operand pass marked as
    # possibly reaching past the tensor's rows or columns.
    zero_fill_rows_a = False
    zero_fill_rows_b = False
    zero_fill_cols_a = False
    zero_fill_cols_b = False

    @classmethod
    def _tile_element(
        cls, region: BufferRegion, row: PrimExpr, col: PrimExpr, zero_fill_rows: bool = False, zero_fill_cols: bool = False
    ) -> PrimExpr:
        """Element (row, col) of the tile ``region`` selects.

        With ``zero_fill_rows`` (``zero_fill_cols``), for a global operand the
        global-operand pass could not prove inside the tensor, such as varlen
        attention's last tile of a sequence or the last tiles of a GEMM of
        symbolic size, a row (column) outside the tensor reads as zero, as
        with T.copy and 2D block loads.
        """
        buf = region.buffer
        index = [r.min for r in region.region]
        row_dim = cls._row_dim(region)
        index[row_dim] = index[row_dim] + row
        index[-1] = index[-1] + col
        if not (zero_fill_rows or zero_fill_cols) or buf.scope() != "global":
            return buf[tuple(index)]
        r, height = index[row_dim], buf.shape[row_dim]
        c, cols = index[-1], buf.shape[-1]
        # tl::load_guarded checks the row and addresses the element in
        # 32-bit arithmetic from the surface's base pointer. Indexing the
        # buffer instead, an unbounded row (varlen's cu_seqlens offset) makes
        # the index legalizer widen every address to 64 bits: 14 KB of spill
        # in varlen attention's fallback, and a slower hot path beside it.
        # A surface of symbolic size may not fit in 32 bits.
        # (int4 surfaces are in bytes, which hold two elements.)
        surface = None if buf.dtype.bits == 4 else cls._block_io_surface(region)
        if surface is not None:
            esize, _, rows, pitch, base = surface
            if isinstance(rows, int) and isinstance(pitch, int) and rows * (pitch // esize) < 1 << 31:
                if zero_fill_cols:
                    return tirx.call_extern(buf.dtype, "tl::load_guarded_2d", base, pitch // esize, rows, cols, r, c)
                return tirx.call_extern(buf.dtype, "tl::load_guarded", base, pitch // esize, rows, r, c)
        conds = []
        if zero_fill_rows:
            conds += [r >= 0, r < height]
        if zero_fill_cols:
            conds += [c >= 0, c < cols]
        in_bounds = functools.reduce(tirx.And, conds)
        return tirx.if_then_else(in_bounds, buf[tuple(index)], tirx.const(0, buf.dtype))

    @classmethod
    def _block_io_surface(cls, region: BufferRegion):
        """(element bytes, width bytes, height, pitch bytes, base pointer) of a global operand, or None.

        The surface is the matrix whose rows are the region's row dimension
        (_row_dim) and whose columns are the buffer's last dimension, which
        must be contiguous; its pitch is the row dimension's stride, so
        dimensions between the two (heads in [batch, seq, heads, dim]) and
        padded rows (a tensor with explicit strides) just widen it. The
        indices of the other dimensions are folded into the base pointer.

        Width, height and pitch are ints for a static shape and PrimExprs
        where the shape is symbolic. Only the static ones are checked here;
        block_io_checks checks the others as the kernel runs.

        An int4 matrix (2D, static, packed two per byte) is a surface of
        bytes, half as wide: callers address its columns in bytes
        (``_col_bytes``).
        """
        buf = region.buffer
        ndim = len(buf.shape)
        if buf.scope() != "global" or ndim < 2 or len(region.region) != ndim:
            return None
        row_dim = cls._row_dim(region)
        if row_dim is None:
            return None
        shape = [int(d) if isinstance(d, tirx.IntImm) else d for d in buf.shape]
        # Row-major: the compact strides, or explicit ones with a contiguous
        # last dimension.
        strides = [1] * ndim
        for d in range(ndim - 2, -1, -1):
            strides[d] = strides[d + 1] * shape[d + 1]
        if buf.strides:
            if not tvm.arith.Analyzer().can_prove_equal(buf.strides[-1], 1):
                return None
            strides = [int(st) if isinstance(st, tirx.IntImm) else st for st in buf.strides]
        bits = tvm.DataType(buf.dtype).bits
        esize = bits // 8
        rows, cols = shape[row_dim], shape[-1]
        width, pitch = cols * esize, strides[row_dim] * esize
        if bits == 4:
            if ndim != 2 or not all(isinstance(v, int) for v in (cols, strides[row_dim])) or cols % 2 or strides[row_dim] % 2:
                return None
            esize, width, pitch = 1, cols // 2, strides[row_dim] // 2
        if isinstance(width, int) and isinstance(pitch, int) and pitch < width:
            return None
        if esize not in (1, 2, 4):
            return None
        if isinstance(width, int) and (width < 64 or width % 16 != 0):
            return None
        if isinstance(pitch, int) and (pitch % 16 != 0 or pitch >= 1 << 24):
            return None
        if isinstance(rows, int) and rows >= 1 << 24:
            return None
        if ndim == 2:
            base = buf.data
        else:
            # A read-only access pointer (not address_of a load, which passes
            # such as LoopUnswitching must treat as a possible write).
            offset = 0
            for d in range(ndim - 1):
                if d != row_dim:
                    offset = offset + region.region[d].min * strides[d]
            base = buf.access_ptr("r", offset=offset, extent=(rows - 1) * strides[row_dim] + cols)
        return esize, width, rows, pitch, base

    @classmethod
    def _block_io_mode(cls, region: BufferRegion, transposed: bool, operand: str):
        """How a 2D block load reads this operand: None, "plain" or "transpose"."""
        surface = cls._block_io_surface(region)
        if surface is None:
            return None
        analyzer = tvm.arith.Analyzer()
        if region.buffer.dtype.bits == 4:
            # Plain loads of int4 A from a whole byte; transposed loads of
            # int4 B^T, whose 32-bit words hold eight K of a column. int4 B
            # would need nibbles of eight rows per VNNI word.
            if operand == "A" and not transposed:
                return "plain" if analyzer.can_prove_equal(tirx.floormod(region.region[-1].min, 2), 0) else None
            if operand == "B" and transposed:
                return "transpose" if analyzer.can_prove_equal(tirx.floormod(region.region[-1].min, 8), 0) else None
            return None
        if not transposed:
            return "plain"
        esize = surface[0]
        # int8 A^T would need bytes of two K rows per word. (A tf32 A^T has
        # its own transposed load, tl::block_load_2d_tf32_a_t.)
        if esize == 1 and operand == "A":
            return None
        # Transposed loads address 32-bit words: the region must start on one
        # along the contiguous dimension (src/xpu/transform/ mirrors this).
        words = 4 // esize
        if not analyzer.can_prove_equal(tirx.floormod(region.region[-1].min, words), 0):
            return None
        return "transpose"

    @staticmethod
    def _col_bytes(region: BufferRegion, col: PrimExpr) -> PrimExpr:
        """Column ``col`` of ``region``'s surface: int4 surfaces are in
        bytes (_block_io_surface), others in elements."""
        return col // 2 if region.buffer.dtype.bits == 4 else col

    @staticmethod
    def _largest_divisor(n: int, options: tuple[int, ...]) -> int:
        return next(o for o in options if n % o == 0)

    @staticmethod
    def _pack_bytes(values, dtype: str, bits: int = 8) -> PrimExpr:
        """Little-endian pack of `bits`-bit `values` (int8 / uint8 or fp8 codes, or
        int4 with `bits` 4) into one `dtype` word."""
        word = None
        for t, v in enumerate(values):
            if str(v.dtype) == "float4_e2m1fn":
                # Not pure, so that loop vectorization keeps it scalar: a
                # 32-lane uint32 code vector has no XPU type.
                v = tirx.call_extern("uint32", "tl::small_float_code", v)
            elif str(v.dtype) not in ("int8", "uint8", "int4"):
                v = tirx.reinterpret("uint8", v)
            part = tirx.Cast("uint32", v) & tirx.const((1 << bits) - 1, "uint32")
            if t:
                part = part << tirx.const(bits * t, "uint32")
            word = part if word is None else word | part
        return tirx.Cast(dtype, word)

    # Shared operands ----------------------------------------------------
    #
    # Read element by element, a shared operand costs one SLM message per
    # 16-bit value per lane: 8 per A tile, 16 per B tile (fp16 4096^3 runs at
    # 18 TFLOPS with B^T, 26 with B, against 65 with no operand loads).
    # make_slm_layout stores every DPAS tile as one contiguous block of SLM,
    # read with one message:
    #
    # * A, [M, K]: K panels, [K / kd][M][kd]. An 8 x kd tile is 8 rows of
    #   32 bytes, and a sub-group block read gives lane l word l of each row,
    #   the DPAS register (tl::slm_block_read). For tf32 a word is a value,
    #   and word l + 16 j, row 2j + l // 8, is again the register.
    # * A^T, [K, M]: 16 x 8 tiles, K-major, [K / kd][M / 8][kd][8]. Lane l
    #   reads row k = l, 8 contiguous M values (tl::slm_lane_read). Not for
    #   int8 or int4, which would need two rows per lane. A tf32 A^T is stored as A
    #   is, [K / kd][M][kd], and read the same way.
    # * B, [K, N]: kd x 16 tiles, K-major, [K / kd][N / 16][kd][16]. A block
    #   read gives lane l column l, packed into VNNI words in registers
    #   (tl::slm_block_read_vnni; tf32 needs no packing: tl::slm_block_read).
    #   Not for int4, whose VNNI words hold nibbles of eight rows.
    # * B^T, [N, K]: 16 x kd tiles, N-major, [K / kd][N / 16][16][kd]. Lane
    #   l reads row n = l, 32 contiguous bytes of K, already the VNNI words
    #   (tl::slm_lane_read).
    #
    # Each layout keeps the tile's rows in the buffer's own order, so copies
    # from global memory stay 16-byte vectors.
    #
    # The GEMM proposes these layouts during layout inference and the lowering
    # sets slm_block_a / slm_block_b when the buffer actually got one: an
    # existing layout (an annotation, or another GEMM using the buffer as the
    # other operand) is kept and read element by element.
    slm_block_a = False
    slm_block_b = False

    def make_slm_layout(self, buf: Buffer, matrix: str):
        """The block-read layout of shared operand ``buf`` (see above), or None
        when its shape does not split into whole DPAS tiles. The matrix is
        the last two dimensions; leading ones (pipeline stages) are kept."""
        assert matrix in ("A", "B")
        if len(buf.shape) < 2 or not all(isinstance(d, tirx.IntImm) for d in buf.shape):
            return None
        kd, m_dim, n_dim = self.micro_size_k, self.M_DIM, self.N_DIM
        transposed = self.a_transposed if matrix == "A" else self.b_transposed
        if matrix == "A" and transposed and self.packed:
            return None
        # A block read packs B into VNNI words byte by byte; int4 B needs
        # nibbles of eight rows per word.
        if matrix == "B" and not transposed and self.value_bits == 4:
            return None
        rows, cols = (int(d) for d in buf.shape[-2:])
        k_extent, other = (rows, cols) if (matrix == "A") == transposed else (cols, rows)
        if k_extent % kd or other % (m_dim if matrix == "A" else n_dim):
            return None
        # Map (row, column) of the buffer's matrix to [K panel, tile, ...].
        if matrix == "A" and not transposed:

            def forward(i, k):
                return [k // kd, i, k % kd]

        elif matrix == "A" and self.tf32:
            # Stored as A is, K fastest, so one block read gives the DPAS
            # register: tf32 takes one K per lane, not a run of M.
            def forward(k, i):
                return [k // kd, i, k % kd]

        elif matrix == "A":

            def forward(k, i):
                return [k // kd, i // m_dim, k % kd, i % m_dim]

        elif not transposed:

            def forward(k, n):
                return [k // kd, n // n_dim, k % kd, n % n_dim]

        else:

            def forward(n, k):
                return [k // kd, n // n_dim, n % n_dim, k % kd]

        return T.Layout(buf.shape, lambda *idx: [*idx[:-2], *forward(idx[-2], idx[-1])])

    def ldmatrix_a(self, A_local_buf: Buffer, A_shared, ki: PrimExpr, block_io: bool = True, base_offset: PrimExpr = 0):
        """Fill this K step's A staging array (see the module docstring).

        With ``block_io`` a global operand that qualifies uses 2D block loads,
        with no alignment check: the caller checks block_io_checks once. The
        tiles go ``base_offset`` elements into the array (the second half of
        a software-pipelined GEMM's double-size array).
        """
        warp_rows, stage_a, m_dim, a_pack = self.warp_rows, self.stage_size_a, self.M_DIM, self.a_pack
        packed, stage_dtype, tf32 = self.packed, self.stage_a_dtype, self.tf32
        warp_row_tiles, micro_k = self.warp_row_tiles, self.micro_size_k
        transposed = self.a_transposed
        region = self._legalize_to_buffer_region(A_shared)
        row_dim = self._row_dim(region)
        base0, base1 = region.region[row_dim].min, region.region[-1].min
        thread_binding = self.get_thread_binding()

        def element(row, col):
            if transposed:
                return self._tile_element(region, col, row, self.zero_fill_rows_a, self.zero_fill_cols_a)
            return self._tile_element(region, row, col, self.zero_fill_rows_a, self.zero_fill_cols_a)

        mode = self._block_io_mode(region, transposed, "A") if block_io else None
        if mode is not None:
            esize, width, height, pitch, base = self._block_io_surface(region)
        if mode == "plain":
            # Rows per load: lane l gets row r of the group at dst[r * a_pack].
            # tf32 rows are 8 values: a load gives lane l rows 2j + l // 8,
            # the DPAS register of each 8-row tile in turn.
            rows_per_load = self._largest_divisor(warp_row_tiles, (32, 16, 8))
            loads = warp_row_tiles // rows_per_load
            # (int4: 64 K are 32 bytes, as int8's 32; fp4: 32 K, 16 bytes,
            # one per lane.)
            row_width = micro_k if self.tf32 else 32 if self.int4 else 16 if self.fp4 else 16 * a_pack
            dst_per_load = rows_per_load * stage_a // m_dim
            load = f"tl::block_load_2d<{esize}, {row_width}, {rows_per_load}, 1>"
        elif mode == "transpose" and tf32:
            # One 8 x 8 tile per load, already in the DPAS layout.
            tiles_per_load, loads = 1, warp_rows
            load = "tl::block_load_2d_tf32_a_t"
        elif mode == "transpose":
            # A^T is K x M: lane l reads row k = l, 8 M values per tile, i.e.
            # 4 words; two tiles (8 words) per load when they pair up.
            tiles_per_load = self._largest_divisor(warp_rows, (2, 1))
            loads = warp_rows // tiles_per_load
            load = f"tl::block_load_2d_transpose<{4 * tiles_per_load}, 16>"

        @T.macro
        def _scalar_a(A_local_buf, thread_binding, ki):
            lane, warp_m, _ = self.extract_thread_binding(thread_binding)
            for i in T.unroll(warp_rows):
                for m in T.unroll(stage_a):
                    row = warp_m * warp_row_tiles + i * m_dim + m
                    col = ki * micro_k + lane * a_pack
                    if tf32:
                        # Lane l holds row 2m + l // 8, at K l % 8.
                        row = warp_m * warp_row_tiles + i * m_dim + 2 * m + lane // micro_k
                        col = ki * micro_k + lane % micro_k
                    if packed:
                        A_local_buf[base_offset + i * stage_a + m] = self._pack_bytes(
                            [element(row, col + t) for t in range(a_pack)], stage_dtype, self.value_bits
                        )
                    else:
                        A_local_buf[base_offset + i * stage_a + m] = element(row, col)

        @T.macro
        def _block_a(A_local_buf, thread_binding, ki):
            _, warp_m, _ = self.extract_thread_binding(thread_binding)
            for c in T.unroll(loads):
                T.call_extern(
                    "handle",
                    load,
                    A_local_buf.data,
                    base_offset + c * dst_per_load,
                    base,
                    width,
                    height,
                    pitch,
                    self._col_bytes(region, base1 + ki * micro_k),
                    base0 + warp_m * warp_row_tiles + c * rows_per_load,
                )

        @T.macro
        def _transposed_a(A_local_buf, thread_binding, ki):
            _, warp_m, _ = self.extract_thread_binding(thread_binding)
            for c in T.unroll(loads):
                T.call_extern(
                    "handle",
                    load,
                    A_local_buf.data,
                    base_offset + c * tiles_per_load * stage_a,
                    base,
                    width,
                    height,
                    pitch,
                    (base1 + warp_m * warp_row_tiles + c * tiles_per_load * m_dim) // (1 if tf32 else 2),
                    base0 + ki * micro_k,
                )

        # Lane l of A^T reads its row: 8 values of 16 bits. A tf32 8 x 8 tile
        # is 64 words, lane l getting words l + 16 j: row 2j + l // 8.
        if transposed and not tf32:
            slm_a = f"tl::slm_lane_read<{2 * m_dim}>"
        else:
            slm_a = f"tl::slm_block_read<{'uint32_t' if tf32 else 'uint8_t' if self.fp4 else 'uint16_t'}, {stage_a}>"

        @T.macro
        def _slm_a(A_local_buf, thread_binding, ki):
            _, warp_m, _ = self.extract_thread_binding(thread_binding)
            for i in T.unroll(warp_rows):
                tile = element(warp_m * warp_row_tiles + i * m_dim, ki * micro_k)
                T.call_extern("handle", slm_a, A_local_buf.data, base_offset + i * stage_a, T.access_ptr(tile, "r", extent=m_dim * micro_k))

        if self.slm_block_a:
            return _slm_a(A_local_buf, thread_binding, ki)
        if mode == "plain":
            return _block_a(A_local_buf, thread_binding, ki)
        if mode == "transpose":
            return _transposed_a(A_local_buf, thread_binding, ki)
        return _scalar_a(A_local_buf, thread_binding, ki)

    def _plain_b_tiles_per_load(self, esize: int, n_tiles: int) -> int:
        """B tiles one block load covers: up to 64 bytes of row, 4 tiles of
        8-bit, 2 of 16-bit or 1 of 32-bit."""
        return self._largest_divisor(n_tiles, {1: (4, 2, 1), 2: (2, 1)}.get(esize, (1,)))

    def block_io_checks(self, A_region, B_region) -> list:
        """The runtime checks the operands ldmatrix_a/b read with 2D block
        loads need (pass None for a register operand).

        Block loads need a 64-byte aligned base, which only the running
        kernel can check (tl::block_io_aligned): the surface cannot be
        widened to absorb a skew, since rows are contiguous and the width
        must not exceed the pitch. A surface of symbolic size also has its
        sizes checked (tl::block_io_ok).
        """
        checks = []
        for which, obj, transposed in (("A", A_region, self.a_transposed), ("B", B_region, self.b_transposed)):
            if obj is None:
                continue
            region = self._legalize_to_buffer_region(obj)
            if self._block_io_mode(region, transposed, which) is None:
                continue
            _, width, height, pitch, base = self._block_io_surface(region)
            if all(isinstance(v, int) for v in (width, height, pitch)):
                checks.append(tirx.call_pure_extern("bool", "tl::block_io_aligned", base))
            else:
                checks.append(tirx.call_pure_extern("bool", "tl::block_io_ok", base, width, height, pitch))
        return checks

    # Registers (64-byte GRFs) for the accumulator and a staged B slab, of
    # the 256 a thread has with the large register file.
    STAGE_ALL_B_GRF_BUDGET = 128

    def b_group_tiles(self, B_region, block_io: bool = True) -> int:
        """How many B tiles to stage per group for ldmatrix_b / dpas.

        Measured on BMG (fp16 4096^3 GEMMs, the attention example, int8):
        - transposed loads (one tile each): one load per group, widened
          until the group feeds at least two DPAS. With one A tile per
          sub-group, staging every tile first keeps too much live (attention
          Q K^T, 8 rows per sub-group: 17.6 vs 26.7 TFLOPS), and one DPAS
          per load leaves the load latency exposed;
        - 16-bit VNNI loads: every tile of the K step when the slab and the
          accumulator fit in STAGE_ALL_B_GRF_BUDGET (attention P V with 8
          rows per sub-group: 37.7 vs 30 TFLOPS), otherwise one load per
          group (16 rows per sub-group: a 64-register slab beside a
          128-register accumulator spills);
        - 8-bit VNNI loads: one tile per group, which also makes each load
          one tile wide (int8 A x B: 167 vs 159 TOPS).
        Per-element loads stage every tile.
        """
        region = self._legalize_to_buffer_region(B_region)
        mode = self._block_io_mode(region, self.b_transposed, "B") if block_io else None
        if mode == "transpose":
            group = 1
            while self.warp_rows * group < 2 and self.warp_cols % (2 * group) == 0:
                group *= 2
            return group
        if mode == "plain":
            esize = region.buffer.dtype.bytes
            if esize == 1:
                return 1
            grf_bytes = 64
            accum_bytes = tvm.DataType(self.accum_dtype).bits // 8
            accum_grf = self.warp_rows * self.warp_cols * self.M_DIM * self.SUB_GROUP_SIZE * accum_bytes // grf_bytes
            slab_grf = self.warp_cols * self.micro_size_k * self.SUB_GROUP_SIZE * esize // grf_bytes
            if accum_grf + slab_grf > self.STAGE_ALL_B_GRF_BUDGET:
                return self._plain_b_tiles_per_load(esize, self.warp_cols)
        return self.warp_cols

    def ldmatrix_b(
        self,
        B_local_buf: Buffer,
        B_shared,
        ki: PrimExpr,
        j_start: int = 0,
        n_tiles: int | None = None,
        block_io: bool = True,
        slot: PrimExpr = 0,
    ):
        """Fill this K step's B staging array (see the module docstring).

        Stages B tiles ``j_start .. j_start + n_tiles`` of the sub-group (all
        by default) from tile slot ``slot`` of the array on. ``block_io`` as
        in ldmatrix_a.
        """
        warp_cols = self.warp_cols if n_tiles is None else n_tiles
        stage_b, packed, stage_dtype = self.stage_size_b, self.packed, self.stage_b_dtype
        per_word = self.local_size_b // stage_b
        warp_col_tiles, n_dim, micro_k = self.warp_col_tiles, self.N_DIM, self.micro_size_k
        transposed = self.b_transposed
        region = self._legalize_to_buffer_region(B_shared)
        row_dim = self._row_dim(region)
        base0, base1 = region.region[row_dim].min, region.region[-1].min
        thread_binding = self.get_thread_binding()

        def element(row, col):
            if transposed:
                return self._tile_element(region, col, row, self.zero_fill_rows_b, self.zero_fill_cols_b)
            return self._tile_element(region, row, col, self.zero_fill_rows_b, self.zero_fill_cols_b)

        mode = self._block_io_mode(region, transposed, "B") if block_io else None
        if mode is not None:
            esize, width, height, pitch, base = self._block_io_surface(region)
        if mode == "plain":
            # Up to 64 bytes of row per load: 2 tiles of 16-bit, 4 of 8-bit.
            # tf32 B needs no VNNI packing: lane l gets column l as is.
            tiles_per_load = self._plain_b_tiles_per_load(esize, warp_cols)
            loads = warp_cols // tiles_per_load
            kind = "block_load_2d" if self.tf32 else "block_load_2d_vnni"
            load = f"tl::{kind}<{esize}, {n_dim}, {micro_k}, {tiles_per_load}>"
        elif mode == "transpose":
            # B^T is N x K: lane l reads row n = l, all K of one DPAS step as
            # 8 words (the VNNI form), one tile per load.
            words_per_k = 8 if self.value_bits == 4 else 4 // esize
            # Lane l gets the micro_k values of row l: 8 words (4 for fp4).
            b_bits = self.value_bits if packed else tvm.DataType(self.b_dtype).bits
            load = f"tl::block_load_2d_transpose<{micro_k * b_bits // 32}, 16>"

        @T.macro
        def _scalar_b(B_local_buf, thread_binding, ki):
            lane, _, warp_n = self.extract_thread_binding(thread_binding)
            for j in T.unroll(warp_cols):
                for q in T.unroll(stage_b):
                    row = ki * micro_k + q * per_word
                    col = warp_n * warp_col_tiles + (j_start + j) * n_dim + lane
                    if packed:
                        B_local_buf[(slot + j) * stage_b + q] = self._pack_bytes(
                            [element(row + t, col) for t in range(per_word)], stage_dtype, self.value_bits
                        )
                    else:
                        B_local_buf[(slot + j) * stage_b + q] = element(row, col)

        @T.macro
        def _block_b(B_local_buf, thread_binding, ki):
            _, _, warp_n = self.extract_thread_binding(thread_binding)
            for c in T.unroll(loads):
                T.call_extern(
                    "handle",
                    load,
                    B_local_buf.data,
                    (slot + c * tiles_per_load) * stage_b,
                    base,
                    width,
                    height,
                    pitch,
                    base1 + warp_n * warp_col_tiles + (j_start + c * tiles_per_load) * n_dim,
                    base0 + ki * micro_k,
                )

        @T.macro
        def _transposed_b(B_local_buf, thread_binding, ki):
            _, _, warp_n = self.extract_thread_binding(thread_binding)
            for j in T.unroll(warp_cols):
                T.call_extern(
                    "handle",
                    load,
                    B_local_buf.data,
                    (slot + j) * stage_b,
                    base,
                    width,
                    height,
                    pitch,
                    (base1 + ki * micro_k) // words_per_k,
                    base0 + warp_n * warp_col_tiles + (j_start + j) * n_dim,
                )

        # One B tile per lane: micro_k values, 32 bytes for every input type.
        b_bits = self.value_bits if self.packed else tvm.DataType(self.b_dtype).bits
        b_esize = b_bits // 8
        if transposed:
            slm_b = f"tl::slm_lane_read<{micro_k * b_bits // 8}>"
        elif self.tf32:
            slm_b = f"tl::slm_block_read<uint32_t, {micro_k}>"
        else:
            slm_b = f"tl::slm_block_read_vnni<{b_esize}, {micro_k}>"

        @T.macro
        def _slm_b(B_local_buf, thread_binding, ki):
            _, _, warp_n = self.extract_thread_binding(thread_binding)
            for j in T.unroll(warp_cols):
                tile = element(ki * micro_k, warp_n * warp_col_tiles + (j_start + j) * n_dim)
                T.call_extern("handle", slm_b, B_local_buf.data, (slot + j) * stage_b, T.access_ptr(tile, "r", extent=micro_k * n_dim))

        if self.slm_block_b:
            return _slm_b(B_local_buf, thread_binding, ki)
        if mode == "plain":
            return _block_b(B_local_buf, thread_binding, ki)
        if mode == "transpose":
            return _transposed_b(B_local_buf, thread_binding, ki)
        return _scalar_b(B_local_buf, thread_binding, ki)

    def prefetch(self, A_region, B_region, distance: dict[str, int], loop_var: Var | None):
        """Prefetch the A and B tiles that iteration ``loop_var +
        distance[operand]`` of the enclosing loop will read ("A" and "B";
        0 skips that operand).

        Only operands read with 2D block loads whose region depends on
        ``loop_var`` are prefetched: in a tiled GEMM that is the next K tile
        of A and B, in attention the next K and V tiles but not Q. The
        sub-groups that share an operand tile (those in the same warp row for
        A, the same warp column for B; all of them for B under FullRow) each
        prefetch a slice of it. Without an enclosing loop nothing is
        prefetched.
        """
        if loop_var is None:
            return
        calls = []
        for which, obj, transposed in (("A", A_region, self.a_transposed), ("B", B_region, self.b_transposed)):
            if distance[which] <= 0:
                continue
            shift = {loop_var: loop_var + distance[which]}
            region = self._legalize_to_buffer_region(obj)
            if self._block_io_mode(region, transposed, which) is None:
                continue
            mins = [r.min for r in region.region]
            next_mins = [tirx.stmt_functor.substitute(m, shift) for m in mins]
            if all(tvm.ir.structural_equal(a, b) for a, b in zip(mins, next_mins)):
                continue  # loop-invariant: already in cache after this iteration
            nxt = BufferRegion(region.buffer, [Range.from_min_extent(m, r.extent) for m, r in zip(next_mins, region.region)])
            esize, width, height, pitch, base = self._block_io_surface(nxt)
            # The sub-group's tile in memory (rows x cols of the stored
            # tensor), and whether K runs along its rows or its columns.
            tile = self.warp_row_tiles if which == "A" else self.warp_col_tiles
            k_on_cols = (which == "A") != transposed
            rows, cols = (tile, self.chunk) if k_on_cols else (self.chunk, tile)
            # An int4 surface is in bytes (K runs along its columns).
            cols = self._col_bytes(nxt, cols)
            # One prefetch covers up to 32 rows x 64 bytes: 16-bit 16 x 2
            # blocks, 8-bit 32 x 2, 32-bit one block of 16; one block when
            # the width needs it.
            w_elems = {1: 32, 2: 16, 4: 16}[esize]
            if cols % w_elems != 0:
                continue
            count = 2 if esize < 4 and cols % (2 * w_elems) == 0 else 1
            # Split the tile's rows among the sub-groups sharing it (as many
            # as divide the rows evenly; the rest repeat a slice).
            # (Copies of a replicated C repeat their block's slices.)
            sharers = self.tile_col_warps if which == "A" else self.tile_row_warps
            split = self._largest_divisor(sharers, tuple(d for d in range(sharers, 0, -1) if rows % d == 0))
            rows_each = rows // split
            h = self._largest_divisor(rows_each, (32, 16, 8, 4, 2, 1))
            calls.append(
                (
                    which,
                    base,
                    esize,
                    width,
                    height,
                    pitch,
                    next_mins[self._row_dim(nxt)],
                    self._col_bytes(nxt, next_mins[-1]),
                    k_on_cols,
                    split,
                    rows_each,
                    rows_each // h,
                    cols // (w_elems * count),
                    h,
                    w_elems,
                    count,
                )
            )
        thread_binding = self.get_thread_binding()
        warp_row_tiles, warp_col_tiles = self.warp_row_tiles, self.warp_col_tiles

        # One macro per operand, with the base pointer captured by the
        # closure: a macro loop variable bound to a Buffer would rename it.
        def make(which, base, esize, width, height, pitch, base0, base1, k_on_cols, split, rows_each, n_r, n_c, h, w_elems, count):
            # A surface of symbolic size is checked by the prefetch itself.
            sized = "" if all(isinstance(v, int) for v in (width, height, pitch)) else "_sized"
            fn = f"tl::block_prefetch_2d{sized}<{esize}, {w_elems}, {h}, {count}>"
            tile_cols = w_elems * count

            @T.macro
            def _prefetch(thread_binding):
                _, warp_m, warp_n = self.extract_thread_binding(thread_binding)
                tile_start = warp_m * warp_row_tiles if which == "A" else warp_n * warp_col_tiles
                slice_start = ((warp_n if which == "A" else warp_m) % split) * rows_each
                # No alignment branch: tl::block_prefetch_2d aligns the base
                # itself, and a branch here costs ~5% of fp16 throughput.
                for r in T.unroll(n_r):
                    for c in T.unroll(n_c):
                        if k_on_cols:
                            x = base1 + c * tile_cols
                            y = base0 + tile_start + slice_start + r * h
                        else:
                            x = base1 + tile_start + c * tile_cols
                            y = base0 + slice_start + r * h
                        T.call_extern("handle", fn, base, width, height, pitch, x, y)

            return _prefetch

        for call in calls:
            make(*call)(thread_binding)

    # DPAS ---------------------------------------------------------------

    def dpas(
        self,
        A_buf: Buffer,
        B_buf: Buffer,
        C_local_buf: Buffer,
        ki: PrimExpr = 0,
        j_start: int = 0,
        n_tiles: int | None = None,
        b_slot: PrimExpr = 0,
        a_offset_base: PrimExpr = 0,
        scales: tuple[Buffer, Buffer] | None = None,
    ):
        """C tile (i, j) += A tile i * B tile j for the sub-group's tiles.

        A and B are either the per-K-step arrays filled by ldmatrix_a/b or
        whole-K fragments (see the module docstring); ``ki`` selects the K
        tile of a fragment. Only B tiles ``j_start .. j_start + n_tiles`` (all
        by default) are used; a staged B holds just those, from tile slot
        ``b_slot`` on (the ``slot`` given to ldmatrix_b), and a staged A from
        element ``a_offset_base`` on (ldmatrix_a's ``base_offset``).

        ``scales`` (fp8 / fp4 only), the local arrays SA (each tile row's A
        scale, warp_rows * 8) and SB (each lane's B scale per tile column),
        scales each tile's products: C += SA[row] * SB[col] * (A * B).
        """
        warp_rows, warp_cols, k_tiles = self.warp_rows, self.warp_cols, self.k_tiles
        group = warp_cols if n_tiles is None else n_tiles
        la, lb, lc = self.local_size_a, self.local_size_b, self.local_size_out
        if self.converted:
            return self._dpas_fp8(A_buf, B_buf, C_local_buf, j_start, group, b_slot, a_offset_base, scales)
        assert scales is None, "block scales need fp8 / fp4 operands"
        sa, sb = self.stage_size_a, self.stage_size_b
        a_is_fragment, b_is_fragment = is_fragment(A_buf), is_fragment(B_buf)
        intrin = self.intrin

        def a_offset(i):
            return (i * k_tiles + ki) * la if a_is_fragment else a_offset_base + i * sa

        def b_offset(j):
            return ((j_start + j) * k_tiles + ki) * lb if b_is_fragment else (b_slot + j) * sb

        @T.macro
        def _dpas(A_buf, B_buf, C_local_buf):
            for i in T.unroll(warp_rows):
                for j in T.unroll(group):
                    # Base pointers plus offsets: layout lowering would remap
                    # an offset folded into a pointer to a fragment.
                    T.call_extern(
                        "handle",
                        intrin,
                        C_local_buf.data,
                        (i * warp_cols + j_start + j) * lc,
                        A_buf.data,
                        a_offset(i),
                        B_buf.data,
                        b_offset(j),
                    )

        return _dpas(A_buf, B_buf, C_local_buf)

    def _times256_arg(self) -> str:
        return "" if self.fp8_times256 else ", false"

    def fp8_to_half_a(self, A_local: Buffer, a_base: PrimExpr, A_half: Buffer, half_base: PrimExpr):
        """Convert the staged fp8 A tiles (ldmatrix_a at ``a_base``) to fp16
        DPAS operands in ``A_half`` from ``half_base`` on."""
        warp_rows, sa, ha = self.warp_rows, self.stage_size_a, self.half_size_a
        fn = "tl::fp4_a_to_half" if self.fp4 else f"tl::fp8_a_to_half<{self.fp8_e4m3}{self._times256_arg()}>"

        @T.macro
        def _convert(A_local, A_half):
            for i in T.unroll(warp_rows):
                T.call_extern("handle", fn, A_half.data, half_base + i * ha, A_local.data, a_base + i * sa)

        return _convert(A_local, A_half)

    def fp8_to_half_b(self, B_local: Buffer, slot: PrimExpr, n_tiles: int, B_half: Buffer):
        """Convert staged fp8 B tiles ``slot .. slot + n_tiles`` to fp16 DPAS
        operands in the same tile slots of ``B_half``."""
        sb, hb = self.stage_size_b, self.half_size_b
        fn = "tl::fp4_b_to_half" if self.fp4 else f"tl::fp8_b_to_half<{self.fp8_e4m3}{self._times256_arg()}>"

        @T.macro
        def _convert(B_local, B_half):
            for j in T.unroll(n_tiles):
                T.call_extern("handle", fn, B_half.data, (slot + j) * hb, B_local.data, (slot + j) * sb)

        return _convert(B_local, B_half)

    def _dpas_fp8(self, A_half, B_half, C_local_buf, j_start, group, b_slot, a_offset_base, scales=None):
        """dpas for fp8: two fp16 DPAS per tile pair on the converted
        operands (fp8_to_half_a / fp8_to_half_b); ``a_offset_base`` is in
        ``A_half`` elements."""
        warp_rows, warp_cols, lc = self.warp_rows, self.warp_cols, self.local_size_out
        ha, hb = self.half_size_a, self.half_size_b

        if scales is not None:
            SA, SB = scales

            @T.macro
            def _scaled(A_half, B_half, C_local_buf):
                for i in T.unroll(warp_rows):
                    for j in T.unroll(group):
                        T.call_extern(
                            "handle",
                            "tl::dpas_m8n16k32_converted_scaled",
                            C_local_buf.data,
                            (i * warp_cols + j_start + j) * lc,
                            A_half.data,
                            a_offset_base + i * ha,
                            ha // 2,
                            B_half.data,
                            (b_slot + j) * hb,
                            hb // 2,
                            SA.data,
                            i * self.M_DIM,
                            SB[j_start + j],
                        )

            return _scaled(A_half, B_half, C_local_buf)

        @T.macro
        def _dpas(A_half, B_half, C_local_buf):
            for s in T.unroll(2):
                for i in T.unroll(warp_rows):
                    for j in T.unroll(group):
                        T.call_extern(
                            "handle",
                            "tl::dpas_m8n16k16",
                            C_local_buf.data,
                            (i * warp_cols + j_start + j) * lc,
                            A_half.data,
                            a_offset_base + i * ha + s * (ha // 2),
                            B_half.data,
                            (b_slot + j) * hb + s * (hb // 2),
                        )

        return _dpas(A_half, B_half, C_local_buf)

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
        tile_row_warps, tile_col_warps = self.tile_row_warps, self.tile_col_warps
        row_replicas, col_replicas = self.row_replicas, self.col_replicas

        # The sub-group w = wm + block_row_warps * wn holding a row block of
        # A: wm is the block or one of its copies (rep % row_replicas), wn
        # any (rep // row_replicas).
        def a_warp(i, rep):
            wm = i // self.warp_row_tiles + tile_row_warps * (rep % row_replicas)
            return (rep // row_replicas) * block_row_warps + wm

        if matrix == "A" and self.tf32:
            warp_row_tiles = self.warp_row_tiles
            replicate = self.block_col_warps * row_replicas

            # Lane (i % 2) * 8 + k % 8 holds row i of the tile as value i // 2.
            def forward_thread(i, k, rep):
                return a_warp(i, rep) * sg + (i % 2) * k_dim + k % k_dim

            def forward_index(i, k):
                return (((i % warp_row_tiles) // m_dim) * k_tiles + k // k_dim) * la + (i % m_dim) // 2

        elif matrix == "A":
            warp_row_tiles = self.warp_row_tiles
            replicate = self.block_col_warps * row_replicas

            def forward_thread(i, k, rep):
                return a_warp(i, rep) * sg + (k % k_dim) // a_pack

            def forward_index(i, k):
                return (((i % warp_row_tiles) // m_dim) * k_tiles + k // k_dim) * la + (i % m_dim) * a_pack + k % a_pack

        else:
            warp_col_tiles = self.warp_col_tiles
            replicate = self.block_row_warps * col_replicas

            # Sub-groups holding a column block of B: wn is the block or one
            # of its copies (rep // block_row_warps), wm any.
            def forward_thread(k, j, rep):
                wn = j // warp_col_tiles + tile_col_warps * (rep // block_row_warps)
                return (wn * block_row_warps + rep % block_row_warps) * sg + j % n_dim

            def forward_index(k, j):
                return (((j % warp_col_tiles) // n_dim) * k_tiles + k // k_dim) * k_dim + k % k_dim

        if replicate == 1:
            thread_fn = lambda a, b: forward_thread(a, b, 0)  # noqa: E731
        else:
            thread_fn = forward_thread
        return T.Fragment(local_buf.shape, forward_thread_fn=thread_fn, replicate=replicate, forward_index_fn=forward_index)

    def make_dpas_store_layout(self, local_buf: Buffer) -> T.Fragment:
        """Fragment layout of the block's C accumulator, replicated over the
        copies of each block (see __init__)."""
        assert is_fragment(local_buf), "C must be a fragment"
        m_dim, n_dim, sg = self.M_DIM, self.N_DIM, self.SUB_GROUP_SIZE
        warp_row_tiles, warp_col_tiles = self.warp_row_tiles, self.warp_col_tiles
        warp_cols, block_row_warps, lc = self.warp_cols, self.block_row_warps, self.local_size_out
        tile_row_warps, tile_col_warps, row_replicas = self.tile_row_warps, self.tile_col_warps, self.row_replicas
        replicate = row_replicas * self.col_replicas

        def forward_thread(i, j, rep=0):
            warp_m = i // warp_row_tiles + tile_row_warps * (rep % row_replicas)
            warp_n = j // warp_col_tiles + tile_col_warps * (rep // row_replicas)
            return (warp_n * block_row_warps + warp_m) * sg + j % n_dim

        def forward_index(i, j):
            tile_i = (i % warp_row_tiles) // m_dim
            tile_j = (j % warp_col_tiles) // n_dim
            return (tile_i * warp_cols + tile_j) * lc + i % m_dim

        if replicate == 1:
            return T.Fragment(local_buf.shape, forward_thread_fn=lambda i, j: forward_thread(i, j), forward_index_fn=forward_index)
        return T.Fragment(local_buf.shape, forward_thread_fn=forward_thread, replicate=replicate, forward_index_fn=forward_index)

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
