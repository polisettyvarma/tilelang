// 2D block I/O for TileLang's Intel XPU backend (SPV_INTEL_2d_block_io).
//
// A 2D block load reads a W x H tile (C tiles side by side) of a row-major
// matrix in global memory into the registers of one 16-lane sub-group. All
// lanes must reach the call together. For lane l, a plain load gives
//   dst[c * H + r] = M[y + r][x + c * W + l]          (W = 16 elements),
// and for 8-bit elements with W = 32 each lane gets two consecutive bytes per
// row. The "transform" form returns the VNNI layout DPAS wants for B: lane l
// holds column x + c * 16 + l, with 32 / (8 * ESIZE) consecutive rows packed
// per 32-bit word.
//
// The "transpose" form reads 32-bit elements only: with H = 16, lane l gets
// row y + l of the block, dst[j] = M[y + l][x + j] for j < W <= 8, with x in
// 32-bit units. Read as words, a row-major K x M fp16 A^T or N x K B^T then
// lands in exactly the DPAS operand layout (two 16-bit K or M values, or
// four int8 K values, per word).
//
// Hardware limits (checked by the caller, except for prefetches): the base
// address must be 64-byte aligned, width and pitch at least 64 bytes, pitch a
// multiple of 16 bytes. Out-of-bounds elements read as zero.
#pragma once

#include "common.h"

extern SYCL_EXTERNAL __attribute__((convergent)) void
__spirv_Subgroup2DBlockLoadINTEL(int element_size, int block_width,
                                 int block_height, int block_count,
                                 const void *src_base, int memory_width,
                                 int memory_height, int memory_pitch,
                                 int2 coordinate, void *dst) noexcept;

extern SYCL_EXTERNAL __attribute__((convergent)) void
__spirv_Subgroup2DBlockLoadTransformINTEL(int element_size, int block_width,
                                          int block_height, int block_count,
                                          const void *src_base,
                                          int memory_width, int memory_height,
                                          int memory_pitch, int2 coordinate,
                                          void *dst) noexcept;

extern SYCL_EXTERNAL __attribute__((convergent)) void
__spirv_Subgroup2DBlockLoadTransposeINTEL(int element_size, int block_width,
                                          int block_height, int block_count,
                                          const void *src_base,
                                          int memory_width, int memory_height,
                                          int memory_pitch, int2 coordinate,
                                          void *dst) noexcept;

extern SYCL_EXTERNAL __attribute__((convergent)) void
__spirv_Subgroup2DBlockPrefetchINTEL(int element_size, int block_width,
                                     int block_height, int block_count,
                                     const void *src_base, int memory_width,
                                     int memory_height, int memory_pitch,
                                     int2 coordinate) noexcept;

namespace tl {

// Whether `p` meets the 64-byte base alignment of 2D block I/O.
TL_DEVICE bool block_io_aligned(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 63) == 0;
}

// Whether 2D block I/O can address a surface of symbolic size: rows of at
// least 64 bytes and a multiple of 16, a pitch that is a multiple of 16, and
// sizes below 2^24.
TL_DEVICE bool block_io_sizes_ok(int width_bytes, int height, int pitch_bytes) {
  constexpr int kLimit = 1 << 24;
  return width_bytes >= 64 && width_bytes % 16 == 0 &&
         width_bytes <= pitch_bytes && pitch_bytes % 16 == 0 &&
         pitch_bytes < kLimit && height > 0 && height < kLimit;
}

// block_io_sizes_ok, and an aligned base.
TL_DEVICE bool block_io_ok(const void *p, int width_bytes, int height,
                           int pitch_bytes) {
  return block_io_aligned(p) &&
         block_io_sizes_ok(width_bytes, height, pitch_bytes);
}

// Load into dst[dst_offset ...]. width_bytes / pitch_bytes describe the whole
// matrix; x is in elements, y in rows.
template <int ESIZE, int W, int H, int C, typename T>
TL_DEVICE void block_load_2d(T *dst, int dst_offset, const void *base,
                             int width_bytes, int height, int pitch_bytes,
                             int x, int y) {
  __spirv_Subgroup2DBlockLoadINTEL(ESIZE, W, H, C, base, width_bytes, height,
                                   pitch_bytes, int2{x, y}, dst + dst_offset);
}

template <int ESIZE, int W, int H, int C, typename T>
TL_DEVICE void block_load_2d_vnni(T *dst, int dst_offset, const void *base,
                                  int width_bytes, int height, int pitch_bytes,
                                  int x, int y) {
  __spirv_Subgroup2DBlockLoadTransformINTEL(ESIZE, W, H, C, base, width_bytes,
                                            height, pitch_bytes, int2{x, y},
                                            dst + dst_offset);
}

// Transposed load of W 32-bit words from each of H = 16 rows; x is in words.
template <int W, int H, typename T>
TL_DEVICE void block_load_2d_transpose(T *dst, int dst_offset, const void *base,
                                       int width_bytes, int height,
                                       int pitch_bytes, int x, int y) {
  static_assert(W >= 1 && W <= 8 && H == 16,
                "transposed 2D block loads read 1-8 words from 16 rows");
  __spirv_Subgroup2DBlockLoadTransposeINTEL(4, W, H, 1, base, width_bytes,
                                            height, pitch_bytes, int2{x, y},
                                            dst + dst_offset);
}

// A tfloat32 A operand (tl::dpas_m8n16k8) from a row-major K x M A^T: one
// 8 x 8 tile, K rows y .. y + 7, M columns x .. x + 7 (x in elements). A
// transposed load of 8 words from 8 rows gives lane l < 8 row y + l at the
// even M columns and lane l + 8 the same row at the odd ones (measured on
// BMG), which is the DPAS layout a[j] = A[2j + l / 8][l % 8].
template <typename T>
TL_DEVICE void block_load_2d_tf32_a_t(T *dst, int dst_offset, const void *base,
                                      int width_bytes, int height,
                                      int pitch_bytes, int x, int y) {
  static_assert(sizeof(T) == 4, "tf32 operands are 32-bit");
  __spirv_Subgroup2DBlockLoadTransposeINTEL(4, 8, 8, 1, base, width_bytes,
                                            height, pitch_bytes, int2{x, y},
                                            dst + dst_offset);
}

// Prefetch a W x H (x C) tile into the cache; no registers are written.
// Prefetching is only a hint, so rather than branch on alignment the base is
// rounded down to 64 bytes: still in the first row's cache line, so mapped,
// and the region still ends inside the matrix. A misaligned matrix just gets
// its tile prefetched shifted by less than one cache line.
template <int ESIZE, int W, int H, int C>
TL_DEVICE void block_prefetch_2d(const void *base, int width_bytes, int height,
                                 int pitch_bytes, int x, int y) {
  const void *aligned = reinterpret_cast<const void *>(
      reinterpret_cast<uintptr_t>(base) & ~static_cast<uintptr_t>(63));
  __spirv_Subgroup2DBlockPrefetchINTEL(ESIZE, W, H, C, aligned, width_bytes,
                                       height, pitch_bytes, int2{x, y});
}

// block_prefetch_2d of a surface of symbolic size. Sizes block I/O cannot
// address prefetch the first 64 bytes instead (one row, already in the
// matrix), so the prefetch needs no branch on the sizes and stays outside
// the GEMM's check, as a static surface's does.
template <int ESIZE, int W, int H, int C>
TL_DEVICE void block_prefetch_2d_sized(const void *base, int width_bytes,
                                       int height, int pitch_bytes, int x,
                                       int y) {
  const bool ok = block_io_sizes_ok(width_bytes, height, pitch_bytes);
  block_prefetch_2d<ESIZE, W, H, C>(base, ok ? width_bytes : 64,
                                    ok ? height : 1, ok ? pitch_bytes : 64,
                                    ok ? x : 0, ok ? y : 0);
}

// Reads of DPAS operand tiles from shared local memory (SLM), one message
// each. Every lane of the sub-group must reach the call with the same src,
// a 16-byte aligned pointer into SLM; dst + dst_offset is the lane's
// registers.

namespace detail {
template <typename W>
TL_DEVICE const __attribute__((opencl_local)) W *slm_ptr(const void *src) {
  return sycl::address_space_cast<sycl::access::address_space::local_space,
                                  sycl::access::decorated::yes>(
             static_cast<const W *>(src))
      .get_decorated();
}
} // namespace detail

// Sub-group block read: lane l gets word i = src[l + 16 * i], for N words of
// type W (uint8_t, uint16_t or uint32_t; N <= 8 for 8- and 16-bit words).
template <typename W, int N, typename T>
TL_DEVICE void slm_block_read(T *dst, int dst_offset, const void *src) {
  using V = W __attribute__((ext_vector_type(N)));
  const V v = __spirv_SubgroupBlockReadINTEL<V>(detail::slm_ptr<W>(src));
  __builtin_memcpy(dst + dst_offset, &v, sizeof(v));
}

// Lane l reads its own BYTES contiguous bytes, src + l * BYTES.
template <int BYTES, typename T>
TL_DEVICE void slm_lane_read(T *dst, int dst_offset, const void *src) {
  static_assert(BYTES % 16 == 0, "lane reads move whole 16-byte vectors");
  using V = uint32_t __attribute__((ext_vector_type(BYTES / 4)));
  const auto *p = detail::slm_ptr<V>(
      static_cast<const char *>(src) +
      static_cast<int>(sub_group().get_local_linear_id()) * BYTES);
  const V v = *p;
  __builtin_memcpy(dst + dst_offset, &v, sizeof(v));
}

// A K x 16 tile of B stored K-major (row k at src + 16 * k elements of ESIZE
// bytes) into the DPAS VNNI form: lane l gets column l, 4 / ESIZE
// consecutive rows per 32-bit word, the lowest row in the low bits.
template <int ESIZE, int K, typename T>
TL_DEVICE void slm_block_read_vnni(T *dst, int dst_offset, const void *src) {
  static_assert((ESIZE == 1 && K == 32) || (ESIZE == 2 && K == 16),
                "a DPAS B tile is 16 x 16-bit or 32 x 8-bit rows");
  using E = std::conditional_t<ESIZE == 1, uint8_t, uint16_t>;
  using V = E __attribute__((ext_vector_type(8)));
  constexpr int kPack = 4 / ESIZE;
  E rows[K];
  TILELANG_PRAGMA_UNROLL
  for (int r = 0; r < K; r += 8) {
    const V v = __spirv_SubgroupBlockReadINTEL<V>(
        detail::slm_ptr<E>(static_cast<const E *>(src) + 16 * r));
    TILELANG_PRAGMA_UNROLL
    for (int t = 0; t < 8; ++t)
      rows[r + t] = v[t];
  }
  uint32_t words[K / kPack];
  TILELANG_PRAGMA_UNROLL
  for (int q = 0; q < K / kPack; ++q) {
    uint32_t w = 0;
    TILELANG_PRAGMA_UNROLL
    for (int t = 0; t < kPack; ++t)
      w |= static_cast<uint32_t>(rows[q * kPack + t]) << (8 * ESIZE * t);
    words[q] = w;
  }
  __builtin_memcpy(dst + dst_offset, words, sizeof(words));
}

// Element (y, x) of a row-major surface with `pitch` elements per row, or
// zero if row y is outside [0, height): the per-element fallback of a block
// load, with the same zero fill. The load reads the row clamped into the
// surface, so it is unconditional and IGC can still merge a row's loads; a
// conditional load per element spilled 14 KB in attention. 32-bit
// arithmetic: the caller checks that height * pitch fits.
template <typename T>
TL_DEVICE T load_guarded(const T *base, int pitch, int height, int y, int x) {
  const int row = y < 0 ? 0 : (y < height ? y : height - 1);
  const T value = base[row * pitch + x];
  return static_cast<unsigned>(y) < static_cast<unsigned>(height) ? value
                                                                  : T(0);
}

// load_guarded that also reads columns outside [0, width) as zero.
template <typename T>
TL_DEVICE T load_guarded_2d(const T *base, int pitch, int height, int width,
                            int y, int x) {
  const int row = y < 0 ? 0 : (y < height ? y : height - 1);
  const int col = x < 0 ? 0 : (x < width ? x : width - 1);
  const T value = base[row * pitch + col];
  return static_cast<unsigned>(y) < static_cast<unsigned>(height) &&
                 static_cast<unsigned>(x) < static_cast<unsigned>(width)
             ? value
             : T(0);
}

// load_guarded and load_guarded_2d out of line, for a per-element fallback
// that stays beside the block loads of a GEMM's K loop
// (src/xpu/transform/unswitch_block_io_alignment.cc): inline, its guards
// disturb IGC's schedule of the block-load branch (fp16 8000 x 8064 x 8064:
// 48 vs 84 TFLOPS).
template <typename T>
__attribute__((noinline)) T load_guarded_cold(const T *base, int pitch,
                                              int height, int y, int x) {
  return load_guarded(base, pitch, height, y, x);
}

template <typename T>
__attribute__((noinline)) T load_guarded_2d_cold(const T *base, int pitch,
                                                 int height, int width, int y,
                                                 int x) {
  return load_guarded_2d(base, pitch, height, width, y, x);
}

} // namespace tl
