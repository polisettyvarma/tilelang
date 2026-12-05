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

} // namespace tl
