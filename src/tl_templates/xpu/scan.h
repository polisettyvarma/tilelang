// Scans for TileLang's Intel XPU backend. Mirrors tl_templates/hip/scan.h;
// a scan segment is one sub-group.
#pragma once

#include "common.h"
#include "reduce.h"

namespace tl {

struct ScanSumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }
};

struct ScanMaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max(x, y);
  }
};

template <class Reducer, bool reverse, typename T,
          int SEG = TL_XPU_SUB_GROUP_SIZE>
static TL_DEVICE void InclusiveScanLine(const T *__restrict__ src,
                                        T *__restrict__ dst, int extent,
                                        int src_stride, int dst_stride) {
  if (extent <= 0)
    return;

  const int lane = tl::thread_linear_id() % SEG;
  T carry{};
  bool has_carry = false;
  const int num_segments = (extent + SEG - 1) / SEG;

  if constexpr (reverse) {
    for (int seg = num_segments - 1; seg >= 0; --seg) {
      const int base = seg * SEG;
      const int active = (extent - base < SEG) ? (extent - base) : SEG;
      T val = src[base * src_stride];
      if (lane < active)
        val = src[(base + lane) * src_stride];

#pragma unroll
      for (int off = 1; off < SEG; off <<= 1) {
        T n = tl::shfl_down(val, off, SEG);
        if (lane + off < active)
          val = Reducer()(val, n);
      }

      if (has_carry && lane < active)
        val = Reducer()(val, carry);

      if (lane < active)
        dst[(base + lane) * dst_stride] = val;

      T seg_result = tl::shfl(val, 0, SEG);
      if (lane == 0)
        carry = seg_result;
      carry = tl::shfl(carry, 0, SEG);
      has_carry = true;
    }
  } else {
    for (int seg = 0; seg < num_segments; ++seg) {
      const int base = seg * SEG;
      const int active = (extent - base < SEG) ? (extent - base) : SEG;
      T val = src[base * src_stride];
      if (lane < active)
        val = src[(base + lane) * src_stride];

#pragma unroll
      for (int off = 1; off < SEG; off <<= 1) {
        T n = tl::shfl_up(val, off, SEG);
        if (lane >= off && lane < active)
          val = Reducer()(val, n);
      }

      if (has_carry && lane < active)
        val = Reducer()(val, carry);

      if (lane < active)
        dst[(base + lane) * dst_stride] = val;

      const int last_lane = active - 1;
      T seg_result = tl::shfl(val, last_lane, SEG);
      if (lane == last_lane)
        carry = seg_result;
      carry = tl::shfl(carry, last_lane, SEG);
      has_carry = true;
    }
  }
}

template <class Reducer, int threads, bool reverse = false,
          int thread_offset = 0>
struct InclusiveScan1D {
  static_assert(threads == 1024 or threads == 512 or threads == 256 or
                threads == 128 or threads == 64 or threads == 32 or
                threads == 16);
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    if (tl::thread_linear_id() - thread_offset >= SEG)
      return;
    InclusiveScanLine<Reducer, reverse, T, SEG>(src, dst, N, 1, 1);
  }
  // One segment per sub-group.
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    run<T, TL_XPU_SUB_GROUP_SIZE>(src, dst, N);
  }
};

template <class Reducer, int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct InclusiveScan2D {
  static_assert(threads == 1024 or threads == 512 or threads == 256 or
                threads == 128 or threads == 64 or threads == 32 or
                threads == 16);
  static_assert(Axis == 0 or Axis == 1);
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    if (H <= 0 || W <= 0)
      return;

    constexpr int TILE = threads / SEG;
    const int item = (tl::thread_linear_id() - thread_offset) / SEG;

    if constexpr (Axis == 1) {
      const int num_blocks = (H + TILE - 1) / TILE;
      for (int b = 0; b < num_blocks; ++b) {
        const int row = b * TILE + item;
        if (row >= H)
          return;
        InclusiveScanLine<Reducer, reverse, T, SEG>(
            src + row * src_stride, dst + row * dst_stride, W, 1, 1);
      }
    } else {
      const int num_blocks = (W + TILE - 1) / TILE;
      for (int b = 0; b < num_blocks; ++b) {
        const int col = b * TILE + item;
        if (col >= W)
          return;
        InclusiveScanLine<Reducer, reverse, T, SEG>(src + col, dst + col, H,
                                                    src_stride, dst_stride);
      }
    }
  }
  // One segment per sub-group.
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    run<T, TL_XPU_SUB_GROUP_SIZE>(src, dst, H, W, src_stride, dst_stride);
  }
};

template <int threads, bool reverse = false, int thread_offset = 0>
struct CumSum1D {
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanSumOp, threads, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, N);
  }
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanSumOp, threads, reverse, thread_offset>::run(src, dst,
                                                                     N);
  }
};

template <int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct CumSum2D {
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanSumOp, threads, Axis, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, H, W,
                                                         src_stride,
                                                         dst_stride);
  }
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanSumOp, threads, Axis, reverse, thread_offset>::run(
        src, dst, H, W, src_stride, dst_stride);
  }
};

template <int threads, bool reverse = false, int thread_offset = 0>
struct CumMax1D {
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanMaxOp, threads, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, N);
  }
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int N) {
    InclusiveScan1D<ScanMaxOp, threads, reverse, thread_offset>::run(src, dst,
                                                                     N);
  }
};

template <int threads, int Axis = 0, bool reverse = false,
          int thread_offset = 0>
struct CumMax2D {
  template <typename T, int SEG>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanMaxOp, threads, Axis, reverse,
                    thread_offset>::template run<T, SEG>(src, dst, H, W,
                                                         src_stride,
                                                         dst_stride);
  }
  template <typename T>
  static TL_DEVICE void run(const T *__restrict__ src, T *__restrict__ dst,
                            int H, int W, int src_stride, int dst_stride) {
    InclusiveScan2D<ScanMaxOp, threads, Axis, reverse, thread_offset>::run(
        src, dst, H, W, src_stride, dst_stride);
  }
};

} // namespace tl
