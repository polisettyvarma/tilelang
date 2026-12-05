// Reductions for TileLang's Intel XPU backend. Mirrors tl_templates/hip/
// reduce.h with sub-group shuffles in place of wavefront shuffles.
#pragma once

#include "common.h"

namespace tl {

struct SumOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x + y;
  }
};

struct MaxOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max(x, y);
  }
};

struct MinOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min(x, y);
  }
};

struct BitAndOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x & y;
  }
};

struct BitOrOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x | y;
  }
};

struct BitXorOp {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return x ^ y;
  }
};

template <class Reducer, int threads, int scale, int thread_offset = 0,
          int batch_size = 1, int workspace_stride = 0>
struct AllReduce {
  static_assert(threads == 1024 || threads == 512 || threads == 256 ||
                threads == 128 || threads == 64 || threads == 32 ||
                threads == 16 || threads == 8 || threads == 4 || threads == 2);
  static_assert(threads % scale == 0);

  template <typename T> static TL_DEVICE T run(T x, T *red_buf = nullptr) {
    constexpr int offset = threads / 2;
    if constexpr (offset >= TL_XPU_SUB_GROUP_SIZE) {
      const int tid = thread_linear_id();
      syncthreads();
      red_buf[tid] = x;
      syncthreads();
      x = Reducer()(x, red_buf[tid ^ offset]);
    } else {
      x = Reducer()(x, tl::shfl_xor(x, offset));
    }
    if constexpr (offset == scale) {
      return x;
    } else {
      return AllReduce<Reducer, offset, scale, thread_offset, batch_size,
                       workspace_stride>::run(x, red_buf);
    }
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr) {
    constexpr int offset = threads / 2;
    if constexpr (offset >= TL_XPU_SUB_GROUP_SIZE) {
      const int tid = thread_linear_id() - thread_offset;
      syncthreads();
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        red_buf[tid + i * workspace_stride] = x[i];
      }
      syncthreads();
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] = Reducer()(x[i], red_buf[(tid ^ offset) + i * workspace_stride]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] = Reducer()(x[i], tl::shfl_xor(x[i], offset));
      }
    }
    if constexpr (offset == scale) {
      return;
    } else {
      AllReduce<Reducer, offset, scale, thread_offset, batch_size,
                workspace_stride>::run_batch(x, red_buf);
    }
  }
};

// Butterfly reduction over one sub-group. The logical warp on XPU is the
// hardware sub-group (16 lanes), not CUDA's 32 lanes.
template <typename T, typename ReduceOp>
TL_DEVICE T warp_reduce(T value, ReduceOp op) {
#pragma unroll
  for (int offset = TL_XPU_SUB_GROUP_SIZE / 2; offset > 0; offset >>= 1) {
    value = op(value, tl::shfl_xor(value, offset));
  }
  return value;
}

template <typename T> TL_DEVICE T warp_reduce_sum(T value) {
  return warp_reduce<T>(value, SumOp());
}
template <typename T> TL_DEVICE T warp_reduce_max(T value) {
  return warp_reduce<T>(value, MaxOp());
}
template <typename T> TL_DEVICE T warp_reduce_min(T value) {
  return warp_reduce<T>(value, MinOp());
}
template <typename T> TL_DEVICE T warp_reduce_bitand(T value) {
  return warp_reduce<T>(value, BitAndOp());
}
template <typename T> TL_DEVICE T warp_reduce_bitor(T value) {
  return warp_reduce<T>(value, BitOrOp());
}

} // namespace tl
