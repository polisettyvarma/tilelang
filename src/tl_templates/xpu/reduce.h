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

// nan_propagate=True: a NaN anywhere makes the result NaN.
struct MaxOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::max_nan(x, y);
  }
};

struct MinOpNan {
  template <typename T> TL_DEVICE T operator()(T const &x, T const &y) {
    return tl::min_nan(x, y);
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

namespace detail {

// Sum, max and min over the whole sub-group through the SPIR-V group
// instructions. IGC knows their result is uniform over the sub-group and
// keeps it as a scalar (16 per register) instead of one copy per lane, as
// it must for the shuffle butterfly. Row statistics in attention are such
// values: 8-row tiles stopped spilling and ran 7% faster on BMG.
template <class Reducer, typename T>
constexpr bool kSubGroupReducible =
    (std::is_same_v<Reducer, SumOp> || std::is_same_v<Reducer, MaxOp> ||
     std::is_same_v<Reducer, MinOp>) &&
    (std::is_same_v<T, float> || std::is_same_v<T, double> ||
     std::is_same_v<T, int> || std::is_same_v<T, unsigned> ||
     std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>);

template <class Reducer, typename T> TL_DEVICE T SubGroupReduce(T x) {
  const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  if constexpr (std::is_same_v<Reducer, SumOp>) {
    return sycl::reduce_over_group(sg, x, sycl::plus<T>());
  } else if constexpr (std::is_same_v<Reducer, MaxOp>) {
#ifdef TL_XPU_BROADCAST_SUBGROUP_MAX
    // IGC (BMG, oneAPI 2026.1) miscompiles attention whose K/V loop reads
    // shared-memory tiles behind work-group barriers and takes row maxima
    // with this reduction: rows 1-7 of each sub-group's 8 come out NaN, in
    // 38 of 88 shared-path configurations with 32-column K/V tiles. Correct
    // with -cl-opt-disable or IGC's vectorizer off. Broadcasting the result
    // avoids it, but halves attention without such barriers (global
    // operands, 38.6 -> 18.6 TFLOPS), so the XPU codegen defines this only
    // for kernels with a barrier in a loop.
    return sycl::group_broadcast(
        sg, sycl::reduce_over_group(sg, x, sycl::maximum<T>()), 0);
#else
    return sycl::reduce_over_group(sg, x, sycl::maximum<T>());
#endif
  } else {
    return sycl::reduce_over_group(sg, x, sycl::minimum<T>());
  }
}

// all_threads == 0: the work-group barrier; otherwise named barrier 1 (the
// codegen reserves it) over that many work-items, as CUDA's AllReduce uses
// bar.sync 1, all_threads.
template <int all_threads> TL_DEVICE void reduce_barrier() {
  if constexpr (all_threads == 0) {
    syncthreads();
  } else {
    named_barrier_sync<1, all_threads>();
  }
}

} // namespace detail

// The reduction's work-items are thread_offset .. thread_offset +
// all_threads - 1. Its steps across sub-groups synchronize with a named
// barrier over them, so work-items outside the range need not reach it. The
// lowering passes all_threads = 0, the work-group barrier, only to
// reductions within a sub-group, which have no such steps.
template <class Reducer, int threads, int scale, int thread_offset = 0,
          int all_threads = 0, int batch_size = 1, int workspace_stride = 0>
struct AllReduce {
  static_assert(threads == 1024 || threads == 512 || threads == 256 ||
                threads == 128 || threads == 64 || threads == 32 ||
                threads == 16 || threads == 8 || threads == 4 || threads == 2);
  static_assert(threads % scale == 0);

  template <typename T> static TL_DEVICE T run(T x, T *red_buf = nullptr) {
    if constexpr (threads == TL_XPU_SUB_GROUP_SIZE && scale == 1 &&
                  detail::kSubGroupReducible<Reducer, T>) {
      return detail::SubGroupReduce<Reducer>(x);
    }
    constexpr int offset = threads / 2;
    if constexpr (offset >= TL_XPU_SUB_GROUP_SIZE) {
      const int tid = thread_linear_id() - thread_offset;
      detail::reduce_barrier<all_threads>();
      red_buf[tid] = x;
      detail::reduce_barrier<all_threads>();
      x = Reducer()(x, red_buf[tid ^ offset]);
    } else {
      x = Reducer()(x, tl::shfl_xor(x, offset));
    }
    if constexpr (offset == scale) {
      return x;
    } else {
      return AllReduce<Reducer, offset, scale, thread_offset, all_threads,
                       batch_size, workspace_stride>::run(x, red_buf);
    }
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr) {
    if constexpr (threads == TL_XPU_SUB_GROUP_SIZE && scale == 1 &&
                  detail::kSubGroupReducible<Reducer, T>) {
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        x[i] = detail::SubGroupReduce<Reducer>(x[i]);
      }
      return;
    }
    constexpr int offset = threads / 2;
    if constexpr (offset >= TL_XPU_SUB_GROUP_SIZE) {
      const int tid = thread_linear_id() - thread_offset;
      detail::reduce_barrier<all_threads>();
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        red_buf[tid + i * workspace_stride] = x[i];
      }
      detail::reduce_barrier<all_threads>();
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
      AllReduce<Reducer, offset, scale, thread_offset, all_threads, batch_size,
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
