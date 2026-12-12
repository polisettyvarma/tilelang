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
    // for kernels with a barrier in a loop, and for kernels without fast
    // math: built without reassociation, a barrier-free causal attention
    // came out wrong after the first K/V tile with 256 registers.
    return sycl::group_broadcast(
        sg, sycl::reduce_over_group(sg, x, sycl::maximum<T>()), 0);
#else
    return sycl::reduce_over_group(sg, x, sycl::maximum<T>());
#endif
  } else {
    return sycl::reduce_over_group(sg, x, sycl::minimum<T>());
  }
}

// The barrier of an AllReduce's steps across sub-groups. all_threads == 0
// is the work-group barrier; otherwise a named barrier over all_threads
// work-items. The codegen makes one per thread range at kernel entry and
// passes it to every AllReduce over that range: IGC gives each
// make_named_barrier call its own hardware barrier, of 31, and a reduction
// in an unrolled loop would otherwise make one per iteration.
template <int all_threads> struct ReduceBarrier {
  named_barrier_t barrier{};
  TL_DEVICE ReduceBarrier() {
    if constexpr (all_threads != 0) {
      barrier = make_named_barrier<all_threads>();
    }
  }
  TL_DEVICE explicit ReduceBarrier(named_barrier_t b) : barrier(b) {}
  TL_DEVICE void sync() const {
    if constexpr (all_threads == 0) {
      syncthreads();
    } else {
      named_barrier_wait(barrier);
    }
  }
};

} // namespace detail

// The reduction's work-items are thread_offset .. thread_offset +
// all_threads - 1. Its steps across sub-groups synchronize with a named
// barrier over them, as CUDA's use bar.sync with a thread count, so
// work-items outside the range need not reach it. The lowering passes
// all_threads = 0, the work-group barrier, only to reductions within a
// sub-group, which have no such steps.
template <class Reducer, int threads, int scale, int thread_offset = 0,
          int all_threads = 0, int batch_size = 1, int workspace_stride = 0>
struct AllReduce {
  static_assert(threads == 1024 || threads == 512 || threads == 256 ||
                threads == 128 || threads == 64 || threads == 32 ||
                threads == 16 || threads == 8 || threads == 4 || threads == 2);
  static_assert(threads % scale == 0);

  using Barrier = detail::ReduceBarrier<(
      threads > TL_XPU_SUB_GROUP_SIZE ? all_threads : 0)>;

  template <typename T> static TL_DEVICE T run(T x, T *red_buf = nullptr) {
    return run_steps(x, red_buf, Barrier());
  }

  // With the kernel's named barrier over this reduction's range.
  template <typename T>
  static TL_DEVICE T run(T x, T *red_buf, named_barrier_t barrier) {
    return run_steps(x, red_buf, Barrier(barrier));
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf = nullptr) {
    run_batch_steps(x, red_buf, Barrier());
  }

  template <typename T>
  static TL_DEVICE void run_batch(T *x, T *red_buf, named_barrier_t barrier) {
    run_batch_steps(x, red_buf, Barrier(barrier));
  }

  template <typename T, typename B>
  static TL_DEVICE T run_steps(T x, T *red_buf, const B &barrier) {
    if constexpr (threads == TL_XPU_SUB_GROUP_SIZE && scale == 1 &&
                  detail::kSubGroupReducible<Reducer, T>) {
      return detail::SubGroupReduce<Reducer>(x);
    }
    constexpr int offset = threads / 2;
    if constexpr (offset >= TL_XPU_SUB_GROUP_SIZE) {
      const int tid = thread_linear_id() - thread_offset;
      barrier.sync();
      red_buf[tid] = x;
      barrier.sync();
      x = Reducer()(x, red_buf[tid ^ offset]);
    } else {
      x = Reducer()(x, tl::shfl_xor(x, offset));
    }
    if constexpr (offset == scale) {
      return x;
    } else {
      return AllReduce<Reducer, offset, scale, thread_offset, all_threads,
                       batch_size, workspace_stride>::run_steps(x, red_buf,
                                                                barrier);
    }
  }

  template <typename T, typename B>
  static TL_DEVICE void run_batch_steps(T *x, T *red_buf, const B &barrier) {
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
      barrier.sync();
#pragma unroll
      for (int i = 0; i < batch_size; i++) {
        red_buf[tid + i * workspace_stride] = x[i];
      }
      barrier.sync();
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
                workspace_stride>::run_batch_steps(x, red_buf, barrier);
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
