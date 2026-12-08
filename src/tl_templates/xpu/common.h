// Common device definitions for TileLang's Intel XPU (SYCL) backend.
//
// Kernels are compiled device-only to SPIR-V (icpx -fsycl -fsycl-device-only),
// so nothing here may depend on the SYCL device libraries (libsycl-cmath,
// fallback bfloat16, ...): those are only linked by the full SYCL offload
// flow. Math goes through SPIR-V built-ins (sycl::exp, ...) and bfloat16
// conversions through the SPV_INTEL_bfloat16_conversion instructions.
//
// Parsing <sycl/sycl.hpp> is most of icpx's time per kernel, so only the
// parts the generated code uses are included: about 1.1 s per kernel
// instead of 1.6 s, with identical SPIR-V. A precompiled header is not an
// option: clang rejects one holding the SYCL <cstdlib> wrapper, whose
// device-only std::abs overloads clash with libstdc++'s when loaded.
#pragma once

#include <sycl/atomic_ref.hpp>
#include <sycl/builtins.hpp>
#include <sycl/detail/core.hpp>
#include <sycl/ext/oneapi/free_function_queries.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <sycl/ext/oneapi/sub_group_mask.hpp>
#include <sycl/group_algorithm.hpp>
#include <sycl/group_barrier.hpp>

#include <cstdint>
#include <type_traits>

#define TL_DEVICE __attribute__((always_inline)) inline
#define TL_DEVICE_NOINLINE __attribute__((noinline))

// One SYCL free-function kernel with an nd_range<3> launch and a fixed
// sub-group size. CUDA-style x/y/z map to SYCL dimensions 2/1/0.
#define TL_XPU_KERNEL(SG_SIZE)                                                 \
  extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(                                \
      (sycl::ext::oneapi::experimental::nd_range_kernel<3>))                   \
      SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(                                       \
          (sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>))

#define TILELANG_PRAGMA_UNROLL _Pragma("unroll")

// Sub-group size the kernels are compiled with; must match TL_XPU_KERNEL.
#ifndef TL_XPU_SUB_GROUP_SIZE
#define TL_XPU_SUB_GROUP_SIZE 16
#endif

typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;

typedef _Float16 half_t;

extern SYCL_EXTERNAL uint16_t __spirv_ConvertFToBF16INTEL(float) noexcept;
extern SYCL_EXTERNAL float __spirv_ConvertBF16ToFINTEL(uint16_t) noexcept;

// bfloat16 with conversions through float.
struct bfloat16_t {
  uint16_t bits;

  bfloat16_t() = default;
  TL_DEVICE bfloat16_t(float v) : bits(__spirv_ConvertFToBF16INTEL(v)) {}
  TL_DEVICE bfloat16_t(double v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(half_t v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(int v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(unsigned v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(int64_t v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(uint64_t v) : bfloat16_t(static_cast<float>(v)) {}

  TL_DEVICE operator float() const { return __spirv_ConvertBF16ToFINTEL(bits); }

  static TL_DEVICE bfloat16_t from_bits(uint16_t b) {
    bfloat16_t r;
    r.bits = b;
    return r;
  }

#define TL_BF16_COMPOUND(OP)                                                   \
  template <typename T> TL_DEVICE bfloat16_t &operator OP## = (T rhs) {        \
    *this = bfloat16_t(float(*this) OP float(rhs));                            \
    return *this;                                                              \
  }
  TL_BF16_COMPOUND(+)
  TL_BF16_COMPOUND(-)
  TL_BF16_COMPOUND(*)
  TL_BF16_COMPOUND(/)
#undef TL_BF16_COMPOUND
};

#define TL_BF16_BINARY(OP)                                                     \
  TL_DEVICE bfloat16_t operator OP(bfloat16_t a, bfloat16_t b) {               \
    return bfloat16_t(float(a) OP float(b));                                   \
  }
TL_BF16_BINARY(+)
TL_BF16_BINARY(-)
TL_BF16_BINARY(*)
TL_BF16_BINARY(/)
#undef TL_BF16_BINARY
TL_DEVICE bfloat16_t operator-(bfloat16_t a) {
  return bfloat16_t::from_bits(a.bits ^ 0x8000u);
}

// Vector types. Native element types use clang ext_vector_type, which
// supports element-wise arithmetic, v[i] access and __builtin_convertvector.
#define TL_DEFINE_VECTOR(ELEM, NAME)                                           \
  typedef ELEM NAME##2 __attribute__((ext_vector_type(2)));                    \
  typedef ELEM NAME##3 __attribute__((ext_vector_type(3)));                    \
  typedef ELEM NAME##4 __attribute__((ext_vector_type(4)));                    \
  typedef ELEM NAME##8 __attribute__((ext_vector_type(8)));                    \
  typedef ELEM NAME##16 __attribute__((ext_vector_type(16)));

TL_DEFINE_VECTOR(float, float)
TL_DEFINE_VECTOR(double, double)
TL_DEFINE_VECTOR(_Float16, half)
TL_DEFINE_VECTOR(signed char, char)
TL_DEFINE_VECTOR(unsigned char, uchar)
TL_DEFINE_VECTOR(short, short)
TL_DEFINE_VECTOR(unsigned short, ushort)
TL_DEFINE_VECTOR(int, int)
TL_DEFINE_VECTOR(unsigned int, uint)
TL_DEFINE_VECTOR(int64_t, long)
TL_DEFINE_VECTOR(uint64_t, ulong)
#undef TL_DEFINE_VECTOR

// bfloat16 vectors are plain aggregates; arithmetic goes through float.
template <int N> struct alignas(N * 2 >= 16 ? 16 : N * 2) bfloat16_vec {
  bfloat16_t data[N];
  TL_DEVICE bfloat16_t &operator[](int i) { return data[i]; }
  TL_DEVICE const bfloat16_t &operator[](int i) const { return data[i]; }
};

#define TL_BF16_VEC_BINARY(OP)                                                 \
  template <int N>                                                             \
  TL_DEVICE bfloat16_vec<N> operator OP(const bfloat16_vec<N> &a,              \
                                        const bfloat16_vec<N> &b) {            \
    bfloat16_vec<N> r;                                                         \
    _Pragma("unroll") for (int i = 0; i < N; ++i) r.data[i] =                  \
        a.data[i] OP b.data[i];                                                \
    return r;                                                                  \
  }
TL_BF16_VEC_BINARY(+)
TL_BF16_VEC_BINARY(-)
TL_BF16_VEC_BINARY(*)
TL_BF16_VEC_BINARY(/)
#undef TL_BF16_VEC_BINARY

typedef bfloat16_vec<2> bfloat16x2;
typedef bfloat16_vec<3> bfloat16x3;
typedef bfloat16_vec<4> bfloat16x4;
typedef bfloat16_vec<8> bfloat16x8;
typedef bfloat16_vec<16> bfloat16x16;

// Whole-vector float <-> bfloat16 conversions (the vector forms of the
// SPV_INTEL_bfloat16_conversion instructions; same rounding as the scalar
// ones). Converting element by element instead cost flash attention's
// P = bf16(softmax) cast 13% of the kernel on BMG.
#define TL_BF16_VEC_CONVERT(N)                                                 \
  extern SYCL_EXTERNAL ushort##N __spirv_ConvertFToBF16INTEL(                  \
      float##N) noexcept;                                                      \
  extern SYCL_EXTERNAL float##N __spirv_ConvertBF16ToFINTEL(                   \
      ushort##N) noexcept;                                                     \
  namespace tl {                                                               \
  TL_DEVICE bfloat16x##N bf16_from_float(float##N v) {                         \
    ushort##N bits = __spirv_ConvertFToBF16INTEL(v);                           \
    bfloat16x##N r;                                                            \
    static_assert(sizeof(r) == sizeof(bits));                                  \
    __builtin_memcpy(&r, &bits, sizeof(r));                                    \
    return r;                                                                  \
  }                                                                            \
  TL_DEVICE float##N float_from_bf16(const bfloat16x##N &v) {                  \
    ushort##N bits;                                                            \
    __builtin_memcpy(&bits, &v, sizeof(bits));                                 \
    return __spirv_ConvertBF16ToFINTEL(bits);                                  \
  }                                                                            \
  }
TL_BF16_VEC_CONVERT(2)
TL_BF16_VEC_CONVERT(4)
TL_BF16_VEC_CONVERT(8)
TL_BF16_VEC_CONVERT(16)
#undef TL_BF16_VEC_CONVERT

namespace tl {

// One 16-byte unit of shared local memory. The template id gives each
// allocation a distinct group_local_memory_for_overwrite instantiation, and so
// its own __sycl_allocateLocalMemory call.
template <int ID> struct alignas(16) slm_word {
  unsigned char bytes[16];
};

TL_DEVICE sycl::nd_item<3> item() {
  return sycl::ext::oneapi::this_work_item::get_nd_item<3>();
}

// Linear thread index within the work-group (CUDA's threadIdx in x-major
// order).
TL_DEVICE int thread_linear_id() {
  return static_cast<int>(item().get_local_linear_id());
}

// ---------------------------------------------------------------------------
// Math. Scalars only; vector calls are emitted lane by lane.
// ---------------------------------------------------------------------------

template <typename T> struct math_compute_type {
  using type = T;
};
template <> struct math_compute_type<half_t> {
  using type = float;
};
template <> struct math_compute_type<bfloat16_t> {
  using type = float;
};

#define TL_UNARY_MATH(NAME, IMPL)                                              \
  template <typename T> TL_DEVICE T NAME(T x) {                                \
    using C = typename math_compute_type<T>::type;                             \
    return static_cast<T>(IMPL(static_cast<C>(x)));                            \
  }
#define TL_BINARY_MATH(NAME, IMPL)                                             \
  template <typename T> TL_DEVICE T NAME(T x, T y) {                           \
    using C = typename math_compute_type<T>::type;                             \
    return static_cast<T>(IMPL(static_cast<C>(x), static_cast<C>(y)));         \
  }

TL_UNARY_MATH(exp, sycl::exp)
TL_UNARY_MATH(exp2, sycl::exp2)
TL_UNARY_MATH(exp10, sycl::exp10)
TL_UNARY_MATH(erf, sycl::erf)
TL_UNARY_MATH(log, sycl::log)
TL_UNARY_MATH(log2, sycl::log2)
TL_UNARY_MATH(log10, sycl::log10)
TL_UNARY_MATH(log1p, sycl::log1p)
TL_UNARY_MATH(tanh, sycl::tanh)
TL_UNARY_MATH(tan, sycl::tan)
TL_UNARY_MATH(trunc, sycl::trunc)
TL_UNARY_MATH(atan, sycl::atan)
TL_UNARY_MATH(atanh, sycl::atanh)
TL_UNARY_MATH(cos, sycl::cos)
TL_UNARY_MATH(acos, sycl::acos)
TL_UNARY_MATH(cosh, sycl::cosh)
TL_UNARY_MATH(acosh, sycl::acosh)
TL_UNARY_MATH(sin, sycl::sin)
TL_UNARY_MATH(asin, sycl::asin)
TL_UNARY_MATH(sinh, sycl::sinh)
TL_UNARY_MATH(asinh, sycl::asinh)
TL_UNARY_MATH(sqrt, sycl::sqrt)
TL_UNARY_MATH(rsqrt, sycl::rsqrt)
TL_UNARY_MATH(floor, sycl::floor)
TL_UNARY_MATH(ceil, sycl::ceil)
// TIR rounds ties to even.
TL_UNARY_MATH(round, sycl::rint)
TL_UNARY_MATH(nearbyint, sycl::rint)
TL_UNARY_MATH(fabs, sycl::fabs)
TL_BINARY_MATH(atan2, sycl::atan2)
TL_BINARY_MATH(hypot, sycl::hypot)
TL_BINARY_MATH(nextafter, sycl::nextafter)
TL_BINARY_MATH(copysign, sycl::copysign)
TL_BINARY_MATH(pow, sycl::pow)
TL_BINARY_MATH(fmod, sycl::fmod)

TL_UNARY_MATH(fast_exp, sycl::native::exp)
TL_UNARY_MATH(fast_exp10, sycl::native::exp10)
TL_UNARY_MATH(fast_log, sycl::native::log)
TL_UNARY_MATH(fast_log2, sycl::native::log2)
TL_UNARY_MATH(fast_log10, sycl::native::log10)
TL_UNARY_MATH(fast_tan, sycl::native::tan)
TL_UNARY_MATH(fast_cos, sycl::native::cos)
TL_UNARY_MATH(fast_sin, sycl::native::sin)
#undef TL_UNARY_MATH
#undef TL_BINARY_MATH

template <typename T> TL_DEVICE T ldexp(T x, int e) {
  using C = typename math_compute_type<T>::type;
  return static_cast<T>(sycl::ldexp(static_cast<C>(x), e));
}

template <typename T> TL_DEVICE bool isnan(T x) {
  using C = typename math_compute_type<T>::type;
  return sycl::isnan(static_cast<C>(x));
}
template <typename T> TL_DEVICE bool isinf(T x) {
  using C = typename math_compute_type<T>::type;
  return sycl::isinf(static_cast<C>(x));
}
template <typename T> TL_DEVICE bool isfinite(T x) {
  using C = typename math_compute_type<T>::type;
  return sycl::isfinite(static_cast<C>(x));
}

template <typename T> TL_DEVICE T clz(T x) { return sycl::clz(x); }
template <typename T> TL_DEVICE T popcount(T x) { return sycl::popcount(x); }

template <typename T>
constexpr bool is_floating_v =
    std::is_floating_point_v<T> || std::is_same_v<T, half_t> ||
    std::is_same_v<T, bfloat16_t>;

// Floating-point max and min ignore NaN, as fmax / fmin and CUDA's
// fmaxf / __hmax do: max(NaN, x) is x, and NaN only when both are NaN.
// T.max / T.min and the max / min reductions use them.
template <typename T> TL_DEVICE T max(T a, T b) {
  if constexpr (is_floating_v<T>) {
    using C = typename math_compute_type<T>::type;
    return static_cast<T>(sycl::fmax(static_cast<C>(a), static_cast<C>(b)));
  } else {
    return a > b ? a : b;
  }
}
template <typename T> TL_DEVICE T min(T a, T b) {
  if constexpr (is_floating_v<T>) {
    using C = typename math_compute_type<T>::type;
    return static_cast<T>(sycl::fmin(static_cast<C>(a), static_cast<C>(b)));
  } else {
    return a < b ? a : b;
  }
}

// NaN-propagating max and min (CUDA's __hmax_nan / __hmin_nan), used by the
// reductions with nan_propagate=True.
template <typename T> TL_DEVICE T max_nan(T a, T b) {
  return isnan(a) ? a : (isnan(b) ? b : max(a, b));
}
template <typename T> TL_DEVICE T min_nan(T a, T b) {
  return isnan(a) ? a : (isnan(b) ? b : min(a, b));
}

// Packed x2 helpers used by vectorized reductions.
template <typename V> TL_DEVICE V add2(V a, V b) { return a + b; }
template <typename V> TL_DEVICE V sub2(V a, V b) { return a - b; }
template <typename V> TL_DEVICE V mul2(V a, V b) { return a * b; }
template <typename V> TL_DEVICE V fma2(V a, V b, V c) { return a * b + c; }
#define TL_X2_ELEMENTWISE(NAME, OP)                                            \
  template <typename V> TL_DEVICE V NAME(V a, V b) {                           \
    V r;                                                                       \
    r[0] = OP(a[0], b[0]);                                                     \
    r[1] = OP(a[1], b[1]);                                                     \
    return r;                                                                  \
  }
TL_X2_ELEMENTWISE(max2, max)
TL_X2_ELEMENTWISE(min2, min)
TL_X2_ELEMENTWISE(max2_nan, max_nan)
TL_X2_ELEMENTWISE(min2_nan, min_nan)
#undef TL_X2_ELEMENTWISE
template <typename V> TL_DEVICE V abs2(V a) {
  V r;
  r[0] = a[0] < 0 ? -a[0] : a[0];
  r[1] = a[1] < 0 ? -a[1] : a[1];
  return r;
}

// ---------------------------------------------------------------------------
// Sub-group (warp) primitives. `width` partitions the sub-group into
// segments, as in CUDA's __shfl_*_sync.
// ---------------------------------------------------------------------------

TL_DEVICE sycl::sub_group sub_group() { return item().get_sub_group(); }

template <typename T> TL_DEVICE T shfl_xor(T value, int lane_mask, int width) {
  auto sg = sub_group();
  int lane = static_cast<int>(sg.get_local_linear_id());
  int src = lane ^ lane_mask;
  if ((src & ~(width - 1)) != (lane & ~(width - 1))) {
    src = lane;
  }
  return sycl::select_from_group(sg, value, src);
}

template <typename T> TL_DEVICE T shfl_xor(T value, int lane_mask) {
  return sycl::permute_group_by_xor(sub_group(), value, lane_mask);
}

template <typename T> TL_DEVICE T shfl_down(T value, int delta, int width) {
  auto sg = sub_group();
  int lane = static_cast<int>(sg.get_local_linear_id());
  int src = ((lane % width) + delta < width) ? lane + delta : lane;
  return sycl::select_from_group(sg, value, src);
}

template <typename T> TL_DEVICE T shfl_up(T value, int delta, int width) {
  auto sg = sub_group();
  int lane = static_cast<int>(sg.get_local_linear_id());
  int src = ((lane % width) >= delta) ? lane - delta : lane;
  return sycl::select_from_group(sg, value, src);
}

template <typename T> TL_DEVICE T shfl(T value, int src_lane, int width) {
  auto sg = sub_group();
  int lane = static_cast<int>(sg.get_local_linear_id());
  int src = (lane & ~(width - 1)) + (src_lane & (width - 1));
  return sycl::select_from_group(sg, value, src);
}

TL_DEVICE bool any_sync(bool pred) {
  return sycl::any_of_group(sub_group(), pred);
}
TL_DEVICE bool all_sync(bool pred) {
  return sycl::all_of_group(sub_group(), pred);
}
TL_DEVICE unsigned long long ballot(bool pred) {
  auto mask = sycl::ext::oneapi::group_ballot(sub_group(), pred);
  unsigned long long bits = 0;
  mask.extract_bits(bits);
  return bits;
}
TL_DEVICE unsigned long long activemask() { return ballot(true); }

TL_DEVICE int syncthreads_count(int pred) {
  return sycl::reduce_over_group(item().get_group(), pred ? 1 : 0,
                                 sycl::plus<int>());
}
TL_DEVICE int syncthreads_and(int pred) {
  return sycl::all_of_group(item().get_group(), pred != 0) ? 1 : 0;
}
TL_DEVICE int syncthreads_or(int pred) {
  return sycl::any_of_group(item().get_group(), pred != 0) ? 1 : 0;
}

TL_DEVICE void syncthreads() { sycl::group_barrier(item().get_group()); }

} // namespace tl

// Xe2 named barriers, the counterpart of CUDA's bar.sync id, threads: a
// barrier over some work-items that the others need not reach, as when the
// participants are a sub-range of the work-group guarded by an if. A
// work-group barrier there is undefined behavior; on BMG it hangs or lets
// the participants run ahead. These are IGC's OpenCL named barriers
// (named_barrier_init, work_group_named_barrier). IGC gives each
// named_barrier_init call its own hardware barrier, of the 31 a work-group
// has, and treats both calls as convergent. Inline vISA nbarrier instructions,
// as in sycl-tla, are not: IGC copied them into both sides of a branch that
// diverges within a sub-group, the sub-group signaled twice, and the kernel
// hung.
#ifdef __SYCL_DEVICE_ONLY__
struct __namedBarrier;
extern SYCL_EXTERNAL __attribute__((opencl_local)) __namedBarrier *
named_barrier_init(int sub_group_count);
extern SYCL_EXTERNAL void work_group_named_barrier(__attribute__((opencl_local))
                                                   __namedBarrier *barrier,
                                                   unsigned flags);
#endif

namespace tl {

#ifdef __SYCL_DEVICE_ONLY__
using named_barrier_t = __attribute__((opencl_local)) __namedBarrier *;
#else
using named_barrier_t = void *;
#endif

// A named barrier over `threads` work-items. The hardware counts sub-groups,
// so `threads` is a whole number of them.
template <int threads> TL_DEVICE named_barrier_t make_named_barrier() {
  static_assert(threads % TL_XPU_SUB_GROUP_SIZE == 0,
                "a named barrier counts whole sub-groups");
#ifdef __SYCL_DEVICE_ONLY__
  return ::named_barrier_init(threads / TL_XPU_SUB_GROUP_SIZE);
#else
  return nullptr;
#endif
}

// Wait at `barrier`, fencing shared local memory (and, with fence_global,
// global memory).
template <bool fence_global = false>
TL_DEVICE void named_barrier_wait(named_barrier_t barrier) {
#ifdef __SYCL_DEVICE_ONLY__
  constexpr unsigned kLocalFence = 1;  // CLK_LOCAL_MEM_FENCE
  constexpr unsigned kGlobalFence = 2; // CLK_GLOBAL_MEM_FENCE
  ::work_group_named_barrier(barrier, fence_global ? kLocalFence | kGlobalFence
                                                   : kLocalFence);
#endif
}

// T.any_of / T.all_of: whether any / every one of the n elements at a is
// nonzero, read by each work-item on its own.
template <typename T> TL_DEVICE bool Any(const T *a, int n) {
  for (int i = 0; i < n; ++i) {
    if (a[i]) {
      return true;
    }
  }
  return false;
}

template <typename T> TL_DEVICE bool All(const T *a, int n) {
  for (int i = 0; i < n; ++i) {
    if (!a[i]) {
      return false;
    }
  }
  return true;
}

} // namespace tl

// T.dp4a: c += a[0] * b[0] + ... + a[3] * b[3], four signed 8-bit products
// added to a 32-bit accumulator with wrap-around, as CUDA's __dp4a. Global, as
// on CUDA and HIP: T.dp4a calls it unqualified.
template <typename InDatatype, typename OutDatatype>
TL_DEVICE void DP4A(const InDatatype *a, const InDatatype *b, OutDatatype *c) {
  static_assert(sizeof(InDatatype) == 1,
                "DP4A expects a pointer to packed int8 lanes");
  static_assert(sizeof(OutDatatype) == sizeof(int),
                "DP4A expects 4-byte accumulator/output type");
  unsigned acc = static_cast<unsigned>(*c);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    acc +=
        static_cast<unsigned>(static_cast<int>(static_cast<signed char>(a[i])) *
                              static_cast<int>(static_cast<signed char>(b[i])));
  }
  *c = static_cast<OutDatatype>(acc);
}
