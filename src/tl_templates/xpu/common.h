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
#include <limits>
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

// A float that rounds like the value to every format with at most 22
// significand bits (bfloat16, fp8, fp4, e8m0): float64 and 32- / 64-bit
// integers round to odd, i.e. toward zero with the last bit set when bits
// were dropped, so the conversion from the float rounds once, as CUDA's
// direct conversions (__double2bfloat16, __nv_cvt_double2_to_fp8x2, ...) do.
// A plain conversion through float rounds twice: 1.25 + 2^-40 became 1.0 in
// e2m1 instead of 1.5.
namespace tl {
namespace detail {

TL_DEVICE float float_round_to_odd(double v) {
  const float f = static_cast<float>(v);
  const double back = static_cast<double>(f);
  if (back == v || v != v) {
    return f;
  }
  uint32_t bits = __builtin_bit_cast(uint32_t, f);
  // Rounded away from zero (infinity included): one step back toward zero.
  if ((back < 0 ? -back : back) > (v < 0 ? -v : v)) {
    bits -= 1;
  }
  return __builtin_bit_cast(float, bits | 1u);
}

TL_DEVICE float float_round_to_odd_magnitude(uint64_t m) {
  if (m < (uint64_t(1) << 24)) {
    return static_cast<float>(m);
  }
  const int shift = 64 - __builtin_clzll(m) - 24;
  uint64_t top = m >> shift;
  if (m & ((uint64_t(1) << shift) - 1)) {
    top |= 1;
  }
  // top has 24 bits, so the float holds it exactly.
  return sycl::ldexp(static_cast<float>(top), shift);
}
TL_DEVICE float float_round_to_odd(uint64_t v) {
  return float_round_to_odd_magnitude(v);
}
TL_DEVICE float float_round_to_odd(int64_t v) {
  const float m = float_round_to_odd_magnitude(
      v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : uint64_t(v));
  return v < 0 ? -m : m;
}
TL_DEVICE float float_round_to_odd(int v) {
  return float_round_to_odd(static_cast<int64_t>(v));
}
TL_DEVICE float float_round_to_odd(unsigned v) {
  return float_round_to_odd(static_cast<uint64_t>(v));
}

} // namespace detail
} // namespace tl

// bfloat16 with conversions through float.
struct bfloat16_t {
  uint16_t bits;

  bfloat16_t() = default;
  TL_DEVICE bfloat16_t(float v) : bits(__spirv_ConvertFToBF16INTEL(v)) {}
  TL_DEVICE bfloat16_t(double v)
      : bfloat16_t(tl::detail::float_round_to_odd(v)) {}
  TL_DEVICE bfloat16_t(half_t v) : bfloat16_t(static_cast<float>(v)) {}
  TL_DEVICE bfloat16_t(int v) : bfloat16_t(tl::detail::float_round_to_odd(v)) {}
  TL_DEVICE bfloat16_t(unsigned v)
      : bfloat16_t(tl::detail::float_round_to_odd(v)) {}
  TL_DEVICE bfloat16_t(int64_t v)
      : bfloat16_t(tl::detail::float_round_to_odd(v)) {}
  TL_DEVICE bfloat16_t(uint64_t v)
      : bfloat16_t(tl::detail::float_round_to_odd(v)) {}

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

// Comparisons give -1/0 int vectors, as clang's native vector comparisons
// do, so a vectorized T.Select over bfloat16 works like the other types.
#define TL_BF16_VEC_COMPARE(OP)                                                \
  template <int N>                                                             \
  TL_DEVICE auto operator OP(const bfloat16_vec<N> &a,                         \
                             const bfloat16_vec<N> &b) {                       \
    typedef int mask_t __attribute__((ext_vector_type(N)));                    \
    mask_t r;                                                                  \
    _Pragma("unroll") for (int i = 0; i < N; ++i) r[i] =                       \
        float(a.data[i]) OP float(b.data[i]) ? -1 : 0;                         \
    return r;                                                                  \
  }
TL_BF16_VEC_COMPARE(<)
TL_BF16_VEC_COMPARE(<=)
TL_BF16_VEC_COMPARE(>)
TL_BF16_VEC_COMPARE(>=)
TL_BF16_VEC_COMPARE(==)
TL_BF16_VEC_COMPARE(!=)
#undef TL_BF16_VEC_COMPARE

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
// T.cast(float32 -> tfloat32, round="rn"): round to nearest even at the 10
// mantissa bits tf32 keeps, as PTX cvt.rn.tf32.f32 does. tfloat32 values
// live in floats with the 13 low mantissa bits zero. kSat (cvt.rn.satfinite)
// clamps infinities and overflowing values to the largest finite tf32.
template <bool kSat> TL_DEVICE float cvt_f32_to_tf32_rn(float src) {
  unsigned int bits = __builtin_bit_cast(unsigned int, src);
  const unsigned int sign = bits & 0x80000000u;
  const unsigned int magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) {
    // NaN stays a (quiet) NaN.
    return __builtin_bit_cast(float, (bits & 0xffffe000u) | 0x00400000u);
  }
  bits += 0x00000fffu + ((bits >> 13) & 1u);
  bits &= 0xffffe000u;
  if constexpr (kSat) {
    if ((bits & 0x7fffffffu) == 0x7f800000u) {
      bits = sign | 0x7f7fe000u;
    }
  }
  return __builtin_bit_cast(float, bits);
}

// T.cast(float32 -> bfloat16 / float16, round="rs"), as PTX
// cvt.rs.satfinite: the random bits are added to the mantissa bits the
// conversion drops, and a carry out of them rounds away from zero.
// Infinities and overflowing values become the largest finite value, NaN the
// canonical NaN 0x7fff. rbits holds one lane's random bits in its low 16.

// bfloat16 drops the 16 low bits of every float, subnormals included, and
// takes 16 random bits.
TL_DEVICE bfloat16_t cvt_f32_to_bf16_rs(float src, uint rbits) {
  const uint bits = __builtin_bit_cast(uint, src);
  const uint sign = (bits >> 16) & 0x8000u;
  const uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) {
    return bfloat16_t::from_bits(0x7fffu);
  }
  uint result = (magnitude + (rbits & 0xffffu)) >> 16;
  if (result >= 0x7f80u) {
    result = 0x7f7fu;
  }
  return bfloat16_t::from_bits(sign | result);
}

// float16 takes 13 random bits, for the 13 mantissa bits a float loses in
// float16's normal range. A float16 subnormal loses more: the random bits
// are added to the 13 highest of them, and the rest are dropped.
TL_DEVICE half_t cvt_f32_to_f16_rs(float src, uint rbits) {
  const uint bits = __builtin_bit_cast(uint, src);
  const uint sign = (bits >> 16) & 0x8000u;
  const uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) {
    return __builtin_bit_cast(half_t, (ushort)0x7fffu);
  }
  rbits &= 0x1fffu;
  const uint exponent = magnitude >> 23;
  uint result;
  if (exponent >= 113u) {
    // float16 normal range (2^-14 and up): rebias the exponent from 127 to
    // 15 and drop the 13 low mantissa bits.
    result = (magnitude - (112u << 23) + rbits) >> 13;
    if (result >= 0x7c00u) {
      result = 0x7bffu;
    }
  } else {
    // In units of 2^-37: float16's smallest subnormal, 2^-24, with 13 bits
    // below it. A carry into 0x400 gives the smallest normal, 2^-14.
    const uint shift = 113u - exponent;
    const uint mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    const uint scaled = shift < 32u ? mantissa >> shift : 0u;
    result = (scaled + rbits) >> 13;
  }
  return __builtin_bit_cast(half_t, (ushort)(sign | result));
}
} // namespace tl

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
// y may be wider than x (T.atan2(half, float32), or a float constant): as on
// CUDA, both are computed in x's compute type (float for half and bfloat16),
// so y is not rounded to x's type first.
#define TL_BINARY_MATH(NAME, IMPL)                                             \
  template <typename T, typename U> TL_DEVICE T NAME(T x, U y) {               \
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
#ifdef TL_XPU_EXACT_RSQRT
// Without fast math (tilelang/xpu/backend.py): a correctly rounded sqrt and
// divide, so every kernel rounds rsqrt(x) the same way. IGC's rsqrt builtin
// gave different bits depending on the code around it.
template <typename C> TL_DEVICE C exact_rsqrt(C x) {
  return C(1) / sycl::sqrt(x);
}
TL_UNARY_MATH(rsqrt, exact_rsqrt)
#else
TL_UNARY_MATH(rsqrt, sycl::rsqrt)
#endif
TL_UNARY_MATH(floor, sycl::floor)
TL_UNARY_MATH(ceil, sycl::ceil)
// TIR rounds ties to even.
TL_UNARY_MATH(round, sycl::rint)
TL_UNARY_MATH(nearbyint, sycl::rint)
TL_UNARY_MATH(fabs, sycl::fabs)
TL_BINARY_MATH(atan2, sycl::atan2)
TL_BINARY_MATH(hypot, sycl::hypot)
TL_BINARY_MATH(pow, sycl::pow)
TL_BINARY_MATH(fmod, sycl::fmod)

// copysign on the bits, as CUDA's hcopysign: x keeps its magnitude and NaN
// payload (a float round trip would quiet a signaling NaN) and takes y's sign
// bit, read in y's own type.
template <int Bytes> struct uint_of_size;
template <> struct uint_of_size<2> {
  using type = ushort;
};
template <> struct uint_of_size<4> {
  using type = uint;
};
template <> struct uint_of_size<8> {
  using type = uint64_t;
};
template <typename T, typename U> TL_DEVICE T copysign(T x, U y) {
  using XB = typename uint_of_size<sizeof(T)>::type;
  using YB = typename uint_of_size<sizeof(U)>::type;
  constexpr XB kSign = static_cast<XB>(XB(1) << (8 * sizeof(T) - 1));
  const bool negative = (__builtin_bit_cast(YB, y) >> (8 * sizeof(U) - 1)) & 1;
  const XB bits = __builtin_bit_cast(XB, x) & static_cast<XB>(~kSign);
  return __builtin_bit_cast(T, static_cast<XB>(negative ? bits | kSign : bits));
}

TL_UNARY_MATH(fast_exp, sycl::native::exp)
TL_UNARY_MATH(fast_exp10, sycl::native::exp10)
TL_UNARY_MATH(fast_log, sycl::native::log)
TL_UNARY_MATH(fast_log2, sycl::native::log2)
TL_UNARY_MATH(fast_log10, sycl::native::log10)
TL_UNARY_MATH(fast_tan, sycl::native::tan)
TL_UNARY_MATH(fast_cos, sycl::native::cos)
TL_UNARY_MATH(fast_sin, sycl::native::sin)
#undef TL_UNARY_MATH

// T.fast_rcp: approximate float32 reciprocal, as CUDA's rcp.approx.ftz.f32.
TL_DEVICE float fast_rcp(float x) { return sycl::native::recip(x); }
#undef TL_BINARY_MATH

// T.round(x, "ties-away-from-zero"); half, bfloat16 and fp8 round through
// float, exactly.
template <typename T> TL_DEVICE T round_ties_away(T x) {
  if constexpr (std::is_same_v<T, double>) {
    return sycl::round(x);
  } else {
    return static_cast<T>(sycl::round(static_cast<float>(x)));
  }
}

// T.pow_of_int(x, N): x multiplied by itself N times, as on CUDA.
template <int N, typename T> TL_DEVICE T pow_of_int(T x) {
  T result = x;
  for (int i = 1; i < N; ++i) {
    result *= x;
  }
  return result;
}

// ---------------------------------------------------------------------------
// IEEE arithmetic with a rounding mode: T.ieee_add, ..., and T.fma / T.fmul,
// which are ieee_fmaf / ieee_mul with round-to-nearest, as on CUDA (__fadd_rz,
// __fmaf_rn, __hfma, ...). Each is correctly rounded and is never contracted
// or reassociated with its neighbours.
//
// float32 computes the exact result in double: a sum or a fused
// multiply-add as a rounded double plus its exact error (TwoSum), a product
// exactly, and a quotient or square root by its exact remainder. Rounding to
// nearest goes through double where that is exact (+, -, *, /, sqrt with 53
// >= 2 * 24 + 2 bits) and uses the float FMA otherwise; the directed modes
// then move the nearest float one ulp in the direction of the exact error.
// float16 and bfloat16 (round-to-nearest only, as on CUDA) compute in float,
// which is exact for the same reason; their FMA rounds the exact result to
// float by round-to-odd first. float64 rounds to nearest with the double
// operations.
// ---------------------------------------------------------------------------
enum class Round { rn, rz, ru, rd };

namespace ieee_detail {

// float -> double, keeping float subnormals: the kernels flush float
// subnormals to zero, conversions included, but not double ones.
TL_DEVICE double widen(float f) {
  const uint bits = __builtin_bit_cast(uint, f);
  if ((bits & 0x7f800000u) == 0u && (bits & 0x7fffffu) != 0u) {
    const double m =
        static_cast<double>(static_cast<int>(bits & 0x7fffffu)) * 0x1p-149;
    return (bits >> 31) != 0u ? -m : m;
  }
  return static_cast<double>(f);
}
TL_DEVICE double widen(double d) { return d; }

// The value r nearest to an exact value v (float or double), moved by mode
// M. rem is v - r, or has its sign; NaN when v is infinite or NaN, so that r
// is kept.
template <Round M, typename T> TL_DEVICE T directed(T r, double rem) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (M == Round::rn) {
    return r;
  } else {
    if (!(rem < 0.0 || rem > 0.0)) {
      return r;
    }
    const T inf = static_cast<T>(__builtin_inff());
    const T zero = static_cast<T>(0);
    const bool above = rem > 0.0;
    if constexpr (M == Round::ru) {
      return above ? sycl::nextafter(r, inf) : r;
    } else if constexpr (M == Round::rd) {
      return above ? r : sycl::nextafter(r, -inf);
    } else {
      if (r == zero) {
        return sycl::copysign(zero, static_cast<T>(rem));
      }
      return (r > zero) == above ? r : sycl::nextafter(r, zero);
    }
  }
}

// v = s + e exactly, for doubles s = a + b rounded.
TL_DEVICE double two_sum_error(double a, double b, double s) {
#pragma clang fp reassociate(off) contract(off)
  const double bb = s - a;
  return (a - (s - bb)) + (b - bb);
}

// x * y + z for floats, rounded by M; with kOdd, round-to-odd instead (the
// last bit set when inexact), from which a narrower format rounds to
// nearest correctly.
template <Round M, bool kOdd = false>
TL_DEVICE float fma32(float x, float y, float z) {
#pragma clang fp reassociate(off) contract(off)
  const double p = widen(x) * widen(y);
  const double s = p + widen(z);
  const double e = two_sum_error(p, widen(z), s);
  const float r = sycl::fma(x, y, z);
  const double rem = (s - widen(r)) + e;
  // An exact zero sum of x * y and z of opposite signs is -0 when rounding
  // down.
  if constexpr (M == Round::rd && !kOdd) {
    const bool product_negative = sycl::signbit(x) != sycl::signbit(y);
    if (s == 0.0 && product_negative != static_cast<bool>(sycl::signbit(z))) {
      return -0.0f;
    }
  }
  if constexpr (kOdd) {
    float t = directed<Round::rz>(r, rem);
    if ((rem < 0.0 || rem > 0.0) && sycl::isfinite(t)) {
      t = __builtin_bit_cast(float, __builtin_bit_cast(uint, t) | 1u);
    }
    return t;
  } else {
    return directed<M>(r, rem);
  }
}

template <Round M> TL_DEVICE float add32(float x, float y) {
#pragma clang fp reassociate(off) contract(off)
  const double s = widen(x) + widen(y);
  const float r = static_cast<float>(s);
  const double e = two_sum_error(x, y, s);
  // An exact zero sum of operands of opposite signs is -0 when rounding
  // down, +0 otherwise.
  if constexpr (M == Round::rd) {
    if (s == 0.0 && sycl::signbit(x) != sycl::signbit(y)) {
      return -0.0f;
    }
  }
  return directed<M>(r, (s - widen(r)) + e);
}

template <Round M> TL_DEVICE float mul32(float x, float y) {
#pragma clang fp reassociate(off) contract(off)
  const double p = widen(x) * widen(y);
  const float r = static_cast<float>(p);
  return directed<M>(r, p - widen(r));
}

// The gap from r to its neighbour nb, signed, in double: r plus half of it
// is their midpoint, or for an infinite nb the overflow threshold. The
// whole gap is returned because half of a double subnormal's is not a
// double. float subnormals are normal doubles, so nothing is flushed.
template <typename T> TL_DEVICE double gap(T r, T nb) {
#pragma clang fp reassociate(off) contract(off)
  const double rd = widen(r);
  if (sycl::isinf(nb)) {
    return rd - widen(sycl::nextafter(r, static_cast<T>(0)));
  }
  return widen(nb) - rd;
}

template <typename T> TL_DEVICE bool odd(T r) {
  if constexpr (std::is_same_v<T, float>) {
    return __builtin_bit_cast(uint, r) & 1u;
  } else {
    return __builtin_bit_cast(uint64_t, r) & 1u;
  }
}

// The exact value v rounded to nearest (ties to even) from a candidate r a
// few codes away. side(q, g) is the exact sign of v - (q + g / 2), for g = 0
// or the gap to a neighbour of q (a double).
template <typename T, typename Side> TL_DEVICE T nearest(T r, Side side) {
  const T inf = static_cast<T>(__builtin_inff());
  if (sycl::isinf(r)) {
    r = sycl::copysign(std::numeric_limits<T>::max(), r);
  }
  for (int i = 0; i < 4 && sycl::isfinite(r); ++i) {
    const T up = sycl::nextafter(r, inf);
    const int above_up = side(r, gap(r, up));
    if (above_up > 0 || (above_up == 0 && odd(r))) {
      r = up;
      continue;
    }
    const T down = sycl::nextafter(r, -inf);
    const int above_down = side(r, gap(r, down));
    if (above_down < 0 || (above_down == 0 && odd(r))) {
      r = down;
      continue;
    }
    break;
  }
  return r;
}

TL_DEVICE int sign(double v) { return (v > 0.0) - (v < 0.0); }

// float x / y and sqrt(x): v - q is tested in double, where (q + h) * y and
// (q + h)^2 are exact; rounding any difference keeps its sign.
template <Round M> TL_DEVICE float div32(float x, float y) {
#pragma clang fp reassociate(off) contract(off)
  const double xd = widen(x), yd = widen(y);
  // A candidate from double, where float subnormals are not flushed.
  const float q = static_cast<float>(xd / yd);
  if (x == 0.0f || !sycl::isfinite(x) || y == 0.0f || !sycl::isfinite(y)) {
    return q;
  }
  auto side = [&](float r, double g) {
    const double m = widen(r) + g * 0.5;
    return sign(xd - m * yd) * (y < 0.0f ? -1 : 1);
  };
  const float r = nearest(q, side);
  if (sycl::isinf(r)) {
    return directed<M>(r, r > 0.0f ? -1.0 : 1.0);
  }
  return directed<M>(r, side(r, 0.0));
}

template <Round M> TL_DEVICE float sqrt32(float x) {
#pragma clang fp reassociate(off) contract(off)
  const double xd = widen(x);
  const float q = static_cast<float>(sycl::sqrt(xd));
  if (!(x > 0.0f) || !sycl::isfinite(x)) {
    return q;
  }
  auto side = [&](float r, double g) {
    const double m = widen(r) + g * 0.5;
    return sign(xd - m * m);
  };
  const float r = nearest(q, side);
  return directed<M>(r, side(r, 0.0));
}

// float64 x / y and sqrt(x): the residuals x - q * y and x - q * q are exact
// FMAs, and v - (q + g / 2) has the sign of x - q * y - g * y / 2 (over y's)
// and of x - q * q - q * g, the last (g / 2)^2 being below the residual's
// granularity. The residuals stay exact while the operands are well above
// the subnormals; smaller ones are scaled by powers of two, which a normal
// result undoes exactly.
// x / y for a quotient below 2^-1021, whose doubles are the multiples of
// 2^-1074: with x = x' * 2^ex and y = y' * 2^ey, x' and y' about 1, the
// quotient is n * 2^-1074 for n = (x' * 2^k) / y', k = ex - ey + 1074, an
// integer below 2^53 once rounded, which exact FMA residuals round.
template <Round M> TL_DEVICE double div64_tiny(double x, double y) {
#pragma clang fp reassociate(off) contract(off)
  const bool negative = sycl::signbit(x) != sycl::signbit(y);
  const int ex = sycl::ilogb(x), ey = sycl::ilogb(y);
  const int k = ex - ey + 1074;
  const double b = sycl::fabs(sycl::ldexp(y, -ey));
  // Rounding away from zero: up for a positive quotient, down for a
  // negative one.
  constexpr bool rz = M == Round::rz;
  const bool away =
      (M == Round::ru && !negative) || (M == Round::rd && negative);
  double n;
  if (k < -60) {
    // Below 2^-60 of the smallest subnormal: rounds to 0, or to it away from
    // zero.
    n = away ? 1.0 : 0.0;
  } else {
    const double a = sycl::fabs(sycl::ldexp(sycl::ldexp(x, -ex), k));
    n = sycl::floor(a / b);
    // Make a - n * b, exact as an FMA, lie in [0, b).
    for (int i = 0; i < 4 && sycl::fma(-n, b, a) < 0.0; ++i) {
      n -= 1.0;
    }
    for (int i = 0; i < 4 && sycl::fma(-(n + 1.0), b, a) >= 0.0; ++i) {
      n += 1.0;
    }
    const double rem = sycl::fma(-n, b, a);
    if (rem > 0.0) {
      if constexpr (M == Round::rn) {
        const double t = rem - 0.5 * b;
        if (t > 0.0 || (t == 0.0 && sycl::fmod(n, 2.0) != 0.0)) {
          n += 1.0;
        }
      } else if (!rz && away) {
        n += 1.0;
      }
    }
  }
  const double r = sycl::ldexp(n, -1074);
  return negative ? -r : r;
}

template <Round M> TL_DEVICE double div64(double x, double y) {
#pragma clang fp reassociate(off) contract(off)
  const double q = x / y;
  if (x == 0.0 || !sycl::isfinite(x) || y == 0.0 || !sycl::isfinite(y)) {
    return q;
  }
  // 2^-1021.5: quotients below it are taken on the subnormal grid.
  if (sycl::fabs(q) < 0x1.6a09e667f3bcdp-1022) {
    return div64_tiny<M>(x, y);
  }
  double scale = 1.0;
  if (sycl::fabs(x) < 0x1p-900) {
    x *= 0x1p200;
    scale = 0x1p-200;
  }
  if (sycl::fabs(y) < 0x1p-900) {
    y *= 0x1p200;
    scale *= 0x1p200;
  }
  auto side = [&](double r, double g) {
    return sign(sycl::fma(-r, y, x) - (g * y) * 0.5) * (y < 0.0 ? -1 : 1);
  };
  const double r = nearest(x / y, side);
  const double d =
      directed<M>(r, sycl::isinf(r) ? (r > 0.0 ? -1.0 : 1.0) : side(r, 0.0)) *
      scale;
  // Scaling is exact, so d is infinite only when the quotient overflows: an
  // infinite r is directed after scaling, toward the largest finite value
  // where the rounding mode asks for it.
  return sycl::isinf(d) ? directed<M>(d, d > 0.0 ? -1.0 : 1.0) : d;
}

template <Round M> TL_DEVICE double sqrt64(double x) {
#pragma clang fp reassociate(off) contract(off)
  const double q = sycl::sqrt(x);
  if (!(x > 0.0) || !sycl::isfinite(x)) {
    return q;
  }
  // sqrt(x * 2^256) = sqrt(x) * 2^128, exactly.
  const bool tiny = x < 0x1p-900;
  const double xs = tiny ? x * 0x1p256 : x;
  auto side = [&](double r, double g) {
    const double t = sycl::fma(-r, r, xs) - r * g;
    return g == 0.0 ? sign(t) : (t > 0.0 ? 1 : -1);
  };
  const double nearest_root = nearest(sycl::sqrt(xs), side);
  const double r = directed<M>(nearest_root, side(nearest_root, 0.0));
  return tiny ? r * 0x1p-128 : r;
}

// x + y and x * y for doubles: the sum's error is exact (TwoSum), and so is
// the product's (an FMA); for a product in the subnormal range, its sign is
// taken from operands scaled to about 1.
// The sign of x * y - p, for p the double nearest x * y.
TL_DEVICE double product_error_sign(double x, double y, double p) {
#pragma clang fp reassociate(off) contract(off)
  if (sycl::fabs(p) >= 0x1p-968 || x == 0.0 || y == 0.0) {
    return sycl::fma(x, y, -p);
  }
  const int ex = sycl::ilogb(x), ey = sycl::ilogb(y);
  return sycl::fma(sycl::ldexp(x, -ex), sycl::ldexp(y, -ey),
                   -sycl::ldexp(p, -ex - ey));
}

template <Round M> TL_DEVICE double add64(double x, double y) {
#pragma clang fp reassociate(off) contract(off)
  const double s = x + y;
  if constexpr (M == Round::rd) {
    if (s == 0.0 && sycl::signbit(x) != sycl::signbit(y)) {
      return -0.0;
    }
  }
  if (!sycl::isfinite(s)) {
    return directed<M>(s,
                       sycl::isinf(s) && sycl::isfinite(x) && sycl::isfinite(y)
                           ? (s > 0.0 ? -1.0 : 1.0)
                           : 0.0);
  }
  return directed<M>(s, two_sum_error(x, y, s));
}

template <Round M> TL_DEVICE double mul64(double x, double y) {
#pragma clang fp reassociate(off) contract(off)
  const double p = x * y;
  if (!sycl::isfinite(p)) {
    return directed<M>(p,
                       sycl::isinf(p) && sycl::isfinite(x) && sycl::isfinite(y)
                           ? (p > 0.0 ? -1.0 : 1.0)
                           : 0.0);
  }
  return directed<M>(p, product_error_sign(x, y, p));
}

// The exact sign of a + b + c + d: three passes of TwoSum over the terms
// leave them non-overlapping, so the largest non-zero one has the sum's
// sign.
TL_DEVICE double sum_sign(double a, double b, double c, double d) {
#pragma clang fp reassociate(off) contract(off)
  double t[4] = {a, b, c, d};
  for (int pass = 0; pass < 3; ++pass) {
    for (int i = 1; i < 4; ++i) {
      const double s = t[i] + t[i - 1];
      t[i - 1] = two_sum_error(t[i], t[i - 1], s);
      t[i] = s;
    }
  }
  for (int i = 3; i >= 0; --i) {
    if (t[i] != 0.0) {
      return t[i];
    }
  }
  return 0.0;
}

template <Round M> TL_DEVICE double fma64(double x, double y, double z) {
#pragma clang fp reassociate(off) contract(off)
  const double r = sycl::fma(x, y, z);
  if constexpr (M == Round::rn) {
    return r;
  } else {
    const double p = x * y;
    if (!sycl::isfinite(r) || !sycl::isfinite(p)) {
      return directed<M>(r, sycl::isinf(r) && sycl::isfinite(x) &&
                                    sycl::isfinite(y) && sycl::isfinite(z)
                                ? (r > 0.0 ? -1.0 : 1.0)
                                : 0.0);
    }
    double rem;
    if (sycl::fabs(p) >= 0x1p-968 || x == 0.0 || y == 0.0) {
      // x * y = p + e exactly; v - r = p + e + z - r.
      rem = sum_sign(p, sycl::fma(x, y, -p), z, -r);
    } else {
      // A product in the subnormal range: v - r = x * y + d, with d = z - r
      // exact. Its sign is d's when x * y is below every non-zero d, and
      // otherwise that of the sum scaled by 2^s, for x * y = x' * y' * 2^-s.
      const double d = z - r;
      const int ex = sycl::ilogb(x), ey = sycl::ilogb(y);
      const int s = -ex - ey;
      if (d == 0.0) {
        rem = (sycl::signbit(x) != sycl::signbit(y)) ? -1.0 : 1.0;
      } else if (s > 1080 || sycl::fabs(d) >= 0x1p-960) {
        rem = d;
      } else {
        const double xs = sycl::ldexp(x, -ex), ys = sycl::ldexp(y, -ey);
        const double ps = xs * ys;
        rem = sum_sign(ps, sycl::fma(xs, ys, -ps), sycl::ldexp(d, s), 0.0);
      }
    }
    if constexpr (M == Round::rd) {
      if (r == 0.0 && rem == 0.0 &&
          (sycl::signbit(x) != sycl::signbit(y)) !=
              static_cast<bool>(sycl::signbit(z))) {
        return -0.0;
      }
    }
    return directed<M>(r, rem);
  }
}

// The positive finite value one code above or below r.
template <typename T> TL_DEVICE T step(T r, bool up) {
  if constexpr (std::is_same_v<T, float>) {
    return __builtin_bit_cast(float,
                              __builtin_bit_cast(uint, r) + (up ? 1 : -1));
  } else if constexpr (std::is_same_v<T, half_t>) {
    return __builtin_bit_cast(
        half_t,
        static_cast<ushort>(__builtin_bit_cast(ushort, r) + (up ? 1 : -1)));
  } else {
    return bfloat16_t::from_bits(static_cast<uint16_t>(r.bits + (up ? 1 : -1)));
  }
}

// 1 / sqrt(x) rounded to nearest in T: a candidate from double, corrected by
// testing the exact sign of m * m * x - 1 at the midpoints m beside it.
template <typename T> TL_DEVICE T rsqrt(float x) {
#pragma clang fp reassociate(off) contract(off)
  const double xd = widen(x);
  T r = static_cast<T>(static_cast<float>(1.0 / sycl::sqrt(xd)));
  if (!(x > 0.0f) || !sycl::isfinite(x)) {
    return r;
  }
  for (int pass = 0; pass < 2; ++pass) {
    const double rd = widen(static_cast<float>(r));
    const T up = step(r, true);
    const double mu = (rd + widen(static_cast<float>(up))) * 0.5;
    if (sycl::fma(mu * mu, xd, -1.0) < 0.0) {
      r = up;
      continue;
    }
    const T down = step(r, false);
    const double md = (rd + widen(static_cast<float>(down))) * 0.5;
    if (sycl::fma(md * md, xd, -1.0) > 0.0) {
      r = down;
      continue;
    }
    break;
  }
  return r;
}

} // namespace ieee_detail

template <Round M, typename T> TL_DEVICE T ieee_add(T x, T y) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (std::is_same_v<T, float>) {
    return ieee_detail::add32<M>(x, y);
  } else if constexpr (std::is_same_v<T, double>) {
    return ieee_detail::add64<M>(x, y);
  } else {
    return static_cast<T>(
        ieee_detail::add32<M>(static_cast<float>(x), static_cast<float>(y)));
  }
}

template <Round M, typename T> TL_DEVICE T ieee_sub(T x, T y) {
  return ieee_add<M>(x, -y);
}

template <Round M, typename T> TL_DEVICE T ieee_mul(T x, T y) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (std::is_same_v<T, float>) {
    return ieee_detail::mul32<M>(x, y);
  } else if constexpr (std::is_same_v<T, double>) {
    return ieee_detail::mul64<M>(x, y);
  } else {
    return static_cast<T>(
        ieee_detail::mul32<M>(static_cast<float>(x), static_cast<float>(y)));
  }
}

template <Round M, typename T> TL_DEVICE T ieee_fmaf(T x, T y, T z) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (std::is_same_v<T, float>) {
    return ieee_detail::fma32<M>(x, y, z);
  } else if constexpr (std::is_same_v<T, double>) {
    return ieee_detail::fma64<M>(x, y, z);
  } else {
    return static_cast<T>(ieee_detail::fma32<M, true>(
        static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)));
  }
}

template <Round M, typename T> TL_DEVICE T ieee_fdiv(T x, T y) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (std::is_same_v<T, float>) {
    return ieee_detail::div32<M>(x, y);
  } else if constexpr (std::is_same_v<T, double>) {
    return ieee_detail::div64<M>(x, y);
  } else {
    return static_cast<T>(
        ieee_detail::div32<M>(static_cast<float>(x), static_cast<float>(y)));
  }
}

template <Round M, typename T> TL_DEVICE T ieee_frcp(T x) {
  return ieee_fdiv<M>(static_cast<T>(1.0f), x);
}

template <Round M, typename T> TL_DEVICE T ieee_fsqrt(T x) {
#pragma clang fp reassociate(off) contract(off)
  if constexpr (std::is_same_v<T, float>) {
    return ieee_detail::sqrt32<M>(x);
  } else if constexpr (std::is_same_v<T, double>) {
    return ieee_detail::sqrt64<M>(x);
  } else {
    return static_cast<T>(ieee_detail::sqrt32<M>(static_cast<float>(x)));
  }
}

template <Round M, typename T> TL_DEVICE T ieee_frsqrt(T x) {
  static_assert(M == Round::rn && !std::is_same_v<T, double>);
  return ieee_detail::rsqrt<T>(static_cast<float>(x));
}

namespace math_detail {
// Exact value of a float, a double, or a half or bfloat16 encoding, as a
// double; float32 subnormals (bfloat16's are) keep their value though BMG
// flushes them in conversions.
template <typename T> TL_DEVICE double exact(T v) {
  if constexpr (std::is_same_v<T, double>) {
    return v;
  } else {
    return ieee_detail::widen(static_cast<float>(v));
  }
}
template <typename T> TL_DEVICE bool nan_bits(T v) {
  using B = typename uint_of_size<sizeof(T)>::type;
  constexpr int kBits = 8 * sizeof(T);
  constexpr int kMantissa = std::is_same_v<T, half_t>       ? 10
                            : std::is_same_v<T, bfloat16_t> ? 7
                            : kBits == 32                   ? 23
                                                            : 52;
  constexpr B kMagnitude = static_cast<B>(~(B(1) << (kBits - 1)));
  constexpr B kInf = static_cast<B>(kMagnitude >> kMantissa << kMantissa);
  return (__builtin_bit_cast(B, v) & kMagnitude) > kInf;
}
} // namespace math_detail

// nextafter steps x's own encoding toward y, as CUDA's hnextafter: computing
// half or bfloat16 in float would step by a float ulp and round back to x.
// y may be wider; x == y (compared exactly) gives y converted to x's type.
template <typename T, typename U> TL_DEVICE T nextafter(T x, U y) {
  if constexpr (sizeof(T) == 2) {
    constexpr ushort kQuietNaN =
        std::is_same_v<T, half_t> ? ushort(0x7E00) : ushort(0x7FC0);
    if (math_detail::nan_bits(x) || math_detail::nan_bits(y)) {
      return __builtin_bit_cast(T, kQuietNaN);
    }
    const double wx = math_detail::exact(x), wy = math_detail::exact(y);
    if (wx == wy) {
      return static_cast<T>(y);
    }
    const bool up = wx < wy;
    const ushort bits = __builtin_bit_cast(ushort, x);
    ushort r;
    if ((bits & 0x7FFF) == 0) {
      r = up ? ushort(0x0001) : ushort(0x8001);
    } else {
      r = ((bits >> 15) == 0) == up ? ushort(bits + 1) : ushort(bits - 1);
    }
    return __builtin_bit_cast(T, r);
  } else {
    using C = typename math_compute_type<T>::type;
    return static_cast<T>(
        sycl::nextafter(static_cast<C>(x), static_cast<C>(y)));
  }
}

// T.clamp_symmetric: PTX min.NaN.xorsign.abs on the bits. The result is
// min(|x|, |limit|) with the sign of x XOR the sign of limit, so a positive
// limit clips x to [-limit, limit] keeping the sign of zero; either operand
// NaN gives the canonical NaN. Comparing magnitudes as integers keeps
// subnormals, which BMG's float32 compare would flush.
template <typename T> TL_DEVICE T clamp_symmetric(T x, T limit) {
  static_assert(sizeof(T) == 2 || sizeof(T) == 4);
  using B = typename uint_of_size<sizeof(T)>::type;
  constexpr B kSign = static_cast<B>(B(1) << (8 * sizeof(T) - 1));
  if (math_detail::nan_bits(x) || math_detail::nan_bits(limit)) {
    return __builtin_bit_cast(T, static_cast<B>(~kSign));
  }
  const B xb = __builtin_bit_cast(B, x), lb = __builtin_bit_cast(B, limit);
  const B xm = xb & static_cast<B>(~kSign), lm = lb & static_cast<B>(~kSign);
  const B sign = (xb ^ lb) & kSign;
  return __builtin_bit_cast(T, static_cast<B>((xm < lm ? xm : lm) | sign));
}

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

// Warp information, as CUDA's (cuda/intrin.h), from the linear thread index.
// The warp defaults to the sub-group, as it defaults to the 64-lane wavefront
// on HIP; a warp group to four warps.
TL_DEVICE int get_lane_idx(int warp_size = TL_XPU_SUB_GROUP_SIZE) {
  warp_size = warp_size > 0 ? warp_size : TL_XPU_SUB_GROUP_SIZE;
  return thread_linear_id() % warp_size;
}

TL_DEVICE int get_warp_idx(int warp_size = TL_XPU_SUB_GROUP_SIZE) {
  warp_size = warp_size > 0 ? warp_size : TL_XPU_SUB_GROUP_SIZE;
  return thread_linear_id() / warp_size;
}

TL_DEVICE int get_warp_idx_sync(int warp_size = TL_XPU_SUB_GROUP_SIZE) {
  return get_warp_idx(warp_size);
}

TL_DEVICE int get_warp_group_idx(int warp_size = TL_XPU_SUB_GROUP_SIZE,
                                 int warps_per_group = 4) {
  warp_size = warp_size > 0 ? warp_size : TL_XPU_SUB_GROUP_SIZE;
  warps_per_group = warps_per_group > 0 ? warps_per_group : 4;
  return thread_linear_id() / (warp_size * warps_per_group);
}

// T.shuffle_elect: true in one work-item per thread_extent of them, the
// first lane of every ceil(thread_extent / sub-group size)-th sub-group, as
// on CUDA; 0 elects work-item 0 of the work-group.
template <int thread_extent> TL_DEVICE bool shuffle_elect() {
  const int tid = thread_linear_id();
  if constexpr (thread_extent == 0) {
    return tid == 0;
  } else {
    static_assert(thread_extent > 0,
                  "shuffle_elect needs a thread extent >= 0");
    constexpr int sub_groups =
        (thread_extent + TL_XPU_SUB_GROUP_SIZE - 1) / TL_XPU_SUB_GROUP_SIZE;
    return tid % TL_XPU_SUB_GROUP_SIZE == 0 &&
           (tid / TL_XPU_SUB_GROUP_SIZE) % sub_groups == 0;
  }
}

// T.__ffs: the one-based position of the lowest set bit, 0 if none (CUDA's
// __ffs / __ffsll).
template <typename T> TL_DEVICE int ffs(T x) {
  static_assert(std::is_integral_v<T> && (sizeof(T) == 4 || sizeof(T) == 8));
  using U = std::make_unsigned_t<T>;
  const U u = static_cast<U>(x);
  return u == 0 ? 0 : static_cast<int>(sycl::ctz(u)) + 1;
}

// T.__fns: the position of the offset-th set bit of mask counting from bit
// base (included), upwards for a positive offset and downwards for a
// negative one; for 0, base if that bit is set. 0xFFFFFFFF if there is none
// (CUDA's __fns).
TL_DEVICE unsigned fns(unsigned mask, unsigned base, int offset) {
  constexpr unsigned kNone = 0xFFFFFFFFu;
  if (base > 31) {
    return kNone;
  }
  if (offset == 0) {
    return (mask >> base) & 1u ? base : kNone;
  }
  if (offset > 0) {
    unsigned m = mask & (~0u << base);
    for (int n = 1; n < offset && m != 0; ++n) {
      m &= m - 1; // drop the lowest set bit
    }
    return m != 0 ? static_cast<unsigned>(sycl::ctz(m)) : kNone;
  }
  unsigned m = mask & (~0u >> (31 - base));
  for (int n = -1; n > offset && m != 0; --n) {
    m &= ~(0x80000000u >> sycl::clz(m)); // drop the highest set bit
  }
  return m != 0 ? 31 - static_cast<unsigned>(sycl::clz(m)) : kNone;
}

// T.match_any_sync / T.match_all_sync over the sub-group, comparing values
// bit for bit: the lanes of mask whose value equals this lane's, and the
// lanes of mask if they all have the same value, else 0 (CUDA's
// __match_*_sync, whose lanes are those of a 32-lane warp).
template <typename T>
TL_DEVICE unsigned match_any_sync(unsigned mask, T value) {
  static_assert(sizeof(T) <= 8, "match_any_sync compares up to 64 bits");
  using U = std::conditional_t<
      sizeof(T) == 8, uint64_t,
      std::conditional_t<
          sizeof(T) == 4, uint32_t,
          std::conditional_t<sizeof(T) == 2, uint16_t, uint8_t>>>;
  const U v = __builtin_bit_cast(U, value);
  auto sg = sub_group();
  unsigned lanes = 0;
#pragma unroll
  for (int i = 0; i < TL_XPU_SUB_GROUP_SIZE; ++i) {
    if (sycl::select_from_group(sg, v, i) == v) {
      lanes |= 1u << i;
    }
  }
  return lanes & mask;
}

template <typename T>
TL_DEVICE unsigned match_all_sync(unsigned mask, T value) {
  constexpr unsigned kSubGroup = TL_XPU_SUB_GROUP_SIZE == 32
                                     ? 0xFFFFFFFFu
                                     : (1u << TL_XPU_SUB_GROUP_SIZE) - 1;
  mask &= kSubGroup;
  return match_any_sync(mask, value) == mask ? mask : 0u;
}

// T.ldg* / T.stg* / T.lds* / T.sts*: 32- to 256-bit loads and stores of
// raw bits (CUDA's copy.h). A predicated load that is off returns 0.
#define TL_XPU_LDST(BITS, TYPE)                                                \
  TL_DEVICE TYPE load_global_##BITS(const void *ptr) {                         \
    return *static_cast<const TYPE *>(ptr);                                    \
  }                                                                            \
  TL_DEVICE TYPE load_global_##BITS##_conditional(const void *ptr,             \
                                                  bool pred) {                 \
    return pred ? *static_cast<const TYPE *>(ptr) : TYPE{};                    \
  }                                                                            \
  TL_DEVICE TYPE load_shared_##BITS(const void *ptr) {                         \
    return *static_cast<const TYPE *>(ptr);                                    \
  }                                                                            \
  TL_DEVICE void store_global_##BITS(void *ptr, TYPE value) {                  \
    *static_cast<TYPE *>(ptr) = value;                                         \
  }                                                                            \
  TL_DEVICE void store_global_##BITS##_conditional(void *ptr, TYPE value,      \
                                                   bool pred) {                \
    if (pred) {                                                                \
      *static_cast<TYPE *>(ptr) = value;                                       \
    }                                                                          \
  }                                                                            \
  TL_DEVICE void store_shared_##BITS(void *ptr, TYPE value) {                  \
    *static_cast<TYPE *>(ptr) = value;                                         \
  }
TL_XPU_LDST(32, uint)
TL_XPU_LDST(64, uint2)
TL_XPU_LDST(128, uint4)
TL_XPU_LDST(256, uint8)
#undef TL_XPU_LDST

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

// int4 / uint4. In global and shared memory two values share a byte, the
// even element in the low nibble (as on CUDA). In registers, local arrays
// and T.alloc_var each value is a signed char (int4) or unsigned char
// (uint4), and an int4xN vector is a charN / ucharN: arithmetic, casts and
// comparisons are the native 8-bit ones, and codegen_xpu.cc packs and
// unpacks at the loads and stores of packed buffers.
typedef signed char char32 __attribute__((ext_vector_type(32)));
typedef unsigned char uchar32 __attribute__((ext_vector_type(32)));

namespace tl {
namespace detail {

template <bool S>
using nibble_t = std::conditional_t<S, signed char, unsigned char>;
template <bool S, int N>
using nibble_vec = nibble_t<S> __attribute__((ext_vector_type(N)));

// N / 2 bytes as one aligned scalar or vector, for packed vector accesses.
template <int B> struct int4_carrier;
template <> struct int4_carrier<1> {
  using type = unsigned char;
};
template <> struct int4_carrier<2> {
  using type = unsigned short;
};
template <> struct int4_carrier<4> {
  using type = unsigned int;
};
template <> struct int4_carrier<8> {
  using type = uint2;
};
template <> struct int4_carrier<16> {
  using type = uint4;
};

// The low four bits of v, sign-extended for int4.
template <bool S> TL_DEVICE nibble_t<S> nibble_extend(unsigned v) {
  if constexpr (S) {
    return static_cast<signed char>(static_cast<signed char>(v << 4) >> 4);
  } else {
    return static_cast<unsigned char>(v & 0xF);
  }
}

} // namespace detail

// A value wrapped to 4 bits, as a cast to int4 / uint4 does.
template <bool S, typename T> TL_DEVICE detail::nibble_t<S> int4_wrap(T v) {
  return detail::nibble_extend<S>(
      static_cast<unsigned>(static_cast<long long>(v)));
}
template <bool S, int N, typename V>
TL_DEVICE detail::nibble_vec<S, N> int4_wrap_vec(V v) {
  detail::nibble_vec<S, N> r;
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < N; ++i) {
    r[i] = detail::nibble_extend<S>(
        static_cast<unsigned>(static_cast<long long>(v[i])));
  }
  return r;
}

// Element i of a packed buffer.
template <bool S, typename I>
TL_DEVICE detail::nibble_t<S> int4_load(const void *p, I i) {
  const unsigned b = static_cast<const unsigned char *>(p)[i >> 1];
  return detail::nibble_extend<S>(b >> ((i & 1) * 4));
}

// Element i of a packed buffer = v. Two threads may store the two nibbles of
// one byte at once, so the byte is not rewritten whole: an atomic AND clears
// the nibble and an atomic OR sets it, in the aligned 32-bit word that holds
// it, and neither touches the other nibble's bits.
template <typename I, typename V> TL_DEVICE void int4_store(void *p, I i, V v) {
  const uintptr_t byte =
      reinterpret_cast<uintptr_t>(static_cast<unsigned char *>(p) + (i >> 1));
  auto *word = reinterpret_cast<uint32_t *>(byte & ~uintptr_t{3});
  const int shift =
      static_cast<int>(byte & 3) * 8 + static_cast<int>(i & 1) * 4;
  const uint32_t bits = (static_cast<uint32_t>(v) & 0xFu) << shift;
  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::generic_space>
      ref(*word);
  ref.fetch_and(~(0xFu << shift));
  ref.fetch_or(bits);
}

// The N bytes-as-nibbles of `c` (any N / 2-byte value) as an int4xN vector.
template <bool S, int N, typename C>
TL_DEVICE detail::nibble_vec<S, N> int4_unpack(const C &c) {
  static_assert(sizeof(C) * 2 == N, "N int4 values take N / 2 bytes");
  unsigned char b[N / 2];
  __builtin_memcpy(b, &c, sizeof(b));
  detail::nibble_vec<S, N> r;
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < N / 2; ++i) {
    r[2 * i] = detail::nibble_extend<S>(b[i]);
    r[2 * i + 1] = detail::nibble_extend<S>(b[i] >> 4);
  }
  return r;
}

// An int4xN vector packed into N / 2 bytes.
template <int N, typename V>
TL_DEVICE typename detail::int4_carrier<N / 2>::type int4_pack(const V &v) {
  unsigned char b[N / 2];
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < N / 2; ++i) {
    b[i] =
        static_cast<unsigned char>((static_cast<unsigned>(v[2 * i]) & 0xF) |
                                   (static_cast<unsigned>(v[2 * i + 1]) << 4));
  }
  typename detail::int4_carrier<N / 2>::type c;
  __builtin_memcpy(&c, b, sizeof(c));
  return c;
}

// Elements base .. base + N - 1 of a packed buffer, base a multiple of N:
// one aligned load or store of N / 2 bytes.
template <bool S, int N, typename I>
TL_DEVICE detail::nibble_vec<S, N> int4_load_vec(const void *p, I base) {
  using C = typename detail::int4_carrier<N / 2>::type;
  return int4_unpack<S, N>(*reinterpret_cast<const C *>(
      static_cast<const unsigned char *>(p) + (base >> 1)));
}
template <int N, typename I, typename V>
TL_DEVICE void int4_store_vec(void *p, I base, const V &v) {
  using C = typename detail::int4_carrier<N / 2>::type;
  *reinterpret_cast<C *>(static_cast<unsigned char *>(p) + (base >> 1)) =
      int4_pack<N>(v);
}

// T.ptx_cp_async: XPU has no asynchronous global-to-SLM copy, so the copy is
// done in place (as ROCm's cp_async_gs); commit and wait print nothing. N is
// the transfer size in bytes, a size cp.async takes (4, 8 or 16) or smaller.
template <int N> TL_DEVICE void cp_async_gs(void *dst, const void *src) {
  using C = typename detail::int4_carrier<N>::type;
  *static_cast<C *>(dst) = *static_cast<const C *>(src);
}
// With a false predicate the destination is zero-filled, as cp.async's
// src-size 0 form does.
template <int N>
TL_DEVICE void cp_async_gs_conditional(void *dst, const void *src, bool cond) {
  using C = typename detail::int4_carrier<N>::type;
  *static_cast<C *>(dst) = cond ? *static_cast<const C *>(src) : C{};
}

} // namespace tl
