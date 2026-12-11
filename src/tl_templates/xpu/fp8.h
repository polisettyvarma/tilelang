// 8-bit and 4-bit floats for TileLang's Intel XPU backend: float8_e4m3fn
// (and float8_e4m3, which CUDA's backend also treats as e4m3fn),
// float8_e5m2, float8_e8m0fnu and float4_e2m1fn.
//
// BMG has no fp8 conversion instructions, so the conversions are software,
// with the results of CUDA's backend (cutlass float_e4m3_t / float_e5m2_t /
// float_ue8m0_t / float_e2m1_t): float to e4m3, e5m2 and e2m1 rounds to
// nearest even and saturates to the largest finite value (inf included);
// NaN becomes 0x7f for e4m3 and e5m2 and the largest value carrying the sign
// for e2m1, which has no NaN; float to e8m0 rounds towards +inf, and NaN and
// inf become 0xff. Every value converts to float exactly. Arithmetic goes
// through float, like bfloat16_t (common.h).
//
// fp4 values take one byte each here (in registers and local arrays); in
// global and shared memory they are packed two per byte like int4, and the
// codegen moves them through the tl::int4_* helpers of common.h.
#pragma once

#include "common.h"

namespace tl {
namespace detail {

TL_DEVICE uint32_t f32_bits(float f) { return __builtin_bit_cast(uint32_t, f); }
TL_DEVICE float f32_from_bits(uint32_t b) {
  return __builtin_bit_cast(float, b);
}

// float to a format of M mantissa bits and exponent bias B whose largest
// finite magnitude has code kMax, rounding to nearest even and saturating;
// NaN becomes `nan` (the sign is ORed in when nan_signed).
template <int M, int B, uint8_t kMax, uint8_t nan, bool nan_signed>
TL_DEVICE uint8_t f32_to_small_float(float f) {
  const uint32_t u = f32_bits(f);
  const uint32_t a = u & 0x7fffffffu;
  // The largest finite value as a float: exponent and mantissa of kMax.
  constexpr int kE = kMax >> M;
  constexpr uint32_t kMaxF32 =
      (static_cast<uint32_t>(kE - B + 127) << 23) |
      (static_cast<uint32_t>(kMax & ((1 << M) - 1)) << (23 - M));
  // The sign bit sits just above the code's magnitude bits.
  constexpr int kBits = []() {
    int b = 0;
    while ((1 << b) <= kMax) {
      ++b;
    }
    return b;
  }();
  const uint8_t sign = static_cast<uint8_t>((u >> 31) << kBits);
  if (a > 0x7f800000u) {
    return nan_signed ? static_cast<uint8_t>(sign | nan) : nan;
  }
  // Saturate: anything above the largest finite value (inf included) rounds
  // to it or overflows, and both give it.
  if (a >= kMaxF32) {
    return static_cast<uint8_t>(sign | kMax);
  }
  // Below the smallest normal, a multiple of the subnormal step: scaling by
  // a power of two is exact, and rint rounds to nearest even.
  constexpr uint32_t kMinNormalF32 = static_cast<uint32_t>(1 - B + 127) << 23;
  if (a < kMinNormalF32) {
    // 2^(B - 1 + M), as a float.
    constexpr float kScale = static_cast<float>(1u << (B - 1 + M));
    const float q = sycl::rint(f32_from_bits(a) * kScale);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
  }
  // Normal: drop 23 - M mantissa bits, rounding to nearest even, and rebias.
  constexpr int kShift = 23 - M;
  const uint32_t r =
      (a + ((1u << (kShift - 1)) - 1) + ((a >> kShift) & 1)) >> kShift;
  return static_cast<uint8_t>(
      sign | static_cast<uint8_t>(r - (static_cast<uint32_t>(127 - B) << M)));
}

// A code of E exponent bits, M mantissa bits and bias B (sign above them) as
// a float, exactly. Codes with every exponent bit set are left to the caller.
template <int E, int M, int B> TL_DEVICE float small_float_to_f32(uint32_t c) {
  const uint32_t sign = ((c >> (E + M)) & 1u) << 31;
  const uint32_t e = (c >> M) & ((1u << E) - 1);
  const uint32_t m = c & ((1u << M) - 1);
  if (e == 0) {
    // m * 2^(1 - B - M)
    constexpr float kStep = 1.0f / static_cast<float>(1u << (B - 1 + M));
    return f32_from_bits(sign | f32_bits(static_cast<float>(m) * kStep));
  }
  return f32_from_bits(sign | ((e - B + 127) << 23) | (m << (23 - M)));
}

} // namespace detail

TL_DEVICE uint8_t f32_to_e4m3(float f) {
  return detail::f32_to_small_float<3, 7, 0x7e, 0x7f, false>(f);
}
TL_DEVICE uint8_t f32_to_e5m2(float f) {
  return detail::f32_to_small_float<2, 15, 0x7b, 0x7f, false>(f);
}
TL_DEVICE uint8_t f32_to_e2m1(float f) {
  return detail::f32_to_small_float<1, 1, 0x7, 0x7, true>(f);
}
// cutlass float_ue8m0_t: the exponent, rounded up unless the value is a power
// of two, at most 0xfe; values up to 2^-127 give 0; the sign is ignored.
TL_DEVICE uint8_t f32_to_e8m0(float f) {
  const uint32_t u = detail::f32_bits(f);
  const uint32_t exp = (u >> 23) & 0xff;
  const uint32_t mant = u & 0x7fffff;
  if (exp == 0xff) {
    return 0xff;
  }
  if (mant > 0 && exp != 0xfe && !(exp == 0 && mant <= 0x400000)) {
    return static_cast<uint8_t>(exp + 1);
  }
  return static_cast<uint8_t>(exp);
}

// T.cast(float32 -> float8_e4m3fn / float8_e5m2 / float4_e2m1fn, round="rs"),
// as PTX cvt.rs.satfinite.{e4m3x4,e5m2x4,e2m1x4}.f32: 16 random bits are
// added to the 16 highest mantissa bits the conversion drops (the rest are
// dropped), and a carry out of them rounds away from zero; subnormals of the
// destination take the bits below their last place the same way. Values
// above the largest finite one (inf included) saturate to it, keeping the
// sign; NaN becomes 0x7f for e4m3 and e5m2 and +6 (0x7) for e2m1, which has
// no NaN.
//
// PTX's rbits word feeds the four lanes of one conversion {a, b, e, f}, a
// pair at a time. fp8: bits 31-16 are a's and b's random bits, bits 15-0 e's
// and f's. fp4: bytes 31-24 and 15-8 are a's and b's, bytes 23-16 and 7-0
// e's and f's (the first byte the high one). TileLang puts lane i of each
// group of four in f, e, b, a, so kHigh (the a / b bits) is lanes 2 and 3
// (CUDA's codegen; a scalar or 2-lane cast takes the e / f bits).
namespace detail {

template <int M, int B, uint8_t kMax, uint8_t kNan>
TL_DEVICE uint8_t f32_to_small_float_rs(float f, uint32_t r) {
  const uint32_t u = f32_bits(f);
  const uint32_t a = u & 0x7fffffffu;
  constexpr int kE = kMax >> M;
  constexpr uint32_t kMaxF32 =
      (static_cast<uint32_t>(kE - B + 127) << 23) |
      (static_cast<uint32_t>(kMax & ((1 << M) - 1)) << (23 - M));
  constexpr int kBits = []() {
    int b = 0;
    while ((1 << b) <= kMax) {
      ++b;
    }
    return b;
  }();
  if (a > 0x7f800000u) {
    return kNan;
  }
  const uint8_t sign = static_cast<uint8_t>((u >> 31) << kBits);
  if (a >= kMaxF32) {
    return static_cast<uint8_t>(sign | kMax);
  }
  r &= 0xffffu;
  const uint32_t e = a >> 23;
  uint32_t code;
  if (e >= static_cast<uint32_t>(128 - B)) {
    // Normal: rebias the exponent, keep the M mantissa bits and the 16
    // below them, add the random bits and drop those 16.
    constexpr int kDrop = 23 - M - 16;
    code = (((a - (static_cast<uint32_t>(127 - B) << 23)) >> kDrop) + r) >> 16;
  } else {
    // In units of 2^-16 of the smallest subnormal, 2^(1 - B - M); a carry
    // into 1 << M gives the smallest normal. A float subnormal (e == 0) has
    // the exponent of 1 and no implicit bit.
    const uint32_t ee = e == 0 ? 1u : e;
    const uint32_t shift = static_cast<uint32_t>(135 - B - M) - ee;
    const uint32_t mantissa = (a & 0x7fffffu) | (e == 0 ? 0u : 0x800000u);
    const uint32_t scaled = shift < 32u ? mantissa >> shift : 0u;
    code = (scaled + r) >> 16;
  }
  return static_cast<uint8_t>(sign | (code > kMax ? kMax : code));
}

} // namespace detail

template <bool kHigh>
TL_DEVICE uint8_t f32_to_e4m3_rs(float f, uint32_t rbits) {
  return detail::f32_to_small_float_rs<3, 7, 0x7e, 0x7f>(f, kHigh ? rbits >> 16
                                                                  : rbits);
}
template <bool kHigh>
TL_DEVICE uint8_t f32_to_e5m2_rs(float f, uint32_t rbits) {
  return detail::f32_to_small_float_rs<2, 15, 0x7b, 0x7f>(f, kHigh ? rbits >> 16
                                                                   : rbits);
}
template <bool kHigh>
TL_DEVICE uint8_t f32_to_e2m1_rs(float f, uint32_t rbits) {
  const uint32_t r = kHigh ? ((rbits >> 16) & 0xff00u) | ((rbits >> 8) & 0xffu)
                           : ((rbits >> 8) & 0xff00u) | (rbits & 0xffu);
  return detail::f32_to_small_float_rs<1, 1, 0x7, 0x7>(f, r);
}

TL_DEVICE float e4m3_to_f32(uint8_t c) {
  if ((c & 0x7f) == 0x7f) {
    return detail::f32_from_bits(0x7fc00000u | (uint32_t(c >> 7) << 31));
  }
  return detail::small_float_to_f32<4, 3, 7>(c);
}
TL_DEVICE float e5m2_to_f32(uint8_t c) {
  if ((c & 0x7c) == 0x7c) {
    const uint32_t sign = uint32_t(c >> 7) << 31;
    return detail::f32_from_bits(sign | ((c & 3) ? 0x7fc00000u : 0x7f800000u));
  }
  return detail::small_float_to_f32<5, 2, 15>(c);
}
TL_DEVICE float e2m1_to_f32(uint8_t c) {
  return detail::small_float_to_f32<2, 1, 1>(c & 0xf);
}
TL_DEVICE float e8m0_to_f32(uint8_t c) {
  if (c == 0xff) {
    return detail::f32_from_bits(0x7fc00000u);
  }
  // 2^(c - 127); 2^-127 is the float subnormal 0x00400000.
  return detail::f32_from_bits(c == 0 ? 0x00400000u : uint32_t(c) << 23);
}

} // namespace tl

// One struct per format: the code in `bits`, converted from any arithmetic
// value through float and to float implicitly.
#define TL_XPU_SMALL_FLOAT(Name, to_bits, from_bits_fn)                        \
  struct Name {                                                                \
    uint8_t bits;                                                              \
    Name() = default;                                                          \
    TL_DEVICE explicit Name(float v) : bits(tl::to_bits(v)) {}                 \
    TL_DEVICE explicit Name(double v)                                          \
        : Name(tl::detail::float_round_to_odd(v)) {}                           \
    TL_DEVICE explicit Name(half_t v) : Name(static_cast<float>(v)) {}         \
    TL_DEVICE explicit Name(bfloat16_t v) : Name(static_cast<float>(v)) {}     \
    TL_DEVICE explicit Name(int v)                                             \
        : Name(tl::detail::float_round_to_odd(v)) {}                           \
    TL_DEVICE explicit Name(unsigned v)                                        \
        : Name(tl::detail::float_round_to_odd(v)) {}                           \
    TL_DEVICE explicit Name(int64_t v)                                         \
        : Name(tl::detail::float_round_to_odd(v)) {}                           \
    TL_DEVICE explicit Name(uint64_t v)                                        \
        : Name(tl::detail::float_round_to_odd(v)) {}                           \
    TL_DEVICE explicit Name(signed char v) : Name(static_cast<float>(v)) {}    \
    TL_DEVICE explicit Name(unsigned char v) : Name(static_cast<float>(v)) {}  \
    TL_DEVICE explicit Name(short v) : Name(static_cast<float>(v)) {}          \
    TL_DEVICE explicit Name(unsigned short v) : Name(static_cast<float>(v)) {} \
    TL_DEVICE explicit Name(bool v) : Name(static_cast<float>(v)) {}           \
    TL_DEVICE operator float() const { return tl::from_bits_fn(bits); }        \
    TL_DEVICE explicit operator half_t() const {                               \
      return half_t(static_cast<float>(*this));                                \
    }                                                                          \
    TL_DEVICE explicit operator bfloat16_t() const {                           \
      return bfloat16_t(static_cast<float>(*this));                            \
    }                                                                          \
    static TL_DEVICE Name from_bits(uint8_t b) {                               \
      Name r;                                                                  \
      r.bits = b;                                                              \
      return r;                                                                \
    }                                                                          \
    template <typename T> TL_DEVICE Name &operator+=(T rhs) {                  \
      return *this = Name(float(*this) + float(rhs));                          \
    }                                                                          \
    template <typename T> TL_DEVICE Name &operator-=(T rhs) {                  \
      return *this = Name(float(*this) - float(rhs));                          \
    }                                                                          \
    template <typename T> TL_DEVICE Name &operator*=(T rhs) {                  \
      return *this = Name(float(*this) * float(rhs));                          \
    }                                                                          \
    template <typename T> TL_DEVICE Name &operator/=(T rhs) {                  \
      return *this = Name(float(*this) / float(rhs));                          \
    }                                                                          \
  };                                                                           \
  TL_DEVICE Name operator+(Name a, Name b) {                                   \
    return Name(float(a) + float(b));                                          \
  }                                                                            \
  TL_DEVICE Name operator-(Name a, Name b) {                                   \
    return Name(float(a) - float(b));                                          \
  }                                                                            \
  TL_DEVICE Name operator*(Name a, Name b) {                                   \
    return Name(float(a) * float(b));                                          \
  }                                                                            \
  TL_DEVICE Name operator/(Name a, Name b) {                                   \
    return Name(float(a) / float(b));                                          \
  }                                                                            \
  TL_DEVICE Name operator-(Name a) { return Name(-float(a)); }                 \
  TL_DEVICE bool operator<(Name a, Name b) { return float(a) < float(b); }     \
  TL_DEVICE bool operator<=(Name a, Name b) { return float(a) <= float(b); }   \
  TL_DEVICE bool operator>(Name a, Name b) { return float(a) > float(b); }     \
  TL_DEVICE bool operator>=(Name a, Name b) { return float(a) >= float(b); }   \
  TL_DEVICE bool operator==(Name a, Name b) { return float(a) == float(b); }   \
  TL_DEVICE bool operator!=(Name a, Name b) { return float(a) != float(b); }

TL_XPU_SMALL_FLOAT(fp8_e4_t, f32_to_e4m3, e4m3_to_f32)
TL_XPU_SMALL_FLOAT(fp8_e5_t, f32_to_e5m2, e5m2_to_f32)
TL_XPU_SMALL_FLOAT(fp8_e8_t, f32_to_e8m0, e8m0_to_f32)
TL_XPU_SMALL_FLOAT(fp4_e2_t, f32_to_e2m1, e2m1_to_f32)
#undef TL_XPU_SMALL_FLOAT

// Vectors are plain aggregates, like bfloat16xN; arithmetic goes lane by
// lane through float.
template <typename T, int N> struct alignas(N >= 16 ? 16 : N) small_float_vec {
  T data[N];
  TL_DEVICE T &operator[](int i) { return data[i]; }
  TL_DEVICE const T &operator[](int i) const { return data[i]; }
};

#define TL_XPU_SMALL_FLOAT_VEC_OP(OP)                                          \
  template <typename T, int N>                                                 \
  TL_DEVICE small_float_vec<T, N> operator OP(                                 \
      const small_float_vec<T, N> &a, const small_float_vec<T, N> &b) {        \
    small_float_vec<T, N> r;                                                   \
    TILELANG_PRAGMA_UNROLL                                                     \
    for (int i = 0; i < N; ++i) {                                              \
      r[i] = a[i] OP b[i];                                                     \
    }                                                                          \
    return r;                                                                  \
  }
TL_XPU_SMALL_FLOAT_VEC_OP(+)
TL_XPU_SMALL_FLOAT_VEC_OP(-)
TL_XPU_SMALL_FLOAT_VEC_OP(*)
TL_XPU_SMALL_FLOAT_VEC_OP(/)
#undef TL_XPU_SMALL_FLOAT_VEC_OP

#define TL_XPU_SMALL_FLOAT_VECS(T, prefix)                                     \
  typedef small_float_vec<T, 2> prefix##2;                                     \
  typedef small_float_vec<T, 4> prefix##4;                                     \
  typedef small_float_vec<T, 8> prefix##8;                                     \
  typedef small_float_vec<T, 16> prefix##16;                                   \
  typedef small_float_vec<T, 32> prefix##32;
TL_XPU_SMALL_FLOAT_VECS(fp8_e4_t, fp8_e4x)
TL_XPU_SMALL_FLOAT_VECS(fp8_e5_t, fp8_e5x)
TL_XPU_SMALL_FLOAT_VECS(fp8_e8_t, fp8_e8x)
TL_XPU_SMALL_FLOAT_VECS(fp4_e2_t, fp4_e2x)
#undef TL_XPU_SMALL_FLOAT_VECS
