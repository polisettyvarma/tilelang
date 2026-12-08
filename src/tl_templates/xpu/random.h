// Random numbers for TileLang's Intel XPU backend: T.rng_init, T.rng_rand
// and T.rng_rand_float.
//
// A port of curand's Philox4x32-10 generator (curandStatePhilox4_32_10_t,
// the default of T.rng_init), so a kernel draws the same sequence as on
// CUDA: rng_init(seed, subsequence, offset) keys Philox with the seed and
// starts at block `subsequence` << 64 plus `offset` values, and each draw
// returns the next of the four words of the current block. Integers and
// uniform floats match curand bit for bit. Normals use curand's Box-Muller
// transform and its cache of the second value, with SYCL's sin / cos where
// curand uses __sincosf and sincospi, so they agree to a few ulps.
#pragma once

#include "common.h"

namespace tl {

struct philox_state {
  uint32_t ctr[4];
  uint32_t out[4];
  uint32_t key[2];
  uint32_t pos; // next word of `out`
  int normal_flag;
  float normal_extra;
  int normal_double_flag;
  double normal_double_extra;
};

namespace detail {

constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;
constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;

// curand_globals.h.
constexpr float kRand2Pow32Inv = 2.3283064e-10f;
constexpr float kRand2Pow32Inv2Pi = 2.3283064e-10f * 6.2831855f;
constexpr double kRand2Pow32InvDouble = 2.3283064365386963e-10;
constexpr double kRand2Pow53InvDouble = 1.1102230246251565e-16;

TL_DEVICE void philox_round(uint32_t c[4], uint32_t k0, uint32_t k1) {
  const uint64_t p0 = static_cast<uint64_t>(kPhiloxM0) * c[0];
  const uint64_t p1 = static_cast<uint64_t>(kPhiloxM1) * c[2];
  const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c[1] ^ k0;
  const uint32_t n2 = static_cast<uint32_t>(p0 >> 32) ^ c[3] ^ k1;
  c[1] = static_cast<uint32_t>(p1);
  c[3] = static_cast<uint32_t>(p0);
  c[0] = n0;
  c[2] = n2;
}

// out = Philox4x32-10(ctr, key).
TL_DEVICE void philox_refresh(philox_state &s) {
  uint32_t c[4] = {s.ctr[0], s.ctr[1], s.ctr[2], s.ctr[3]};
  uint32_t k0 = s.key[0];
  uint32_t k1 = s.key[1];
  TILELANG_PRAGMA_UNROLL
  for (int r = 0; r < 9; ++r) {
    philox_round(c, k0, k1);
    k0 += kPhiloxW0;
    k1 += kPhiloxW1;
  }
  philox_round(c, k0, k1);
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < 4; ++i) {
    s.out[i] = c[i];
  }
}

// Philox_State_Incr: the 128-bit counter += n.
TL_DEVICE void philox_incr(philox_state &s, uint64_t n) {
  const uint32_t nlo = static_cast<uint32_t>(n);
  uint32_t nhi = static_cast<uint32_t>(n >> 32);
  s.ctr[0] += nlo;
  if (s.ctr[0] < nlo) {
    ++nhi;
  }
  s.ctr[1] += nhi;
  if (nhi <= s.ctr[1]) {
    return;
  }
  if (++s.ctr[2] != 0) {
    return;
  }
  ++s.ctr[3];
}

// Philox_State_Incr_hi: the counter's upper 64 bits += n (n subsequences).
TL_DEVICE void philox_incr_hi(philox_state &s, uint64_t n) {
  const uint32_t nlo = static_cast<uint32_t>(n);
  const uint32_t nhi = static_cast<uint32_t>(n >> 32);
  s.ctr[2] += nlo;
  s.ctr[3] += nhi + (s.ctr[2] < nlo ? 1u : 0u);
}

// out[pos] without an indexed access, which would put the state in private
// memory.
TL_DEVICE uint32_t philox_word(const philox_state &s, uint32_t pos) {
  return pos == 3 ? s.out[3]
                  : (pos == 2 ? s.out[2] : (pos == 1 ? s.out[1] : s.out[0]));
}

TL_DEVICE float uniform_from(uint32_t x) {
  return static_cast<float>(x) * kRand2Pow32Inv + kRand2Pow32Inv / 2.0f;
}

TL_DEVICE double uniform_double_from(uint32_t x) {
  return static_cast<double>(x) * kRand2Pow32InvDouble + kRand2Pow32InvDouble;
}

// _curand_uniform_double_hq: 53 random bits from two words.
TL_DEVICE double uniform_double_hq(uint32_t x0, uint32_t x1) {
  const uint64_t z =
      static_cast<uint64_t>(x0) ^ (static_cast<uint64_t>(x1) << (53 - 32));
  return static_cast<double>(z) * kRand2Pow53InvDouble +
         kRand2Pow53InvDouble / 2.0;
}

// _curand_box_muller: a normal pair from two words.
TL_DEVICE float2 box_muller(uint32_t x, uint32_t y) {
  const float u =
      static_cast<float>(x) * kRand2Pow32Inv + kRand2Pow32Inv / 2.0f;
  const float v =
      static_cast<float>(y) * kRand2Pow32Inv2Pi + kRand2Pow32Inv2Pi / 2.0f;
  const float scale = sycl::sqrt(-2.0f * sycl::log(u));
  return float2{sycl::sin(v) * scale, sycl::cos(v) * scale};
}

// _curand_box_muller_double: a double normal pair from four words.
TL_DEVICE double2 box_muller_double(uint32_t x0, uint32_t x1, uint32_t y0,
                                    uint32_t y1) {
  const uint64_t zx =
      static_cast<uint64_t>(x0) ^ (static_cast<uint64_t>(x1) << (53 - 32));
  const double u = static_cast<double>(zx) * kRand2Pow53InvDouble +
                   kRand2Pow53InvDouble / 2.0;
  const uint64_t zy =
      static_cast<uint64_t>(y0) ^ (static_cast<uint64_t>(y1) << (53 - 32));
  const double v = static_cast<double>(zy) * (kRand2Pow53InvDouble * 2.0) +
                   kRand2Pow53InvDouble;
  const double scale = sycl::sqrt(-2.0 * sycl::log(u));
  return double2{sycl::sinpi(v) * scale, sycl::cospi(v) * scale};
}

} // namespace detail

// curand_init(seed, subsequence, offset, &state).
TL_DEVICE void rng_init(philox_state &s, uint64_t seed, uint64_t subsequence,
                        uint64_t offset) {
  s.ctr[0] = s.ctr[1] = s.ctr[2] = s.ctr[3] = 0;
  s.key[0] = static_cast<uint32_t>(seed);
  s.key[1] = static_cast<uint32_t>(seed >> 32);
  s.pos = 0;
  s.normal_flag = 0;
  s.normal_extra = 0.0f;
  s.normal_double_flag = 0;
  s.normal_double_extra = 0.0;
  // skipahead_sequence(subsequence), then skipahead(offset).
  detail::philox_incr_hi(s, subsequence);
  detail::philox_refresh(s);
  uint32_t pos = s.pos + static_cast<uint32_t>(offset & 3);
  uint64_t blocks = offset >> 2;
  if (pos > 3) {
    blocks += 1;
    pos -= 4;
  }
  s.pos = pos;
  detail::philox_incr(s, blocks);
  detail::philox_refresh(s);
}

// curand(&state).
TL_DEVICE uint32_t rng_rand(philox_state &s) {
  const uint32_t ret = detail::philox_word(s, s.pos);
  if (++s.pos == 4) {
    s.pos = 0;
    detail::philox_incr(s, 1);
    detail::philox_refresh(s);
  }
  return ret;
}

// curand_uniform / curand_uniform_double: in (0, 1].
TL_DEVICE float rng_uniform(philox_state &s) {
  return detail::uniform_from(rng_rand(s));
}
TL_DEVICE double rng_uniform_double(philox_state &s) {
  return detail::uniform_double_from(rng_rand(s));
}

// curand_normal / curand_normal_double: every other call returns the second
// value of the previous pair.
TL_DEVICE float rng_normal(philox_state &s) {
  if (s.normal_flag != 1) {
    const uint32_t x = rng_rand(s);
    const uint32_t y = rng_rand(s);
    const float2 v = detail::box_muller(x, y);
    s.normal_extra = v[1];
    s.normal_flag = 1;
    return v[0];
  }
  s.normal_flag = 0;
  return s.normal_extra;
}

// The four words of curand4: the next four draws.
TL_DEVICE uint4 rng_rand4(philox_state &s) {
  const uint32_t x = rng_rand(s);
  const uint32_t y = rng_rand(s);
  const uint32_t z = rng_rand(s);
  const uint32_t w = rng_rand(s);
  return uint4{x, y, z, w};
}

TL_DEVICE double rng_normal_double(philox_state &s) {
  if (s.normal_double_flag != 1) {
    const uint4 x = rng_rand4(s);
    const double2 v = detail::box_muller_double(x[0], x[1], x[2], x[3]);
    s.normal_double_extra = v[1];
    s.normal_double_flag = 1;
    return v[0];
  }
  s.normal_double_flag = 0;
  return s.normal_double_extra;
}

// curand's vector forms, which vectorized loops use. The normal ones draw
// fresh pairs and leave the scalar cache alone, and the double ones take
// 53-bit samples from whole blocks: they are not the scalar forms repeated.
TL_DEVICE float4 rng_uniform4(philox_state &s) {
  const uint4 x = rng_rand4(s);
  return float4{detail::uniform_from(x[0]), detail::uniform_from(x[1]),
                detail::uniform_from(x[2]), detail::uniform_from(x[3])};
}
TL_DEVICE float2 rng_normal2(philox_state &s) {
  const uint32_t x = rng_rand(s);
  const uint32_t y = rng_rand(s);
  return detail::box_muller(x, y);
}
TL_DEVICE float4 rng_normal4(philox_state &s) {
  const uint4 x = rng_rand4(s);
  const float2 a = detail::box_muller(x[0], x[1]);
  const float2 b = detail::box_muller(x[2], x[3]);
  return float4{a[0], a[1], b[0], b[1]};
}
TL_DEVICE double2 rng_uniform2_double(philox_state &s) {
  const uint4 x = rng_rand4(s);
  return double2{detail::uniform_double_hq(x[0], x[1]),
                 detail::uniform_double_hq(x[2], x[3])};
}
TL_DEVICE double2 rng_normal2_double(philox_state &s) {
  const uint4 x = rng_rand4(s);
  return detail::box_muller_double(x[0], x[1], x[2], x[3]);
}

} // namespace tl
