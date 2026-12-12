#pragma once

// CUDA device spellings for helper source brought in with T.import_source
// and for CUDA intrinsics called by name with T.call_extern. Included last,
// after every SYCL header, so that `__device__` and `__forceinline__` cannot
// reach them. Inline PTX (asm) has no counterpart and does not compile.

#include "common.h"

#include <math.h>

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ __attribute__((always_inline)) inline
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif

// CUDA's warp is the sub-group here: 32 lanes in kernels without GEMMs,
// 16 in GEMM kernels unless thread_warp_size=32.
constexpr int warpSize = TL_XPU_SUB_GROUP_SIZE;

// CUDA's min / max overloads (C math covers fminf / fmaxf).
using sycl::max;
using sycl::min;

// --- Integer intrinsics --------------------------------------------------

TL_DEVICE int __mulhi(int x, int y) { return sycl::mul_hi(x, y); }
TL_DEVICE unsigned int __umulhi(unsigned int x, unsigned int y) {
  return sycl::mul_hi(x, y);
}
TL_DEVICE long long __mul64hi(long long x, long long y) {
  return sycl::mul_hi(x, y);
}
TL_DEVICE unsigned long long __umul64hi(unsigned long long x,
                                        unsigned long long y) {
  return sycl::mul_hi(x, y);
}
TL_DEVICE int __popc(unsigned int x) { return sycl::popcount(x); }
TL_DEVICE int __popcll(unsigned long long x) {
  return static_cast<int>(sycl::popcount(x));
}
TL_DEVICE int __clz(int x) { return sycl::clz(x); }
TL_DEVICE int __clzll(long long x) { return static_cast<int>(sycl::clz(x)); }
TL_DEVICE unsigned int __brev(unsigned int x) {
  return __builtin_bitreverse32(x);
}
TL_DEVICE unsigned long long __brevll(unsigned long long x) {
  return __builtin_bitreverse64(x);
}
// Byte n of the result is byte (s >> 4n) & 7 of the eight bytes y:x.
TL_DEVICE unsigned int __byte_perm(unsigned int x, unsigned int y,
                                   unsigned int s) {
  unsigned long long bytes = (static_cast<unsigned long long>(y) << 32) | x;
  unsigned int r = 0;
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    unsigned int sel = (s >> (4 * n)) & 7u;
    r |= static_cast<unsigned int>((bytes >> (8 * sel)) & 0xffu) << (8 * n);
  }
  return r;
}

// --- Reinterpretation ------------------------------------------------------

TL_DEVICE int __float_as_int(float x) { return sycl::bit_cast<int>(x); }
TL_DEVICE unsigned int __float_as_uint(float x) {
  return sycl::bit_cast<unsigned int>(x);
}
TL_DEVICE float __int_as_float(int x) { return sycl::bit_cast<float>(x); }
TL_DEVICE float __uint_as_float(unsigned int x) {
  return sycl::bit_cast<float>(x);
}
TL_DEVICE long long __double_as_longlong(double x) {
  return sycl::bit_cast<long long>(x);
}
TL_DEVICE double __longlong_as_double(long long x) {
  return sycl::bit_cast<double>(x);
}

// --- Fast float32 math: approximations, as CUDA's are --------------------

TL_DEVICE float __fdividef(float x, float y) {
  return sycl::native::divide(x, y);
}
TL_DEVICE float __expf(float x) { return sycl::native::exp(x); }
TL_DEVICE float __exp10f(float x) { return sycl::native::exp10(x); }
TL_DEVICE float __logf(float x) { return sycl::native::log(x); }
TL_DEVICE float __log2f(float x) { return sycl::native::log2(x); }
TL_DEVICE float __log10f(float x) { return sycl::native::log10(x); }
TL_DEVICE float __sinf(float x) { return sycl::native::sin(x); }
TL_DEVICE float __cosf(float x) { return sycl::native::cos(x); }
TL_DEVICE float __tanf(float x) { return sycl::native::tan(x); }
TL_DEVICE float __powf(float x, float y) { return sycl::native::powr(x, y); }
// [0, 1], NaN to 0.
TL_DEVICE float __saturatef(float x) {
  return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f;
}

// --- Warp (sub-group) functions ------------------------------------------
//
// `mask` is ignored: a sub-group runs its lanes together. CUDA code assumes
// 32-lane warps, so these need a 32-lane sub-group.

// Dependent on T, so that only a call in a 16-lane kernel fails.
#define TL_CUDA_WARP_32(T)                                                     \
  static_assert(                                                               \
      sizeof(T) == 0 || TL_XPU_SUB_GROUP_SIZE == 32,                           \
      "CUDA warp functions assume 32-lane warps; compile the kernel "          \
      "with 32-lane sub-groups (thread_warp_size=32)")

template <typename T>
TL_DEVICE T __shfl_sync(unsigned mask, T var, int src_lane,
                        int width = warpSize) {
  TL_CUDA_WARP_32(T);
  return tl::shfl(var, src_lane, width);
}
template <typename T>
TL_DEVICE T __shfl_xor_sync(unsigned mask, T var, int lane_mask,
                            int width = warpSize) {
  TL_CUDA_WARP_32(T);
  return tl::shfl_xor(var, lane_mask, width);
}
template <typename T>
TL_DEVICE T __shfl_down_sync(unsigned mask, T var, unsigned delta,
                             int width = warpSize) {
  TL_CUDA_WARP_32(T);
  return tl::shfl_down(var, static_cast<int>(delta), width);
}
template <typename T>
TL_DEVICE T __shfl_up_sync(unsigned mask, T var, unsigned delta,
                           int width = warpSize) {
  TL_CUDA_WARP_32(T);
  return tl::shfl_up(var, static_cast<int>(delta), width);
}
template <typename P> TL_DEVICE int __any_sync(unsigned mask, P pred) {
  TL_CUDA_WARP_32(P);
  return tl::any_sync(static_cast<bool>(pred));
}
template <typename P> TL_DEVICE int __all_sync(unsigned mask, P pred) {
  TL_CUDA_WARP_32(P);
  return tl::all_sync(static_cast<bool>(pred));
}
TL_DEVICE void __syncwarp(unsigned mask = 0xffffffffu) {
  sycl::group_barrier(tl::sub_group());
}

#undef TL_CUDA_WARP_32
