// DPAS (XMX) matrix multiply-accumulate for TileLang's Intel XPU backend.
//
// One call computes C[8x16] += A[8x16] * B[16x16] for one sub-group of 16
// lanes, with 16-bit inputs (fp16 or bf16) and an fp32 accumulator, or an
// accumulator of the input type (fp16 += fp16 * fp16, bf16 += bf16 * bf16).
// int8 (K = 32), int4 (K = 64) and tfloat32 (K = 8) variants follow at the
// end.
// It lowers to __spirv_SubgroupMatrixMultiplyAccumulateINTEL, which needs
// +SPV_INTEL_subgroup_matrix_multiply_accumulate (passed by
// tilelang/contrib/icpx.py).
//
// Fragment layout (Xe2, sub-group size 16), for lane l:
//   a[m] = A[m][l]   m = 0..7   (8 x 16-bit)
//   b[k] = B[k][l]   k = 0..15  (16 x 16-bit)
//   c[m] = C[m][l]   m = 0..7   (8 x fp32, or 8 x the 16-bit input type)
// The hardware wants B in VNNI form, two consecutive k per 32-bit word with
// the even k in the low half. On a little-endian device that is exactly b[]
// reinterpreted as eight 32-bit words, so no shuffling is needed.
#pragma once

#include "common.h"

// short8 / int8 / float8 are the ext_vector_type typedefs from common.h.
extern SYCL_EXTERNAL float8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, short8, int8, float8, int32_t) noexcept;
extern SYCL_EXTERNAL int8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, short8, int8, int8, int32_t) noexcept;
extern SYCL_EXTERNAL half8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, short8, int8, half8, int32_t) noexcept;
// tf32 inputs travel as fp32 values.
extern SYCL_EXTERNAL float8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, float4, float8, float8, int32_t) noexcept;
// bf16 accumulators travel as their raw bits (as in OpenCL's builtins).
extern SYCL_EXTERNAL short8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, short8, int8, short8, int32_t) noexcept;

namespace tl {
namespace detail {

// Matrix operand flags of SPV_INTEL_subgroup_matrix_multiply_accumulate.
constexpr int32_t kDpasMatrixASigned = 0x1;
constexpr int32_t kDpasMatrixBSigned = 0x2;
constexpr int32_t kDpasMatrixCBf16 = 0x4;
constexpr int32_t kDpasMatrixResultBf16 = 0x8;
constexpr int32_t kDpasMatrixAInt8 = 0x10;
constexpr int32_t kDpasMatrixBInt8 = 0x20;
constexpr int32_t kDpasMatrixAInt4 = 0x40;
constexpr int32_t kDpasMatrixBInt4 = 0x80;
constexpr int32_t kDpasMatrixATf32 = 0x100;
constexpr int32_t kDpasMatrixBTf32 = 0x200;
constexpr int32_t kDpasMatrixAFp16 = 0x400;
constexpr int32_t kDpasMatrixBFp16 = 0x800;
constexpr int32_t kDpasMatrixABf16 = 0x1000;
constexpr int32_t kDpasMatrixBBf16 = 0x2000;

template <typename T> constexpr int32_t dpas_operand_flags() {
  if constexpr (std::is_same_v<T, half_t>) {
    return kDpasMatrixAFp16 | kDpasMatrixBFp16;
  } else {
    static_assert(std::is_same_v<T, bfloat16_t>,
                  "DPAS supports fp16 and bf16 inputs");
    return kDpasMatrixABf16 | kDpasMatrixBBf16;
  }
}

} // namespace detail

// c[0..7] += A * B for one 8x16x16 tile; see the layout above. TC is float,
// or T itself for a 16-bit accumulator. Operands move with memcpy, never by
// element: icpx miscompiles element access of a _Float16 vector returned by
// the builtin (every element reads as element 0).
template <typename T, typename TC>
TL_DEVICE void dpas_m8n16k16(TC *c, const T *a, const T *b) {
  static_assert(sizeof(T) == 2, "DPAS inputs are 16-bit");
  static_assert(std::is_same_v<TC, float> || std::is_same_v<TC, T>,
                "DPAS accumulates fp16/bf16 in fp32 or in the input type");
  short8 va;
  int8 vb;
  __builtin_memcpy(&va, a, sizeof(va));
  __builtin_memcpy(&vb, b, sizeof(vb));
  constexpr int32_t flags = detail::dpas_operand_flags<T>();
  if constexpr (std::is_same_v<TC, float>) {
    float8 vc;
    __builtin_memcpy(&vc, c, sizeof(vc));
    vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, va, vb, vc, flags);
    __builtin_memcpy(c, &vc, sizeof(vc));
  } else if constexpr (std::is_same_v<T, half_t>) {
    half8 vc;
    __builtin_memcpy(&vc, c, sizeof(vc));
    vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, va, vb, vc, flags);
    __builtin_memcpy(c, &vc, sizeof(vc));
  } else {
    short8 vc;
    __builtin_memcpy(&vc, c, sizeof(vc));
    vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
        16, va, vb, vc,
        flags | detail::kDpasMatrixCBf16 | detail::kDpasMatrixResultBf16);
    __builtin_memcpy(c, &vc, sizeof(vc));
  }
}

// Same, with element offsets into per-thread arrays. The GEMM emitter uses
// this form: it passes each fragment's base pointer unchanged, because
// layout lowering rewrites pointer offsets into fragment buffers.
template <typename T, typename TC>
TL_DEVICE void dpas_m8n16k16(TC *c, int c_offset, const T *a, int a_offset,
                             const T *b, int b_offset) {
  dpas_m8n16k16(c + c_offset, a + a_offset, b + b_offset);
}

// int8 (uint8 with kSigned false): c[0..7] += A[8x32] * B[32x16] with int32
// accumulation. For lane l:
//   a[2m + t] = A[m][2l + t]   m = 0..7, t = 0..1  (16 x int8)
//   b[k]      = B[k][l]        k = 0..31           (32 x int8)
//   c[m]      = C[m][l]        m = 0..7            (8 x int32)
// As for 16-bit inputs, the hardware's VNNI form of B (four consecutive k
// per 32-bit word) is b[] reinterpreted as eight words.
//
// A and B may also be passed packed, as eight int16 (two k per word) and
// eight int32 (four k per word) values with the same bytes. Packed staging
// arrays keep IGC from splitting every byte into its own register slice;
// offsets are in elements of the pointer's own type. kSigned selects the
// operands' signedness, not the pointer types: packed words are int16/int32
// either way.
template <bool kSigned = true, typename TA, typename TB>
TL_DEVICE void dpas_m8n16k32(int *c, int c_offset, const TA *a, int a_offset,
                             const TB *b, int b_offset) {
  static_assert(std::is_integral_v<TA> && std::is_integral_v<TB>,
                "8-bit integer DPAS takes int8 / uint8 (or packed int16/int32) "
                "inputs");
  short8 va;
  int8 vb;
  int8 vc;
  __builtin_memcpy(&va, a + a_offset, sizeof(va));
  __builtin_memcpy(&vb, b + b_offset, sizeof(vb));
  __builtin_memcpy(&vc, c + c_offset, sizeof(vc));
  constexpr int32_t flags =
      detail::kDpasMatrixAInt8 | detail::kDpasMatrixBInt8 |
      (kSigned ? detail::kDpasMatrixASigned | detail::kDpasMatrixBSigned : 0);
  vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, va, vb, vc, flags);
  __builtin_memcpy(c + c_offset, &vc, sizeof(vc));
}

// int4: c[0..7] += A[8x64] * B[64x16] with int32 accumulation, as for int8
// with twice the K per register (IGC emits dpas with :s4 operands). For
// lane l, with the even K in the low nibble:
//   a[m] = A[m][4l] | A[m][4l + 1] << 4 | ... | A[m][4l + 3] << 12
//                                            m = 0..7  (8 x int16)
//   b[q] = B[8q][l] | ... | B[8q + 7][l] << 28  q = 0..7  (8 x int32)
//   c[m] = C[m][l]                              m = 0..7  (8 x int32)
// These are the bytes of a packed int4 tile (two values per byte, the even
// element low, as TileLang stores int4 buffers): row m of A, and column l
// of B read along K, i.e. a row of B^T.
TL_DEVICE void dpas_m8n16k64(int *c, int c_offset, const short *a, int a_offset,
                             const int *b, int b_offset) {
  short8 va;
  int8 vb;
  int8 vc;
  __builtin_memcpy(&va, a + a_offset, sizeof(va));
  __builtin_memcpy(&vb, b + b_offset, sizeof(vb));
  __builtin_memcpy(&vc, c + c_offset, sizeof(vc));
  constexpr int32_t flags =
      detail::kDpasMatrixAInt4 | detail::kDpasMatrixBInt4 |
      detail::kDpasMatrixASigned | detail::kDpasMatrixBSigned;
  vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(64, va, vb, vc, flags);
  __builtin_memcpy(c + c_offset, &vc, sizeof(vc));
}

namespace detail {

// Two fp16 values from the fp8 bytes in bytes 1 and 3 of `w` (bytes 0 and 2
// are ignored): e5m2 is the top byte of fp16; e4m3 is rebiased as Triton
// does on Intel GPUs (Fp8E4M3Nv_to_Fp16Pairs, in its 32-bit form): put the
// exponent and mantissa in place, turn the NaN codes 0x7f / 0xff into NaN
// with a carry into the top exponent bit, and multiply by 2^8 (exact; e4m3
// subnormals become normal fp16). On whole words, IGC emits one instruction
// per step; on 16-bit vectors it splits each into strided halves and moves.
//
// Without the multiply (kTimes256 false) the values are exactly 2^-8 times
// the e4m3 ones, its subnormals fp16 subnormals, which DPAS keeps: the
// multiply and the moves around it are about half the conversion's
// instructions, so a GEMM scales its accumulator by 2^16 instead
// (dpas_scale_accumulator).
template <bool E4M3, bool kTimes256 = true>
TL_DEVICE uint32_t fp8_high_bytes_to_half2(uint32_t w) {
  if constexpr (!E4M3) {
    return w & 0xFF00FF00u;
  } else {
    typedef _Float16 half2v __attribute__((ext_vector_type(2)));
    // The mask also drops what the shift brings in from bytes 0 and 2.
    const uint32_t em = (w >> 1) & 0x3F803F80u;
    const uint32_t nan = (em + 0x00800080u) & 0x40004000u;
    const uint32_t bits = (w & 0x80008000u) | em | nan;
    if constexpr (!kTimes256) {
      return bits;
    } else {
      const half2v h =
          __builtin_bit_cast(half2v, bits) * static_cast<_Float16>(256.0f);
      return __builtin_bit_cast(uint32_t, h);
    }
  }
}

} // namespace detail

// fp8 (e4m3, or e5m2 with E4M3 false) operands for two fp16 DPAS per 32 K.
// They are loaded packed as for int8 (dpas_m8n16k32): an A tile as
// a[m] = A[m][2l] | A[m][2l + 1] << 8 (8 x int16), a B tile as
// b[q] = B[4q][l] | ... | B[4q + 3][l] << 24 (8 x int32). K is a sum, so the
// first DPAS takes the even K of the 32 and the second the odd ones: these
// write each tile as two fp16 operands, A's from the low and high byte of
// every a[m], B's from bytes 0, 2 and 1, 3 of every b[q], which are the fp16
// VNNI words of those K. BMG has no fp8 DPAS.
// kTimes256 false gives e4m3 values 2^-8 times too small (see
// fp8_high_bytes_to_half2).
template <bool E4M3, bool kTimes256 = true>
TL_DEVICE void fp8_a_to_half(half_t *dst, int dst_offset, const short *src,
                             int src_offset) {
  uint32_t w[4], h[8];
  __builtin_memcpy(w, src + src_offset, sizeof(w));
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < 4; ++i) {
    h[i] = detail::fp8_high_bytes_to_half2<E4M3, kTimes256>(w[i] << 8);
    h[4 + i] = detail::fp8_high_bytes_to_half2<E4M3, kTimes256>(w[i]);
  }
  __builtin_memcpy(dst + dst_offset, h, sizeof(h));
}
template <bool E4M3, bool kTimes256 = true>
TL_DEVICE void fp8_b_to_half(half_t *dst, int dst_offset, const int *src,
                             int src_offset) {
  uint32_t w[8], h[16];
  __builtin_memcpy(w, src + src_offset, sizeof(w));
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < 8; ++i) {
    h[i] = detail::fp8_high_bytes_to_half2<E4M3, kTimes256>(w[i] << 8);
    h[8 + i] = detail::fp8_high_bytes_to_half2<E4M3, kTimes256>(w[i]);
  }
  __builtin_memcpy(dst + dst_offset, h, sizeof(h));
}

// Multiply n accumulator values from c + c_offset by s, a power of two: a
// GEMM on e4m3 operands converted without their 2^8 (kTimes256 false) takes
// its accumulator to 2^-16 times before its DPAS and back after.
TL_DEVICE void dpas_scale_accumulator(float *c, int c_offset, int n, float s) {
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < n; ++i) {
    c[c_offset + i] *= s;
  }
}

namespace detail {

typedef _Float16 fp4_half2 __attribute__((ext_vector_type(2)));

// Two fp16 values from the e2m1 codes in bits 12-15 and 28-31 of `w` (the
// other bits are ignored). An arithmetic shift right by 3 of each 16-bit half
// keeps the sign at bit 15 and moves the exponent / mantissa bits to bits
// 9-11; masking gives fp16 values 2^-14 times the e2m1 ones (codes 0 and 1
// subnormal), which one multiply by 2^14 makes exact.
TL_DEVICE fp4_half2 fp4_top_codes_to_half2(uint32_t w) {
  typedef short short2v __attribute__((ext_vector_type(2)));
  const short2v bits =
      (__builtin_bit_cast(short2v, w) >> 3) & static_cast<short>(0x8E00);
  return __builtin_bit_cast(fp4_half2, bits) * static_cast<_Float16>(16384.0f);
}

// The 4 values of nibble j and nibble k of both 16-bit halves of `w`, as
// (low j, low k) and (high j, high k).
template <int J, int K>
TL_DEVICE void fp4_nibble_pairs(uint32_t w, uint32_t *lo, uint32_t *hi) {
  const fp4_half2 a = fp4_top_codes_to_half2(w << (12 - 4 * J));
  const fp4_half2 b = fp4_top_codes_to_half2(w << (12 - 4 * K));
  *lo = __builtin_bit_cast(uint32_t, __builtin_shufflevector(a, b, 0, 2));
  *hi = __builtin_bit_cast(uint32_t, __builtin_shufflevector(a, b, 1, 3));
}

} // namespace detail

// The 4-bit code of an fp4 (e2m1) value, for packing staged operands.
template <typename T> TL_DEVICE uint32_t small_float_code(T v) {
  return v.bits;
}

// fp4 (e2m1) operands for two fp16 DPAS per 32 K, as for fp8 with half the
// bytes. They are loaded packed, two values per byte with the even K low:
// an A tile as a[m] = A[m][2l] | A[m][2l + 1] << 4 (8 bytes), a B tile as
// b[u] = B[8u][l] | ... | B[8u + 7][l] << 28 (4 x int32). The first DPAS
// takes the even K, the second the odd ones, as for fp8: A's operands are
// the low and high nibble of every a[m]; B's VNNI word w of DPAS s holds
// K 4w + s and 4w + 2 + s, nibbles 4 (w % 2) + s and that + 2 of b[w / 2].
// Every e2m1 value is exact in fp16.
TL_DEVICE void fp4_a_to_half(half_t *dst, int dst_offset, const uint8_t *src,
                             int src_offset) {
  uint32_t w[2], h[8];
  __builtin_memcpy(w, src + src_offset, sizeof(w));
  TILELANG_PRAGMA_UNROLL
  for (int i = 0; i < 2; ++i) {
    // Rows 4i .. 4i + 3 are bytes 0 .. 3 of w[i]: in each 16-bit half the
    // even row's nibbles are nibbles 0 (even K) and 1, the odd row's 2 and 3.
    detail::fp4_nibble_pairs<0, 2>(w[i], &h[2 * i], &h[2 * i + 1]);
    detail::fp4_nibble_pairs<1, 3>(w[i], &h[4 + 2 * i], &h[5 + 2 * i]);
  }
  __builtin_memcpy(dst + dst_offset, h, sizeof(h));
}
TL_DEVICE void fp4_b_to_half(half_t *dst, int dst_offset, const int *src,
                             int src_offset) {
  uint32_t w[4], h[16];
  __builtin_memcpy(w, src + src_offset, sizeof(w));
  TILELANG_PRAGMA_UNROLL
  for (int u = 0; u < 4; ++u) {
    // VNNI words 2u and 2u + 1 of DPAS s are nibbles s and s + 2 of the low
    // and the high half of w[u].
    detail::fp4_nibble_pairs<0, 2>(w[u], &h[2 * u], &h[2 * u + 1]);
    detail::fp4_nibble_pairs<1, 3>(w[u], &h[8 + 2 * u], &h[9 + 2 * u]);
  }
  __builtin_memcpy(dst + dst_offset, h, sizeof(h));
}

// Block-scaled GEMM (tl.gemm_blockscaled): the value of an e8m0 scale code,
// 2^(code - 127), NaN for 0xFF, as CUDA's block-scaled MMA reads it.
TL_DEVICE float e8m0_scale(uint32_t code) {
  code &= 0xFFu;
  const uint32_t bits =
      code == 0xFFu ? 0x7FC00000u : (code == 0u ? 0x00400000u : code << 23);
  return __builtin_bit_cast(float, bits);
}

// c[m] += sa(row0 + m) * sb * p[m] for a DPAS C tile, and p[m] = 0: one
// scale segment's fp32 partial products, times the rows' A scales and the
// lane's column B scale. The sub-group's row scales are spread over its
// lanes, sa(r) = sa[r / 16] of lane r % 16, and broadcast as needed: every
// lane holding all of them took registers that made large tiles spill.
TL_DEVICE void dpas_scale_accumulate(float *c, int c_offset, float *p,
                                     int p_offset, const float *sa, int row0,
                                     float sb) {
  const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  TILELANG_PRAGMA_UNROLL
  for (int m = 0; m < 8; ++m) {
    const float s =
        sycl::group_broadcast(sg, sa[(row0 + m) / 16], (row0 + m) % 16);
    c[c_offset + m] += (s * sb) * p[p_offset + m];
    p[p_offset + m] = 0.0f;
  }
}

// One fp8 / fp4 DPAS tile pair of a block-scaled GEMM: the two fp16 DPAS of
// a 32-K step (operands a + a_step and b + b_step for the second) into a
// fresh accumulator, then c[m] += sa(row0 + m) * sb * that.
TL_DEVICE void dpas_m8n16k32_converted_scaled(float *c, int c_offset,
                                              const half_t *a, int a_offset,
                                              int a_step, const half_t *b,
                                              int b_offset, int b_step,
                                              const float *sa, int row0,
                                              float sb) {
  float p[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  dpas_m8n16k16(p, 0, a, a_offset, b, b_offset);
  dpas_m8n16k16(p, 0, a, a_offset + a_step, b, b_offset + b_step);
  dpas_scale_accumulate(c, c_offset, p, 0, sa, row0, sb);
}

// nvfp4 block-scaled GEMM: e4m3 scales applied to the converted fp16 fp4
// operands, which stay exact (|e2m1| <= 6 times e4m3 <= 448, at most 5
// significant bits, nothing below 2^-10).
//
// An e4m3 scale code as fp16, exactly: exponent and mantissa shifted to
// fp16's place and multiplied by 2^8 to rebias, subnormals included. CUDA's
// ue4m3 (kSigned false) ignores bit 7; 0x7F is NaN.
template <bool kSigned> TL_DEVICE half_t e4m3_scale_half(uint32_t code) {
  const uint32_t magnitude = code & 0x7Fu;
  uint16_t bits = static_cast<uint16_t>(magnitude << 7);
  if (kSigned) {
    bits |= static_cast<uint16_t>((code & 0x80u) << 8);
  }
  _Float16 h =
      __builtin_bit_cast(_Float16, bits) * static_cast<_Float16>(256.0f);
  if (magnitude == 0x7Fu) {
    h = __builtin_nanf16("");
  }
  return __builtin_bit_cast(half_t, h);
}

// A tile converted by fp4_a_to_half (rows 0-7 of the first DPAS's K, then
// of the second's) times its rows' scales. Lane l holds K 2l and 2l + 1 of
// the 32-K step, in 16-K block l / 8; `mine` is the scale of row l % 8 in
// block l / 8, so lane l takes row r's from lane 8 (l / 8) + r: one load and
// decode per lane rather than eight.
TL_DEVICE void fp4_scale_a_half(half_t *a, int a_offset, half_t mine) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const bool second = (sg.get_local_linear_id() & 8) != 0;
  // Broadcasts from fixed lanes (uniform), then a per-lane choice: a
  // lane-dependent shuffle became indirect register moves (16.4 -> 10.9
  // TFLOPS).
  auto row_scale = [&](int r) {
    const half_t lo = sycl::group_broadcast(sg, mine, r);
    const half_t hi = sycl::group_broadcast(sg, mine, 8 + r);
    return second ? hi : lo;
  };
  TILELANG_PRAGMA_UNROLL
  for (int r = 0; r < 8; r += 2) {
    const h2 scale{row_scale(r), row_scale(r + 1)};
    TILELANG_PRAGMA_UNROLL
    for (int pass = 0; pass < 2; ++pass) {
      h2 v;
      __builtin_memcpy(&v, a + a_offset + 8 * pass + r, sizeof(v));
      v *= scale;
      __builtin_memcpy(a + a_offset + 8 * pass + r, &v, sizeof(v));
    }
  }
}

// A B tile converted by fp4_b_to_half (16 halves per DPAS: VNNI word w holds
// K 4w + s and 4w + 2 + s of DPAS s) times the lane's column scales of the
// step's two 16-K blocks: words 0-3 take s0, words 4-7 s1.
TL_DEVICE void fp4_scale_b_half(half_t *b, int b_offset, half_t s0, half_t s1) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const _Float16 f0 = s0, f1 = s1;
  TILELANG_PRAGMA_UNROLL
  for (int w = 0; w < 16; ++w) {
    // Word w % 8 of DPAS w / 8.
    const _Float16 f = (w % 8) < 4 ? f0 : f1;
    h2 v;
    __builtin_memcpy(&v, b + b_offset + 2 * w, sizeof(v));
    v *= h2{f, f};
    __builtin_memcpy(b + b_offset + 2 * w, &v, sizeof(v));
  }
}

// tfloat32: c[0..7] += A[8x8] * B[8x16] with fp32 accumulation. The inputs
// are fp32 values; the hardware keeps their top 19 bits (sign, exponent and
// 10 mantissa bits), truncating, as mma.sync does on CUDA. For lane l:
//   a[j] = A[2j + l / 8][l % 8]   j = 0..3  (4 x fp32: lanes 0-7 hold the
//                                            even rows, lanes 8-15 the odd)
//   b[k] = B[k][l]                k = 0..7  (8 x fp32, no VNNI packing)
//   c[m] = C[m][l]                m = 0..7  (8 x fp32)
// A is what a 2D block load of 8-element (32-byte) rows, or a sub-group
// block read of a row-major 8 x 8 tile, gives each lane.
TL_DEVICE void dpas_m8n16k8(float *c, int c_offset, const float *a,
                            int a_offset, const float *b, int b_offset) {
  float4 va;
  float8 vb;
  float8 vc;
  __builtin_memcpy(&va, a + a_offset, sizeof(va));
  __builtin_memcpy(&vb, b + b_offset, sizeof(vb));
  __builtin_memcpy(&vc, c + c_offset, sizeof(vc));
  vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
      8, va, vb, vc, detail::kDpasMatrixATf32 | detail::kDpasMatrixBTf32);
  __builtin_memcpy(c + c_offset, &vc, sizeof(vc));
}

} // namespace tl
