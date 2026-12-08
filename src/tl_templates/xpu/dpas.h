// DPAS (XMX) matrix multiply-accumulate for TileLang's Intel XPU backend.
//
// One call computes C[8x16] += A[8x16] * B[16x16] for one sub-group of 16
// lanes, with 16-bit inputs (fp16 or bf16) and an fp32 accumulator, or an
// accumulator of the input type (fp16 += fp16 * fp16, bf16 += bf16 * bf16).
// int8 (K = 32) and tfloat32 (K = 8) variants follow at the end.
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

// int8: c[0..7] += A[8x32] * B[32x16] with int32 accumulation. For lane l:
//   a[2m + t] = A[m][2l + t]   m = 0..7, t = 0..1  (16 x int8)
//   b[k]      = B[k][l]        k = 0..31           (32 x int8)
//   c[m]      = C[m][l]        m = 0..7            (8 x int32)
// As for 16-bit inputs, the hardware's VNNI form of B (four consecutive k
// per 32-bit word) is b[] reinterpreted as eight words.
//
// A and B may also be passed packed, as eight int16 (two k per word) and
// eight int32 (four k per word) values with the same bytes. Packed staging
// arrays keep IGC from splitting every byte into its own register slice;
// offsets are in elements of the pointer's own type.
template <typename TA, typename TB>
TL_DEVICE void dpas_m8n16k32(int *c, int c_offset, const TA *a, int a_offset,
                             const TB *b, int b_offset) {
  static_assert(std::is_integral_v<TA> && std::is_integral_v<TB> &&
                    std::is_signed_v<TA> && std::is_signed_v<TB>,
                "int8 DPAS takes signed int8 (or packed int16/int32) inputs");
  short8 va;
  int8 vb;
  int8 vc;
  __builtin_memcpy(&va, a + a_offset, sizeof(va));
  __builtin_memcpy(&vb, b + b_offset, sizeof(vb));
  __builtin_memcpy(&vc, c + c_offset, sizeof(vc));
  constexpr int32_t flags =
      detail::kDpasMatrixAInt8 | detail::kDpasMatrixBInt8 |
      detail::kDpasMatrixASigned | detail::kDpasMatrixBSigned;
  vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(32, va, vb, vc, flags);
  __builtin_memcpy(c + c_offset, &vc, sizeof(vc));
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
