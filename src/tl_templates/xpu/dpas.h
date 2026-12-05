// DPAS (XMX) matrix multiply-accumulate for TileLang's Intel XPU backend.
//
// One call computes C[8x16] += A[8x16] * B[16x16] for one sub-group of 16
// lanes, with 16-bit inputs (fp16 or bf16) and fp32 accumulation. It lowers to
// __spirv_SubgroupMatrixMultiplyAccumulateINTEL, which needs
// +SPV_INTEL_subgroup_matrix_multiply_accumulate (passed by
// tilelang/contrib/icpx.py).
//
// Fragment layout (Xe2, sub-group size 16), for lane l:
//   a[m] = A[m][l]   m = 0..7   (8 x 16-bit)
//   b[k] = B[k][l]   k = 0..15  (16 x 16-bit)
//   c[m] = C[m][l]   m = 0..7   (8 x fp32)
// The hardware wants B in VNNI form, two consecutive k per 32-bit word with
// the even k in the low half. On a little-endian device that is exactly b[]
// reinterpreted as eight 32-bit words, so no shuffling is needed.
#pragma once

#include "common.h"

// short8 / int8 / float8 are the ext_vector_type typedefs from common.h.
extern SYCL_EXTERNAL float8 __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
    int32_t, short8, int8, float8, int32_t) noexcept;

namespace tl {
namespace detail {

// Matrix operand flags of SPV_INTEL_subgroup_matrix_multiply_accumulate.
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

// c[0..7] += A * B for one 8x16x16 tile; see the layout above.
template <typename T>
TL_DEVICE void dpas_m8n16k16(float *c, const T *a, const T *b) {
  static_assert(sizeof(T) == 2, "DPAS inputs are 16-bit");
  short8 va;
  int8 vb;
  float8 vc;
  __builtin_memcpy(&va, a, sizeof(va));
  __builtin_memcpy(&vb, b, sizeof(vb));
  __builtin_memcpy(&vc, c, sizeof(vc));
  vc = __spirv_SubgroupMatrixMultiplyAccumulateINTEL(
      16, va, vb, vc, detail::dpas_operand_flags<T>());
  __builtin_memcpy(c, &vc, sizeof(vc));
}

// Same, with element offsets into per-thread arrays. The GEMM emitter uses
// this form: it passes each fragment's base pointer unchanged, because
// layout lowering rewrites pointer offsets into fragment buffers.
template <typename T>
TL_DEVICE void dpas_m8n16k16(float *c, int c_offset, const T *a, int a_offset,
                             const T *b, int b_offset) {
  dpas_m8n16k16(c + c_offset, a + a_offset, b + b_offset);
}

} // namespace tl
