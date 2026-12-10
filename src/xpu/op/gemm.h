/*!
 * \file tl/xpu/op/gemm.h
 * \brief Intel XPU GEMM instruction selection, shared with XPU passes.
 */

#ifndef TVM_TL_XPU_OP_GEMM_H_
#define TVM_TL_XPU_OP_GEMM_H_

#include "op/gemm.h"

#include <string>

namespace tvm {
namespace tl {
namespace xpu {

/*!
 * \brief Whether tl.gemm `op` lowers to xpu.dpas (XMX) when the kernel has
 * `block_size` threads, rather than to scalar FMA.
 */
bool CanUseDpas(const GemmNode &op, int block_size, Target target);

/*! \brief tl.gemm_blockscaled on DPAS (src/xpu/op/gemm_blockscaled.cc); it
 * splits the tile among sub-groups as xpu.dpas does. Must match
 * GEMM_INST_XPU_DPAS_BLOCK_SCALED in
 * tilelang/xpu/op/gemm/gemm_dpas_blockscaled.py. */
constexpr const char *kXPUDPASBlockScaled = "xpu.dpas.blockscaled";

/*! \brief DpasRejection's answer for inputs DPAS never takes (fp32, fp64,
 * integers other than int8 / int4). */
constexpr const char *kNoDpasForm = "no DPAS form";

/*!
 * \brief Why tl.gemm `op` cannot use xpu.dpas: empty when it can,
 * kNoDpasForm when its dtypes have no DPAS instruction, otherwise the reason
 * (for the warning on the FMA fallback).
 */
std::string DpasRejection(const GemmNode &op, int block_size, Target target);

} // namespace xpu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_OP_GEMM_H_
