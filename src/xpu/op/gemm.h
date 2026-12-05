/*!
 * \file tl/xpu/op/gemm.h
 * \brief Intel XPU GEMM instruction selection, shared with XPU passes.
 */

#ifndef TVM_TL_XPU_OP_GEMM_H_
#define TVM_TL_XPU_OP_GEMM_H_

#include "op/gemm.h"

namespace tvm {
namespace tl {
namespace xpu {

/*!
 * \brief Whether tl.gemm `op` lowers to xpu.dpas (XMX) when the kernel has
 * `block_size` threads, rather than to scalar FMA.
 */
bool CanUseDpas(const GemmNode &op, int block_size, Target target);

} // namespace xpu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_OP_GEMM_H_
