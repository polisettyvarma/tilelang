/*!
 * \file tl/xpu/op/builtin.h
 * \brief Intel XPU pass configuration keys.
 */

#ifndef TVM_TL_XPU_OP_BUILTIN_H_
#define TVM_TL_XPU_OP_BUILTIN_H_

#include "op/builtin.h"

namespace tvm {
namespace tl {

// How many K tiles ahead xpu.dpas prefetches global operands with 2D block
// prefetches; 0 disables prefetching. Read by
// tilelang/xpu/op/gemm/gemm_dpas.py.
static constexpr const char *kXPUPrefetchDistance = "tl.xpu_prefetch_distance";

} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_OP_BUILTIN_H_
