/*!
 * \file tl/xpu/op/reduce.h
 * \brief Helpers shared by the Intel XPU reduce and finalize_reducer lowering.
 */

#ifndef TVM_TL_XPU_OP_REDUCE_H_
#define TVM_TL_XPU_OP_REDUCE_H_

#include <tvm/ir/expr.h>
#include <tvm/target/target.h>

#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace xpu {

/*!
 * \brief The all_threads argument of tl::AllReduce (tl_templates/xpu/reduce.h).
 *
 * The steps of an AllReduce that cross sub-groups synchronize with an Xe2
 * named barrier over the participating work-items, as CUDA's use bar.sync
 * with a thread count. A work-group barrier would be wrong when those
 * work-items are a guarded sub-range of the work-group: the others never
 * reach it. A reduction within one sub-group has no barrier and gets 0.
 */
inline PrimExpr AllReduceBarrierThreads(int reducing_threads,
                                        PrimExpr all_threads, Target target) {
  if (reducing_threads <= TargetXPUGetSubGroupSize(target)) {
    return Integer(0);
  }
  return all_threads;
}

} // namespace xpu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_OP_REDUCE_H_
