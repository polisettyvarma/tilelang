/*!
 * \file tl/xpu/op/reduce.cc
 * \brief Intel XPU implementation for tl.reduce AllReduce lowering.
 */

#include "backend/common/op/reduce.h"

#include "xpu/op/reduce.h"
#include "xpu/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace xpu {

struct Reduce : backend::ReduceLowerer<Reduce> {
  static bool AllReduceNeedsWorkspace(int reducing_threads, int,
                                      Target target) {
    // tl::AllReduce exchanges through shared local memory only when a step
    // crosses a sub-group; within a sub-group it uses sub-group shuffles.
    return reducing_threads > TargetXPUGetSubGroupSize(target);
  }

  // Cross-sub-group steps use a named barrier over the participating range
  // (see AllReduceBarrierThreads).
  static bool UsesPartialBarrier(int reducing_threads, Target target) {
    return reducing_threads > TargetXPUGetSubGroupSize(target);
  }

  // tl::max_nan / tl::min_nan (tl_templates/xpu/common.h).
  static bool SupportsFp16Bf16NanReduce(Target) { return true; }

  static int GetPreferredVectorizedSize(const ReduceOpNode &, Target) {
    return 1;
  }

  static std::string MakeBatchAllReduce(std::string reducer,
                                        int reducing_threads, int scale,
                                        PrimExpr thread_offset,
                                        PrimExpr all_threads, int batch,
                                        int workspace_stride, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ", "
       << AllReduceBarrierThreads(reducing_threads, all_threads, target) << ", "
       << batch << ", " << workspace_stride << ">::run_batch";
    return ss.str();
  }

  static std::string MakeScalarAllReduce(std::string reducer,
                                         int reducing_threads, int scale,
                                         PrimExpr thread_offset,
                                         PrimExpr all_threads, Target target) {
    std::stringstream ss;
    ss << "tl::AllReduce<" << reducer << ", " << reducing_threads << ", "
       << scale << ", " << thread_offset << ", "
       << AllReduceBarrierThreads(reducing_threads, all_threads, target)
       << ">::run";
    return ss.str();
  }
};

} // namespace xpu

namespace {

bool RegisterXPUReduce() {
  RegisterReduceImpl(ReduceImpl{
      "xpu.Reduce",
      TargetIsXPU,
      xpu::Reduce::Lower,
  });
  return true;
}

const bool xpu_reduce_registered = RegisterXPUReduce();

} // namespace

} // namespace tl
} // namespace tvm
