/*!
 * \file tl/xpu/op/finalize_reducer.cc
 * \brief Intel XPU implementation for tl.finalize_reducer AllReduce lowering.
 */

#include "backend/common/op/finalize_reducer.h"

#include "xpu/op/reduce.h"
#include "xpu/target_utils.h"

#include <sstream>

namespace tvm {
namespace tl {

using namespace tirx;

namespace xpu {

struct FinalizeReducer : backend::FinalizeReducerLowerer<FinalizeReducer> {
  static int WarpSize(Target target) {
    return TargetXPUGetSubGroupSize(target);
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

bool RegisterXPUFinalizeReducer() {
  RegisterFinalizeReducerImpl(FinalizeReducerImpl{
      "xpu.FinalizeReducer",
      TargetIsXPU,
      xpu::FinalizeReducer::Lower,
  });
  return true;
}

const bool xpu_finalize_reducer_registered = RegisterXPUFinalizeReducer();

} // namespace

} // namespace tl
} // namespace tvm
