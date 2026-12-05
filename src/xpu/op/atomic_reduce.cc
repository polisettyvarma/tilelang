/*!
 * \file tl/xpu/op/atomic_reduce.cc
 * \brief Intel XPU implementation for tl.atomicmax/tl.atomicmin lowering.
 */
#include "backend/common/op/atomic_reduce.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace {

bool RegisterXPUAtomicReduce() {
  RegisterAtomicReduceImpl(AtomicReduceImpl{
      "xpu.AtomicReduce",
      TargetIsXPU,
      backend::AtomicReduce::InferLayout,
      backend::AtomicReduce::Lower,
  });
  return true;
}

const bool xpu_atomic_reduce_registered = RegisterXPUAtomicReduce();

} // namespace
} // namespace tl
} // namespace tvm
