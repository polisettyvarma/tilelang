/*!
 * \file tl/xpu/op/transpose.cc
 * \brief Intel XPU implementation for tl.transpose lowering.
 */
#include "backend/common/op/transpose.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace {

bool RegisterXPUTranspose() {
  RegisterTransposeImpl(TransposeImpl{
      "xpu.Transpose",
      TargetIsXPU,
      backend::Transpose::Lower,
  });
  return true;
}

const bool xpu_transpose_registered = RegisterXPUTranspose();

} // namespace
} // namespace tl
} // namespace tvm
