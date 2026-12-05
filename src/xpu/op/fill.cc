/*!
 * \file tl/xpu/op/fill.cc
 * \brief Intel XPU implementation for tl.fill lowering.
 */
#include "backend/common/op/fill.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace {

bool RegisterXPUFill() {
  RegisterFillImpl(FillImpl{
      "xpu.Fill",
      TargetIsXPU,
      backend::Fill::Lower,
  });
  return true;
}

const bool xpu_fill_registered = RegisterXPUFill();

} // namespace
} // namespace tl
} // namespace tvm
