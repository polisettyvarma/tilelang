/*!
 * \file tl/xpu/op/scan.cc
 * \brief Intel XPU implementation registration for tl scan lowering.
 */
#include "backend/common/op/scan.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace tl {
namespace {

bool RegisterXPUScan() {
  RegisterCumSumImpl(CumSumImpl{
      "xpu.CumSum",
      TargetIsXPU,
      backend::scan::LowerCumSum,
  });
  RegisterCumMaxImpl(CumMaxImpl{
      "xpu.CumMax",
      TargetIsXPU,
      backend::scan::LowerCumMax,
  });
  return true;
}

const bool xpu_scan_registered = RegisterXPUScan();

} // namespace
} // namespace tl
} // namespace tvm
