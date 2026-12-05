/*!
 * \file tl/xpu/target_utils.cc
 * \brief Intel XPU target attribute helpers.
 */

#include "xpu/target_utils.h"

#include <tvm/ffi/reflection/registry.h>

#include "dlpack/dlpack.h"

namespace tvm {
namespace tl {

bool TargetIsXPU(Target target) {
  return target.defined() && target->GetTargetDeviceType() == kDLOneAPI;
}

std::string TargetXPUGetArch(Target target) {
  if (!TargetIsXPU(target)) {
    return "";
  }
  return target->GetAttr<ffi::String>("arch").value_or("");
}

int TargetXPUGetSubGroupSize(Target target) {
  return static_cast<int>(
      target->GetAttr<Integer>("thread_warp_size").value_or(16)->value);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.TargetIsXPU", [](Target target) { return TargetIsXPU(target); })
      .def("tl.TargetXPUGetArch",
           [](Target target) { return TargetXPUGetArch(target); });
}

} // namespace tl
} // namespace tvm
