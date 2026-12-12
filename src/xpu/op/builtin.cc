/*!
 * \file tl/xpu/op/builtin.cc
 * \brief Registration of Intel XPU pass configurations.
 */

#include "builtin.h"

#include <tvm/ir/transform.h>

namespace tvm {
namespace tl {

TVM_REGISTER_PASS_CONFIG_OPTION(kXPUPrefetchDistance, Integer);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUPrefetchDistanceA, Integer);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUPrefetchDistanceB, Integer);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUDpasSoftwarePipeline, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUGemmGlobalOperands, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUGrfMode, ffi::String);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPULongestWorkGroupsFirst, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUDefaultSwizzle, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUAutoSubGroupSize, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUKernelsOutputDir, ffi::String);

} // namespace tl
} // namespace tvm
