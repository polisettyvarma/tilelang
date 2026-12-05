/*!
 * \file tl/xpu/op/builtin.cc
 * \brief Registration of Intel XPU pass configurations.
 */

#include "builtin.h"

#include <tvm/ir/transform.h>

namespace tvm {
namespace tl {

TVM_REGISTER_PASS_CONFIG_OPTION(kXPUPrefetchDistance, Integer);
TVM_REGISTER_PASS_CONFIG_OPTION(kXPUGemmGlobalOperands, Bool);

} // namespace tl
} // namespace tvm
