/*!
 * \file tl/xpu/target_utils.h
 * \brief Intel XPU target attribute helpers.
 */

#ifndef TVM_TL_XPU_TARGET_UTILS_H_
#define TVM_TL_XPU_TARGET_UTILS_H_

#include <tvm/target/target.h>

#include <string>

namespace tvm {
namespace tl {

bool TargetIsXPU(Target target);
/*! \brief Architecture short name ("bmg", ...); empty when unspecified. */
std::string TargetXPUGetArch(Target target);
int TargetXPUGetSubGroupSize(Target target);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_TARGET_UTILS_H_
