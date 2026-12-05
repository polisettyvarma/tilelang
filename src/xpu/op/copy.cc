/*!
 * \file tl/xpu/op/copy.cc
 * \brief Intel XPU implementation for tl.copy lowering.
 *
 * XPU has no asynchronous global->shared copy, so every copy lowers to the
 * SIMT loop. T.Pipelined still multi-buffers synchronously.
 */

#include "op/copy.h"

#include "xpu/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace xpu {

struct Copy {
  static LayoutMap InferLayout(const CopyNode &op,
                               const LayoutInferArgs &layout_args,
                               InferLevel level) {
    return op.InferSIMTLayout(layout_args, level);
  }

  static Stmt Lower(const CopyNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    return LowerNormalCopy(op, lower_args, analyzer);
  }
};

} // namespace xpu

namespace {

bool RegisterXPUCopy() {
  RegisterCopyImpl(CopyImpl{
      "xpu.Copy",
      TargetIsXPU,
      100,
      xpu::Copy::InferLayout,
      xpu::Copy::Lower,
  });
  return true;
}

const bool xpu_copy_registered = RegisterXPUCopy();

} // namespace

} // namespace tl
} // namespace tvm
