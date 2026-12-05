/*!
 * \file tl/xpu/op/gemm.cc
 * \brief Intel XPU instruction selection for tl.gemm.
 *
 * Phase 1 lowers every GEMM through scalar FMA on the vector engines
 * ("xpu.fma"); the DPAS (XMX) path is added separately.
 */

#include "op/gemm.h"

#include "xpu/target_utils.h"

#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;

namespace xpu {

constexpr const char *kXPUFMA = "xpu.fma";

struct Gemm {
  static String SelectInst(const GemmNode &, int, Target) {
    return String(kXPUFMA);
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int, int,
                       int block_size, Target target, String) {
    int num_warps = block_size / TargetXPUGetSubGroupSize(target);
    if (num_warps < 1) {
      num_warps = 1;
    }
    policy.m_warp = 1;
    policy.n_warp = num_warps;
    return {1, num_warps};
  }

  static bool ReuseExistingSharedLayout(String, const tvm::tl::Gemm &,
                                        const Buffer &, const Layout &,
                                        const Target &) {
    // Scalar FMA reads shared operands element-wise, so any layout works.
    return true;
  }
};

} // namespace xpu

namespace {

bool RegisterXPUGemm() {
  RegisterGemmImpl(GemmImpl{
      "xpu.Gemm",
      TargetIsXPU,
      xpu::Gemm::SelectInst,
      xpu::Gemm::ComputeWarpPartition,
      xpu::Gemm::ReuseExistingSharedLayout,
  });
  return true;
}

const bool xpu_gemm_registered = RegisterXPUGemm();

} // namespace

} // namespace tl
} // namespace tvm
