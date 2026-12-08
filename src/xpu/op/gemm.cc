/*!
 * \file tl/xpu/op/gemm.cc
 * \brief Intel XPU instruction selection for tl.gemm.
 *
 * "xpu.dpas" runs the GEMM on the XMX engines through 8x16x16 DPAS tiles
 * (tl::dpas_m8n16k16, tl::dpas_m8n16k32 for int8 and tl::dpas_m8n16k8 for
 * tfloat32). It needs fp16/bf16 operands with an fp32 (or same-type) fragment
 * accumulator, int8 with int32 or tfloat32 with fp32, each operand in global
 * memory, shared memory or (untransposed) registers. Everything else uses
 * scalar FMA on the vector engines
 * ("xpu.fma").
 */

#include "xpu/op/gemm.h"

#include "op/utils.h"
#include "support/check.h"
#include "xpu/target_utils.h"

#include <cmath>
#include <limits>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;

namespace xpu {

constexpr const char *kXPUFMA = "xpu.fma";
constexpr const char *kXPUDPAS = "xpu.dpas";

// One DPAS tile: C[8x16] += A[8x16] * B[16x16]. Each sub-group owns whole
// tiles of the output.
constexpr int kDpasM = 8;
constexpr int kDpasN = 16;
constexpr int kDpasK = 16;
constexpr int kDpasKInt8 = 32;
constexpr int kDpasKTf32 = 8;

int NumSubGroups(int block_size, Target target) {
  return block_size / TargetXPUGetSubGroupSize(target);
}

bool CanUseDpas(const GemmNode &op, int block_size, Target target) {
  // fp16/bf16 accumulate in fp32, or in the input type, with K = 16 per
  // instruction; int8 in int32 with K = 32; tfloat32 in fp32 with K = 8
  // (tl::dpas_m8n16k16 / tl::dpas_m8n16k32 / tl::dpas_m8n16k8); fp8 in fp32
  // with K = 32. Plain float32 operands keep FMA: tf32 drops 13 mantissa
  // bits.
  const DataType in = op.a_->dtype;
  if (in != op.b_->dtype || op.kPack_ != 1) {
    return false;
  }
  // fp8 (e4m3 or e5m2) is staged like int8 and each tile converted to fp16
  // (tl::fp8_a_to_half / tl::fp8_b_to_half): two tl::dpas_m8n16k16 per 32 K,
  // with fp32 accumulation.
  const bool fp8 =
      in.is_float8_e4m3fn() || in.is_float8_e4m3() || in.is_float8_e5m2();
  int k_dim = 0;
  if (fp8 && op.c_->dtype == DataType::Float(32)) {
    k_dim = kDpasKInt8;
    // Register fp8 operands would need their own fragment layout.
    if (IsFragmentBuffer(op.a_) || IsFragmentBuffer(op.b_)) {
      return false;
    }
  } else if ((in == DataType::Float(16) || in == DataType::BFloat(16)) &&
             (op.c_->dtype == DataType::Float(32) || op.c_->dtype == in)) {
    k_dim = kDpasK;
  } else if (in == DataType::Int(8) && op.c_->dtype == DataType::Int(32)) {
    k_dim = kDpasKInt8;
  } else if (in.is_tfloat32() && op.c_->dtype == DataType::Float(32)) {
    k_dim = kDpasKTf32;
  } else {
    return false;
  }
  // Operands come from global memory (T.gemm on tensor regions; 2D block
  // loads where possible), shared memory or, untransposed, registers.
  auto operand_ok = [](const Buffer &buf, bool transposed) {
    return IsGlobalBuffer(buf) || IsSharedBuffer(buf) ||
           (IsFragmentBuffer(buf) && !transposed);
  };
  if (!operand_ok(op.a_, op.transA_) || !operand_ok(op.b_, op.transB_) ||
      !IsFragmentBuffer(op.c_)) {
    return false;
  }
  if (op.m_ % kDpasM != 0 || op.n_ % kDpasN != 0 || op.k_ % k_dim != 0) {
    return false;
  }
  const int sub_group = TargetXPUGetSubGroupSize(target);
  if (sub_group != 16 || block_size % sub_group != 0) {
    return false;
  }
  // Every sub-group needs at least one output tile.
  const int num_sub_groups = NumSubGroups(block_size, target);
  return num_sub_groups <= (op.m_ / kDpasM) * (op.n_ / kDpasN);
}

/*!
 * \brief Split num_warps sub-groups into m_warp x n_warp so each one owns a
 * whole number of DPAS tiles, following the GEMM warp policy.
 */
std::pair<int, int> ComputeDpasWarpPartition(const GemmWarpPolicyNode &policy,
                                             int M, int N, int num_warps) {
  const int tiles_m = M / kDpasM;
  const int tiles_n = N / kDpasN;
  auto fits = [&](int m, int n) {
    return m * n == num_warps && tiles_m % m == 0 && tiles_n % n == 0;
  };

  int m_warp = 0, n_warp = 0;
  if (policy.IsFullRow() || policy.IsFullCol()) {
    // As many splits along M (FullRow) or N (FullCol) as the tile allows, as
    // on CUDA and ROCm. The split then depends on that dimension only, so
    // GEMMs sharing it (say, a 16-row S = Q K^T and O += P V) hold each row
    // (column) on the same threads.
    for (int s = num_warps; s >= 1; --s) {
      if (num_warps % s != 0) {
        continue;
      }
      const int m = policy.IsFullRow() ? s : num_warps / s;
      const int n = num_warps / m;
      if (fits(m, n)) {
        m_warp = m;
        n_warp = n;
        break;
      }
    }
  } else {
    // Square: pick the split whose per-warp tile is closest to square in
    // elements.
    float best = std::numeric_limits<float>::max();
    for (int m = 1; m <= num_warps; ++m) {
      if (num_warps % m != 0 || !fits(m, num_warps / m)) {
        continue;
      }
      const int n = num_warps / m;
      const float ratio =
          (static_cast<float>(M) / m) / (static_cast<float>(N) / n);
      const float score = std::abs(std::log(ratio));
      if (score < best) {
        best = score;
        m_warp = m;
        n_warp = n;
      }
    }
  }
  CHECK(m_warp > 0, ValueError)
      << "T.gemm cannot split a " << M << "x" << N << " tile among "
      << num_warps << " sub-groups: each sub-group needs a whole number of "
      << kDpasM << "x" << kDpasN << " DPAS tiles. Change the thread count or "
      << "the tile shape.";
  policy.m_warp = m_warp;
  policy.n_warp = n_warp;
  return {m_warp, n_warp};
}

struct Gemm {
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    return String(CanUseDpas(op, block_size, target) ? kXPUDPAS : kXPUFMA);
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    int num_warps = NumSubGroups(block_size, target);
    if (num_warps < 1) {
      num_warps = 1;
    }
    if (gemm_inst == kXPUDPAS) {
      return ComputeDpasWarpPartition(policy, M, N, num_warps);
    }
    // FMA distributes the output round-robin over all threads.
    policy.m_warp = 1;
    policy.n_warp = num_warps;
    return {1, num_warps};
  }

  static bool ReuseExistingSharedLayout(String, const tvm::tl::Gemm &,
                                        const Buffer &, const Layout &,
                                        const Target &) {
    // Any existing layout works: FMA reads shared operands element by
    // element through it, and so does DPAS for any layout but the one it
    // proposes (DpasIntrinEmitter.make_slm_layout).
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
