/*!
 * \file tl/xpu/op/gemm.cc
 * \brief Intel XPU instruction selection for tl.gemm.
 *
 * "xpu.dpas" runs the GEMM on the XMX engines through 8x16x16 DPAS tiles
 * (tl::dpas_m8n16k16, tl::dpas_m8n16k32 for int8 / uint8, tl::dpas_m8n16k64 for
 * int4 and tl::dpas_m8n16k8 for tfloat32). It needs fp16/bf16 operands with an
 * fp32 (or same-type) fragment accumulator, int8 or int4 with int32 or
 * tfloat32 with fp32, each operand in global memory, shared memory or
 * (untransposed) registers; int4 not in registers. fp8 and fp4 with fp32
 * run on fp16 DPAS, each tile converted after loading, operands not in
 * registers. Everything else uses
 * scalar FMA on the vector engines
 * ("xpu.fma").
 */

#include "xpu/op/gemm.h"

#include "op/utils.h"
#include "support/check.h"
#include "xpu/target_utils.h"

#include <cmath>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_set>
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
constexpr int kDpasKInt4 = 64;
constexpr int kDpasKTf32 = 8;

int NumSubGroups(int block_size, Target target) {
  return block_size / TargetXPUGetSubGroupSize(target);
}

// How many copies of each DPAS tile `warps` sub-groups along a dimension of
// `tiles` tiles hold: 1 when each takes a whole number of tiles, warps /
// tiles when there are more sub-groups than tiles and each takes one, which
// that many of them repeat; 0 when neither divides the other.
int DpasReplicas(int tiles, int warps) {
  if (tiles % warps == 0) {
    return 1;
  }
  return warps % tiles == 0 ? warps / tiles : 0;
}

std::string DpasRejection(const GemmNode &op, int block_size, Target target) {
  // fp16/bf16 accumulate in fp32, or in the input type, with K = 16 per
  // instruction; int8 or uint8 in int32 with K = 32; int4 in int32 with K = 64;
  // tfloat32 in fp32 with K = 8 (tl::dpas_m8n16k16 / tl::dpas_m8n16k32 /
  // tl::dpas_m8n16k64 / tl::dpas_m8n16k8); fp8 in fp32 with K = 32. Plain
  // float32 operands keep FMA: tf32 drops 13 mantissa bits.
  const DataType in = op.a_->dtype;
  // fp8 (e4m3 or e5m2) is staged like int8 and each tile converted to fp16
  // (tl::fp8_a_to_half / tl::fp8_b_to_half): two tl::dpas_m8n16k16 per 32 K,
  // with fp32 accumulation.
  // fp4 (e2m1) is converted the same way, 32 K per step.
  auto is_fp8 = [](DataType t) { // fp8 or fp4
    return t.is_float8_e4m3fn() || t.is_float8_e4m3() || t.is_float8_e5m2() ||
           t.is_float4_e2m1fn();
  };
  auto has_dpas_form = [&](DataType t) {
    return t == DataType::Float(16) || t == DataType::BFloat(16) ||
           t == DataType::Int(8) || t == DataType::UInt(8) ||
           t == DataType::Int(4) || t.is_tfloat32() || is_fp8(t);
  };
  if (!has_dpas_form(in) && !has_dpas_form(op.b_->dtype)) {
    return kNoDpasForm;
  }
  std::ostringstream why;
  if (in != op.b_->dtype) {
    why << "A and B have different dtypes (" << in << ", " << op.b_->dtype
        << ")";
    return why.str();
  }
  if (op.kPack_ != 1) {
    return "k_pack is not 1";
  }
  const bool fp8 = is_fp8(in);
  const DataType c = op.c_->dtype;
  int k_dim = 0;
  if (fp8 && c == DataType::Float(32)) {
    k_dim = kDpasKInt8;
    // Register fp8 operands would need their own fragment layout.
    if (IsFragmentBuffer(op.a_) || IsFragmentBuffer(op.b_)) {
      return "fp8 / fp4 operands are in registers (fragments)";
    }
  } else if ((in == DataType::Float(16) || in == DataType::BFloat(16)) &&
             (c == DataType::Float(32) || c == in)) {
    k_dim = kDpasK;
  } else if ((in == DataType::Int(8) || in == DataType::UInt(8)) &&
             c == DataType::Int(32)) {
    k_dim = kDpasKInt8;
  } else if (in == DataType::Int(4) && c == DataType::Int(32)) {
    k_dim = kDpasKInt4;
    // Registers hold one int4 value per byte, not the packed DPAS operand.
    if (IsFragmentBuffer(op.a_) || IsFragmentBuffer(op.b_)) {
      return "int4 operands are in registers (fragments)";
    }
  } else if (in.is_tfloat32() && c == DataType::Float(32)) {
    k_dim = kDpasKTf32;
  } else {
    why << in << " inputs need a "
        << (in == DataType::Float(16) || in == DataType::BFloat(16)
                ? "float32 or same-type"
            : in.is_int() || in.is_uint() ? "int32"
                                          : "float32")
        << " accumulator, got " << c;
    return why.str();
  }
  // Operands come from global memory (T.gemm on tensor regions; 2D block
  // loads where possible), shared memory or, untransposed, registers.
  auto operand_ok = [](const Buffer &buf, bool transposed) {
    return IsGlobalBuffer(buf) || IsSharedBuffer(buf) ||
           (IsFragmentBuffer(buf) && !transposed);
  };
  for (const auto &[name, buf, transposed] :
       {std::tuple<const char *, Buffer, bool>{"A", op.a_, op.transA_},
        std::tuple<const char *, Buffer, bool>{"B", op.b_, op.transB_}}) {
    if (!operand_ok(buf, transposed)) {
      why << name << " is a transposed register operand or in " << buf.scope()
          << " memory";
      return why.str();
    }
  }
  if (!IsFragmentBuffer(op.c_)) {
    why << "C is in " << op.c_.scope()
        << " memory, not a fragment (T.alloc_fragment)";
    return why.str();
  }
  if (op.m_ % kDpasM != 0 || op.n_ % kDpasN != 0 || op.k_ % k_dim != 0) {
    why << "M x N x K = " << op.m_ << " x " << op.n_ << " x " << op.k_
        << " is not a multiple of " << kDpasM << " x " << kDpasN << " x "
        << k_dim;
    return why.str();
  }
  const int sub_group = TargetXPUGetSubGroupSize(target);
  if (sub_group != 16) {
    why << "the sub-group size is " << sub_group << ", not 16";
    return why.str();
  }
  if (block_size % sub_group != 0) {
    why << block_size << " threads are not whole sub-groups of 16";
    return why.str();
  }
  // The sub-groups must split the tile (ComputeDpasWarpPartition): each
  // takes whole DPAS tiles, or, with more sub-groups than tiles, repeats one.
  const int num_sub_groups = NumSubGroups(block_size, target);
  for (int m = 1; m <= num_sub_groups; ++m) {
    if (num_sub_groups % m == 0 && DpasReplicas(op.m_ / kDpasM, m) > 0 &&
        DpasReplicas(op.n_ / kDpasN, num_sub_groups / m) > 0) {
      return "";
    }
  }
  why << num_sub_groups << " sub-groups cannot split the " << op.m_ << " x "
      << op.n_ << " tile into whole " << kDpasM << " x " << kDpasN
      << " DPAS tiles";
  return why.str();
}

bool CanUseDpas(const GemmNode &op, int block_size, Target target) {
  return DpasRejection(op, block_size, target).empty();
}

/*!
 * \brief Split num_warps sub-groups into m_warp x n_warp so each one owns a
 * whole number of DPAS tiles, following the GEMM warp policy.
 *
 * Sub-group w is (w % m_warp, w / m_warp). When a dimension has fewer tiles
 * than sub-groups, m_warp (n_warp) may be a multiple of its tiles: sub-group
 * (wm, wn) then computes tile (wm % tiles_m, wn % tiles_n), and the C
 * fragment is replicated (DpasIntrinEmitter). A 16-row tile of 32 columns
 * (4 tiles) on 8 sub-groups is such a case, beside a 16 x 512 GEMM sharing
 * its rows (sparse MLA with 16 heads): with FMA instead, its round-robin
 * layout conflicts with that GEMM's rows. Splits without copies come first,
 * then those with the fewest.
 */
std::pair<int, int> ComputeDpasWarpPartition(const GemmWarpPolicyNode &policy,
                                             int M, int N, int num_warps) {
  const int tiles_m = M / kDpasM;
  const int tiles_n = N / kDpasN;
  // Copies of each tile with m x n sub-groups, or 0 if they cannot split it.
  auto copies = [&](int m, int n) {
    return m * n == num_warps
               ? DpasReplicas(tiles_m, m) * DpasReplicas(tiles_n, n)
               : 0;
  };

  int m_warp = 0, n_warp = 0;
  if (policy.IsFullRow() || policy.IsFullCol()) {
    // As many splits along M (FullRow) or N (FullCol) as the tile allows, as
    // on CUDA and ROCm. The split then depends on that dimension only, so
    // GEMMs sharing it (say, a 16-row S = Q K^T and O += P V) hold each row
    // (column) on the same threads.
    int best = 0;
    for (int s = num_warps; s >= 1; --s) {
      if (num_warps % s != 0) {
        continue;
      }
      const int m = policy.IsFullRow() ? s : num_warps / s;
      const int n = num_warps / m;
      const int c = copies(m, n);
      if (c > 0 && (best == 0 || c < best)) {
        best = c;
        m_warp = m;
        n_warp = n;
      }
    }
  } else {
    // Square: pick the split whose per-warp tile is closest to square in
    // elements.
    int best_copies = 0;
    float best = std::numeric_limits<float>::max();
    for (int m = 1; m <= num_warps; ++m) {
      if (num_warps % m != 0) {
        continue;
      }
      const int n = num_warps / m;
      const int c = copies(m, n);
      if (c == 0) {
        continue;
      }
      const float ratio = (static_cast<float>(M) / std::min(m, tiles_m)) /
                          (static_cast<float>(N) / std::min(n, tiles_n));
      const float score = std::abs(std::log(ratio));
      if (best_copies == 0 || c < best_copies ||
          (c == best_copies && score < best)) {
        best_copies = c;
        best = score;
        m_warp = m;
        n_warp = n;
      }
    }
  }
  CHECK(m_warp > 0, ValueError)
      << "T.gemm cannot split a " << M << "x" << N << " tile among "
      << num_warps << " sub-groups: each sub-group needs a whole number of "
      << kDpasM << "x" << kDpasN << " DPAS tiles, or one tile that a whole "
      << "number of sub-groups repeat. Change the thread count or the tile "
      << "shape.";
  policy.m_warp = m_warp;
  policy.n_warp = n_warp;
  return {m_warp, n_warp};
}

struct Gemm {
  static String SelectInst(const GemmNode &op, int block_size, Target target) {
    const std::string why = DpasRejection(op, block_size, target);
    if (why.empty()) {
      return String(kXPUDPAS);
    }
    if (why != kNoDpasForm) {
      // Inputs that DPAS takes, but this GEMM cannot: say why, once per
      // GEMM shape and reason (selection runs in several passes).
      static std::mutex mutex;
      static std::unordered_set<std::string> warned;
      std::lock_guard<std::mutex> lock(mutex);
      std::ostringstream msg;
      msg << "T.gemm " << op.m_ << "x" << op.n_ << "x" << op.k_ << " ("
          << op.a_->dtype << " x " << op.b_->dtype << " -> " << op.c_->dtype
          << ") runs on scalar FMA instead of DPAS, much slower, because "
          << why << ".";
      if (warned.insert(msg.str()).second) {
        LOG(WARNING) << msg.str();
      }
    }
    return String(kXPUFMA);
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, String gemm_inst) {
    int num_warps = NumSubGroups(block_size, target);
    if (num_warps < 1) {
      num_warps = 1;
    }
    if (gemm_inst == kXPUDPAS || gemm_inst == kXPUDPASBlockScaled) {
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
