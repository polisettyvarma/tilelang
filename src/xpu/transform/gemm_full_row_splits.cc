/*!
 * \file tl/xpu/transform/gemm_full_row_splits.cc
 * \brief Mark GEMMs to split their tile among sub-groups so that GEMMs
 * sharing rows agree on which thread holds each row.
 *
 * Each GEMM picks its sub-group split from its own M x N, so two GEMMs with
 * the same M can spread their rows over the sub-groups differently:
 * - Square: on 8 sub-groups, 64x64 splits 2 x 4 and 64x32 splits 4 x 2.
 * - FullCol: on 16 sub-groups, a 64x64 S = Q K^T has 4 column tiles and
 *   splits 4 x 4 without copies, while a 64x512 O += P V splits 1 x 16.
 * Fragments derived from both, such as row maxima and sums, then hold each
 * row on different threads, and a T.Parallel loop that reads them together
 * has no layout. The XPU pipeline runs this pass only when layout inference
 * fails, and retries: with `xpu_full_row_split`, GemmDPAS splits every
 * marked GEMM, whatever its policy, along M as far as its row tiles allow
 * and along N with the remaining sub-groups (repeating column tiles if
 * needed), so the row split depends on M only. Kernels that infer without it
 * keep their splits.
 */

#include "op/gemm.h"
#include "xpu/transform/tile_call_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

constexpr const char *kAnnotation = "xpu_full_row_split";
// Position of the warp policy among the tl.tileop.gemm arguments.
constexpr int kPolicyArg = 8;

class FullRowMarker : public StmtMutator {
private:
  Stmt VisitStmt_(const EvaluateNode *op) final {
    auto call = xpu::AsTileCall(GetRef<Stmt>(op), Gemm::Get());
    if (!call || call.value()->args.size() <= kPolicyArg) {
      return GetRef<Stmt>(op);
    }
    if (call.value()->args[kPolicyArg].as<IntImmNode>() == nullptr) {
      return GetRef<Stmt>(op);
    }
    Call new_call = call.value();
    new_call.CopyOnWrite()->annotations.Set(kAnnotation,
                                            IntImm(DataType::Int(32), 1));
    return Evaluate(new_call);
  }
};

} // namespace

namespace transform {

tvm::transform::Pass XPUGemmFullRowSplits() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    func.CopyOnWrite()->body = FullRowMarker()(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUGemmFullRowSplits", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.GemmFullRowSplits",
                        XPUGemmFullRowSplits);
}

} // namespace transform

} // namespace tl
} // namespace tvm
