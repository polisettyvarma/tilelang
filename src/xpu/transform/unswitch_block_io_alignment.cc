/*!
 * \file tl/xpu/transform/unswitch_block_io_alignment.cc
 * \brief Version an XPU kernel on the alignment of its 2D block-load bases.
 *
 * 2D block loads need a 64-byte aligned base, which only the running kernel
 * knows, so each DPAS GEMM that uses them branches once between a loop of
 * block loads and a loop of per-element loads
 * (tilelang/xpu/op/gemm/gemm_dpas.py):
 *
 *     for k in ...:                  // e.g. attention's K/V loop
 *       if (tl::block_io_aligned(Q) && tl::block_io_aligned(K)) { ... }
 *       else { ... }
 *
 * (A tensor of symbolic shape is checked with tl::block_io_ok, which also
 * checks the surface's sizes.)
 *
 * Even when only the first branch ever runs, IGC allocates registers for
 * both, and the fallback keeps the hot loop from being scheduled as tightly
 * (attention on BMG: 34.8 vs 37.7 TFLOPS). When a kernel has two or more
 * such GEMMs, or one of symbolic size, and every checked value is uniform
 * over the work-group (built from kernel parameters and work-group indices
 * only), this pass moves all the checks to the top of the kernel body, below
 * its launch attributes and allocations:
 *
 *     if (all checks) { body, every check true } else { body, every check false
 * }
 *
 * The copies define the same local buffers, so the pipeline runs ConvertSSA
 * afterwards. The condition is uniform, so barriers stay uniform in each copy.
 * Tilelang's
 * LoopUnswitching does not apply: it skips loops with calls outside the
 * condition, since a thread-dependent condition could split them.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// tl::block_io_aligned(base) checks a static surface's base;
// tl::block_io_ok(base, width, height, pitch) also checks the sizes of a
// symbolic one.
bool IsCheckName(const std::string &name) {
  return name == "tl::block_io_aligned" || name == "tl::block_io_ok";
}

// Appends the leaves of `cond` if it is a conjunction of alignment checks.
bool CollectChecks(const PrimExpr &cond, std::vector<PrimExpr> *checks) {
  if (const auto *op = cond.as<AndNode>()) {
    return CollectChecks(op->a, checks) && CollectChecks(op->b, checks);
  }
  const auto *call = cond.as<CallNode>();
  if (call == nullptr || !call->op.same_as(builtin::call_pure_extern()) ||
      call->args.empty()) {
    return false;
  }
  const auto *name = call->args[0].as<StringImmNode>();
  if (name == nullptr || !IsCheckName(name->value)) {
    return false;
  }
  checks->push_back(cond);
  return true;
}

// The alignment-check conditions in a statement; false if some other `if`
// mixes a check with anything else.
class CheckCollector : public StmtExprVisitor {
public:
  std::vector<PrimExpr> conditions;
  std::vector<PrimExpr> checks;
  bool mixed = false;

private:
  void VisitStmt_(const IfThenElseNode *op) final {
    std::vector<PrimExpr> leaves;
    if (CollectChecks(op->condition, &leaves)) {
      conditions.push_back(op->condition);
      checks.insert(checks.end(), leaves.begin(), leaves.end());
    } else if (MentionsCheck(op->condition)) {
      mixed = true;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  static bool MentionsCheck(const PrimExpr &expr) {
    bool found = false;
    PostOrderVisit(expr, [&](const ffi::ObjectRef &node) {
      if (const auto *call = node.as<CallNode>()) {
        if (call->op.same_as(builtin::call_pure_extern()) &&
            !call->args.empty()) {
          if (const auto *name = call->args[0].as<StringImmNode>()) {
            found = found || IsCheckName(name->value);
          }
        }
      }
    });
    return found;
  }
};

// Replaces every alignment-check `if` by one of its branches.
class CheckResolver : public StmtExprMutator {
public:
  explicit CheckResolver(bool aligned) : aligned_(aligned) {}

private:
  Stmt VisitStmt_(const IfThenElseNode *op) final {
    std::vector<PrimExpr> leaves;
    if (!CollectChecks(op->condition, &leaves)) {
      return StmtExprMutator::VisitStmt_(op);
    }
    if (aligned_) {
      return VisitStmt(op->then_case);
    }
    return op->else_case ? VisitStmt(op->else_case.value()) : Evaluate(0);
  }

  bool aligned_;
};

// Makes the per-element loads of each alignment check's fallback branch
// out-of-line calls (tl::load_guarded_cold): for a single GEMM, whose
// fallback stays in its K loop, the inline guards disturb IGC's schedule of
// the block-load branch (fp16 8000 x 8064 x 8064: 48 vs 84 TFLOPS). Not for
// attention's two GEMMs, which the calls slow down (varlen forward: up to
// 14%).
class ColdFallback : public StmtExprMutator {
private:
  Stmt VisitStmt_(const IfThenElseNode *op) final {
    std::vector<PrimExpr> leaves;
    if (!CollectChecks(op->condition, &leaves) || !op->else_case) {
      return StmtExprMutator::VisitStmt_(op);
    }
    in_fallback_ = true;
    Stmt else_case = VisitStmt(op->else_case.value());
    in_fallback_ = false;
    return IfThenElse(op->condition, VisitStmt(op->then_case), else_case,
                      op->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *call = expr.as<CallNode>();
    if (!in_fallback_ || !call->op.same_as(builtin::call_extern()) ||
        call->args.empty()) {
      return expr;
    }
    const auto *name = call->args[0].as<StringImmNode>();
    if (name == nullptr || (name->value != "tl::load_guarded" &&
                            name->value != "tl::load_guarded_2d")) {
      return expr;
    }
    ffi::Array<PrimExpr> args = call->args;
    args.Set(0, StringImm(std::string(name->value) + "_cold"));
    return Call(call->dtype, call->op, args, call->span);
  }

  bool in_fallback_ = false;
};

Stmt Version(const Stmt &body,
             const std::unordered_set<const VarNode *> &uniform) {
  CheckCollector collector;
  collector(body);
  // With a single checked GEMM, its own branch is as good: versioning
  // measured 3-8% slower for int8 A x B and fp16 A^T x B^T at 4096^3, and
  // 18% (fp16 A x B, 90 vs 74 TFLOPS). Unless a check is a size check: a
  // GEMM of symbolic size is faster versioned (fp16 4096^3 with M, N and K
  // symbolic: 86 vs 59 TFLOPS).
  bool sized = false;
  for (const PrimExpr &check : collector.checks) {
    const auto *name = check.as<CallNode>()->args[0].as<StringImmNode>();
    sized = sized || name->value == "tl::block_io_ok";
  }
  if (collector.mixed) {
    return body;
  }
  if (collector.conditions.size() == 1 && !sized) {
    return ColdFallback()(body);
  }
  if (collector.conditions.size() < 2 && !sized) {
    return body;
  }
  std::vector<PrimExpr> unique;
  for (const PrimExpr &check : collector.checks) {
    bool uses_other = false;
    PostOrderVisit(check, [&](const ffi::ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        uses_other = uses_other || !uniform.count(var);
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        // &buf[...]: the visit does not reach the buffer's data variable.
        uses_other = uses_other || !uniform.count(load->buffer->data.get());
      }
    });
    if (uses_other) {
      return body;
    }
    bool seen = false;
    for (const PrimExpr &u : unique) {
      seen = seen || ExprDeepEqual()(u, check);
    }
    if (!seen) {
      unique.push_back(check);
    }
  }
  PrimExpr all = unique[0];
  for (size_t i = 1; i < unique.size(); ++i) {
    all = And(all, unique[i]);
  }
  return IfThenElse(all, CheckResolver(true)(body), CheckResolver(false)(body));
}

// Walks down the launch attributes and allocations at the top of a kernel,
// recording the work-group-uniform variables they bind, and versions the
// statement below them.
class TopLevelVersioner : public StmtMutator {
public:
  explicit TopLevelVersioner(std::unordered_set<const VarNode *> uniform)
      : uniform_(std::move(uniform)) {}

  Stmt VisitStmt(const Stmt &stmt) final {
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      if (attr->attr_key == tirx::attr::thread_extent) {
        IterVar iv = Downcast<IterVar>(attr->node);
        if (std::string(iv->thread_tag).rfind("blockIdx.", 0) == 0) {
          uniform_.insert(iv->var.get());
        }
      }
      return StmtMutator::VisitStmt(stmt);
    }
    if (IsDeclaration(stmt)) {
      // head_idx = by: a value built from uniform variables alone is uniform.
      if (const auto *bind = stmt.as<BindNode>()) {
        bool uniform = true;
        PostOrderVisit(bind->value, [&](const ffi::ObjectRef &node) {
          if (const auto *var = node.as<VarNode>()) {
            uniform = uniform && uniform_.count(var);
          } else if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
            uniform = false;
          }
        });
        if (uniform) {
          uniform_.insert(bind->var.get());
        }
      }
      return StmtMutator::VisitStmt(stmt);
    }
    // Allocations are statements of their own here: keep the leading ones
    // outside the versioned region, so shared memory is not allocated twice.
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      size_t n = 0;
      while (n < seq->seq.size() && IsDeclaration(seq->seq[n])) {
        ++n;
      }
      if (n > 0 && n < seq->seq.size()) {
        ffi::Array<Stmt> out(seq->seq.begin(), seq->seq.begin() + n);
        ffi::Array<Stmt> rest(seq->seq.begin() + n, seq->seq.end());
        // Keep walking: the rest may hold more launch attributes.
        out.push_back(VisitStmt(rest.size() == 1 ? rest[0] : SeqStmt(rest)));
        return SeqStmt(out);
      }
    }
    return Version(stmt, uniform_);
  }

private:
  static bool IsDeclaration(const Stmt &stmt) {
    return stmt.as<AllocBufferNode>() || stmt.as<DeclBufferNode>() ||
           stmt.as<BindNode>();
  }

  std::unordered_set<const VarNode *> uniform_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPUUnswitchBlockIOAlignment() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    std::unordered_set<const VarNode *> uniform;
    for (const Var &param : func->params) {
      uniform.insert(param.get());
    }
    for (const auto &[param, buf] : func->buffer_map) {
      uniform.insert(buf->data.get());
    }
    Stmt body = TopLevelVersioner(std::move(uniform))(func->body);
    if (body.same_as(func->body)) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.XPUUnswitchBlockIOAlignment", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.UnswitchBlockIOAlignment",
                        XPUUnswitchBlockIOAlignment);
}

} // namespace transform

} // namespace tl
} // namespace tvm
