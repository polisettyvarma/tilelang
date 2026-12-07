/*!
 * \file tl/xpu/transform/longest_work_groups_first.cc
 * \brief Launch the work-groups with the most loop iterations first.
 *
 * In causal attention, the work-group of query block bx runs a loop of
 * about bx + 1 iterations:
 *
 *     loop_range = T.ceildiv((bx + 1) * block_M, block_N)
 *     for k in T.Pipelined(loop_range): ...
 *
 * Work-groups are dispatched in increasing block index, so the longest ones
 * start last and run alone at the end of the kernel. When every loop whose
 * trip count depends on a block index grows with it, this pass renumbers
 * that index from the other end (bx becomes N - 1 - bx in the whole kernel),
 * which launches the longest work-groups first. Work-groups are independent,
 * so only the order changes. Forward attention examples run 2-9% faster
 * causal on BMG; see docs/compiler_internals/xpu_backend_design.md.
 *
 * A block index is renumbered only if some loop's trip count provably grows
 * from the first to the last block and no loop's trip count provably
 * shrinks (the attention backward's loops shrink, so it is unchanged).
 * Turned off with tl.xpu_longest_work_groups_first = False.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// Block indices with their extents, and the trip counts of the loops that
// depend on each.
class BlockLoopCollector : public StmtVisitor {
public:
  std::vector<std::pair<Var, PrimExpr>> blocks;
  std::unordered_map<const VarNode *, std::vector<PrimExpr>> trip_counts;

private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (std::string(iv->thread_tag).rfind("blockIdx.", 0) == 0) {
        blocks.emplace_back(iv->var, op->value);
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    for (const auto &[var, extent] : blocks) {
      const VarNode *v = var.get();
      if (UsesVar(op->extent, [v](const VarNode *x) { return x == v; })) {
        trip_counts[v].push_back(op->extent);
      }
    }
    StmtVisitor::VisitStmt_(op);
  }
};

// Whether every trip count in `counts` that depends on `var` (extent `n`)
// is not provably smaller at the last block than at the first, and one is
// provably larger.
bool GrowsWithIndex(const Var &var, const PrimExpr &n,
                    const std::vector<PrimExpr> &counts) {
  arith::Analyzer analyzer;
  PrimExpr zero = make_zero(var.dtype());
  PrimExpr last = cast(var.dtype(), n) - make_const(var.dtype(), 1);
  bool grows = false;
  for (const PrimExpr &count : counts) {
    PrimExpr first_count = analyzer.Simplify(Substitute(count, {{var, zero}}));
    PrimExpr last_count = analyzer.Simplify(Substitute(count, {{var, last}}));
    if (analyzer.CanProve(last_count < first_count)) {
      return false;
    }
    grows = grows || analyzer.CanProve(last_count > first_count);
  }
  return grows;
}

class BlockIndexReverser : public StmtMutator {
public:
  explicit BlockIndexReverser(std::unordered_set<const VarNode *> reversed)
      : reversed_(std::move(reversed)) {}

private:
  // Substitutes at the outermost binding of each reversed index only.
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (reversed_.erase(iv->var.get())) {
        PrimExpr last =
            cast(iv->var.dtype(), op->value) - make_const(iv->var.dtype(), 1);
        Stmt body = Substitute(op->body, {{iv->var, last - iv->var}});
        return AttrStmt(op->node, op->attr_key, op->value, VisitStmt(body));
      }
    }
    return StmtMutator::VisitStmt_(op);
  }

  std::unordered_set<const VarNode *> reversed_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPULongestWorkGroupsFirst() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    BlockLoopCollector collector;
    collector(func->body);
    std::unordered_set<const VarNode *> reversed;
    for (const auto &[var, extent] : collector.blocks) {
      auto it = collector.trip_counts.find(var.get());
      if (it != collector.trip_counts.end() &&
          GrowsWithIndex(var, extent, it->second)) {
        reversed.insert(var.get());
      }
    }
    if (reversed.empty()) {
      return func;
    }
    func.CopyOnWrite()->body =
        BlockIndexReverser(std::move(reversed))(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.XPULongestWorkGroupsFirst", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.LongestWorkGroupsFirst",
                        XPULongestWorkGroupsFirst);
}

} // namespace transform

} // namespace tl
} // namespace tvm
