/*!
 * \file tl/xpu/transform/direct_output_copies.cc
 * \brief Store a kernel's output fragments to global memory without staging
 * them in shared local memory.
 *
 * Kernels often write their result through shared memory, as the flash
 * attention examples do:
 *
 *     T.copy(acc_o, O_shared)
 *     T.copy(O_shared, Output[...])
 *
 * On Intel Xe2, L1 cache and shared local memory (SLM) share one array per
 * Xe core, so a kernel's SLM is carved out of the L1 for its whole run. Once
 * GemmGlobalOperands feeds the GEMMs from global memory, such a staging
 * buffer is often the kernel's only SLM. It is used once, after the main
 * loop, but the main loop runs with a smaller L1 under its 2D block loads.
 * On BMG, storing the fragment directly is faster in every case measured:
 * flash attention 128x128 tiles 40.5 -> 52.2 TFLOPS, fp16 GEMM 256x128
 * tiles 55.6 -> 81.3 TFLOPS (docs/compiler_internals/xpu_backend_design.md).
 *
 * The pass rewrites the pair into T.copy(acc_o, Output[...]) and drops the
 * shared buffer. It fires only when the result is the same and no SLM is
 * left that the staging buffer could share the cost with:
 *
 *  - a T.copy writes the whole shared buffer from a fragment of the same
 *    shape, and a later T.copy in the same statement sequence reads the
 *    whole buffer into a global tensor of the buffer's element type;
 *  - nothing else uses the shared buffer, and nothing between the copies
 *    uses the fragment or the global tensor;
 *  - every shared buffer of the kernel is such a staging buffer. Kernels
 *    that keep SLM for other work (the shared-operand GEMM path, reductions)
 *    are left alone; there the staged store measured faster.
 */

#include "op/builtin.h"
#include "op/copy.h"
#include "op/utils.h"
#include "xpu/transform/tile_call_utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

using xpu::AsTileCall;
using xpu::BufferUseCounter;

// A staging pair: the copy into the shared buffer and the copy out of it.
struct StagedStore {
  const StmtNode *store;
  const StmtNode *load;
};

bool IsFull(const BufferRegion &region, arith::Analyzer *analyzer) {
  const Buffer &buf = region->buffer;
  if (region->region.size() != buf->shape.size()) {
    return false;
  }
  for (size_t d = 0; d < buf->shape.size(); ++d) {
    if (!analyzer->CanProveEqual(region->region[d]->min, 0) ||
        !analyzer->CanProveEqual(region->region[d]->extent, buf->shape[d])) {
      return false;
    }
  }
  return true;
}

bool SameShape(const Buffer &a, const Buffer &b, arith::Analyzer *analyzer) {
  if (a->shape.size() != b->shape.size()) {
    return false;
  }
  for (size_t d = 0; d < a->shape.size(); ++d) {
    if (!analyzer->CanProveEqual(a->shape[d], b->shape[d])) {
      return false;
    }
  }
  return true;
}

// Finds the staging pairs and the kernel's shared buffers.
class StagedStoreFinder : public StmtVisitor {
public:
  explicit StagedStoreFinder(std::unordered_map<const VarNode *, int> uses)
      : uses_(std::move(uses)) {}

  std::unordered_map<const VarNode *, StagedStore> staged;
  std::unordered_set<const VarNode *> shared;

private:
  void VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buf : op->alloc_buffers) {
      if (IsSharedBuffer(buf)) {
        shared.insert(buf->data.get());
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    if (IsSharedBuffer(op->buffer)) {
      shared.insert(op->buffer->data.get());
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SeqStmtNode *op) final {
    for (size_t i = 0; i < op->seq.size(); ++i) {
      TryPair(op->seq, i);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void TryPair(const ffi::Array<Stmt> &seq, size_t i) {
    auto store = AsTileCall(seq[i], Copy::Get());
    if (!store || store.value()->args.size() < 2) {
      return;
    }
    const BufferRegion frag = NormalizeToBufferRegion(store.value()->args[0]);
    const BufferRegion stage = NormalizeToBufferRegion(store.value()->args[1]);
    const Buffer &sbuf = stage->buffer;
    if (!IsFragmentBuffer(frag->buffer) || !IsSharedBuffer(sbuf) ||
        !IsFull(frag, &analyzer_) || !IsFull(stage, &analyzer_) ||
        !SameShape(frag->buffer, sbuf, &analyzer_) ||
        uses_[sbuf->data.get()] != 2) {
      return;
    }
    // The first later statement that uses the buffer must be the copy out
    // of it (the buffer has no other use).
    size_t j = i + 1;
    while (j < seq.size() &&
           !BufferUseCounter::Count(seq[j]).count(sbuf->data.get())) {
      ++j;
    }
    if (j == seq.size()) {
      return;
    }
    auto load = AsTileCall(seq[j], Copy::Get());
    if (!load || load.value()->args.size() < 2) {
      return;
    }
    const BufferRegion from = NormalizeToBufferRegion(load.value()->args[0]);
    const Buffer out = NormalizeToBufferRegion(load.value()->args[1])->buffer;
    if (!from->buffer.same_as(sbuf) || !IsFull(from, &analyzer_) ||
        !IsGlobalBuffer(out) || out->dtype != sbuf->dtype) {
      return;
    }
    // The fragment and the output must keep their values between the copies.
    for (size_t k = i + 1; k < j; ++k) {
      auto uses = BufferUseCounter::Count(seq[k]);
      if (uses.count(frag->buffer->data.get()) || uses.count(out->data.get())) {
        return;
      }
    }
    staged[sbuf->data.get()] = {seq[i].get(), seq[j].get()};
  }

  std::unordered_map<const VarNode *, int> uses_;
  arith::Analyzer analyzer_;
};

class DirectOutputCopyRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    StagedStoreFinder finder(BufferUseCounter::Count(func->body));
    finder(func->body);
    if (finder.staged.empty() || finder.staged.size() != finder.shared.size()) {
      return func;
    }
    for (const VarNode *var : finder.shared) {
      if (!finder.staged.count(var)) {
        return func;
      }
    }
    DirectOutputCopyRewriter rewriter;
    for (const auto &[var, pair] : finder.staged) {
      rewriter.removed_.insert(var);
      rewriter.stores_.insert(pair.store);
      rewriter.loads_[pair.load] = pair.store;
    }
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (stores_.count(op)) {
      return Evaluate(0);
    }
    auto it = loads_.find(op);
    if (it == loads_.end()) {
      return StmtExprMutator::VisitStmt_(op);
    }
    // T.copy(fragment, global), keeping the outgoing copy's options.
    Call load = AsTileCall(GetRef<Stmt>(op), Copy::Get()).value();
    Call store =
        AsTileCall(GetRef<Stmt>(static_cast<const EvaluateNode *>(it->second)),
                   Copy::Get())
            .value();
    load.CopyOnWrite()->args.Set(0, store->args[0]);
    return Evaluate(load);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    const auto *block = stmt.as<SBlockNode>();
    ffi::Array<Buffer> kept;
    for (const Buffer &buf : block->alloc_buffers) {
      if (!removed_.count(buf->data.get())) {
        kept.push_back(buf);
      }
    }
    if (kept.size() == block->alloc_buffers.size()) {
      return stmt;
    }
    SBlock new_block = GetRef<SBlock>(block);
    new_block.CopyOnWrite()->alloc_buffers = kept;
    return new_block;
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    if (removed_.count(op->buffer->data.get())) {
      return Evaluate(0);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  std::unordered_set<const VarNode *> removed_;
  std::unordered_set<const StmtNode *> stores_;
  std::unordered_map<const StmtNode *, const StmtNode *> loads_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPUDirectOutputCopies() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return DirectOutputCopyRewriter::Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUDirectOutputCopies", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.DirectOutputCopies",
                        XPUDirectOutputCopies);
}

} // namespace transform

} // namespace tl
} // namespace tvm
