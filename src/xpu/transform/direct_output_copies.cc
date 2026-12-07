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
 * buffer is often most or all of the kernel's SLM. It is used once, after
 * the main loop, but the main loop runs with a smaller L1 under its 2D block
 * loads. On BMG, storing the fragment directly makes:
 *  - flash attention with 128x128 tiles go from 40.5 to 52.2 TFLOPS;
 *  - a fp16 GEMM with 256x128 tiles go from 55.6 to 81.3 TFLOPS;
 *  - the attention backward kernel 9% faster. It keeps 4 KB of other SLM
 *    beside 32 KB of dK and dV staging.
 * See docs/compiler_internals/xpu_backend_design.md.
 *
 * The pass rewrites the pair into T.copy(acc_o, Output[...]), or
 * T.atomic_add(Output[...], acc_o), and drops the shared buffer. It fires
 * only when the result is the same and the staging buffers make up most of
 * the kernel's SLM:
 *
 *  - a T.copy writes the whole shared buffer from a fragment of the same
 *    shape, and a later T.copy or T.atomic_add in the same statement
 *    sequence reads the whole buffer into a global tensor of the buffer's
 *    element type;
 *  - nothing else uses the shared buffer, and nothing between the copies
 *    uses the fragment or the global tensor;
 *  - the kernel's staging buffers are at least kMinStagingShare times the
 *    size of its other shared buffers. A staging buffer is live only after
 *    the main loop, so shared-memory merging can place it over buffers that
 *    are dead by then: it grows the kernel's SLM only by how much it is
 *    larger. With shared GEMM operands (other SLM 0.75x the staging), the
 *    staged store measured faster: fp16 GEMM 71.7 vs 58.7 TFLOPS.
 *
 * It runs after software pipelining, so the other buffers' sizes include
 * their pipeline stages.
 */

#include "op/atomic_add.h"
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

// The staging buffers must be at least this many times the size of the
// kernel's other shared buffers (see the file comment).
constexpr int64_t kMinStagingShare = 4;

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
  // Bytes of each shared buffer, or -1 if its shape is not static.
  std::unordered_map<const VarNode *, int64_t> shared;

private:
  void VisitStmt_(const SBlockNode *op) final {
    for (const Buffer &buf : op->alloc_buffers) {
      AddShared(buf);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    AddShared(op->buffer);
    StmtVisitor::VisitStmt_(op);
  }

  void AddShared(const Buffer &buf) {
    if (!IsSharedBuffer(buf)) {
      return;
    }
    int64_t bytes = buf->dtype.bytes() * buf->dtype.lanes();
    for (const PrimExpr &dim : buf->shape) {
      const auto *imm = dim.as<IntImmNode>();
      if (imm == nullptr) {
        bytes = -1;
        break;
      }
      bytes *= imm->value;
    }
    shared[buf->data.get()] = bytes;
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
    // The copy out, or an atomic add of the buffer into the output (as in
    // GQA backward's dK and dV); either takes (src, dst).
    auto load = AsTileCall(seq[j], Copy::Get());
    if (!load) {
      load = AsTileCall(seq[j], AtomicAdd::Get());
    }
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
    if (finder.staged.empty()) {
      return func;
    }
    int64_t staging = 0;
    int64_t other = 0;
    for (const auto &[var, bytes] : finder.shared) {
      if (bytes < 0) {
        return func;
      }
      (finder.staged.count(var) ? staging : other) += bytes;
    }
    if (staging < kMinStagingShare * other) {
      return func;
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
    // The outgoing copy or atomic add, with its options, now reading the
    // fragment the incoming copy read.
    Call load = Downcast<Call>(op->value);
    Call store =
        Downcast<Call>(static_cast<const EvaluateNode *>(it->second)->value);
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
