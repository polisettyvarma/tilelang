/*!
 * \file tl/xpu/transform/direct_global_reads.cc
 * \brief Read small input vectors from global memory instead of copying them
 * to shared local memory first.
 *
 * Kernels often copy a short row of a global tensor to shared memory and then
 * read it element by element, as the attention backward example does with
 * the log-sum-exp and Delta rows of each block:
 *
 *     T.copy(lse[bz, bx, k * block_N : (k + 1) * block_N], lse_shared)
 *     for i, j in T.Parallel(block_M, block_N):
 *         qkT[i, j] = T.exp2(qkT[i, j] * scale - lse_shared[j])
 *
 * The copy needs two work-group barriers per use: one before it, so the
 * previous iteration's reads are done, and one after it. On BMG these
 * barriers cost the backward kernel about as much as the data is worth.
 * Reading the row from global memory instead goes through the L1 cache
 * (the row is a few cache lines that every sub-group reads) and needs no
 * barrier; the attention backward kernel then runs 6-9% faster. See
 * docs/compiler_internals/xpu_backend_design.md.
 *
 * The pass replaces each read of the shared buffer with a read of the copy's
 * source, and drops the copy and the buffer. It fires only when the result is
 * the same:
 *
 *  - a T.copy fills the whole shared buffer from a global region, and every
 *    other use of the buffer is an element read in the statements that
 *    follow the copy in the same statement sequence (directly, or nested in
 *    them);
 *  - the source region provably starts inside the tensor and its indices do
 *    not read memory, and nothing between the copy and the last read
 *    touches the source tensor, except other copies reading it. Where the
 *    region's end is not provably inside the tensor (a row of a
 *    variable-length sequence, whose loop bound is read at run time), the
 *    copy reads the elements past the tensor's end as zero, and so does
 *    each replacing read: if_then_else(index < extent, element, 0);
 *  - the region's dimensions that are not indexed (extent 1) have the
 *    buffer's shape, in order;
 *  - the buffer is at most kMaxBytes: rows like these are what was
 *    measured. Larger tiles are better read by 2D block loads (see
 *    GemmGlobalOperands) or through shared memory;
 *  - no read is stored to another shared buffer. That store needs the same
 *    barriers, so nothing is saved, and it would become a copy from global
 *    memory: in a T.Pipelined loop, PipelinePlanning then puts it in an
 *    earlier stage than the shared buffer's other writers (an in-place
 *    T.cumsum, say) and rejects the loop.
 */

#include "op/builtin.h"
#include "op/copy.h"
#include "op/utils.h"
#include "xpu/transform/tile_call_utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

using xpu::AsTileCall;
using xpu::BufferUseCounter;

// Largest shared buffer the pass replaces (the attention backward's lse and
// Delta rows are 128 bytes).
constexpr int64_t kMaxBytes = 1024;

bool ReadsMemory(const PrimExpr &expr) {
  bool reads = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
      reads = true;
    }
  });
  return reads;
}

// Element reads of a buffer. A BufferLoad that names a region or a pointer
// (the operand of a tile op such as T.copy(row[0:n], ...)) is not one, so it
// is not counted and the use count check then declines the buffer.
class ReadCounter : public StmtExprVisitor {
public:
  ReadCounter(const Buffer &buf, int *reads) : buf_(buf), reads_(reads) {}

private:
  void VisitExpr_(const BufferLoadNode *op) final {
    if (op->buffer.same_as(buf_)) {
      ++*reads_;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(region()) || op->op.same_as(access_ptr()) ||
        op->op.same_as(builtin::tvm_access_ptr()) ||
        op->op.same_as(builtin::address_of())) {
      return;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  const Buffer &buf_;
  int *reads_;
};

// Whether a read of `buf` in `stmt` is stored to a shared buffer.
bool ReadStoredToShared(const Stmt &stmt, const Buffer &buf) {
  bool found = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    const auto *store = node.as<BufferStoreNode>();
    if (found || store == nullptr || !IsSharedBuffer(store->buffer)) {
      return;
    }
    PostOrderVisit(store->value, [&](const ObjectRef &value) {
      if (const auto *load = value.as<BufferLoadNode>()) {
        found = found || load->buffer.same_as(buf);
      }
    });
  });
  return found;
}

// Replaces reads of `shared` with reads of the source region `src`, whose
// non-indexed dimensions `spanned` line up with the buffer's dimensions.
// Source dimensions in `guarded` may end past the tensor: reads there are
// zero, as the copy's are.
class ReadReplacer : public StmtExprMutator {
public:
  ReadReplacer(const Buffer &shared, const BufferRegion &src,
               std::vector<size_t> spanned, std::vector<size_t> guarded)
      : shared_(shared), src_(src), spanned_(std::move(spanned)),
        guarded_(std::move(guarded)) {}

private:
  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *load = expr.as<BufferLoadNode>();
    if (load == nullptr || !load->buffer.same_as(shared_)) {
      return expr;
    }
    ffi::Array<PrimExpr> indices;
    for (const Range &r : src_->region) {
      indices.push_back(r->min);
    }
    for (size_t d = 0; d < spanned_.size(); ++d) {
      indices.Set(spanned_[d],
                  src_->region[spanned_[d]]->min + load->indices[d]);
    }
    PrimExpr value = BufferLoad(src_->buffer, indices);
    if (value.dtype() != load->dtype) {
      value = Cast(load->dtype, value);
    }
    PrimExpr inside;
    for (size_t d : guarded_) {
      PrimExpr cond = indices[d] < src_->buffer->shape[d];
      inside = inside.defined() ? (inside && cond) : cond;
    }
    if (inside.defined()) {
      value = if_then_else(inside, value, make_zero(value.dtype()));
    }
    return value;
  }

  const Buffer &shared_;
  const BufferRegion &src_;
  std::vector<size_t> spanned_;
  std::vector<size_t> guarded_;
};

class DirectGlobalReadRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    DirectGlobalReadRewriter rewriter(BufferUseCounter::Count(func->body));
    Stmt body = rewriter(func->body);
    if (rewriter.removed_.empty()) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  explicit DirectGlobalReadRewriter(
      std::unordered_map<const VarNode *, int> uses)
      : uses_(std::move(uses)) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      analyzer_.Bind(iv->var, Range::FromMinExtent(0, op->value));
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    return StmtExprMutator::VisitStmt_(op);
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

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    std::vector<Stmt> seq;
    for (const Stmt &stmt : op->seq) {
      seq.push_back(VisitStmt(stmt));
    }
    std::vector<bool> dropped(seq.size(), false);
    for (size_t i = 0; i < seq.size(); ++i) {
      dropped[i] = TryRewrite(&seq, i);
    }
    ffi::Array<Stmt> out;
    for (size_t i = 0; i < seq.size(); ++i) {
      if (!dropped[i]) {
        out.push_back(seq[i]);
      }
    }
    return out.size() == 1 ? out[0] : SeqStmt(out);
  }

  // Replace the reads fed by the copy at (*seq)[i]; true if the copy can go.
  bool TryRewrite(std::vector<Stmt> *seq, size_t i) {
    auto copy = AsTileCall((*seq)[i], Copy::Get());
    if (!copy || copy.value()->args.size() < 2) {
      return false;
    }
    const BufferRegion src = NormalizeToBufferRegion(copy.value()->args[0]);
    const BufferRegion dst = NormalizeToBufferRegion(copy.value()->args[1]);
    std::vector<size_t> spanned, guarded;
    if (!Qualifies(src, dst, &spanned, &guarded)) {
      return false;
    }
    const Buffer &shared = dst->buffer;
    // Every other use of the buffer must be an element read in a later
    // statement.
    int reads = 0;
    size_t last = i;
    for (size_t j = i + 1; j < seq->size(); ++j) {
      int before = reads;
      ReadCounter(shared, &reads)((*seq)[j]);
      if (reads > before) {
        last = j;
      }
    }
    if (reads == 0 || uses_[shared->data.get()] != 1 + reads) {
      return false;
    }
    for (size_t j = i + 1; j <= last; ++j) {
      if (ReadStoredToShared((*seq)[j], shared)) {
        return false;
      }
    }
    // Nothing may write the source before the last read. A read nested in a
    // loop can follow anything in its statement, so that statement counts.
    for (size_t k = i + 1; k <= last; ++k) {
      if (TouchesSource((*seq)[k], src->buffer)) {
        return false;
      }
    }
    ReadReplacer replacer(shared, src, spanned, guarded);
    for (size_t j = i + 1; j <= last; ++j) {
      (*seq)[j] = replacer((*seq)[j]);
    }
    removed_.insert(shared->data.get());
    return true;
  }

  // Whether the copy `src` -> `dst` can be replaced by reading `src`;
  // `spanned` gets the source dimensions that line up with `dst`'s, and
  // `guarded` those whose end is not provably inside the tensor.
  bool Qualifies(const BufferRegion &src, const BufferRegion &dst,
                 std::vector<size_t> *spanned, std::vector<size_t> *guarded) {
    const Buffer &sbuf = src->buffer;
    const Buffer &dbuf = dst->buffer;
    if (!IsGlobalBuffer(sbuf) || !IsSharedBuffer(dbuf) ||
        src->region.size() != sbuf->shape.size() ||
        dst->region.size() != dbuf->shape.size()) {
      return false;
    }
    int64_t bytes = dbuf->dtype.bytes() * dbuf->dtype.lanes();
    for (size_t d = 0; d < dbuf->shape.size(); ++d) {
      const auto *dim = dbuf->shape[d].as<IntImmNode>();
      if (dim == nullptr || !analyzer_.CanProveEqual(dst->region[d]->min, 0) ||
          !analyzer_.CanProveEqual(dst->region[d]->extent, dbuf->shape[d])) {
        return false;
      }
      bytes *= dim->value;
    }
    if (bytes > kMaxBytes || dbuf->dtype.lanes() != 1 ||
        sbuf->dtype.lanes() != 1) {
      return false;
    }
    for (size_t d = 0; d < sbuf->shape.size(); ++d) {
      const Range &r = src->region[d];
      if (ReadsMemory(r->min) || !analyzer_.CanProve(r->min >= 0)) {
        return false;
      }
      if (!analyzer_.CanProve(r->min + r->extent <= sbuf->shape[d])) {
        guarded->push_back(d);
      }
      if (!is_one(r->extent)) {
        spanned->push_back(d);
      }
    }
    // The spanned dimensions must be the buffer's, in order (a buffer of one
    // element may come from a fully indexed region).
    if (spanned->size() != dbuf->shape.size()) {
      if (!spanned->empty() || dbuf->shape.size() != 1 ||
          !is_one(dbuf->shape[0])) {
        return false;
      }
      spanned->push_back(sbuf->shape.size() - 1);
    }
    for (size_t d = 0; d < spanned->size(); ++d) {
      if (!analyzer_.CanProveEqual(src->region[(*spanned)[d]]->extent,
                                   dbuf->shape[d])) {
        return false;
      }
    }
    return true;
  }

  // Whether `stmt` may write `source`: anything but a copy reading it.
  static bool TouchesSource(const Stmt &stmt, const Buffer &source) {
    if (auto copy = AsTileCall(stmt, Copy::Get())) {
      if (copy.value()->args.size() >= 2 &&
          NormalizeToBufferRegion(copy.value()->args[0])
              ->buffer.same_as(source) &&
          !NormalizeToBufferRegion(copy.value()->args[1])
               ->buffer.same_as(source)) {
        return false;
      }
    }
    // Reads are fine; any store, atomic or tile op on the source is not.
    bool writes = false;
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>()) {
        writes = writes || store->buffer.same_as(source);
      } else if (const auto *eval = node.as<EvaluateNode>()) {
        if (eval->value.as<CallNode>()) {
          auto uses = BufferUseCounter::Count(GetRef<Stmt>(eval));
          auto it = uses.find(source->data.get());
          writes = writes || (it != uses.end() && it->second > 0);
        }
      }
    });
    return writes;
  }

  std::unordered_map<const VarNode *, int> uses_;
  std::unordered_set<const VarNode *> removed_;
  arith::Analyzer analyzer_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPUDirectGlobalReads() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return DirectGlobalReadRewriter::Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUDirectGlobalReads", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.DirectGlobalReads",
                        XPUDirectGlobalReads);
}

} // namespace transform

} // namespace tl
} // namespace tvm
