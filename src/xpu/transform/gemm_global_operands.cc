/*!
 * \file tl/xpu/transform/gemm_global_operands.cc
 * \brief Feed xpu.dpas GEMM operands straight from global memory.
 *
 * On Intel Xe2, a DPAS GEMM that reads its operands from shared local memory
 * is capped by SLM bandwidth (about a quarter of peak on BMG). Reading them
 * from global memory with 2D block loads and prefetches, as
 * tilelang/xpu/intrinsics/dpas_macro_generator.py does for T.gemm on global
 * regions, runs at 80-95% of oneDNN. This pass rewrites the usual
 *
 *     T.copy(A[i0 : i0 + BM, k0 : k0 + BK], A_shared)
 *     ...
 *     T.gemm(A_shared, B_shared, C_local)
 *
 * into T.gemm(A[i0 : i0 + BM, k0 : k0 + BK], ..., C_local), drops the copy and,
 * once nothing uses it, the shared buffer. It only fires when the result is
 * the same:
 *
 *  - the shared buffer is written by that one copy and read only by GEMMs that
 *    follow it in the same statement sequence, directly or nested in a later
 *    statement such as a loop, as their A or B operand, over the whole
 *    buffer;
 *  - nothing between the copy and those GEMMs touches the source tensor,
 *    except other copies reading it, and the source indices do not read
 *    memory;
 *  - the source region is provably inside the tensor, except along the
 *    tile's row dimension: a T.copy reads a row outside the tensor as zero,
 *    and so do 2D block loads and the GEMM's per-element fallback (as in
 *    varlen attention, whose last tile of a sequence can run past the end).
 *    A copy given another out-of-bounds value (T.annotate_safe_value) must
 *    stay in bounds;
 *  - each GEMM selects xpu.dpas, and the source tensor qualifies for 2D
 *    block loads (row-major, static shape, 8- or 16-bit elements, rows of at
 *    least 64 bytes and a multiple of 16): the copy spans the last dimension
 *    and at most one other, the tile's rows, and indexes the rest (batch,
 *    head), as in Q[b, s0 : s0 + BM, h, :] of a [batch, seq, heads, dim]
 *    tensor;
 *  - a transposed operand is 16-bit, or an int8 B, and its region starts on a
 *    32-bit word along the contiguous dimension, so transposed block loads
 *    can read it (DpasIntrinEmitter._block_io_mode).
 *
 * A pipelined loop (T.Pipelined) whose copies the pass removes loses its
 * num_stages: see VisitStmt_(const ForNode *).
 *
 * The rewrite changes what T.alloc_shared means on XPU: the buffer may no
 * longer exist. It is on by default because it makes GEMMs up to 1.4x and
 * flash attention 2-3x faster on BMG; tl.xpu_gemm_global_operands = False
 * turns it off.
 */

#include "op/builtin.h"
#include "op/copy.h"
#include "op/gemm.h"
#include "op/operator.h"
#include "op/utils.h"
#include "xpu/op/gemm.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// References to each buffer's data variable: loads, stores, bare uses (such
// as access pointers) and mentions in block metadata.
class BufferUseCounter : public StmtExprVisitor {
public:
  static std::unordered_map<const VarNode *, int> Count(const Stmt &stmt) {
    BufferUseCounter counter;
    counter(stmt);
    return std::move(counter.counts_);
  }

private:
  void VisitExpr_(const VarNode *op) final { ++counts_[op]; }
  void VisitExpr_(const BufferLoadNode *op) final {
    ++counts_[op->buffer->data.get()];
    StmtExprVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    ++counts_[op->buffer->data.get()];
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const SBlockNode *op) final {
    for (const auto &regions : {op->reads, op->writes}) {
      for (const BufferRegion &region : regions) {
        ++counts_[region->buffer->data.get()];
      }
    }
    for (const MatchBufferRegion &match : op->match_buffers) {
      ++counts_[match->source->buffer->data.get()];
    }
    // Layout annotations and the like are keyed by buffer or data variable.
    for (const auto &[key, value] : op->annotations) {
      if (auto map = value.as<ffi::Map<ffi::Any, ffi::Any>>()) {
        for (const auto &[k, v] : map.value()) {
          if (auto buf = k.as<Buffer>()) {
            ++counts_[buf.value()->data.get()];
          } else if (auto var = k.as<Var>()) {
            ++counts_[var.value().get()];
          }
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::unordered_map<const VarNode *, int> counts_;
};

// The tile-op call of `stmt` if it is `Evaluate(op(...))`.
std::optional<Call> AsTileCall(const Stmt &stmt, const Op &op) {
  if (const auto *eval = stmt.as<EvaluateNode>()) {
    if (const auto *call = eval->value.as<CallNode>()) {
      if (call->op.same_as(op)) {
        return GetRef<Call>(call);
      }
    }
  }
  return std::nullopt;
}

bool ReadsMemory(const PrimExpr &expr) {
  bool reads = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
      reads = true;
    }
  });
  return reads;
}

// Mirrors DpasIntrinEmitter._block_io_surface (dpas_macro_generator.py):
// whether 2D block loads can read the matrices whose rows run along
// dimension `row_dim` of `buf` and whose columns are its last dimension
// (row-major, static shape, contiguous). The pitch is the row dimension's
// stride, so dimensions between the two, such as heads in
// [batch, seq, heads, dim], are allowed.
bool QualifiesForBlockIO(const Buffer &buf, size_t row_dim) {
  const size_t ndim = buf->shape.size();
  if (ndim < 2 || row_dim + 1 >= ndim || buf->dtype.lanes() != 1) {
    return false;
  }
  std::vector<int64_t> shape;
  for (const PrimExpr &dim : buf->shape) {
    const auto *imm = dim.as<IntImmNode>();
    if (imm == nullptr) {
      return false;
    }
    shape.push_back(imm->value);
  }
  if (!buf->strides.empty()) {
    int64_t compact = 1;
    for (size_t d = ndim; d-- > 0;) {
      const auto *stride = buf->strides[d].as<IntImmNode>();
      if (stride == nullptr || stride->value != compact) {
        return false;
      }
      compact *= shape[d];
    }
  }
  const int64_t esize = buf->dtype.bytes();
  const int64_t width = shape[ndim - 1] * esize;
  int64_t pitch = esize;
  for (size_t d = row_dim + 1; d < ndim; ++d) {
    pitch *= shape[d];
  }
  constexpr int64_t kLimit = int64_t{1} << 24;
  return (esize == 1 || esize == 2) && width >= 64 && width % 16 == 0 &&
         pitch % 16 == 0 && pitch < kLimit && shape[row_dim] < kLimit;
}

// Replaces operand `slot` of the GEMMs that read `shared` with `region`.
// With `unbounded_rows`, the region may reach past the tensor's rows; the
// GEMM is annotated (xpu_unbounded_rows_a / _b) so that its per-element
// fallback reads those rows as zero, as T.copy and block loads do.
class GemmOperandReplacer : public StmtExprMutator {
public:
  GemmOperandReplacer(const Buffer &shared, PrimExpr region,
                      bool unbounded_rows)
      : shared_(shared), region_(std::move(region)),
        unbounded_rows_(unbounded_rows) {}

private:
  Stmt VisitStmt_(const EvaluateNode *op) final {
    auto call = AsTileCall(GetRef<Stmt>(op), Gemm::Get());
    if (!call) {
      return StmtExprMutator::VisitStmt_(op);
    }
    Call new_call = call.value();
    for (int slot = 0; slot < 2; ++slot) {
      if (NormalizeToBufferRegion(new_call->args[slot])
              ->buffer.same_as(shared_)) {
        CallNode *node = new_call.CopyOnWrite();
        node->args.Set(slot, region_);
        if (unbounded_rows_) {
          node->annotations.Set(slot == 0 ? "xpu_unbounded_rows_a"
                                          : "xpu_unbounded_rows_b",
                                Bool(true));
        }
      }
    }
    return Evaluate(new_call);
  }

  const Buffer &shared_;
  PrimExpr region_;
  bool unbounded_rows_;
};

// The GEMM calls anywhere inside a statement.
std::vector<Call> CollectGemms(const Stmt &stmt) {
  std::vector<Call> gemms;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (const auto *eval = node.as<EvaluateNode>()) {
      if (auto call = AsTileCall(GetRef<Stmt>(eval), Gemm::Get())) {
        gemms.push_back(call.value());
      }
    }
  });
  return gemms;
}

class GemmGlobalOperandRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined()) {
      return func;
    }
    GemmGlobalOperandRewriter rewriter(target.value(),
                                       BufferUseCounter::Count(func->body));
    PostOrderVisit(func->body, [&](const ObjectRef &node) {
      if (const auto *block = node.as<SBlockNode>()) {
        if (auto map = block->annotations.Get(attr::kSafeValueMap)) {
          for (const auto &[var, value] :
               Downcast<ffi::Map<Var, PrimExpr>>(map.value())) {
            rewriter.custom_oob_.insert(var.get());
          }
        }
      }
    });
    Stmt body = rewriter(func->body);
    if (rewriter.removed_.empty()) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  GemmGlobalOperandRewriter(Target target,
                            std::unordered_map<const VarNode *, int> uses)
      : target_(std::move(target)), uses_(std::move(uses)) {}

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      analyzer_.Bind(iv->var, Range::FromMinExtent(0, op->value));
      const std::string tag = iv->thread_tag;
      if (tag.rfind("threadIdx.", 0) == 0) {
        const auto *extent = op->value.as<IntImmNode>();
        thread_extents_[tag] = extent ? extent->value : -1;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  // A pipelined loop whose copies this pass removes runs as a plain loop.
  // XPU has no asynchronous copies, so extra stages would only reorder the
  // loop's remaining synchronous work, and the GEMMs' prefetches already
  // look one iteration ahead. Kept, they cost the attention backward's
  // single-accumulator dK and dV kernels 2-3x (more live registers, private
  // memory) and change nothing in forward attention or GEMMs.
  Stmt VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    const size_t removed_before = removed_.size();
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    if (removed_.size() == removed_before) {
      return stmt;
    }
    For loop = Downcast<For>(stmt);
    bool pipelined = false;
    for (const char *key :
         {"num_stages", "tl_pipeline_order", "tl_pipeline_stage"}) {
      if (loop->annotations.count(key)) {
        loop.CopyOnWrite()->annotations.erase(key);
        pipelined = true;
      }
    }
    return pipelined ? Stmt(loop) : stmt;
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    const auto *block = stmt.as<SBlockNode>();
    Array<Buffer> kept;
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
      if (TryRewrite(&seq, i)) {
        dropped[i] = true;
      }
    }
    Array<Stmt> out;
    for (size_t i = 0; i < seq.size(); ++i) {
      if (!dropped[i]) {
        out.push_back(seq[i]);
      }
    }
    return out.size() == 1 ? out[0] : SeqStmt(out);
  }

  // Rewrite the GEMMs fed by the copy at (*seq)[i]; true if the copy can go.
  bool TryRewrite(std::vector<Stmt> *seq, size_t i) {
    auto copy = AsTileCall((*seq)[i], Copy::Get());
    if (!copy || copy.value()->args.size() < 2) {
      return false;
    }
    const PrimExpr &src_arg = copy.value()->args[0];
    const BufferRegion src = NormalizeToBufferRegion(src_arg);
    const BufferRegion dst = NormalizeToBufferRegion(copy.value()->args[1]);
    bool unbounded_rows = false;
    if (!SourceQualifies(src, dst, &unbounded_rows)) {
      return false;
    }
    const Buffer &shared = dst->buffer;
    const int block_size = BlockSize();
    if (block_size <= 0) {
      return false;
    }

    // GEMM reads of `shared` in the statements after the copy: directly, or
    // nested in them (a copy hoisted out of a loop, like Q in attention).
    int reads = 0;
    size_t last = i;
    bool nested = false;
    for (size_t j = i + 1; j < seq->size(); ++j) {
      const bool direct = AsTileCall((*seq)[j], Gemm::Get()).has_value();
      int hits = 0;
      for (const Call &gemm_call : CollectGemms((*seq)[j])) {
        TileOperator tile_op = ParseOperator(gemm_call);
        const auto *gemm = tile_op.as<GemmNode>();
        if (gemm == nullptr) {
          continue;
        }
        const bool a_hit = gemm->a_.same_as(shared);
        const bool b_hit = gemm->b_.same_as(shared);
        if (!a_hit && !b_hit) {
          continue;
        }
        if ((a_hit && (!IsFull(gemm->aRegion_) ||
                       (gemm->transA_ && !TransposeLoadable(src, 0)))) ||
            (b_hit && (!IsFull(gemm->bRegion_) ||
                       (gemm->transB_ && !TransposeLoadable(src, 1)))) ||
            !xpu::CanUseDpas(*gemm, block_size, target_)) {
          return false;
        }
        hits += static_cast<int>(a_hit) + static_cast<int>(b_hit);
      }
      if (hits > 0) {
        reads += hits;
        last = j;
        nested = nested || !direct;
      }
    }
    // Every other use of the buffer must be one of these GEMM reads.
    if (reads == 0 || uses_[shared->data.get()] != 1 + reads) {
      return false;
    }
    // Nothing may write the source between the copy and the reads. A nested
    // read can follow anything in its statement (a later loop iteration), so
    // that statement must not touch the source either.
    for (size_t k = i + 1; k < last + (nested ? 1 : 0); ++k) {
      if (TouchesSource((*seq)[k], src->buffer)) {
        return false;
      }
    }

    GemmOperandReplacer replacer(shared, src_arg, unbounded_rows);
    for (size_t j = i + 1; j <= last; ++j) {
      (*seq)[j] = replacer((*seq)[j]);
    }
    removed_.insert(shared->data.get());
    return true;
  }

  // Whether the copy `src` -> `dst` can be replaced by reading `src` in
  // the GEMM; *unbounded_rows tells whether its rows may leave the tensor.
  bool SourceQualifies(const BufferRegion &src, const BufferRegion &dst,
                       bool *unbounded_rows) {
    const Buffer &sbuf = src->buffer;
    const Buffer &dbuf = dst->buffer;
    const size_t ndim = sbuf->shape.size();
    if (!IsGlobalBuffer(sbuf) || !IsSharedBuffer(dbuf) ||
        sbuf->dtype != dbuf->dtype || dbuf->shape.size() != 2 || !IsFull(dst) ||
        ndim < 2 || src->region.size() != ndim) {
      return false;
    }
    // The tile's rows run along one dimension, its columns along the last;
    // the others (batch, head, ...) are indexed (extent 1). The row
    // dimension is the one other dimension the copy spans.
    size_t row_dim = ndim - 2;
    int spanned = 0;
    for (size_t d = 0; d + 1 < ndim; ++d) {
      if (!is_one(src->region[d]->extent)) {
        row_dim = d;
        ++spanned;
      }
    }
    if (spanned > 1 || !QualifiesForBlockIO(sbuf, row_dim)) {
      return false;
    }
    for (size_t d = 0; d < ndim; ++d) {
      const Range &r = src->region[d];
      const PrimExpr extent = d + 1 == ndim  ? dbuf->shape[1]
                              : d == row_dim ? dbuf->shape[0]
                                             : make_const(r->extent.dtype(), 1);
      if (ReadsMemory(r->min) || !analyzer_.CanProveEqual(r->extent, extent)) {
        return false;
      }
      const bool in_bounds =
          analyzer_.CanProve(r->min >= 0) &&
          analyzer_.CanProve(r->min + r->extent <= sbuf->shape[d]);
      if (in_bounds) {
        continue;
      }
      // Rows outside the tensor read as zero either way (see above).
      if (d != row_dim || custom_oob_.count(sbuf->data.get())) {
        return false;
      }
      *unbounded_rows = true;
    }
    return true;
  }

  // Whether transposed 2D block loads can read the transposed operand in
  // `slot` (0 = A, 1 = B) from `src`. They address 32-bit words, and an int8
  // A^T would need bytes of two K rows per word.
  bool TransposeLoadable(const BufferRegion &src, int slot) {
    const int esize = src->buffer->dtype.bytes();
    if (esize == 1 && slot == 0) {
      return false;
    }
    return analyzer_.CanProveEqual(floormod(src->region.back()->min, 4 / esize),
                                   0);
  }

  bool IsFull(const BufferRegion &region) {
    const Buffer &buf = region->buffer;
    if (region->region.size() != buf->shape.size()) {
      return false;
    }
    for (size_t d = 0; d < buf->shape.size(); ++d) {
      if (!analyzer_.CanProveEqual(region->region[d]->min, 0) ||
          !analyzer_.CanProveEqual(region->region[d]->extent, buf->shape[d])) {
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
    auto uses = BufferUseCounter::Count(stmt);
    auto it = uses.find(source->data.get());
    return it != uses.end() && it->second > 0;
  }

  int BlockSize() const {
    int size = 1;
    for (const auto &[tag, extent] : thread_extents_) {
      if (extent <= 0) {
        return -1;
      }
      size *= static_cast<int>(extent);
    }
    return thread_extents_.empty() ? -1 : size;
  }

  Target target_;
  std::unordered_map<const VarNode *, int> uses_;
  std::unordered_map<std::string, int64_t> thread_extents_;
  std::unordered_set<const VarNode *> removed_;
  // Data variables of buffers whose copies read out of bounds as something
  // other than zero.
  std::unordered_set<const VarNode *> custom_oob_;
  arith::Analyzer analyzer_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPUGemmGlobalOperands() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return GemmGlobalOperandRewriter::Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUGemmGlobalOperands", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.GemmGlobalOperands",
                        XPUGemmGlobalOperands);
}

} // namespace transform

} // namespace tl
} // namespace tvm
