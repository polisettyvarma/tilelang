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
 *    follow it in the same statement sequence, as their A or B operand, over
 *    the whole buffer;
 *  - nothing between the copy and those GEMMs touches the source tensor,
 *    except other copies reading it, and the source indices do not read
 *    memory;
 *  - the source region is provably inside the tensor (T.copy would guard a
 *    partial tile; the GEMM does not);
 *  - each GEMM selects xpu.dpas, and the source tensor qualifies for 2D
 *    block loads (2D, row-major, static shape, 8- or 16-bit elements, rows of
 *    at least 64 bytes and a multiple of 16);
 *  - a transposed operand is 16-bit, or an int8 B, and its region starts on a
 *    32-bit word along the contiguous dimension, so transposed block loads
 *    can read it (DpasIntrinEmitter._block_io_mode).
 *
 * The rewrite changes what T.alloc_shared means on XPU (the buffer may no
 * longer exist), so it is off unless tl.xpu_gemm_global_operands is set.
 */

#include "op/copy.h"
#include "op/gemm.h"
#include "op/operator.h"
#include "op/utils.h"
#include "xpu/op/gemm.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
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

// Mirrors DpasIntrinEmitter._block_io_params: whether 2D block loads can
// read `buf` (dpas_macro_generator.py).
bool QualifiesForBlockIO(const Buffer &buf) {
  if (buf->shape.size() != 2 || buf->dtype.lanes() != 1) {
    return false;
  }
  const auto *rows = buf->shape[0].as<IntImmNode>();
  const auto *cols = buf->shape[1].as<IntImmNode>();
  if (rows == nullptr || cols == nullptr) {
    return false;
  }
  if (!buf->strides.empty()) {
    const auto *s0 = buf->strides[0].as<IntImmNode>();
    const auto *s1 = buf->strides[1].as<IntImmNode>();
    if (s0 == nullptr || s1 == nullptr || s0->value != cols->value ||
        s1->value != 1) {
      return false;
    }
  }
  const int64_t esize = buf->dtype.bytes();
  const int64_t width = cols->value * esize;
  constexpr int64_t kLimit = int64_t{1} << 24;
  return (esize == 1 || esize == 2) && width >= 64 && width % 16 == 0 &&
         width < kLimit && rows->value < kLimit;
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

  Stmt VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    return StmtExprMutator::VisitStmt_(op);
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
    if (!SourceQualifies(src, dst)) {
      return false;
    }
    const Buffer &shared = dst->buffer;
    const int block_size = BlockSize();
    if (block_size <= 0) {
      return false;
    }

    // (statement index, operand slot) of every GEMM read of `shared`.
    std::vector<std::pair<size_t, int>> slots;
    size_t last = i;
    for (size_t j = i + 1; j < seq->size(); ++j) {
      auto gemm_call = AsTileCall((*seq)[j], Gemm::Get());
      if (!gemm_call) {
        continue;
      }
      TileOperator tile_op = ParseOperator(gemm_call.value());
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
      if (a_hit) {
        slots.emplace_back(j, 0);
      }
      if (b_hit) {
        slots.emplace_back(j, 1);
      }
      last = j;
    }
    // Every other use of the buffer must be one of these GEMM reads.
    if (slots.empty() ||
        uses_[shared->data.get()] != 1 + static_cast<int>(slots.size())) {
      return false;
    }
    for (size_t k = i + 1; k < last; ++k) {
      if (TouchesSource((*seq)[k], src->buffer)) {
        return false;
      }
    }

    for (const auto &[j, slot] : slots) {
      Call gemm_call = AsTileCall((*seq)[j], Gemm::Get()).value();
      gemm_call.CopyOnWrite()->args.Set(slot, src_arg);
      (*seq)[j] = Evaluate(gemm_call);
    }
    removed_.insert(shared->data.get());
    return true;
  }

  bool SourceQualifies(const BufferRegion &src, const BufferRegion &dst) {
    const Buffer &sbuf = src->buffer;
    const Buffer &dbuf = dst->buffer;
    if (!IsGlobalBuffer(sbuf) || !IsSharedBuffer(dbuf) ||
        sbuf->dtype != dbuf->dtype || dbuf->shape.size() != 2 || !IsFull(dst) ||
        !QualifiesForBlockIO(sbuf) || src->region.size() != 2) {
      return false;
    }
    for (size_t d = 0; d < 2; ++d) {
      const Range &r = src->region[d];
      if (ReadsMemory(r->min) ||
          !analyzer_.CanProveEqual(r->extent, dbuf->shape[d]) ||
          !analyzer_.CanProve(r->min >= 0) ||
          !analyzer_.CanProve(r->min + r->extent <= sbuf->shape[d])) {
        return false;
      }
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
    return analyzer_.CanProveEqual(floormod(src->region[1]->min, 4 / esize), 0);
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
