/*!
 * \file tl/xpu/transform/stage_pipelined_copies.cc
 * \brief Overlap a pipelined loop's global loads with its compute on XPU.
 *
 * XPU has no asynchronous global->shared copy, so after
 * InjectSoftwarePipeline a pipelined loop such as
 *
 *     for k in T.Pipelined(n, num_stages=2):
 *       T.copy(A[..., (k + 1) * BK], A_shared[(k + 1) % 2])   // next stage
 *       T.gemm(A_shared[k % 2], ..., C_local)                 // this stage
 *
 * copies synchronously: each thread stores to shared memory as soon as its
 * global loads arrive, so the loads' latency is not hidden behind the GEMM.
 * This pass loads into registers where the copy was and stores them to
 * shared memory at the end of the iteration:
 *
 *     for k in ...:
 *       T.copy(A[..., (k + 1) * BK], A_stage)     // global loads issued
 *       T.gemm(A_shared[k % 2], ..., C_local)     // run while they land
 *       T.copy(A_stage, A_shared[(k + 1) % 2])
 *
 * which hides most of the load latency. ThreadSync then needs one barrier
 * per iteration, before the GEMM: the stores write the stage the GEMM does
 * not read. fp16 4096^3 GEMM with shared operands on BMG, 256-row tiles:
 * 37-45 TFLOPS before, 59-68 after (docs/compiler_internals/
 * xpu_backend_design.md).
 *
 * A copy is staged when it reads a global tensor and writes one stage of a
 * shared buffer (a single index along the buffer's leading dimension), and
 * every later statement of the loop body touches that buffer only through
 * stages provably different from it. Its global loads stay where they were,
 * so only the shared store moves, past statements that cannot observe it.
 * The staged registers are bounded per thread (kMaxStagedBytesPerThread).
 */

#include "op/builtin.h"
#include "op/copy.h"
#include "op/utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

// Register budget for all copies staged in one loop. At 256 threads this
// stages a 256x64 and a 128x64 fp16 tile; larger tiles risk spills.
constexpr int64_t kMaxStagedBytesPerThread = 256;

// The copy call of `stmt`, a bare Evaluate or a plain block around one.
std::optional<Call> AsCopy(const Stmt &stmt) {
  Stmt body = stmt;
  if (const auto *realize = body.as<SBlockRealizeNode>()) {
    const SBlock &block = realize->block;
    if (!is_one(realize->predicate) || !block->iter_vars.empty() ||
        !block->alloc_buffers.empty() || !block->match_buffers.empty() ||
        block->init.defined()) {
      return std::nullopt;
    }
    body = block->body;
  }
  if (const auto *eval = body.as<EvaluateNode>()) {
    if (const auto *call = eval->value.as<CallNode>()) {
      if (call->op.same_as(Copy::Get()) && call->args.size() == 2) {
        return ffi::GetRef<Call>(call);
      }
    }
  }
  return std::nullopt;
}

PrimExpr MakeRegion(const BufferRegion &region, int access_mask) {
  Array<PrimExpr> mins;
  Array<PrimExpr> args;
  for (const Range &r : region->region) {
    mins.push_back(r->min);
  }
  args.push_back(BufferLoad(region->buffer, mins));
  args.push_back(IntImm(DataType::Int(32), access_mask));
  for (const Range &r : region->region) {
    args.push_back(r->extent);
  }
  return Call(DataType::Handle(), tl::region(), args);
}

class PipelinedCopyStager : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    PipelinedCopyStager stager;
    Stmt body = stager(func->body);
    if (!stager.changed_) {
      return func;
    }
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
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

  // Allocate the staging fragments in the block that allocates their shared
  // buffer.
  Stmt VisitStmt_(const SBlockNode *op) final {
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    if (pending_.empty()) {
      return stmt;
    }
    SBlock block = Downcast<SBlock>(stmt);
    Array<Buffer> allocs = block->alloc_buffers;
    bool added = false;
    for (const Buffer &buf : op->alloc_buffers) {
      auto it = pending_.find(buf->data.get());
      if (it == pending_.end()) {
        continue;
      }
      for (const Buffer &stage : it->second) {
        allocs.push_back(stage);
      }
      pending_.erase(it);
      added = true;
    }
    if (!added) {
      return stmt;
    }
    block.CopyOnWrite()->alloc_buffers = allocs;
    return block;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    auto stages = loop->annotations.Get("tl_pipelined_num_stages");
    const auto *seq = loop->body.as<SeqStmtNode>();
    if (!stages || seq == nullptr) {
      return loop;
    }
    const int threads = BlockSize();
    if (threads <= 0) {
      return loop;
    }
    std::vector<Stmt> body(seq->seq.begin(), seq->seq.end());
    std::vector<Stmt> stores;
    int64_t staged_bytes = 0;
    for (size_t i = 0; i < body.size(); ++i) {
      auto copy = AsCopy(body[i]);
      if (!copy) {
        continue;
      }
      const BufferRegion src = NormalizeToBufferRegion(copy.value()->args[0]);
      const BufferRegion dst = NormalizeToBufferRegion(copy.value()->args[1]);
      std::optional<Buffer> stage = MakeStage(src, dst);
      if (!stage || copy.value()->annotations.count("dst_block")) {
        continue;
      }
      const int64_t bytes = StageBytes(stage.value(), threads);
      if (bytes < 0 || staged_bytes + bytes > kMaxStagedBytesPerThread) {
        continue;
      }
      const PrimExpr version = dst->region[0]->min;
      bool disjoint = true;
      for (size_t j = i + 1; j < body.size() && disjoint; ++j) {
        disjoint = OnlyOtherStages(body[j], dst->buffer, version);
      }
      if (!disjoint) {
        continue;
      }
      Array<Range> full;
      for (const PrimExpr &extent : stage.value()->shape) {
        full.push_back(Range::FromMinExtent(0, extent));
      }
      const BufferRegion stage_region(stage.value(), full);
      Call load = copy.value();
      load.CopyOnWrite()->args.Set(1, MakeRegion(stage_region, 2));
      Call store = copy.value();
      store.CopyOnWrite()->args = {MakeRegion(stage_region, 1),
                                   MakeRegion(dst, 2)};
      body[i] = Evaluate(load);
      stores.push_back(Evaluate(store));
      pending_[dst->buffer->data.get()].push_back(stage.value());
      staged_bytes += bytes;
    }
    if (stores.empty()) {
      return loop;
    }
    body.insert(body.end(), stores.begin(), stores.end());
    loop.CopyOnWrite()->body = SeqStmt(body);
    changed_ = true;
    return loop;
  }

  // A fragment holding one stage of `dst`, if the copy `src` -> `dst` reads
  // a global tensor and writes one stage of a shared buffer.
  static std::optional<Buffer> MakeStage(const BufferRegion &src,
                                         const BufferRegion &dst) {
    const Buffer &buf = dst->buffer;
    if (!IsGlobalBuffer(src->buffer) || !IsSharedBuffer(buf) ||
        buf->shape.size() < 2 || dst->region.size() != buf->shape.size() ||
        !is_one(dst->region[0]->extent)) {
      return std::nullopt;
    }
    Array<PrimExpr> shape;
    for (size_t d = 1; d < dst->region.size(); ++d) {
      const PrimExpr &extent = dst->region[d]->extent;
      if (!extent.as<IntImmNode>()) {
        return std::nullopt;
      }
      if (!is_one(extent)) {
        shape.push_back(extent);
      }
    }
    if (shape.empty()) {
      return std::nullopt;
    }
    return decl_buffer(shape, buf->dtype, buf->name + "_stage",
                       "local.fragment");
  }

  static int64_t StageBytes(const Buffer &stage, int threads) {
    int64_t elems = 1;
    for (const PrimExpr &extent : stage->shape) {
      elems *= extent.as<IntImmNode>()->value;
    }
    return (elems * stage->dtype.bytes() + threads - 1) / threads;
  }

  // Whether `stmt` touches `buf` only in stages other than `version`: every
  // access names a single leading index provably different from it. Block
  // read/write summaries are ignored; they may be relaxed to all stages, and
  // the accesses themselves are in the body (tile ops name their operands
  // with tl.region).
  bool OnlyOtherStages(const Stmt &stmt, const Buffer &buf,
                       const PrimExpr &version) {
    const VarNode *data = buf->data.get();
    bool ok = true;
    auto check = [&](const PrimExpr &index) {
      ok = ok && index.dtype().is_scalar() && DifferentStages(index, version);
    };
    auto names_buf = [&](const PrimExpr &arg) {
      const auto *load = arg.as<BufferLoadNode>();
      return (load != nullptr && load->buffer->data.get() == data) ||
             arg.get() == data;
    };
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (!ok) {
        return;
      }
      if (const auto *load = node.as<BufferLoadNode>()) {
        if (load->buffer->data.get() == data) {
          check(load->indices[0]);
        }
      } else if (const auto *store = node.as<BufferStoreNode>()) {
        if (store->buffer->data.get() == data) {
          check(store->indices[0]);
        }
      } else if (const auto *call = node.as<CallNode>()) {
        if (call->op.same_as(tl::region()) && names_buf(call->args[0])) {
          // region(BufferLoad(buf, mins), mask, extent_0, ...)
          ok = call->args.size() > 2 && is_one(call->args[2]);
        } else if (call->op.same_as(tl::access_ptr()) ||
                   call->op.same_as(builtin::address_of()) ||
                   call->op.same_as(builtin::tvm_access_ptr())) {
          // A pointer may reach past its element into other stages.
          for (const PrimExpr &arg : call->args) {
            ok = ok && !names_buf(arg);
          }
        }
      } else if (const auto *block = node.as<SBlockNode>()) {
        for (const MatchBufferRegion &match : block->match_buffers) {
          if (match->source->buffer->data.get() == data) {
            ok = false;
            return;
          }
        }
      } else if (const auto *var = node.as<VarNode>()) {
        // The data pointer used directly (an alias, a pointer argument).
        if (var == data) {
          ok = false;
        }
      }
    });
    return ok;
  }

  // Whether stage indices `a` and `b` always differ. Besides what the
  // analyzer proves (k % 2 vs (k + 1) % 2), (x + c1) % S and (x + c2) % S
  // differ whenever c1 - c2 is not a multiple of S.
  bool DifferentStages(const PrimExpr &a, const PrimExpr &b) {
    if (analyzer_.CanProve(a != b)) {
      return true;
    }
    const auto *ma = a.as<FloorModNode>();
    const auto *mb = b.as<FloorModNode>();
    if (ma == nullptr || mb == nullptr) {
      return false;
    }
    const auto *sa = ma->b.as<IntImmNode>();
    const auto *sb = mb->b.as<IntImmNode>();
    if (sa == nullptr || sb == nullptr || sa->value != sb->value ||
        sa->value <= 0) {
      return false;
    }
    const auto *diff = analyzer_.Simplify(ma->a - mb->a).as<IntImmNode>();
    return diff != nullptr && diff->value % sa->value != 0;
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

  arith::Analyzer analyzer_;
  std::unordered_map<std::string, int64_t> thread_extents_;
  // Staging fragments to allocate, by the data variable of their shared
  // buffer.
  std::unordered_map<const VarNode *, std::vector<Buffer>> pending_;
  bool changed_{false};
};

} // namespace

namespace transform {

tvm::transform::Pass XPUStagePipelinedCopies() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    return PipelinedCopyStager::Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUStagePipelinedCopies", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.StagePipelinedCopies",
                        XPUStagePipelinedCopies);
}

} // namespace transform

} // namespace tl
} // namespace tvm
