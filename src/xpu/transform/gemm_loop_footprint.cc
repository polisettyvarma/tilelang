/*!
 * \file tl/xpu/transform/gemm_loop_footprint.cc
 * \brief Annotate each GEMM with the bytes of global operand tiles that all
 * GEMMs of its loop read per iteration.
 *
 * Whether software pipelining a GEMM's K steps pays depends on how much of
 * the L1 cache the loop's loads take (see PIPELINE_L1_BYTES in
 * tilelang/xpu/op/gemm/gemm_dpas.py). A GEMM sees only its own operands when
 * it is lowered, but the loads of the other GEMMs in the same loop compete
 * for the same cache: attention's K and V tiles, for example. This pass sums,
 * per serial loop, the global operand tiles that change with the loop
 * variable, each buffer once (the largest of its tiles, so that GEMMs reading
 * the same tile count it once), and stores the sum on every GEMM of the loop
 * as `xpu_loop_streamed_bytes`. GEMMs outside a loop count all their global
 * tiles. A tile of unknown size makes the sum -1 (unknown).
 *
 * The loop of a GEMM is its nearest enclosing serial loop, the one
 * LowerTileOp derives the GEMM's `mbar_phase_expr` from.
 */

#include "op/gemm.h"
#include "op/utils.h"
#include "xpu/transform/tile_call_utils.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

using xpu::AsTileCall;

constexpr const char *kAnnotation = "xpu_loop_streamed_bytes";

// Bytes of `region` if it is a global tile that changes with `loop_var`
// (any global tile if there is no loop); 0 if it does not count, -1 if its
// size is unknown.
int64_t StreamedBytes(const BufferRegion &region, const ForNode *loop) {
  const Buffer &buf = region->buffer;
  if (!IsGlobalBuffer(buf)) {
    return 0;
  }
  if (loop != nullptr) {
    bool varies = false;
    for (const Range &r : region->region) {
      varies = varies || UsesVar(r->min, [&](const VarNode *v) {
                 return v == loop->loop_var.get();
               });
    }
    if (!varies) {
      return 0;
    }
  }
  // In bits: int4 is packed two per byte.
  int64_t bits = int64_t{buf->dtype.bits()} * buf->dtype.lanes();
  for (const Range &r : region->region) {
    const auto *extent = r->extent.as<IntImmNode>();
    if (extent == nullptr) {
      return -1;
    }
    bits *= extent->value;
  }
  return (bits + 7) / 8;
}

// Per loop (nullptr: outside any serial loop), per buffer, the largest
// streamed tile; -1 marks an unknown size.
class FootprintCollector : public StmtVisitor {
public:
  std::unordered_map<const ForNode *,
                     std::unordered_map<const VarNode *, int64_t>>
      tiles;

private:
  void VisitStmt_(const ForNode *op) final {
    bool serial = op->kind == ForKind::kSerial;
    if (serial) {
      loops_.push_back(op);
    }
    StmtVisitor::VisitStmt_(op);
    if (serial) {
      loops_.pop_back();
    }
  }

  void VisitStmt_(const EvaluateNode *op) final {
    auto call = AsTileCall(GetRef<Stmt>(op), Gemm::Get());
    if (!call) {
      return;
    }
    const ForNode *loop = loops_.empty() ? nullptr : loops_.back();
    auto &per_buffer = tiles[loop];
    for (int slot = 0; slot < 2; ++slot) {
      BufferRegion region = NormalizeToBufferRegion(call.value()->args[slot]);
      int64_t bytes = StreamedBytes(region, loop);
      int64_t &kept = per_buffer[region->buffer->data.get()];
      kept = (bytes < 0 || kept < 0) ? -1 : std::max(kept, bytes);
    }
  }

  std::vector<const ForNode *> loops_;
};

class FootprintAnnotator : public StmtMutator {
public:
  explicit FootprintAnnotator(std::unordered_map<const ForNode *, int64_t> sums)
      : sums_(std::move(sums)) {}

private:
  Stmt VisitStmt_(const ForNode *op) final {
    bool serial = op->kind == ForKind::kSerial;
    if (serial) {
      loops_.push_back(op);
    }
    Stmt stmt = StmtMutator::VisitStmt_(op);
    if (serial) {
      loops_.pop_back();
    }
    return stmt;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    auto call = AsTileCall(GetRef<Stmt>(op), Gemm::Get());
    if (!call) {
      return GetRef<Stmt>(op);
    }
    const ForNode *loop = loops_.empty() ? nullptr : loops_.back();
    Call new_call = call.value();
    new_call.CopyOnWrite()->annotations.Set(
        kAnnotation, IntImm(DataType::Int(64), sums_.at(loop)));
    return Evaluate(new_call);
  }

  std::unordered_map<const ForNode *, int64_t> sums_;
  std::vector<const ForNode *> loops_;
};

} // namespace

namespace transform {

tvm::transform::Pass XPUGemmLoopFootprint() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    FootprintCollector collector;
    collector(func->body);
    if (collector.tiles.empty()) {
      return func;
    }
    std::unordered_map<const ForNode *, int64_t> sums;
    for (const auto &[loop, per_buffer] : collector.tiles) {
      int64_t sum = 0;
      for (const auto &[buf, bytes] : per_buffer) {
        sum = (bytes < 0 || sum < 0) ? -1 : sum + bytes;
      }
      sums[loop] = sum;
    }
    func.CopyOnWrite()->body = FootprintAnnotator(std::move(sums))(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPUGemmLoopFootprint", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.GemmLoopFootprint",
                        XPUGemmLoopFootprint);
}

} // namespace transform

} // namespace tl
} // namespace tvm
