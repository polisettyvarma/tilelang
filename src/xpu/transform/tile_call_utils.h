/*!
 * \file tl/xpu/transform/tile_call_utils.h
 * \brief Helpers shared by the XPU passes that rewrite tile-op calls.
 */
#ifndef TILELANG_XPU_TRANSFORM_TILE_CALL_UTILS_H_
#define TILELANG_XPU_TRANSFORM_TILE_CALL_UTILS_H_

#include <tvm/ir/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <optional>
#include <unordered_map>
#include <utility>

namespace tvm {
namespace tl {
namespace xpu {

// References to each buffer's data variable: loads, stores, bare uses (such
// as access pointers) and mentions in block metadata.
class BufferUseCounter : public tirx::StmtExprVisitor {
public:
  static std::unordered_map<const tirx::VarNode *, int>
  Count(const tirx::Stmt &stmt) {
    BufferUseCounter counter;
    counter(stmt);
    return std::move(counter.counts_);
  }

private:
  void VisitExpr_(const tirx::VarNode *op) final { ++counts_[op]; }
  void VisitExpr_(const tirx::BufferLoadNode *op) final {
    ++counts_[op->buffer->data.get()];
    StmtExprVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const tirx::BufferStoreNode *op) final {
    ++counts_[op->buffer->data.get()];
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const tirx::SBlockNode *op) final {
    for (const auto &regions : {op->reads, op->writes}) {
      for (const tirx::BufferRegion &region : regions) {
        ++counts_[region->buffer->data.get()];
      }
    }
    for (const tirx::MatchBufferRegion &match : op->match_buffers) {
      ++counts_[match->source->buffer->data.get()];
    }
    // Layout annotations and the like are keyed by buffer or data variable.
    for (const auto &[key, value] : op->annotations) {
      if (auto map = value.as<ffi::Map<ffi::Any, ffi::Any>>()) {
        for (const auto &[k, v] : map.value()) {
          if (auto buf = k.as<tirx::Buffer>()) {
            ++counts_[buf.value()->data.get()];
          } else if (auto var = k.as<tirx::Var>()) {
            ++counts_[var.value().get()];
          }
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  std::unordered_map<const tirx::VarNode *, int> counts_;
};

// The tile-op call of `stmt` if it is `Evaluate(op(...))`.
inline std::optional<tirx::Call> AsTileCall(const tirx::Stmt &stmt,
                                            const Op &op) {
  if (const auto *eval = stmt.as<tirx::EvaluateNode>()) {
    if (const auto *call = eval->value.as<tirx::CallNode>()) {
      if (call->op.same_as(op)) {
        return GetRef<tirx::Call>(call);
      }
    }
  }
  return std::nullopt;
}

} // namespace xpu
} // namespace tl
} // namespace tvm

#endif // TILELANG_XPU_TRANSFORM_TILE_CALL_UTILS_H_
