/*!
 * \file tl/xpu/transform/scalarize_bool_vector_loops.cc
 * \brief Unroll, instead of vectorize, loops that convert to or from bool.
 *
 * Bool buffers are stored as int8 by the time loops are vectorized, and each
 * access converts: a copy of a bool mask, T.copy(mask[0:8], mask_local),
 * becomes the vectorized loop
 *
 *     for vec in T.vectorized(8):
 *         mask_local[vec] = T.Cast("int8", T.Cast("bool", mask[base + vec]))
 *
 * and a comparison stored to a mask becomes T.Cast("int8", x > 0).
 * VectorizeLoop turns these conversions into boolx8 values, which the XPU
 * codegen cannot express: clang's bool vectors are bit-packed, and SYCL
 * vector comparisons and logical operators give -1/0 integer vectors rather
 * than bools. This pass, run right before VectorizeLoop, makes every
 * vectorized loop whose body converts to or from bool an unrolled loop, so
 * those values stay scalar. Bool masks are small, so these loops are not
 * worth vectorizing anyway. Bool conditions without a conversion, such as the
 * bounds guards of a vectorized copy, are left to VectorizeLoop.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

bool ConvertsBool(const Stmt &body) {
  bool found = false;
  PostOrderVisit(body, [&found](const ffi::ObjectRef &node) {
    if (const auto *cast = node.as<CastNode>()) {
      found = found || cast->dtype.is_bool() || cast->value.dtype().is_bool();
    }
  });
  return found;
}

class BoolVectorLoopScalarizer : public StmtMutator {
private:
  Stmt VisitStmt_(const ForNode *op) final {
    Stmt stmt = StmtMutator::VisitStmt_(op);
    const auto *loop = stmt.as<ForNode>();
    if (loop->kind != ForKind::kVectorized || !ConvertsBool(loop->body)) {
      return stmt;
    }
    For unrolled = ffi::GetRef<For>(loop);
    unrolled.CopyOnWrite()->kind = ForKind::kUnrolled;
    return unrolled;
  }
};

} // namespace

namespace transform {

tvm::transform::Pass XPUScalarizeBoolVectorLoops() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    Stmt body = BoolVectorLoopScalarizer()(func->body);
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.XPUScalarizeBoolVectorLoops", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.ScalarizeBoolVectorLoops",
                        XPUScalarizeBoolVectorLoops);
}

} // namespace transform

} // namespace tl
} // namespace tvm
