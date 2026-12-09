/*!
 * \file tl/xpu/transform/legalize_cuda_scopes.cc
 * \brief Map CUDA-only buffer scopes to XPU ones, or reject them.
 *
 * T.alloc_tmem allocates Blackwell tensor memory (shared.tmem): a
 * work-group-wide T.gemm accumulator that T.copy moves to and from fragments.
 * On XPU the DPAS accumulator lives in registers, so each tensor-memory buffer
 * becomes a fragment (local.fragment) before layout inference, and the kernel
 * runs as if it had been written with T.alloc_fragment.
 *
 * T.alloc_barrier and T.alloc_cluster_barrier allocate CUDA mbarriers
 * (shared.barrier, shared.cluster_barrier), which XPU does not have: its
 * hardware barriers have no phase to wait on, and there are no thread-block
 * clusters. Kernels using them are rejected with what to use instead, rather
 * than failing later or giving each work-item its own copy of the barrier.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

void CheckNotBarrier(const Buffer &buffer) {
  const std::string scope = buffer.scope();
  TVM_FFI_CHECK(scope != "shared.barrier", ValueError)
      << "T.alloc_barrier (CUDA mbarrier, buffer " << buffer->name
      << ") is not supported by the XPU backend: XPU has no mbarriers. Use "
         "T.sync_threads() to synchronize the work-group, or "
         "T.sync_threads(barrier_id, thread_count) for a subset of its "
         "threads, and T.Pipelined to overlap copies with computation.";
  TVM_FFI_CHECK(scope != "shared.cluster_barrier", ValueError)
      << "T.alloc_cluster_barrier (buffer " << buffer->name
      << ") is not supported by the XPU backend: XPU has no thread-block "
         "clusters.";
}

} // namespace

namespace transform {

tvm::transform::Pass XPULegalizeCUDAScopes() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    ffi::Map<Var, PrimExpr> fragments;
    auto visit = [&](const Buffer &buffer) {
      CheckNotBarrier(buffer);
      if (buffer.scope() == "shared.tmem" && !fragments.count(buffer->data)) {
        const auto *ptr = buffer->data->type_annotation.as<PointerTypeNode>();
        TVM_FFI_ICHECK(ptr != nullptr);
        fragments.Set(buffer->data,
                      Var(buffer->data->name_hint,
                          PointerType(ptr->element_type, "local.fragment")));
      }
    };
    PostOrderVisit(func->body, [&](const ffi::ObjectRef &node) {
      if (const auto *block = node.as<SBlockNode>()) {
        for (const Buffer &buffer : block->alloc_buffers) {
          visit(buffer);
        }
      } else if (const auto *alloc = node.as<AllocBufferNode>()) {
        visit(alloc->buffer);
      }
    });
    if (fragments.empty()) {
      return func;
    }
    // Substitute rebuilds every buffer over a remapped data variable, in
    // allocations, loads, stores and the regions tile operators take.
    func.CopyOnWrite()->body = Substitute(func->body, fragments);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.XPULegalizeCUDAScopes", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.xpu.transform.LegalizeCUDAScopes",
                        XPULegalizeCUDAScopes);
}

} // namespace transform

} // namespace tl
} // namespace tvm
