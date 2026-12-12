/*!
 * \file tl/xpu/codegen/codegen_xpu.h
 * \brief Generate SYCL free-function kernels for Intel XPU.
 *
 * Every device PrimFunc becomes one `extern "C"` SYCL free-function kernel
 * (sycl_ext_oneapi_free_function_kernels). The source is compiled device-only
 * to SPIR-V and the runtime launches the kernel named `__sycl_kernel_<name>`
 * on PyTorch's current `sycl::queue`.
 */
#ifndef TILELANG_XPU_CODEGEN_CODEGEN_XPU_H_
#define TILELANG_XPU_CODEGEN_CODEGEN_XPU_H_

#include <tvm/target/codegen.h>
#include <tvm/target/target.h>

#include <map>
#include <string>
#include <unordered_map>

#include "backend/common/codegen/codegen_c_base.h"

namespace tvm {
namespace codegen {

class CodeGenTileLangXPU final : public CodeGenTileLangCBase {
public:
  explicit CodeGenTileLangXPU(Target target);

  // Kernels never call each other, so no forward declarations are emitted.
  void AddFunction(const GlobalVar &gvar, const PrimFunc &f) final;
  void CheckSharedMemoryFits(const PrimFunc &f) const;
  void PrintFuncPrefix(std::ostream &os) final;
  void PrintStorageSync(const CallNode *op) final;
  void PrintStorageScope(const std::string &scope,
                         std::ostream &os) final;     // NOLINT(*)
  void PrintType(DataType t, std::ostream &os) final; // NOLINT(*)
  void BindThreadIndex(const IterVar &iv) final;      // NOLINT(*)
  void PrintVecElemLoad(const std::string &vec, DataType t, int i,
                        std::ostream &os) final; // NOLINT(*)
  void PrintVecElemStore(const std::string &vec, DataType t, int i,
                         const std::string &value) final;
  void PrintVecElemLoadExpr(DataType t, int i, const std::string &value,
                            std::ostream &os) final;
  std::string CastFromTo(std::string value, DataType from,
                         DataType target) final;

  void VisitExpr_(const RampNode *op, std::ostream &os) final;
  void VisitExpr_(const BroadcastNode *op, std::ostream &os) final;
  void VisitExpr_(const ShuffleNode *op, std::ostream &os) final;
  void VisitExpr_(const FloatImmNode *op, std::ostream &os) final;
  void VisitExpr_(const CallNode *op, std::ostream &os) final;
  void VisitExpr_(const CastNode *op, std::ostream &os) final;
  void VisitExpr_(const SelectNode *op, std::ostream &os) final;
  void VisitExpr_(const AndNode *op, std::ostream &os) final;
  void VisitExpr_(const OrNode *op, std::ostream &os) final;
  void VisitExpr_(const MinNode *op, std::ostream &os) final;
  void VisitExpr_(const MaxNode *op, std::ostream &os) final;
  void VisitExpr_(const BufferLoadNode *op, std::ostream &os) final;
  void VisitStmt_(const AllocBufferNode *op) final;
  void VisitStmt_(const BindNode *op) final;
  void PrintVecStore(const BufferNode *buffer, DataType t, PrimExpr base,
                     const std::string &value) final;
  void VisitStmt_(const AttrStmtNode *op) final;
  void VisitStmt_(const ForNode *op) final;
  void VisitStmt_(const BufferStoreNode *op) final;
  void VisitStmt_(const AssertStmtNode *op) final;

  using CodeGenC::PrintType;

protected:
  void EmitPreamble_(std::ostream &os) const final;
  void PrintCallExtern(Type ret_type, ffi::String global_symbol,
                       const ffi::Array<PrimExpr> &args, bool skip_first_arg,
                       std::ostream &os) final; // NOLINT(*)
  std::string GetBufferRef(DataType t, const BufferNode *buffer,
                           PrimExpr index) final;

private:
  bool IsScopePartOfType() const final { return false; }
  /*! \brief Whether \p t maps to a clang ext_vector_type in the templates. */
  static bool IsNativeVector(DataType t);
  void PrintMinMax(const PrimExpr &a, const PrimExpr &b, DataType t,
                   const char *name, std::ostream &os);
  /*! \brief A float32 to float16 / bfloat16 / fp8 / fp4 cast with round="rs".
   */
  void PrintStochasticRoundCast(const CastNode *op, std::ostream &os);
  /*! \brief Whether \p buffer holds int4 / uint4 / float4_e2m1fn packed
   *  two per byte: global and shared buffers do, registers and local arrays
   *  hold one value per byte (tl_templates/xpu/common.h, fp8.h). */
  bool IsPackedInt4(const BufferNode *buffer) const;
  /*! \brief Store \p value (\p t) to elements \p index of packed int4
   *  buffer \p buffer. */
  void PrintPackedInt4Store(const BufferNode *buffer, DataType t,
                            const PrimExpr &index, const PrimExpr &value);
  /*! \brief Whether the loop variable indexes a register array. */
  bool IndexesRegisterArray(const ForNode *loop) const;
  /*! \brief Reject a T.shfl_* call that can read lanes outside the
   *  sub-group (\p name is its TileLang spelling). */
  void CheckShuffleFitsSubGroup(const CallNode *op, const char *name) const;

  Target target_;
  int sub_group_size_{16};
  // Distinct template id per shared allocation, so each one gets its own
  // __sycl_allocateLocalMemory call site.
  int slm_alloc_count_{0};
  // Shared local memory allocated by the kernel being emitted, in bytes, and
  // its name for diagnostics.
  int64_t slm_bytes_{0};
  std::string kernel_name_;
  // The kernel's named barriers (tl_templates/xpu/common.h), made once at
  // kernel entry: the variable of each, keyed by "reduce:<thread_offset>:
  // <all_threads>" for tl::AllReduce calls and "sync:<id>" for ThreadSync's
  // partial syncs (CollectNamedBarriers in codegen_xpu.cc).
  std::map<std::string, std::string> named_barrier_vars_;
  // T.sync_threads calls whose barrier id is computed at run time, with the
  // id's bounds.
  std::map<const CallNode *, std::pair<int64_t, int64_t>> dynamic_sync_ids_;
  // Whether the kernel's work-group barriers must fence global memory too
  // (GlobalOrderingAnalyzer in codegen_xpu.cc).
  bool barrier_fences_global_{true};
  // Inside a bfloat16 vector copy printed as 16-bit integer vectors
  // (VisitStmt_(const BufferStoreNode *)).
  bool bf16_copy_as_bits_{false};
  // Whether some kernel of the module has a work-group barrier in a loop:
  // the preamble then defines TL_XPU_BROADCAST_SUBGROUP_MAX (reduce.h).
  bool broadcast_subgroup_max_{false};
  // The kernel being emitted has a shared buffer whose size is only known at
  // launch; it takes a trailing work_group_memory argument for it, and some
  // kernel of the module does (the preamble then includes its header).
  bool dyn_local_{false};
  bool any_dyn_local_{false};
  // Whether the kernel being emitted numbers its work-groups blockIdx.y
  // first (WorkGroupOrderAnalyzer in codegen_xpu.cc), and the variable
  // holding its linear work-group id.
  bool y_first_{false};
  std::string linear_group_;
  // The row-panel width the kernel being emitted rasterizes its
  // work-groups with by default (0: none), and the tl::BlockIndex variable.
  int default_swizzle_panel_{0};
  std::optional<PrimExpr> default_swizzle_condition_;
  std::string default_swizzle_block_;
  // The tl::philox_state variable of each tl.rng_init call of the kernel
  // being emitted, declared at kernel scope so that it outlives the blocks
  // passes split around barriers; the state the latest tl.rng_init set up,
  // which T.rng_rand and T.rng_rand_float draw from; and whether some
  // kernel of the module draws random numbers (the preamble then includes
  // tl_templates/xpu/random.h).
  std::unordered_map<const CallNode *, std::string> rng_state_vars_;
  // The unroll factor of each T.unroll(..., unroll_factor=N) loop, from its
  // pragma_unroll_factor attribute, printed as `#pragma unroll N`.
  std::unordered_map<const VarNode *, int64_t> unroll_factor_;
  std::string rng_state_;
  bool any_rng_{false};
  // T.sync_grid: a barrier over the root group (the whole grid).
  bool any_grid_sync_{false};
  // Whether the module uses an fp8 / fp4 type (the preamble then includes
  // tl_templates/xpu/fp8.h).
  bool any_small_float_{false};
  /*! \brief The tl::rng_* call drawing one value of \p call (tl.rng_rand
   *  or tl.rng_rand_float), or, with \p lanes > 1, the vector form curand
   *  uses for that many lanes ("" if it has none). */
  std::string RngDraw(const CallNode *call, int lanes) const;
  // blockIdx.x and blockIdx.y of the kernel being emitted, for T.use_swizzle.
  ffi::Optional<Var> block_idx_vars_[2];
};

} // namespace codegen
} // namespace tvm

#endif // TILELANG_XPU_CODEGEN_CODEGEN_XPU_H_
