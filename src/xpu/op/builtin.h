/*!
 * \file tl/xpu/op/builtin.h
 * \brief Intel XPU pass configuration keys.
 */

#ifndef TVM_TL_XPU_OP_BUILTIN_H_
#define TVM_TL_XPU_OP_BUILTIN_H_

#include "op/builtin.h"

namespace tvm {
namespace tl {

// How many K tiles ahead xpu.dpas prefetches global operands with 2D block
// prefetches; 0 disables prefetching. Read by
// tilelang/xpu/op/gemm/gemm_dpas.py.
static constexpr const char *kXPUPrefetchDistance = "tl.xpu_prefetch_distance";
// The same for A or B alone, overriding tl.xpu_prefetch_distance for that
// operand.
static constexpr const char *kXPUPrefetchDistanceA =
    "tl.xpu_prefetch_distance_a";
static constexpr const char *kXPUPrefetchDistanceB =
    "tl.xpu_prefetch_distance_b";

// Let XPUGemmGlobalOperands feed xpu.dpas operands straight from global memory
// instead of through the shared buffers a T.copy fills. On by default.
static constexpr const char *kXPUGemmGlobalOperands =
    "tl.xpu_gemm_global_operands";

// Software-pipeline xpu.dpas K steps on memory operands: unroll the K loop
// and stage step ki + 1 before step ki's DPAS. Unset, gemm_dpas.py decides
// from the GEMM's L1 footprint. Read by tilelang/xpu/op/gemm/gemm_dpas.py.
static constexpr const char *kXPUDpasSoftwarePipeline =
    "tl.xpu_dpas_software_pipeline";

// Renumber a block index from the other end when the loops that depend on it
// get longer with it, so the longest work-groups launch first. On by default.
// Read by tilelang/xpu/pipeline.py.
static constexpr const char *kXPULongestWorkGroupsFirst =
    "tl.xpu_longest_work_groups_first";

// Rasterize GEMM-like kernels without T.use_swizzle in row panels of 4
// work-groups when what they stream by blockIdx.x outgrows L2. On by
// default. Read by src/xpu/codegen/codegen_xpu.cc (WorkGroupOrderAnalyzer).
static constexpr const char *kXPUDefaultSwizzle = "tl.xpu_default_swizzle";

// Compile kernels without DPAS-able GEMMs with 32-lane sub-groups when the
// target sets no thread_warp_size. On by default. Read by
// tilelang/xpu/pipeline.py.
static constexpr const char *kXPUAutoSubGroupSize =
    "tl.xpu_auto_sub_group_size";

// Registers per hardware thread: "auto", "128" or "256". Read when the
// SPIR-V is built into a zebin (tilelang/contrib/ocloc.py: build_native).
static constexpr const char *kXPUGrfMode = "tl.xpu_grf_mode";

// Directory that keeps each kernel's generated SYCL source and the SPIR-V
// icpx builds from it, for debuggers and inspection. Read by
// tilelang/contrib/icpx.py; the XPU counterpart of cuda.kernels_output_dir.
static constexpr const char *kXPUKernelsOutputDir = "xpu.kernels_output_dir";

} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_OP_BUILTIN_H_
