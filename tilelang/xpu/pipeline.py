"""Intel XPU lowering pipeline.

A SIMT pipeline modeled on ROCm. XPU has no asynchronous global->shared copy
(TargetHasAsyncCopy is false), so T.Pipelined keeps synchronous
multi-buffering, with each next-stage copy staged through registers
(StagePipelinedCopies) so its global loads overlap the iteration's compute.
"""

from __future__ import annotations

from tvm import IRModule, s_tir, tirx
from tvm.error import InternalError
from tvm.target import Target

import tilelang
import tilelang.xpu.transform
from tilelang.transform.pass_config import PassConfigKey
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    allow_vectorize,
    should_disable_shared_memory_reuse,
    should_enable_aggressive_merge,
    should_enable_race_check,
    should_force_let_inline,
)


def _infer_layouts(mod: IRModule) -> IRModule:
    """LayoutInference, retried once with row-consistent GEMM splits.

    GEMMs with the same M but different N can spread their rows over the
    sub-groups differently: Square 64x64 and 64x32 on 8 sub-groups, or a
    FullCol 64x64 S = Q K^T (4 column tiles) and 64x512 O += P V on 16. A loop
    reading fragments derived from both, such as row maxima, then has no
    layout ("no available layout found", or a layout conflict between two
    fragments). Only those kernels are retried with GemmFullRowSplits, which
    makes such GEMMs agree; every other kernel keeps the splits it infers with.
    """
    try:
        return tilelang.transform.LayoutInference()(mod)
    except InternalError as err:
        message = str(err)
        if "no available layout found" not in message and "Layout infer conflict between" not in message:
            raise
        retried = tilelang.xpu.transform.GemmFullRowSplits()(mod)
        try:
            return tilelang.transform.LayoutInference()(retried)
        except InternalError:
            raise err from None


def XPUPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.xpu.transform.LegalizeCUDAScopes()(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True, lower_thread_binding=True, default_threads=128, unsupported_annotations=["cluster_dims"]
    )(mod)
    pass_ctx = tilelang.transform.get_pass_context()

    if should_force_let_inline():
        mod = tilelang.transform.LetInline()(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    if should_enable_race_check():
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.CanonicalizeLegacyReducer()(mod)
    mod = tilelang.transform.VerifyReducerEpoch()(mod)
    # Warn on buffers that are read before anything writes them.
    # Runs after the reducer passes above, so legacy reducers have been
    # canonicalized, and before PipelinePlanning and LowerTileOp, while
    # loop bodies are still in source order and tile ops still declare
    # their access regions.
    mod = tilelang.transform.VerifyBufferInit()(mod)

    mod = tilelang.transform.IfStmtBinding()(mod)
    # On by default: T.copy(global -> shared) + T.gemm becomes T.gemm on the
    # global region (2D block loads). Runs before PipelinePlanning so the
    # copies it removes are not multi-buffered.
    if pass_ctx.config.get(PassConfigKey.TL_XPU_GEMM_GLOBAL_OPERANDS, True):
        mod = tilelang.xpu.transform.GemmGlobalOperands()(mod)
    # Small rows copied to shared memory and read element by element (the
    # attention backward's lse and Delta) are read from global memory
    # instead, which saves the copy's work-group barriers.
    mod = tilelang.xpu.transform.DirectGlobalReads()(mod)
    # Causal loops get longer with the query block index: launch the longest
    # work-groups first, so they do not run alone at the end.
    if pass_ctx.config.get(PassConfigKey.TL_XPU_LONGEST_WORK_GROUPS_FIRST, True):
        mod = tilelang.xpu.transform.LongestWorkGroupsFirst()(mod)
    # A loop with continue/break cannot be software-pipelined: the exit would
    # be emitted in the epilogue after the loop and the backend rejects the
    # code, so strip its pipeline annotations first and lower it as a serial loop.
    mod = tilelang.transform.DisablePipelineForIrregularLoop()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)
    # The copies stay synchronous; stage them through registers so their
    # global loads overlap the iteration's compute.
    mod = tilelang.xpu.transform.StagePipelinedCopies()(mod)
    # T.copy(fragment -> shared -> global) becomes T.copy(fragment -> global)
    # when such staging buffers are most of the kernel's shared memory, which
    # is carved out of the L1 cache the main loop reads through. After
    # pipelining, so the other buffers' sizes include their stages.
    mod = tilelang.xpu.transform.DirectOutputCopies()(mod)

    mod = _infer_layouts(mod)
    mod = tilelang.transform.ReducerPlanAndMaterialize()(mod)
    LayoutVisual(mod)
    # Sum the global tiles each loop's GEMMs stream, for the software
    # pipelining rule in GemmDPAS; on the final loops, which LowerTileOp
    # pairs each GEMM with.
    mod = tilelang.xpu.transform.GemmLoopFootprint()(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = tilelang.transform.VerifyReducerConsumed()(mod)

    mod = tilelang.transform.DecoupleTypeCast()(mod)
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)

    mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tirx.transform.NarrowDataType(32)(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tirx.transform.Simplify()(mod)
    # The codegen has no bool vector type: keep loops converting bools scalar.
    mod = tilelang.xpu.transform.ScalarizeBoolVectorLoops()(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = s_tir.transform.RenormalizeSplitPattern()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tirx.transform.RemoveNoOp()(mod)
    mod = s_tir.transform.HoistIfThenElse()(mod)

    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = s_tir.transform.InferFragment()(mod)
    mod = tilelang.transform.LowerThreadAllreduce()(mod)

    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)

    enable_aggressive_merge = should_enable_aggressive_merge(pass_ctx=pass_ctx, target=target)
    disable_reuse = should_disable_shared_memory_reuse(pass_ctx=pass_ctx)
    mod = tilelang.transform.MergeSharedMemoryAllocations(enable_aggressive_merge=enable_aggressive_merge, disable_reuse=disable_reuse)(mod)

    mod = tilelang.transform.ThreadSync("shared")(mod)
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    # After barrier insertion, so each version keeps its barriers.
    mod = tilelang.xpu.transform.UnswitchBlockIOAlignment()(mod)
    mod = tirx.transform.ConvertSSA()(mod)
    mod = tilelang.transform.MergeIfStmt()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    return mod
