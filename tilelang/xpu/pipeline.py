"""Intel XPU lowering pipeline.

A SIMT pipeline modeled on ROCm. XPU has no asynchronous global->shared copy
(TargetHasAsyncCopy is false), so T.Pipelined keeps synchronous
multi-buffering, with each next-stage copy staged through registers
(StagePipelinedCopies) so its global loads overlap the iteration's compute.
"""

from __future__ import annotations

import re

import tvm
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


_NEEDS_16_LANES = re.compile(r"gemm|mma|dpas|block_(load|store|prefetch)")


def _sub_group_size_for(func: tirx.PrimFunc) -> int:
    """32 for a kernel without GEMMs whose thread count is a multiple of 32, else 16.

    DPAS and 2D block I/O, which only GEMMs use, need 16-lane sub-groups.
    Elsewhere 32 runs CUDA-written warp code as written (T.shfl_xor over 32
    lanes, tid % 32 lane math, T.warp_reduce_*) and memory-bound kernels as
    fast or faster.
    """
    needs_16 = False
    threads = 1

    def visit(node):
        nonlocal needs_16, threads
        if isinstance(node, tirx.Call):
            name = node.op.name if isinstance(node.op, tvm.ir.Op) else ""
            if name == "tirx.call_extern" and node.args and isinstance(node.args[0], tirx.StringImm):
                name = node.args[0].value
            if _NEEDS_16_LANES.search(name):
                needs_16 = True
        elif isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent":
            tag = node.node.thread_tag if isinstance(node.node, tirx.IterVar) else ""
            if tag.startswith("threadIdx"):
                extent = node.value
                threads *= extent.value if isinstance(extent, tirx.IntImm) else 0

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return 16 if needs_16 or threads == 0 or threads % 32 else 32


def _choose_sub_group_size(mod: IRModule, target: Target) -> IRModule:
    """Bind each kernel's sub-group size into its target (tl.xpu_auto_sub_group_size)."""
    if int(target.attrs.get("thread_warp_size", 16)) != 16:
        return mod
    if not tilelang.transform.get_pass_context().config.get(PassConfigKey.TL_XPU_AUTO_SUB_GROUP_SIZE, True):
        return mod
    updates = {}
    for gv, func in mod.functions.items():
        if isinstance(func, tirx.PrimFunc) and _sub_group_size_for(func) == 32:
            config = dict(target.export())
            config["thread_warp_size"] = 32
            config.pop("host", None)
            updated = Target(config, target.host) if target.host is not None else Target(config)
            updates[gv] = func.with_attr("target", updated)
    for gv, func in updates.items():
        mod[gv] = func
    return mod


def _shared_buffers(func: tirx.PrimFunc):
    """(name, dtype, shape) of the constant-shaped shared buffers func allocates."""
    found = []

    def visit(node):
        if isinstance(node, tirx.AllocBuffer):
            buf = node.buffer
            if buf.scope() in ("shared", "shared.dyn") and all(isinstance(d, tirx.IntImm) for d in buf.shape):
                found.append((buf.name, buf.dtype, [d.value for d in buf.shape]))

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return found


def _note_shared_shapes(mod: IRModule) -> IRModule:
    """Keep each shared buffer's shape, with its pipeline stages, before FlattenBuffer."""
    updates = {}
    for gv, func in mod.functions.items():
        if isinstance(func, tirx.PrimFunc):
            shapes = {name: ", ".join(map(str, shape)) for name, _, shape in _shared_buffers(func)}
            if shapes:
                updates[gv] = func.with_attr("tl.xpu_shared_shapes", shapes)
    for gv, func in updates.items():
        mod[gv] = func
    return mod


def _record_shared_buffers(mod: IRModule) -> IRModule:
    """Name each kernel's shared buffers, largest first, for the codegen's error
    when they outgrow SLM (attribute tl.xpu_shared_buffers).

    Recorded before MergeSharedMemoryAllocations, which folds them into one
    pool, so the error can say which T.alloc_shared (with its pipeline stages)
    to shrink.
    """
    shapes = {}
    for func in mod.functions.values():
        if isinstance(func, tirx.PrimFunc) and func.attrs is not None and "tl.xpu_shared_shapes" in func.attrs:
            shapes.update({str(k): str(v) for k, v in func.attrs["tl.xpu_shared_shapes"].items()})
    updates = {}
    for gv, func in mod.functions.items():
        if not isinstance(func, tirx.PrimFunc):
            continue
        found = []
        for name, dtype, shape in _shared_buffers(func):
            count = 1
            for d in shape:
                count *= d
            nbytes = (count * dtype.bits * dtype.lanes + 7) // 8
            found.append((nbytes, f"{name}: {dtype}[{shapes.get(name, ', '.join(map(str, shape)))}], {nbytes} bytes"))
        if found:
            found.sort(key=lambda item: -item[0])
            updates[gv] = func.with_attr("tl.xpu_shared_buffers", [line for _, line in found])
    for gv, func in updates.items():
        mod[gv] = func
    return mod


def XPUPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.xpu.transform.LegalizeCUDAScopes()(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(
        lower_grid_binding=True, lower_thread_binding=True, default_threads=128, unsupported_annotations=["cluster_dims"]
    )(mod)
    mod = _choose_sub_group_size(mod, target)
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
    mod = _note_shared_shapes(mod)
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
    mod = _record_shared_buffers(mod)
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
