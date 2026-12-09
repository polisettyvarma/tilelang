"""Intel XPU-specific transformation frontends."""

from .. import _ffi_api


def GemmGlobalOperands():
    """Feed xpu.dpas GEMM operands straight from global memory.

    Rewrites ``T.copy(global -> shared)`` followed by ``T.gemm`` on that
    shared buffer into ``T.gemm`` on the global region when that is exact
    (src/xpu/transform/gemm_global_operands.cc lists the conditions), so the
    GEMM uses 2D block loads and prefetches instead of shared memory. Enabled
    by ``tl.xpu_gemm_global_operands``.
    """
    return _ffi_api.GemmGlobalOperands()  # type: ignore


def DirectGlobalReads():
    """Read small shared copies of global rows from global memory directly.

    Rewrites ``T.copy(global -> shared)`` of a row of at most 1 KB, whose
    buffer is then only read element by element, into reads of the global
    tensor, and drops the copy and its work-group barriers
    (src/xpu/transform/direct_global_reads.cc lists the conditions).
    """
    return _ffi_api.DirectGlobalReads()  # type: ignore


def GemmLoopFootprint():
    """Annotate each GEMM with the global operand bytes its loop streams.

    Sums, per serial loop, the global operand tiles of all its GEMMs that
    change with the loop variable (each buffer once) and stores the sum as
    the GEMMs' ``xpu_loop_streamed_bytes`` annotation, which the DPAS
    software pipelining rule reads (src/xpu/transform/gemm_loop_footprint.cc).
    """
    return _ffi_api.GemmLoopFootprint()  # type: ignore


def GemmFullRowSplits():
    """Mark Square-policy GEMMs to give each sub-group whole rows of the tile.

    The XPU pipeline applies this only when layout inference fails and then
    retries it: GEMMs with the same M but different N otherwise spread their
    rows over the sub-groups differently, and fragments derived from them
    cannot be read together (src/xpu/transform/gemm_full_row_splits.cc).
    """
    return _ffi_api.GemmFullRowSplits()  # type: ignore


def LongestWorkGroupsFirst():
    """Renumber block indices whose loops grow with them, longest first.

    When every loop whose trip count depends on a block index gets longer
    with the index, the index is renumbered from the other end so that the
    longest work-groups launch first
    (src/xpu/transform/longest_work_groups_first.cc).
    """
    return _ffi_api.LongestWorkGroupsFirst()  # type: ignore


def DirectOutputCopies():
    """Store output fragments straight to global memory instead of through
    shared staging buffers, when those buffers are most of the kernel's
    shared memory (src/xpu/transform/direct_output_copies.cc lists the
    conditions). On Xe2, shared local memory is carved out of the L1 cache,
    so the buffers would shrink the cache for the whole kernel.

    Returns
    -------
    fpass : tvm.transform.Pass
    """
    return _ffi_api.DirectOutputCopies()  # type: ignore


def StagePipelinedCopies():
    """Load a pipelined loop's next stage into registers where its
    ``T.copy(global -> shared)`` was, and store it to shared memory at the end
    of the iteration, so the global loads overlap the loop's compute.

    Returns
    -------
    fpass : tvm.transform.Pass
    """
    return _ffi_api.StagePipelinedCopies()  # type: ignore


def UnswitchBlockIOAlignment():
    """Version a kernel once on the 64-byte alignment of its 2D block-load
    bases, instead of branching in each GEMM.

    Returns
    -------
    fpass : tvm.transform.Pass
    """
    return _ffi_api.UnswitchBlockIOAlignment()  # type: ignore


def ScalarizeBoolVectorLoops():
    """Unroll, instead of vectorize, loops that convert to or from bool.

    Bool buffers are stored as int8, so copying a bool mask or storing a
    comparison to one converts; vectorized, that gives bool vectors, which the
    XPU codegen has no type for (src/xpu/transform/scalarize_bool_vector_loops.cc).
    Runs right before VectorizeLoop.

    Returns
    -------
    fpass : tvm.transform.Pass
    """
    return _ffi_api.ScalarizeBoolVectorLoops()  # type: ignore


def LegalizeCUDAScopes():
    """Make T.alloc_tmem buffers fragments; reject CUDA mbarriers.

    Tensor memory is a work-group-wide T.gemm accumulator, which on XPU lives
    in registers, so its buffers become local.fragment before layout
    inference. T.alloc_barrier and T.alloc_cluster_barrier raise a ValueError:
    XPU has no mbarriers or thread-block clusters
    (src/xpu/transform/legalize_cuda_scopes.cc). Runs first.

    Returns
    -------
    fpass : tvm.transform.Pass
    """
    return _ffi_api.LegalizeCUDAScopes()  # type: ignore
