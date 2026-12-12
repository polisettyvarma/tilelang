# Intel XPU Backend: Feasibility Study and Design

**Status:** proposal / design only. No implementation exists yet.
**Target hardware used for the study:** 8× Intel Arc Pro B60 (Battlemage, Xe2,
PCI id `e211`), Level Zero driver 1.15.39122, OpenCL NEO 26.27, oneAPI DPC++
2026.1.
**Scope:** how an Intel GPU ("XPU") backend fits TileLang's architecture, which
code-generation route to take, what must change, and a phased plan.

> Diagrams use Mermaid (rendered by GitHub / VS Code). In Sphinx they appear as
> code blocks; ASCII versions are given for the most important ones.

---

## 0. TL;DR

| Question | Answer |
| --- | --- |
| Is XPU support feasible? | **Yes.** Hardware, driver and toolchain expose everything TileLang needs (SLM, barriers, sub-groups, DPAS matrix engine, 2D block I/O, fp16/bf16, float atomics). All critical paths were probed on the B60 (Section 5). |
| Recommended route | **New SYCL C++ device codegen** (`CodeGenTileLangXPU`) + **TileLang-owned SYCL runtime module**, executed through the existing **`tvm_ffi`** execution backend. |
| Does TVM already support Intel GPUs? | Only indirectly. TVM's `opencl` codegen emits basic OpenCL C (no DPAS, no bf16, `cl_mem` runtime, not interoperable with PyTorch XPU memory); `vulkan` emits GLCompute SPIR-V (unusable by Level Zero/OpenCL, NV-only coop-matrix). No oneAPI/SYCL/Level-Zero support exists. |
| Where does the code live? | **Entirely in this repo.** Following the Ascend precedent, TileLang registers its own TVM target kind, runtime module and DeviceAPI from `src/xpu/` — no TVM fork changes required. |
| External dependencies | oneAPI DPC++ (icpx, ocloc, Level Zero) and PyTorch XPU wheels (install-time deps, not code changes). tvm-ffi already supports XPU devices and `sycl::queue*` streams (apache/tvm-ffi#888, v0.1.16); **No pin change is required**: the versions TileLang already allows (0.1.11/0.1.12) work for XPU (P10). |
| Kernel load path | SYCL C++ → SPIR-V (`icpx -fsycl-device-only`) → optional native zebin (`ocloc`) → Level Zero `zeModuleCreate` → `sycl::kernel` via interop → launched on PyTorch's queue. Verified end to end on the B60 (P6/P7); this is the same load path Intel's Triton backend uses in production. |
| Production reference | [intel/intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton) (MIT). Its launcher, arch detection, DPAS layout, 2D block I/O and prefetch pipelining are the main design references (Section 12). [sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu) (MIT) supplies production SYCL idioms, build flags and BMG tile shapes (Section 13). |
| Biggest risks | DPAS layout/emitter work to reach competitive GEMM performance. PyTorch interop (stream capture, single shared `libsycl`) was **verified in Phase 0** (Section 5.1). |

---

## 1. Repository Architecture

### 1.1 Layers

```mermaid
flowchart TB
    subgraph User["User code"]
        K["@tilelang.jit kernel<br/>T.Kernel / T.copy / T.gemm / T.Pipelined"]
    end

    subgraph Front["Frontend (backend-neutral)"]
        L["tilelang/language<br/>(common DSL + per-backend dialects)"]
        P["Parser → TIR PrimFunc with tile ops<br/>(tl.copy, tl.gemm, tl.reduce …)"]
    end

    subgraph Ctx["Backend resolution (once per compile)"]
        BC["create_backend_context()<br/>tilelang/backend/module.py"]
        REG["Backend registry<br/>cuda · cutedsl · rocm · metal · cpu · webgpu · ascend · pto<br/>(+ xpu)"]
    end

    subgraph Comp["Compiler (backend-owned)"]
        PP["PassPipeline<br/>tilelang/&lt;backend&gt;/pipeline.py"]
        OPS["Tile-op impls<br/>C++: src/&lt;backend&gt;/op/*.cc<br/>Py: tilelang/&lt;backend&gt;/op/gemm/*"]
        SPLIT["SplitHostDevice"]
        HCG["Host codegen (C / LLVM)<br/>shared"]
        DCG["Device codegen<br/>src/&lt;backend&gt;/codegen"]
    end

    subgraph Exec["Execution backends (shared)"]
        TVMFFI["tvm_ffi"]
        CY["cython"]
        NV["nvrtc"]
        TO["torch"]
    end

    subgraph RT["Runtime"]
        RM["Runtime module<br/>(CUDA / ROCm / Metal / Ascend / XPU)"]
        DEV["Device + framework stream<br/>(PyTorch tensors via DLPack)"]
    end

    K --> L --> P --> BC
    REG -. selects .-> BC
    BC --> PP
    OPS -. invoked by LowerTileOp / LayoutInference .-> PP
    PP --> SPLIT
    SPLIT --> HCG
    SPLIT --> DCG
    HCG --> TVMFFI
    DCG --> TVMFFI
    DCG --> CY
    DCG --> NV
    DCG --> TO
    TVMFFI --> RM --> DEV
```

ASCII view of the same ownership split (from `tilelang/backend/README.md`):

```text
target-backend language dialect          tilelang/<backend>/language
        │
        ▼
    frontend IR (TIR + tile ops)
        │
        ▼
shared BackendContext resolution         tilelang/backend/module.py
  - selects target backend (BackendModule)
  - selects compatible ExecutionBackend
        │
        ▼
target-backend PassPipeline              tilelang/<backend>/pipeline.py
        │
        ▼
host/device split
        ├──────────► HostCodegen ─────┐   (shared c/llvm)
        └──────────► DeviceCodegen ───┤   src/<backend>/codegen
                                      ▼
                       shared ExecutionBackend
                           Build → Load → Launch   tilelang/jit/adapter/*
```

### 1.2 What a target backend owns

| Area | Files (pattern) | XPU equivalent |
| --- | --- | --- |
| Language dialect | `tilelang/<b>/language/` | `tilelang/xpu/language/` (common + DPAS / sub-group helpers) |
| Target + context contribution | `tilelang/<b>/target.py`, `backend.py`, `execution_backend.py`; native `src/<b>/target_utils.*` | `tilelang/xpu/target.py`, `src/xpu/target.cc` (registers the kind) |
| Pass pipeline | `tilelang/<b>/pipeline.py` | `tilelang/xpu/pipeline.py` (start from ROCm's) |
| Host/device codegen | `tilelang/<b>/codegen.py`, `src/<b>/codegen/`, `src/tl_templates/<b>/` | `CodeGenTileLangXPU` (SYCL C++), `src/tl_templates/xpu/*.h` |
| Tile-op impls | `src/<b>/op/*.cc` (copy/fill/reduce/…), `tilelang/<b>/op/gemm/` | same under `xpu` |
| Execution compatibility | `ExecutionBackendSpec` list | `tvm_ffi` only (decision: no `cython`, `nvrtc` or `torch` for XPU) |
| Runtime (only when TVM lacks one) | Ascend: `src/ascend/runtime/` | `src/xpu/runtime/` (SYCL module + DeviceAPI) |

### 1.3 Existing backends and how they map to TVM

| Backend | TVM kind | Device code | Compiled by | Runtime module | Default execution |
| --- | --- | --- | --- | --- | --- |
| CUDA | `cuda` | CUDA C++ | nvcc / NVRTC | TVM CUDA module | `tvm_ffi` |
| ROCm | `hip` | HIP C++ | hipcc (Python callback) | TVM ROCm module | `tvm_ffi` |
| Metal | `metal` | MSL | runtime (MPS) | TVM Metal / torch.mps | `torch` |
| WebGPU | `webgpu` | WGSL (TVM codegen) | — | TVM | `tvm_ffi` |
| Ascend | `ascend` (**registered by TileLang**) | Ascend C | bisheng (Python callback) | **TileLang-owned** `AscendModuleNode` | `tvm_ffi` |
| **XPU (proposed)** | `xpu` (**registered by TileLang**, `kDLOneAPI`) | **SYCL C++** | icpx → SPIR-V (+ ocloc → zebin) | **TileLang-owned** `XPUModuleNode` (TVM has none) | `tvm_ffi` |

XPU is structurally "**ROCm's compiler slice + Ascend's runtime slice**".

**Why not a "TVM XPU module" like "TVM CUDA module"?** TVM has no SYCL,
oneAPI or Level Zero runtime: there is no `src/runtime/sycl`, and `kDLOneAPI`
is only a device-name mapping. Its OpenCL runtime uses `cl_mem` buffers, which
are not PyTorch's USM pointers, and its Vulkan runtime runs a different kernel
model. The SYCL runtime module must therefore be written either way. v1 keeps
it in TileLang (`src/xpu/runtime/`, the Ascend precedent), which:

- keeps it to one repo with no submodule bumps;
- keeps `libsycl` out of the TVM build, isolated in a lazily loaded library
  linked to PyTorch's `libsycl` (validated in P9).

It registers under the same keys a TVM runtime would use
(`ffi.Module.create.xpu`, `ffi.Module.load_from_bytes.xpu`). Moving it into
the TileLang TVM fork later is therefore a file move, invisible to codegen,
`tvm_ffi`, the cache and export (open question 5).

---

## 2. Compile Flow Walkthrough (code-level)

### 2.1 Call sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant J as tilelang.jit / JITKernel<br/>(jit/__init__.py, jit/kernel.py)
    participant C as create_backend_context<br/>(backend/module.py:342)
    participant E as engine/lower.py
    participant PP as BackendModule.lower → PassPipeline
    participant DC as DeviceCodegen (target.build.tilelang_*)
    participant HC as HostCodegen (c/llvm)
    participant A as Execution adapter (tvm_ffi.py)
    participant R as Runtime module

    U->>J: matmul.compile(M=…,N=…,K=…)
    J->>C: target="auto", execution_backend="auto"
    C->>C: determine_target → detectors (cuda, hip, metal, ascend, +xpu)
    C->>C: pick BackendModule by target.kind (+ supports_target)
    C->>C: pick ExecutionBackendSpec (first available in manifest order)
    C-->>J: BackendContext (immutable)
    J->>E: lower_with_context(mod, context)
    E->>E: PreLowerSemanticCheck
    E->>PP: context.lower(mod)
    PP-->>E: lowered IRModule (host + device PrimFuncs)
    E->>E: Filter host / device funcs
    E->>DC: context.codegen_device(device_mod, compile_device)
    DC-->>E: runtime module (binary or source)
    E->>HC: context.codegen_host(host_mod)
    HC-->>E: host module, then host.import_module(device)
    E-->>J: CompiledArtifact
    J->>A: _create_adapter_from_artifact (dispatch by execution name)
    U->>A: kernel(a, b)
    A->>R: host func → device func(args, grid, block, stream)
```

Key functions, in order:

| Step | Function | Location |
| --- | --- | --- |
| 1 | `JITImpl.compile` / `tilelang.compile` → `cached(...)` | `tilelang/jit/__init__.py:664,117`, `tilelang/cache/` |
| 2 | `JITKernel.__init__` → `create_backend_context` | `tilelang/jit/kernel.py:66,114`, `tilelang/backend/module.py:342` |
| 3 | `determine_target` / `auto_detect_target` | `tilelang/backend/target.py:155,99` |
| 4 | `_compile_artifact` → `lower_with_context` | `tilelang/jit/kernel.py:299`, `tilelang/engine/lower.py:150` |
| 5 | `lower_to_host_device_ir` → `context.lower` | `tilelang/engine/lower.py:109` |
| 6 | `device_codegen[_without_compile]` | `tilelang/engine/lower.py:99,104` |
| 7 | `host_codegen` (LowerTVMBuiltin, hooks, c/llvm) | `tilelang/engine/lower.py:65` |
| 8 | `_create_adapter_from_artifact` | `tilelang/jit/kernel.py:335` |

### 2.2 Pass pipeline (ROCm/WebGPU-style SIMT pipeline — the XPU starting point)

```mermaid
flowchart LR
    subgraph A["1 · Bind & launch"]
        a1[BindTarget] --> a2[MaterializeKernelLaunch]
    end
    subgraph B["2 · Normalize & verify"]
        b1[LegalizeNegativeIndex] --> b2[InjectAssumes] --> b3[Simplify] --> b4[VerifyReducer* / VerifyBufferInit]
    end
    subgraph C["3 · Pipelining"]
        c1[PipelinePlanning] --> c2[InjectSoftwarePipeline]
    end
    subgraph D["4 · Tile ops"]
        d1[LayoutInference] --> d2[LowerTileOp]
    end
    subgraph E["5 · Memory & vectors"]
        e1[LegalizeVectorizedLoop] --> e2[LegalizeSafeMemoryAccess] --> e3[LowerOpaqueBlock] --> e4[FlattenBuffer] --> e5[VectorizeLoop] --> e6[StorageRewrite / UnrollLoop]
    end
    subgraph F["6 · Device split"]
        f1[LowerThreadAllreduce] --> f2[SplitHostDevice] --> f3[MergeSharedMemoryAllocations] --> f4["ThreadSync(shared)"] --> f5[MakePackedAPI] --> f6[LowerDeviceKernelLaunch]
    end
    A --> B --> C --> D --> E --> F
```

ROCm's pipeline has **no ROCm-only passes**. Target behaviour enters through
(a) target attributes read by shared passes (`thread_warp_size`,
`max_num_threads`), (b) target predicates in a few shared passes, and (c) the
per-backend tile-op implementations invoked by `LayoutInference`/`LowerTileOp`.
The XPU pipeline can start as a copy of ROCm's.

### 2.3 Tile-op dispatch (how `T.gemm` becomes Intel instructions)

```mermaid
flowchart TB
    G["T.gemm(A_shared, B_shared, C_local)"] --> N["GemmNode (src/op/gemm.cc)"]
    N --> R1{"ResolveGemmImpl<br/>registry: match_target(target)"}
    R1 -->|TargetIsCuda| CU["cuda.Gemm → 'cuda.mma' / 'cuda.wgmma' / 'cuda.fma'"]
    R1 -->|TargetIsRocm| RO["rocm.Gemm → 'rocm.mfma' / 'rocm.wmma'"]
    R1 -->|TargetIsXPU| XP["xpu.Gemm (src/xpu/op/gemm.cc)<br/>SelectInst → 'xpu.dpas' | 'xpu.fma'"]
    XP --> PY{"Python registry<br/>tilelang/tileop/gemm/registry.py"}
    PY --> DP["GemmDPAS (tilelang/xpu/op/gemm/gemm_dpas.py)<br/>uses DPASIntrinEmitter"]
    PY --> FM["GemmFMA (SIMT fallback)"]
    DP --> TIR["TIR: tl.xpu_dpas(...), tl.xpu_block_load(...)"]
    TIR --> CG["CodeGenTileLangXPU →<br/>__spirv_SubgroupMatrixMultiplyAccumulateINTEL / joint_matrix"]
```

All other tile ops (`copy`, `fill`, `reduce`, `atomic_add`, `atomic_reduce`,
`transpose`, `cumsum`, `finalize_reducer`) use C++ registries in `src/op/*.cc`
keyed by `match_target`. **There is no fallback** — an unregistered target
fails with "requires a target-specific implementation". Reusable SIMT
building blocks already exist in `src/backend/common/op/*.h`, which ROCm,
Metal and WebGPU wrap.

---

## 3. Kernel Walkthrough: `examples/gemm/example_gemm.py` on XPU

```python
@tilelang.jit
def matmul(A, B, block_M, block_N, block_K, dtype=T.float16, accum_dtype=T.float32):
    ...
    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_K), dtype)
        B_shared = T.alloc_shared((block_K, block_N), dtype)
        C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
        T.clear(C_local)
        for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
            T.copy(A[by * block_M, k * block_K], A_shared)
            T.copy(B[k * block_K, bx * block_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, C[by * block_M, bx * block_N])
```

### 3.1 Stage by stage, compared with CUDA and HIP

The example is an fp16 GEMM, block tile 128×128×32, `threads=128`,
`T.Pipelined(num_stages=3)`. The comparison targets are **CUDA sm80
(Ampere)**, **HIP gfx942 (CDNA3 / MI300)** and **XPU BMG (Xe2)**. CUDA and HIP
describe what the code in this repo does today; XPU is the proposed design.

```mermaid
flowchart TB
    S0["<b>1 · DSL</b><br/>T.Kernel grid=(N/128, M/128), threads=128<br/>T.copy / T.gemm on tiles"]
    S1["<b>2 · TIR + tile ops</b><br/>blockIdx bound, tl.copy / tl.gemm / tl.fill<br/>scopes: global / shared / local.fragment"]
    S2["<b>3 · Gemm instruction + warp partition</b><br/>backend SelectInst + ComputeWarpPartition"]
    S3["<b>4 · LayoutInference</b><br/>fragment layout of C_local, shared layouts of A/B"]
    S4["<b>5 · Pipelining</b><br/>PipelinePlanning + InjectSoftwarePipeline"]
    S5["<b>6 · LowerTileOp</b><br/>copy → per-thread loads/stores, gemm → MMA loop"]
    S6["<b>7 · Generic lowering</b><br/>flatten, vectorize, storage rewrite, unroll"]
    S7["<b>8 · SplitHostDevice + ThreadSync</b><br/>barriers, MakePackedAPI"]
    S8H["<b>9a · Host codegen</b> (shared C/LLVM)"]
    S8D["<b>9b · Device codegen</b><br/>CUDA C++ / HIP C++ / SYCL C++"]
    S9["<b>10 · Build + launch</b><br/>runtime module on the framework stream"]
    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S7 --> S8H --> S9
    S7 --> S8D --> S9
```

Stages 1, 2 and 7 are **shared and identical** on all three. Stages 3–6, 9b and
10 are where backends differ.

| # | Stage | CUDA sm80 | HIP gfx942 (CDNA3) | XPU BMG (proposed) |
| --- | --- | --- | --- | --- |
| 1–2 | DSL → TIR with tile ops | shared | shared | shared |
| 3 | **Instruction choice** (`SelectInst`) | `cuda.mma` (`src/cuda/op/gemm.cc:34`); `mma.sync.m16n8k16` | `rocm.mfma` (`src/rocm/op/gemm.cc`); `v_mfma_f32_16x16x16f16` | `xpu.dpas`; DPAS 8×16×16 (`repeatCount=8`, `executionSize=16`) |
| 3 | **Warp unit / count** for 128 threads | warp = 32 → **4 warps** | wavefront = 64 → **2 wavefronts** (block must be ≥ 64 threads, `src/rocm/op/gemm.cc:154`) | sub-group = 16 → **8 sub-groups** |
| 3 | **Warp partition** (default `Square` policy over 128×128) | 2×2 → each warp **64×64** (`src/cuda/op/gemm.cc:225`, per-warp tile 16×8) | 2×1 → each wave **64×128** (per-wave tile 16×16) | 4×2 → each sub-group **32×64** (XPU's own partition with an 8×16 unit) |
| 3 | MMA calls per warp per K=16 step | 4×8 = 32 `mma.sync` | 4×8 = 32 MFMA | 4×4 = 16 DPAS |
| 4 | **C_local fragment layout** | mma accumulator layout (each lane holds 2×2 of each 16×8 tile) | MFMA accumulator layout (each lane holds 4 rows of one column per 16×16 tile) | DPAS layout: lane *l* holds column *l*, element *i* = row *i* (`float8` per 8×16 tile) |
| 4 | **A/B shared layout** | **swizzled** (`make_swizzled_layout`) so `ldmatrix` is bank-conflict-free | MFMA-friendly layout with swizzle/padding | Tile-contiguous layouts chosen by the GEMM, one SLM read per DPAS tile (9.4, *Shared operands*). Or no SLM for A/B at all: 2D block loads straight into registers (7.4) |
| 5 | **Pipelining** (`num_stages=3`) | **async**: `TargetCudaHasAsyncCopy` → `cp.async` + commit/wait groups; 3 SLM buffers; loads for k+2 in flight during gemm of k | **stripped**: on every ROCm target except gfx950, `PipelinePlanning` removes `num_stages` and the loop runs **sequentially** (`src/transform/pipeline_planning.cc:1150`) | **synchronous multi-buffering**: `TargetHasAsyncCopy=false`, so stages and buffers are kept but copies are ordinary loads/stores (as on Metal/WebGPU). Phase 3: 2D block **prefetch** k+2 ahead, the Triton/sycl-tla replacement for `cp.async` |
| 6 | **copy global → shared** | 16 B `cp.async` per thread (8 halves); A tile 4096 halves → 4 issues/thread | 16 B vectorized global load → `ds_write` (LDS) | 16 B vectorized load (`sycl::vec<half,8>`) → SLM store; later `__spirv_Subgroup2DBlockLoadINTEL` |
| 6 | **shared → registers** | `ldmatrix.x4` | `ds_read` (`ds_read_b64_tr_b16` on gfx950) | sub-group SLM reads into `short8` (A) / `int8` (B, VNNI) |
| 6 | **gemm inner op** | `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | `__builtin_amdgcn_mfma_f32_16x16x16f16` | `__spirv_SubgroupMatrixMultiplyAccumulateINTEL(16, a, b, c, flags)` |
| 6 | **epilogue C_local → global** (fp32 → fp16) | per-lane scattered 2-element stores | per-lane stores along the MFMA output layout | lane *l* writes column *l* of each row, so 16 lanes write 16 consecutive halves per row (naturally coalesced); later a 2D block store |
| 7 | flatten / vectorize / unroll | shared | shared | shared (`thread_warp_size=16` must be set; several passes default to 32 or 1) |
| 8 | **Barriers** (`ThreadSync("shared")`) | `__syncthreads()` | `__syncthreads()` (HIP) | `sycl::group_barrier(grp)` or `item.barrier(local_space)` |
| 8 | Host/device split, packed API | shared; device check `kDLCUDA` | shared; `kDLROCM` | shared; `kDLOneAPI` |
| 9a | Host codegen | shared C/LLVM | shared C/LLVM | shared C/LLVM |
| 9b | **Device codegen** | `CodeGenTileLangCUDA` → CUDA C++ + `tl_templates/cuda` (CuTe) | `CodeGenTileLangHIP` → HIP C++ + `tl_templates/hip` | `CodeGenTileLangXPU` → SYCL C++ free-function kernel + `tl_templates/xpu` |
| 10 | **Compile** | nvcc or NVRTC → cubin | hipcc → hsaco (`tilelang_callback_hip_compile`) | icpx → SPIR-V (+ ocloc → zebin) (`tilelang_callback_xpu_compile`) |
| 10 | **Runtime module** | TVM `CUDAModuleNode` (`3rdparty/tvm/src/runtime/cuda`) | TVM `ROCMModuleNode` (`3rdparty/tvm/src/runtime/rocm`) | TileLang `XPUModuleNode` (`src/xpu/runtime`); TVM has none |
| 10 | **Launch** | `cuLaunchKernel(grid, block, smem, stream)` | `hipModuleLaunchKernel(…)` | `queue.submit` → `set_arg` + `parallel_for(nd_range)` with SYCL's reversed dims |
| 10 | **Stream** | torch CUDA stream via tvm-ffi | torch (HIP masquerading as CUDA) stream via tvm-ffi | torch XPU `sycl::queue*` via tvm-ffi (verified, P8/P10) |

#### Resource budget for this kernel

| Resource | CUDA sm80 | HIP gfx942 | XPU BMG |
| --- | --- | --- | --- |
| Accumulator per lane | 64×64 / 32 = **128 fp32** | 64×128 / 64 = **128 fp32** | 32×64 / 16 = **128 fp32** |
| Register file per lane | 255 32-bit regs | 512 VGPR+AGPR | **128 GRF** (default) or **256** (large-GRF mode). One SIMD16 fp32 value fills one 64-byte GRF |
| Fits? | yes | yes | **Not in 128-GRF mode.** The accumulators alone use all 128 GRFs, so this tile needs **256-GRF mode** (spill-driven retry, 7.6) or 256 threads (16 sub-groups, 32×32 each). sgl-kernel-xpu's 128×128×32 BMG GEMM uses this same 8-sub-group layout with 256 GRF |
| Shared memory per stage | A 8 KiB + B 8 KiB = 16 KiB | 16 KiB | 16 KiB |
| Shared memory total | 3 stages = 48 KiB (of 164 KiB) | 16 KiB (pipelining stripped) | 3 stages = 48 KiB (of 128 KiB SLM) |
| Latency hiding | `cp.async` overlaps the next tiles' loads with MMA | none in this loop (sequential) | MVP: hardware threads per XVE plus multi-buffering; Phase 3: 2D block prefetch |

#### Takeaways

1. **Same TileLang program, three instruction sets.** Only stages 3–6, 9b
   and 10 are backend code, which is the same split that lets ROCm reuse
   everything else.
2. **XPU's unit is half of CUDA's warp.** With 16 lanes and an 8×16 DPAS
   tile, the same 128 threads become 8 sub-groups, so XPU needs its own warp
   partition and its own fragment layouts (`dpas_layout.py`). The CUDA ones
   (`gemm_layouts.cc`, which asserts multiples of 32) are not reused.
3. **Registers are the tight resource on XPU, not shared memory.** Autotuner
   defaults and the GRF policy must account for it (13.4).
4. **XPU pipelining is better than ROCm's today and worse than CUDA's until
   Phase 3.** XPU keeps multi-buffering where ROCm strips it, but without an
   async copy the real overlap only comes with prefetch.

### 3.2 Concept mapping: what XPU must match vs. what is CUDA-only

XPU does **not** need every CUDA feature. It must implement TileLang's
**language semantics**: everything a portable kernel written with the common
`tilelang.language` can express. CUDA-specific hardware features are reached
through the CUDA dialect (`tilelang.cuda.language`) or through CUDA-only
lowerings, and portable kernels do not depend on them. Each row is classified:

- **Required:** part of the common language; XPU must support it for portable
  kernels to run.
- **Equivalent:** a CUDA performance mechanism with an Intel counterpart. Use
  it for speed; correctness does not depend on it.
- **CUDA-only:** no Intel equivalent. Reject with a clear message if a
  CUDA-dialect kernel uses it on XPU.

| TileLang / CUDA concept | Required for XPU? | Intel Xe2 hardware | SYCL emission |
| --- | --- | --- | --- |
| block (`blockIdx`) | **Required** | work-group on an Xe-core | `get_group_id(d)`. SYCL dims are reversed (last dim is fastest): map `x→2`, `y→1`, `z→0` |
| thread (`threadIdx`) | **Required** | work-item (SIMD lane of a hardware thread) | `get_local_id(d)` |
| warp (32) | **Required** (as a concept: warp-level ops, `T.get_warp_idx`, warp partition) | **sub-group (16 or 32)**; DPAS needs **SIMD16** | `sub_group_size<16>` kernel property; `thread_warp_size=16` target attr |
| `__shared__` / `shared.dyn` | **Required** (`T.alloc_shared`) | SLM, 128 KiB per Xe-core (B60) | `group_local_memory_for_overwrite<T[N]>` (static) / work-group scratch memory (dynamic) |
| `__syncthreads()` | **Required** (inserted by `ThreadSync`) | work-group barrier | `sycl::group_barrier(grp)` / `item.barrier(local_space)` |
| `__shfl_*_sync` | **Required** (reductions, `T.reduce_*`, allreduce) | sub-group shuffle | `select_from_group`, `permute_group_by_xor`, `shift_group_left`, `reduce_over_group` |
| `atomicAdd` / `atomicMax` … | **Required** (`T.atomic_add` etc.) | native int and float atomics (`cl_ext_float_atomics`) | `sycl::atomic_ref<…>` |
| `T.gemm` | **Required**, via FMA (MVP) or DPAS | — | `xpu.fma` / `xpu.dpas` |
| fp16 / bf16 / fp32 / int8 types | **Required** | native | `sycl::half`, `sycl::ext::oneapi::bfloat16` |
| int4 / uint4 | Supported (packed in memory, 8-bit in registers) | 8-bit integer instructions | `signed char` / `unsigned char`, `tl::int4_*` |
| tfloat32 | Supported (GEMM operands) | DPAS tf32 mode; stored as fp32 | `float`, `tl::dpas_m8n16k8` |
| fp8 / fp4 types | Supported (storage, casts, fp8 and fp4 `T.gemm` with fp32 accumulation on fp16 DPAS; fp4 packed like int4) | software conversions on BMG (CRI has instructions) | `fp8_e4_t` / `fp8_e5_t` / `fp8_e8_t` / `fp4_e2_t` (`tl_templates/xpu/fp8.h`) |
| stream / device pointer | **Required** | in-order SYCL queue; USM pointers | `sycl::queue*` from tvm-ffi; raw `T*` |
| `mma.sync` / `wgmma` / `tcgen05` | **Equivalent** (instruction behind `T.gemm`) | **DPAS** (XMX) 8×16×16 fp16/bf16 → fp32, 8×16×32 int8 / uint8, 8×16×64 int4, 8×16×8 tf32 | `__spirv_SubgroupMatrixMultiplyAccumulateINTEL` |
| `ldmatrix` / `stmatrix` | **Equivalent** | sub-group block reads / 2D block I/O | `__spirv_Subgroup2DBlockLoadINTEL` / `…StoreINTEL` |
| `cp.async` + software pipeline | **Equivalent** (`T.Pipelined` must still run, possibly without overlap) | no async copy; 2D block **prefetch** | `TargetHasAsyncCopy=false`; `__spirv_Subgroup2DBlockPrefetchINTEL` |
| TMA (bulk tensor copy) | **Equivalent** (as a copy mechanism) | 2D block load with hardware bounds and zero fill | same intrinsics |
| shared-memory swizzle | **Equivalent** (layout choice) | SLM bank behaviour differs; often unnecessary with 2D block I/O | layout inference choice |
| named barriers / `bar.sync id` | **Equivalent** | split barriers, named sub-group barriers | `intel_manageable_barrier_*`, `cl_khr_subgroup_named_barrier` |
| thread-block clusters, distributed shared memory | **CUDA-only** | none | reject in `MaterializeKernelLaunch` |
| `mbarrier`, warp specialization with TMA producers | **CUDA-only** (as CUDA constructs) | none directly | reject; split barriers may give an XPU-specific design later |
| tensor memory (`tcgen05` TMEM), WGMMA async groups | **CUDA-only** | none | reject in `xpu.Gemm::SelectInst` |
| PTX inline asm, `T.ptx_*` intrinsics, CUDA graphs, CUPTI | **CUDA-only** | — | reject; profiler uses `torch.xpu.Event` |

**Rule of thumb:** if a kernel uses only the common `tilelang.language`, it
must compile and run on XPU (MVP). If it imports `tilelang.cuda.language` and
uses CUDA-only constructs, XPU fails at lowering with a message naming the
construct, as ROCm and Metal do today. It never fails later in the driver or
compiler.

### 3.3 What the generated device code would look like (illustrative)

```cpp
// generated by CodeGenTileLangXPU (sketch)
#include <sycl/sycl.hpp>
#include <tl_templates/xpu/common.h>   // types, bf16, vector helpers
#include <tl_templates/xpu/gemm.h>     // DPAS wrappers / fragment helpers
#include <tl_templates/xpu/reduce.h>   // sub-group AllReduce
namespace syclex = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<3>))
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::sub_group_size<16>))
void main_kernel(const sycl::half* __restrict__ A,
                 const sycl::half* __restrict__ B,
                 sycl::half* __restrict__ C) {
  auto it  = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto grp = it.get_group();
  const int bx = grp.get_group_id(2), by = grp.get_group_id(1);
  const int tx = it.get_local_id(2);
  auto& A_shared = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::half[128 * 32]>(grp);
  auto& B_shared = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::half[32 * 128]>(grp);
  float C_local[...];                       // DPAS accumulator fragments (float8 per micro-tile)
  ...
  for (int k = 0; k < K / 32; ++k) {
    /* vectorized global→SLM copies */
    sycl::group_barrier(grp);
    /* tl::xpu::dpas_8x16x16(acc, a_frag, b_frag) */
    sycl::group_barrier(grp);
  }
  /* fragment → global store */
}
```

---

## 4. Hardware & Toolchain Capability (measured on this machine)

| Capability | B60 / driver | Needed for |
| --- | --- | --- |
| Max work-group size | 1024 | `max_num_threads` |
| Sub-group sizes | 16, 32 | `thread_warp_size` |
| Local memory (SLM) | 128 KiB | `max_shared_memory_per_block` |
| Compute units (XVEs) | 160 | carver / autotuning heuristics |
| Global memory | 22.7 GiB | — |
| `cl_intel_subgroup_matrix_multiply_accumulate` (+ `_tf32`) | yes | DPAS GEMM |
| `cl_intel_subgroup_2d_block_io`, `_buffer_prefetch` | yes | tile loads, pipelining |
| `cl_khr_fp16`, `cl_intel_bfloat16_conversions`, `cl_khr_fp64` | yes | dtypes |
| `cl_ext_float_atomics`, int64 atomics | yes | `atomic_add`, reducers |
| `cl_khr_subgroup_*` (shuffle, ballot, clustered reduce, non-uniform arithmetic) | yes | allreduce, warp ops |
| `cl_intel_split_work_group_barrier`, `cl_khr_subgroup_named_barrier` | yes | future warp-specialization analogues |
| SPIR-V IL | 1.0 – 1.5 | loading offline-built kernels |
| SYCL backends | Level Zero (GPU ×8), OpenCL | runtime |
| Compilers | icpx 2026.1 (`-fsycl`, `spir64_gen`), ocloc, sycl-jit (runtime compile) | build modes |

---

## 5. Feasibility Evidence (probes run on the B60)

| # | Probe | Result |
| --- | --- | --- |
| P1 | SYCL `joint_matrix` fp16 8×16×16 MMA, AOT-compiled (`-fsycl-targets=spir64_gen -Xs "-device bmg"`), Level Zero | **Pass** — max error 0 vs. CPU reference |
| P2 | OpenCL C using `intel_sub_group_f16_f16_matrix_mad_k16` + `intel_sub_group_block_read*`, compiled offline with `ocloc -device bmg` | **Pass** — produced native `.bin` and `.spv` |
| P3 | SYCL **free-function kernel** source compiled **at runtime** (`create_kernel_bundle_from_source(…, source_language::sycl)`), launched with `handler::set_args` + `parallel_for(nd_range, kernel)` | **Pass** — correct result, ~1.4 s cold compile |
| P4 | OpenCL C source compiled at runtime via the same API | **Pass** — ~0.16 s |
| P5 | Loading the ocloc-built SPIR-V DPAS kernel into SYCL (`source_language::spirv`) | **Pass** — kernel found in bundle |
| P6 | SYCL free-function kernel (`nd_range_kernel<3>`, `sub_group_size<16>`, `reduce_over_group`) → `icpx -fsycl -fsycl-device-only -fno-sycl-use-bitcode` → **SPIR-V** → `zeModuleCreate(IL_SPIRV)` → `make_kernel_bundle`/`make_kernel` (Level Zero interop) → `set_arg` + `parallel_for` | **Pass** — correct result; SPIR-V 1.1 KB, ~1.5 s compile (mostly `sycl.hpp` parsing); kernel symbol is `__sycl_kernel_<name>` |
| P7 | Same SPIR-V → `ocloc compile -spirv_input -device bmg` → **native zebin** → `zeModuleCreate(NATIVE)` → launch | **Pass** — correct result; ocloc ~0.1 s |

Conclusions:

- **Default load path (P6/P7):** TileLang compiles SYCL C++ to SPIR-V at Build
  time, optionally to a native zebin, and the runtime module loads it with
  Level Zero and wraps it as a `sycl::kernel`. This is exactly Intel Triton's
  production path (`third_party/intel/backend/driver.c:610-830`), so it carries
  the least runtime risk. It also does not need the SYCL runtime compiler
  (`sycl-jit`) on user machines.
- **Runtime compile (P3)** is an NVRTC analogue. It is kept as an optional
  developer mode, not the default.
- The matrix engine is reachable both from SYCL (`joint_matrix`, SPIR-V
  intrinsics) and OpenCL C, so the DPAS emitter can target the lowest-level,
  most controllable form.

### 5.1 Phase 0 spike results (PyTorch interop)

Environment: conda env `upstream_b60_py312_env`, which has `torch 2.14.0+xpu`,
`intel-sycl-rt 2026.1.0` (the same release as the local icpx 2026.1) and
8 visible B60s. `apache-tvm-ffi 0.1.16` was installed into a scratch
directory via `PYTHONPATH`, so the env itself was not modified.

| # | Probe | Result |
| --- | --- | --- |
| P8 | DLPack and stream exchange: `torch.Tensor` natively has `__dlpack_c_exchange_api__`; an XPU tensor reports `(kDLOneAPI, 3)`. A tvm-ffi function called with an `xpu:3` tensor reads `TVMFFIEnvGetStream` and compares it with `torch._C._xpu_getCurrentRawStream(3)` | **Pass**: equal on the default stream, on a side stream (`torch.xpu.stream(s)`) and under `use_torch_stream()`. **Implicit capture works; no `wrap_callable` is needed.** |
| P9 | Runtime-module stand-in (`libxpu_rt.so`: a tvm-ffi C++ module built with `icpx -fsycl -shared`, rpath to the env's `lib/`). It loads P6's SPIR-V through Level Zero, takes the queue from `TVMFFIEnvGetStream`, and launches between torch ops with no syncs (`a*3` → kernel → `+1`) | **Pass**: max error 0 on the default and a side stream; ordering is correct. Only **one** `libsycl` is mapped in the process (the env's `libsycl.so.9`, shared with torch). |
| P10 | tvm-ffi version check: P8 and P9 rerun with pip `apache-tvm-ffi` **0.1.11 and 0.1.12** (TileLang's allowed range), with the runtime stand-in rebuilt against the **0.1.11 headers** (the TVM fork's nested pin `3c35034`) | **Pass**: implicit capture matches torch's queue (default and side stream); kernels correct, max error 0; one `libsycl`, one `libtvm_ffi`. Only `use_torch_stream()` fails below 0.1.16 (it calls `torch.cuda`). **No pin change needed.** |

Phase 0 is therefore done, with no dependency changes required (P10). The
runtime design in 7.6 is validated end to end in a real PyTorch process.

Still open: 64-bit indexing and >4 GB buffers, multi-device context
behaviour (torch uses the platform default context), the `grf_size`
property on free-function kernels, and behaviour on LTS drivers.

---

## 6. Options Evaluated

| Criterion | A. TVM `opencl` codegen | B. TVM `vulkan` (SPIR-V) | **C. New SYCL codegen** |
| --- | --- | --- | --- |
| Existing code | OpenCL C codegen always built (`3rdparty/tvm/src/target/opencl`) | GLCompute SPIR-V (`src/target/vulkan`) | none — new `CodeGenTileLangXPU` |
| DPAS / matrix | none; would add Intel builtins | `SPV_NV_cooperative_matrix` only | `joint_matrix` / SPIR-V intrinsics |
| bf16 / fp8 | not supported (PrintType throws) | partial | full C++ types (`sycl::ext::oneapi::bfloat16`) |
| Sub-group ops | only `intel_sub_group_shuffle` | barriers only | full SYCL group algorithms |
| Templates (`tl_templates`) | no (OpenCL C) | no | **yes (C++17)** |
| Memory model / PyTorch interop | `cl_mem` buffers — **not** USM, not zero-copy with torch XPU | Vulkan buffers — not interoperable | **USM pointers — zero-copy with torch** |
| Stream ordering with torch | separate OpenCL queue | separate Vulkan queue | **same SYCL queue** |
| Loadable by Level Zero / OpenCL | yes (runtime compile) | **no** (Shader capability, not Kernel) | yes |
| Closest TileLang analogue | WebGPU | — | ROCm (HIP C++) |
| Effort | low to start, high to make competitive | high, wrong runtime | medium-high, clean path to performance |

**Decision: Option C.** A is attractive only for a quick demo; every
performance and interop feature would have to be bolted onto TVM's OpenCL
codegen *and* its runtime, and its `cl_mem` model fights PyTorch. B targets the
wrong execution model. C matches how CUDA/HIP work in TileLang today and is the
same runtime as PyTorch XPU, oneDNN and Intel's SYCL CUTLASS port.

OpenCL C stays a useful *secondary* tool: the ocloc path (P2) is handy for
micro-benchmarking DPAS/2D-block instruction sequences during emitter work.

---

## 7. Proposed Design

### 7.1 Component diagram

```mermaid
flowchart TB
    subgraph PY["tilelang/xpu/ (Python)"]
        INIT["__init__.py<br/>import order: target → transform → language → intrinsics → op → backend"]
        TGT["target.py<br/>detector (torch.xpu / sycl-ls), normalizer<br/>'xpu' | 'xpu -arch=bmg' | dict | Target"]
        LANG["language/<br/>common + dpas / sub-group / block_io helpers"]
        INTR["intrinsics/<br/>DPASIntrinEmitter, dpas_layout.py"]
        OPG["op/gemm/<br/>GemmDPAS ('xpu.dpas'), GemmFMA ('xpu.fma')"]
        PIPE["pipeline.py<br/>XPUPassPipelineBody"]
        CGEN["codegen.py<br/>target.build.tilelang_xpu[_without_compile]"]
        EXB["execution_backend.py<br/>[tvm_ffi]"]
        BK["backend.py<br/>BackendModule('xpu') + compile callback (icpx)"]
        CONTRIB["contrib/icpx.py<br/>toolchain finder + AOT compile"]
    end

    subgraph NATIVE["src/xpu/ (C++)"]
        KIND["target.cc<br/>TVM_REGISTER_TARGET_KIND('xpu', kDLOneAPI)"]
        TU["target_utils.{h,cc}<br/>TargetIsXPU, TargetXPUGetSubgroupSize, arch preds"]
        OPS["op/*.cc<br/>gemm (SelectInst), copy, fill, reduce, atomic_add,<br/>atomic_reduce, transpose, scan, finalize_reducer, builtin"]
        CG["codegen/codegen_xpu.{h,cc}<br/>CodeGenTileLangXPU : CodeGenTileLangCBase<br/>intrin_rule_xpu.cc"]
        RMOD["codegen/rt_mod_xpu.cc<br/>BuildTileLangXPU"]
        RUN["runtime/xpu_module.cc<br/>XPUModuleNode : ffi::ModuleObj"]
        DAPI["runtime/xpu_device_api.cc<br/>device_api.oneapi"]
        CMK["CMakeLists.txt (USE_XPU)"]
    end

    subgraph TPL["src/tl_templates/xpu/"]
        H["common.h · copy.h · gemm.h · reduce.h · atomic.h · scan.h · debug.h"]
    end

    BK --> PIPE & CGEN & EXB
    CGEN --> RMOD --> CG --> H
    RMOD --> RUN
    OPG --> INTR
    OPS -. registers .-> KIND
    RUN --> DAPI
```

### 7.2 Target & context

- **Kind:** `xpu`, device type `kDLOneAPI` (14 — the DLPack type PyTorch uses
  for XPU tensors). Registered in `src/xpu/target.cc` exactly like
  `src/ascend/target.cc:36`.
- **Attributes:** `arch` (`bmg`, `cri`),
  `thread_warp_size` (default **16**; `32` allowed for SIMT-only kernels),
  `max_num_threads` (1024), `max_shared_memory_per_block` (from device),
  `supports_dpas`, `supports_2d_block_io`, `supports_kernel_status_return=false`,
  keys `{"xpu","gpu"}`.
  Several shared passes read `thread_warp_size` with a default of 32
  (thread sync, layout cost model) or **1** (allreduce), so setting it
  explicitly is mandatory.
- **Detector** (`tilelang/xpu/target.py`): lazy `torch.xpu.is_available()`
  → `torch.xpu.get_device_capability()` (`architecture` enum, `has_*` flags,
  `driver_version`) → canonical `Target`. Map the
  `sycl::ext::oneapi::experimental::architecture` value to an ocloc device
  name (`bmg`, `cri`) as Triton's
  `backend/arch_parser.c` does. Confirm features with
  `device.ext_oneapi_supports_cl_extension` (`cl_intel_subgroup_matrix_multiply_accumulate`,
  `cl_intel_subgroup_2d_block_io`, `cl_intel_bfloat16_conversions`), with an
  environment override for testing. Apply driver gates: SPIR-V 2D block I/O
  builtins need compute-runtime build ≥ 39122 (IGC 2.38; Triton
  `driver.py:437-451`). This machine is exactly at that build.
  The detector returns `None` when torch or the device is absent so other
  detectors keep working. Normalizer accepts `"xpu"`, `"xpu -arch=bmg"`, dicts,
  `Target` objects; rejects unknown arches with an actionable message.
- **Manifest** (`tilelang/xpu/backend.py`):

```python
BACKEND = register_backend(
    BackendModule(
        name="xpu",
        target_kinds=("xpu",),
        pipelines={"xpu": PassPipeline("xpu", XPUPassPipelineBody)},
        device_codegens={"xpu": DeviceCodegen("xpu", build=build_xpu, build_without_compile=build_xpu_without_compile)},
        host_codegens=STANDARD_HOST_CODEGENS,
        execution_backends=(
            ExecutionBackendSpec(
                "tvm_ffi",
                enable_host_codegen=True,
                enable_device_compile=True,
            ),  # implicit stream capture verified (P8); wrap_callable only for torch < 2.14
        ),
        callbacks={"tilelang_callback_xpu_compile": tilelang_callback_xpu_compile},
    )
)
```

### 7.3 Language dialect

`tilelang/xpu/language/__init__.py` starts as **common-only** (all portable
kernels work unchanged). Later extensions, all emitting TIR builtins lowered by
the XPU pipeline:

- `T.dpas(...)`, `T.dpas_store(...)` — explicit matrix-engine access (like ROCm `T.mfma`);
- `T.block_load_2d / block_store_2d / block_prefetch_2d`;
- `T.subgroup_size()`, `T.subgroup_shuffle*`, `T.subgroup_reduce`.

### 7.4 Pass pipeline

Start from `tilelang/rocm/pipeline.py` verbatim, then:

| Change | Reason |
| --- | --- |
| `MaterializeKernelLaunch(default_threads=128)`, reject clusters | no thread-block clusters |
| `TargetHasAsyncCopy(xpu) = false` initially | no `cp.async`; `T.Pipelined` keeps multi-buffered SLM stages with synchronous copies (as on Metal/WebGPU, and unlike ROCm, where `PipelinePlanning` strips the pipeline on every target except gfx950) |
| `LowerThreadAllreduce` allow-list | add `"xpu"` to `IsWarpReduction` (`src/transform/lower_thread_allreduce.cc:856`) and lower `tvm_warp_shuffle*` via `intrin_rule_xpu.cc` |
| `ThreadSync("shared")`, `("shared.dyn")` | unchanged; barrier emitted as `group_barrier` |
| Later: `XPUInjectBlockPrefetch` | Xe2 analogue of async copy for `T.Pipelined` (see below) |

**Pipelining without `cp.async` — what Triton does.** Intel Triton does not
stage GEMM operands through SLM at all. Its pipeliner
(`lib/TritonIntelGPUTransforms/Pipeliner/MatmulLoopPipeline.cpp`) issues 2D
block **prefetches** into L1/L3 `num_stages` iterations ahead, and the real
loads go straight from global memory into registers in DPAS layout. It can
optionally use split barriers (`intel_manageable_barrier_*`) around the loop.
For TileLang this suggests two stages:

1. MVP: keep TileLang's normal `global → shared → fragment` model with a
   synchronous multi-buffered software pipeline (correct, simple).
2. Performance: an XPU pass that recognises `T.copy(global → shared)` whose
   only consumer is `T.gemm`, and lowers it to 2D block loads straight into
   DPAS fragments plus prefetches for `T.Pipelined` stages, skipping SLM. This
   is a layout-inference-level change and needs design review with TileLang
   maintainers, because it changes what `alloc_shared` means on XPU.

Keep the full ordered list visible in `tilelang/xpu/pipeline.py`; no engine
branches.

### 7.5 Device codegen (`CodeGenTileLangXPU`)

- Inherits `CodeGenTileLangCBase` (`src/backend/common/codegen/codegen_c_base.h`)
  like HIP; overrides `EmitPreamble_` (`<sycl/sycl.hpp>`, `tl_templates/xpu/*`).
- Each device `PrimFunc` → `extern "C"` **SYCL free-function kernel** with
  `nd_range_kernel<3>` and `sub_group_size<N>` properties (verified in P3).
- Thread tags: `blockIdx.{x,y,z}` → `get_group_id(2,1,0)`, `threadIdx.*` →
  `get_local_id(2,1,0)` — the reversal is centralised in one helper.
- Memory scopes: `shared`/`shared.dyn` → SLM (static via
  `group_local_memory_for_overwrite`, dynamic via work-group scratch
  memory property), `local` → registers, `global` → USM pointer params.
- Barriers / fences: `tvm_storage_sync("shared")` → `group_barrier`;
  `"warp"` → `sub_group` barrier; a partial `tvm_storage_sync("shared", id,
  threads)` → an Xe2 named barrier over `threads` (see the Phase 3 notes on
  named barriers). `T.sync_grid()` → `group_barrier` over the root group
  (`this_work_item::get_root_group<3>()`, `sycl_ext_oneapi_root_group`):
  `rt_mod_xpu.cc` tags such kernels with TVM's cooperative-launch parameter,
  and `tl_xpu_rt_launch` (`kTLXPULaunchRootSync`) launches them with
  `nd_launch(..., launch_config(range, properties{use_root_sync}), kernel)`
  after checking the grid against `max_num_work_groups`, which fails a grid
  that cannot be resident at once instead of letting it deadlock. On a
  recording queue it fails instead: Level Zero records the launch, but
  `urGraphInstantiateGraphExp` returns `UR_RESULT_ERROR_UNSUPPORTED_FEATURE`
  for a graph holding it, which torch reports only as "Failed to instantiate
  native UR executable graph" at the end of the capture.
- Builtins: `tl.xpu_dpas` → `__spirv_SubgroupMatrixMultiplyAccumulateINTEL`
  (or `joint_matrix` in a first cut); block I/O builtins → SPIR-V 2D block
  intrinsics; math via `intrin_rule_xpu.cc` (`sycl::` / `sycl::native::`).
- Warp builtins (`tl_templates/xpu/common.h`): `get_lane_idx`,
  `get_warp_idx[_sync]`, `get_warp_group_idx` and `shuffle_elect` follow
  CUDA's `cuda/intrin.h` from the linear thread index, with the sub-group as
  the default warp; `__ffs` / `__fns` via `sycl::ctz` / `clz`;
  `match_any_sync` / `match_all_sync` compare bits across the sub-group with
  `select_from_group`; `ldg` / `stg` / `lds` / `sts` of 32 to 256 bits and
  `__ldg` are plain loads and stores of raw bits. `named_barrier_arrive` is
  rejected: IGC's named barriers have no arrive-only form.
- Asserts: `T.device_assert` (the XPU dialect's, emitted on every host) and
  a plain `assert` in a kernel body → `device_assert[_with_msg]` in
  `debug.h`, i.e. `__devicelib_assert_fail`. A failing work-item prints the
  message and its ids, and the SYCL runtime later aborts the process; CUDA
  instead raises at the next synchronization. `__builtin_trap` is no
  substitute: IGC removes the failing branch as unreachable.
- Types: `half`, `bfloat16` (`sycl::ext::oneapi::bfloat16`), vectors via
  `sycl::vec` or plain arrays; fp8 and fp4 as one-byte structs (`fp8.h`).
- Reductions and shuffles: emit `sycl::reduce_over_group` /
  `select_from_group` / `permute_group_by_xor`. They compile to SPIR-V
  `GroupNonUniform*` ops, which Triton also emits directly
  (`lib/TritonIntelGPUToLLVM/TargetInfo.cpp:277-340`), with shuffle trees only
  for non-contiguous lane masks.
- **Sub-group size per kernel:** Triton picks 16 when the module's dots can
  use DPAS and 32 otherwise (`lib/TritonAnnotateModule/TritonAnnotateModule.cpp:137-170`).
  TileLang starts with a static target default of 16, which DPAS requires, and
  can later allow a per-kernel override through an annotation that sets the
  `sub_group_size<N>` property.
- **GRF mode:** start at 128 registers per hardware thread. Rebuild with 256
  only if the kernel spills (see 7.6). 256 GRF halves occupancy, so keep it
  opt-in or spill-driven, and expose a pass config
  (`tl.xpu.grf_mode = 128 | 256 | auto`). An explicit mode can be emitted
  per kernel as a property (`sycl::ext::intel::experimental::grf_size<256>`,
  as sgl-kernel-xpu does), so it travels with the SPIR-V instead of being a
  global ocloc flag. Phase 0 should confirm the property is honoured on
  free-function kernels.
- Barriers: sgl-kernel-xpu notes that `item.barrier(local_space)` is still
  cheaper than `sycl::group_barrier` (`cmake/BuildFlags.cmake:143-147`).
  Benchmark both on BMG before fixing the codegen choice.
- Globals (`src/xpu/codegen/rt_mod_xpu.cc`):
  `target.build.tilelang_xpu` (compiled) and
  `target.build.tilelang_xpu_without_compile` (source only, for inspection,
  `get_kernel_source()`, and codegen tests that run without hardware).

### 7.6 Runtime & execution

```mermaid
sequenceDiagram
    participant T as torch (xpu tensors)
    participant F as tvm_ffi adapter
    participant H as host PrimFunc (LLVM/C)
    participant M as XPUModuleNode
    participant Q as sycl::queue (torch current stream)
    participant D as B60 (Level Zero)

    T->>F: kernel(a, b) — DLPack, device_type=kDLOneAPI
    F->>H: packed call (zero-copy USM pointers)
    H->>H: check shapes/strides/device_type
    H->>M: call "main_kernel"(ptrs..., grid, block, dyn_smem)
    M->>M: TVMFFIEnvGetStream(kDLOneAPI, dev) → sycl::queue*
    M->>M: lazy, once per (device, context): zeModuleCreate(SPIR-V | zebin)<br/>→ make_kernel_bundle / make_kernel (Level Zero interop) → sycl::kernel
    M->>Q: submit: set_arg(i, …) + local_accessor for dyn SLM + parallel_for(3D nd_range = grid·block / block, kernel)
    Q->>D: enqueue (in-order with torch ops)
```

- **Build (eager, at compile time)** — `tilelang_callback_xpu_compile`
  (Python, mirrors `tilelang_callback_hip_compile`):
  1. `icpx -fsycl -fsycl-device-only -fno-sycl-use-bitcode` → **SPIR-V**
     (verified, P6). Compile time is dominated by `sycl.hpp`; keep the
     generated preamble minimal (only the headers actually used) and consider
     a precompiled header. Flags borrowed from sgl-kernel-xpu
     (`cmake/BuildFlags.cmake:131-250`):
     - `-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate`
       (required once DPAS or 2D block builtins are emitted);
     - `-sycl-std=2020 -std=c++20 -fno-sycl-instrument-device-code`;
     - IEEE-safe math by default (`-fhonor-nans -fhonor-infinities -no-ftz`),
       with TileLang's existing fast-math pass config switching them off;
     - ocloc `-options`: `-cl-intel-enable-auto-large-GRF-mode` or an explicit
       GRF mode, and `-cl-intel-greater-than-4GB-buffer-required` for large
       tensors.
  2. Optional `ocloc compile -spirv_input -device <arch> -options <flags>` →
     **native zebin** (verified, P7). Default for kernels that will be cached or
     exported; read `spill_size` from the zebin and **rebuild with
     `-cl-intel-256-GRF-per-thread` if it spills** (Triton's heuristic,
     `compiler.py:885-914`).
  3. Kernel symbol in the module is `__sycl_kernel_<func_name>`; record it in
     the function map.
- **`XPUModuleNode : ffi::ModuleObj`** (`src/xpu/runtime/xpu_module.cc`),
  modelled on `src/ascend/runtime/ascend_module.cc` and Triton's
  `driver.c:load_binary`:
  - holds `fmt` (`"spv"` or `"zebin"`; `"sycl"` source only in the optional
    runtime-compile developer mode), the function map (symbol, arg types,
    launch-param tags, dyn-SLM size) and the binary;
  - loads with `zeModuleCreate` (+ build flags such as GRF mode for SPIR-V),
    checks `zeKernelGetProperties().spillMemSize` and retries with large GRF
    on spill, wraps with `make_kernel_bundle<ext_oneapi_level_zero>` /
    `make_kernel`, caches the `sycl::kernel` per (device, context);
  - `GetFunction(name)` returns a wrapped function that resolves the queue,
    binds args with `set_arg` (dynamic SLM as a trailing
    `sycl::local_accessor<int8_t>`) and launches `nd_range<3>`; Triton also uses
    event-less `syclex::nd_launch` where the Level Zero v2 adapter allows it;
  - `SaveToBytes` / `LoadFromBytes` so the kernel cache and export work.
  - **Registration mirrors CUDA/HIP.** For CUDA and HIP the runtime module is
    TVM's: TileLang's codegen calls `CUDAModuleCreateWithFallback` /
    `ROCmModuleCreateWithFallback` (`src/cuda/codegen/rt_mod_cuda.cc:138`,
    `src/rocm/codegen/rt_mod_hip.cc:98`), which look up
    `"ffi.Module.create.cuda"` / `"ffi.Module.create.rocm"` registered by
    `3rdparty/tvm/src/runtime/{cuda,rocm}`. On a miss they return a source-only
    fallback module. TVM has no SYCL runtime, so `src/xpu/runtime/` registers
    `"ffi.Module.create.xpu"` and `"ffi.Module.load_from_bytes.xpu"` itself,
    and the codegen calls an `XPUModuleCreateWithFallback` that copies the
    same pattern. The source-only fallback keeps hardware-free codegen tests
    and `get_kernel_source()` working when `libtilelang_xpu_rt.so` / oneAPI is
    absent.
- **SYCL ABI isolation (top risk, Triton's mitigation):** keep `libtilelang`
  free of any `libsycl` dependency. Put `XPUModuleNode`/`XPUDeviceAPI` in a
  small `libtilelang_xpu_rt.so` that is loaded lazily on first XPU use and is
  built against the **same libsycl PyTorch loads**. Locate SYCL like Triton's
  `find_sycl` (`driver.py:146`): `icpx` on PATH → `ONEAPI_ROOT` → the
  `intel-sycl-rt` wheel (≥ 2025.0) via `importlib.metadata`; link with an rpath
  to that directory. Either build it at install time or, like Triton, build it
  on first use and cache it under a hash that includes the libsycl directory
  and version.
- **`XPUDeviceAPI`** (`device_api.oneapi`): minimal like
  `src/ascend/runtime/ascend_device_api.cc` — `SetDevice`, `GetAttr` (exist,
  max threads, SLM size, sub-group size), stream sync, workspace alloc via
  `sycl::malloc_device` on the **queue's context**. PyTorch and Triton both use
  the platform default context (`ext_oneapi_get_default_context`).
- **Stream:** tvm-ffi has first-class XPU support since
  [apache/tvm-ffi#888](https://github.com/apache/tvm-ffi/pull/888) (merged
  2026-11-04, first released in **v0.1.16**):
  - `"xpu"` / `"oneapi"` map to `kDLOneAPI` (`include/tvm/ffi/device.h:50`);
  - the env-stream contract is defined for XPU: for `kDLOneAPI` the stream is a
    **non-owning `sycl::queue*`** (`include/tvm/ffi/extra/c_env_api.h:44`). So
    `XPUModuleNode` simply calls `TVMFFIEnvGetStream(kDLOneAPI, dev)` and
    casts, exactly like Ascend;
  - `tvm_ffi.use_torch_stream()` captures `torch.xpu.current_stream().sycl_queue`
    and maps the torch index to the global SYCL device id
    (`python/tvm_ffi/stream.py:73-110`).

  Remaining gaps:
  - TileLang pins `apache-tvm-ffi>=0.1.11,<0.1.13` (`pyproject.toml:30`), and
    the TVM fork's nested `3rdparty/tvm-ffi` is at `3c35034` (≈ v0.1.11),
    both before #888. **P10 shows this is fine:** implicit capture and a
    runtime module built against the 0.1.11 headers work under 0.1.11 and
    0.1.12. `TVMFFIEnvGetStream` is device-agnostic, and torch's exchange
    API supplies the XPU queue. The one #888 feature missing below 0.1.16 is
    XPU in `tvm_ffi.use_torch_stream()`, which calls `torch.cuda` there, so
    TileLang XPU code must **not** call `use_torch_stream()` until the pin
    reaches ≥ 0.1.16 (use `use_raw_stream` with
    `torch._C._xpu_getCurrentRawStream` if an explicit stream is needed).
    Raising both pins is an optional cleanup PR, not a prerequisite.
  - **Implicit** per-call stream capture (the zero-copy path the `tvm_ffi`
    adapter uses) asks the tensor producer's DLPack exchange API for
    `current_work_stream` (`python/tvm_ffi/cython/function.pxi:183-230`). The
    fallback provider shipped with tvm-ffi only answers for CUDA/ROCm and
    returns `NULL` for XPU (`python/tvm_ffi/utils/_build_optional_torch_c_dlpack.py`,
    `CurrentWorkStream`). **Verified in P8:** PyTorch 2.14's built-in exchange
    API does answer for XPU, so implicit capture works and no `wrap_callable`
    is needed with `torch>=2.14`. For older torch builds without the native
    exchange API, the in-repo fallback is the XPU spec's `wrap_callable`,
    which wraps calls in `tvm_ffi.use_torch_stream()` or sets the stream from
    `torch._C._xpu_getCurrentRawStream(idx)` (Triton's method,
    `driver.py:883-891`), and the upstream fix would be a few lines adding an
    XPU case to `CurrentWorkStream` in tvm-ffi
    (`c10::xpu::getCurrentXPUStream(id).queue()`).
  - `XPUModuleNode` must raise a clear error if it receives a `NULL` queue,
    never fall back to a private queue, because that would silently break
    ordering with torch.
- **Execution backend: `tvm_ffi` only (decision).** XPU will not support
  `cython`, `nvrtc` or `torch`. Consequences:
  - `ExecutionBackendSpec("tvm_ffi", …)` is the sole entry, so
    `execution_backend="auto"` resolves to it, and requesting any other
    backend for an XPU target fails during `BackendContext` resolution with
    the standard "not compatible" error;
  - no XPU changes to `jit/adapter/cython/*`, `cython_wrapper.pyx`,
    `jit/adapter/wrapper.py` or `libgen.py` (Section 8 lists none);
  - kernel artefacts are always `XPUModuleNode` bytes (SPIR-V/zebin), never
    per-kernel host `.so` files, which keeps a single `libsycl` dependency
    (P9).
  - outputs (`out_idx`, `T.empty`) are allocated by the adapter, not by the
    kernel's host code: XPU does not declare
    `supports_callee_allocated_outputs`. The host-code path allocates through
    the DLPack exchange API's tensor allocator, and PyTorch 2.14's (like
    tvm-ffi's fallback, `_build_optional_torch_c_dlpack.py`) cannot allocate
    on XPU: its oneAPI device lookup needs a data pointer ("Can't get ATen
    device for XPU without XPU data"). The adapter evaluates output dimensions
    computed from symbolic ones, such as `m * 2 + 1`, itself.
- **Empty launches raise.** A grid or block dimension of 0 is a
  `ValueError` at launch, as CUDA's launch rejects it (issue #1993), rather
  than a silent no-op.

### 7.7 Tile operations

| Op | XPU implementation | Notes |
| --- | --- | --- |
| `copy` | `src/xpu/op/copy.cc` — SIMT vectorized (reuse `InferSIMTLayout` / `LowerNormalCopy`, as WebGPU/Metal do); later 2D block I/O | priority 100 |
| `fill`, `transpose` | wrap `src/backend/common/op/{fill,transpose}.h` | trivial |
| `reduce`, `finalize_reducer` | `src/backend/common/op/reduce.h` + `tl_templates/xpu/reduce.h` (`tl::AllReduce` over sub-group shuffles) | sub-group 16/32; float max/min ignore NaN (`sycl::fmax`/`fmin`, as CUDA's `fmaxf`/`__hmax`); `nan_propagate=True` uses `tl::max_nan`/`min_nan` (fp16/bf16 only, as on CUDA) |
| `atomic_add`, `atomic_reduce` | `atomic_simt.h` + `sycl::atomic_ref` | float atomics native |
| `cumsum`, `cummax` | `scan.h` + `tl_templates/xpu/scan.h` | `inclusive_scan_over_group` |
| `gemm` | `src/xpu/op/gemm.cc` `SelectInst`: `xpu.dpas` when dtypes/shapes fit DPAS (fp16/bf16/int8/uint8/tf32, M%8, N%16, K%16/32/8), else `xpu.fma` | |
| `gemm` body | Python: `GemmDPAS` + `DPASIntrinEmitter` (`tilelang/xpu/intrinsics/`) mirroring `MatrixCoreIntrinEmitter` | fragment layouts in `dpas_layout.py` |
| `gemm` fallback | `GemmFMA` — `tilelang/cuda/op/gemm/gemm_fma.py` is target-neutral; promote it to `tilelang/tileop/gemm/` and register for `xpu` explicitly | correctness path for MVP |
| `gemm_sp`, `im2col`, TMA/WGMMA/TCGEN05 | **explicitly unsupported** — fail in `SelectInst` with a clear message | |
| `gemm_blockscaled` | Supported for fp8 / fp4 with fp32 C (`xpu.dpas.blockscaled`): products scaled into C per scale block; nvfp4 scales the fp16 operands | BMG has no scaled DPAS; CRI's would replace the scaling |

**DPAS fragment layout (Xe2, SIMD16, fp16/bf16, M=8 N=16 K=16)** — basis for
`dpas_layout.py`:

```text
A (8×16, half):  lane l holds A[i][l]           for i = 0..7   → short8
B (16×16, half): lane l holds B[2j..2j+1][l]    for j = 0..7   → int8 (VNNI pairs along K)
C (8×16, f32):   lane l holds C[i][l]           for i = 0..7   → float8
Per sub-group: one DPAS = 8×16×16 MACs; a 128-thread work-group = 8 sub-groups.
```

Triton parameterises the same instruction with `DpasEncodingAttr`
(`include/Dialect/TritonIntelGPU/IR/TritonIntelGPUAttrDefs.td:26-322`). Use the
same vocabulary in `dpas_layout.py` so per-arch tables can be cross-checked:

| Parameter | Meaning | Xe2 (BMG) |
| --- | --- | --- |
| `repeatCount` | M rows per instruction | 1..8 (8 used) |
| `systolicDepth` | systolic stages | 8 |
| `executionSize` | N = lanes | **16** |
| `opsPerChannel` | K packing: K = 8 × ops | 4 (int8/fp8), 2 (fp16/bf16), 1 (tf32) |
| `repCluster` | DPAS tiles covered by one 2D load | bounded by 32 rows × 64 B |

CRI (Xe3P) values are to be confirmed on hardware (7.8).

- Lower `tl.xpu_dpas` to `__spirv_SubgroupMatrixMultiplyAccumulateINTEL(K, a, b, c, flags)`,
  passing A/B as packed `i16`/`i32` vectors and bf16 as `i16`. That is
  Triton's lowering (`TritonGENToLLVMPass.cpp:781`), with GenISA intrinsics only
  on old LTS drivers. Keep `joint_matrix` only as a first-cut fallback.
- Like Triton, the first version enables DPAS **only for sub-group size 16**;
  any other sub-group size uses the FMA GEMM.

**2D block I/O constraints** (Triton `lib/Dialect/TritonGEN/IR/TritonGENOps.cpp:33-170`).
`src/xpu/op/copy.cc` must check these before choosing a 2D block copy, and
fall back to SIMT copy otherwise:

| Field | Constraint |
| --- | --- |
| base address | 64 B aligned. Triton compensates misalignment by adjusting width/x. |
| width / height / pitch (bytes) | < 2^24; width ≥ 64 and a multiple of max(4, elem); pitch ≥ 64, a multiple of 16, ≥ width |
| tile | power-of-two dims; height ≤ 32; elem_bits × tile_w × v_blocks ≤ 64 B per row; v_blocks ≤ 4 (≤ 2 for 32-bit, 1 for 64-bit) |
| x offset | multiple of 4 (8-bit) / 2 (16-bit) elements |
| out of bounds | zero-filled by hardware, which is useful for tail tiles |
| intrinsics | `__spirv_Subgroup2DBlockLoad[Transform|Transpose]INTEL`, `…StoreINTEL`, `…PrefetchINTEL` |

### 7.8 Multi-architecture: BMG (Xe2) and CRI (Xe3P)

Both GPUs are in scope. The design is **arch-agnostic down to SPIR-V**. The
dialect, pipeline, SIMT tile ops, SYCL codegen, `XPUModuleNode`, Level Zero
loading and `tvm_ffi` execution are identical, and only arch-parameterised
choices differ. Verified: ocloc 2026.1 already compiles P6's SPIR-V for
`-device cri` (IP 35.11.0), so the same SPIR-V targets both arches and only
the native zebin is per-arch.

| Area | BMG (Xe2, "Xe20") | CRI (Xe3P, "Xe35") | Where it is handled |
| --- | --- | --- | --- |
| Target attr | `arch=bmg` | `arch=cri` | `tilelang/xpu/target.py`; ocloc `-device` name |
| Detection | `architecture` enum `intel_gpu_bmg_g21/g31` | `intel_gpu_cri`; the C++ enum needs oneAPI **≥ 2026.2** (sgl-kernel-xpu `src/sycl/Device.cpp:28-34`) | Map the raw integer from the `architecture` field of `torch.xpu.get_device_capability()` in Python, or the Level Zero `ipVersion` (20 vs 35), so TileLang does not depend on the enum at compile time |
| Sub-group size and DPAS | 16; fp16/bf16/int8/tf32 DPAS | DPAS family as BMG; **plus scaled DPAS** for mx formats (`__spirv_SubgroupScaledMatrixMultiplyAccumulateINTEL`, incl. fp4) and fp8/fp4 conversions | `GemmDPAS` shared; CRI-only paths behind capability flags (Triton `has_subgroup_scaled_matrix_multiply_accumulate[_fp4]`, `has_f8/f4_conversions`) → natural home for TileLang's `gemm_blockscaled` |
| GRF modes | 128, 256 | 128, 160, 192, 256, **512** (Triton `compiler.py:179`) | `tl.xpu.grf_mode` validated against the arch's mode list; spill-retry ceiling per arch |
| 2D block I/O | 64 B base alignment; 64 B/row prefetch | relaxed base alignment; **256 B prefetch and load/store** | `block_io_base_alignment`, `has_256b_prefetch` capability attrs consumed by `src/xpu/op/copy.cc` and the prefetch pass |
| L1 store policy | write-bypass; narrow 2D stores go through L1 (Triton `l1_store_write_bypass`) | default | codegen cache-control hint per arch |
| Tile configs | Section 13.4 | separate tuned instances (sgl-kernel-xpu `*Xe35.cmake`) | carver/autotuner tables keyed on `arch` |
| Build artefacts | zebin `-device bmg` | zebin `-device cri` | cache key includes `arch`; keep the portable SPIR-V next to the zebin and JIT it via `zeModuleCreate(IL_SPIRV)` on an arch with no matching zebin |

Rules that keep this cheap:

1. **Capability-driven, not name-driven.** Passes and op selectors test
   attributes (`supports_scaled_dpas`, `max_grf_mode`, `has_256b_prefetch`,
   `block_io_base_alignment`) that the detector fills from the device. Only
   the target normalizer maps `arch` to defaults, as Triton's
   `get_device_properties` does. Adding the next arch is then a table entry.
2. **One backend, not two.** BMG and CRI share the `xpu` target kind and one
   `BackendModule`. They are not variants needing separate manifests.
3. **Mixed-arch hosts.** The runtime module caches kernels per
   (device, context), so a process using a BMG and a CRI device loads the
   matching zebin (or SPIR-V) on each.

Validation: MVP correctness tests run on both arches (`@requires_xpu(arch=...)`);
CRI-only features (scaled/mx DPAS, 512 GRF, 256 B block I/O) are performance
work scheduled after BMG DPAS (Phase 3+). CRI hardware is not on this machine;
a CRI host (and oneAPI ≥ 2026.2 for SYCL-side enum use) is needed for those tests.

---

## 8. Changes Outside `tilelang/xpu` and `src/xpu`

| Area | File(s) | Change |
| --- | --- | --- |
| Registration | `tilelang/__init__.py:225-230` | `import tilelang.xpu` |
| Dependency pin | `pyproject.toml:30`, `requirements-dev.txt:3` | **none required** (P10). Optional later: `apache-tvm-ffi>=0.1.16` plus a nested-submodule bump in the TVM fork for `use_torch_stream()` XPU support |
| Build | `cmake/BackendOptions.cmake` (`TILELANG_BACKENDS`), top-level `CMakeLists.txt:409-414` | add `XPU`, `include(src/xpu/CMakeLists.txt)`; codegen always built, runtime gated on oneAPI (Metal pattern) |
| Native shared | `src/backend/common/target_utils.{h,cc}` | include `xpu/target_utils.h`; `TargetHasAsyncCopy` returns false for XPU |
| | `src/transform/lower_thread_allreduce.cc:856` | add `"xpu"` (and fix stale `"rocm"` vs `"hip"`) |
| | `src/transform/make_packed_api.cc:453`, `tvm_ffi_binder.cc:994` | host-mapped buffers: leave unsupported for XPU (clear error) |
| Device utils | `tilelang/utils/device.py` | `IS_XPU`, `Event`, `get_current_device`, `device_synchronize` |
| JIT adapters | `tilelang/jit/adapter/base.py:24,80,123`, `tvm_ffi.py:94` | `torch.xpu` device/stream functors, device switching |
| | `tilelang/jit/adapter/tvm_ffi.py` | caller-allocated outputs: evaluate dimensions that are expressions of symbolic ones (all backends without callee-allocated outputs) |
| | `tilelang/jit/kernel.py:582` | `get_kernel_source` for xpu |
| Profiler | `tilelang/profiler/__init__.py:29,310`, `bench.py:29,86` | accept `xpu`; `torch.xpu.Event` timing; no cupti/cudagraph |
| Autotuner | `tilelang/autotuner/tuner.py:500-600,767` | `torch.xpu.set_device`, multi-device |
| Carver | (removed upstream, #5303) | no longer applies: the legacy carver package is gone |
| Testing | `tilelang/testing/__init__.py` | `requires_xpu` Feature (torch-based check, like `requires_ascend`), `set_random_seed` |
| Utils | `tilelang/utils/tensor.py` | tensor supply on xpu device |
| Docs | `docs/get_started/targets.md`, `Installation.md` | XPU target + oneAPI prerequisites |

All of these are small device-type additions. None of them adds a target-kind
branch to the execution dispatch.

---

## 9. Phased Plan

```mermaid
gantt
    dateFormat  X
    axisFormat  %s
    title Indicative effort (engineer-weeks)
    section Phase 0 · Spike
    torch-xpu env, stream exchange, SYCL ABI via intel-sycl-rt :p0, 0, 2
    section Phase 1 · MVP (SIMT)
    target kind, detector, manifest, dialect, pipeline       :p1a, 2, 2
    CodeGenTileLangXPU + templates (common/reduce/atomic)    :p1b, 3, 3
    XPUModuleNode (L0 load) + DeviceAPI + tvm_ffi wiring     :p1c, 3, 3
    copy/fill/reduce/atomic/scan/FMA-gemm ops + tests        :p1d, 5, 3
    section Phase 2 · DPAS
    DPAS emitter, layouts, GemmDPAS, zebin + GRF retry       :p2, 8, 5
    section Phase 3 · Performance
    2D block IO, prefetch pipelining, swizzle, carver/autotune :p3, 13, 6
```

| Phase | Deliverable | Exit criteria |
| --- | --- | --- |
| **0. Spike** — **done** (Section 5.1) | ~~PyTorch XPU env~~, ~~DLPack device type and tvm-ffi stream exchange~~ (P8), ~~AOT free-function image loading~~ (P6/P7), ~~SYCL runtime ABI with torch's `intel-sycl-rt`~~ (P9). tvm-ffi versions: works with the current pins (P10), no bump needed. | go |
| **1. MVP** — **done on BMG** (9.1) | `tilelang.xpu` package, `xpu` target, SIMT codegen, icpx → SPIR-V build callback, `XPUModuleNode` (Level Zero load, interop launch) in a lazily loaded `libtilelang_xpu_rt.so`, `tvm_ffi` execution; ops: copy, fill, transpose, reduce, atomic, cumsum, FMA GEMM | elementwise, reduction, softmax, FMA GEMM examples pass on B60; source-only codegen tests pass without hardware |
| **2. DPAS** — **functionally done on BMG; performance target not met** (9.2) | `xpu.dpas` GEMM (fp16/bf16 → fp32, int8 → int32), native zebin via ocloc with spill-driven GRF retry, kernel cache/export | `examples/gemm` correct; GEMM ≥ ~50% of oneDNN on B60 |
| **3. Perf & breadth** — **in progress** (9.4) | 2D block loads/prefetch in pipelines, SLM swizzles, carver arch + autotuner, flash-attention example | flash-attention correct; GEMM within ~80–90% of oneDNN |
| **4. Hardware CI** — **later** | A self-hosted B60 runner with a CI step like Metal's (`pytest --numprocesses=8 ./python/xpu`, installing `requirements-test-xpu.txt`). Until then the hardware-free XPU tests run on the CUDA runners, because the XPU sources are always compiled. fp8 stays out of scope on BMG. | XPU tests run on BMG hardware in CI |

### 9.1 Phase 1 status (BMG, 2026-12-04)

Implemented in `tilelang/xpu/`, `src/xpu/`, `src/tl_templates/xpu/`, `tilelang/contrib/icpx.py`; tests in `testing/python/xpu/`.

Differences from the plan above:

- **Runtime split.** `XPUModuleNode` (serialization, `ffi.Module.load_from_bytes.xpu`, argument packing, `LaunchParamConfig`) and the `device_api.oneapi` stub live in libtilelang, which still does not link libsycl. Only the SYCL / Level Zero calls are in `libtilelang_xpu_rt.so`, behind a C ABI (`src/xpu/runtime/xpu_rt_api.h`). libtilelang `dlopen`s it on first launch. It is built with `icpx -static-intel` and its only oneAPI dependencies are `libsycl.so.9` (resolved to PyTorch's copy) and `libze_loader`. Cached kernels load without the runtime library; it is needed only to launch.
- **Device id.** The host stub's `__tvm_set_device(14, id)` records the device in the DeviceAPI. The launch then uses `TVMFFIEnvGetStream(kDLOneAPI, id)`.
- **Device-only SPIR-V has no SYCL device libraries.** C math (`expf`) and `float → sycl::ext::oneapi::bfloat16` leave unresolved `__devicelib_*` calls (shown by ocloc as "stack call"). Math intrinsics therefore lower to `tl::` wrappers over `sycl::` built-ins (`intrin_rule_xpu.cc`). bf16 is TileLang's own `bfloat16_t` using `__spirv_ConvertFToBF16INTEL` (`+SPV_INTEL_bfloat16_conversion`). Half is `_Float16`, and vectors use clang `ext_vector_type`.
- **Shared memory** is `group_local_memory_for_overwrite<tl::slm_word<ID>[n]>`, using a distinct `ID` per allocation. A `shared.dyn` buffer of symbolic size (one per kernel, which MergeSharedMemoryAllocations guarantees) is sized at launch instead: the kernel takes a trailing `work_group_memory<unsigned char[]>` argument, and the runtime sets it from TVM's dynamic shared memory size with a `sycl::local_accessor`. It learns whether a kernel has that argument from Level Zero's argument count (`zeKernelGetProperties`). Fixed-size buffers keep the in-kernel allocation. A kernel without XPU tensor arguments gets no torch.xpu stream from TVM-FFI, so it runs on a cached in-order queue that `libtilelang_xpu_rt` keeps per device (`tl_xpu_rt_default_queue`). A `T.alloc_global` workspace (`TVMBackendAllocWorkspace` in the host stub) is USM device memory of the device's default context, which is PyTorch's (`tl_xpu_rt_alloc_device`). The host frees it right after enqueueing the kernels that use it, so `tl_xpu_rt_free_device` first waits for the current queue, as `cudaFree` synchronizes.
- **int4 / uint4.** Global and shared buffers are packed two values per byte, the even element in the low nibble, as on CUDA; registers, local arrays and `T.alloc_var` keep one value per `signed char` / `unsigned char`, and an int4xN vector is a native `charN` / `ucharN` (`char32` for 128-bit vectors). So arithmetic, comparisons, broadcasts, ramps and casts from int4 take the ordinary 8-bit paths, and only the accesses of packed buffers differ (`CodeGenTileLangXPU::IsPackedInt4`, the `tl::int4_*` helpers in `tl_templates/xpu/common.h`). An aligned run of elements (a unit-stride ramp from a multiple of its lane count) is one load or store of whole bytes, `tl::int4_load_vec` / `tl::int4_store_vec`; anything else goes element by element. A cast to int4 wraps to 4 bits (`tl::int4_wrap`); a reinterpret packs or unpacks the nibbles. CUDA keeps int4 vectors packed in registers, and rejects a vector store that does not fill whole bytes. Here such a store goes element by element, and every single-element store (`tl::int4_store`) clears and sets its nibble with an atomic AND and an atomic OR on the 32-bit word holding it. A plain read-modify-write of the byte, which CUDA uses, loses stores on BMG when neighbouring threads write the two nibbles of one byte (`test_xpu_int4_copies` fails on every run with it).
- **fp8 / fp4.** `tl_templates/xpu/fp8.h` gives each format a one-byte struct holding its code, `fp8_e4_t` (float8_e4m3fn, and float8_e4m3, which CUDA's backend also treats as e4m3fn), `fp8_e5_t`, `fp8_e8_t` and `fp4_e2_t`, with `fp8_e4xN`-style aggregate vectors for 2 to 32 lanes. BMG has no fp8 conversion instructions, so conversions are software, with CUDA's results (cutlass `float_e4m3_t`, `float_e5m2_t`, `float_ue8m0_t`, `float_e2m1_t`): float to e4m3, e5m2 and e2m1 rounds to nearest even and saturates at the largest finite value, inf included; NaN becomes 0x7f for e4m3 and e5m2 and ±6 for e2m1, which has no NaN; float to e8m0 rounds up to a power of two, and NaN and inf become 0xff. Every code converts back to float exactly, and half and bfloat16 go through float, which is exact. float64 and 32- / 64-bit integers go through `tl::detail::float_round_to_odd` (`common.h`) instead of a rounded float: toward zero, with the last bit set when bits were dropped, so the conversion to bfloat16, fp8, fp4 or e8m0 rounds once, as CUDA's `__double2bfloat16` / `__nv_cvt_double2_to_fp8x2` / `__nv_cvt_double2_to_e8m0x2` do. Rounding twice gave 1.0 for 1.25 + 2^-40 in e2m1 (1.5 is right) and 2^1 for 2 (1 + 2^-40) in e8m0. The codegen leaves out its `(float)` for these sources so the constructors see them; `test_xpu_narrow_cast_rounds_once` checks midpoints, ties and random values against exact `Fraction` rounding (torch's own float64 casts round twice, so it is no reference). `test_xpu_fp8_conversions` checks every fp16 and bf16 value, wide-range random floats and the format boundaries against torch's casts after clamping to the format's range, which is that rounding; e8m0 and e2m1 are checked against Python ports of the cutlass rules. Arithmetic goes through float like bfloat16. e5m2's infinities and NaN literals are emitted as codes, because the constructor saturates. fp4 takes one byte per value in registers and local arrays and is packed two per byte in global and shared memory, moving through the int4 paths (`IsPackedInt4`, `tl::int4_*`) as its codes. Other rounding modes the backend does not implement raise a `ValueError`, with CUDA's "is not supported for a cast from" wording. Stochastic rounding from float32 to float16 and bfloat16 is `tl::cvt_f32_to_f16_rs` and `tl::cvt_f32_to_bf16_rs` in `common.h`, the rule of PTX `cvt.rs.satfinite`: the lane's random bits (13 for float16, 16 for bfloat16, in the layout of the PTX ISA's rbits figures) are added to the dropped mantissa bits and a carry rounds away from zero; overflow and infinities saturate, NaN becomes 0x7fff. The PTX ISA does not say how float16 subnormal results use the 13 bits; here they are added to the 13 highest dropped bits and the rest are truncated. `test_xpu_stochastic_round` checks a million random bit patterns, the lane pairing and the mean against a NumPy port of the rule; there is no Blackwell GPU to compare with. Stochastic rounding from float32 to e4m3, e5m2 and e2m1 is `tl::f32_to_{e4m3,e5m2,e2m1}_rs<kHigh>` in `fp8.h`, the rule of `cvt.rs.satfinite.{e4m3x4,e5m2x4,e2m1x4}.f32`. Sixteen random bits are added to the 16 highest dropped mantissa bits; destination subnormals take the bits below their last place. Inputs beyond the largest finite value saturate with their sign. NaN becomes 0x7f, or +6 for e2m1, whose NaN is positive MAX_NORM in the PTX ISA. The PTX ISA gives each lane pair of the four-lane instruction 16 bits of `rbits`. For fp8, a/b get bits 31-16 and e/f get bits 15-0. For fp4, a/b get bytes 31-24 and 15-8, and e/f get bytes 23-16 and 7-0. CUDA's codegen puts lane i of each four in f, e, b, a, so `kHigh` (the a/b bits) is lanes 2 and 3, and a scalar or two-lane cast takes the e/f bits. The ISA leaves open the order of the two fp4 bytes and how fp8 subnormals use the bits; here the first byte is the high one, and subnormals work as for float16. `test_xpu_stochastic_round_fp8_fp4` compares random bit patterns, values around each format's subnormals and largest value, the lane split of a shared word, and the mean with a NumPy reference built from the value grid. On CRI the conversions can move to its fp8 instructions (Triton's `has_f8_conversions`).
- **IEEE arithmetic with a rounding mode.** `T.ieee_add`, `ieee_sub`, `ieee_mul`, `ieee_fmaf`, `ieee_fdiv`, `ieee_frcp`, `ieee_fsqrt` and `ieee_frsqrt`, and `T.fma` and `T.fmul` (`ieee_fmaf` and `ieee_mul` rounding to nearest, as CUDA's `__fmaf_rn`), lower to `tl::ieee_<op><tl::Round::mode>` in `common.h`, with CUDA's dtype rules: all four modes for float32 and float64, `rn` only for float16 and bfloat16, no float64 `frsqrt`. The SYCL compiler has no rounding-mode arithmetic and builds with the fast floating-point model, which contracts, reassociates and does not round float64 division and square root correctly; and BMG flushes float32 subnormals, conversions included. So each helper computes in `#pragma clang fp reassociate(off) contract(off)` regions and corrects a candidate with exact error terms: float32 through double (TwoSum, FMA residuals, with subnormal inputs widened by their bits), float64 with TwoSum and FMA residuals, operands scaled away from the subnormal range, and quotients below 2^-1021.5 on the subnormal grid with integer arithmetic. half and bfloat16 go through the float32 helpers, the FMA with round-to-odd to avoid double rounding. Exact zero sums are -0 when rounding down, and overflow goes to the largest finite value where the mode rounds toward it. `test_xpu_ieee_math` checks every op and mode against exact rational arithmetic on random bit patterns, cancelling and subnormal-producing inputs, and `test_xpu_ieee_special_values` the special values. `T.fast_rcp` is `sycl::native::recip`, float32 only as on CUDA; `T.round(x, "ties-away-from-zero")` is `sycl::round`, through float for narrower types; and `T.pow` with a constant integer exponent is CUDA's `tl::pow_of_int` multiplication chain.
- **Random numbers.** `tl_templates/xpu/random.h` ports curand's Philox4x32-10 (`curandStatePhilox4_32_10_t`, the default of `T.rng_init`): the counter and key layout, `curand_init`'s subsequence and offset skip-ahead, the Box-Muller caches, and the vector forms (`curand4`, `curand_uniform4`, `curand_normal2/4`, the double pairs) that a vectorized loop's broadcast draw uses on CUDA, so the codegen picks the same ones. Integers and uniform floats match curand bit for bit; normals use SYCL's `sin` / `cos` / `sinpi` / `cospi` where curand uses `__sincosf` and `sincospi`, and agree to about 1e-6 (fp32) and 2e-15 (fp64) against a reference run of the same transform. There is no CUDA device here, so the check is against Random123's known-answer vector (seed 0 gives `0x6627e8d5 0xe169c58d 0xbc57ac4c 0x9b00dbd8`) and a Python port of the CuTeDSL backend's generator, which its tests match against CUDA. As on CUDA, each `T.rng_init` gets a state at kernel scope, so it outlives the blocks that passes split around barriers. MRG32k3a and XORWOW would need curand's precomputed skip-ahead tables and are rejected with a `ValueError`, as the CuTeDSL backend does.
- **No bool vectors.** Bool buffers are stored as int8, so a vectorized copy of a bool mask, or a comparison stored to one, converts to or from bool in every lane. VectorizeLoop would make those `boolx8` values, which SYCL cannot express: clang bool vectors are bit-packed, and vector comparisons give -1/0 integer vectors. `ScalarizeBoolVectorLoops` (`src/xpu/transform/scalarize_bool_vector_loops.cc`), run right before VectorizeLoop, unrolls such loops instead. Bool guards without a conversion, such as the bounds checks of a vectorized copy, still vectorize, and no example kernel changes.
- **Misaligned tensors are rejected at launch.** A vector access of n bytes is emitted as an n-byte vector load or store, which assumes the address is n-byte aligned. CUDA faults on a misaligned one (a view such as `x[1:]` of an fp16 tensor), but Intel GPUs read or write the aligned block below the address, so the result was silently wrong. The build records, per kernel, the widest vector access to each pointer argument (2D block I/O is not counted: it checks alignment at run time and falls back to scalar loads), the XPU module stores it, and the launch raises a `ValueError` naming the argument and the alignment it needs. On a B60, 4- and 8-byte offsets happened to give correct results with 16-byte vector loads, and 2-byte offsets did not. The check still asks for the full width, because anything less is undefined in SPIR-V. `test_xpu_misaligned_arguments_never_corrupt` runs copies, scans, atomics, row reductions and GEMMs (shared and global operands) in fp16, bf16 and fp32 with inputs or outputs offset by 0-16 bytes, and requires a correct result or that error. Without the check, 13 of its cases return wrong results.
- **GEMM** goes through `xpu.fma` (native `GemmImpl` + Python `GemmXPUFMA`, which reuses the target-neutral `GemmFMA`). With an fp16 or bf16 accumulator, `GemmXPUFMA.sum_dtype` sums each `T.gemm` call's K in fp32 and rounds to C once per call, as DPAS (and CUDA's MMA) round once per instruction and as Metal's global-operand path does; summing in the accumulator type rounds after every product (5× the mean error on a 768-deep product, and 8% of `test_gemm_f16f16f16_sr` / `_rs` outside 1e-2). CUDA's FMA fallback keeps summing in the accumulator type.

Measured on one B60: vector add 64M fp32 at 396 GB/s (torch: 398). Small-kernel launch takes 9.1 µs (torch: 7.9). The FMA GEMM runs 2048³ fp16 at 1.9 TFLOPS (torch XMX: 77.5), which is the gap Phase 2 has to close.

Not done yet: XPU support in the carver (profiler, `utils.device` and autotuner: 9.3), `T.use_swizzle` (since done, 9.4), the `LowerThreadAllreduce` warp-shuffle path (it falls back to shared memory), and the bf16 vector math fast path.

### 9.2 Phase 2 status (BMG, done 2026-12-05)

- **Instruction.** `tl::dpas_m8n16k16` (`src/tl_templates/xpu/dpas.h`) wraps `__spirv_SubgroupMatrixMultiplyAccumulateINTEL` for one 8x16x16 tile per sub-group (fp16/bf16 in, fp32 accumulate). Per lane `l`: `a[m] = A[m][l]`, `b[k] = B[k][l]`, `c[m] = C[m][l]`. The VNNI packing of B is `b[]` read as eight 32-bit words, so the emitter only fills arrays.
- **int8.** `tl::dpas_m8n16k32` takes int8 A and B with int32 accumulation and K = 32. Each lane holds two consecutive K values per A row (`a[2m + t] = A[m][2l + t]`) and 32 of B (`b[k] = B[k][l]`), and B's four-way VNNI packing is again `b[]` read as words.
- **int4.** `tl::dpas_m8n16k64` takes int4 A and B (SPIR-V flags `MatrixAPackedInt4` / `MatrixBPackedInt4`; IGC emits `dpas.8x8` with `:s4` operands) with int32 accumulation and K = 64, in int8's registers: each 16-bit A word holds four K of a row, each 32-bit B word eight K of a column, the even K in the low nibble. Those are the bytes of a packed int4 tile (a row of A, a row of Bᵀ), so the staging, the SLM layouts and their block reads are int8's with twice the K per tile, and global A and Bᵀ use int8's 2D block loads on a surface of bytes: half the width and pitch, columns addressed in bytes (`_col_bytes`), transposed loads taking eight K per word. `GemmGlobalOperands` takes int4 only as A or Bᵀ of a static 2D tensor. int4 B, whose VNNI words would hold nibbles of eight rows, and Aᵀ (two rows per lane) stay in shared memory and are read element by element. Register int4 holds one value per byte, so register operands stay on FMA. A microbenchmark of back-to-back DPAS reaches 393.1 TOPS int4 against 196.5 int8. A·Bᵀ, the usual int4 weight layout (warmed medians, one run): 128×128×128 / 128 threads gives 234.4, 320.8 and 365.2 TOPS at 2048³, 4096³ and 8192³ (256×128×128 / 256 and 128×256×128 / 256 are within 4%; BK 64 and 256 lose up to 43% at 8192). With SLM operands it reaches 196.5 at 4096³ (int8: 123.9 SLM, 182.0 global), and the FMA GEMM int4 used before 0.3. A·B and Aᵀ·Bᵀ run at 42.8-48.7 and 44.7-60.5 TOPS, bound by the element-wise operand; for Aᵀ·Bᵀ the default software pipelining of the global Bᵀ costs 26% (`tl.xpu_dpas_software_pipeline = False`: 60.5), but turning it off by default for such mixed GEMMs slowed int4 A·B by 12% and left int8 Aᵀ·Bᵀ unchanged, so the default stays.
- **tfloat32.** `tl::dpas_m8n16k8` takes `T.tfloat32` A and B, which the code stores as `float` (fp32 tensors), with fp32 accumulation and K = 8. DPAS keeps the top 19 bits of each input, truncating: a 384-deep product matches a truncated reference to 2e-5 and the fp32 product to 7e-2, as CUDA's tf32 MMA on unrounded inputs. Per lane `l`, A holds one K of every other row, `a[j] = A[2j + l / 8][l % 8]` for j = 0..3, and B is `b[k] = B[k][l]` with no VNNI packing. That A is what a 2D block load of 8-value rows gives each lane, and what a sub-group block read of a row-major 8×8 tile gives. So 32-bit block loads feed A and B, and transposed loads feed Bᵀ. For Aᵀ, a transposed load of 8 words from 8 rows of the K×M matrix is already that register: lane l < 8 gets K row l at the even M columns and lane l + 8 the same row at the odd ones (measured on BMG; `tl::block_load_2d_tf32_a_t`), so Aᵀ also reads straight from global memory. Kept in SLM (`tl.xpu_gemm_global_operands=False`), Aᵀ is stored K fastest like A and read with one message per tile. Plain `T.float32` GEMMs keep FMA, since tf32 would silently drop 13 mantissa bits. At 4096³ (warmed, median of seven rounds, one run): A·B 45.4 TFLOPS with 256×256×16 / 512 threads (45.0 at 256×128×16 / 256), against 49.1 peak in a back-to-back DPAS microbenchmark; A·Bᵀ 37.7, bound by transposed loads: an L1-resident transposed load of 8 words from 16 rows moves 76% of the bytes per second of a plain 16-word, 8-row load (6.9 vs 9.0 TB/s, measured on BMG), and only Bᵀ goes through them (Triton's tf32 `tl.dot` gets 22 TFLOPS on both layouts here; one transposed load of 32 rows in place of two of 16 changes nothing, nor does staging more Bᵀ tiles per group); Aᵀ·B 37.8 at 256×128×16 (24.5 at best when Aᵀ went through SLM); FMA on fp32 2.1, torch's fp32 matmul 11.6 (torch on XPU uses fp32 even with `allow_tf32` or `set_float32_matmul_precision("high")`). 16-deep K tiles beat 32-deep ones (45 vs 24 TFLOPS at 256×128): fp32 tiles are twice the bytes, and only the 16-deep ones fit the L1 budget for software pipelining. The budget rule chooses right for both: unpipelined, the 16-deep tiles drop to 27.9 TFLOPS, and forcing pipelining on the 32-deep ones gives 20.7 against 23.6.
- **fp8.** BMG's DPAS has no fp8 mode, so `float8_e4m3fn` / `float8_e4m3` / `float8_e5m2` GEMMs with an fp32 accumulator run on fp16 DPAS (`CanUseDpas` accepts them with K = 32; other accumulators and register operands keep FMA, and A and B must share the type, as `validate_gemm_ab_dtypes` requires on CUDA). The operands load and stage exactly as int8 does: A as 16-bit words of two K, B in four-way VNNI words, 32 K per step, from global memory or SLM. Each staged tile is then converted once into two fp16 DPAS operands (`tl::fp8_a_to_half` / `tl::fp8_b_to_half` in `dpas.h`): K is a sum, so the first `dpas_m8n16k16` takes the even K and the second the odd K, and a word's bytes 0 and 2 (`w << 8`) and 1 and 3 (`w`) each become an fp16 pair with the fp8 byte in the high half. That is the whole conversion for e5m2 (`w & 0xFF00FF00`), whose codes are the top bytes of fp16. e4m3 uses Triton's pair rebias on 32-bit words: exponent and mantissa shifted right one bit, NaN (exponent and mantissa all ones) given the fp16 exponent that keeps it NaN, the sign kept, then an fp16 multiply by 256 to fix the bias, exact for every code, subnormals included (`test_xpu_fp8_gemm_operand_values` reads all 256 codes back through A and B). 16-bit vector bit operations were scalarized by IGC into strided operations and moves, hence the 32-bit form. At 4096³ (warmed medians, one run; global operands / SLM): e5m2 77.5 / 47.2 TFLOPS at 256×256×32 / 512 threads and 85.2 / 35.1 at 128×128×64 / 128; e4m3 21.5 / 20.0 and 23.1 / 15.1; fp16 84.4 and 63.9, bf16 86.2 and 64.2 at the same tiles. Triton (tensor descriptors) gets fp16 90.6, bf16 91.8, e5m2 69.9, e4m3 14.2. e4m3 is bound by the conversion's ALU work: per DPAS a sub-group converts about 4 / warp_cols + 8 / warp_rows words, at least about 2.8, each several instructions; without the multiply (which is then wrong) it reached 35-40. The global-operand fp8 kernels spill 3-5 KB at 256 GRF and still beat SLM. Across shapes (square M = N = K; TileLang the best of 256×256×32 / 512, 256×128×32 / 256 and 128×128×64 / 128 threads (and, at 2048, of eight tiles down to 64×128 or 64×64), each with `T.use_swizzle(4)` in row and in column order, Triton the best of eight tile and stage choices with its grouped order, `GROUP_M = 4`; warmed medians, one run, TileLang / Triton TFLOPS): A·B at 2048 fp16 80.6 / 78.0, bf16 80.5 / 81.1, e4m3 24.3 / 11.4, e5m2 73.9 / 52.6; at 4096 fp16 89.2 / 90.6, bf16 90.9 / 91.5, e4m3 23.0 / 14.1, e5m2 84.9 / 70.2; at 8192 fp16 88.0 / 90.1, bf16 91.7 / 93.8, e4m3 23.7 / 13.4, e5m2 78.2 / 71.7. A·Bᵀ, the usual layout of fp8 weights, at 2048 fp16 78.6 / 76.6, bf16 79.5 / 76.9, e4m3 24.6 / 8.2, e5m2 73.5 / 27.6; at 4096 fp16 88.3 / 89.5, bf16 90.5 / 90.3, e4m3 23.0 / 8.9, e5m2 77.2 / 30.6; at 8192 fp16 85.8 / 89.0, bf16 89.6 / 92.5, e4m3 22.8 / 9.0, e5m2 78.9 / 31.0. The work-group order matters for fp16 and bf16 from 4096 up: without a swizzle TileLang's best is 4-6% lower at 4096 and up to 16% lower at 8192 A·Bᵀ (fp16 74.6, bf16 75.2), whose operands no longer stay in L2 under row-major order; fp8, bound by the conversion, gains nothing. So the XPU codegen now rasterizes such kernels itself (`WorkGroupOrderAnalyzer::DefaultSwizzlePanel` in `codegen_xpu.cc`, `tl.xpu_default_swizzle`): a kernel without `T.use_swizzle` that streams one global by blockIdx.x and another by blockIdx.y, with what it streams by blockIdx.x (B) over 16 MB and not fp8, gets `rasterization2DRow<4>`. The rule comes from a sweep of tiles 128×128 to 256×256 over seven shapes from 2048³ to 1024×16384×4096 and 16384×1024×4096 (no swizzle, row panels of 2 and 4, column panels of 4): with B over 16 MB, row panels of 4 gained everywhere, 4-15% at the 256-wide tiles and from 44-58 to 78-86 TFLOPS at 128×128; with B up to 16 MB (2048³, 8192×2048×4096, 16384×1024×4096) they were neutral or up to 5% slower. Panels of 2 lose at 128×128 and column panels at 256×128. int8 at 8192³ gains 5-60% (256×128: 117 to 180 TOPS); fp8 e5m2 moved -10% to +7% depending on the tile and e4m3 under 1%, so fp8 is excluded. A wider e5m2 sweep (B over 16 MB: 8192³, 2048×8192×8192 and 8192×16384×4096, A·B and A·Bᵀ; 15 tiles with BK 32 to 256; no swizzle, row panels of 2, 4 and 8, column panels of 2 and 4) found no rule by tile: row panels of 4 gain 2-8% on 128×128×64 / 256 threads in every case, but lose 1-11% on A·Bᵀ with 256-row tiles (256×256×64 / 512: 68.2 to 60.6) and on some 128-wide ones (128×128×64 / 128: 64.0 to 57.6). The fastest large e5m2 GEMM is 128×128×64 / 256 threads with `T.use_swizzle(4)`, 80-85 TFLOPS, against 80-81 for the best tile without a swizzle (256×256×32 / 512): up to 5% faster, and even at 8192×16384×4096 A·B. Deeper K tiles, which Intel's fp8 GEMMs use (Triton's `scaled_mm` 128-256, sycl-tla 64), are slower here: 128×128×128 64-78 and 128×128×256 66-74 TFLOPS. e4m3 is bound by its conversion (best 26.5-27.1 at 128×128×64 / 256) and moves under 2% with any order. None of Intel's fp8 GEMMs on BMG groups its work-groups either (Triton's `scaled_mm` benchmark, sycl-tla's BMG fp8 examples, sgl-kernel-xpu's W8A16 GEMM). No example kernel in the examples' tests meets the rule (their problems are small). Which panel helps depends on the tile: with 256×128 tiles at 8192, panel 8 in row order drops fp16 to 54. At 2048 the figures come from smaller tiles: 128×128×32 or ×64 with 256 threads and 64×128×32 with 128 for fp16 and bf16, 128×128×64 with 256 threads for e4m3 and 128×64×64 with 128 for e5m2 (the three tiles above reach only 70.7-72.3 for fp16 and bf16 and 60-66 for e5m2: 256×128 tiles make 128 work-groups, too few to fill BMG). Bᵀ in fp8 is a transposed load of 32-bit words holding four K each, the same as int8, so e5m2 A·Bᵀ stays within 8% of A·B and e4m3 matches it; Triton's fp8 Bᵀ falls to under half of its A·B. CRI has fp8 DPAS and conversion instructions, which would take the operands without the fp16 conversion: the hook is `CanUseDpas` (`src/xpu/op/gemm.cc`), which would give fp8 its own K = 32 instruction on CRI, and the emitter's `fp8` path (`dpas_macro_generator.py`), which would skip `fp8_to_half_*`. That is not done; CRI is not available to test.
- **fp4.** `float4_e2m1fn` GEMMs with an fp32 accumulator take the fp8 path (`CanUseDpas` treats e2m1 as fp8): 32 K per step, two `dpas_m8n16k16` per tile pair, the first on the even K and the second on the odd. Staged tiles stay packed: an A tile is 8 bytes per lane (row m's K 2l and 2l + 1 in byte m, a 2D block load of 16-byte rows from global memory, `slm_block_read` from SLM), a B tile 4 words per lane (column l's K 8u .. 8u + 7 in word u, `block_load_2d_transpose<4, 16>` for Bᵀ, `slm_lane_read` from SLM); a row-major B and Aᵀ are gathered nibble by nibble (`tl::small_float_code`). `tl::fp4_a_to_half` / `tl::fp4_b_to_half` convert a tile once: in each 16-bit half of a word, a nibble shifted to bits 12-15, an arithmetic shift right by 3 and a mask leave the sign at bit 15 and the exponent and mantissa at bits 9-11, an fp16 value 2^-14 times the e2m1 one (0.5 subnormal), and a multiply by 2^14 makes it exact (Intel Triton's fp4 decode does the same on fp32). Two such conversions give two nibbles of both halves, which a 16-bit shuffle pairs into VNNI words: A's rows 2r and 2r + 1 are bytes of one half, and B's VNNI word w of DPAS s holds nibbles 4 (w % 2) + s and that + 2 of word w / 2. The 16-bit shift beats the 32-bit form here (36.0 against 30.9 TFLOPS), unlike for e4m3; the first form, which aligned each nibble pair at bit 0 before converting, gave 24.5. Local fp4 vectors (the staging copies of a gathered operand) are loaded and stored element by element in `codegen_xpu.cc`, since `CodeGenC` would declare their index ramp as an `int32x32` vector, which SYCL lacks. `test_xpu_fp4_gemm` checks every layout from global memory and SLM exactly with all 16 codes. At 4096³ (warmed medians, one run, fp4 / e5m2 / e4m3 in the same run): A·Bᵀ 36.0 / 82.5 / 26.8 TFLOPS at 128×128×64 / 256 threads, 45.1 / 77.1 / 21.6 at 256×128×32 / 256 and 40.0 / 67.2 / 24.2 at 256×256×64 / 512; A·B 18.3 / 83.5 / 26.3, 15.4 / 72.6 / 21.6 and 21.4 / 59.3 / 23.5. With the conversion removed (wrong results) A·Bᵀ at 128×128×64 / 256 reached 74.7 and A·B 42.0: A·Bᵀ is bound by the conversion, A·B also by its nibble gather from SLM. The int4 path has the same gather for a row-major B.
- **Block-scaled GEMM.** `T.gemm_blockscaled` registers an XPU `GemmBlockScaledImpl` (`src/xpu/op/gemm_blockscaled.cc`) whose selector returns `xpu.dpas.blockscaled` or raises a `ValueError` naming what is unsupported; there is no FMA fallback, which would have to implement the scales too. It takes the fp8 / fp4 DPAS GEMMs above (`DpasRejection` must accept the dense GEMM), scales in shared or global memory as `uint32` (four e8m0 exponents, lowest byte first: CUDA's row-major `sf_layout`), `uint8` / `float8_e8m0fnu` (one exponent) or `float32` / `float16` / `bfloat16` values, and granularities that are multiples of the 32-K DPAS step, with `k_start` a provable multiple of their common block with K (the segment). Scale indexing is CUDA's: each region starts at the scale holding `k_start`, so block `(k_start % (g · P) + k) / g` of a region with P scales per element. e8m0 code 0 is 2^-127 and 0xFF NaN (`tl::e8m0_scale`). `GemmXPUDpasBlockScaled` (`gemm_dpas_blockscaled.py`) reuses `GemmXPUDpas.lower` through a `BlockScale` hook. With one DPAS step per segment (32 K per scale) each tile's two DPAS go into a fresh 8-float accumulator, which `tl::dpas_m8n16k32_converted_scaled` adds to C times the row and column scales; with longer segments the DPAS accumulate into a partial of the whole C, added with `tl::dpas_scale_accumulate` once per segment, which measured faster than scaling every step (e5m2 32.2 against 23.8 TFLOPS, fp4 21.4 against 15.7 at 128×128×128 tiles, 128 K per scale). The column scale is the lane's; the row scales are spread over the sub-group's lanes (rows l, l + 16, ... in lane l) and broadcast when applied: every lane holding all of them (64 floats at 64-row sub-group tiles) made the kernels spill, and the 128×128×64 e5m2 GEMM went from 19 to 41 TFLOPS when they were spread. `GemmGlobalOperands` rewrites block-scaled GEMMs like dense ones, so A and B are block loaded from global memory; scales stay where the kernel put them. At 4096³ (A·Bᵀ, 256 threads, 3 stages; warmed medians, one run; block-scaled with scales read from global memory / dense from global memory, same run): 128×128×64 with 32 K per `uint32` scale e5m2 46.9-48.5 / 82.5, e4m3 14.2-14.3 / 26.8, fp4 21.5-21.8 / 36.0; 128×128×128 with 128 K per `float32` scale e5m2 39.9 / 77.1, e4m3 14.3 / 17.6, fp4 23.7 / 34.9. Scales copied to shared memory each K tile cost two work-group barriers: e5m2 41.2 and 32.2 there. 256×128 tiles spill (e5m2 at 32 K per scale: 7.9 KB per thread, against 384 bytes for the dense GEMM; 16.1 TFLOPS): IGC keeps the broadcast row scales of a whole K step live, even with tile rows outermost. nvfp4 (fp4 A and B, `sf_*_granularity_k=16`) takes CUDA's ue4m3 scales — `uint32` words of four bytes or `uint8` bytes, bit 7 ignored and 0x7F NaN — or signed `float8_e4m3fn`, with `k_start` a multiple of 16. A 16-K block is half a DPAS step, so instead of scaling products, `BlockScale("operands")` multiplies the converted fp16 tiles before the DPAS (`tl::fp4_scale_a_half`, `tl::fp4_scale_b_half`, `tl::e4m3_scale_half`): exact, as |e2m1| ≤ 6 times an e4m3 scale has at most 5 significant bits and stays within fp16's range. A lane holds K 2l and 2l + 1 of each of its A tile's 8 rows, so lane l reads the scale of row l % 8 in block l / 8 and the helper broadcasts the 16 scales with uniform-lane broadcasts and a select by lane half (a lane-dependent shuffle measured 10.9 against 16.4 TFLOPS); B's lane holds its column's whole step, VNNI words 0-3 of each DPAS in the first block. `sf_layout="blockscaled_chunk_kmajor"` (CUTLASS's BlockScaledBasicChunk, K-major, as CUDA's SM120 GEMM takes it) is accepted for nvfp4 `uint32` scale tiles of 128 rows × 4 words with 128×128 GEMM tiles: row 32a + b of word w is flat word w · 128 + b · 4 + a of the region, read as rows of 4 words. At 4096³ (A·Bᵀ, 256 threads, scales from global memory, one run): 19.0 TFLOPS at 128×128×64 tiles and 20.7 at 256×128×32, against dense fp4 35.9 and 45.1; 128-K tiles drop to 8-11. On CRI the scaled DPAS (`__spirv_SubgroupScaledMatrixMultiplyAccumulateINTEL`, e8m0, 32 K per scale) would replace the conversion and the scaling; not done, as CRI is not available to test.
- **GEMM.** `src/xpu/op/gemm.cc` selects `xpu.dpas` for fp16/bf16 with an fp32 fragment C, int8 or int4 with int32, or tfloat32 with fp32, when M/N/K are multiples of 8/16/K-step. A and B may each be in shared memory or, untransposed, in registers (`ss`, `rs`, `sr`, `rr`); everything else stays on `xpu.fma`. A register A uses C's per-thread order, so with one sub-group per row (`FullRow`) a C fragment cast to fp16/bf16 feeds the next GEMM with no data movement (P·V in attention). The warp partition gives each sub-group whole 8x16 tiles. `tilelang/xpu/intrinsics/dpas_macro_generator.py` emits the loads and calls (all transposes), and `tilelang/xpu/op/gemm/gemm_dpas.py` is the `GemmBase` implementation.
- **Native binaries and register file.** With a known `arch`, the build callback turns the SPIR-V into a zebin with ocloc (`tilelang/contrib/ocloc.py`). If the default 128-register build spills at least 1024 bytes per thread (`spill_size` in `.ze_info`) and the work-group has at most 512 work-items, it rebuilds with `-cl-intel-256-GRF-per-thread`, as Triton does. Without `arch`, the SPIR-V is kept and JIT-compiled at load. ocloc adds about 0.3 s per kernel (0.9 s with the rebuild).
- **Compile time.** icpx is about 80% of a kernel's compile time, and parsing `<sycl/sycl.hpp>` is 95% of icpx: the code generation and SPIR-V translation after it take under 0.1 s. `tl_templates/xpu/common.h` therefore includes only the SYCL headers the generated code uses (`sycl/detail/core.hpp` plus atomics, built-ins, group algorithms, barriers, sub-group masks, free-function queries and group-local memory). On the 96 kernels the XPU tests compile, this gives byte-identical SPIR-V and cuts icpx from 1.64 s to 1.10 s per kernel (157 s to 106 s in total). A precompiled header of `sycl.hpp` would save more, but clang rejects it: the SYCL `<cstdlib>` wrapper adds device-only `std::abs` overloads beside libstdc++'s, and loading the PCH reports them as conflicting definitions.
- **Cache and export.** The disk cache stores the zebin; a second process loads it without running icpx or ocloc. `export_library` output reloads through `tvm.runtime.load_module`.
- **Lesson.** Loops that index per-thread arrays must be unrolled, or IGC places the arrays in private memory (reported as `private_size`, not `spill_size`). The GEMM K loop is unrolled whenever an operand is in registers.

Measured on one B60 at full clocks (the GPU needs about a second of load to reach them, so each run warms up first and reports the median of five rounds; an earlier cold measurement read torch at about half speed and overstated our share). fp16, 2048³: torch/oneDNN 78.8 TFLOPS; TileLang 23.5 (30%) with a 128x256x32 tile and 256 threads. 4096³: torch 93.9, TileLang 26.4 (28%) with 256x256x32 and 512 threads. int8, 2048³: torch `_int_mm` 128.4 TOPS; TileLang 26.2 (20%). 4096³: 172.1 vs 30.0 (17%). Before DPAS, the FMA GEMM ran at 1.9 TFLOPS. **The Phase 2 target (about 50% of oneDNN) is not met.** Every tile shape tops out at 23–26 TFLOPS, which points at the shared-memory operand path, not at tiling: each DPAS step re-reads its A and B tiles from SLM. Moving operand loads to 2D block loads from global memory (7.4) is the first Phase 3 item.

Left for Phase 3: 2D block loads and prefetch (step 1 done, 9.4), shared-memory layouts (done, 9.4), transposed register operands, and tile tuning.

### 9.3 Profiling and autotuning (2026-12-05)

`tilelang.utils.device` reports XPU (`IS_XPU`, `torch.xpu.Event`, synchronization), and its current device is `torch.device("xpu", i)`, so generated inputs land on the XPU. `Profiler.do_bench` accepts XPU devices with the `"event"`, `"xpugraph"` and `"wall"` backends. `"xpugraph"` captures the repeated calls in one `torch.xpu.XPUGraph` and times its replays, as `"cudagraph"` does with a CUDA graph; TileLang XPU kernels launch on the current queue, so the graph records them, but a kernel with a `T.alloc_global` workspace cannot be captured. `"cupti"` and `"cudagraph"` stay CUDA-only and raise a clear error. The autotuner binds its compile and benchmark worker threads to the caller's XPU device, as it does for CUDA. Multi-GPU benchmarking stays CUDA-only and falls back to one device. The carver's architecture model for XPU came with Phase 3's tile tuning (9.4); upstream has since removed the carver (#5303).

---

### 9.4 Phase 3 status (BMG, 2026-12-05)

**Step 1, global operands (done, opt-in).** `T.gemm` on BMG now accepts A and B as regions of global tensors, for example `T.gemm(A[by * BM : (by + 1) * BM, k * BK : (k + 1) * BK], B[...], C_local)` in place of `T.copy` into shared memory followed by `T.gemm`. The program's semantics are unchanged: only GEMMs written this way take the new path.

- **Loads.** An untransposed, row-major, statically shaped 2D operand is read with 2D block loads straight into DPAS registers (`src/tl_templates/xpu/block_io.h`). A uses `Subgroup2DBlockLoadINTEL` with up to 32 rows per load. B uses `…LoadTransformINTEL`, which returns VNNI form, with up to 64 bytes of row per load. The block-I/O limits are checked at compile time: width and pitch at least 64 B, pitch a multiple of 16 B, 8- or 16-bit elements. 64-byte base alignment is checked at run time, once per GEMM, and selects between two complete K loops: block loads, or per-element loads for a misaligned view, which stays correct (see *Alignment check per GEMM* below). Transposed operands use `…LoadTransposeINTEL`, described below.
- **Prefetch.** Each GEMM prefetches, with `Subgroup2DBlockPrefetchINTEL`, the A and B tiles that the enclosing loop's iteration `tl.xpu_prefetch_distance` ahead will read (default 1; 0 turns it off). Distance 1 beats 2–4. See *Prefetch targets and B staging, revisited* below. The prefetch has no alignment branch, which cost about 5% of fp16 throughput. `tl::block_prefetch_2d` instead rounds the base down to 64 B: at worst it prefetches up to one cache line off.
- **int8 staging is packed.** The per-step A and B arrays hold `int16` (two K values) and `int32` (four K values), which is the DPAS register form. With byte arrays, IGC places every byte in its own register slice and spent about 1,600 byte moves per K step converting the block loads to that layout and back. That held int8 at about 33 TOPS.

Measured at 4096³ on one B60, warmed, median of five rounds, against torch in the same run (fp16 `a @ b` 93.9 TFLOPS, int8 `torch._int_mm` 171.5 TOPS):

| GEMM | tile (BM x BN x BK, threads) | operands from SLM (Phase 2) | global operands, block loads + prefetch |
| --- | --- | --- | --- |
| fp16 → fp32 | 256x256x32, 512 | 24.4 TFLOPS (26%) | **77.3 TFLOPS (82%)** |
| fp16 → fp32 | 128x256x32, 256 | 24.4 (26%) | 75.1 (80%) |
| int8 → int32 | 128x256x64, 256 | 32.5 TOPS (19%) | **164.2 TOPS (96%)** |

**fp16 and bf16 by tile.** The table above covers fp16 and int8. The tables below compare bf16 with fp16 tile by tile, measured in a separate run, all with an fp32 accumulator. "Shared" is the default path, with operands staged through SLM. "Global" is the same kernel built with `tl.xpu_gemm_global_operands` (step 2 below). Percentages are of torch for the same dtype, run in the same warmed process. torch's bf16 GEMM is about 5% slower than its fp16 one. Our bf16 and fp16 kernels run at the same speed, since DPAS executes both at the same rate, so bf16 shows a higher share.

4096³ (torch: bf16 89.6, fp16 93.9 TFLOPS):

| Tile (threads) | bf16 shared | bf16 global | fp16 shared | fp16 global |
| --- | --- | --- | --- | --- |
| 128x256x32 (256) | 23.4 (26%) | 76.7 (86%) | 24.6 (26%) | 75.6 (81%) |
| 256x256x32 (512) | 25.6 (29%) | **78.4 (88%)** | 26.4 (28%) | 77.3 (82%) |
| 256x128x32 (256) | 24.7 (28%) | 73.6 (82%) | 25.8 (27%) | 72.0 (77%) |
| 128x128x32 (128) | 23.3 (26%) | 59.0 (66%) | 24.0 (26%) | 58.6 (62%) |

2048³ (torch: bf16 78.1, fp16 80.0 TFLOPS):

| Tile (threads) | bf16 shared | bf16 global | fp16 shared | fp16 global |
| --- | --- | --- | --- | --- |
| 128x256x32 (256) | 21.0 (27%) | 61.8 (79%) | 23.3 (29%) | 64.0 (80%) |
| 256x256x32 (512) | 21.7 (28%) | 62.5 (80%) | 22.3 (28%) | 63.0 (79%) |
| 256x128x32 (256) | 21.7 (28%) | 62.0 (79%) | 22.9 (29%) | 63.1 (79%) |
| 128x128x32 (128) | 22.0 (28%) | 62.9 (81%) | 23.5 (29%) | 52.0 (65%) |

The 128x128 tile is the weak spot: at 4096³ it reaches only 62–66% for both dtypes, and 65% for fp16 at 2048³. Tile tuning should address it.

For fp16, block loads alone reach 48 TFLOPS, and prefetch adds the rest. This meets the Phase 3 GEMM exit criterion (80–90% of oneDNN) on this path. A microbenchmark of back-to-back DPAS reaches 98.2 TFLOPS fp16 and 196.4 TOPS int8 on one B60.

**16-bit accumulators.** `xpu.dpas` also accepts an fp16 or bf16 C fragment with inputs of the same type (`fp16 += fp16 × fp16`, `bf16 += bf16 × bf16`), as Intel's Triton backend does (`FP16_FP16_FP16_FP16` and `BF16_BF16_BF16_BF16` in `third_party/intel/include/Analysis/DPAS.h`). Previously such kernels fell back to FMA. The kernel's declared accumulator type selects this; fp32 stays the norm. On the B60, a DPAS microbenchmark runs at the same 98.3 TFLOPS with any of the three accumulator types. In a GEMM (4096³, global operands, 256x256x32), the 16-bit accumulator is about 4% faster because C takes half the registers: fp16 80.0 vs 77.1 TFLOPS, bf16 81.7 vs 78.5. A bf16 accumulator travels as raw bits (`short8`) with flags `0x4 | 0x8`. Results move through `memcpy`, because icpx miscompiles element access of the `_Float16` vector the builtin returns (every element reads as element 0).

**Step 2, automatic rewrite (done, on by default since 2026-12-07).** Unless `tl.xpu_gemm_global_operands` is False, the XPU pass `GemmGlobalOperands` (`src/xpu/transform/gemm_global_operands.cc`) runs before `PipelinePlanning`. It turns `T.copy(global → shared)` followed by `T.gemm` on that shared buffer into `T.gemm` on the global region, and it deletes both the copy and the shared buffer. Unmodified GEMM kernels then reach the step 1 speeds: 4096³ fp16 goes from 24.4 to 75.4 TFLOPS with 128x256x32 and 256 threads, and from 26.4 to 77.2 with 256x256x32 and 512 threads. The pass rewrites an operand only when the result is guaranteed identical:

- the shared buffer has no use besides that copy and the GEMM reads that follow it in the same statement sequence, either directly or nested in a later statement such as a loop (attention copies its Q tile once, before the loop over K/V tiles);
- nothing in between touches the source tensor, except copies that read it; for a GEMM nested in a later statement, that whole statement must not touch it either, since a later iteration could write it before the next read;
- the tile is provably in bounds, except along its rows and columns. `T.copy` reads an element outside the tensor as zero, and so do 2D block loads. The pass marks such a GEMM (`xpu_unbounded_rows_a`/`_b`, `xpu_unbounded_cols_a`/`_b`), and its per-element fallback then reads those elements as zero too. This covers varlen attention's last tile of a sequence and a GEMM's partial last row or column tile. A copy with another out-of-bounds value (`T.annotate_safe_value`) must stay in bounds;
- the GEMM selects DPAS, and a transposed operand can use transposed block loads (below);
- the tensor qualifies for 2D block loads: row-major and contiguous, with sizes block loads can address. Sizes that are symbolic are checked as the kernel runs (*Symbolic shapes* below). The copy spans the last dimension (the tile's columns) and at most one other (its rows). Every other dimension, such as batch or head, has extent 1, and its index moves the base pointer. The block load's pitch is the row dimension's stride, so in a `[batch, seq, heads, dim]` tensor a tile `Q[b, s0 : s0 + BM, h, :]` reads rows `heads × dim` elements apart.

Each operand is decided separately. For example, an int8 Aᵀ keeps its shared buffer while B is rewritten.

**Symbolic shapes (2026-12-10).** A tensor of symbolic shape, such as `examples/dynamic_shape`'s `T.dynamic("m")` GEMM, used to keep its shared buffers: the copy into them was per element and guarded, and fp16 at 4096³ ran at 2.7 TFLOPS against 92 static. The pass now rewrites such operands too. The emitter builds the block-load surface from the symbolic sizes. Where a size is symbolic, it checks the surface as the kernel runs, with `tl::block_io_ok(base, width, height, pitch)` (`block_io.h`): the 64-byte base alignment, rows of at least 64 bytes and a multiple of 16, a pitch that is a multiple of 16, sizes under 2²⁴. A failing check takes the per-element fallback, which guards rows and columns. Prefetches of such a surface use `tl::block_prefetch_2d_sized`, which replaces sizes block I/O cannot address with the first 64 bytes of the tensor, so they stay outside the check's branch as static ones do. `UnswitchBlockIOAlignment` moves the check of a single GEMM of symbolic size to the top of the kernel. It leaves a static single GEMM's check in its loop, where it measured faster. With the check in the K loop, the dynamic GEMM reached 59-61 TFLOPS at 4096³; with it at the top, 84-88. The default swizzle (below) needs B's size: when that is symbolic, the kernel compares it with 16 MB as it starts. B's size is taken from its buffer, or, when only block loads and guarded loads read B and no buffer remains, from their surface (height × pitch). Warmed medians on a B60, fp16 / bf16 TFLOPS, 128×128×32 tiles, 128 threads, three stages:

| M = N = K | static | static, no swizzle | symbolic, before | symbolic |
| --- | --- | --- | --- | --- |
| 4096 | 92.0 / 92.0 | 89.9 / 90.0 | 2.7 / 2.7 | 85.7 / 85.7 |
| 8192 | 82.4 / 84.6 | 38.6 / 39.8 | 2.7 / 2.7 | 64.4 / 60.3 |

At 8192 the gap to static varies with which sizes are symbolic, and does not follow the generated code: edits that brought the source closer to the static kernel (constant loop bound, no fallback) made it slower. Static GEMMs with a partial last column tile (N or K not a multiple of the tile) now take the global path as well: 4096×4000×4000 fp16 65.8 TFLOPS (29.1 through shared memory), 4000×4040×4096 60.9 (21.9), bf16 66.2 and 61.1.

*Out-of-line fallback loads.* When `UnswitchBlockIOAlignment` leaves a single GEMM's check inside its loop, it makes that fallback's guarded loads out-of-line calls (`tl::load_guarded_cold`, `tl::load_guarded_2d_cold`). The fallback never runs on an aligned tensor, but inlined, its guards slow the block-load branch: 8000×8064×8064 fp16 ran at 48 TFLOPS against 84 for 8064³, and at 84 with the calls. Attention keeps inline loads: in varlen forward (two GEMMs) the calls cost up to 14% (bf16 MHA 47.6 vs 40.7 TFLOPS).

*Odd widths (2026-12-10).* What slows a GEMM whose N is not a multiple of 128 is B's row pitch, not its partial tiles. At M = K = 8064 with 128x128 tiles (fp16 / bf16 TFLOPS): N = 8000 runs at 30.5 / 30.3 against 84.2 / 86.5 at N = 8064. A B 8000 columns wide stays at 30 when the grid covers only its 62 full tile columns, while a B 8064 wide with an 8000-wide C runs at 82. N = 8000 and 8064 have the same 63-column grid and work-group order. A pitch alone on A (K = 8000) costs nothing. The generated code is the same apart from the pitch. Ruled out: the fallback, the C store guard, the work-group's absolute address (B shifted by 256 B to 8 KB: 30-31), and a compile-time pitch (a `T.dynamic` kernel: 32.8). B's prefetch is part of the cost: without it the kernel runs at 50.2, but good pitches then lose a third (4096^3: 92.4 -> 61.8). Reading B once (M = 128) reaches 289 GB/s at pitches 15872 and 16000 against 406 at 16128. Over the N sweep 7680-8192, only multiples of 128 run fast (82-84), and 7936 gives 51. So the memory system serves some row strides more slowly, and a 128x128 tile, which reads B M/128 times, is bound by it.

Larger tiles help most shapes. 256x256 tiles with 512 threads (the tile oneDNN's chosen kernel uses: unroll 64x32, `wg 4x8`) run at 81.6 / 84.5 at N = 8000 (oneDNN 86.6 / 78.8), 82.3 / 82.3 at 4096 x 6000 x 6000 and 85.5 / 85.6 at 4096 x 4000 x 4096. They do not fix 4096 x 6144 x 6000: 44-46 TFLOPS. That shape is slow only for this pair of pitches, A at 12000 B and B at 12288 B: with K = 4096 the same B runs at 83. Padding B's rows by 64 columns (pitch 12416) runs it at 84.5 / 85.9, and so does a padded view, `T.StridedTensor((K, N), (N + 64, 1))` (84.4 / 86.0): block-IO surfaces take the row dimension's stride as their pitch, so any row-major tensor whose last dimension is contiguous qualifies, with a symbolic stride checked as the kernel runs (before 2026-12-10 explicit strides had to be the compact ones, and a padded view went through shared memory at 28 / 16.5). Shifting B's base address by 256 B to 8 KB changes nothing, so the row stride matters, not where the rows fall.

The prefetches decide the rest, and their best distance depends on the shape (`tl.xpu_prefetch_distance_a` / `_b`, fp16 TFLOPS):

| Shape, tile | A 1, B 1 (default) | B 0 | B 3 |
| --- | --- | --- | --- |
| 4096 x 6144 x 6000, 256x256 | 44.1 | 47.7 | 80.8 |
| 4096 x 6144 x 6000, 128x128 | 22.4 | 43.3 | 28.3 |
| 8064 x 8000 x 8064, 128x128 | 30.8 | 50.3 | 32.5 |
| 8064 x 8000 x 8064, 256x256 | 81.0 | 45.4 | 79.7 |
| 8064^3, 128x128 | 81.2 | 54.2 | 76.2 |
| 4096^3, 256x256 | 91.5 | 60.6 | 90.9 |

bf16 matches within 3%. Over N = 5888-8256 at M = K = 4096 with 256x256 tiles, B 3 never helps and costs up to 11% (N = 5952: 77.6 -> 69.1). No fixed distance is right for every shape, so the default stays 1 and the per-operand distances are left to autotuning.

Ruled out besides: the VNNI loads (plain loads give the same values, but at half the speed even at good pitches); work-group orders (row and column panels from 1 to 32, and a generalized Hilbert curve computed in the kernel, which helps 8064 x 8000 at 128x128, 30 -> 42, but loses on the slow shape, 44 -> 40, and up to 7% on good ones; on that shape row-major order beats the default panels, 67 against 44); BK = 64; and writing C in fp16 (44.6 -> 57.8 on the slow shape, no change elsewhere). Persistent work-groups, which oneDNN's kernel uses, do not help either (8192^3 fp16, 128x128, unless noted). P work-groups looping over tiles pid, pid + P, ... keep their 2D block loads, but run at 33.6 with one tile each, 22.6 with two and 10.1 with 102. A normal launch hands each freed slot the next tile, so the tiles in flight stay one contiguous window that shares A and B in cache; fixed strides let the work-groups drift apart. Taking tiles from an atomic counter (patched source, the index sent to the work-group with `group_broadcast`) restores the window: 4096^3 runs at 73-74, against 77.3 for a normal row-major launch and 92.6 with row panels. On 4096 x 6144 x 6000 with 256x256 tiles it runs at 18.6 against 66.5. A tile index held in a variable still sends the GEMM through shared memory, since a block load's coordinates must be the same on every lane. Allowing that would need a uniformity analysis, which these numbers do not justify.

Source-patching experiments need `TILELANG_DISABLE_CACHE=1`: every variant has the same TIR, so the kernel cache returns the first binary.

Because the rewrite removes `T.alloc_shared` buffers, it was opt-in at first. It is on by default since 2026-12-07 (*Global operands by default* below); setting the flag to False keeps every shared buffer.

**Transposed operands (done).** `Subgroup2DBlockLoadTransposeINTEL` reads 32-bit elements only. With block height 16, lane l receives row y + l of the block (`dst[j] = M[y + l][x + j]`, x in words; probed on the B60). With height 32 the rows of two lanes interleave, so the emitter uses 16. Read as words, a row-major operand stored transposed lands directly in the DPAS layout, with no shuffle:

- **Bᵀ** (N×K): each word holds the VNNI pair or quad of one column. One load of 8 words × 16 rows gives each lane its column's K values for one DPAS step, for 16-bit and int8 alike.
- **Aᵀ** (K×M, 16-bit): each lane receives the M values of its K row. One load of 8 words × 16 rows fills two A tiles.
- **int8 Aᵀ** would need bytes from two K rows per word. It keeps per-element loads, and the pass leaves its shared buffer in place.

A transposed region must start on a 32-bit word along its contiguous dimension. The emitter and the pass both prove this at compile time. Prefetch covers transposed operands too.

At 4096³ with a 256x256 tile and 512 threads, against torch on the same layout:

| Layout | shared (default) | global operands | torch |
| --- | --- | --- | --- |
| fp16 Aᵀ·B | 29.5 | 62.4 (67%) | 92.5 |
| fp16 A·Bᵀ | 18.2 | 78.7 (84%) | 93.5 |
| fp16 Aᵀ·Bᵀ | 28.2 | 55.2 (65%) | 84.9 |
| bf16 A·Bᵀ | 17.4 | 79.7 (85%) | 94.1 |
| int8 A·Bᵀ (TOPS) | 43.3 | 166.7 (101%) | 165.4 |

These numbers include the B staging groups described under flash attention below, which took fp16 A·Bᵀ from 71.7 to 78.7 TFLOPS. The other layouts did not change.

**Alignment check per GEMM.** The emitter used to guard each block load with its own `tl::block_io_aligned` branch, with a per-element fallback. The disassembly showed every load group in its own basic block, followed by a wait for that load before its DPAS, so IGC could not overlap one group's load with another group's DPAS. The lowering now checks all block-loaded bases once and runs one of two whole K loops. At 4096³, 256x256 tile, 512 threads, global operands, same run:

| GEMM | check per load | check per GEMM | torch |
| --- | --- | --- | --- |
| fp16 A·B | 77.3 | **84.2 (90%)** | 93.8 |
| fp16 Aᵀ·B | 62.4 | 76.9 (83%) | 92.3 |
| fp16 A·Bᵀ | 78.7 | 83.3 (89%) | 93.5 |
| fp16 Aᵀ·Bᵀ | 55.2 | 65.5 (77%) | 85.6 |
| bf16 A·B | 78.6 | **85.6 (96%)** | 89.4 |
| bf16 A·Bᵀ | 79.7 | 85.0 (91%) | 93.8 |
| int8 A·B (TOPS) | 160.3 | 158.4 (93%) | 169.7 |
| int8 A·Bᵀ (TOPS) | 168.4 | 163.8 (97%) | 169.7 |

int8 loses 1–3% (repeated A/B runs), and every fp16/bf16 layout gains 6–23%.

**Prefetch targets and B staging, revisited.** Two earlier choices were tuned while the per-load branches were still in place, and both were re-measured without them:

- **Prefetch target and split.** The prefetch used to move one K step past the GEMM's own region, which assumes a loop over K. In attention that address lies past the end of the row, so K and V were never prefetched. The lowering now takes the variable of the nearest enclosing serial loop (LowerTileOp passes it to tile ops as `mbar_phase_expr`) and prefetches the operand region at `loop_var + distance`. A tiled GEMM gets its next K tile, attention gets its next K and V tiles, and an operand that does not depend on the loop (attention's Q) is not prefetched. The sub-groups that share an operand tile each prefetch a slice of its rows. Under `FullRow`, every sub-group shares B, and all of them prefetching the whole tile made attention 15% slower.
- **B staging.** With 16-bit VNNI loads, staging every B tile of the K step before the DPAS is best again (attention P·V: 30 against 23 TFLOPS per load group; GEMMs do not care), as long as the slab and the accumulator fit in 128 of the 256 registers. Beyond that (16 rows per sub-group in attention: a 64-register V slab beside a 128-register accumulator), one load per group. With 8-bit VNNI loads, one tile per group, which also makes each load one tile wide, is best (int8 A·B 167 against 159 TOPS). Transposed loads keep the rule of one load per group, widened until it feeds two DPAS: with 8 rows per sub-group, staging every K tile first drops attention from 26.7 to 17.6 TFLOPS.

Together, at 4096³ (256x256 tile, 512 threads, same run):

| GEMM | before | now | torch |
| --- | --- | --- | --- |
| fp16 A·B | 84.2 | 85.1 (91%) | 93.9 |
| fp16 Aᵀ·B | 76.9 | 83.9 (91%) | 92.4 |
| fp16 A·Bᵀ | 83.3 | 84.7 (91%) | 93.5 |
| fp16 Aᵀ·Bᵀ | 65.5 | 76.7 (90%) | 85.1 |
| bf16 A·B | 85.6 | 86.4 (96%) | 89.6 |
| bf16 Aᵀ·Bᵀ | 65.1 | 76.6 (89%) | 86.5 |
| int8 A·B (TOPS) | 158.4 | 173.6 (101%) | 171.8 |
| int8 A·Bᵀ (TOPS) | 163.8 | 171.4 (104%) | 164.1 |

Transposed A trails plain A (62 vs 77 TFLOPS), because each transposed load reads 16 rows × 32 B, half of what a plain A load reads. That is a candidate for tile tuning.

**Epilogue (C → global), measured; no block store.** Each lane of the DPAS accumulator owns one column of an 8x16 tile, so `T.copy(C_local, C)` writes 16 lanes × the element size per row. For fp32 that is a full 64 B line, and the write runs at memory bandwidth (about 485 GB/s). For fp16/bf16 output it is 32 B, half a line, and runs at half bandwidth. With K = 128 at 4096², the fp16 epilogue takes 151 µs of a 223 µs kernel, against torch's 104 µs for the whole GEMM. A microbenchmark of writing a 4096² fp16 matrix from the DPAS layout on the B60 compared the options:

| Store strategy | GB/s |
| --- | --- |
| per-element stores (today) | 206 |
| 2D block store, 16 wide × 8 rows (matches the DPAS tile) | 218 |
| 2D block store, 32 wide (full lines) after sub-group shuffles | 104 |
| stage the tile in SLM, then contiguous 16 B stores | **436** |
| reference: plain contiguous fp16 writes | 465 |

A 32-wide 16-bit block store gives lane l columns 2l and 2l+1 (probed), not the two DPAS tiles' columns l and l + 16, so full lines need data to move across lanes. Shuffles cost more than they save. The fix is SLM staging, which kernels can already express as `T.copy(C_local, C_shared)` followed by `T.copy(C_shared, C[...])`. In the K = 128 GEMM this cuts the fp16 epilogue from 151 to 99 µs. It needs BM × BN × 2 bytes of SLM, which is 128 KB, all of BMG's, for a 256x256 tile. This measures the epilogue alone, with shared operands. Once the operands come from global memory, the staging buffer costs the main loop more than it saves: see "Output stores without SLM" below. The XPU codegen now rejects kernels whose shared memory exceeds the target's `max_shared_memory_per_block` with a clear error. Previously, the driver only reported a module build failure at load time.

**Flash attention (in progress).** The kernel from `examples/flash_attention/example_mha_fwd_bhsd.py`, compiled for XPU without changes, gives correct results on the B60. Measured at B = 1, H = 32, S = 4096, D = 128, fp16, non-causal, against `torch.nn.functional.scaled_dot_product_attention` (52.7 TFLOPS), best tile shown:

| Version | TFLOPS | % of SDPA |
| --- | --- | --- |
| default (operands through SLM) | 11.6 | 22% |
| `tl.xpu_gemm_global_operands`, pass handles 4D tensors and the hoisted Q copy | 16.6 | 32% |
| plus B staged in load-sized groups | 22.9 | 43% |
| plus one alignment check per GEMM | 24.5 | 47% |
| plus B staging re-tuned | 30.3 | 57% |
| plus prefetch of the next K/V tiles, split across sub-groups | 33.2 | 63% |
| plus one alignment check per kernel (below) | 38.6 | 73% |
| plus row statistics kept uniform (below) | 41.3 | 78% |
| same, 16 rows per sub-group (256x32, 256 threads) | **42.5** | **80%** |

*Alignment check per kernel.* The per-GEMM alignment branch keeps a per-element fallback loop next to each block-load loop. IGC allocates registers for both, so even though the fallback never runs it costs the hot loop: removing the fallbacks by hand took the 8-row attention kernel from 5.9 KB of spill to none. Two changes address it:
- **Smaller fallback.** The fallback stages one B tile at a time, which alone removes the spill (34.8 TFLOPS).
- **Kernel versioning.** The XPU pass `UnswitchBlockIOAlignment` (`src/xpu/transform/unswitch_block_io_alignment.cc`) runs after barrier insertion. When the kernel has two or more checked GEMMs, and every checked pointer is built from kernel parameters and work-group indices, it moves all the checks to the top of the kernel body and keeps two copies of the body: one where every check is true, one where every check is false (`ConvertSSA` then renames the second copy's locals). The condition is uniform over the work-group, so each copy's barriers stay uniform. Tilelang's own `LoopUnswitching` does not apply, since it skips loops with calls outside the condition. Attention reaches 37.7 TFLOPS, the same as with no fallback at all. With a single GEMM, versioning measured 3–8% slower (int8 A·B, fp16 Aᵀ·Bᵀ at 4096³), so those kernels keep their per-GEMM check.

Rounding a misaligned base down to 64 bytes and widening the surface to match, as Intel's Triton backend does for some loads, would avoid the fallback entirely. That does not work here: the surface width must not exceed the pitch, and our rows are contiguous (width = pitch). Triton applies it only where the pitch has headroom.

The best tile is block_M = 128, block_N = 64, 256 threads, with 8 rows per sub-group (`FullRow`).

*B staging groups.* The emitter used to stage all of a K step's B tiles before any DPAS. B was then loaded and consumed one block load at a time, widened until a group feeds at least two DPAS (attention Q·Kᵀ: 19.2 TFLOPS with one tile per group, 22.9 with two). That measurement was taken with the per-load alignment branches; the rule now in place is described under *Prefetch targets and B staging, revisited* above.

*Where the time goes* (measured at 22.9 TFLOPS, before the alignment change):
- **The GEMMs, not the softmax.** With the softmax removed the kernel reaches 25.3 TFLOPS, so the softmax is about 10% of the time. Timed alone, Q·Kᵀ runs at 17.6 TFLOPS and P·V at 29.8.
- **Row statistics.** Each `[block_M]` fragment (row max, sum, scale and so on) holds every row of the sub-group in every lane, so 16 rows per sub-group cost 16 registers per array. sycl-tla's BMG configuration for D = 128 uses 16 sub-groups of 16 rows (Q tile 256, K/V tile 32). Here that shape spills about 5 KB per thread even with the 256-register file. Without the softmax it does not spill, but it is only 12% faster (28.4 TFLOPS), so a compact layout for row statistics (one row per lane) is worth at most that.
- **Prefetch.** At the time, the prefetch missed K and V entirely (now fixed, above).
- **Q in registers.** Loading the Q tile into registers once, as sycl-tla does, made no difference with the per-load branches, and costs 30% without them (hand-edited source, 30.3 → 21.4 TFLOPS), most likely from register pressure.
- **Sub-group shape** (re-measured after the alignment change). With 8 rows per sub-group, all 16 sub-groups read the whole K tile, and Q·Kᵀ alone runs at 17.0 TFLOPS; with 16 rows per sub-group (128 threads) it runs at 35.5. The full kernel at 16 rows still spills (5–11 KB per thread with the changes above) and runs at 15–18 TFLOPS. Half of the spill goes away without the `acc_o *= scores_scale` rescale, where the replicated `scores_scale` array is live beside the 128-register accumulator. Since fixed (*Row statistics*, below).

**The other forward attention examples.** `example_mha_fwd_bhsd`, `example_mha_fwd_bshd`, `example_gqa_fwd_bshd` (4 query heads per KV head), `example_mha_fwd_varlen` and `example_gqa_fwd_varlen` all compile unchanged for XPU with `tl.xpu_gemm_global_operands`. They match the reference (SDPA; for varlen, the PyTorch reference in `varlen_utils.py`) in fp16 and bf16 (the dtype swapped in a scratch copy), causal and not. The first run found two problems:
- **Strided rows.** bshd and GQA ran at 8–24% of SDPA: their tiles have strided rows, so the pass declined them. With the row dimension generalized (above), they reach the bhsd speed.
- **bf16 conversion.** bf16 ran 13% behind fp16. The codegen converted the float scores to bf16 one element at a time, while fp16 used one `__builtin_convertvector`. float↔bf16 vectors of 2, 4, 8 or 16 lanes now use the vector forms of the SPV_INTEL_bfloat16_conversion instructions (`tl::bf16_from_float`, `tl::float_from_bf16` in `common.h`). They round the same way, bit for bit against torch, ties included. bf16 attention now runs at the fp16 speed.

Measured at B = 1, H = 32, S = 4096, D = 128, against SDPA in the same run, block_M = 128, block_N = 64, 256 threads:

| Kernel | fp16 | fp16 causal | bf16 | bf16 causal |
| --- | --- | --- | --- | --- |
| mha bhsd (bf16 was 33.5 / 29.9) | 38.8 (73%) | 33.5 (76%) | 38.6 (69%) | 33.7 (74%) |
| mha bshd (was 11.3 / 10.6 / 10.7 / 10.0) | 39.3 (74%) | 32.4 (74%) | 38.9 (69%) | 32.8 (72%) |
| gqa bshd (was 11.5 / 10.6 / 10.9 / 10.1) | 36.5 (68%) | 31.8 (72%) | 36.6 (65%) | 31.8 (70%) |

SDPA runs at 53 / 44 TFLOPS for fp16 and 56 / 45 for bf16 (non-causal / causal). Causal with block_M = 64 and 128 threads still reaches only 46–59%.

*Varlen.* The varlen kernels first kept their shared operands, at 4.8 TFLOPS. Their tile offsets come from `cu_seqlens`, and a sequence's last tile runs past the end of the tensor, so the pass could not prove the tiles in bounds. Three changes bring them close to the fixed-length kernels:
- **Rows outside the tensor.** The pass now accepts tiles that may run past the tensor's rows (above), which gives 25 TFLOPS. The unswitch pass also treats `head_idx = by`-style bindings of uniform values as uniform, so these kernels get one alignment check.
- **Short circuits.** The per-element mask `row >= q_len || col >= kv_len` compiled to a branch for the second compare, which IGC does not turn back into predication. With the mask replaced by a clear, the kernel runs at 38.7 TFLOPS. Each half alone costs nothing, so the branch is what costs. The XPU codegen now evaluates both sides of a scalar `&&`/`||` (`&`, `|`) when both are cheap and cannot fault: variables, constants, arithmetic, comparisons and bitwise built-ins, and division only by a nonzero constant. A side containing a load keeps the short circuit. This brings MHA to 34.4 TFLOPS.
- **The fallback's guard.** A per-element conditional load spilled 14 KB in the never-taken fallback copy, and the spill slowed GQA's hot path (25.8 against 32.2 TFLOPS with the fallback deleted). `tl::load_guarded` (`block_io.h`) instead always loads from the row clamped into the tensor, then selects zero. Its addressing is 32-bit from the block-load base, which keeps the index legalizer from widening addresses that use the unbounded `cu_seqlens` offset to 64 bits. The spill is gone. Only marked operands get the guard: unconditional guards cost fp16 and bf16 A·B 5%.

Four sequences of 2048 (B = 4, H = 32, D = 128, fp16, block_M = 128, block_N = 64, 256 threads), against SDPA on the same batch:

| Kernel | non-causal | causal |
| --- | --- | --- |
| mha varlen, shared operands | 4.8 (9%) | 4.9 (12%) |
| mha varlen | 35.7 (69%) | 30.9 (77%) |
| gqa varlen | 34.2 (65%) | 29.4 (73%) |

**Backward attention (surveyed, not tuned).** `example_mha_bwd_bhsd`, `example_mha_bwd_bshd` and `example_gqa_bwd` (4 query heads per KV head) run unchanged on XPU: the forward kernel, the Delta preprocess, the main backward kernel with its fp32 `T.atomic_add` into dQ (the example's dQ layout annotation is self-consistent, so it works on any target), and the dQ postprocess. dQ, dK and dV match float32 SDPA gradients to within 7e-4 relative, causal and not, with and without global operands. Throughput is far behind. At B = 1, H = 32, S = 4096, D = 128, fp16, main backward kernel only, against SDPA's backward (17.8 ms non-causal, 19.3 ms causal):

| Backward kernel | non-causal | causal |
| --- | --- | --- |
| example config (64x32, 128 threads), operands through SLM | 446 ms | |
| same, `tl.xpu_gemm_global_operands` | 77.9 ms (23%) | 36.6 ms (53%) |
| 128x32, 256 threads, global operands | 61.2 ms (29%) | 35.1 ms (55%) |

- **Operands through SLM** run at 1.5 TFLOPS. The kernel spills 6 KB per thread, and every operand load is per element. Global operands remove the spill except for 1.5 KB, and make every operand a 2D block load except `dsT_shared`. That is the transposed A of the dQ GEMM, which is produced in registers and must cross sub-groups.
- **dQ** costs about 30% (77.9 → 52.6 ms without it). The atomics are about 5% of that. Loading `dsT_shared` as 16-byte vectors instead of elements changes nothing: IGC already merges the loads.
- **Shape.** Every GEMM runs 8 rows per sub-group, with all sub-groups reading the same B tile (Q or dO). That is the shape that is weakest in forward attention too, and the remaining gap mostly comes from there. It overlaps with the row-statistics and tile-tuning items below.
- **Layout inference** rejects block_M = 64 with 256 threads ("loop threads read elements that qkT holds on other threads"). With 4 rows per sub-group, the GEMM producing `qkT` and the one consuming `dsT_cast` split the work differently. The examples do not use that configuration.

*Where the backward time goes (2026-12-06).* These are the main kernel's numbers after the register-file change: 61.3 ms non-causal (29% of SDPA's 17.75 ms), 33.5 ms causal (58% of 19.3 ms), with 128x32 tiles, 256 threads and global operands. Each piece was removed from a scratch copy in turn and the kernel timed alone. Timed in one process, configurations drift by up to 15% with run order. Savings:

| Removed | Saves |
| --- | --- |
| dQ path (SLM write of dS, dQ GEMM, atomics) | 18.8 ms |
| ... its fp32 atomics only | 8.4 ms |
| ... its loads of the K tile only | 6.2 ms |
| ... its SLM traffic and barrier | ≤ 1.6 ms |
| dO·Vᵀ GEMM (dsT) | 18.3 ms |
| K·Qᵀ GEMM (qkT) | 11.5 ms |
| dV GEMM | 3.6 ms |
| dK GEMM | 2.4 ms |
| the transposed Q/dO loads of both score GEMMs | 6.3 ms |
| the K/V loads of both score GEMMs | 7.3 ms |
| all prefetches | 0.2 ms |

- **Score GEMMs.** In the forward kernel, the same Q·Kᵀ shape (8 rows per sub-group, 32 columns, K = 128) costs about 3 ms. Here the two score GEMMs cost 30 ms. Each sub-group also holds the dK and dV accumulators (64 registers each), so the kernel needs 256 registers, which leaves 4 hardware threads per XVE instead of 8 to hide latency. Each score GEMM is a chain of 8 K steps of 2 DPAS, one A load and two transposed B loads, feeding straight into the next stage. The dK and dV GEMMs issue the same 16 DPAS but in 2 K steps of 8, and cost a fifth as much. Unrolling the K loops made the kernel slower (all: 70.6 ms; those with transposed loads: 75.6 ms).
- **dQ.** Plain stores instead of atomics are slower (64.8 ms). The example's `make_dq_layout` lays dQ out for CUDA's 8x8 MMA fragments, so the 16 lanes of a sub-group spread each store or atomic over 4 cache lines. Unrolling the dQ K loop saves 3.6%. The same unroll costs shared-operand forward attention 4% (12.9 → 12.4 TFLOPS), so it is not applied. 256x32 tiles with 512 threads halve the atomics per dQ element and run the same (61.6 ms).
- **Barriers.** The three work-group barriers per K step cost little: removing the two that guard `lse`/`delta` saves 3%, and the dQ one 2%.

No backend change tried here gave more than 4%.

*Split kernels (2026-12-06).* Scratch kernels, B1 H32 S4096 D128 with global operands, each timed in its own process:

| kernel | GEMMs | tile, threads | non-causal | causal |
| --- | --- | --- | --- | --- |
| example, fused | 5 | 128x32, 256 | 61.2 ms | 32.0 ms |
| dK and dV, no dQ | 4 | 128x32, 256 | 37–38 ms | 20.6 ms |
| dV only | 2 | 256x32, 512 | 8.4 ms | 4.6 ms |
| dK only | 3 | 256x32, 512 | 15.0 ms | 8.2 ms |
| dQ only, written once in fp16 | 3 | 256x64, 512 | 9.9 ms | 5.7 ms |
| SDPA backward | | | 17.2 ms | 18.7 ms |

- **Three kernels:** dV, dK and dQ separately take 33 ms (52% of SDPA), or 18.5 ms causal (101%). That is 1.8x faster than the fused kernel, although QKᵀ is computed three times and dOVᵀ twice.
- **Why it helps:** each kernel carries one accumulator, and the dQ kernel replaces the atomics. One dK and dV kernel still needs 256 registers and gains little over the fused kernel.
- **Stages:** the single-accumulator kernels first ran 2–3x slower with `num_stages=2` (dV 24 ms against 9). The copies are gone once the operands are global, so the pipeline only reorders the remaining synchronous work: the lse and Δ copies, and the GEMMs around them. That keeps more registers live, and IGC moved 1 KB to private memory. `GemmGlobalOperands` now drops `num_stages` from a loop whose copies it removes. Forward attention and GEMMs run at the same speed with 1, 2 or 3 stages.

The examples are unchanged, so the split exists only as scratch kernels.

*Register arrays in private memory (2026-12-07).* The fused kernel's ISA shows why its score GEMMs cost ten times their forward counterparts. IGC reported 3 KB of private memory per thread, 0 bytes of spill, and 393 scratch accesses. Forward attention has none. In the loop, each DPAS loaded its accumulator tile from scratch and stored it back. The arrays were `qkT`, `dsT` and `dq`: 48 floats per lane, 3 KB per 16-lane thread. Each element-wise statement over them is an 8-wide vectorized loop. `LegalizeVectorizedLoop` splits such a loop into two `float4` iterations of a serial loop (`for (int vec = 0; vec < 2; ++vec)`). LLVM left that loop rolled, with four `exp2` calls in its body, so the arrays were indexed dynamically and IGC could not keep them in registers.

The XPU codegen now unrolls a serial loop of at most 8 iterations whose variable indexes a register array. The GEMM K loops index global or shared memory and stay rolled. Of 115 forward-attention and GEMM kernels (every layout, tile, dtype and operand path), only a softmax test kernel's source changed. Main backward kernel, 128x32, 256 threads, global operands, B1 H32 S4096 D128, fp16:

| | non-causal | causal |
| --- | --- | --- |
| before | 61.1 ms (28% of SDPA) | 31.9 ms (59%) |
| after | 41.5 ms (42%) | 21.4 ms (88%) |
| SDPA backward | 17.3 ms | 18.9 ms |

dQ, dK and dV still match float32 SDPA gradients to within 5e-4 relative.

*Work-group order (2026-12-07).* The backward kernels launch `T.Kernel(heads, ceildiv(S, block_M), batch)`. The device dispatches work-groups with SYCL dimension 2 (`blockIdx.x`) varying fastest, so the 40-odd work-groups resident at once belong to different heads. Each streams its own head's Q and dO, 64 MB at S = 4096 for 32 heads, through an 18 MB L2. Forward attention launches row blocks first and shares one head's K and V instead.

The XPU codegen now numbers work-groups `blockIdx.y` first in that case: `wg = group(2) + group(1) * range(2)`, `bx = wg / range(1)`, `by = wg % range(1)`. Work-groups have no ordering guarantee, so any numbering is valid. `WorkGroupOrderAnalyzer` (`codegen_xpu.cc`) looks at the global accesses whose address uses a long serial loop's variable: the streamed operands, including 2D block loads and atomics. It chooses y-first when some of them depend on `blockIdx.x` and none on `blockIdx.y`. Forward attention and GEMMs keep the launch order: none of the 115 kernels in the survey above changed. Kernels with `T.use_swizzle` and 1-D grids are left alone.

The examples' full backward pass, through their `attention` autograd function: example configs (64x32 tiles, 128 threads), global operands, register-loop unrolling in both columns, B1 H32 S4096 D128, fp16, GQA with 4 query heads per KV head:

| example | non-causal, launch order | y-first | SDPA | causal, launch order | y-first | SDPA |
| --- | --- | --- | --- | --- | --- | --- |
| MHA bhsd | 60.3 ms | 29.2 ms | 17.4 ms | 27.7 ms | 16.0 ms | 18.8 ms |
| MHA bshd | 57.1 ms | 33.1 ms | 18.4 ms | 25.2 ms | 18.8 ms | 19.9 ms |
| GQA bshd | 53.2 ms | 33.0 ms | 18.9 ms | 21.7 ms | 18.6 ms | 20.4 ms |

Gradients match float32 SDPA to within 1e-3 relative in both orders. Non-causal backward is at 56–60% of SDPA, and causal backward is now faster than SDPA in all three examples. The main kernel alone, at 128x32 with 256 threads, takes 28.3 ms non-causal (61% of SDPA) and 15.0 ms causal (126%).

*Row statistics.* Each `[block_M]` fragment (row max, sum, scale) holds the same values in all 16 lanes of a sub-group. Two codegen changes let IGC keep them compactly, and with them 16 rows per sub-group stops spilling:
- **Uniform reductions.** `tl::AllReduce` over exactly one sub-group now uses `sycl::reduce_over_group` for sum, max and min of 32- and 64-bit values, instead of a shuffle butterfly (`reduce.h`). IGC knows the group instruction's result is uniform and stores it as a scalar, 16 per register, instead of one copy per lane. Everything computed from such values stays uniform. With 8 rows per sub-group, the last 128 bytes of spill go, and attention goes from 38.7 to 41.3 TFLOPS. With 16 rows, the spill stayed.
- **Element-wise stores into register arrays.** At 16 rows, the spill came entirely from the rescale `acc_o *= scores_scale`: without it, nothing spilled. Writing its `float4` results as four scalar stores removed the spill: 256x32 with 256 threads went from 20.7 to 42.5 TFLOPS. Through a vector pointer, IGC has to keep the 128-element accumulator in a memory-like layout. The XPU codegen now stores vectors into 32-bit register arrays element by element. 16-bit arrays keep vector stores: for the fp16 P operand, element-wise stores cost 10%. Vector loads made no difference either way.

With 64-column K/V tiles, 16 rows per sub-group still spills 11 KB, which looks like a genuine budget: `acc_s` (64 registers), `acc_o` (128), P (32) and the operands. The 16-row 256x32 tile is the fastest for fixed-length bhsd (42.5 fp16, 42.0 bf16), but 128x64 with 256 threads stays the most even choice across layouts, causal masks and GQA (38.9–41.7 TFLOPS, 69–82% of SDPA). Choosing between them per kernel is tile-tuning work.

**Carver and tile tuning.** *Upstream removed the legacy carver package (#5303, December 2026), and with it this XPU device model and these ranking rules. The measurements below still describe good BMG tiles.* `tilelang/carver/arch/xpu.py` modeled the device for the roller: sub-group size 16, SLM and Xe-core count from the target and the local device (bmg defaults: 128 KB, 20 cores, 18 MB L2), and the 8x16 DPAS output tile. `get_arch` returns it for the `xpu` kind, and `auto_infer_current_arch` falls back to it when `torch.xpu` is available. Matmul analysis tensorizes for XPU when the dtypes have a DPAS form (fp16 and bf16 into fp32 or themselves, int8 into int32); other dtypes get SIMT hints. Hints compile and run as written, with `threads = (block_M / warp_M) * (block_N / warp_N) * arch.warp_size`. The examples' `* 32` is CUDA's warp size.

The CUDA-tuned ranking does badly on XPU. Its best hint for fp16 4096³ ran at 53 TFLOPS, and every hint used 8 sub-groups. Its 128x256 tile ran at 5.5, because each sub-group held 64x64 fp32 accumulators (4096) and spilled. A sweep over tiles of 64–256, BK 32/64 (int8 64/128), and 1024, 2048 or 4096 accumulators per sub-group gave the XPU rules (`roller/policy/tensorcore.py`):
- **Sub-group size.** A sub-group holds at most 2048 32-bit accumulators, half of the 256-register file; 4096 spills (4 TFLOPS). A work-group has at most 32 sub-groups. The first hint gives each sub-group 1024 accumulators where the work-group then stays at 512 threads or fewer, so it can use 256 registers (below); otherwise 2048. At 2048³, 128x128 tiles run at 77.7 TFLOPS with 256 threads and 66.5 with 128. 256x256 tiles run at 69.1 with 512 threads and 54.8 with 1024.
- **Ranking.** DPAS GEMMs are mostly compute bound, so an idle Xe-core in the last wave costs more than extra operand traffic. At 4096³, 1.5x the traffic per output costs about 10% (256x128 75.4 vs 256x256 83.5). Tiles are ranked by traffic per output element to the power 0.25, divided by the share of Xe-cores the grid keeps busy. The CUDA ranking multiplies one tile's traffic by the wave count, which favors small tiles. Smaller tiles win at 2048³ (128x128 78 vs 256x256 69), where 64 work-groups of 256x256 leave a fifth of the cores idle in the last wave. They do not win at 1024³ or 512x4096x4096, where they leave as many cores idle.
- **K step.** K is one 64-byte block load per row, 32 for 16-bit inputs and 64 for int8, with no further expansion. `num_stages` makes no difference with global operands (84.6 vs 84.7).

First hint against the best tile of the sweep, fp16 A·Bᵀ unless noted, global-operands pass, TFLOPS (TOPS for int8):

| Shape | Roller's first hint | Sweep best | torch |
| --- | --- | --- | --- |
| 4096³ | 256x256x32, 512 threads: 83.5 | same | 93.1 |
| 4096³ A·B | 256x256x32, 512: 84.7 | same | 93.9 |
| 2048³ | 128x128x32, 256: 77.7 | 128x64x32, 128: 78.7 | 79.5 |
| 1024³ | 256x256x32, 512: 66.5 | same | 70.8 |
| 512x4096x4096 | 256x256x32, 512: 71.4 | same | 73.7 |
| 128x4096x4096 | 128x256x32, 512: 44.7 | 128x128x32, 128: 45.7 | 48.5 |
| 8192x8192x4096 | 256x256x32, 512: 79.3 | 256x256x64, 512: 80.5 | 93.3 |
| int8 4096³ | 256x256x64, 512: 171.5 | same | 164.9 |

A note on measuring: the B60 lowers its clock in the idle gaps between benchmarks. One warm-up at the start of a run is not enough for kernels of tens of microseconds; at 1024³, every kernel after the first read about 32 instead of 66 TFLOPS. The numbers here run each kernel for 0.3 s right before timing it.

*Rasterization.* `T.use_swizzle` now works on XPU. The codegen emits the same panel walks as CUDA (`tl_templates/xpu/threadblock_swizzle.h`) and remaps the work-group indices used below the attribute. It matters most once the operands exceed the 18 MB L2. With 256x256x32 tiles and 512 threads, panel 4 takes 8192x8192x4096 from 79.4 to 87.7 TFLOPS (94% of torch) and 4096³ from 84 to 87. Panels of 8 and 10 come within 1–2% of panel 4. The carver's rasterization plan gave panel 4 for 20 Xe-cores (the carver has since been removed upstream).

**Register file and attention tiles.** A causal attention sweep (bhsd, D = 128, block_N = 32, 8 rows per sub-group: 64x32 with 128 threads, 128x32/256, 256x32/512) returned NaN rows. Only row 1 of each sub-group's 8 rows was affected, and only with global operands. Deleting the V prefetch, or prefetching the same rows for every sub-group, hid it. So did 256 registers per thread: at 128, the kernel spilled 192 bytes. Prefetches cannot change results, so this looks like an IGC miscompile around small spills. ocloc rebuilt with 256 registers only from 1024 spilled bytes, Triton's threshold.

The build (`tilelang/contrib/ocloc.py: build_native`) now chooses the register file like this:
- **Work-groups of up to 512 threads:** IGC's automatic mode (`-cl-intel-enable-auto-large-GRF-mode`) picks 128 or 256 registers. Any spill then triggers a rebuild with 256.
- **Larger work-groups:** 128 registers. The automatic mode does not consider work-group size, and its 256-register binary for 1024 threads fails to launch.
- **Override:** the pass config `tl.xpu_grf_mode` ("auto", "128", "256") sets the mode per kernel, like Triton's `grf_mode`. The policy is part of the toolchain stamp, so cached binaries are rebuilt.

Neither fixed size is best for every tile. At D = 128, 256x32/512 runs at 30.2 TFLOPS with 128 registers, which do not spill, and at 52.1 with 256. At D = 64, the same tile runs at 52.2 with 128 and 41.4 with 256. The automatic mode comes within 3% of the better fixed size on each case's best tile. One exception: D = 64 64x64/128 runs at 39.9 automatic and 54.4 at 256. GEMMs are unchanged or faster: 2048³ 128x256/512 went from 70 to 77.

Attention at B = 1, H = 32, S = 4096, fp16, global operands, against SDPA. The best tile of 14 per case (block_M 64–256, block_N 32–128, 64–512 threads):

| Case | Best tile | TFLOPS | SDPA |
| --- | --- | --- | --- |
| bhsd D128 | 256x32, 512 threads | 52.1 (98%) | 52.9 |
| bhsd D128 causal | 256x32, 512 | 46.6 (106%) | 43.9 |
| bshd D128 | 128x32, 256 | 51.7 (98%) | 52.9 |
| bshd D128 causal | 256x32, 512 | 45.7 (104%) | 43.8 |
| bhsd D64 | 256x32, 256 | 63.0 (148%) | 42.7 |
| bhsd D64 causal | 256x32, 256 | 49.9 (140%) | 35.6 |

- **The pattern:** block_N = 32 with 8 rows per sub-group at D = 128, and 16 rows per sub-group at D = 64.
- **Slow tiles:** 16 rows per sub-group with block_N ≥ 64 at D = 128 runs at 21–27 TFLOPS: the accumulators alone fill the register file. The bshd example's default, 128x128 with 128 threads, runs at 18.5. The bhsd default, 128x128/256, runs at 40.6 (77%).
- **Causal block_M = 64:** still 58–63% of SDPA at 64x64/128. These tiles lose 38% going causal, against 6–13% for the larger tiles. *Why (2026-12-06):* measured at 64x64/128 with global operands, B1 H32 S4096 D128. The loss is not masking or the shorter loop. The causal mask over the full key range runs at the non-causal 41 TFLOPS, and a trip count IGC cannot fold costs nothing. It is cache reuse between work-groups. Each sub-group reads the whole K and V tile itself, 8 times per work-group at 8 rows per sub-group. Non-causal work-groups of a head walk K/V in step and share those lines in cache. Causal work-groups finish at different times and drift apart. A non-causal kernel whose work-groups start at different key blocks (`(k + 7 * bx) mod n`) drops from 40.9 to 28.9 TFLOPS, against 25.4 causal, and 128x32/256 drops to 35.0, matching its 35.2 causal. What does not fix it, in scratch kernels:
  - heaviest row blocks first: +15%;
  - pairing row blocks bx and n − 1 − bx so every work-group does equal work: 29.1;
  - longest-first across heads: 11.8, because 32 heads' K/V (64 MB) do not fit in L2;
  - K/V staged through SLM: 14.4.

  Taller tiles read K/V fewer times per FLOP: 256x32/512 runs at 106% of SDPA causal. Small causal tiles therefore depend on the shared path, whose cooperative copies read K/V once per work-group. That path is limited by its synchronous copies.
- **Choosing a tile:** the roller does not model attention. Its `FlashAttentionTemplate` chains two full GEMMs. The tile, and `tl.xpu_grf_mode`, are left to each kernel's configs and the autotuner.

**Shared operands.** With global operands off (`tl.xpu_gemm_global_operands = False`, the default until 2026-12-07), a kernel stages A and B in SLM, and the GEMM used to read them element by element. Each message moved one 16-bit value per lane, so an fp16 A tile took 8 messages and a B tile 16. At 4096³ with B^T, 256x256x32 and 512 threads, that path ran at 18 TFLOPS. With the A loads removed from the generated source it ran at 46, and with no operand loads at all at 65.

The GEMM now gives each shared operand a layout during layout inference in which every DPAS tile is one contiguous block of SLM. Each tile is then read with one message (`DpasIntrinEmitter.make_slm_layout`, `tl::slm_*` in `tl_templates/xpu/block_io.h`):

| operand | layout | read |
| --- | --- | --- |
| A [M, K] | K panels one DPAS step wide, [K/kd][M][kd] | sub-group block read, which lands in the A register layout |
| A^T [K, M], 16-bit only | 16x8 tiles, K-major | each lane reads its row, 16 bytes |
| B [K, N] | kdx16 tiles, K-major | block reads, packed into VNNI words in registers |
| B^T [N, K] | 16xkd tiles, N-major | each lane reads its row, 32 bytes, already VNNI |

kd is the DPAS K: 16 for 16-bit types, 32 for int8, 64 for int4 (32 bytes per row in each case). Each layout keeps the tile's rows in the buffer's order, so copies from global memory stay 16-byte vectors. The first layouts tried stored B as VNNI pairs, which made those copies scalar, and lost to the element-wise path on B. The reads pass `T.access_ptr(..., "r")`. A plain `address_of` let ThreadSync take every read for a possible write and put a work-group barrier before each one, which held the first version at 25 TFLOPS. A buffer that already has a layout keeps it and is read element by element (`ReuseExistingSharedLayout` in `src/xpu/op/gemm.cc`). That covers a user annotation, or a buffer that another GEMM reads as the other operand. int8 A^T is also read element by element, since each lane would need two rows.

Measured at 4096³ with 2 stages, warmed, both versions and torch in one process:

| case | tile, threads | before | after | torch |
| --- | --- | --- | --- | --- |
| fp16, B^T | 256x256x32, 512 | 18.3 | 41.4 | 93.4 |
| fp16, B^T | 128x128x32, 256 | 29.6 | 49.4 | 92.8 |
| fp16, B | 256x128x32, 256 | 25.8 | 39.0 | 92.8 |
| bf16, B^T | 256x128x32, 256 | 20.3 | 45.3 | 93.9 |
| int8, B^T (TOPS) | 256x128x64, 256 | 42.7 | 92.8 | 164.6 |
| int8, B (TOPS) | 256x128x64, 256 | 32.3 | 76.3 | 164.6 |
| fp16, A^T | 256x256x32, 512 | 29.4 | 28.1 | 93.1 |
| fp16, A^T | 128x256x32, 256 | 23.7 | 27.4 | 92.9 |

A^T gains in five of six tiles measured. It loses 1.3 TFLOPS at 256x256: the lane read gives each lane its 8 values as 4 words, and IGC moves them into the DPAS row layout. A K-panel layout with block reads avoids those moves, but its copies become 2-byte stores, and it ran at 10–22.

Flash attention on the shared path (the bhsd example, B1 H32 S4096 D128, fast math) improves from 12.8 to 20.3 TFLOPS at the example's 128x64 with 256 threads, and from 17.2 to 21.4 at 256x32/512. Causal 64x64/128 goes from 3.9 to 16.1. SDPA runs at 52.7, and 43.8 causal.

The copies into these layouts have bank conflicts: 16 lanes store to tiles 256 or 512 bytes apart. Removing them did not help. An XOR of A^T rows with the tile index cost 5–9 TFLOPS, and padding the B tile stride by 16 bytes gave +4, −1 and −7 on three tiles. What remains is the synchronous copy into SLM and its barriers. The global-operand path avoids both, at 83 TFLOPS.

**Copy/compute overlap (2026-12-06).** After `InjectSoftwarePipeline`, a pipelined loop copies the next stage with `T.copy(global -> shared[(k + 1) % 2])` and then runs the GEMM on stage `k % 2`. There is no asynchronous copy, so each thread stores to SLM as soon as its loads return, and the GEMM waits for them. A hand-edited kernel that loaded into registers before the GEMM and stored them after it, with one barrier per iteration, ran at 58–61 TFLOPS instead of 39–45. Three changes reach that automatically:
- **Register staging** (`src/xpu/transform/stage_pipelined_copies.cc`, right after `InjectSoftwarePipeline`). A copy from a global tensor into one stage of a shared buffer becomes a copy into a fragment where it was, plus a fragment-to-shared copy at the end of the iteration. Only the shared store moves. The pass requires every later statement in the body to use other stages of that buffer, which it checks on the accesses themselves. Block read/write summaries don't work for that: they relax to all stages at 3 stages. It stages at most 256 bytes per thread per loop.
- **One barrier per iteration** (`src/transform/thread_storage_sync.cc`). ThreadSync took every pair of a pointer access and a plain access for a conflict. The GEMM's SLM reads go through `tvm_access_ptr` and the copy's stores are plain, so it added a barrier before the stores. It now compares the touched intervals for a store that follows pointer reads in the same iteration. The proof accepts either ordering of the two intervals, because which one lies lower depends on the parity of k. Loop-carried pointer pairs are now compared with the next iteration: before, they were compared with the same one, which could prove a real RAW disjoint.
- **SLM-only barriers** (`codegen_xpu.cc`). `sycl::group_barrier` also fences global memory, so it waits for the work-item's outstanding global loads. Each barrier now fences local memory only (`fence_space::local_space`) if no global tensor is both written and read, or written twice, and the tensors cannot alias. That covers GEMMs and attention. Atomics and unknown pointer uses keep the full fence. The hand-staged kernel went from 41.5 to 53.0 TFLOPS with this alone. The unstaged kernel moved by less than 2.

Measured at 4096³, warmed, in one process. Unstaged is the same build with the pass disabled. HEAD before this work was within 2 TFLOPS of the unstaged column (41.7, 49.3, 38.9, 45.3 on the first four rows).

| case | tile, threads, stages | unstaged | staged | torch |
| --- | --- | --- | --- | --- |
| fp16, B^T | 256x256x32, 512, 2 | 43.9 | 64.9 | 92.5 |
| fp16, B^T | 128x128x32, 256, 2 | 50.2 | 52.8 | 92.8 |
| fp16, B | 256x128x32, 256, 2 | 39.1 | 59.1 | 92.7 |
| bf16, B^T | 256x128x32, 256, 2 | 45.9 | 68.1 | 93.7 |
| int8, B^T (TOPS) | 256x128x64, 256, 2 | 95.2 | 120.6 | 164.6 |
| int8, B (TOPS) | 256x128x64, 256, 2 | 75.0 | 119.1 | 164.6 |
| fp16, A^T | 256x256x32, 512, 2 | 30.0 | 45.2 | 92.8 |
| fp16, A^T | 128x256x32, 256, 2 | 29.3 | 52.0 | 92.7 |
| fp16, B^T | 256x128x32, 256, 3 | 28.4 | 48.9 | 93.1 |

bf16 first ran at 30.7 staged. `bfloat16xN` is an aggregate, and IGC put register arrays copied through it in 1.5 KB of private memory. A bf16 vector moved unchanged between buffers is now printed as a `ushortN` copy.

Shared-path flash attention (bhsd, B1 H32 S4096 D128, fast math) gains 7–20% at 2 stages: 128x64/256 non-causal goes from 14.6 to 17.5 TFLOPS, 256x32/512 from 24.8 to 28.5, and causal 128x64/256 from 12.4 to 13.6. One stage is still faster at 128x64 (20.4) and 64x64, so example defaults are unchanged; the reason is occupancy (below).

*An IGC problem in attention with shared operands.* A first version also proved loop-carried and read-after-write pairs disjoint. That removed the barrier at the top of the K/V loop in shared-path causal attention at 128x32/256 and 256x32/512, and results became NaN or varied from run to run, although every SLM access between the surrounding barriers is disjoint. ThreadSync therefore keeps those pairs conservative. The cause turned out not to be the barrier or spilling: see the next paragraph.

**Row maxima under barriers (2026-12-07).** Shared-path forward attention with 32-column K/V tiles gave NaN in 38 of 176 configurations (fp16 and bf16, bhsd and bshd, causal and not, 1–3 stages; B1 H4 S2048 D128), including ones that do not spill and ones at HEAD before the change above. The global-operand path was always correct. Rows 1–7 of each sub-group's 8 were wrong; row 0 was right. The same source is correct with `-cl-opt-disable`, with IGC's vectorizer or OCL scalarizer off, with loop unrolling off, or with the row maximum computed by a shuffle butterfly instead of `sycl::reduce_over_group(sg, x, sycl::maximum<T>())`. None of IGC's scheduling, sinking, remat, spill-order or SWSB switches helped. So IGC (oneAPI 2026.1) miscompiles the sub-group max reduction in a loop that also has SLM reads behind work-group barriers.

Broadcasting the reduction's result from lane 0 (`sycl::group_broadcast`) avoids it, but turning it on everywhere halves global-operand attention at 128x32 (38.6 to 18.6 TFLOPS). The XPU codegen therefore defines `TL_XPU_BROADCAST_SUBGROUP_MAX` only for modules with a work-group barrier inside a loop, and `SubGroupReduce` in `reduce.h` broadcasts only then. With it, all 176 configurations are correct. Warmed medians, bhsd, B1 H32 S4096 D128, fast math, TFLOPS:

| case | before | after | torch SDPA |
| --- | --- | --- | --- |
| fp16 global operands, 128x32/128 | 38.5 | 38.7 | 52.7 |
| fp16 global operands, 256x32/512 | 52.1 | 52.0 | 52.9 |
| fp16 causal global operands, 256x32/512 | 46.5 | 46.5 | 43.8 |
| fp16 shared, 128x64/256, 1 stage | 20.4 | 20.4 | 52.7 |
| fp16 shared, 128x32/256, 2 stages | 28.0 (NaN-prone) | 25.7 | 52.9 |
| fp16 causal shared, 128x32/256, 2 stages | 28.0 (NaN) | 24.7 | 43.8 |

bf16 matches fp16 within 0.2. The broadcast only costs the shared 32-column tiles, which were the incorrect ones.

**Why one stage beats two in shared-path attention (2026-12-07).** A Xe core has 128 KB of SLM, so a work-group with more than 64 KB of it runs alone on its core. A second stage doubles the K and V tiles. Warmed medians, bhsd fp16, B1 H32 S4096 D128, fast math, non-causal, TFLOPS:

| tile | SLM, 1 → 2 stages | 1 stage | 2 stages |
| --- | --- | --- | --- |
| 128x64/256 | 64 → 96 KB | 20.4 | 17.5 |
| 64x64/128 | 48 → 80 KB | 13.0 | 7.1 |
| 128x32/256 | 48 → 64 KB | 20.2 | 25.7 |
| 256x32/512 | 80 → 96 KB | 21.6 | 25.4 |

Two stages win exactly where the work-groups per core stay the same. Padding a kernel's SLM allocation and changing nothing else shows the cost: 128x64 at 1 stage drops from 20.4 to 13.2 at 65 KB, 64x64 from 13.1 to 6.1, and 128x32 at 2 stages from 25.7 to 16.2. At equal occupancy the second stage still pays: 128x64 at 2 stages (96 KB, 17.5) beats 1 stage padded to 96 KB (13.2). Spills are not the limit: 128x64 and 64x64 at 1 stage spill 14 KB at 256 registers, more than at 2 stages (1.2 and 4 KB), and are still faster.

Getting the overlap without the SLM would mean loading the next K/V tile into registers and storing it to the single stage behind an extra barrier after the GEMM. That is a variant of StagePipelinedCopies for one-stage loops. It is not done: the global-operand path (`tl.xpu_gemm_global_operands`) needs no SLM for Q, K or V and runs these tiles at 38–52 TFLOPS. With shared operands, choose tiles whose stages fit in 64 KB, such as 128x32/256 at 2 stages.

**Global operands by default (2026-12-07).** `tl.xpu_gemm_global_operands` now defaults to True. Forward attention, bhsd fp16, B1 H32 S4096 D128, fast math, TFLOPS (percent of SDPA: 52.7 non-causal, 43.8 causal):

| tile | shared, non-causal | global, non-causal | shared, causal | global, causal |
| --- | --- | --- | --- | --- |
| 64x64/128 (the example's default) | 13.0 (25%) | 41.0 (78%) | 16.3 (37%) | 25.5 (58%) |
| 128x128/256, 2 stages (its autotune config) | needs 160 KB of SLM | 40.5 (77%) | needs 160 KB of SLM | 34.2 (78%) |
| 128x64/256 | 20.4 (39%) | 41.2 (78%) | 19.8 (45%) | 35.9 (82%) |
| 128x32/128 | 13.5 (26%) | 38.5 (73%) | 11.6 (27%) | 36.2 (83%) |
| 128x32/256 | 20.2 (38%) | 48.4 (92%) | 19.6 (45%) | 35.2 (80%) |
| 256x32/512 | 21.6 (41%) | 52.1 (99%) | 19.4 (44%) | 46.6 (106%) |
| 256x64/512 | 21.9 (42%) | 42.1 (80%) | 19.8 (45%) | 38.1 (87%) |

The shared path spills 2–16 KB at 256 registers, and the global one does not spill. The spill comes mostly from reading P·V's B operand with `slm_block_read_vnni`: 16-bit block reads give each lane its column spread over registers, and all eight B tiles of a K step are read before the DPAS. Lane reads in their place, which give wrong values, cut 64x64's spill from 14 KB to 2.8 KB but gain only 11% (12.9 → 14.3 TFLOPS). The shared path is limited by SLM bandwidth, so the spill is not worth fixing. GEMMs, 4096³ with 256x128x32 tiles and 256 threads:

| case | shared | global | torch |
| --- | --- | --- | --- |
| fp16, B | 59.0 | 81.4 | 94.0 |
| fp16, Bᵀ | 67.8 | 72.2 | 92.8 |
| bf16, B | 59.0 | 83.5 | 89.6 |
| bf16, Bᵀ | 68.0 | 73.7 | 94.0 |

The rewrite fires only when it is exact. Tests that cover the shared path set the flag to False (`SHARED_OPERANDS` in `testing/python/xpu/test_tilelang_xpu.py`). Attention tiles are fixed by the examples' configs: the roller does not model attention, so there is no tile ranking to tune for them.

**Output stores without SLM (2026-12-07).** With global operands, forward attention at the examples' tiles ran at 77–78% of SDPA, while 256x32/512 ran at 99%. The main loops are not the reason: per DPAS, the bn=64 loop issues fewer instructions than the bn=32 one, and none spill. The reason is the epilogue's shared buffer. The examples write `T.copy(acc_o, O_shared)` and then `T.copy(O_shared, Output[...])`, and once GemmGlobalOperands has removed Q, K and V from SLM, `O_shared` (BM × D × 2 bytes) is the kernel's only SLM. An Xe core's L1 cache and SLM share one array, so that buffer shrinks the L1 for the whole kernel, and the main loop's 2D block loads of K and V go through that L1. Padding the SLM of 128x64/256 from 32 to 33 KB, with the same two work-groups per core, drops it from 82% to 68% of SDPA. GEMMs whose kernels stage C the same way lose as much.

The new XPU pass `DirectOutputCopies` (`src/xpu/transform/direct_output_copies.cc`) turns such a pair into `T.copy(acc_o, Output[...])` and drops the buffer. It runs after software pipelining, just before layout inference. It fires only when the result is the same and the kernel's staging buffers are at least 4x the size of its other shared buffers (the rule is explained in "Backward and the size rule" below). Warmed medians, B60, B1 H32 S4096 D128, fast math, TFLOPS (percent of SDPA in the same run):

| bhsd fp16 tile | non-causal, staged | non-causal, direct | causal, staged | causal, direct |
| --- | --- | --- | --- | --- |
| 64x64/128 (the example's default) | 40.8 (77%) | 44.3 (84%) | 25.5 (58%) | 35.0 (80%) |
| 128x128/256, 2 stages (its autotune config) | 40.5 (77%) | 52.2 (99%) | 34.2 (78%) | 38.1 (87%) |
| 128x64/256 | 41.2 (78%) | 48.5 (92%) | 35.9 (82%) | 39.5 (90%) |
| 128x32/256 | 48.9 (93%) | 54.9 (104%) | 35.2 (80%) | 48.8 (111%) |
| 256x32/512 | 52.1 (99%) | 52.2 (99%) | 46.6 (106%) | 46.7 (107%) |

bf16, same tiles and run (percent of bf16 SDPA): non-causal 64x64/128 goes from 77% to 85%, 128x128/256 from 73% to 94% and 128x32/256 from 72% to 97%; causal from 55% to 81%, 76% to 84% and 77% to 109%. Errors are unchanged.

With the change, the example kernels (`bench_ex` tiles) run at 78–118% of SDPA for bhsd, bshd and GQA, fp16 and bf16, causal and not, for example 62.6 TFLOPS (118%) for bhsd fp16 at 256x32/256. A 4096³ fp16 GEMM that stages C, with 256 threads:

| tile, output | staged | direct | torch |
| --- | --- | --- | --- |
| 256x128, fp16 | 55.6 | 81.3 | 93.4 |
| 256x128, fp32 | 59.9 | 82.4 | 93.4 |
| 128x128 (128 threads), fp16 | 48.9 | 60.6 | 93.4 |
| 256x256 (512 threads), fp16 | 68.9 | 81.6 | 93.4 |
| 256x128, bf16 | 57.1 | 84.3 | ≈ 89.5 |
| 128x128 (128 threads), bf16 | 50.7 | 60.7 | ≈ 89.5 |

The direct copy stores each fragment element on its own, 32 contiguous bytes per sub-group.

*Backward and the size rule.* A first version fired only when the staging buffers were all of the kernel's SLM. That left the attention backward kernel alone: besides 32 KB of dK and dV staging, it keeps 4.3 KB of real SLM (dS for the dQ GEMM, plus the lse and Δ rows). Storing dK and dV directly shrinks its SLM to 4.3 KB and makes it 9% faster (28.4 → 25.8 ms at 64x32/128, fp16 and bf16 alike). The cost depends on how much SLM the staging adds. A staging buffer is live only after the main loop, so shared-memory merging places it over buffers that are dead by then, and it grows the kernel's SLM only by how much it is larger. On the shared-operand path, where the A and B stages are about as large as C, the staged store wins. Same run, warmed, TFLOPS:

| shared-operand kernel | staged | direct |
| --- | --- | --- |
| fp16 GEMM 4096³, 256x128/256, 2 stages | 71.7 | 58.7 |
| bf16 GEMM, same | 73.4 | 58.8 |
| fp16 GEMM, 128x128/128 | 60.3 | 57.4 |
| fp16 attention, 128x64/256 | 20.3 | 20.5 |
| bf16 attention, 128x32/256, 2 stages | 25.7 | 26.8 |

So the pass fires when the staging buffers are at least 4x the other shared buffers. The measured cases are 0 (global-operand forward and GEMMs) and 0.13 (backward) on the direct side, and 0.75 (shared GEMM) and 2–3 (shared attention) on the staged side. The outgoing operation may also be a `T.atomic_add` of the buffer into the output, as in the GQA backward's dK and dV; it then reads the fragment. The backward examples end to end, B1 H32 S4096 D128 (GQA: 8 KV heads), same run, ms (percent of SDPA):

| example | fp16 staged | fp16 direct | bf16 staged | bf16 direct |
| --- | --- | --- | --- | --- |
| bhsd | 29.0 (60%) | 26.2 (67%) | 29.1 (61%) | 26.5 (68%) |
| bshd | 32.2 (57%) | 29.3 (63%) | 32.1 (59%) | 29.7 (63%) |
| GQA | 32.3 (59%) | 29.2 (65%) | 32.1 (60%) | 29.6 (65%) |
| bhsd, causal | 16.0 (118%) | 14.6 (130%) | 15.9 (122%) | 16.2 (120%) |
| bshd, causal | 18.5 (108%) | 16.9 (118%) | 18.5 (110%) | 17.1 (121%) |
| GQA, causal | 18.4 (111%) | 16.6 (123%) | 18.4 (113%) | 16.9 (123%) |

Errors against an fp32 reference are unchanged (at most 1e-3 for fp16, 6e-3 for bf16). The one loss, bf16 causal bhsd (+2%), is in the main loop rather than the epilogue: the two dtypes emit the same epilogue, register allocation is the same (256 GRF, 1.7 KB spill), and fp16 gains 9% on the same tile.

Two smaller findings from the same study:
- In Q·Kᵀ with bn ≥ 64, the emitter staged B per group of two block loads and reused one register slice for every group, although the array has room for all of them. The next group's loads then waited for the previous DPAS. Block-load groups now get their own slots (`slot` in `ldmatrix_b` and `b_slot` in `dpas`). The per-element fallback still reuses the first one. Same run, before → after: the example's default 64x64/128 goes from 44.3 to 47.3 TFLOPS (84% → 90% of SDPA), causal from 35.0 to 36.4 (80% → 83%), and 128x64/256 from 48.5 to 49.2. Other attention tiles and the 4096³ GEMMs (fp16, bf16 and int8, B and Bᵀ) are unchanged within 1%.
- Reordering P·V's V loads in the source is fragile under IGC. Loading the first two K steps of V before the softmax gains 17% at 128x64/256 but loses 38% at 64x64/128, with the same per-sub-group code: four work-groups per core instead of two put twice the K/V tiles in L1.

**Software-pipelined K steps (2026-12-07).** When pipelined, a DPAS GEMM on memory operands unrolls its K-step loop. Each step loads step ki + 1 into a second set of staging registers (`base_offset` in `ldmatrix_a`, `slot` in `ldmatrix_b`) before its own DPAS. The gain depends on L1 headroom, so it is decided per GEMM (see the rule below). Same run, warmed, B60, fp16 / bf16, forced off → forced on:

| kernel | fp16 | bf16 |
| --- | --- | --- |
| GEMM 4096³ 256x128/256, B | +2% | +3% |
| GEMM 4096³ 256x128/256, Bᵀ | +14% (80 → 91% of torch) | +15% |
| attention backward kernel, bhsd 64x32/128 | 25.18 → 24.70 ms | 25.79 → 24.69 ms |
| forward attention 128x64/256 / causal | 0% / +19% | +6% / +23% |
| forward attention 128x32/256 / causal | +3% / +2% | +5% / +1% |
| forward attention 64x64/128 / causal | −9% / −3% | −5% / −7% |
| forward attention 128x128/256 / causal | −16% / −30% | −16% / −36% |

Unrolling alone changes these by at most 2%, and no case spills more or changes GRF mode, so the loads issued early are what matters. Per-kernel counters (unitrace `-q`, ComputeBasic) show `XVE_SHARED_FUNCTION_ACCESS_HOLD` rising from about 10% to 40–67% in every case: threads wait on a full load/store queue. Where the L1 hit rate also drops (64x64: 95 → 86%), the kernel loses. Shrinking L1 at the same work-groups per core confirms it. With the output staged in 32 KB of SLM, or padded to 48 KB, causal 128x64 goes from +19% to −15% and −12%, and 64x64 from −10% to −46%. Issuing the next step's loads between the DPAS groups instead of before them does not help: forward attention loses about as much, and GEMMs and backward are within 1%. Prefetching is still needed: with prefetch distance 0, the 4096³ GEMM with B loses 32%.

The rule, the default when `tl.xpu_dpas_software_pipeline` is unset (True or False force it): a GEMM with at least one global operand is pipelined when its loop-varying global operand tiles take less than 64 KB per Xe core, counting tile bytes × work-groups per core. The work-groups per core are 32 hardware threads at 256 registers, or 64 at 128, divided by the work-group's sub-groups; "auto" counts as 256. That puts the 4096³ GEMMs (48 KB), each backward GEMM (32 KB or less), and attention at 128x64 (32 KB) and 128x32 (16 KB) on the pipelined side. Attention at 64x64/128 and 128x128/256 (64 KB) is on the other side. The margin between 48 and 64 KB is narrow. GEMMs on SLM operands only were not measured and are not pipelined. One measured case loses under the rule: the int8 4096³ GEMM with B, −3% (Bᵀ gains 4%). The forward examples all use 64x64/128 or 128x128 tiles, so their kernels are unchanged. The backward examples end to end, B1 H32 S4096 D128, same run, ms (percent of SDPA):

| example | fp16 off | fp16 default | bf16 off | bf16 default |
| --- | --- | --- | --- | --- |
| bhsd | 25.9 (67%) | 25.2 (68%) | 26.5 (67%) | 25.4 (70%) |
| bshd | 29.0 (63%) | 29.2 (63%) | 29.7 (64%) | 29.1 (65%) |
| GQA | 29.3 (65%) | 29.1 (65%) | 29.4 (65%) | 29.2 (68%) |
| bhsd, causal | 14.6 (130%) | 14.0 (136%) | 16.3 (119%) | 13.9 (140%) |
| bshd, causal | 16.9 (118%) | 16.3 (122%) | 17.1 (119%) | 16.1 (129%) |
| GQA, causal | 16.8 (122%) | 16.2 (127%) | 16.8 (124%) | 16.1 (129%) |

Errors against the fp32 reference are unchanged. bf16 causal bhsd, the one case that lost with direct output copies, now gains 15%.

**The rule counts the whole loop (2026-12-07).** Per GEMM, the 4096³ GEMM at 128x128x32/128, the tile of `examples/gemm`, has 64 KB per core, like attention at 64x64/128. Forced on, though, it gains, while attention loses. Its L1 hit rate is 73% against 88% at 256x128/256 (four work-groups per core that share no tiles), and pipelining raises it to 79%. Attention has two GEMMs in the loop, on separate K and V tiles, and the rule saw only one of them. The pass `GemmLoopFootprint` (`src/xpu/transform/gemm_loop_footprint.cc`), run just before LowerTileOp, now sums for each serial loop the loop-varying global tiles of all its GEMMs, each buffer once (the backward's dO and Q tiles feed two GEMMs each), and annotates the GEMMs with the sum (`xpu_loop_streamed_bytes`). The limit becomes "at most 64 KB". 4096³, same run, forced off → forced on, ms (percent of torch):

| tile (KB per core) | fp16 B | fp16 Bᵀ | bf16 B | bf16 Bᵀ |
| --- | --- | --- | --- | --- |
| 128x128x32/128 (64) | 2.35 → 1.92 (63 → 77%) | 2.68 → 1.71 (56 → 88%) | 2.34 → 1.94 | 2.66 → 1.66 |
| 256x128x32/256 (48) | +2% | +14% | +2% | +14% |
| 128x256x32/256 (48) | +4% | +45% | +8% | +46% |
| 64x128x32/128 (48) | −4% | +35% | −6% | +37% |
| 128x64x32/128 (48) | 0% | −1% | 0% | −2% |
| 128x128x64/128 (128) | −24% | −3% | −24% | −3% |
| 256x128x64/256 (96) | −29% | +1% | −29% | +3% |
| 256x256x32/256 (64) | −25% | −5% | −26% | −5% |

Under the new rule, attention at 64x64/128 and 128x128/256 sums to 128 KB (K and V) and stays unpipelined; at 128x64/256 it sums to 64 KB and 128x32/256 to 32 KB, both pipelined as before. The backward kernels sum to 64 KB and stay pipelined. Their sources, and the forward attention examples' sources, are unchanged. The 128x128x32/128 GEMM changes side, and so does 256x256x32/256, which loses but already spills and runs at 10% of torch. At the examples' own sizes, 128x128x32/128 gains 2–3% (1024³: 91 → 93% of torch in fp16, 95 → 97% in bf16; 2048³: 88 → 90%, 88 → 91%).

**Where the non-causal backward time goes (2026-12-07).** Per-kernel counters on the bhsd backward kernel (64x32/128, fp16 / bf16, unitrace `-q`), with one part removed at a time in the source. The base runs at 25.1 / 25.2 ms. Without the dQ atomics it takes 18.0 / 17.8 ms; IGC then drops the dQ GEMM too, and the dQ GEMM alone costs about 1.4 ms. The atomics are 235M of the kernel's 522M sends, and without them the L1 hit rate goes from 80% to 89%. The rest of the kernel, four GEMMs and the softmax gradient, takes about as long as SDPA's whole backward (17.2 ms). So the gap to SDPA is mostly the cost of accumulating dQ with atomics. Each call adds 64 times into the 64 MB fp32 dQ, about 4.2 GB of atomic traffic. Two backend-side ways to cheapen the atomics did not help:
- *One cache line per atomic.* The example's dQ layout (built for an 8x8 MMA fragment) makes each 16-lane atomic touch four lines with 16 bytes each. Regrouping the values with sub-group shuffles, so that each atomic writes one line, is correct but makes the kernel 1.8x slower. With line-contiguous addresses and no shuffles (wrong values, timing only), it is still 5% slower than the base. Lines per message are not the cost.
- *Less contention.* Starting each work-group's loop at a different query block, so that the 64 work-groups of a head do not add into the same rows at once: fp16 −1.5%, bf16 +19% (IGC spills more).

Measured again after DirectGlobalReads (base 21.9 / 21.7 ms):

| change (fp16 / bf16, ms) | time |
| --- | --- |
| dQ atomics skipped, dQ GEMM kept | 17.1 / 17.2 |
| half of the dQ atomics | 18.7 / 18.3 |
| dQ atomics as plain stores (wrong values, timing only) | 21.3 / 21.2 |
| each iteration's atomics issued during the next iteration's first GEMM | 22.9 / 23.0 |
| 32-bit offsets, `global_space` atomic_ref | same code, same time |

Plain stores cost as much as the atomics, and spreading the atomics between the next iteration's DPAS steps makes the kernel slower. So the sends do not stall the thread waiting for tokens. The cost is the memory side's throughput for about a billion 4-byte writes per call.

The atomics already are native relaxed `atomic_fadd` with no return value. Closing the gap needs fewer atomics, for example dQ in a separate pass, which is a change to the example's algorithm.

**dQ in its own kernel (2026-12-09).** `examples/flash_attention/example_mha_bwd_bhsd_split_dq.py` drops the atomics. Its main kernel computes only dK and dV. A second kernel gives each work-group 128 query rows, recomputes P and dS from Q, K, V and dO, and writes dQ once in the input dtype, so the dQ postprocess kernel goes away too. That is two more GEMMs per block pair. At 128x32 with 256 threads, B1 H32 S4096 D128, fp16, the main kernel goes from 20.9 ms (with the dQ GEMM and atomics) to 11.4 ms, and the dQ kernel takes 8.3 ms. The dQ kernel needs dS as a register operand of its last GEMM: staged through shared memory, as the original kernel stages dSᵀ, it takes 11.3 ms and the split loses. Full backward, Δ preprocess included, same run, ms (percent of SDPA backward):

| case | example_mha_bwd_bhsd (64x32/128) | same, 128x32/256 | split dQ, 128x32/256 |
| --- | --- | --- | --- |
| fp16 non-causal | 22.13 (77%) | 21.63 (79%) | 20.00 (85%) |
| bf16 non-causal | 23.16 (75%) | 22.55 (77%) | 20.50 (85%) |
| fp16 causal | 12.69 (147%) | 11.80 (158%) | 10.77 (174%) |
| bf16 causal | 13.65 (139%) | 12.78 (149%) | 11.48 (166%) |

Gradients match float32 SDPA as before (3e-4 relative in fp16, 2.4e-3 in bf16). Larger work-groups do not help the original kernel: 256x32 on 512 threads takes 33 ms, and 128x32 on 512 threads fails layout inference.

`example_mha_bwd_bshd_split_dq.py` is the same split in the bshd layout. `example_gqa_bwd_split_dq.py` also drops the dK/dV atomics (or per-group partial sums) of `example_gqa_bwd.py`: a dK/dV work-group takes one KV block of one KV head and runs a single pipelined loop over the query blocks of all `groups` query heads that share it, so dK and dV are summed in registers and written once. Full backward through the examples' autograd functions, B1 H32 S4096 D128 (GQA: 8 KV heads), 128x32 on 256 threads for both kernels, same run, ms (percent of SDPA backward), fp16 / bf16:

| case | original | split dQ |
| --- | --- | --- |
| bshd non-causal | 27.36 (66%) / 27.31 (68%) | 19.79 (92%) / 19.78 (94%) |
| bshd causal | 15.23 (130%) / 15.27 (131%) | 10.64 (186%) / 10.64 (188%) |
| GQA non-causal, atomics | 26.96 (70%) / 26.86 (71%) | 21.80 (86%) / 21.77 (88%) |
| GQA non-causal, partial sums | 31.02 (60%) / 30.91 (62%) | |
| GQA causal, atomics | 15.15 (134%) / 15.14 (136%) | 13.15 (154%) / 13.12 (157%) |
| GQA causal, partial sums | 17.09 (119%) / 17.05 (121%) | |

GQA gradients match float32 SDPA as closely as the atomic version's (3e-4 relative in fp16, 2.5e-3 in bf16); the partial-sum version's dK and dV are slightly worse, from rounding each partial to fp16.

`example_gqa_bwd_varlen_split_dq.py` does the same on packed variable-length sequences (the layout of `example_gqa_bwd_tma_reduce_varlen.py`, whose TMA reductions do not exist on XPU). Tiles may run past the end of a sequence: their scores are masked to zero, and only rows inside the sequence are stored, since the following rows belong to the next sequence. The dK/dV loop over the query heads of a KV head is nested, a serial loop over the heads around the pipelined loop over query blocks. A single loop over `groups * num_blocks`, as in the non-varlen example, needs a runtime division by the per-sequence `num_blocks` for the tile offsets, and the Q and dO tiles are then not loaded with block loads: 89.2 ms against 15.9 ms for the nested loop (B1 S4096 H32 D128, 8 KV heads, fp16). Full backward through the autograd functions, the varlen one with sequences of full length so that the shapes match, same run, ms (percent of SDPA backward), fp16 / bf16:

| case | non-varlen split dQ | varlen split dQ |
| --- | --- | --- |
| B1 S4096 D128, 8 KV heads, non-causal | 21.75 (86%) / 21.71 (88%) | 31.08 (60%) / 36.71 (52%) |
| B8 S1024 D128, 8 KV heads, non-causal | 10.86 (105%) / 10.90 (106%) | 18.45 (62%) / 20.84 (55%) |
| B1 S4096 D128, 8 KV heads, causal | 13.17 (154%) / 13.15 (156%) | 15.97 (127%) / 19.32 (106%) |
| B8 S1024 D128, 8 KV heads, causal | 7.40 (164%) / 7.41 (166%) | 11.92 (101%) / 14.04 (87%) |
| B1 S4096 D192/128, 2 KV heads, non-causal | | 57.67 (137%) / 67.33 (118%) |
| B1 S4096 D192/128, 2 KV heads, causal | | 28.40 (266%) / 35.31 (214%) |

The varlen backward includes unpadding dO and padding the gradients. Its kernels, at B1 S4096 D128 non-causal: dK/dV 16.1 ms (non-varlen 12.0), dQ 11.0 ms (9.6) in fp16; dK/dV 20.1 ms (11.8) and dQ 12.7 ms (9.6) in bf16. With the sequence offsets and lengths replaced by constants, the bf16 dK/dV kernel takes 11.5 ms; constant offsets alone give 18.5 ms and constant lengths alone 19.5 ms (measured before the guarded reads below, from 29.2 ms), so the rest of the bf16 gap is spread over the runtime bounds of the loads, the masks and the loop. The 256-register mode (already IGC's choice) changes nothing.

*Guarded direct reads (2026-12-09).* In the varlen dK/dV kernel the per-iteration lse and Δ rows `lse[bz, head, k * block_N : (k + 1) * block_N]` end at a block of a loop whose bound is read from `cu_seqlens`, so DirectGlobalReads could not prove them inside the tensor and kept the shared copies, with a barrier before and after each. The pass now also takes such a copy when only the end of the region is unproven. T.copy reads the elements past the tensor's end as zero, and so does each replacing read, `if_then_else(index < extent, element, 0)`. Copies that qualified before give the same code as before. In the examples the change reaches five kernels, timed with the guard path switched off and on (same run, ms):

| kernel | copies | guarded reads |
| --- | --- | --- |
| varlen GQA split dK/dV, B1 S4096 D128 bf16 | 29.2 | 20.1 |
| varlen GQA split dK/dV, same, fp16 | 15.9 | 16.1 |
| attention_sink gqa_sink_bwd_varlen (example main) | 8.15, 8.12 | 7.94, 8.13 |
| deepseek_v4 sparse_attn_fwd_sm90 (benchmark_fwd) | 0.477, 0.470 | 0.453, 0.460 |
| flash_decoding gqa_decode_varlen_logits, B8, fp16 (9 runs) | 1.716-1.791 | 1.734-1.819 |

The varlen dQ kernel reads its rows once per work-group, as does the decode kernel its 64-head `s_aux` row (of which only `valid_block_H` heads exist). The decode kernel loses 1-2% with it; the others gain or are unchanged.

**Rows read from global memory (2026-12-07).** Each iteration of the backward loop copies a 128-byte row of lse, and one of Δ, to shared memory before reading it element by element (`T.copy(lse[...], lse_shared)`). That costs a work-group barrier before each copy, so the previous iteration's reads finish, and one after it. The new pass `DirectGlobalReads` (`src/xpu/transform/direct_global_reads.cc`), run right after GemmGlobalOperands, replaces the reads with reads of the global row and drops the copy. Every sub-group reads the same few cache lines from L1. The backward loop goes from 4 to 2 barriers per iteration, and the kernel from 24.7 to 21.8 ms in fp16 and bf16 alike. The pass fires only when the buffer is at most 1 KB, is filled whole by one T.copy from a region provably starting inside the tensor (a region that may end past it is read with a guard, see *Guarded direct reads* below), and is otherwise only read element by element in the statements that follow, with nothing in between writing the source. A read as a tile-op operand, such as `T.copy(row, row_frag)`, keeps the buffer, and so does a read stored to another shared buffer. That store needs the same barriers, so nothing is saved, and in a `T.Pipelined` loop it would become a copy from global memory that PipelinePlanning puts in an earlier stage than the buffer's other writers (an in-place `T.cumsum`, for example), which it rejects. Forward attention and the GEMMs have no such rows, so their kernels are unchanged. The backward examples end to end, B1 H32 S4096 D128, same run, ms (percent of SDPA):

| example | fp16 before | fp16 after | bf16 before | bf16 after |
| --- | --- | --- | --- | --- |
| bhsd | 25.5 (68%) | 22.7 (77%) | 25.4 (70%) | 22.6 (79%) |
| bshd | 29.1 (63%) | 26.2 (71%) | 29.1 (65%) | 26.0 (73%) |
| GQA | 29.1 (65%) | 25.6 (74%) | 29.4 (66%) | 25.7 (75%) |
| bhsd, causal | 14.0 (135%) | 13.1 (145%) | 13.9 (139%) | 13.1 (148%) |
| bshd, causal | 16.3 (123%) | 15.1 (132%) | 16.1 (127%) | 15.1 (135%) |
| GQA, causal | 16.1 (126%) | 15.0 (136%) | 16.0 (130%) | 15.0 (139%) |

Errors against the fp32 reference are unchanged. Stall sampling (`unitrace --stall-sampling`), which would show the waiting instructions, hangs in `zeInit` on this driver: the Xe observation ioctl does not return.

**Why GQA forward trails MHA (2026-12-07).** `example_gqa_fwd_bshd` with 32 query heads and 8 K/V heads (groups=4) runs 5-8% slower than `example_mha_fwd_bshd`: 6.20 against 5.89 ms at 64x64/128, 5.76 against 5.33 ms at 128x128/256, fp16 and bf16 alike, B1 S4096 D128. The kernels are the same apart from the K/V head index and the K/V row pitch (2 KB with 8 heads, 8 KB with 32). The pitch is the cause, not the sharing of K/V between heads. Given 8 KB rows (K/V allocated with 32 heads, reading 8), the same GQA kernel takes 5.85 and 5.28 ms, faster than MHA. Pitch, same run, ms at 64x64/128 / 128x128/256 (fp16; bf16 within 1%):

| K/V row pitch | 512 B | 1 KB | 2 KB | 2.25 KB | 2.5 KB | 3 KB | 4 KB | 6 KB | 8 KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 64x64/128 | 5.85 | 6.03 | 6.20 | 6.27 | 6.28 | 6.13 | 6.08 | 6.27 | 5.85 |
| 128x128/256 | 5.49 | 5.67 | 5.76 | 6.07 | 6.22 | 6.20 | 5.50 | 6.25 | 5.28 |

(512 B and 1 KB are 2 and 4 K/V heads.) The counters do not change with the pitch: L1 hit rate 95-97%, 0.09 GB read from DRAM, the same sends. K and V each account for about half of the difference. None of the backend levers tried closes it: running the heads fastest instead of the sequence blocks (within 0.4%), reading K and V through SLM (2-4x slower), prefetch distance 0 or 2 (slower at both pitches, with the same gap). It is a memory-system effect of the address pattern, set by the caller's tensor layout.
SDPA is not slowed by the same layout: given the bshd tensors as transposed views, it runs within 1.5% of its time on bhsd tensors, with 8 K/V heads as with 32. sycl-tla's flash attention, which SDPA uses on XPU, has a GQA-fused scheduler (`XeFHMAIndividualTileScheduler` with `GqaFusion`) in which one work-group computes all the query heads that share a K/V head, so each K/V tile is loaded once for all of them. In TileLang that mapping is written in the kernel (`T.Kernel(..., heads, ...)` and `by // groups`), so it is a change to the example, not to the backend.

**Longest work-groups first (2026-12-07).** In causal forward attention the work-group of query block bx runs `ceildiv((bx + 1) * block_M, block_N)` iterations. Work-groups are dispatched in increasing block index, so the longest ones start last and run alone at the end of the kernel. The pass `LongestWorkGroupsFirst` (`src/xpu/transform/longest_work_groups_first.cc`), run after DirectGlobalReads, renumbers a block index from the other end (bx becomes N − 1 − bx throughout the kernel) when some loop's trip count provably grows from the first to the last block and none provably shrinks. Only the order of the independent work-groups changes. Of the examples, it changes the three causal forward kernels. The non-causal ones, the GEMMs and the backward kernels (whose causal loops shrink with the block index, so they already run longest first) keep their sources. `tl.xpu_longest_work_groups_first = False` turns it off. B1 H32 S4096 D128, same run, ms (percent of SDPA), off → default:

| causal forward | fp16 64x64/128 | fp16 128x128/256 | bf16 64x64/128 | bf16 128x128/256 |
| --- | --- | --- | --- | --- |
| bhsd | 3.78 → 3.57 (83 → 88%) | 3.62 → 3.54 (87 → 89%) | 3.71 → 3.56 (82 → 85%) | 3.61 → 3.54 (84 → 86%) |
| bshd | 3.83 → 3.58 (82 → 88%) | 3.68 → 3.65 (85 → 86%) | 3.77 → 3.57 (80 → 85%) | 3.67 → 3.65 (83 → 83%) |
| GQA | 3.98 → 3.70 (79 → 85%) | 3.82 → 3.75 (82 → 83%) | 3.90 → 3.69 (77 → 82%) | 3.82 → 3.76 (79 → 80%) |

At 128x64/256 (not an example tile) it is +8-9%.

**Sub-group split for row-major B (2026-12-07).** At `examples/gemm`'s tile, 128x128x32/128, the GEMM with B row-major ran at 77-79% of torch (4096³), against 87-88% with B transposed. The Square policy splits the 8 sub-groups 2x4, so each owns 64x32 of the tile. That split is the best or tied in every measured case with B transposed, and with B row-major when 2 work-groups share an Xe core (256x128/256, 128x256/256: 90-96%). With B row-major and 4 or more work-groups per core, giving each sub-group whole rows of the tile (8x1, 16x128 each) is faster on tall tiles; it is slower on 64-row tiles, and with B transposed (53-54% at 128x128). The DPAS order within a sub-group (A or B tiles outer) and splitting the B VNNI load into one-block loads (11-35% slower) did not help, and neither did a larger prefetch distance. `GemmXPUDpas._warp_partition` (`tilelang/xpu/op/gemm/gemm_dpas.py`) now uses whole rows for the Square policy when B is a row-major global operand, the tile has at least 128 rows and is no wider than tall, and 4 or more work-groups share a core. FullRow, FullCol, B transposed, B in shared memory or registers, and other tiles keep the policy's split; so do all attention example kernels (their sources are unchanged). The split code shared with other targets is not changed. B row-major, same run, ms (percent of torch), before → after:

| GEMM | fp16 | bf16 |
| --- | --- | --- |
| 4096³ 128x128x32/128 | 1.88 → 1.72 (79 → 87%) | 1.99 → 1.65 (77 → 93%) |
| 4096³ 128x64x32/64 | 2.62 → 2.30 (57 → 65%) | 2.62 → 2.41 (59 → 64%) |
| 4096³ 128x64x32/128 | 2.46 → 2.37 (60 → 63%) | 2.46 → 2.38 (62 → 65%) |
| 4096³ 128x128x64/128 | 2.17 → 2.17 (68 → 69%) | 2.13 → 2.14 (72 → 72%) |
| 2048³ 128x128x32/128 | 0.238 → 0.239 (90%) | 0.235 → 0.235 (91%) |
| 1024³ 128x128x32/128 | 0.032 → 0.033 (94 → 93%) | 0.032 → 0.032 (97%) |

**Row splits shared between GEMMs (2026-12-08).** The Square policy picks each GEMM's split from its own M x N, so two GEMMs with the same M can spread their rows over the sub-groups differently: on 8 sub-groups, 64x64 splits 2x4 and 64x32 splits 4x2 (the only splits a 64x32 tile allows are 4x2 and 8x1). Fragments derived from both, such as their row sums, then hold each row on different threads, and a `T.Parallel` loop reading them together has no layout ("no available layout found"). `examples/gdn` `tilelang_wy_fast_bwd` with `block_DK=64`, `block_DV=32` is such a kernel. When layout inference fails, the XPU pipeline (`_infer_layouts` in `tilelang/xpu/pipeline.py`) retries it once after `GemmFullRowSplits` (`src/xpu/transform/gemm_full_row_splits.cc`) marks every Square-policy GEMM with `xpu_full_row_split`. `GemmXPUDpas._warp_partition` then gives each sub-group whole rows wherever the tile has 8 rows per sub-group, so GEMMs with the same M agree. If the retry fails too, the original error is raised. Kernels whose layouts infer at the first attempt keep their splits, so no measured kernel changes. A rule giving the same split to every GEMM (CUDA's Square heuristic, in DPAS units) was rejected: it changes the split of nearly every tuned tile, 256x256 on 16 sub-groups from 4x4 to 8x2 for example.

**Row splits shared between GEMMs of any policy (2026-12-11).** The retry above covered only Square GEMMs and only "no available layout found". sglang's DSA kernels hit the same problem with other policies and a different error, "Layout infer conflict between m_i and alpha":
- FullCol: on 16 sub-groups, a 64x64 S = Q K^T (4 column tiles) splits 4x4 without copies while the 64x512 O += P V splits 1x16.
- Mixed policies: a 16-row decode tile on 8 sub-groups has Square score GEMMs and a FullCol tail GEMM accumulating into the same S.

The pipeline now also retries on "Layout infer conflict between", and `GemmFullRowSplits` marks GEMMs of every policy. With the mark, `_warp_partition` uses one rule for all of them: as many sub-groups along M as its row tiles allow, the rest along N, repeating column tiles when needed. The row split then depends on M only, so GEMMs sharing rows or an accumulator agree. For 64 rows on 16 sub-groups this gives 8x2 for both GEMMs, without copies. With the old rule, whole rows (M % (8 x sub-groups) == 0) gave the same split, so the gdn case is unchanged. sglang's DSA bf16 sparse attention then runs with its CUDA config (256 threads) and the fp8 decode partial with `block_I=32`, 128 threads, where both previously needed `threads <= block_I`.

**fp8 GEMMs unpipelined by default (2026-12-11).** fp8 operands are converted to fp16 with ALU instructions (BMG has no fp8 DPAS), which bounds these GEMMs, and DPAS software pipelining adds a second set of staging and converted arrays to that work. Warmed medians, B60, 4096 x 4096 x 7168, bf16 output, TFLOPS, pipelining off / on:

| Tile (per sub-group) | e4m3 | e5m2 |
| --- | --- | --- |
| 128x128x64, 256 threads (32x32) | 25.4 / 17.1 | 82.5 / 82.3 |
| 128x128x128, 256 threads (32x32) | 25.4 / 17.2 | 80.9 / 75.5 |
| 256x128x64, 512 threads (32x32) | 25.4 / 17.2 | 82.3 / 82.5 |
| 128x128x64, 128 threads (64x32, spills) | 22.2 / 23.1 | 75.2 / 56.6 |
| 256x128x64, 256 threads (64x32, spills) | 22.2 / 23.6 | 73.8 / 57.8 |
| 256x256x64, 512 threads (64x32, spills) | 22.4 / 24.0 | 77.2 / 59.4 |

Unset, `tl.xpu_dpas_software_pipeline` now leaves fp8 GEMMs unpipelined: it loses at most 7%, on tiles that spill either way, and avoids losses of up to 32% (e4m3) and 25% (e5m2). fp4 operands, also converted, are unchanged (not measured). sglang's DeepSeek block-scaled fp8 GEMM (128x128x128 tiles, a second fp32 accumulator for the per-block scales) spills 9 KB at its 128 threads, both accumulators taking the whole 256-register file, and runs at 12.7 TFLOPS (bf16 output) / 10.0 (fp16); at 256 threads it was pipelined by default and spilled 8 KB (9.3), and now runs unspilled at 15.9 for both outputs.

**e4m3 conversion without the multiply (2026-12-12).** e4m3 to fp16 takes shifts and masks that move the sign, exponent and mantissa into place and a half multiply by 256 that fixes the exponent bias. The IGC dump of a 128x128x64 kernel on 256 threads shows 869 instructions per 16 DPAS in the K loop, 54 per DPAS (e5m2: 13.7), of which 128 are the `mul :hf` multiplies and about 250 movs that split the strided halves; a DPAS takes about 16 cycles per EU, so the loop is ALU-bound. Without the multiply the bits are exactly the e4m3 value / 256 for every code: normal values become fp16 normals, e4m3 subnormals become fp16 subnormals, which DPAS keeps (checked), and NaN is kept by a carry term. The products are then 2^-16 too small, so `GemmDPAS` scales the accumulator by 2^-16 before the GEMM's K steps (not with `clear_accum`) and by 2^16 after them; both scalings are exact, so results are bit-identical to the multiplying path (checked for fp32, bf16 and fp16 outputs and several tiles; a test covers every e4m3 code across accumulating calls). Any accumulator multiply next to the K loop makes IGC keep a second copy of the accumulator when registers are tight: with 128 values per lane (64x32 per sub-group) the kernel spills 8-12 KB and drops from 22.2 to 7.3 TFLOPS, whether the scaling is before, after or split across branches. The cheaper conversion is therefore used only with at most 64 accumulator values per lane (`UNSCALED_E4M3_MAX_ACCUMULATOR`, 32x32 per sub-group). Warmed medians, B60, 4096 x 4096 x 7168, bf16 output, TFLOPS before / after: 128x128x64 and 128x128x128 on 256 threads and 256x128x64 on 512 threads go from 25.3-25.4 to 37.2-38.3, 128x128x32 on 256 threads runs at 35.2, and 64x32 tiles are unchanged (21.8-22.4). sglang's DeepSeek block-scaled fp8 GEMM, which applies its scales through a second accumulator in the kernel, goes from 15.9 to 25.7 at 256 threads (bf16 and fp16 output) and is unchanged at its own 128 threads (64x32 per sub-group). `T.gemm_blockscaled` keeps the multiplying conversion. Pipelining loses more than before with the cheaper conversion (37.2 to 20.2, 38.3 to 11.3), so the unpipelined default stays. BMG has no fp8 conversion instructions; Xe3P's (`ConvertE4M3ToFP16EXT`, used by Intel's Triton from that architecture on) would replace the sequence on CRI if it has them.

**Correctly rounded fp32 division and square root (2026-12-11).** icpx's default `-fp-model=fast` keeps `/` and `sqrt` exact in the SPIR-V only with `-foffload-fp32-prec-div` / `-foffload-fp32-prec-sqrt`, and IGC's native build ignores those unless ocloc gets `-cl-fp32-correctly-rounded-divide-sqrt`; without both, `/` was off by an ulp for 29% of random inputs and sqrt for 8%. CUDA rounds both correctly unless `--use_fast_math`, so XPU now passes both sets unless `tl.enable_fast_math` is on. A SPIR-V module (no `arch`) is built by the driver when it loads, so the module records the driver build options and saves them with its bytes. The cache stamp gains `xpu_fp32_div_sqrt`. Cost, B60, warmed medians: flash attention forward (B8 H16 S4096 D128, 128x128, 2 stages, 256 threads) goes from 53.4 to 52.6 TFLOPS non-causal and 41.6 to 40.8 causal, the same in fp16 and bf16; sglang's act_quant (bf16 4096x16384, a division per element) from 234 to 199 GB/s.

**Division by a constant (2026-12-12).** The exact-division flags above make every `fdiv` correctly rounded, but icpx's fast model still allows reciprocal math, so `x / 448.0f` was compiled as `x * (1 / 448.0f)`: off by an ulp for about half of inputs (CUDA without `--use_fast_math` keeps the division). TileKernels' per-token, per-block and per-channel casts compute the scale as `amax / 448` and compare it bit for bit with torch, and failed 733 cases with `round_sf=False` for this. icpx now also gets `-fno-reciprocal-math` unless `tl.enable_fast_math` is on (stamp `exact-unless-fast-math-v2`). LLVM still multiplies by exact reciprocals (powers of two), which needs no flag.

**No reassociation (2026-12-12).** icpx's default fast model also allows reassociation, which nvcc never does without `--use_fast_math`. `(x + 1e8f) + -1e8f` compiled to `x` for every input, and TileKernels' `engram_gate_fwd` gave outputs one bf16 ulp apart between its `save_for_backward` variants: the generated SYCL differed only by the extra stores, but IGC reassociated the two differently. `-fno-associative-math` is now passed unless `tl.enable_fast_math` is on (stamp `exact-unless-fast-math-v3`); the variants then match bit for bit and all 24 cases pass. Warmed medians on B60 showed no cost: fp16/bf16 GEMM 2048-8192 and e4m3 GEMM 4096 at ratios 0.997-1.000, add/softmax/rmsnorm/rowmax/quant/transpose in fp16 and bf16 at 0.998-1.001, and the 24 `engram_gate_fwd` benchmarks at a median of 1.000.

The IR without reassociation triggers the IGC sub-group max miscompile described above in a kernel without barriers: the global-operand causal attention of `test_xpu_causal_attention_small_spill` came out wrong after its first 32-row K/V tile (rows 32-127, error about 1.0, no spill) once icpx kept `a*s - m*s` as two multiplies instead of `(a - m)*s`. The broadcast of the reduction's result avoids it, so `TL_XPU_BROADCAST_SUBGROUP_MAX` is now also defined for every kernel built without fast math. That costs attention without fast math 4-17% (B60, warmed medians, causal S=8192 D=128: global operands fp16 51.7 -> 43.1 TFLOPS, bf16 43.7 -> 41.9; shared operands, 2 stages, fp16 27.6 -> 24.2, bf16 27.0 -> 24.2); fast-math kernels, such as the flash-attention examples, keep both reassociation and the plain reduction. A butterfly of `permute_group_by_xor` steps also avoids both miscompiles but is slower (36.5 / 20.9 TFLOPS fp16).

**Deterministic rsqrt (2026-12-12).** Without reassociation TileKernels' `mhc/test_pre_big_fuse` (fused kernel against its unfused parts, compared bit for bit) failed 12/12: the sums matched the source order exactly, but `rsqrt(sum / n + eps)` differed by an ulp. Both kernels passed IGC the same `__spirv_ocl_rsqrtf` (the `native` one too); IGC expands it into `sqrt` and an approximate `1 / x` and fuses the pair into `math.rsqt` only when both stay in one basic block. In the standalone RMSNorm kernel a `tid == 0` store of the raw sum made IGC duplicate the sqrt into two predecessors, so the divide came after a phi and was emitted as `math.sqt` + `math.inv`. Without fast math the icpx flags now define `TL_XPU_EXACT_RSQRT`, and `tl::rsqrt` is `1 / sycl::sqrt(x)` from the correctly rounded sqrt and divide (stamp `exact-unless-fast-math-v4`). On 16M inputs on B60 it is within 1.49 ulp (mean 0.35, 74% correctly rounded) against 0.98 ulp for the fused `math.rsqt`; correctly rounded sqrt plus the hardware reciprocal would be 1.88 ulp. Elementwise rsqrt is memory-bound and unchanged (fp32 1329 us, fp16/bf16 844/836 us vs 938/934 us at 2^26), while 64 dependent rsqrts per element go from 383 to 3051 us; `T.ieee_frsqrt` (0.5 ulp) was 5.5x slower even elementwise. Fast math keeps `sycl::rsqrt`.

**FullRow and FullCol splits (2026-12-08).** When a FullRow tile has fewer 8-row DPAS tiles than sub-groups, the XPU split used to fall back to the most square per-sub-group tile, which depends on N as well. `examples/deepseek_v32` `sparse_mla_fwd` with 64 threads (4 sub-groups) has a 16x32 S = Q·Kᵀ and a 16x512 O += P·V. These split 2x2 and 1x4, so the rescale factor, laid out by the 16x512 loop, could not be computed from the 16x32 row maxima ("Layout infer conflict between m_i_prev and alpha"). `ComputeDpasWarpPartition` (`src/xpu/op/gemm.cc`) now takes as many splits along M (FullRow) or N (FullCol) as the tile allows, as the CUDA and ROCm partitions do, so the split depends on that dimension only. Only tiles that cannot give every sub-group whole rows (columns) change. Run over the XPU tests and every example, only the new regression test and sparse_mla_fwd have such GEMMs, so no measured kernel changes.

**Replicated DPAS tiles (2026-12-10).** With more sub-groups than DPAS tiles, a GEMM used FMA, whose round-robin layout matches no DPAS layout. `examples/dsa_sparse_finetune` `sparse_mla_fwd` with 16 heads and its default 128 threads (8 sub-groups) has a 16x32 S, 4 tiles, beside a 16x512 O: S took FMA, O took DPAS, and the row maxima conflicted with O's rows ("Layout infer conflict between m_i and alpha"). CUDA meets the same limit one step later, since its 16-row warp tiles fit 16x32 on 4 warps and 256 threads fail. `ComputeDpasWarpPartition` may now return a split larger than the tile count along a dimension, a multiple of it: sub-group (wm, wn) computes tile (wm mod tiles_m, wn mod tiles_n), and `DpasIntrinEmitter` makes C a fragment replicated over those copies. The sub-group numbering (w = wm + m_warp × wn) is the one an exact split uses, so a FullRow S split 2x4 over 2x2 tiles holds each row on the same threads as O, split 2x4 too. Splits without copies come first, so every kernel that had one keeps it; then the split with the fewest copies, by the policy's order. `CanUseDpas` accepts a GEMM when some split exists. Replicated fragments are safe for the operations that follow: reductions combine only threads that differ in the reduced index, and stores from a replicated loop are guarded to one copy (`ParallelOpNode::BuildReplicationGuardsIfNeeded`). The tests check row sums against torch and an atomic add out of a C held four times. sparse_mla_fwd at H = 16 now runs at 64, 128 and 256 threads with the same results (lse within 5e-7), and `dsa.py` runs; its backward added into an uninitialized dKV (`T.empty`), now zeroed by the interface, as in `examples/deepseek_v32`.

**Thread allreduce with sub-group shuffles (2026-12-08).** `T.tvm_thread_allreduce` (written by hand in `examples/dequantize_gemm` `example_dequant_gemv_fp16xint4`, for example) took the shared-memory tree of `LowerThreadAllreduce` on XPU, which was not on its target list. That tree finishes inside `if lane < half_sub_group` with sub-group barriers, and ThreadSync then rejected the kernel ("Cannot lower a required shared-memory sync inside the then branch"), at 16 and at 32 lanes. XPU now takes the shuffle path, like CUDA: `IsWarpReduction` accepts `xpu`, without lane masks (SYCL sub-group shuffles take none), and `intrin_rule_xpu.cc` lowers `tvm_warp_shuffle{,_down,_up}` to `tl::shfl{,_down,_up}` and `tvm_warp_activemask` to `tl::activemask`. A reduction over several sub-groups requires at most one value per lane in the second round, that is at most `warp_size²` threads; the pass checked that through `max_num_threads <= warp_size²`, which holds on CUDA (1024 = 32²) but not with 16 lanes, so it now also accepts reductions of at most `warp_size²` threads. CUDA, ROCm and Metal choose as before. The example test itself still fails on XPU: its default `fast_decoding=True` decodes int4 with CUDA LOP3 PTX. With `fast_decoding=False` the GEMV is correct at 16 and 32 lanes for 16 to 128 reduce threads.

**Sub-group size 32 by default for kernels without GEMMs (2026-12-12).** The per-kernel choice the 2026-12-07 note below ruled out is made after `MaterializeKernelLaunch`, before layout inference: `_choose_sub_group_size` (`tilelang/xpu/pipeline.py`) rebinds a kernel's `target` attribute with `thread_warp_size=32` when it calls no GEMM, MMA, DPAS or 2D block I/O operation and its thread count is a multiple of 32, and the passes and the codegen (`GenerateSYCLSource` now reads the kernel's own target) follow it. `tl.xpu_auto_sub_group_size=False` keeps 16; a target of 32 still applies to every kernel. A target that says 16 cannot be told from the default, so it does not keep 16. TileKernels, CUDA-written, is why: its `moe_topk_gate` forward and backward and `norm_forward` reduce with `T.shfl_xor` over 32 lanes (rejected at 16, 1,856 failing cases), and `engram_gate_fwd` computes `warp_idx = tid // 32`, `lane_idx = tid % 32` beside a `T.warp_reduce_sum` over the hardware sub-group, which at 16 summed half of each "warp" without any error (78% of outputs wrong). With the default they pass, 2,516 cases more (norm_backward 0 to 480). The XPU tests and all 232 examples pass; 12 tests that asserted the 16-lane default now name it. Measured on one B60, warmed medians, 16 / 32 lanes, the outputs bit-identical, time ratio 32/16 fp16, bf16: add 8192² 1.02, 0.97; row softmax 16384x4096 0.99, 0.93; RMSNorm 1.00, 1.00; row absmax 0.95, 0.98; per-row e4m3 quantization 0.95, 0.95; 64x64 transpose through SLM 0.92, 0.92.

**Sub-group size 32, opt-in (2026-12-07).** Kernels are compiled with 16-lane sub-groups, which DPAS and 2D block I/O require. Xe2 also runs 32-lane sub-groups, and Intel's Triton backend uses them for modules without DPAS-able dots. The target attribute `thread_warp_size` now selects 32 (`{"kind": "xpu", "arch": "bmg", "thread_warp_size": 32}`; any other value than 16 or 32 is rejected). The codegen then emits `sub_group_size<32>` and defines `TL_XPU_SUB_GROUP_SIZE`, which the reduce, scan and warp templates read. `T.gemm` falls back to FMA at 32, so attention, whose row statistics cannot follow the FMA output layout, fails layout inference, and GEMM kernels should stay at 16. The default stays 16, because a per-kernel choice would have to be made before layout inference, which reads the size from the target. The XPU tests all pass with 32 forced on every target, apart from DPAS and block-I/O source checks and the GEMM kernels just described, and the shared `warp_reduce` tests, written for 32 lanes, pass at 32.

Measured on one B60, warmed, median of five rounds, same run, µs (torch alongside):

| Kernel | dtype | torch | 16 lanes | 32 lanes |
| --- | --- | --- | --- | --- |
| add, 64M elements | fp16 | 678 | 678 | 680 |
| | bf16 | 676 | 744 | 678 |
| softmax over rows, 16384x4096 (2 rows / 256 work-items) | fp16 | 682 | 748 | 687 |
| | bf16 | 731 | 744 | 688 |
| RMSNorm, 16384x4096 | fp16 | 684 | 679 | 684 |
| | bf16 | 689 | 680 | 683 |
| row sum to fp32, 16384x4096 | fp16 | — | 328 | 305 |
| | bf16 | — | 330 | 305 |
| `T.cumsum` along rows, 16384x1024 (4 rows / 128 work-items) | fp16 | 1065 | 1068 | 547 |
| | bf16 | 1075 | 1072 | 543 |

A scan runs one segment of sub-group width at a time, so 32 lanes halve its steps: cumsum is 1.95x faster. Reductions gain 8%, and softmax reaches torch. Bandwidth-bound kernels are unchanged, apart from the bf16 add, which runs at bandwidth at 32 but 10% below it at 16. (Torch's row sum is not comparable: it converts the input to fp32 first.)

**Named barriers for thread sub-ranges (2026-12-08).** When a fragment layout gives the data of a reduction to a range of work-items that does not start at 0, the lowering wraps the reduction in `if (first <= tid)`. Its steps across sub-groups, and ThreadSync's barrier between successive rows, then ran a work-group barrier the other work-items never reach. That is undefined in SYCL; on BMG the participants ran ahead and read partial sums, and `test_reduce_redux_layout_runtime[64-1-32]` (64 of 96 work-items) was wrong on every run, as was every other range tried that spans sub-groups. CUDA uses named barriers (`bar.sync id, threads`) here, and XPU now does the same with Xe2's, through IGC's OpenCL named barriers: `tl::make_named_barrier<threads>()` (`named_barrier_init` with the sub-group count) and `tl::named_barrier_wait` (`work_group_named_barrier`, fencing SLM, and global memory where the kernel's work-group barriers do), in `common.h`. The shared reduce lowering resolves the participating range when `Impl::UsesPartialBarrier` says so (by default when more than 32 threads reduce on a CUDA target with named barriers, as before; on XPU when more than a sub-group). `tl::AllReduce` takes the range as `thread_offset, all_threads`. IGC gives each `named_barrier_init` call its own hardware barrier, so the codegen makes the kernel's barriers once at kernel entry, one per reduction range and one per ThreadSync id, and passes them by variable: `tl::AllReduce<...>::run(..., barrier)` and, for ThreadSync's partial `tvm_storage_sync(scope, id, threads)`, `tl::named_barrier_wait(barrier)`. Every reduction over a range shares its barrier, as all the rows of an unrolled loop do; making one per call instead needed 128 in one shared reduce test. A work-group has 31 barriers and IGC crashed on a 32nd, so the codegen rejects a kernel that needs more with a `ValueError` (`test_xpu_named_barrier_limit`). A first version used `nbarrier.signal` / `nbarrier.wait` in inline vISA, as sycl-tla's `cute/arch/xe_named_barrier.hpp` does, with barriers reserved at kernel entry. IGC does not treat inline assembly as convergent: in `examples/deepseek_v32/topk_selector.py`, whose scan between named barriers has an `if` that diverges within a sub-group, it copied the barrier into both sides of the branch, the sub-group signaled twice, and the kernel hung. IGC's own named barriers are convergent (`test_xpu_named_barriers_around_divergent_code`). A named barrier counts sub-groups, so a range must start and end on sub-group boundaries; other ranges are rejected at compile time by the shared lowering, as on CUDA.

Reductions over the whole work-group use the named barrier too, since its count makes it equivalent there. That is faster on BMG: softmax over rows, whose reductions cross sub-groups, gains up to 15%. Attention's row statistics stay within a sub-group and have no such barrier; their source and time are unchanged. Same run, warmed, B60, ms, work-group barrier → named barrier:

| Kernel | fp16 | bf16 |
| --- | --- | --- |
| softmax 16384x4096, 1 row / 256 work-items | 0.687 → 0.679 | 0.681 → 0.675 |
| softmax, 2 rows / 256 | 0.749 → 0.699 | 0.744 → 0.694 |
| softmax, 4 rows / 128 | 0.725 → 0.698 | 0.729 → 0.697 |
| softmax, 8 rows / 256 | 0.976 → 0.840 | 0.992 → 0.842 |
| fwd bhsd attention 128x128/256, B1 H32 S4096 D128 | 5.284 → 5.272 | 5.280 → 5.280 |
| same, causal | 3.540 → 3.532 | 3.536 → 3.540 |

## 10. Risks & Open Questions

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **SYCL runtime ABI**: TileLang's runtime module links `libsycl`; PyTorch XPU wheels ship their own (`intel-sycl-rt`). Mismatched versions → two runtimes in-process or symbol clashes. | Medium (was High; P9 shows a single shared `libsycl.so.9` with torch 2.14 + oneAPI 2026.1) | Use Triton's approach (7.6): a separate, lazily loaded `libtilelang_xpu_rt.so` built against the libsycl PyTorch uses, found via `icpx` → `ONEAPI_ROOT` → the `intel-sycl-rt` wheel, linked with an rpath, and cached by libsycl dir and version. |
| **Stream exchange**: implicit capture verified with torch 2.14 on tvm-ffi 0.1.11, 0.1.12 and 0.1.16 (P8, P10). | Low | No pin change needed. Avoid `use_torch_stream()` below 0.1.16. The `wrap_callable` fallback is only for torch builds without the native exchange API (7.6). |
| **Device-link SPIR-V extensions**: DPAS, 2D block I/O and split barriers need `SPV_INTEL_*` extensions enabled in the SPIR-V translator, otherwise the builtins fail to compile or lower. | Medium | Pass `-Xspirv-translator -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate` in the build callback (sgl-kernel-xpu `cmake/BuildFlags.cmake:244-250`). |
| **CuTe/sycl-tla compile cost**: CuTe-heavy SYCL takes 30–90 s and several GiB of RAM per instance in sgl-kernel-xpu. | Medium | Do not build GEMM templates on sycl-tla by default; emit DPAS/2D-block intrinsics directly (Section 13.3). |
| **Runtime compiler availability**: `sycl-jit` may be missing from deployed runtimes. | Low | No longer on the default path: Build produces SPIR-V/zebin and the runtime only needs Level Zero (P6/P7). |
| **Compile latency** (~1.5 s per kernel, mostly `sycl.hpp` parsing) hurts autotuning. | Medium | Minimal preamble / precompiled header; disk cache; parallel compile in autotuner. Longer term, consider TIR → LLVM IR → SPIR-V in-process like Triton, which skips the C++ front end. |
| **Driver variance** (LTS vs rolling drivers, IGC versions) changes which SPIR-V builtins work. | Medium | Driver-version gates and Triton-style **SPIR-V probes** (`backend/spirv_probes.py`): compile a tiny module in a subprocess to check that an extension is accepted. |
| **DPAS emitter / layout work** is the bulk of performance engineering. | Medium | Mirror ROCm `MatrixCoreIntrinEmitter`; use Intel's SYCL CUTLASS port (sycl-tla) and oneDNN as reference for layouts/sequences; optional `3rdparty` dependency only if needed. |
| **Sub-group size 16** vs shared code assuming 32 (`gemm_layouts.cc` asserts `warp_m % 32`; thread-sync / cost-model defaults). | Low–Med | XPU GEMM uses its own layouts; always set `thread_warp_size`; audit with tests. |
| **Arch spread**: BMG (Xe2) and CRI (Xe3P) differ in register-file modes (CRI offers 128–512 GRF in Triton's `GRF_MODES`) and may differ in DPAS shapes. | Low (MVP is BMG) | `arch` attribute + per-arch tables; gate DPAS shapes and GRF modes per arch. |
| **CI hardware** | Low | Hardware-free codegen tests run everywhere; self-hosted B60 runner for execution tests. |

Open questions for the team:

1. Target name: `xpu` (matches PyTorch) vs `sycl` / `intel_gpu`. Recommendation: `xpu`.
2. Supported arches for v1: **BMG (Xe2) and CRI (Xe3P)** (both available to the team; see 7.8).
3. GEMM instruction wrappers: own SPIR-V-builtin wrappers vs. sycl-tla's instruction-level atoms (the way CUDA uses CuTe atoms; measured +0.5 s per kernel, 13.3). Decide in Phase 2 by benchmark.
4. Windows support (Arc on Windows) in scope?
5. Should the target kind and runtime later move into the TileLang TVM fork
   (https://github.com/TileLang/tvm) so XPU looks like CUDA/HIP there? v1
   keeps them in this repo (Ascend precedent). apache/tvm is not a target for
   these changes. tvm-ffi (https://github.com/apache/tvm-ffi) already
   supports XPU (#888, v0.1.16); the only upstream follow-up may be XPU in its
   fallback `CurrentWorkStream`.
6. Optional cleanup: raise the `apache-tvm-ffi` pin (pip and the TVM fork's nested submodule) to ≥ 0.1.16 for `use_torch_stream()` XPU support. Not required (P10).

---

## 11. Test Strategy

Hardware-free (runs in every CI job):

1. fresh-process `import tilelang` with no oneAPI / torch-xpu;
2. target normalization (`"xpu"`, dict, `Target`, invalid arch) and manifest registration (`testing/python/backend/test_tilelang_backend_module.py`);
3. lowering through `XPUPassPipelineBody` and unsupported-op diagnostics;
4. source-only codegen (`target.build.tilelang_xpu_without_compile`) with assertions on emitted SYCL (thread-index mapping, SLM, barriers, DPAS calls).

Hardware (`@tilelang.testing.requires_xpu`, `testing/python/xpu/`):

5. elementwise / copy / reduce / atomic / cumsum correctness;
6. FMA and DPAS GEMM across dtypes and transposes;
7. `tvm_ffi` smoke test incl. torch stream ordering, multi-device, cache reload;
8. examples (`gemm`, `elementwise`, `flash_attention`) and profiler/autotuner.

Shared tests on XPU (2026-12-08). Running the shared suite (`testing/python`, without `xpu` and `metal`) with `cuda` remapped to `xpu` and the generic "needs a CUDA / GPU runtime" skips lifted gives 3675 passed, 1385 failed, 2 errors and 2023 skipped of 7085. No failure is a wrong XPU result:

- 809 compile for a pinned CUDA target or arch (no CUDA GPU to detect one), so they fail before reaching what they test; 122 `pytest.raises(match=...)` checks are mostly among them. About 370 call CUDA-only passes (`tilelang.cuda._ffi_api.AnnotateDeviceBoundTmaCopies`, `MaterializeWSSchedule`, `AutoWarpSpecialization`, ...) or `target.build.tilelang_cuda*`. 57 are `T.gemm_sp`, 44 nvrtc / cython execution backends (XPU has only `tvm_ffi`).
- About 76 check CUDA source text (`__launch_bounds__`, `tl_int4_packed_load`, `__ballot_sync`, `__float22half2_rn`, the `half_t(...)` broadcast form) where the XPU kernel computes the same result through its own helpers; the int4 gather tests, for one, pass their data checks.
- 18 warp tests (`test_tilelang_language_get_warp_info`, `test_tilelang_language_warp_reduce`) assume 32-lane warps; XPU's default warp is its 16-lane sub-group (see the README), and the warp-reduce ones pass with `thread_warp_size=32`.
- 5 tests in `test_tilelang_language_func_attrs` expect callee-allocated outputs (the host code allocating `T.empty` / `out_idx` tensors), which XPU cannot use: PyTorch's DLPack allocator cannot create a kDLOneAPI tensor from a device id (`tilelang/xpu/execution_backend.py`).
- `test_constant_tir_comprehension_filter[cuda-*]` crashes its pytest-xdist worker. That is not XPU-specific: on any backend, a failing test parametrized with a TVM expression (`T.int32(0)`, `tirx.IntImm`) segfaults in `TVMFFIObjectDecRef` under xdist with the default long tracebacks, and fails normally serially or with `--tb=short`. Here the failure is the CUDA-arch error above.
- `test_gemm_i8i8i32_nt` / `_tn` (counted above as failing) pass since their reference casts the product to int8 through int32: torch's float to int8 cast saturates on XPU and wraps on CPU.

---

## 12. Lessons from Intel's Triton Backend

[intel/intel-xpu-backend-for-triton](https://github.com/intel/intel-xpu-backend-for-triton)
is Intel's production Triton backend for the same GPUs. A local read-only
clone is at `/data2/jvarma/upstream/intel-xpu-backend-for-triton`, studied at
commit `68728b9`; all paths below are under `third_party/intel/`. It is
**MIT-licensed**, so code may be borrowed if the copyright and permission
notice are kept. A few files (e.g. `backend/arch_parser.c`) are Apache-2.0
WITH LLVM-exception.

### 12.1 Triton's pipeline vs. TileLang's

```mermaid
flowchart LR
    subgraph TR["Intel Triton"]
        t1[TTIR] --> t2["TTGIR<br/>AccelerateMatmul (DPAS)<br/>MaterializeBlockPointer<br/>Pipeline (prefetch)"] --> t3["LLVM IR<br/>2D block loads, SLM, TritonGEN→SPIR-V builtins"] --> t4["SPIR-V<br/>(in-process translator)"] --> t5["zebin (ocloc, optional)"] --> t6["L0 zeModuleCreate → sycl::kernel<br/>launch on torch queue"]
    end
    subgraph TL["TileLang XPU (proposed)"]
        l1["TIR + tile ops"] --> l2["XPU PassPipeline<br/>LayoutInference / LowerTileOp (DPAS, block IO)"] --> l3["SYCL C++<br/>(CodeGenTileLangXPU)"] --> l4["SPIR-V<br/>(icpx -fsycl-device-only)"] --> l5["zebin (ocloc, optional)"] --> l6["L0 zeModuleCreate → sycl::kernel<br/>launch on torch queue"]
    end
```

From SPIR-V onward the two flows are identical. TileLang differs only in how
SPIR-V is produced: from SYCL C++ through icpx, rather than in-process from
LLVM IR.

### 12.2 What we adopt

| Topic | Triton implementation | Adopted in this design |
| --- | --- | --- |
| Kernel load | `zeModuleCreate` (SPIR-V or native) → `make_kernel_bundle`/`make_kernel` (`backend/driver.c:610-830`) | 7.6 `XPUModuleNode` (verified P6/P7) |
| Launch | `set_arg` per arg, dyn SLM as `local_accessor`, `nd_range` reversed dims, optional event-less `syclex::nd_launch` (`driver.c:1304-1407`) | 7.6 |
| PyTorch queue | `torch._C._xpu_getCurrentRawStream` → `sycl::queue*` (`driver.py:883`) | 7.6 `wrap_callable` fallback |
| SYCL ABI | launcher built against libsycl found via icpx / `ONEAPI_ROOT` / `intel-sycl-rt` wheel, rpath, hash-cached (`driver.py:146-220, 482-520`) | 7.6 `libtilelang_xpu_rt.so` |
| Arch detection | `torch.xpu.get_device_capability()` + `architecture` enum → ocloc name (`arch_parser.c`), CL-extension checks (`extension_utils.py:78`) | 7.2 |
| Driver gates and probes | `has_spirv_2d_block_io` (≥ build 39122), `spirv_probes.py` subprocess probes | 7.2, Section 10 |
| GRF mode | default 128 regs; rebuild with 256 on spill ≥ 1 KiB per thread (`compiler.py:885-914`, `driver.c:669-800`) | 7.5, 7.6 |
| Sub-group size | 16 if DPAS-able, else 32 (`TritonAnnotateModule.cpp:137`) | 7.5 |
| DPAS | `DpasEncodingAttr`, `__spirv_SubgroupMatrixMultiplyAccumulateINTEL` | 7.7 |
| 2D block I/O | `2Dblockload/store/prefetch` and their constraints | 7.7 |
| Pipelining | prefetch-ahead plus direct-to-register loads, optional split barriers | 7.4 |
| Reductions | SPIR-V `GroupNonUniform*`, shuffle-tree fallback | 7.5 |

### 12.3 What we deliberately do differently

- **Source language.** Triton generates LLVM IR and translates it to SPIR-V
  in-process. TileLang's backends are all C-like source codegens built on
  `CodeGenTileLangCBase`, so emitting SYCL C++ fits the repo and keeps
  generated kernels readable (`kernel.get_kernel_source()`). The cost is about
  1.5 s per compile in the icpx front end. A later optimisation could emit
  LLVM IR from TIR through TVM's LLVM codegen and translate it to SPIR-V.
- **SLM.** TileLang's programming model makes `T.alloc_shared` explicit, so
  the MVP keeps SLM staging. Triton's register-direct loading is the Phase 3
  optimisation in 7.4.
- **Execution.** There is no new launcher or adapter. The shared `tvm_ffi`
  execution backend drives `XPUModuleNode`, as the backend architecture
  requires.

## 13. Lessons from sgl-kernel-xpu

[sgl-project/sgl-kernel-xpu](https://github.com/sgl-project/sgl-kernel-xpu)
contains SGLang's hand-written SYCL kernels for Intel GPUs: GEMM, grouped
GEMM, MoE, FMHA, MLA, norms, sampling. It ships as a PyTorch XPU extension. A
local clone is at `/data2/jvarma/upstream/sgl-kernel-xpu`, studied at commit
`e2efd03`. It is **MIT-licensed**; some files carry Intel BSD-3-Clause
headers. Triton shows how a compiler drives these GPUs; this repo shows how
production SYCL C++ for BMG is written and built, which is the source form
TileLang will emit.

### 13.1 Build and ABI

- **AOT for one arch per build:** `-fsycl-targets=spir64_gen -Xs "-device bmg"`.
  The arch comes from `DPCPP_SYCL_TARGET` or is auto-detected from Level Zero
  `ipVersion` (`(ip >> 22) & 0x3FF`: 20 = Xe2/BMG, 35 = Xe3P/CRI;
  `cmake/DeviceDetection.cmake:335-447`). TileLang's detector can use the same
  probe when torch is absent.
- **ABI:** each library links torch's own `libsycl` with an rpath and receives
  the queue as `void*` (`python/sgl_kernel/jit/compiler.py:128-163`). That
  matches the `libtilelang_xpu_rt.so` plan in 7.6. They pin
  `torch==2.14.0` with oneAPI 2026.1.3 (`Dockerfile.xpu_kernel`), which is a
  useful known-good pair for Phase 0.
- **Two runtime JIT paths, both icpx → `.so` → `dlopen`:**
  - C++: `src/jit/sycl_template_jit.cpp` keeps a hash cache in
    `~/.cache/sgl_kernel/cxx_jit`, writes results with an atomic rename, and
    retries on transient ocloc failures.
  - Python: `python/sgl_kernel/jit/compiler.py` passes
    `torch.xpu.current_stream().sycl_queue` through ctypes.
  - Neither uses Level Zero module loading. That approach suits fixed kernels
    with host-side launchers, but TileLang already has a host codegen, so
    loading device-only SPIR-V/zebin through `XPUModuleNode` stays the
    default. TileLang will not add an icpx → `.so` (cython-style) execution
    path for XPU (decision: `tvm_ffi` only).

### 13.2 Idioms to reuse in `src/tl_templates/xpu/`

| Need | sgl-kernel-xpu idiom |
| --- | --- |
| sub-group size | mostly `[[sycl::reqd_sub_group_size(16)]]`; 32 for TopK/sampling-style kernels, which matches the default-16 plan |
| reductions | `sycl::reduce_over_group`, butterflies with `permute_group_by_xor`, `select_from_group`, `group_broadcast`, group scans |
| SLM | `sycl::local_accessor` plus `get_multi_ptr<decorated::no>()`, or `work_group_scratch_size` (dynamic) |
| atomics | `sycl::atomic_ref<T, relaxed, device / work_group>` |
| vector access | `sycl::vec<T, N>` or an `aligned_vector<T, N>` reinterpret (`include/sgl_kernel/jit_kernel/memory.hpp:33`) |
| per-kernel tuning | `syclex::properties{sub_group_size<16>, intelex::grf_size<256>}` |
| raw block I/O | `__builtin_IB_subgroup_block_read_flat_*`, `__spirv_SubgroupBlockReadINTEL` |

### 13.3 GEMM: sycl-tla (CuTe) vs. emitted intrinsics

sgl-kernel-xpu builds its GEMM and attention kernels on
[intel/sycl-tla](https://github.com/intel/sycl-tla), Intel's CUTLASS/CuTe port,
pinned at `7b56b93`:

- MMA atoms: `MMA_Atom<XE_DPAS_TT<8, float, bf16 | half>>`;
- copies: `make_block_2d_copy_A/B/C`, `make_block_2d_prefetch`, `XE_LOAD_2D`;
- mainloop: prefetch 3 stages ahead, block copy, reorder into the MMA fragment,
  `cute::gemm`, then split `barrier_arrive` / `barrier_wait`
  (`src/sycl/kernels/moe/xe20/bf16/moe_mainloop.hpp:184-223`).

This is what TileLang's CUDA backend does with CuTe in `src/tl_templates/cuda`,
so building `tl_templates/xpu/gemm.h` on sycl-tla is the closest analogue.
The cost is **30–90 s and several GiB of RAM per compiled instance**
(`src/jit/sycl_template_jit.cpp:344`), which is unacceptable for TileLang's
JIT and autotuning loop. Recommendation:

- **Default:** a Python DPAS emitter producing `tl.xpu_dpas` / block-I/O
  builtins, lowered straight to `__spirv_*INTEL` calls (Triton's approach,
  Section 12). This compiles in seconds.
- **Reference:** use sycl-tla's atoms and the mainloop above as the
  correctness and performance oracle for layouts, VNNI transforms and prefetch
  distances. Optionally add an opt-in `xpu.sycl_tla` GEMM implementation later,
  which answers open question 3.

**How CUDA uses CUTLASS, and the measured XPU equivalent.** TileLang's CUDA
backend uses CUTLASS only at the **instruction level**: single-instruction
MMA wrappers such as `cute::SM80_16x8x16_F32F16F16F32_TN` from
`cute/arch/mma_sm80.hpp` (`src/tl_templates/cuda/instruction/mma.h`), plus
numeric types (`cutlass/bfloat16.h`, `float8.h`). Tiling, layouts, pipelining
and the mainloop are TileLang's own. The XPU analogue is sycl-tla's
instruction-level headers: `cute/arch/mma_xe.hpp` (`XE_DPAS_TT`, scaled
`XE_BDPAS_TT`) and `cute/arch/copy_xe_2d.hpp` (`XE_LOAD_2D` and friends).
They are written as **inline vISA assembly**, not SPIR-V builtins, and are
not self-contained (they need `cute/int_tuple.hpp`). Measured device-only
compile of one small kernel on this machine (sycl-tla `8da17e5`, local clone
`/data2/jvarma/upstream/sycl-tla`):

| Variant | icpx → SPIR-V | Peak RAM |
| --- | --- | --- |
| plain SYCL kernel | 1.4 s | 245 MB |
| + `XE_DPAS_TT` atom (minimal deps) | 1.9 s | 320 MB |
| + full `cute/tensor.hpp` | 2.65 s | 400 MB |

Using the atoms the way CUDA uses CuTe atoms is therefore affordable
(+0.5 s per kernel). Phase 2 should benchmark both and decide (open
question 3), behind one `tl::xpu::dpas` / `tl::xpu::block_load_2d`
template API so the codegen does not change:

- **(a) own wrappers** over `__spirv_*INTEL` builtins, as in Triton: no
  dependency and the fastest compile;
- **(b) sycl-tla atoms:** parity with how CUDA uses CUTLASS, Intel-maintained
  coverage of dtypes and CRI variants, at the cost of vISA asm, a submodule
  and the extra compile time.

### 13.4 Starting tile configurations for BMG (Xe2)

These come from sgl-kernel-xpu's tuned instances (`src/GroupGemmXe20.cmake:28-45`,
`src/sycl/kernels/flash_attention_v2/xe20/fmha_tile_dispatch.h`) and should seed
the autotuner defaults:

| Kernel | Work-group tile (M×N×K) | Sub-group layout | Threads |
| --- | --- | --- | --- |
| GEMM, large | 256×256×32 | 8×4 | 512 (32 SG × 16) |
| GEMM, medium | 128×128×32 / 256×64×32 | 4×2 / 8×2 | 128 / 256 |
| GEMM, skinny M | 8–32×64×32 | 1×4 | 64 |
| FMHA prefill hd128 | Q 256 × KV 32 | 16 SGs | 256 |
| FMHA prefill hd64 | Q 128 × KV 64 | 8 SGs | 128 |

They size grids at **512 threads per Xe-core** (grid = cores × 512 / WG size).

### 13.5 Testing pattern

- pytest with `@pytest.mark.arch("xe20", "xe35")` skips, an autouse
  `torch.xpu.synchronize()`, and comparisons against torch on CPU copies.
  This maps directly onto a `requires_xpu` / per-arch decorator in
  `tilelang.testing`.
- Benchmarks use `triton.testing.do_bench` against a stored baseline JSON
  checked in CI. TileLang's profiler can provide the same
  `torch.xpu.Event`-based timing.

## Appendix A. Probe sources (abridged)

### P3 — runtime compile of a SYCL free-function kernel and launch on a queue

```cpp
namespace syclex = sycl::ext::oneapi::experimental;
std::string src = R"(
  #include <sycl/sycl.hpp>
  namespace syclex = sycl::ext::oneapi::experimental;
  extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclex::nd_range_kernel<1>))
  void vadd(float* a, float* b, float* c){
    auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    size_t i = it.get_global_id(0); c[i] = a[i] + b[i];
  })";
auto src_kb = syclex::create_kernel_bundle_from_source(ctx, syclex::source_language::sycl, src);
auto exe_kb = syclex::build(src_kb);
sycl::kernel k = exe_kb.ext_oneapi_get_kernel("vadd");
q.submit([&](sycl::handler& h){ h.set_args(a, b, c); h.parallel_for(sycl::nd_range<1>{n, 128}, k); });
```

### P2 — OpenCL C DPAS compiled offline for BMG

```c
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void k(__global const short* A, __global const int* B, __global float* C){
  short8 a = as_short8(intel_sub_group_block_read_us8((__global const ushort*)A));
  int8   b = as_int8(intel_sub_group_block_read8((__global const uint*)B));
  float8 c = intel_sub_group_f16_f16_matrix_mad_k16(a, b, (float8)(0));
  intel_sub_group_block_write8((__global uint*)C, as_uint8(c));
}
// ocloc compile -file dpas.cl -device bmg -options "-cl-std=CL3.0"
```

## Appendix B. Reference files

| Purpose | File |
| --- | --- |
| Backend architecture | `tilelang/backend/README.md` |
| Manifest / context | `tilelang/backend/module.py` |
| Closest compiler slice | `tilelang/rocm/{backend,target,pipeline,codegen}.py`, `src/rocm/` |
| Closest runtime slice | `src/ascend/target.cc`, `src/ascend/runtime/ascend_module.cc`, `ascend_device_api.cc` |
| Wrapping a codegen with simple SIMT ops | `tilelang/webgpu/`, `src/webgpu/op/` |
| GEMM registry | `src/op/gemm.{h,cc}`, `tilelang/tileop/gemm/registry.py` |
| MFMA emitter (model for DPAS) | `tilelang/rocm/intrinsics/mfma_macro_generator.py` |
| Shared SIMT op helpers | `src/backend/common/op/*.h` |
| Intel production reference (launcher, DPAS, 2D block I/O) | `/data2/jvarma/upstream/intel-xpu-backend-for-triton/third_party/intel/` ([GitHub](https://github.com/intel/intel-xpu-backend-for-triton)) |
| Production SYCL kernels and build flags for BMG | `/data2/jvarma/upstream/sgl-kernel-xpu` ([GitHub](https://github.com/sgl-project/sgl-kernel-xpu)) |
| tvm-ffi XPU support (device names, `sycl::queue*` stream contract) | `/data2/jvarma/upstream/tvm-ffi` ([GitHub](https://github.com/apache/tvm-ffi), #888, v0.1.16) |
| CuTe/CUTLASS for Intel (GEMM reference) | [intel/sycl-tla](https://github.com/intel/sycl-tla) |
| Codegen base | `src/backend/common/codegen/codegen_c_base.h` |
