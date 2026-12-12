/*!
 * \file tl/xpu/codegen/codegen_xpu.cc
 * \brief SYCL free-function kernel codegen for Intel XPU.
 */

#include "codegen_xpu.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arith/pattern_match.h"
#include "cuda/op/builtin.h"
#include "op/builtin.h"
#include "support/check.h"
#include "transform/common/attr.h"
#include "xpu/op/builtin.h"
#include "xpu/target_utils.h"

namespace tvm {
namespace codegen {

using namespace tirx;

namespace {

/*! \brief SYCL dimension index for a CUDA-style x/y/z thread tag suffix.
 *
 * SYCL linearizes the last nd_range dimension fastest, so CUDA's x axis maps
 * to SYCL dimension 2. Keeping that order makes consecutive threadIdx.x lanes
 * form a sub-group, matching CUDA warp semantics.
 */
int SyclDim(char axis) {
  switch (axis) {
  case 'x':
    return 2;
  case 'y':
    return 1;
  case 'z':
    return 0;
  default:
    TVM_FFI_THROW(InternalError) << "Unknown thread axis " << axis;
  }
  TVM_FFI_UNREACHABLE();
}

/*! \brief The tl_templates/xpu/fp8.h struct of an fp8 / fp4 type, or "".
 *  float8_e4m3 maps to e4m3fn, as in CUDA's backend. */
std::string SmallFloatTypeName(DataType t) {
  if (t.is_float8_e4m3fn() || t.is_float8_e4m3()) {
    return "fp8_e4";
  }
  if (t.is_float8_e5m2()) {
    return "fp8_e5";
  }
  if (t.is_float8_e8m0fnu()) {
    return "fp8_e8";
  }
  if (t.is_float4_e2m1fn()) {
    return "fp4_e2";
  }
  return "";
}

std::string ScalarTypeName(DataType t) {
  if (t.is_bfloat16()) {
    return "bfloat16_t";
  }
  if (std::string name = SmallFloatTypeName(t); !name.empty()) {
    return name + "_t";
  }
  // tfloat32 values live in 32-bit floats: DPAS reads them as tf32, keeping
  // the top 19 bits (tl::dpas_m8n16k8), and everything else computes in fp32.
  if (t.is_tfloat32()) {
    return "float";
  }
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      return "half_t";
    case 32:
      return "float";
    case 64:
      return "double";
    default:
      break;
    }
  } else if (t.is_bool()) {
    return "bool";
  } else if (t.is_int() || t.is_uint()) {
    bool u = t.is_uint();
    switch (t.bits()) {
    case 4: // one value per byte outside packed buffers (IsPackedInt4)
    case 8:
      return u ? "uchar" : "signed char";
    case 16:
      return u ? "ushort" : "short";
    case 32:
      return u ? "uint" : "int";
    case 64:
      return u ? "uint64_t" : "int64_t";
    default:
      break;
    }
  }
  return "";
}

/*! \brief Name prefix of the vector typedefs in tl_templates/xpu/common.h. */
std::string VectorTypePrefix(DataType t) {
  if (t.is_bfloat16()) {
    return "bfloat16x";
  }
  if (std::string name = SmallFloatTypeName(t); !name.empty()) {
    return name + "x";
  }
  if (t.is_tfloat32()) {
    return "float";
  }
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      return "half";
    case 32:
      return "float";
    case 64:
      return "double";
    default:
      break;
    }
  } else if (t.is_int() || t.is_uint()) {
    bool u = t.is_uint();
    switch (t.bits()) {
    case 4:
    case 8:
      return u ? "uchar" : "char";
    case 16:
      return u ? "ushort" : "short";
    case 32:
      return u ? "uint" : "int";
    case 64:
      return u ? "ulong" : "long";
    default:
      break;
    }
  }
  return "";
}

bool IsSupportedLanes(int lanes) {
  return lanes == 2 || lanes == 3 || lanes == 4 || lanes == 8 || lanes == 16;
}

// Whether a work-group barrier in `body` must also order global memory.
// Barriers TileLang inserts protect shared memory, but an explicit
// T.sync_threads() may hand data between threads through a global tensor.
// That needs one thread to write the tensor and another to read it or write
// it again, so the barriers can fence local memory alone when every global
// tensor is only read or is written by a single store and never read,
// and the tensors cannot alias. A barrier that fences global memory waits for
// the work-item's outstanding global loads, so a pipelined loop's loads for
// the next iteration could not stay in flight across it.
class GlobalOrderingAnalyzer : public StmtExprVisitor {
public:
  static bool
  NeedsGlobalFence(const PrimFunc &f,
                   const std::unordered_set<const VarNode *> &non_restrict) {
    GlobalOrderingAnalyzer analyzer;
    for (const Var &v : f->params) {
      if (v.dtype().is_handle()) {
        analyzer.globals_.insert(v.get());
      }
    }
    analyzer(f->body);
    const bool no_alias =
        f->HasNonzeroAttr(tirx::attr::kNoAlias) && non_restrict.empty();
    bool any_read = false;
    bool any_write = false;
    for (const VarNode *v : analyzer.globals_) {
      const int reads = analyzer.reads_[v];
      const int writes = analyzer.writes_[v];
      if (analyzer.unknown_.count(v) || writes > 1 ||
          (reads > 0 && writes > 0)) {
        return true;
      }
      any_read = any_read || reads > 0;
      any_write = any_write || writes > 0;
    }
    return !no_alias && any_read && any_write;
  }

private:
  bool IsGlobal(const VarNode *v) const { return globals_.count(v) > 0; }

  void VisitExpr_(const VarNode *op) final {
    // A pointer used other than through a buffer access or a known call.
    if (IsGlobal(op)) {
      unknown_.insert(op);
    }
  }
  void VisitExpr_(const BufferLoadNode *op) final {
    if (IsGlobal(op->buffer->data.get())) {
      ++reads_[op->buffer->data.get()];
    }
    StmtExprVisitor::VisitExpr_(op);
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    if (IsGlobal(op->buffer->data.get())) {
      ++writes_[op->buffer->data.get()];
    }
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::call_extern()) && !op->args.empty()) {
      if (const auto *name = op->args[0].as<StringImmNode>()) {
        static const std::unordered_set<std::string> kReadOnly = {
            "tl::block_load_2d",
            "tl::block_load_2d_vnni",
            "tl::block_load_2d_transpose",
            "tl::block_prefetch_2d",
            "tl::block_prefetch_2d_sized",
            "tl::block_io_aligned",
            "tl::block_io_ok",
            "tl::load_guarded",
            "tl::load_guarded_2d",
            "tl::load_guarded_cold",
            "tl::load_guarded_2d_cold"};
        if (kReadOnly.count(name->value)) {
          // The pointer arguments are only read.
          PostOrderVisit(
              ffi::GetRef<Call>(op), [&](const ffi::ObjectRef &node) {
                const VarNode *v = nullptr;
                if (const auto *var = node.as<VarNode>()) {
                  v = var;
                } else if (const auto *load = node.as<BufferLoadNode>()) {
                  v = load->buffer->data.get();
                }
                if (v != nullptr && IsGlobal(v)) {
                  ++reads_[v];
                }
              });
          return;
        }
      }
    }
    if (op->op.same_as(builtin::tvm_access_ptr()) && op->args.size() == 5) {
      const auto *var = op->args[1].as<VarNode>();
      const auto *mask = op->args[4].as<IntImmNode>();
      if (var != nullptr && IsGlobal(var) && mask != nullptr) {
        if (mask->value & 1) {
          ++reads_[var];
        }
        if (mask->value & 2) {
          ++writes_[var];
        }
        for (int i = 2; i < 4; ++i) {
          VisitExpr(op->args[i]);
        }
        return;
      }
    }
    // Any other call (atomics, address_of passed to a helper) may read and
    // write what it is given.
    PostOrderVisit(ffi::GetRef<Call>(op), [&](const ffi::ObjectRef &node) {
      const VarNode *v = nullptr;
      if (const auto *var = node.as<VarNode>()) {
        v = var;
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        v = load->buffer->data.get();
      }
      if (v != nullptr && IsGlobal(v)) {
        unknown_.insert(v);
      }
    });
  }

  std::unordered_set<const VarNode *> globals_;
  std::unordered_map<const VarNode *, int> reads_;
  std::unordered_map<const VarNode *, int> writes_;
  std::unordered_set<const VarNode *> unknown_;
};

// Whether work-groups launched together should differ in blockIdx.y rather
// than blockIdx.x. The device dispatches work-groups with SYCL dimension 2
// (blockIdx.x) varying fastest, and those running together share the L2 cache
// only if they stream the same data. Attention backward iterates over Q and
// dO tiles of one head (blockIdx.x), and its row blocks are blockIdx.y:
// launched x-first, the 40-odd resident work-groups stream 32 heads' Q and
// dO (64 MB at S = 4096) through an 18 MB L2; y-first, they share one head's.
//
// "Streamed" accesses are global loads, stores and calls (2D block loads,
// atomics) whose address uses the variable of a long serial loop (more than
// 8 iterations, or a dynamic count): the K/V or Q loop, not a prologue or
// epilogue copy. y-first is chosen when some streamed access depends on
// blockIdx.x and none on blockIdx.y. Forward attention streams K/V by head
// (blockIdx.y) and a GEMM streams A by blockIdx.y and B by blockIdx.x, so
// both keep x-first. Kernels with T.use_swizzle choose their own order, and
// 1-D grids are left alone.
//
// A GEMM-like kernel, streaming some global by blockIdx.x and some by
// blockIdx.y, gets T.use_swizzle(4)'s row panels by default
// (DefaultSwizzlePanel) when what it streams by blockIdx.x (B) outgrows
// L2: in row-major order, each row of work-groups reads all of B, and
// work-groups four rows apart then share B's tiles in L2. Measured on a
// B60 (fp16 / bf16, tiles 128x128 to 256x256): with B over 16 MB, 4-15%
// faster (8192^3 A·B^T fp16 74.7 -> 85.3 TFLOPS at 256x256, 49 -> 78 at
// 128x128; int8 117 -> 180 TOPS at 256x128); with B up to 16 MB, neutral
// to 5% slower, so left alone. Panel 2, or column panels, lose on some
// tiles. fp8 B is left alone too: its GEMMs are bound by the conversion to
// fp16, and over 15 tiles the swizzle moved e5m2 by -11% to +8% with no
// pattern by tile (it helps the fastest one, 128x128x64 / 256 threads, which
// the README suggests with T.use_swizzle(4)).
// Buffer sizes come from the kernel's global decl_buffers. When B's size is
// symbolic, the kernel compares it with 16 MB as it starts (dynamic M, N, K
// fp16 8192^3: 38 -> 82 TFLOPS).
class WorkGroupOrderAnalyzer : public StmtExprVisitor {
public:
  static bool PreferYFirst(const PrimFunc &f) {
    const WorkGroupOrderAnalyzer analyzer = Analyze(f);
    return !analyzer.swizzled_ && analyzer.grid_y_ != 1 &&
           analyzer.streamed_x_ && !analyzer.streamed_y_;
  }

  // The row-panel width to rasterize work-groups with when the kernel does
  // not choose an order itself, or 0 (see above). With a symbolic size,
  // *condition is set to when the panels apply.
  static int DefaultSwizzlePanel(const PrimFunc &f,
                                 std::optional<PrimExpr> *condition) {
    constexpr int kPanel = 4;
    constexpr int64_t kMinStreamedBytes = int64_t{16} << 20;
    *condition = std::nullopt;
    const WorkGroupOrderAnalyzer analyzer = Analyze(f);
    if (analyzer.swizzled_ || analyzer.grid_y_ == 1 || analyzer.grid_x_ == 1 ||
        !analyzer.streamed_x_ || !analyzer.streamed_y_) {
      return 0;
    }
    std::optional<PrimExpr> bytes;
    for (const VarNode *var : analyzer.streamed_x_vars_) {
      std::optional<PrimExpr> size;
      if (auto it = analyzer.bytes_.find(var); it != analyzer.bytes_.end()) {
        size = it->second;
      } else if (auto it = analyzer.surface_bytes_.find(var);
                 it != analyzer.surface_bytes_.end()) {
        size = it->second;
      }
      if (!size || analyzer.float8_.count(var)) {
        return 0;
      }
      bytes = bytes ? bytes.value() + size.value() : size.value();
    }
    arith::Analyzer simplifier;
    if (const auto *imm = simplifier.Simplify(bytes.value()).as<IntImmNode>()) {
      return imm->value > kMinStreamedBytes ? kPanel : 0;
    }
    // The flattened buffer's size is an int32 product (n * k): one that
    // overflows can only leave the default order.
    *condition =
        bytes.value() > make_const(DataType::Int(64), kMinStreamedBytes);
    return kPanel;
  }

private:
  static WorkGroupOrderAnalyzer Analyze(const PrimFunc &f) {
    WorkGroupOrderAnalyzer analyzer;
    for (const tirx::Var &param : f->params) {
      if (param.dtype().is_handle()) {
        analyzer.globals_.insert(param.get());
        if (const auto *ptr = param->type_annotation.as<PointerTypeNode>()) {
          if (const auto *prim = ptr->element_type.as<PrimTypeNode>()) {
            if (prim->dtype.is_float8()) {
              analyzer.float8_.insert(param.get());
            }
          }
        }
      } else {
        analyzer.params_.insert(param.get());
      }
    }
    analyzer(f->body);
    return analyzer;
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    const Buffer &buf = op->buffer;
    if (globals_.count(buf->data.get())) {
      // Sizes built from kernel parameters only, so that the kernel can
      // compute them as it starts.
      PrimExpr bytes = make_const(DataType::Int(64), buf->dtype.bytes());
      bool known = true;
      for (const PrimExpr &dim : buf->shape) {
        PostOrderVisit(dim, [&](const ffi::ObjectRef &node) {
          if (const auto *var = node.as<VarNode>()) {
            known = known && params_.count(var);
          } else if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
            known = false;
          }
        });
        bytes = bytes * cast(DataType::Int(64), dim);
      }
      if (known) {
        bytes_[buf->data.get()] = bytes;
      }
      if (buf->dtype.is_float8()) {
        float8_.insert(buf->data.get());
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == "threadblock_swizzle_pattern") {
      swizzled_ = true;
    } else if (op->attr_key == tirx::attr::thread_extent) {
      const IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "blockIdx.x") {
        bx_ = iv->var.get();
        const auto *extent = op->value.as<IntImmNode>();
        grid_x_ = extent != nullptr ? extent->value : -1;
      } else if (iv->thread_tag == "blockIdx.y") {
        by_ = iv->var.get();
        const auto *extent = op->value.as<IntImmNode>();
        grid_y_ = extent != nullptr ? extent->value : -1;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    const auto *extent = op->extent.as<IntImmNode>();
    const bool long_loop = op->kind == ForKind::kSerial &&
                           (extent == nullptr || extent->value > 8);
    if (long_loop) {
      loops_.insert(op->loop_var.get());
    }
    StmtExprVisitor::VisitStmt_(op);
    if (long_loop) {
      loops_.erase(op->loop_var.get());
    }
  }

  void VisitExpr_(const CallNode *op) final {
    RecordSurface(op);
    // A call naming a global buffer (a block load's base pointer, an
    // atomic's address) is one access over all of its arguments.
    const VarNode *global = nullptr;
    for (const PrimExpr &arg : op->args) {
      PostOrderVisit(arg, [&](const ffi::ObjectRef &node) {
        const auto *var = node.as<VarNode>();
        if (global == nullptr && var != nullptr && globals_.count(var)) {
          global = var;
        }
      });
    }
    if (global != nullptr) {
      Record(ffi::GetRef<PrimExpr>(op), global);
      return;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (globals_.count(op->buffer->data.get())) {
      for (const PrimExpr &index : op->indices) {
        Record(index, op->buffer->data.get());
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (globals_.count(op->buffer->data.get())) {
      for (const PrimExpr &index : op->indices) {
        Record(index, op->buffer->data.get());
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  // A 2D block load or prefetch gives the size of its surface, height x
  // pitch: the size of a global whose decl_buffer is gone (one that only
  // block I/O and tl::load_guarded read).
  void RecordSurface(const CallNode *op) {
    if (!op->op.same_as(builtin::call_extern()) || op->args.empty()) {
      return;
    }
    const auto *name = op->args[0].as<StringImmNode>();
    if (name == nullptr) {
      return;
    }
    size_t base = 0;
    const std::string callee = name->value;
    if (callee.rfind("tl::block_load_2d", 0) == 0) {
      base = 3;
    } else if (callee.rfind("tl::block_prefetch_2d", 0) == 0) {
      base = 1;
    } else {
      return;
    }
    if (op->args.size() < base + 4) {
      return;
    }
    const VarNode *global = nullptr;
    PostOrderVisit(op->args[base], [&](const ffi::ObjectRef &node) {
      const auto *var = node.as<VarNode>();
      if (global == nullptr && var != nullptr && globals_.count(var)) {
        global = var;
      }
    });
    bool known = global != nullptr;
    for (size_t i = base + 2; i <= base + 3; ++i) {
      PostOrderVisit(op->args[i], [&](const ffi::ObjectRef &node) {
        if (const auto *var = node.as<VarNode>()) {
          known = known && params_.count(var);
        } else if (node.as<BufferLoadNode>() || node.as<CallNode>()) {
          known = false;
        }
      });
    }
    if (known) {
      surface_bytes_.emplace(global,
                             cast(DataType::Int(64), op->args[base + 2]) *
                                 cast(DataType::Int(64), op->args[base + 3]));
    }
  }

  // An access to the global `buffer` at `address`.
  void Record(const PrimExpr &address, const VarNode *buffer) {
    if (loops_.empty()) {
      return;
    }
    bool streamed = false;
    bool uses_x = false;
    bool uses_y = false;
    PostOrderVisit(address, [&](const ffi::ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        streamed = streamed || loops_.count(var);
        uses_x = uses_x || var == bx_;
        uses_y = uses_y || var == by_;
      }
    });
    if (streamed) {
      streamed_x_ = streamed_x_ || uses_x;
      streamed_y_ = streamed_y_ || uses_y;
      if (uses_x) {
        streamed_x_vars_.insert(buffer);
      }
    }
  }

  std::unordered_set<const VarNode *> globals_;
  std::unordered_set<const VarNode *> loops_;
  // Bytes of each global of static size, and the globals streamed by
  // blockIdx.x.
  std::unordered_map<const VarNode *, PrimExpr> bytes_;
  std::unordered_map<const VarNode *, PrimExpr> surface_bytes_;
  std::unordered_set<const VarNode *> params_;
  std::unordered_set<const VarNode *> float8_;
  std::unordered_set<const VarNode *> streamed_x_vars_;
  const VarNode *bx_{nullptr};
  const VarNode *by_{nullptr};
  int64_t grid_x_{1};
  int64_t grid_y_{1};
  bool swizzled_{false};
  bool streamed_x_{false};
  bool streamed_y_{false};
};

// Whether a work-group barrier runs inside a loop of `body`, as in a K/V
// loop over shared-memory tiles (see TL_XPU_BROADCAST_SUBGROUP_MAX in
// reduce.h).
bool HasBarrierInLoop(const Stmt &body) {
  bool found = false;
  PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    const auto *loop = node.as<ForNode>();
    if (found || loop == nullptr) {
      return;
    }
    PostOrderVisit(loop->body, [&](const ffi::ObjectRef &inner) {
      const auto *call = inner.as<CallNode>();
      if (call != nullptr && call->op.same_as(builtin::tvm_storage_sync()) &&
          !call->args.empty()) {
        if (const auto *scope = call->args[0].as<StringImmNode>()) {
          found =
              found || scope->value == "shared" || scope->value == "shared.dyn";
        }
      }
    });
  });
  return found;
}

/*!
 * \brief The key of the named barrier a tl::AllReduce call uses, or "" if
 * it uses none.
 *
 * A tl::AllReduce<Reducer, threads, scale, thread_offset, all_threads, ...>
 * synchronizes its steps across sub-groups with a named barrier over its
 * thread range when all_threads is nonzero (tl_templates/xpu/reduce.h).
 * AllReduces over the same range share one, as CUDA's all use bar.sync 1.
 */
std::string AllReduceBarrierKey(const std::string &name, int sub_group_size,
                                int *threads) {
  const std::string prefix = "tl::AllReduce<";
  if (name.rfind(prefix, 0) != 0) {
    return "";
  }
  std::vector<std::string> fields;
  std::string args = name.substr(prefix.size(), name.find('>') - prefix.size());
  for (size_t pos = 0; pos != std::string::npos;) {
    size_t next = args.find(',', pos);
    fields.push_back(args.substr(pos, next - pos));
    pos = next == std::string::npos ? next : next + 1;
  }
  if (fields.size() < 5 || std::stoi(fields[1]) <= sub_group_size ||
      std::stoi(fields[4]) == 0) {
    return "";
  }
  *threads = std::stoi(fields[4]);
  return "reduce:" + std::to_string(std::stoi(fields[3])) + ":" +
         std::to_string(*threads);
}

/*!
 * \brief The named barriers of a kernel, by key, with their thread counts.
 *
 * Besides the AllReduce ones, each id of ThreadSync's partial
 * tvm_storage_sync(scope, id, threads) is one barrier: ThreadSync gives
 * disjoint thread groups different ids. An id computed at run time, such as
 * T.sync_threads(tid // group + 1, group), takes one barrier per value its
 * bounds allow; \p dynamic_ids records those bounds per call.
 */
class NamedBarrierCollector : public StmtExprVisitor {
public:
  NamedBarrierCollector(
      int sub_group_size,
      std::map<const CallNode *, std::pair<int64_t, int64_t>> *dynamic_ids)
      : sub_group_size_(sub_group_size), dynamic_ids_(dynamic_ids) {}

  std::map<std::string, int> barriers;

private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      analyzer_.Bind(iv->var, Range::FromMinExtent(0, op->value));
    }
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitStmt_(const BindNode *op) final {
    analyzer_.Bind(op->var, op->value);
    StmtExprVisitor::VisitStmt_(op);
  }
  void VisitExpr_(const CallNode *call) final {
    if (call->op.same_as(builtin::tvm_storage_sync()) &&
        call->args.size() == 3) {
      AddSync(call);
    } else if (call->op.same_as(builtin::call_extern()) &&
               !call->args.empty()) {
      if (const auto *name = call->args[0].as<StringImmNode>()) {
        int threads = 0;
        std::string key =
            AllReduceBarrierKey(name->value, sub_group_size_, &threads);
        if (!key.empty()) {
          barriers[key] = threads;
        }
      }
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  void AddSync(const CallNode *call) {
    const auto *threads = call->args[2].as<IntImmNode>();
    TVM_FFI_CHECK(threads != nullptr, ValueError)
        << "T.sync_threads(barrier_id, thread_count) on XPU needs a "
           "compile-time thread count: Xe2 named barriers are made at kernel "
           "entry";
    int64_t lo, hi;
    if (const auto *id = call->args[1].as<IntImmNode>()) {
      lo = hi = id->value;
    } else {
      arith::ConstIntBound bound = analyzer_.const_int_bound(call->args[1]);
      lo = bound->min_value;
      hi = bound->max_value;
      TVM_FFI_CHECK(lo != arith::ConstIntBound::kNegInf &&
                        hi != arith::ConstIntBound::kPosInf && hi - lo < 31,
                    ValueError)
          << "T.sync_threads(barrier_id, thread_count) on XPU needs a "
             "barrier id with at most 31 values the compiler can bound, as "
             "Xe2 makes one named barrier per id at kernel entry; "
          << call->args[1] << " has none";
      (*dynamic_ids_)[call] = {lo, hi};
    }
    for (int64_t id = lo; id <= hi; ++id) {
      std::string key = "sync:" + std::to_string(id);
      auto it = barriers.find(key);
      TVM_FFI_CHECK(it == barriers.end() || it->second == threads->value,
                    ValueError)
          << "T.sync_threads barrier id " << id
          << " is used with different thread counts (" << it->second << " and "
          << threads->value << ")";
      barriers[key] = static_cast<int>(threads->value);
    }
  }

  int sub_group_size_;
  std::map<const CallNode *, std::pair<int64_t, int64_t>> *dynamic_ids_;
  arith::Analyzer analyzer_;
};

std::map<std::string, int> CollectNamedBarriers(
    const Stmt &body, int sub_group_size,
    std::map<const CallNode *, std::pair<int64_t, int64_t>> *dynamic_ids) {
  NamedBarrierCollector collector(sub_group_size, dynamic_ids);
  collector(body);
  return collector.barriers;
}

/*!
 * \brief Whether \p body allocates a shared.dyn buffer of symbolic size.
 *
 * Such a buffer is sized at launch, through a trailing work_group_memory
 * kernel argument. MergeSharedMemoryAllocations leaves at most one.
 */
bool HasLaunchSizedSharedBuffer(const Stmt &body) {
  int count = 0;
  PostOrderVisit(body, [&count](const ffi::ObjectRef &node) {
    if (const auto *alloc = node.as<AllocBufferNode>()) {
      if (GetPtrStorageScope(alloc->buffer->data) == "shared.dyn" &&
          !ffi::GetRef<AllocBuffer>(alloc).ConstantAllocationSize()) {
        ++count;
      }
    }
  });
  TVM_FFI_CHECK(count <= 1, ValueError)
      << "XPU backend supports one launch-sized shared.dyn buffer per kernel, "
         "found "
      << count;
  return count == 1;
}

} // namespace

CodeGenTileLangXPU::CodeGenTileLangXPU(Target target)
    : target_(std::move(target)) {
  restrict_keyword_ = "__restrict__";
  sub_group_size_ = tl::TargetXPUGetSubGroupSize(target_);
}

bool CodeGenTileLangXPU::IsNativeVector(DataType t) {
  return t.lanes() > 1 && !t.is_bfloat16() && !t.is_bool() &&
         SmallFloatTypeName(t).empty();
}

void CodeGenTileLangXPU::EmitPreamble_(std::ostream &os) const {
  if (broadcast_subgroup_max_) {
    // See reduce.h.
    os << "#define TL_XPU_BROADCAST_SUBGROUP_MAX 1\n";
  }
  if (sub_group_size_ != 16) {
    // The reduce, scan and warp templates read it; see common.h.
    os << "#define TL_XPU_SUB_GROUP_SIZE " << sub_group_size_ << "\n";
  }
  os << "#include <tl_templates/xpu/common.h>\n";
  if (any_dyn_local_) {
    os << "#include <sycl/ext/oneapi/experimental/work_group_memory.hpp>\n";
  }
  os << "#include <tl_templates/xpu/reduce.h>\n";
  os << "#include <tl_templates/xpu/atomic.h>\n";
  os << "#include <tl_templates/xpu/scan.h>\n";
  os << "#include <tl_templates/xpu/dpas.h>\n";
  os << "#include <tl_templates/xpu/block_io.h>\n";
  os << "#include <tl_templates/xpu/threadblock_swizzle.h>\n";
  os << "#include <tl_templates/xpu/debug.h>\n";
  if (any_grid_sync_) {
    os << "#include <sycl/ext/oneapi/experimental/root_group.hpp>\n";
  }
  if (any_rng_) {
    os << "#include <tl_templates/xpu/random.h>\n";
  }
  if (any_small_float_) {
    os << "#include <tl_templates/xpu/fp8.h>\n";
  }
  // Last: CUDA spellings (__device__, __shfl_xor_sync, __umul64hi, ...) for
  // T.import_source helpers and T.call_extern of CUDA intrinsics.
  os << "#include <tl_templates/xpu/cuda_compat.h>\n";
  os << "\n";
}

void CodeGenTileLangXPU::PrintFuncPrefix(std::ostream &os) {
  // TL_XPU_KERNEL expands to extern "C" plus the free-function kernel
  // properties (nd_range_kernel<3>, sub_group_size).
  os << "TL_XPU_KERNEL(" << sub_group_size_ << ") ";
}

void CodeGenTileLangXPU::AddFunction(const GlobalVar &gvar, const PrimFunc &f) {
  // T.CUDASourceCodeKernel attaches a CUDA kernel's source to the launch;
  // icpx compiles SYCL, so the call into it would not resolve.
  TVM_FFI_CHECK(!f->GetAttr<ffi::String>(tl::attr::kCodeBlockSource),
                ValueError)
      << "T.CUDASourceCodeKernel launches a CUDA source kernel, which the "
         "XPU backend cannot compile: it builds SYCL. Write the kernel in "
         "TileLang instead.";
  InitFuncState(f);
  ReserveKeywordsAsUnique();

  auto global_symbol = f->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol);
  TVM_FFI_ICHECK(global_symbol.has_value())
      << "CodeGenTileLangXPU: Expect PrimFunc to have the global_symbol "
         "attribute";
  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias);
  std::unordered_set<const VarNode *> non_restrict;
  if (auto opt =
          f->GetAttr<ffi::Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &v : opt.value()) {
      non_restrict.insert(v.get());
    }
  }

  dynamic_sync_ids_.clear();
  std::map<std::string, int> named_barriers =
      CollectNamedBarriers(f->body, sub_group_size_, &dynamic_sync_ids_);
  TVM_FFI_CHECK(named_barriers.size() <= 31, ValueError)
      << "XPU kernel " << global_symbol.value() << " needs "
      << named_barriers.size()
      << " named barriers, more than the 31 of a work-group. Each thread range "
         "that a reduction across sub-groups runs on, and each barrier over "
         "part of the work-group, takes one.";

  slm_bytes_ = 0;
  barrier_fences_global_ =
      GlobalOrderingAnalyzer::NeedsGlobalFence(f, non_restrict);
  // Without fast math icpx keeps the source's order of operations
  // (-fno-associative-math, tilelang/xpu/backend.py), and the IR that leaves
  // triggers the same IGC sub-group max miscompile in attention without
  // barriers (wrong rows at 256 registers), so those kernels get the
  // workaround too.
  broadcast_subgroup_max_ =
      broadcast_subgroup_max_ || HasBarrierInLoop(f->body) ||
      !tvm::transform::PassContext::Current()
           ->GetConfig<Bool>(tl::kEnableFastMath, Bool(false))
           .value();
  y_first_ = WorkGroupOrderAnalyzer::PreferYFirst(f);
  default_swizzle_panel_ =
      tvm::transform::PassContext::Current()
              ->GetConfig<Bool>(tl::kXPUDefaultSwizzle, Bool(true))
              .value()
          ? WorkGroupOrderAnalyzer::DefaultSwizzlePanel(
                f, &default_swizzle_condition_)
          : 0;
  default_swizzle_block_.clear();
  linear_group_.clear();
  block_idx_vars_[0] = block_idx_vars_[1] = std::nullopt;
  kernel_name_ = static_cast<std::string>(global_symbol.value());
  dyn_local_ = HasLaunchSizedSharedBuffer(f->body);
  any_dyn_local_ = any_dyn_local_ || dyn_local_;

  PrintFuncPrefix(stream);
  stream << "void " << static_cast<std::string>(global_symbol.value()) << "(";
  for (size_t i = 0; i < f->params.size(); ++i) {
    tirx::Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0) {
      stream << ", ";
    }
    if (v.dtype().is_handle()) {
      alloc_storage_scope_[v.get()] = "global";
      auto *ptr = v->type_annotation.as<PointerTypeNode>();
      TVM_FFI_CHECK(ptr == nullptr || ptr->storage_scope != "grid_constant",
                    ValueError)
          << "XPU backend does not support grid_constant parameters";
      CodeGenC::PrintType(GetType(v), stream);
      if (ptr) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }
      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      CodeGenC::PrintType(GetType(v), stream);
    }
    stream << ' ' << vid;
  }
  if (dyn_local_) {
    // Sized at launch from the dynamic shared memory size; see
    // tl_xpu_rt_launch.
    stream << (f->params.empty() ? "" : ", ")
           << "sycl::ext::oneapi::experimental::work_group_memory<"
              "unsigned char[]> __tl_dyn_smem";
  }
  stream << ") {\n";
  int func_scope = BeginScope();
  PrintIndent();
  stream << "auto __tl_item = "
            "sycl::ext::oneapi::this_work_item::get_nd_item<3>();\n";
  PrintIndent();
  stream << "(void)__tl_item;\n";
  named_barrier_vars_.clear();
  for (const auto &[key, threads] : named_barriers) {
    std::string var = name_supply_->FreshName("__tl_named_barrier");
    named_barrier_vars_[key] = var;
    PrintIndent();
    stream << "tl::named_barrier_t " << var << " = tl::make_named_barrier<"
           << threads << ">();\n";
  }
  // One generator state per T.rng_init, at kernel scope (as on CUDA).
  rng_state_vars_.clear();
  rng_state_.clear();
  tirx::PostOrderVisit(f->body, [this](const ffi::ObjectRef &n) {
    const auto *call = n.as<CallNode>();
    if (call == nullptr || !call->op.same_as(tl::rng_init())) {
      return;
    }
    const std::string generator = Downcast<StringImm>(call->args[3])->value;
    TVM_FFI_CHECK(generator == "curandStatePhilox4_32_10_t", ValueError)
        << "The XPU backend implements T.rng_init's Philox4x32-10 generator "
           "(curandStatePhilox4_32_10_t, the default) only, got "
        << generator << ".";
    any_rng_ = true;
    std::string var = name_supply_->FreshName("__tl_rng_state");
    PrintIndent();
    stream << "tl::philox_state " << var << ";\n";
    rng_state_vars_.emplace(call, std::move(var));
  });
  PreFunctionBody(f);
  PrintStmt(f->body);
  CheckSharedMemoryFits(f);
  EndScope(func_scope);
  PrintIndent();
  stream << "}\n\n";
}

// Over the limit, the driver only reports a module build failure at load
// time; say what is wrong instead. The total is the kernel's after shared
// buffers are merged and reused; the list, recorded before merging
// (tilelang/xpu/pipeline.py, tl.xpu_shared_buffers), names the buffers the
// program allocated, with their pipeline stages.
void CodeGenTileLangXPU::CheckSharedMemoryFits(const PrimFunc &f) const {
  auto limit = target_->GetAttr<Integer>("max_shared_memory_per_block");
  if (!limit || slm_bytes_ <= limit.value()->value) {
    return;
  }
  std::ostringstream os;
  os << "Kernel " << kernel_name_ << " needs " << slm_bytes_
     << " bytes of shared local memory, " << slm_bytes_ - limit.value()->value
     << " more than the " << limit.value()->value << " a work-group has on "
     << target_->GetAttr<ffi::String>("arch").value_or("this XPU") << ".";
  if (auto buffers =
          f->GetAttr<ffi::Array<ffi::String>>("tl.xpu_shared_buffers")) {
    os << " Shared buffers, largest first (before reuse):";
    for (const ffi::String &line : buffers.value()) {
      os << "\n  " << line;
    }
    os << "\n";
  } else {
    os << " ";
  }
  os << "Use smaller tiles, fewer pipeline stages (T.Pipelined keeps a copy "
        "of each buffer it pipelines per stage), or keep data in registers "
        "(T.alloc_fragment).";
  TVM_FFI_THROW(ValueError) << os.str();
}

void CodeGenTileLangXPU::BindThreadIndex(const IterVar &iv) {
  TVM_FFI_ICHECK(!var_idmap_.count(iv->var.get()));
  const std::string &tag = iv->thread_tag;
  std::ostringstream os;
  if (tag.compare(0, 10, "threadIdx.") == 0 && tag.size() == 11) {
    os << "__tl_item.get_local_id(" << SyclDim(tag[10]) << ")";
  } else if (tag.compare(0, 9, "blockIdx.") == 0 && tag.size() == 10) {
    if (tag[9] == 'x' || tag[9] == 'y') {
      block_idx_vars_[tag[9] - 'x'] = iv->var;
    }
    if (default_swizzle_panel_ > 0 && (tag[9] == 'x' || tag[9] == 'y')) {
      // Row panels, as T.use_swizzle(panel) emits them
      // (WorkGroupOrderAnalyzer::DefaultSwizzlePanel).
      if (default_swizzle_block_.empty()) {
        default_swizzle_block_ = name_supply_->FreshName("__tl_block");
        PrintIndent();
        stream << "const tl::BlockIndex " << default_swizzle_block_ << " = ";
        if (default_swizzle_condition_) {
          // Row-major order unless B outgrows L2 (DefaultSwizzlePanel).
          stream << "(" << PrintExpr(default_swizzle_condition_.value())
                 << ") ? ";
        }
        stream << "tl::rasterization2DRow<" << default_swizzle_panel_
               << ">(__tl_item)";
        if (default_swizzle_condition_) {
          stream << " : tl::BlockIndex{static_cast<unsigned int>("
                    "__tl_item.get_group(2)), static_cast<unsigned int>("
                    "__tl_item.get_group(1)), static_cast<unsigned int>("
                    "__tl_item.get_group(0))}";
        }
        stream << ";\n";
      }
      var_idmap_[iv->var.get()] =
          CastFromTo(default_swizzle_block_ + (tag[9] == 'x' ? ".x" : ".y"),
                     DataType::UInt(32), iv->var.dtype());
      return;
    }
    if (y_first_ && (tag[9] == 'x' || tag[9] == 'y')) {
      // Work-groups are dispatched with dimension 2 varying fastest; number
      // them in that order and give consecutive ones consecutive blockIdx.y
      // (WorkGroupOrderAnalyzer).
      if (linear_group_.empty()) {
        linear_group_ = name_supply_->FreshName("__tl_group");
        PrintIndent();
        stream << "const unsigned int " << linear_group_
               << " = __tl_item.get_group(2) + __tl_item.get_group(1) * "
                  "__tl_item.get_group_range(2);\n";
      }
      os << "(" << linear_group_ << (tag[9] == 'x' ? " / " : " % ")
         << "__tl_item.get_group_range(1))";
      var_idmap_[iv->var.get()] =
          CastFromTo(os.str(), DataType::UInt(32), iv->var.dtype());
      return;
    }
    os << "__tl_item.get_group(" << SyclDim(tag[9]) << ")";
  } else {
    TVM_FFI_THROW(InternalError)
        << "XPU codegen does not support thread tag " << tag;
  }
  var_idmap_[iv->var.get()] =
      CastFromTo(os.str(), DataType::UInt(64), iv->var.dtype());
}

void CodeGenTileLangXPU::PrintStorageScope(const std::string &scope,
                                           std::ostream &os) { // NOLINT(*)
  // Pointers are generic in SYCL; shared local memory is obtained from
  // group_local_memory_for_overwrite, so no qualifier is printed.
}

void CodeGenTileLangXPU::PrintStorageSync(const CallNode *op) {
  const std::string &sync = op->args[0].as<StringImmNode>()->value;
  if (sync == "warp") {
    PrintIndent();
    stream << "sycl::group_barrier(__tl_item.get_sub_group());\n";
  } else if ((sync == "shared" || sync == "shared.dyn") &&
             op->args.size() == 3) {
    // ThreadSync's barrier over a guarded thread sub-range: (id, threads).
    std::string wait = std::string("tl::named_barrier_wait") +
                       (barrier_fences_global_ ? "<true>" : "") + "(";
    if (const auto *id = op->args[1].as<IntImmNode>()) {
      auto it = named_barrier_vars_.find("sync:" + std::to_string(id->value));
      TVM_FFI_ICHECK(it != named_barrier_vars_.end());
      PrintIndent();
      stream << wait << it->second << ");\n";
    } else {
      // An id computed at run time: one case per value it can take. IGC
      // crashes on a barrier picked from an array by a run-time index.
      auto it = dynamic_sync_ids_.find(op);
      TVM_FFI_ICHECK(it != dynamic_sync_ids_.end());
      std::string id_expr = PrintExpr(op->args[1]);
      PrintIndent();
      stream << "switch (" << id_expr << ") {\n";
      for (int64_t v = it->second.first; v <= it->second.second; ++v) {
        PrintIndent();
        stream << "case " << v << ": " << wait
               << named_barrier_vars_.at("sync:" + std::to_string(v))
               << "); break;\n";
      }
      PrintIndent();
      stream << "}\n";
    }
  } else if (sync == "shared" || sync == "shared.dyn") {
    PrintIndent();
    if (barrier_fences_global_) {
      stream << "sycl::group_barrier(__tl_item.get_group());\n";
    } else {
      stream << "__tl_item.barrier(sycl::access::fence_space::local_space);\n";
    }
  } else if (sync == "global") {
    TVM_FFI_THROW(InternalError)
        << "XPU backend does not support grid-wide synchronization";
  }
}

void CodeGenTileLangXPU::VisitStmt_(const BindNode *op) {
  // A pointer bound in the kernel, such as T.make_tensor over an address
  // loaded from a pointer table, is declared with its element type, as the
  // kernel parameters are: the block I/O templates deduce it from the pointer.
  if (op->var.dtype().is_handle() && !handle_data_type_.count(op->var.get())) {
    if (auto *ptr = op->var->type_annotation.as<PointerTypeNode>()) {
      if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
        if (!prim->dtype.is_void() && !prim->dtype.is_handle()) {
          RegisterHandleType(op->var.get(), prim->dtype);
        }
      }
    }
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangXPU::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  if (t.is_handle()) {
    TVM_FFI_ICHECK(t.is_scalar()) << "do not yet support vector handle types";
    os << "void*";
    return;
  }
  if (t.is_void()) {
    os << "void";
    return;
  }
  int lanes = t.lanes();
  if (!SmallFloatTypeName(t).empty()) {
    any_small_float_ = true;
  }
  if (lanes == 1) {
    std::string name = ScalarTypeName(t);
    TVM_FFI_CHECK(!name.empty(), ValueError)
        << "XPU backend does not support data type " << t;
    os << name;
    return;
  }
  std::string prefix = VectorTypePrefix(t);
  // 128-bit vectors of int4 have 32 lanes, held as char32 / uchar32
  // (common.h), which local int4 arrays also use as 8-bit vectors.
  const bool byte_x32 = ((t.is_int() || t.is_uint()) && t.bits() <= 8 ||
                         !SmallFloatTypeName(t).empty()) &&
                        lanes == 32;
  TVM_FFI_CHECK(!prefix.empty() && (IsSupportedLanes(lanes) || byte_x32),
                ValueError)
      << "XPU backend does not support vector data type " << t;
  os << prefix << lanes;
}

std::string CodeGenTileLangXPU::CastFromTo(std::string value, DataType from,
                                           DataType target) {
  if (from == target) {
    return value;
  }
  std::ostringstream os;
  os << "((";
  PrintType(target, os);
  os << ")" << value << ")";
  return os.str();
}

void CodeGenTileLangXPU::PrintVecElemLoad(const std::string &vec, DataType t,
                                          int i,
                                          std::ostream &os) { // NOLINT(*)
  os << vec << "[" << i << "]";
}

void CodeGenTileLangXPU::PrintVecElemStore(const std::string &vec, DataType t,
                                           int i, const std::string &value) {
  PrintIndent();
  stream << vec << "[" << i << "] = " << value << ";\n";
}

void CodeGenTileLangXPU::PrintVecElemLoadExpr(DataType t, int i,
                                              const std::string &value,
                                              std::ostream &os) {
  TVM_FFI_ICHECK_GT(t.lanes(), 1);
  if (i == 0) {
    os << "(";
    PrintType(t, os);
    os << (IsNativeVector(t) ? "{" : "{{");
  }
  os << value;
  if (i != t.lanes() - 1) {
    os << ", ";
  } else {
    os << (IsNativeVector(t) ? "})" : "}})");
  }
}

std::string CodeGenTileLangXPU::GetBufferRef(DataType t,
                                             const BufferNode *buffer,
                                             PrimExpr index) {
  const VarNode *buffer_var = buffer->data.get();
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }
  if (scope == "local.var") {
    return GetVarID(buffer_var);
  }
  if (IsPackedInt4(buffer)) {
    // The byte holding element `index` (address_of); loads and stores of
    // packed elements go through tl::int4_load / tl::int4_store.
    TVM_FFI_ICHECK_EQ(t.lanes(), 1);
    std::ostringstream os;
    os << "((unsigned char*)" << GetVarID(buffer_var) << ")[("
       << PrintExpr(index) << ") >> 1]";
    return os.str();
  }
  if (bf16_copy_as_bits_ && t.is_bfloat16() && t.lanes() > 1) {
    t = DataType::UInt(16, t.lanes());
  }
  // A local int4 array holds one value per byte: index it as int8. (CodeGenC
  // scales 4-bit indices for CUDA's packed int carriers.)
  if (t.bits() == 4 && (t.is_int() || t.is_uint())) {
    t = t.with_bits(8);
  }
  return CodeGenC::GetBufferRef(t, buffer, index);
}

// A bfloat16 vector moved unchanged from one buffer to another is printed as
// a 16-bit integer vector copy. bfloat16xN is an aggregate (common.h), and
// IGC kept register arrays copied through it in private memory: the
// register-staged copies of a pipelined bf16 GEMM
// (xpu/transform/stage_pipelined_copies.cc) took 1.5 KB and ran at 31
// against 46 TFLOPS unstaged.
bool CodeGenTileLangXPU::IsPackedInt4(const BufferNode *buffer) const {
  const DataType t = buffer->dtype;
  if (t.lanes() != 1 || t.bits() != 4 ||
      !(t.is_int() || t.is_uint() || t.is_float4_e2m1fn())) {
    return false;
  }
  auto it = alloc_storage_scope_.find(buffer->data.get());
  const std::string scope = it != alloc_storage_scope_.end()
                                ? it->second
                                : std::string(GetPtrStorageScope(buffer->data));
  return scope != "local" && scope.rfind("local.", 0) != 0;
}

namespace {

// Whether elements `index` (`lanes` of them) are one aligned run of a packed
// int4 buffer: a unit-stride ramp from a multiple of `lanes`, so that they
// fill whole bytes (tl::int4_load_vec / tl::int4_store_vec). *base is the
// ramp's base.
bool IsAlignedInt4Run(const PrimExpr &index, int lanes, PrimExpr *base) {
  if (lanes != 2 && lanes != 4 && lanes != 8 && lanes != 16 && lanes != 32) {
    return false;
  }
  arith::PVar<PrimExpr> b;
  if (!arith::ramp(b, 1, lanes).Match(index)) {
    return false;
  }
  *base = b.Eval();
  arith::Analyzer analyzer;
  return analyzer.CanProveEqual(floormod(*base, lanes), 0);
}

// The index of lane `i` of vector index `index` (`sindex` holds its value
// when it is not a ramp).
std::string LaneIndex(CodeGenTileLangXPU *cg, const PrimExpr &index, int i,
                      const std::string &sindex) {
  if (const auto *ramp = index.as<RampNode>()) {
    arith::Analyzer analyzer;
    return cg->PrintExpr(analyzer.Simplify(ramp->base + ramp->stride * i));
  }
  return sindex + "[" + std::to_string(i) + "]";
}

// The tl::int4_* helpers move nibbles as integers: fp4 values go in as their
// codes and come out rebuilt from them.
std::string NibbleBits(const std::string &value, DataType t) {
  if (!t.is_float4_e2m1fn()) {
    return value;
  }
  if (t.lanes() == 1) {
    return "(" + value + ").bits";
  }
  return "__builtin_bit_cast(uchar" + std::to_string(t.lanes()) + ", " + value +
         ")";
}
std::string NibbleValue(const std::string &bits, DataType t) {
  if (!t.is_float4_e2m1fn()) {
    return bits;
  }
  if (t.lanes() == 1) {
    return "fp4_e2_t::from_bits(" + bits + ")";
  }
  return "__builtin_bit_cast(fp4_e2x" + std::to_string(t.lanes()) + ", " +
         bits + ")";
}

// Bytes one cp.async call moves. builtin::ptx_cp_async carries the byte
// count; tl::ptx_cp_async carries an element count of the pointers' type.
int64_t CpAsyncBytes(const CallNode *op, bool element_count) {
  TVM_FFI_ICHECK(op->args.size() == 3 || op->args.size() == 4)
      << "ptx_cp_async expects (dst, src, size[, predicate])";
  const auto *size = op->args[2].as<IntImmNode>();
  TVM_FFI_ICHECK(size != nullptr && size->value > 0)
      << "ptx_cp_async needs a constant transfer size, got " << op->args[2];
  if (!element_count) {
    return size->value;
  }
  std::optional<DataType> elem;
  if (const auto *ptr = op->args[0].as<CallNode>()) {
    if ((ptr->op.same_as(builtin::address_of()) ||
         ptr->op.same_as(tl::access_ptr())) &&
        !ptr->args.empty()) {
      if (const auto *load = ptr->args[0].as<BufferLoadNode>()) {
        elem = load->buffer->dtype;
      }
    } else if (ptr->op.same_as(builtin::tvm_access_ptr()) &&
               !ptr->args.empty()) {
      elem = ptr->args[0].dtype();
    }
  }
  TVM_FFI_ICHECK(elem.has_value())
      << "tl.ptx_cp_async expects address_of, tl.access_ptr or "
         "tvm_access_ptr operands";
  const int64_t bits = size->value * elem->bits() * elem->lanes();
  TVM_FFI_ICHECK_EQ(bits % 8, 0) << "ptx_cp_async moves whole bytes";
  return bits / 8;
}

} // namespace

// A unit-stride ramp's base, for a vector access of a local fp4 array.
// Those hold one fp4_e2_t per byte, but CodeGenC accesses fp4 vectors element
// by element through an index vector, which for 32 lanes is an int32x32 the
// XPU backend cannot declare.
static bool LocalFp4VectorBase(const DataType &t, const PrimExpr &index,
                               PrimExpr *base) {
  if (!t.is_float4_e2m1fn() || t.lanes() == 1) {
    return false;
  }
  const auto *ramp = index.as<RampNode>();
  if (ramp == nullptr || !is_one(ramp->stride)) {
    return false;
  }
  *base = ramp->base;
  return true;
}

void CodeGenTileLangXPU::VisitExpr_(const BufferLoadNode *op,
                                    std::ostream &os) { // NOLINT(*)
  PrimExpr fp4_base;
  if (!IsPackedInt4(op->buffer.get()) && op->indices.size() == 1 &&
      LocalFp4VectorBase(op->dtype, op->indices[0], &fp4_base)) {
    const std::string vid = GetVarID(op->buffer->data.get());
    const std::string b = SSAGetID(PrintExpr(fp4_base), fp4_base.dtype());
    PrintType(op->dtype, os);
    os << "{{";
    for (int i = 0; i < op->dtype.lanes(); ++i) {
      os << (i ? ", " : "") << vid << "[" << b << " + " << i << "]";
    }
    os << "}}";
    return;
  }
  if (!IsPackedInt4(op->buffer.get())) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }
  TVM_FFI_ICHECK_EQ(op->indices.size(), 1)
      << "Load from non-flat memory not supported.";
  const DataType t = op->dtype;
  const std::string sign = op->buffer->dtype.is_int() ? "true" : "false";
  const std::string vid = GetVarID(op->buffer->data.get());
  const PrimExpr &index = op->indices[0];
  if (t.lanes() == 1) {
    os << NibbleValue("tl::int4_load<" + sign + ">(" + vid + ", " +
                          PrintExpr(index) + ")",
                      t);
    return;
  }
  PrimExpr base;
  if (IsAlignedInt4Run(index, t.lanes(), &base)) {
    os << NibbleValue("tl::int4_load_vec<" + sign + ", " +
                          std::to_string(t.lanes()) + ">(" + vid + ", " +
                          PrintExpr(base) + ")",
                      t);
    return;
  }
  // Any other vector of elements, one at a time.
  std::string sindex;
  if (index.as<RampNode>() == nullptr) {
    sindex = SSAGetID(PrintExpr(index), index.dtype());
  }
  for (int i = 0; i < t.lanes(); ++i) {
    std::string elem = NibbleValue("tl::int4_load<" + sign + ">(" + vid + ", " +
                                       LaneIndex(this, index, i, sindex) + ")",
                                   t.element_of());
    PrintVecElemLoadExpr(t, i, elem, os);
  }
}

void CodeGenTileLangXPU::PrintPackedInt4Store(const BufferNode *buffer,
                                              DataType t, const PrimExpr &index,
                                              const PrimExpr &value) {
  const std::string vid = GetVarID(buffer->data.get());
  if (t.lanes() == 1) {
    std::string idx = PrintExpr(index);
    std::string v = NibbleBits(PrintExpr(value), t);
    PrintIndent();
    stream << "tl::int4_store(" << vid << ", " << idx << ", " << v << ");\n";
    return;
  }
  PrimExpr base;
  if (IsAlignedInt4Run(index, t.lanes(), &base)) {
    std::string b = PrintExpr(base);
    std::string v = NibbleBits(PrintExpr(value), t);
    PrintIndent();
    stream << "tl::int4_store_vec<" << t.lanes() << ">(" << vid << ", " << b
           << ", " << v << ");\n";
    return;
  }
  // Element by element: tl::int4_store leaves the other nibble of each byte
  // alone, so this is safe however the lanes share bytes.
  const int scope = BeginScope();
  std::string sindex;
  if (index.as<RampNode>() == nullptr) {
    sindex = SSAGetID(PrintExpr(index), index.dtype());
  }
  const std::string v = SSAGetID(PrintExpr(value), t);
  for (int i = 0; i < t.lanes(); ++i) {
    std::string idx = LaneIndex(this, index, i, sindex);
    PrintIndent();
    stream << "tl::int4_store(" << vid << ", " << idx << ", "
           << NibbleBits(v + "[" + std::to_string(i) + "]", t.element_of())
           << ");\n";
  }
  EndScope(scope);
}

void CodeGenTileLangXPU::VisitStmt_(const BufferStoreNode *op) {
  if (IsPackedInt4(op->buffer.get())) {
    TVM_FFI_ICHECK_EQ(op->indices.size(), 1)
        << "Store to non-flat memory not supported.";
    PrintPackedInt4Store(op->buffer.get(), op->value.dtype(), op->indices[0],
                         op->value);
    return;
  }
  PrimExpr fp4_base;
  if (op->indices.size() == 1 &&
      LocalFp4VectorBase(op->value.dtype(), op->indices[0], &fp4_base)) {
    const std::string vid = GetVarID(op->buffer->data.get());
    const std::string b = SSAGetID(PrintExpr(fp4_base), fp4_base.dtype());
    const std::string v = SSAGetID(PrintExpr(op->value), op->value.dtype());
    for (int i = 0; i < op->value.dtype().lanes(); ++i) {
      PrintIndent();
      stream << vid << "[" << b << " + " << i << "] = " << v << "[" << i
             << "];\n";
    }
    return;
  }
  const auto *load = op->value.as<BufferLoadNode>();
  const DataType t = op->value.dtype();
  // Both sides must be whole-vector accesses, by CodeGenC's test: a load it
  // cannot prove contiguous and lane-aligned (a runtime row stride, say) is
  // printed element by element as a bfloat16xN, which a 16-bit integer
  // vector reference cannot take.
  auto contiguous = [&](const ffi::Array<PrimExpr> &indices) {
    if (indices.size() != 1) {
      return false;
    }
    const auto *ramp = indices[0].as<RampNode>();
    if (ramp == nullptr || !is_one(ramp->stride)) {
      return false;
    }
    arith::ModularSet m = arith::Analyzer().modular_set(ramp->base);
    return m->coeff % t.lanes() == 0 && m->base % t.lanes() == 0;
  };
  if (load == nullptr || !t.is_bfloat16() || t.lanes() == 1 ||
      load->buffer->dtype != op->buffer->dtype || !contiguous(load->indices) ||
      !contiguous(op->indices)) {
    CodeGenC::VisitStmt_(op);
    return;
  }
  bf16_copy_as_bits_ = true;
  CodeGenC::VisitStmt_(op);
  bf16_copy_as_bits_ = false;
}

void CodeGenTileLangXPU::VisitExpr_(const RampNode *op, std::ostream &os) {
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  std::string base = SSAGetID(PrintExpr(op->base), op->base.dtype());
  std::string stride = SSAGetID(PrintExpr(op->stride), op->stride.dtype());
  // Each element is cast to the element type: the arithmetic of narrow
  // integers is int, which a char4{...} initializer may not narrow.
  std::ostringstream elem_type;
  PrintType(op->dtype.element_of(), elem_type);
  for (int i = 0; i < lanes; ++i) {
    std::ostringstream elem;
    elem << "((" << elem_type.str() << ")(" << base << " + " << stride << " * "
         << i << "))";
    PrintVecElemLoadExpr(op->dtype, i, elem.str(), os);
  }
}

void CodeGenTileLangXPU::VisitExpr_(const ShuffleNode *op,
                                    std::ostream &os) { // NOLINT(*)
  // CodeGenC prints a vector shuffle as float4(a, b, ...), which a clang
  // vector type does not accept; build it as float4{a, b, ...} instead.
  std::vector<std::string> elems;
  for (const PrimExpr &vec : op->vectors) {
    std::string value = PrintExpr(vec);
    if (vec.dtype().lanes() == 1) {
      elems.push_back(value);
      continue;
    }
    value = SSAGetID(value, vec.dtype());
    for (int i = 0; i < vec.dtype().lanes(); ++i) {
      std::ostringstream elem;
      PrintVecElemLoad(value, vec.dtype(), i, elem);
      elems.push_back(elem.str());
    }
  }
  auto elem_at = [&](const PrimExpr &index) -> const std::string & {
    const auto *imm = index.as<IntImmNode>();
    TVM_FFI_ICHECK(imm) << "ShuffleNode indices must be constants at codegen "
                           "time, got "
                        << index;
    TVM_FFI_ICHECK(imm->value >= 0 &&
                   imm->value < static_cast<int64_t>(elems.size()))
        << "ShuffleNode index " << imm->value << " is out of range";
    return elems[imm->value];
  };
  if (op->indices.size() == 1) {
    os << elem_at(op->indices[0]);
    return;
  }
  // As for Ramp, integer lanes are cast to the element type: the arithmetic
  // of narrow integers is int, which a char4{...} initializer may not narrow.
  std::string elem_type;
  if (op->dtype.is_int() || op->dtype.is_uint()) {
    std::ostringstream type;
    PrintType(op->dtype.element_of(), type);
    elem_type = type.str();
  }
  for (size_t i = 0; i < op->indices.size(); ++i) {
    const std::string &elem = elem_at(op->indices[i]);
    PrintVecElemLoadExpr(
        op->dtype, static_cast<int>(i),
        elem_type.empty() ? elem : "((" + elem_type + ")(" + elem + "))", os);
  }
}

void CodeGenTileLangXPU::CheckShuffleFitsSubGroup(const CallNode *op,
                                                  const char *name) const {
  // (mask, value, lane or delta, width). A sub-group shuffle reads only lanes
  // of its own sub-group. With a width above the sub-group size, the lanes a
  // CUDA warp of that width would read can lie in another sub-group, where
  // the shuffle would return an unspecified value. That is always the case
  // for shfl_sync, shfl_down and shfl_up, and for shfl_xor with a lane mask
  // of the sub-group size or more.
  TVM_FFI_ICHECK_EQ(op->args.size(), 4U);
  const auto *width = op->args[3].as<IntImmNode>();
  if (width == nullptr || width->value <= sub_group_size_) {
    return;
  }
  const auto *lane = op->args[2].as<IntImmNode>();
  const bool is_xor = op->op.same_as(tl::shfl_xor_sync());
  const bool is_shift = op->op.same_as(tl::shfl_down_sync()) ||
                        op->op.same_as(tl::shfl_up_sync());
  if (lane != nullptr &&
      ((is_xor && lane->value >= 0 && lane->value < sub_group_size_) ||
       (is_shift && lane->value == 0))) {
    return;
  }
  TVM_FFI_THROW(ValueError)
      << name << " with width " << width->value << " can read lanes outside "
      << "the " << sub_group_size_ << "-lane XPU sub-group. Compile with a "
      << "target of thread_warp_size=" << width->value
      << " (for example {\"kind\": \"xpu\", \"thread_warp_size\": "
      << width->value << "}), or pass width=" << sub_group_size_
      << " or less to shuffle within the sub-group.";
}

std::string CodeGenTileLangXPU::RngDraw(const CallNode *call, int lanes) const {
  TVM_FFI_CHECK(!rng_state_.empty(), ValueError)
      << "T.rng_rand and T.rng_rand_float need a T.rng_init before them";
  std::string fn;
  if (call->op.same_as(tl::rng_rand())) {
    fn = lanes == 1 ? "rng_rand" : (lanes == 4 ? "rng_rand4" : "");
  } else {
    const std::string dist = Downcast<StringImm>(call->args[0])->value;
    const bool f64 = call->dtype.bits() == 64;
    if (lanes == 1) {
      fn = "rng_" + dist + (f64 ? "_double" : "");
    } else if (!f64 && lanes == 4) {
      fn = "rng_" + dist + "4";
    } else if (!f64 && lanes == 2 && dist == "normal") {
      fn = "rng_normal2";
    } else if (f64 && lanes == 2) {
      fn = "rng_" + dist + "2_double";
    }
  }
  return fn.empty() ? "" : "tl::" + fn + "(" + rng_state_ + ")";
}

void CodeGenTileLangXPU::VisitExpr_(const BroadcastNode *op,
                                    std::ostream &os) { // NOLINT(*)
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  // A vectorized loop broadcasts a random draw: every lane draws its own
  // value, through curand's vector form for the lane count where it has one
  // (as the CUDA backend does) and one draw per lane, in order, otherwise.
  if (const auto *call = op->value.as<CallNode>()) {
    if (call->op.same_as(tl::rng_rand()) ||
        call->op.same_as(tl::rng_rand_float())) {
      const std::string vector_draw = RngDraw(call, lanes);
      if (!vector_draw.empty()) {
        os << "__builtin_bit_cast(";
        PrintType(op->dtype, os);
        os << ", " << vector_draw << ")";
        return;
      }
      const std::string draw = RngDraw(call, 1);
      for (int i = 0; i < lanes; ++i) {
        PrintVecElemLoadExpr(op->dtype, i, draw, os);
      }
      return;
    }
  }
  std::string value = PrintExpr(op->value);
  if (IsNativeVector(op->dtype)) {
    os << "((";
    PrintType(op->dtype, os);
    os << ")(" << value << "))";
    return;
  }
  // A constant or variable is repeated as is. Anything else is evaluated once
  // into a temporary, which SSAGetID declares on the current line: inside an
  // initializer (bfloat16x2 packed = ...) that would split the declaration.
  const bool repeat = op->value.as<IntImmNode>() ||
                      op->value.as<FloatImmNode>() || op->value.as<VarNode>();
  std::string v = repeat ? value : SSAGetID(value, op->value.dtype());
  for (int i = 0; i < lanes; ++i) {
    PrintVecElemLoadExpr(op->dtype, i, v, os);
  }
}

void CodeGenTileLangXPU::VisitExpr_(const FloatImmNode *op,
                                    std::ostream &os) { // NOLINT(*)
  double value = op->value;
  std::ostringstream lit;
  if (std::isinf(value)) {
    lit << (value < 0 ? "-" : "")
        << (op->dtype.bits() == 64 ? "__builtin_huge_val()"
                                   : "__builtin_huge_valf()");
  } else if (std::isnan(value)) {
    lit << (op->dtype.bits() == 64 ? "__builtin_nan(\"\")"
                                   : "__builtin_nanf(\"\")");
  } else {
    lit << std::scientific << std::setprecision(17) << value;
    if (op->dtype.bits() != 64) {
      lit << "f";
    }
  }
  if (op->dtype.is_bfloat16()) {
    os << "bfloat16_t(" << lit.str() << ")";
  } else if (std::string name = SmallFloatTypeName(op->dtype); !name.empty()) {
    any_small_float_ = true;
    // The constructors saturate, so e5m2's infinities and NaN are spelled as
    // codes; the other formats' converted NaN and inf are what CUDA's give.
    if (op->dtype.is_float8_e5m2() &&
        (std::isinf(value) || std::isnan(value))) {
      os << "fp8_e5_t::from_bits("
         << (std::isnan(value) ? "0x7e" : (value < 0 ? "0xfc" : "0x7c")) << ")";
    } else {
      os << name << "_t(" << lit.str() << ")";
    }
  } else if (op->dtype.is_float16()) {
    os << "((half_t)" << lit.str() << ")";
  } else if (op->dtype.bits() == 32 || op->dtype.bits() == 64) {
    os << lit.str();
  } else {
    TVM_FFI_THROW(ValueError)
        << "XPU backend does not support float immediate of type " << op->dtype;
  }
}

// T.cast(float32 -> float16 / bfloat16, round="rs", rbits=r), as CUDA's
// cvt.rs.satfinite.{f16x2,bf16x2}.f32: one rbits word feeds a pair of
// lanes, its low half the even lane and its high half the odd one, and a
// wider vector reuses it for every pair (the vectorizer only widens a cast
// whose rbits is the same for all its lanes). To float8_e4m3fn / float8_e5m2
// / float4_e2m1fn, as cvt.rs.satfinite.{e4m3x4,e5m2x4,e2m1x4}.f32: the word
// feeds four lanes, lanes 0 and 1 of each four taking its e / f bits and
// lanes 2 and 3 its a / b bits (tl::f32_to_*_rs in fp8.h).
void CodeGenTileLangXPU::PrintStochasticRoundCast(const CastNode *op,
                                                  std::ostream &os) {
  const DataType from = op->value.dtype();
  const DataType to = op->dtype;
  const bool half = to.is_float16() || to.is_bfloat16();
  const std::string name = to.is_float16()    ? "fp16"
                           : to.is_bfloat16() ? "bf16"
                                              : SmallFloatTypeName(to);
  bool sat = true;
  if (auto it = op->annotations.find("sat"); it != op->annotations.end()) {
    sat = Downcast<IntImm>((*it).second)->value != 0;
  }
  std::ostringstream dst;
  if (half) {
    dst << name;
  } else {
    dst << to.element_of();
  }
  TVM_FFI_CHECK(sat, ValueError)
      << "sat=false is not supported for stochastic rounding f32 -> "
      << dst.str()
      << ": the conversion saturates, as CUDA's cvt.rs.satfinite does";
  auto it = op->annotations.find("rbits");
  TVM_FFI_CHECK(it != op->annotations.end(), ValueError)
      << "round='rs' requires an rbits operand";
  const PrimExpr rbits = Downcast<PrimExpr>((*it).second);
  TVM_FFI_CHECK(rbits.dtype().is_scalar() &&
                    (rbits.dtype().is_int() || rbits.dtype().is_uint()) &&
                    rbits.dtype().bits() == 32,
                ValueError)
      << "rbits for a stochastically rounded cast must be a 32-bit integer "
         "scalar, got "
      << rbits.dtype();
  const std::string bits = "((uint)(" + PrintExpr(rbits) + "))";
  // The conversion of lane i of `lanes`, given the source and the word.
  std::string small;
  if (!half) {
    small = to.is_float4_e2m1fn() ? "e2m1"
            : to.is_float8_e5m2() ? "e5m2"
                                  : "e4m3";
  }
  auto convert = [&](int i, int lanes, const std::string &value,
                     const std::string &word) {
    std::ostringstream e;
    if (half) {
      e << "tl::cvt_f32_to_" << (to.is_float16() ? "f16" : "bf16") << "_rs("
        << value << ", " << word << (i % 2 ? " >> 16" : "") << ")";
    } else {
      const bool high = lanes >= 4 && i % 4 >= 2;
      e << name << "_t::from_bits(tl::f32_to_" << small << "_rs<"
        << (high ? "true" : "false") << ">(" << value << ", " << word << "))";
    }
    return e.str();
  };
  if (to.lanes() == 1) {
    os << convert(0, 1, PrintExpr(op->value), bits);
    return;
  }
  std::string src = SSAGetID(PrintExpr(op->value), from);
  std::string word = SSAGetID(bits, DataType::UInt(32));
  std::string ret = name_supply_->FreshName("_");
  PrintIndent();
  PrintType(to, stream);
  stream << ' ' << ret << ";\n";
  for (int i = 0; i < to.lanes(); ++i) {
    std::ostringstream value;
    PrintVecElemLoad(src, from, i, value);
    PrintVecElemStore(ret, to, i, convert(i, to.lanes(), value.str(), word));
  }
  os << ret;
}

void CodeGenTileLangXPU::VisitExpr_(const CastNode *op, std::ostream &os) {
  DataType from = op->value.dtype();
  DataType to = op->dtype;
  if (from == to) {
    PrintExpr(op->value, os);
    return;
  }
  const bool small_float =
      !SmallFloatTypeName(from).empty() || !SmallFloatTypeName(to).empty();
  if (auto it = op->annotations.find("round"); it != op->annotations.end()) {
    const std::string round = Downcast<StringImm>((*it).second)->value;
    const bool from_f32 = from.is_float() && from.bits() == 32;
    if (round == "rs" && from_f32 &&
        (to.is_float16() || to.is_bfloat16() || to.is_float8_e4m3fn() ||
         to.is_float8_e4m3() || to.is_float8_e5m2() || to.is_float4_e2m1fn())) {
      PrintStochasticRoundCast(op, os);
      return;
    }
    TVM_FFI_CHECK(to.is_tfloat32(), ValueError)
        << "round '" << round << "' is not supported for a cast from " << from
        << " to " << to
        << " by the XPU backend. Supported combinations: round='rn' from "
           "float32 to tfloat32, and round='rs' with an rbits operand from "
           "float32 to float16, bfloat16, float8_e4m3fn, float8_e5m2 or "
           "float4_e2m1fn. Other casts to fp8 and fp4 round to nearest even "
           "and saturate.";
  }
  // tfloat32 lives in a float, so a cast to it is a float copy unless it
  // asks for rounding: round="rn" keeps tf32's 10 mantissa bits.
  if (to.is_tfloat32() && op->annotations.count("round")) {
    const std::string round =
        Downcast<StringImm>(op->annotations.at("round"))->value;
    TVM_FFI_CHECK(round == "rn" && from.is_float() && from.bits() == 32,
                  ValueError)
        << "XPU backend supports only round='rn' for a cast from float32 to "
           "tfloat32, got round='"
        << round << "' for a cast from " << from << " to " << to;
    TVM_FFI_CHECK(!op->annotations.count("rbits"), ValueError)
        << "rbits is only supported with stochastic rounding, not round='rn'";
    bool sat = true;
    if (auto it = op->annotations.find("sat"); it != op->annotations.end()) {
      sat = Downcast<IntImm>((*it).second)->value != 0;
    }
    const std::string cvt =
        std::string("tl::cvt_f32_to_tf32_rn<") + (sat ? "true" : "false") + ">";
    if (to.lanes() == 1) {
      os << cvt << "(" << PrintExpr(op->value) << ")";
      return;
    }
    std::string src = SSAGetID(PrintExpr(op->value), from);
    std::string ret = name_supply_->FreshName("_");
    PrintIndent();
    PrintType(to, stream);
    stream << ' ' << ret << ";\n";
    for (int i = 0; i < to.lanes(); ++i) {
      std::ostringstream elem;
      elem << cvt << "(";
      PrintVecElemLoad(src, from, i, elem);
      elem << ")";
      PrintVecElemStore(ret, to, i, elem.str());
    }
    os << ret;
    return;
  }
  // int4 / uint4 values live in 8-bit registers; a cast wraps them to 4 bits.
  if (to.bits() == 4 && (to.is_int() || to.is_uint())) {
    const std::string sign = to.is_int() ? "true" : "false";
    if (to.lanes() == 1) {
      os << "tl::int4_wrap<" << sign << ">(" << PrintExpr(op->value) << ")";
    } else {
      os << "tl::int4_wrap_vec<" << sign << ", " << to.lanes() << ">("
         << PrintExpr(op->value) << ")";
    }
    return;
  }
  // bfloat16_t, fp8 and fp4 convert through float. float64 and 32- / 64-bit
  // integers go to their constructors instead, which round to odd on the way
  // (tl::detail::float_round_to_odd), so that the value rounds once.
  const bool wide_source =
      (from.is_float() && from.bits() == 64) ||
      ((from.is_int() || from.is_uint()) && from.bits() >= 32);
  const bool narrow_to = to.is_bfloat16() || !SmallFloatTypeName(to).empty();
  const bool through_float =
      ((from.is_bfloat16() && !to.is_float()) ||
       (to.is_bfloat16() && !from.is_float()) || small_float) &&
      !(wide_source && narrow_to);
  if (to.lanes() == 1) {
    os << "((";
    PrintType(to, os);
    os << ")";
    if (through_float) {
      os << "(float)";
    }
    os << "(" << PrintExpr(op->value) << "))";
    return;
  }
  if (IsNativeVector(from) && IsNativeVector(to)) {
    os << "__builtin_convertvector(" << PrintExpr(op->value) << ", ";
    PrintType(to, os);
    os << ")";
    return;
  }
  // float <-> bfloat16 vectors convert as a whole (common.h).
  const int lanes = to.lanes();
  const bool whole = lanes == 2 || lanes == 4 || lanes == 8 || lanes == 16;
  if (whole && from.is_float() && from.bits() == 32 && to.is_bfloat16()) {
    os << "tl::bf16_from_float(" << PrintExpr(op->value) << ")";
    return;
  }
  if (whole && from.is_bfloat16() && to.is_float() && to.bits() == 32) {
    os << "tl::float_from_bf16(" << PrintExpr(op->value) << ")";
    return;
  }
  // Element-wise conversion through float for other bfloat16 vectors.
  std::string src = SSAGetID(PrintExpr(op->value), from);
  for (int i = 0; i < to.lanes(); ++i) {
    std::ostringstream elem;
    elem << "((";
    PrintType(to.element_of(), elem);
    elem << (wide_source && narrow_to ? ")(" : ")(float)(");
    PrintVecElemLoad(src, from, i, elem);
    elem << "))";
    PrintVecElemLoadExpr(to, i, elem.str(), os);
  }
}

void CodeGenTileLangXPU::PrintMinMax(const PrimExpr &a, const PrimExpr &b,
                                     DataType t, const char *name,
                                     std::ostream &os) {
  if (t.is_scalar()) {
    os << "tl::" << name << "(" << PrintExpr(a) << ", " << PrintExpr(b) << ")";
    return;
  }
  std::string va = SSAGetID(PrintExpr(a), t);
  std::string vb = SSAGetID(PrintExpr(b), t);
  for (int i = 0; i < t.lanes(); ++i) {
    std::ostringstream elem;
    elem << "tl::" << name << "(";
    PrintVecElemLoad(va, t, i, elem);
    elem << ", ";
    PrintVecElemLoad(vb, t, i, elem);
    elem << ")";
    PrintVecElemLoadExpr(t, i, elem.str(), os);
  }
}

void CodeGenTileLangXPU::VisitExpr_(const MinNode *op, std::ostream &os) {
  PrintMinMax(op->a, op->b, op->dtype, "min", os);
}

void CodeGenTileLangXPU::VisitExpr_(const MaxNode *op, std::ostream &os) {
  PrintMinMax(op->a, op->b, op->dtype, "max", os);
}

namespace {

// Whether evaluating `expr` cannot fault and is cheap: variables,
// constants, arithmetic, comparisons and bitwise built-ins, with division
// only by nonzero constants. No loads, no other calls.
bool IsCheapAndSafe(const PrimExpr &expr) {
  bool ok = true;
  PostOrderVisit(expr, [&](const ffi::ObjectRef &node) {
    if (!ok) {
      return;
    }
    if (node.as<BufferLoadNode>() || node.as<LetNode>() ||
        node.as<ProducerLoadNode>()) {
      ok = false;
    } else if (const auto *call = node.as<CallNode>()) {
      ok = call->op.same_as(builtin::shift_left()) ||
           call->op.same_as(builtin::shift_right()) ||
           call->op.same_as(builtin::bitwise_and()) ||
           call->op.same_as(builtin::bitwise_or()) ||
           call->op.same_as(builtin::bitwise_xor()) ||
           call->op.same_as(builtin::bitwise_not());
    } else if (const auto *div = node.as<DivNode>()) {
      ok = is_const_int(div->b) && !is_zero(div->b);
    } else if (const auto *mod = node.as<ModNode>()) {
      ok = is_const_int(mod->b) && !is_zero(mod->b);
    } else if (const auto *fdiv = node.as<FloorDivNode>()) {
      ok = is_const_int(fdiv->b) && !is_zero(fdiv->b);
    } else if (const auto *fmod = node.as<FloorModNode>()) {
      ok = is_const_int(fmod->b) && !is_zero(fmod->b);
    }
  });
  return ok;
}

} // namespace

// Scalar && and || short-circuit: the right operand becomes conditional
// control flow, which IGC does not turn back into predication. When both
// operands are cheap and cannot fault, evaluate both (& and |): varlen
// attention's per-element mask (row out of range || column out of range)
// ran at 25 instead of 35 TFLOPS on BMG.
void CodeGenTileLangXPU::VisitExpr_(const AndNode *op, std::ostream &os) {
  if (op->dtype.is_scalar() && IsCheapAndSafe(op->a) && IsCheapAndSafe(op->b)) {
    os << "(" << PrintExpr(op->a) << " & " << PrintExpr(op->b) << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangXPU::VisitExpr_(const OrNode *op, std::ostream &os) {
  if (op->dtype.is_scalar() && IsCheapAndSafe(op->a) && IsCheapAndSafe(op->b)) {
    os << "(" << PrintExpr(op->a) << " | " << PrintExpr(op->b) << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangXPU::VisitExpr_(const SelectNode *op, std::ostream &os) {
  if (op->condition.dtype().is_scalar()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }
  // Vector condition: select lane by lane. The condition has no XPU type
  // of its own (clang's bool vectors are bit-packed; a vector comparison
  // gives a -1/0 integer vector of its operands' width), so it is held in
  // an `auto` variable and indexed.
  std::string cond = name_supply_->FreshName("_cond");
  std::string cond_value = PrintExpr(op->condition);
  PrintIndent();
  stream << "auto " << cond << " = " << cond_value << ";\n";
  std::string tval = SSAGetID(PrintExpr(op->true_value), op->dtype);
  std::string fval = SSAGetID(PrintExpr(op->false_value), op->dtype);
  for (int i = 0; i < op->dtype.lanes(); ++i) {
    std::ostringstream elem;
    elem << "(" << cond << "[" << i << "] ? ";
    PrintVecElemLoad(tval, op->dtype, i, elem);
    elem << " : ";
    PrintVecElemLoad(fval, op->dtype, i, elem);
    elem << ")";
    PrintVecElemLoadExpr(op->dtype, i, elem.str(), os);
  }
}

void CodeGenTileLangXPU::PrintCallExtern(Type ret_type,
                                         ffi::String global_symbol,
                                         const ffi::Array<PrimExpr> &args,
                                         bool skip_first_arg,
                                         std::ostream &os) { // NOLINT(*)
  int barrier_threads = 0;
  std::string barrier_key =
      AllReduceBarrierKey(static_cast<std::string>(global_symbol),
                          sub_group_size_, &barrier_threads);
  if (!barrier_key.empty()) {
    // The AllReduce takes the kernel's named barrier over its range.
    auto it = named_barrier_vars_.find(barrier_key);
    TVM_FFI_ICHECK(it != named_barrier_vars_.end());
    os << global_symbol << "(";
    for (size_t i = static_cast<size_t>(skip_first_arg); i < args.size(); ++i) {
      os << PrintExpr(args[i]) << ", ";
    }
    os << it->second << ")";
    return;
  }
  DataType ret_dtype = GetRuntimeDataType(ret_type);
  if (!ret_dtype.is_vector()) {
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg,
                              os);
    return;
  }
  // The tl:: math wrappers are scalar; emit one call per lane.
  std::string sret = name_supply_->FreshName("_");
  PrintIndent();
  PrintType(ret_dtype, stream);
  stream << ' ' << sret << ";\n";
  std::vector<std::string> sargs;
  size_t arg_begin = static_cast<size_t>(skip_first_arg);
  for (size_t i = arg_begin; i < args.size(); ++i) {
    sargs.push_back(SSAGetID(PrintExpr(args[i]), args[i].dtype()));
  }
  for (int i = 0; i < ret_dtype.lanes(); ++i) {
    std::ostringstream scall;
    scall << global_symbol << "(";
    for (size_t j = 0; j < sargs.size(); ++j) {
      if (j > 0) {
        scall << ", ";
      }
      if (args[arg_begin + j].dtype().is_vector()) {
        PrintVecElemLoad(sargs[j], args[arg_begin + j].dtype(), i, scall);
      } else {
        scall << sargs[j];
      }
    }
    scall << ")";
    PrintVecElemStore(sret, ret_dtype, i, scall.str());
  }
  os << sret;
}

void CodeGenTileLangXPU::VisitExpr_(const CallNode *op, std::ostream &os) {
  if (op->op.same_as(builtin::bitwise_not()) && op->dtype.is_bool()) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 1U);
    // C++ promotes bool to int for ~, which gives -1/-2 instead of a bool.
    PrintExpr(Not(op->args[0]), os);
    return;
  }
  auto print_call = [&](const std::string &name, size_t begin = 0) {
    os << name << "(";
    for (size_t i = begin; i < op->args.size(); ++i) {
      if (i > begin) {
        os << ", ";
      }
      os << PrintExpr(op->args[i]);
    }
    os << ")";
  };
  auto print_call_stmt = [&](const std::string &name, size_t begin = 0) {
    // Print the arguments first: an argument may print statements of its own
    // (CodeGenC's if_then_else declares a temporary and an if), which must
    // come before the call.
    std::vector<std::string> args;
    for (size_t i = begin; i < op->args.size(); ++i) {
      args.push_back(PrintExpr(op->args[i]));
    }
    PrintIndent();
    stream << name << "(";
    for (size_t i = 0; i < args.size(); ++i) {
      stream << (i ? ", " : "") << args[i];
    }
    stream << ");\n";
  };

  if (op->op.same_as(tl::rng_init())) {
    auto it = rng_state_vars_.find(op);
    TVM_FFI_ICHECK(it != rng_state_vars_.end())
        << "tl.rng_init was not seen by the AddFunction pre-scan";
    rng_state_ = it->second;
    std::string seed = PrintExpr(op->args[0]);
    std::string seq = PrintExpr(op->args[1]);
    std::string off = PrintExpr(op->args[2]);
    PrintIndent();
    stream << "tl::rng_init(" << rng_state_ << ", " << seed << ", " << seq
           << ", " << off << ");\n";
    return;
  }
  if (op->op.same_as(tl::rng_rand()) || op->op.same_as(tl::rng_rand_float())) {
    os << RngDraw(op, 1);
    return;
  }
  if (op->op.same_as(builtin::reinterpret()) && op->args.size() == 1U) {
    // A scalar fp4 is one byte holding its code, as on CUDA
    // (__nv_fp4_storage_t): reinterpreted as an 8-bit integer it zero-extends
    // the code, and an 8-bit integer becomes the code of its low nibble.
    {
      const DataType to = op->dtype;
      const DataType from = op->args[0].dtype();
      auto is_byte_int = [](DataType t) {
        return t.is_scalar() && t.bits() == 8 && (t.is_int() || t.is_uint());
      };
      if (from.is_scalar() && from.is_float4_e2m1fn() && is_byte_int(to)) {
        os << "((";
        PrintType(to, os);
        os << ")(" << PrintExpr(op->args[0]) << ").bits)";
        return;
      }
      if (to.is_scalar() && to.is_float4_e2m1fn() && is_byte_int(from)) {
        os << "fp4_e2_t::from_bits((uint8_t)(" << PrintExpr(op->args[0])
           << ") & 0xF)";
        return;
      }
    }
    TVM_FFI_ICHECK_EQ(op->dtype.lanes() * op->dtype.bits(),
                      op->args[0].dtype().lanes() * op->args[0].dtype().bits())
        << "reinterpret expects source and target to have the same number of "
           "bits";
    // int4 / uint4 vectors hold one value per byte in registers, so their
    // bits are packed or unpacked around the cast (common.h).
    const DataType to = op->dtype;
    const DataType from = op->args[0].dtype();
    auto is_int4 = [](DataType t) {
      return t.bits() == 4 && (t.is_int() || t.is_uint());
    };
    if (is_int4(to) && is_int4(from)) {
      TVM_FFI_ICHECK_EQ(to.lanes(), 1)
          << "reinterpret between int4 / uint4 vectors is a cast";
      os << "tl::int4_wrap<" << (to.is_int() ? "true" : "false") << ">("
         << PrintExpr(op->args[0]) << ")";
    } else if (is_int4(to)) {
      os << "tl::int4_unpack<" << (to.is_int() ? "true" : "false") << ", "
         << to.lanes() << ">(" << PrintExpr(op->args[0]) << ")";
    } else if (is_int4(from)) {
      os << "__builtin_bit_cast(";
      PrintType(to, os);
      os << ", tl::int4_pack<" << from.lanes() << ">(" << PrintExpr(op->args[0])
         << "))";
    } else {
      os << "__builtin_bit_cast(";
      PrintType(op->dtype, os);
      os << ", ";
      if (from.is_scalar() && (from.is_int() || from.is_uint()) &&
          from.bits() < 32) {
        // C++ promotes arithmetic on narrow integers to int, so a uint16
        // expression such as (a | b) << 10 has 4 bytes: cast it back to the
        // source type, whose size the bit cast needs.
        os << "(";
        PrintType(from, os);
        os << ")(";
        PrintExpr(op->args[0], os);
        os << ")";
      } else {
        PrintExpr(op->args[0], os);
      }
      os << ")";
    }
  } else if (op->op.same_as(builtin::thread_return())) {
    os << "return";
  } else if (op->op.same_as(tl::loop_break())) {
    PrintIndent();
    stream << "break;\n";
  } else if (op->op.same_as(tl::no_set_max_nreg()) ||
             op->op.same_as(tl::annotate_producer_reg_dealloc()) ||
             op->op.same_as(tl::annotate_consumer_reg_alloc())) {
    return;
  } else if (op->op.same_as(tl::pdl_trigger()) ||
             op->op.same_as(tl::pdl_sync())) {
    // Programmatic dependent launch lets the next kernel start before this
    // one finishes (trigger) and makes it wait for this one's results (sync).
    // Kernels on an XPU queue run one after another, so the wait always holds
    // and there is nothing to trigger.
    return;
  } else if (op->op.same_as(builtin::ptx_cp_async()) ||
             op->op.same_as(tl::ptx_cp_async())) {
    // XPU has no asynchronous global-to-SLM copy: copy in place, as ROCm's
    // cp_async_gs does. A wait covers only the calling thread's copies on
    // CUDA too, so a barrier still orders them for other threads.
    const int64_t bytes = CpAsyncBytes(op, op->op.same_as(tl::ptx_cp_async()));
    const std::string dst = PrintExpr(op->args[0]);
    const std::string src = PrintExpr(op->args[1]);
    PrintIndent();
    if (op->args.size() == 3) {
      stream << "tl::cp_async_gs<" << bytes << ">(" << dst << ", " << src
             << ");\n";
    } else {
      const std::string cond = PrintExpr(op->args[3]);
      stream << "tl::cp_async_gs_conditional<" << bytes << ">(" << dst << ", "
             << src << ", " << cond << ");\n";
    }
  } else if (op->op.same_as(builtin::ptx_commit_group()) ||
             op->op.same_as(builtin::ptx_wait_group())) {
    // The copies above are complete when they return.
    return;
  } else if (op->op.same_as(tl::sync_warp())) {
    PrintIndent();
    stream << "sycl::group_barrier(__tl_item.get_sub_group());\n";
  } else if (op->op.same_as(tl::sync_grid())) {
    // A barrier over the whole grid, with device-scope memory ordering, as
    // CUDA's cooperative_groups::this_grid().sync(). The kernel is launched
    // with use_root_sync (rt_mod_xpu.cc tags it), which keeps every
    // work-group resident.
    any_grid_sync_ = true;
    PrintIndent();
    stream << "sycl::group_barrier(sycl::ext::oneapi::experimental::"
              "this_work_item::get_root_group<3>());\n";
  } else if (op->op.same_as(tl::shfl_sync())) {
    CheckShuffleFitsSubGroup(op, "T.shfl_sync");
    print_call("tl::shfl", 1);
  } else if (op->op.same_as(tl::shfl_xor_sync())) {
    CheckShuffleFitsSubGroup(op, "T.shfl_xor");
    print_call("tl::shfl_xor", 1);
  } else if (op->op.same_as(tl::shfl_down_sync())) {
    CheckShuffleFitsSubGroup(op, "T.shfl_down");
    print_call("tl::shfl_down", 1);
  } else if (op->op.same_as(tl::shfl_up_sync())) {
    CheckShuffleFitsSubGroup(op, "T.shfl_up");
    print_call("tl::shfl_up", 1);
  } else if (op->op.same_as(tl::any_sync())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
    print_call("tl::any_sync", 1);
  } else if (op->op.same_as(tl::all_sync())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
    print_call("tl::all_sync", 1);
  } else if (op->op.same_as(tl::ballot_sync())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
    print_call("tl::ballot", 1);
  } else if (op->op.same_as(tl::ballot())) {
    print_call("tl::ballot");
  } else if (op->op.same_as(tl::activemask())) {
    os << "tl::activemask()";
  } else if (op->op.same_as(tl::get_lane_idx()) ||
             op->op.same_as(tl::get_warp_idx()) ||
             op->op.same_as(tl::get_warp_idx_sync()) ||
             op->op.same_as(tl::get_warp_group_idx())) {
    std::string name = Downcast<Op>(op->op)->name;
    print_call("tl::" + name.substr(name.find('.') + 1));
  } else if (op->op.same_as(tl::tl_shuffle_elect())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 1U);
    os << "tl::shuffle_elect<" << PrintExpr(op->args[0]) << ">()";
  } else if (op->op.same_as(tl::__ffs())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 1U) << "T.__ffs expects one argument.";
    DataType t = op->args[0].dtype();
    TVM_FFI_CHECK((t.is_int() || t.is_uint()) && t.is_scalar() &&
                      (t.bits() == 32 || t.bits() == 64),
                  ValueError)
        << "T.__ffs expects a 32-bit or 64-bit integer, got " << t;
    print_call("tl::ffs");
  } else if (op->op.same_as(tl::__fns())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 3U)
        << "T.__fns expects three arguments: mask, base, offset.";
    DataType t = op->args[0].dtype();
    TVM_FFI_CHECK((t.is_int() || t.is_uint()) && t.bits() == 32, ValueError)
        << "T.__fns expects a 32-bit integer mask, got " << t;
    print_call("tl::fns");
  } else if (op->op.same_as(tl::match_any_sync()) ||
             op->op.same_as(tl::match_all_sync())) {
    TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
    std::string name = Downcast<Op>(op->op)->name;
    print_call("tl::" + name.substr(name.find('.') + 1));
  } else if (op->op.same_as(tl::__ldg())) {
    // A load like any other: BMG has no separate read-only data path.
    const auto *load =
        op->args.empty() ? nullptr : op->args[0].as<BufferLoadNode>();
    TVM_FFI_ICHECK(load != nullptr && load->indices.size() == 1U)
        << "T.__ldg expects a flattened 1D BufferLoad.";
    os << GetBufferRef(op->dtype, load->buffer.get(), load->indices[0]);
  } else if (op->op.same_as(tl::ldg32()) || op->op.same_as(tl::ldg64()) ||
             op->op.same_as(tl::ldg128()) || op->op.same_as(tl::ldg256())) {
    std::string bits = Downcast<Op>(op->op)->name.substr(6);
    print_call(op->args.size() > 1 ? "tl::load_global_" + bits + "_conditional"
                                   : "tl::load_global_" + bits);
  } else if (op->op.same_as(tl::stg32()) || op->op.same_as(tl::stg64()) ||
             op->op.same_as(tl::stg128()) || op->op.same_as(tl::stg256())) {
    std::string bits = Downcast<Op>(op->op)->name.substr(6);
    print_call(op->args.size() > 2 ? "tl::store_global_" + bits + "_conditional"
                                   : "tl::store_global_" + bits);
  } else if (op->op.same_as(tl::lds32()) || op->op.same_as(tl::lds64()) ||
             op->op.same_as(tl::lds128())) {
    print_call("tl::load_shared_" + Downcast<Op>(op->op)->name.substr(6));
  } else if (op->op.same_as(tl::sts32()) || op->op.same_as(tl::sts64()) ||
             op->op.same_as(tl::sts128())) {
    print_call("tl::store_shared_" + Downcast<Op>(op->op)->name.substr(6));
  } else if (op->op.same_as(tl::named_barrier_arrive())) {
    TVM_FFI_THROW(ValueError)
        << "T.named_barrier_arrive is not supported by the XPU backend: "
           "IGC's named barriers only arrive and wait together; use "
           "T.sync_threads(barrier_id, thread_count) on both sides";
  } else if (op->op.same_as(tl::syncthreads_count())) {
    print_call("tl::syncthreads_count");
  } else if (op->op.same_as(tl::syncthreads_and())) {
    print_call("tl::syncthreads_and");
  } else if (op->op.same_as(tl::syncthreads_or())) {
    print_call("tl::syncthreads_or");
  } else if (op->op.same_as(tl::add2()) || op->op.same_as(tl::sub2()) ||
             op->op.same_as(tl::mul2()) || op->op.same_as(tl::fma2()) ||
             op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
             op->op.same_as(tl::max2_nan()) || op->op.same_as(tl::min2_nan()) ||
             op->op.same_as(tl::max_nan()) || op->op.same_as(tl::min_nan()) ||
             op->op.same_as(tl::abs2())) {
    std::string name = Downcast<Op>(op->op)->name;
    print_call("tl::" + name.substr(name.find('.') + 1));
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    print_call("tl::warp_reduce_sum");
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    print_call("tl::warp_reduce_max");
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    print_call("tl::warp_reduce_min");
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    print_call("tl::warp_reduce_bitand");
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    print_call("tl::warp_reduce_bitor");
  } else if (op->op.same_as(tl::device_assert())) {
    print_call("device_assert");
  } else if (op->op.same_as(tl::device_assert_with_msg())) {
    print_call("device_assert_with_msg");
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    print_call_stmt("AtomicAdd");
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    print_call("AtomicAddRet");
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    print_call_stmt("AtomicAddx2");
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    print_call_stmt("AtomicAddx4");
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op()) ||
             op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    // The previous values come back as the call's vector type.
    std::ostringstream vec;
    PrintType(op->dtype, vec);
    bool x2 = op->op.same_as(tl::atomic_addx2_ret_elem_op());
    print_call(std::string(x2 ? "AtomicAddx2Ret<" : "AtomicAddx4Ret<") +
               vec.str() + ">");
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    print_call("AtomicLoad");
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    print_call_stmt("AtomicStore");
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    print_call_stmt("AtomicOr");
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    print_call_stmt("AtomicMax");
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    print_call("AtomicMaxRet");
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    print_call_stmt("AtomicMin");
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    print_call("AtomicMinRet");
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

// A vector store into a private (register) array of 32-bit elements is
// written element by element. Through a vector pointer, IGC has to keep the
// array in a memory-like layout: in flash attention with 16 rows per
// sub-group, the rescale acc_o *= scores_scale stored as float4 spilled
// 8 KB (20 against 42 TFLOPS on BMG). 16-bit arrays, such as the fp16 P
// operand of attention's second GEMM, keep vector stores: element by
// element they cost that kernel 10%. Loads keep the vector form; they
// made no difference.
void CodeGenTileLangXPU::PrintVecStore(const BufferNode *buffer, DataType t,
                                       PrimExpr base,
                                       const std::string &value) {
  auto it = alloc_storage_scope_.find(buffer->data.get());
  const bool private_array =
      it != alloc_storage_scope_.end() &&
      (it->second == "local" || it->second.rfind("local.", 0) == 0) &&
      buffer->dtype.lanes() == 1 && buffer->dtype.bits() == 32;
  if (!private_array) {
    CodeGenC::PrintVecStore(buffer, t, base, value);
    return;
  }
  const int scope = BeginScope();
  const std::string v = SSAGetID(value, t);
  const std::string offset = SSAGetID(PrintExpr(base), base.dtype());
  const std::string vid = GetVarID(buffer->data.get());
  for (int i = 0; i < t.lanes(); ++i) {
    PrintIndent();
    stream << vid << '[' << offset << " + " << i << "] = ";
    PrintVecElemLoad(v, t, i, stream);
    stream << ";\n";
  }
  EndScope(scope);
}

void CodeGenTileLangXPU::VisitStmt_(const AllocBufferNode *op) {
  std::string vid = AllocVarID(op->buffer->data.get());
  std::string scope = GetPtrStorageScope(op->buffer->data);
  DataType dtype = op->buffer->dtype;
  alloc_storage_scope_[op->buffer->data.get()] = scope;

  auto opt_size = ffi::GetRef<AllocBuffer>(op).ConstantAllocationSize();
  PrintIndent();
  if (scope == "shared.dyn" && !opt_size.has_value()) {
    // The one launch-sized buffer lives in the kernel's work_group_memory
    // argument (HasLaunchSizedSharedBuffer).
    PrintType(dtype, stream);
    stream << "* " << vid << " = (";
    PrintType(dtype, stream);
    stream << "*)(&__tl_dyn_smem[0]);\n";
  } else if (scope == "shared" || scope == "shared.dyn") {
    TVM_FFI_CHECK(opt_size.has_value() && opt_size.value() > 0, ValueError)
        << "XPU backend requires a compile-time shared memory size for "
        << op->buffer->name << " (only shared.dyn buffers may be sized at "
        << "launch)";
    int64_t bytes = IsPackedInt4(op->buffer.get())
                        ? (opt_size.value() + 1) / 2
                        : opt_size.value() * dtype.bytes();
    int64_t words = (bytes + 15) / 16;
    // Checked against the limit once the whole kernel is printed
    // (CheckSharedMemoryFits).
    slm_bytes_ += words * 16;
    PrintType(dtype, stream);
    stream << "* " << vid << " = (";
    PrintType(dtype, stream);
    stream << "*)(*sycl::ext::oneapi::group_local_memory_for_overwrite<"
           << "tl::slm_word<" << slm_alloc_count_++ << ">[" << words
           << "]>(__tl_item.get_group()));\n";
  } else if (scope == "local.var") {
    PrimExpr init = make_const(dtype, 0);
    auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
    if (init_it != op->annotations.end()) {
      PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
      if (!user_init.dtype().is_void() && user_init.dtype() != dtype) {
        user_init = Cast(dtype, user_init);
      }
      init = user_init;
    }
    PrintType(dtype, stream);
    stream << ' ' << vid << " = " << PrintExpr(init) << ";\n";
  } else {
    // Other shared scopes name CUDA memories. LegalizeCUDAScopes maps or
    // rejects them; a register array in their place would give each
    // work-item its own copy of a buffer the work-group shares.
    TVM_FFI_CHECK(scope.rfind("shared", 0) != 0, ValueError)
        << "XPU backend does not support " << scope << " memory (buffer "
        << op->buffer->name << ")";
    TVM_FFI_CHECK(opt_size.has_value() && opt_size.value() > 0, ValueError)
        << "XPU backend requires a constant-size allocation for "
        << op->buffer->name;
    PrintType(dtype, stream);
    stream << ' ' << vid << '[' << opt_size.value() << "];\n";
  }
  RegisterHandleType(op->buffer->data.get(), dtype);
}

void CodeGenTileLangXPU::VisitStmt_(const AssertStmtNode *op) {
  // An assert in a kernel body becomes the device check of debug.h. The
  // inherited visitor prints the host error call TVMFFIErrorSetRaisedFromCStr
  // Parts and `return -1`, which do not compile in a kernel. As CUDA.
  std::string cond = PrintExpr(op->condition);
  PrintIndent();
  if (op->message_parts.empty()) {
    stream << "device_assert(" << cond << ");\n";
    return;
  }
  std::string message;
  for (const auto &part : op->message_parts) {
    message += part->value;
  }
  stream << "device_assert_with_msg(" << cond << ", ";
  PrintEscapedCString(message, stream);
  stream << ");\n";
}

void CodeGenTileLangXPU::VisitStmt_(const AttrStmtNode *op) {
  if (op->attr_key == tl::attr::kLexicalAllocScope) {
    PrintIndent();
    stream << "{\n";
    int scope = BeginScope();
    PrintStmt(op->body);
    EndScope(scope);
    PrintIndent();
    stream << "}\n";
    return;
  }
  if (op->attr_key == "threadblock_swizzle_pattern") {
    // T.use_swizzle: remap the work-group indices used below the attribute,
    // as the CUDA codegen does by shadowing blockIdx.
    const auto *call = op->value.as<CallNode>();
    TVM_FFI_ICHECK(call && call->op.same_as(builtin::tvm_tuple()) &&
                   call->args.size() == 2)
        << "threadblock_swizzle_pattern expects tvm_tuple(device_func, "
           "panel_size)";
    const auto *func = call->args[0].as<StringImmNode>();
    const auto *panel = call->args[1].as<IntImmNode>();
    TVM_FFI_ICHECK(func && panel && panel->value > 0);
    if (func->value != "rasterization2DRow" &&
        func->value != "rasterization2DColumn") {
      TVM_FFI_THROW(ValueError) << "T.use_swizzle order " << func->value
                                << " is not supported by the XPU backend";
    }
    const std::string block = name_supply_->FreshName("__tl_block");
    PrintIndent();
    stream << "const tl::BlockIndex " << block << " = tl::" << func->value
           << "<" << panel->value << ">(__tl_item);\n";
    const char *fields[] = {".x", ".y"};
    for (int i = 0; i < 2; ++i) {
      if (block_idx_vars_[i].has_value()) {
        const Var var = block_idx_vars_[i].value();
        var_idmap_[var.get()] =
            CastFromTo(block + fields[i], DataType::UInt(32), var.dtype());
      }
    }
    PrintStmt(op->body);
    return;
  }
  if (op->attr_key == "pragma_unroll_factor") {
    const auto *factor = op->value.as<IntImmNode>();
    ICHECK(factor) << "pragma_unroll_factor must be a constant";
    unroll_factor_[op->node.as<VarNode>()] = factor->value;
  }
  CodeGenC::VisitStmt_(op);
}

// Whether the variable of `loop` indexes a register array (a "local"
// allocation) in its body. IGC keeps such an array in registers only if the
// loop is unrolled, and LLVM leaves a short loop rolled when its body is
// large. LegalizeVectorizedLoop leaves such loops: an 8-wide vectorized loop
// becomes two float4 iterations of a serial loop. In attention backward
// this put three accumulators in 3 KB of private memory per thread and
// doubled the kernel's time.
bool CodeGenTileLangXPU::IndexesRegisterArray(const ForNode *loop) const {
  const VarNode *var = loop->loop_var.get();
  auto is_register_array = [&](const Buffer &buf) {
    auto it = alloc_storage_scope_.find(buf->data.get());
    return it != alloc_storage_scope_.end() &&
           (it->second == "local" || it->second.rfind("local.", 0) == 0);
  };
  auto uses_var = [&](const ffi::Array<PrimExpr> &indices) {
    for (const PrimExpr &index : indices) {
      if (UsesVar(index, [var](const VarNode *v) { return v == var; })) {
        return true;
      }
    }
    return false;
  };
  bool found = false;
  PostOrderVisit(loop->body, [&](const ffi::ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *load = node.as<BufferLoadNode>()) {
      found = is_register_array(load->buffer) && uses_var(load->indices);
    } else if (const auto *store = node.as<BufferStoreNode>()) {
      found = is_register_array(store->buffer) && uses_var(store->indices);
    }
  });
  return found;
}

void CodeGenTileLangXPU::VisitStmt_(const ForNode *op) {
  // Short serial loops over register arrays are unrolled; longer ones are
  // left to the compiler to bound code size. Other loops, such as the K loops
  // of DPAS GEMMs (which index global or shared memory), stay rolled:
  // unrolled, they made attention backward slower.
  constexpr int64_t kMaxRegisterLoopExtent = 8;
  const auto *extent = op->extent.as<IntImmNode>();
  const bool unroll_register_loop =
      op->kind == ForKind::kSerial && extent != nullptr &&
      extent->value <= kMaxRegisterLoopExtent && IndexesRegisterArray(op);
  if (op->kind == ForKind::kUnrolled || unroll_register_loop) {
    PrintIndent();
    auto factor = unroll_factor_.find(op->loop_var.get());
    if (op->kind == ForKind::kUnrolled && factor != unroll_factor_.end()) {
      stream << "#pragma unroll " << factor->second << "\n";
    } else {
      stream << "#pragma unroll\n";
    }
  }
  Stmt body = op->body;
  while (const auto *attr = body.as<AttrStmtNode>()) {
    if (attr->attr_key != tl::attr::kLexicalAllocScope) {
      break;
    }
    body = attr->body;
  }
  For loop = ffi::GetRef<For>(op);
  auto *loop_node = loop.CopyOnWrite();
  arith::Analyzer analyzer;
  loop_node->min = analyzer.Simplify(loop_node->min);
  loop_node->extent = analyzer.Simplify(loop_node->extent);
  if (loop_node->step.defined()) {
    loop_node->step = analyzer.Simplify(loop_node->step.value());
  }
  loop_node->body = body;
  CodeGenC::VisitStmt_(loop.get());
}

} // namespace codegen
} // namespace tvm
