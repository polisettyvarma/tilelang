/*!
 * \file tl/xpu/codegen/rt_mod_xpu.cc
 * \brief Build entry points for the Intel XPU backend.
 */
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "codegen_xpu.h"
#include "config.h"
#include "op/builtin.h"
#include "runtime/metadata.h"
#include "support/check.h"
#include "xpu/runtime/xpu_module.h"

namespace tvm {
namespace codegen {

using namespace ffi;

namespace {

Map<String, runtime::FunctionInfo> ExtractFuncInfo(const IRModule &mod) {
  Map<String, runtime::FunctionInfo> fmap;
  for (auto kv : mod->functions) {
    TVM_FFI_ICHECK(kv.second->IsInstance<tirx::PrimFuncNode>())
        << "Can only lower IR Module with PrimFuncs";
    auto f = Downcast<tirx::PrimFunc>(kv.second);
    Array<DLDataType> arg_types;
    for (const auto &param : f->params) {
      DataType dtype = param.dtype();
      // SYCL kernels cannot take bool arguments portably; pass int32.
      if (dtype.is_bool()) {
        dtype = DataType::Int(32);
      }
      arg_types.push_back(dtype);
    }
    Array<String> launch_param_tags;
    // T.sync_grid needs every work-group resident: a root-sync launch, the
    // SYCL counterpart of CUDA's cooperative launch. The tag goes before the
    // kernel's launch params, whose dynamic shared memory tag must be last.
    bool grid_sync = false;
    tirx::PostOrderVisit(f->body, [&](const ObjectRef &node) {
      if (const auto *call = node.as<tirx::CallNode>()) {
        grid_sync = grid_sync || call->op.same_as(tl::sync_grid());
      }
    });
    if (grid_sync) {
      launch_param_tags.push_back(runtime::launch_param::kUseCooperativeLaunch);
    }
    if (auto opt = f->GetAttr<Array<String>>(tirx::attr::kKernelLaunchParams)) {
      for (const auto &tag : opt.value()) {
        launch_param_tags.push_back(tag);
      }
    }
    auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
    TVM_FFI_ICHECK(global_symbol.has_value());
    String name = global_symbol.value();
    fmap.Set(name,
             runtime::FunctionInfo(name, arg_types, launch_param_tags, {}));
  }
  return fmap;
}

/*!
 * \brief Bytes of the widest vector access to each pointer parameter of each
 * kernel in `mod`.
 *
 * A vector load or store of n bytes is emitted as a load or store of an n-byte
 * vector type, which assumes the address is n-byte aligned (rounded up to a
 * power of two, as for 3-element vectors). Vectorization proves the offsets
 * are multiples of the vector width, so the base pointer needs that
 * alignment. Accesses through 2D block I/O check alignment at run time and are
 * not counted (they take a scalar fallback).
 */
tl::xpu::XPUArgAlignments ExtractArgAlignments(const IRModule &mod) {
  tl::xpu::XPUArgAlignments alignments;
  for (const auto &kv : mod->functions) {
    auto f = Downcast<tirx::PrimFunc>(kv.second);
    std::unordered_map<const tirx::VarNode *, int64_t> widest;
    auto note = [&widest](const tirx::Buffer &buffer, DataType access) {
      if (access.lanes() <= 1) {
        return;
      }
      int64_t bytes =
          (static_cast<int64_t>(access.bits()) * access.lanes() + 7) / 8;
      int64_t aligned = 1;
      while (aligned < bytes) {
        aligned *= 2;
      }
      int64_t &entry = widest[buffer->data.get()];
      entry = std::max(entry, aligned);
    };
    tirx::PostOrderVisit(f->body, [&](const ObjectRef &node) {
      if (const auto *load = node.as<tirx::BufferLoadNode>()) {
        note(load->buffer, load->dtype);
      } else if (const auto *store = node.as<tirx::BufferStoreNode>()) {
        note(store->buffer, store->value.dtype());
      }
    });
    std::vector<std::pair<int64_t, std::string>> args;
    bool any = false;
    for (const tirx::Var &param : f->params) {
      auto it = widest.find(param.get());
      int64_t alignment = it == widest.end() ? 0 : it->second;
      any = any || alignment > 1;
      args.emplace_back(alignment, std::string(param->name_hint));
    }
    if (any) {
      auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
      TVM_FFI_ICHECK(global_symbol.has_value());
      alignments[std::string(global_symbol.value())] = std::move(args);
    }
  }
  return alignments;
}

std::string GenerateSYCLSource(const IRModule &mod, const Target &target) {
  // A kernel's own target carries the sub-group size the pipeline chose for
  // it (tl.xpu_auto_sub_group_size); one module is one kernel launch's code.
  Target kernel_target = target;
  for (auto kv : mod->functions) {
    if (auto f = kv.second.as<PrimFuncNode>()) {
      if (auto t = f->GetAttr<Target>(tvm::attr::kTarget)) {
        kernel_target = t.value();
        break;
      }
    }
  }
  CodeGenTileLangXPU cg(kernel_target);
  cg.Init(/*output_ssa=*/false);
  cg.SetEmitLineDirectives(tl::tl_config::EmitLineDirectivesEnabled());
  for (auto kv : mod->functions) {
    TVM_FFI_ICHECK(kv.second->IsInstance<PrimFuncNode>())
        << "CodeGenTileLangXPU: Can only take PrimFunc";
    auto f = Downcast<PrimFunc>(kv.second);
    auto calling_conv = f->GetAttr<Integer>(tvm::attr::kCallingConv);
    TVM_FFI_ICHECK(calling_conv == CallingConv::kDeviceKernelLaunch);
    cg.AddFunction(kv.first, f);
  }
  std::string code = cg.Finish();
  if (auto f = Function::GetGlobal("tilelang_callback_xpu_postproc")) {
    code = (*f)(code, target).cast<std::string>();
  }
  return code;
}

/*!
 * \brief Largest work-group size over the kernels of `mod`, or -1 if any
 * kernel's thread extent is not a constant.
 */
int64_t MaxThreadsPerBlock(const IRModule &mod) {
  int64_t max_threads = 0;
  for (const auto &kv : mod->functions) {
    const auto *f = kv.second.as<PrimFuncNode>();
    if (f == nullptr) {
      continue;
    }
    int64_t threads = 1;
    std::unordered_set<std::string> seen;
    tirx::PostOrderVisit(f->body, [&](const ObjectRef &node) {
      const auto *attr = node.as<AttrStmtNode>();
      if (attr == nullptr || attr->attr_key != tirx::attr::thread_extent) {
        return;
      }
      const auto *iv = attr->node.as<IterVarNode>();
      std::string tag = iv ? std::string(iv->thread_tag) : "";
      if (tag.rfind("threadIdx.", 0) != 0 || !seen.insert(tag).second) {
        return;
      }
      const auto *extent = attr->value.as<IntImmNode>();
      threads =
          (extent != nullptr && threads >= 0) ? threads * extent->value : -1;
    });
    if (threads < 0) {
      return -1;
    }
    max_threads = std::max(max_threads, threads);
  }
  return max_threads;
}

bool IsELF(const std::string &binary) {
  return binary.size() >= 4 && binary.compare(0, 4,
                                              "\x7f"
                                              "ELF") == 0;
}

ffi::Module BuildTileLangXPU(IRModule mod, Target target) {
  std::string code = GenerateSYCLSource(mod, target);
  auto compile = Function::GetGlobal("tilelang_callback_xpu_compile");
  TVM_FFI_CHECK(compile.has_value(), RuntimeError)
      << "tilelang_callback_xpu_compile is not registered; import "
         "tilelang.xpu";
  tvm::transform::PassContext pass_ctx = tvm::transform::PassContext::Current();
  // The callback returns SPIR-V, or a native zebin (an ELF image) when it
  // knows the target architecture.
  std::string binary =
      (*compile)(code, target, pass_ctx->config, MaxThreadsPerBlock(mod))
          .cast<std::string>();
  const bool native = IsELF(binary);
  const char *fmt =
      native ? tl::xpu::kXPUFormatNative : tl::xpu::kXPUFormatSPIRV;
  // The driver compiles SPIR-V when the module loads; it needs the options
  // ocloc would get for a native build (e.g. exact fp32 division).
  String build_options;
  if (!native) {
    auto options =
        Function::GetGlobal("tilelang_callback_xpu_spirv_build_options");
    TVM_FFI_CHECK(options.has_value(), RuntimeError)
        << "tilelang_callback_xpu_spirv_build_options is not registered; "
           "import tilelang.xpu";
    build_options = (*options)(pass_ctx->config).cast<String>();
  }
  Map<String, String> source_map;
  source_map.Set(tl::xpu::kXPUFormatSource, code);
  return tl::xpu::XPUModuleCreate(Bytes(binary.data(), binary.size()),
                                  String(fmt), ExtractFuncInfo(mod), source_map,
                                  ExtractArgAlignments(mod), build_options);
}

ffi::Module BuildTileLangXPUWithoutCompile(IRModule mod, Target target) {
  std::string code = GenerateSYCLSource(mod, target);
  Map<String, String> source_map;
  source_map.Set(tl::xpu::kXPUFormatSource, code);
  return tl::xpu::XPUModuleCreate(Bytes(), String(tl::xpu::kXPUFormatSource),
                                  ExtractFuncInfo(mod), source_map,
                                  ExtractArgAlignments(mod));
}

} // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef()
      .def("target.build.tilelang_xpu", BuildTileLangXPU)
      .def("target.build.tilelang_xpu_without_compile",
           BuildTileLangXPUWithoutCompile);
}

} // namespace codegen
} // namespace tvm
