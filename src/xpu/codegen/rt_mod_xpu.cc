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
#include <unordered_set>

#include "codegen_xpu.h"
#include "config.h"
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

std::string GenerateSYCLSource(const IRModule &mod, const Target &target) {
  CodeGenTileLangXPU cg(target);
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
  const char *fmt =
      IsELF(binary) ? tl::xpu::kXPUFormatNative : tl::xpu::kXPUFormatSPIRV;
  Map<String, String> source_map;
  source_map.Set(tl::xpu::kXPUFormatSource, code);
  return tl::xpu::XPUModuleCreate(Bytes(binary.data(), binary.size()),
                                  String(fmt), ExtractFuncInfo(mod),
                                  source_map);
}

ffi::Module BuildTileLangXPUWithoutCompile(IRModule mod, Target target) {
  std::string code = GenerateSYCLSource(mod, target);
  Map<String, String> source_map;
  source_map.Set(tl::xpu::kXPUFormatSource, code);
  return tl::xpu::XPUModuleCreate(Bytes(), String(tl::xpu::kXPUFormatSource),
                                  ExtractFuncInfo(mod), source_map);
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
