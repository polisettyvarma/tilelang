/*!
 * \file tl/xpu/codegen/rt_mod_xpu.cc
 * \brief Build entry points for the Intel XPU backend.
 */
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/transform.h>

#include <string>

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

ffi::Module BuildTileLangXPU(IRModule mod, Target target) {
  std::string code = GenerateSYCLSource(mod, target);
  auto compile = Function::GetGlobal("tilelang_callback_xpu_compile");
  TVM_FFI_CHECK(compile.has_value(), RuntimeError)
      << "tilelang_callback_xpu_compile is not registered; import "
         "tilelang.xpu";
  tvm::transform::PassContext pass_ctx = tvm::transform::PassContext::Current();
  std::string binary =
      (*compile)(code, target, pass_ctx->config).cast<std::string>();
  Map<String, String> source_map;
  source_map.Set(tl::xpu::kXPUFormatSource, code);
  return tl::xpu::XPUModuleCreate(Bytes(binary.data(), binary.size()),
                                  String(tl::xpu::kXPUFormatSPIRV),
                                  ExtractFuncInfo(mod), source_map);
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
