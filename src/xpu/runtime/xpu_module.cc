/*!
 * \file tl/xpu/runtime/xpu_module.cc
 * \brief Runtime module and DeviceAPI for Intel XPU SYCL kernels.
 *
 * The module follows the CUDA/HIP module contract: SaveToBytes stores
 * [fmt][fmap][code][alignments], ffi.Module.load_from_bytes.xpu restores it
 * (modules saved before alignments were added have none), and each
 * kernel is exposed as a packed function taking the kernel arguments followed
 * by the launch extents. Launches go to PyTorch's current queue, obtained with
 * TVMFFIEnvGetStream(kDLOneAPI, device_id); PyTorch installs it through the
 * DLPack exchange API before calling into the host stub.
 *
 * All SYCL / Level Zero calls go through libtilelang_xpu_rt (see
 * xpu_rt_api.h), so this file has no oneAPI build or link dependency.
 */
#include "xpu/runtime/xpu_module.h"

#include <dlfcn.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "runtime/pack_args.h"
#include "runtime/thread_storage_scope.h"
#include "support/bytes_io.h"
#include "support/check.h"
#include "xpu/runtime/xpu_rt_api.h"

namespace tvm {
namespace tl {
namespace xpu {

using runtime::FunctionInfo;
using runtime::LaunchParamConfig;
using runtime::ThreadWorkLoad;

namespace {

// ---------------------------------------------------------------------------
// libtilelang_xpu_rt loader
// ---------------------------------------------------------------------------

struct XPURuntimeLib {
  tl_xpu_rt_last_error_t last_error{nullptr};
  tl_xpu_rt_program_create_t program_create{nullptr};
  tl_xpu_rt_program_destroy_t program_destroy{nullptr};
  tl_xpu_rt_get_kernel_t get_kernel{nullptr};
  tl_xpu_rt_launch_t launch{nullptr};
  tl_xpu_rt_default_queue_t default_queue{nullptr};
  tl_xpu_rt_alloc_device_t alloc_device{nullptr};
  tl_xpu_rt_free_device_t free_device{nullptr};
  tl_xpu_rt_check_host_pointer_t check_host_pointer{nullptr};

  std::string Error() const {
    const char *msg = last_error ? last_error() : nullptr;
    return msg ? std::string(msg) : std::string("unknown error");
  }
};

std::string DirectoryOfThisLibrary() {
  Dl_info info;
  if (dladdr(reinterpret_cast<void *>(&DirectoryOfThisLibrary), &info) == 0 ||
      info.dli_fname == nullptr) {
    return "";
  }
  std::string path(info.dli_fname);
  size_t pos = path.find_last_of('/');
  return pos == std::string::npos ? std::string() : path.substr(0, pos);
}

template <typename T> T LoadSymbol(void *handle, const char *name) {
  void *sym = dlsym(handle, name);
  TVM_FFI_CHECK(sym != nullptr, RuntimeError)
      << "libtilelang_xpu_rt is missing symbol " << name;
  return reinterpret_cast<T>(sym);
}

const XPURuntimeLib &GetXPURuntimeLib() {
  static XPURuntimeLib lib;
  static std::once_flag once;
  static std::string load_error;
  std::call_once(once, [] {
    std::vector<std::string> candidates;
    if (const char *env = std::getenv("TILELANG_XPU_RUNTIME_LIB")) {
      candidates.emplace_back(env);
    }
    std::string dir = DirectoryOfThisLibrary();
    if (!dir.empty()) {
      candidates.push_back(dir + "/libtilelang_xpu_rt.so");
    }
    candidates.emplace_back("libtilelang_xpu_rt.so");
    void *handle = nullptr;
    std::string errors;
    for (const auto &path : candidates) {
      handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) {
        break;
      }
      const char *err = dlerror();
      errors += "\n  " + path + ": " + (err ? err : "unknown error");
    }
    if (handle == nullptr) {
      load_error = "Cannot load libtilelang_xpu_rt.so, which is required to "
                   "launch XPU kernels. Build TileLang with -DUSE_XPU=ON and "
                   "import torch (with XPU support) before launching, so "
                   "PyTorch's libsycl is loaded. Tried:" +
                   errors;
      return;
    }
    auto abi_version =
        LoadSymbol<tl_xpu_rt_abi_version_t>(handle, "tl_xpu_rt_abi_version");
    if (abi_version() != TL_XPU_RT_ABI_VERSION) {
      load_error = "libtilelang_xpu_rt ABI version mismatch: expected " +
                   std::to_string(TL_XPU_RT_ABI_VERSION) + ", got " +
                   std::to_string(abi_version());
      return;
    }
    lib.last_error =
        LoadSymbol<tl_xpu_rt_last_error_t>(handle, "tl_xpu_rt_last_error");
    lib.program_create = LoadSymbol<tl_xpu_rt_program_create_t>(
        handle, "tl_xpu_rt_program_create");
    lib.program_destroy = LoadSymbol<tl_xpu_rt_program_destroy_t>(
        handle, "tl_xpu_rt_program_destroy");
    lib.get_kernel =
        LoadSymbol<tl_xpu_rt_get_kernel_t>(handle, "tl_xpu_rt_get_kernel");
    lib.launch = LoadSymbol<tl_xpu_rt_launch_t>(handle, "tl_xpu_rt_launch");
    lib.default_queue = LoadSymbol<tl_xpu_rt_default_queue_t>(
        handle, "tl_xpu_rt_default_queue");
    lib.alloc_device =
        LoadSymbol<tl_xpu_rt_alloc_device_t>(handle, "tl_xpu_rt_alloc_device");
    lib.free_device =
        LoadSymbol<tl_xpu_rt_free_device_t>(handle, "tl_xpu_rt_free_device");
    lib.check_host_pointer = LoadSymbol<tl_xpu_rt_check_host_pointer_t>(
        handle, "tl_xpu_rt_check_host_pointer");
  });
  TVM_FFI_CHECK(load_error.empty(), RuntimeError) << load_error;
  return lib;
}

// ---------------------------------------------------------------------------
// DeviceAPI
// ---------------------------------------------------------------------------

/*! \brief Device selected by the host stub's __tvm_set_device call. */
thread_local int current_device_id = 0;

/*!
 * \brief Minimal DeviceAPI registered as "device_api.oneapi".
 *
 * Because kDLOneAPI != kDLCPU, MakePackedAPI emits __tvm_set_device(14, id)
 * in the host stub, which resolves "device_api." + DLDeviceType2Str(14). On
 * the tvm_ffi path PyTorch owns tensors and streams, so this API records the
 * device for the following launch, and allocates only the workspaces of
 * T.alloc_global (TVMBackendAllocWorkspace in the host stub).
 */
class XPUDeviceAPI final : public runtime::DeviceAPI {
public:
  void SetDevice(Device dev) final { current_device_id = dev.device_id; }

  void GetAttr(Device dev, runtime::DeviceAttrKind kind, ffi::Any *rv) final {
    if (kind == runtime::kExist) {
      *rv = 1;
    }
  }

  void *AllocDataSpace(Device dev, size_t nbytes, size_t alignment,
                       DLDataType type_hint) final {
    const XPURuntimeLib &lib = GetXPURuntimeLib();
    void *ptr = nullptr;
    TVM_FFI_CHECK(lib.alloc_device(dev.device_id, nbytes, alignment, &ptr) == 0,
                  RuntimeError)
        << "Failed to allocate an XPU workspace: " << lib.Error();
    return ptr;
  }

  void FreeDataSpace(Device dev, void *ptr) final {
    // The kernels using the workspace may still be queued: wait for the
    // queue they were launched on (null: the runtime's own queue).
    const XPURuntimeLib &lib = GetXPURuntimeLib();
    void *queue = TVMFFIEnvGetStream(kDLOneAPI, dev.device_id);
    TVM_FFI_CHECK(lib.free_device(dev.device_id, queue, ptr) == 0, RuntimeError)
        << "Failed to free an XPU workspace: " << lib.Error();
  }

  void StreamSync(Device dev, TVMStreamHandle stream) final {}

  static XPUDeviceAPI *Global() {
    static auto *inst = new XPUDeviceAPI();
    return inst;
  }

protected:
  void CopyDataFromTo(const void *from, size_t from_offset, void *to,
                      size_t to_offset, size_t size, Device dev_from,
                      Device dev_to, DLDataType type_hint,
                      TVMStreamHandle stream) final {
    TVM_FFI_THROW(RuntimeError)
        << "XPUDeviceAPI does not implement CopyDataFromTo; copies are "
           "performed by PyTorch.";
  }
};

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

class XPUModuleNode : public ffi::ModuleObj {
public:
  XPUModuleNode(ffi::Bytes code, ffi::String fmt,
                ffi::Map<ffi::String, FunctionInfo> fmap,
                ffi::Map<ffi::String, ffi::String> source,
                XPUArgAlignments alignments, ffi::String build_options)
      : code_(std::move(code)), fmt_(std::move(fmt)), fmap_(std::move(fmap)),
        source_(std::move(source)), alignments_(std::move(alignments)),
        build_options_(std::move(build_options)) {}

  ~XPUModuleNode() {
    if (program_ != nullptr) {
      GetXPURuntimeLib().program_destroy(program_);
    }
  }

  const char *kind() const final { return kXPUModuleKind; }

  int GetPropertyMask() const final {
    return ffi::Module::kBinarySerializable | ffi::Module::kRunnable;
  }

  ffi::Optional<ffi::Function> GetFunction(const ffi::String &name) final;

  ffi::Bytes SaveToBytes() const final {
    std::string buffer;
    support::BytesOutStream stream(&buffer);
    stream.Write(fmt_);
    stream.Write(fmap_);
    stream.Write(code_);
    stream.Write(alignments_);
    stream.Write(build_options_);
    return ffi::Bytes(std::move(buffer));
  }

  ffi::String InspectSource(const ffi::String &format) const final {
    if (auto src = source_.Get(format)) {
      return src.value();
    }
    if (format.empty() || format == kXPUFormatSource) {
      if (auto src = source_.Get(kXPUFormatSource)) {
        return src.value();
      }
    }
    return ffi::String();
  }

  /*! \brief Kernel handle of \p name for the device behind \p queue. */
  void *GetKernel(void *queue, const std::string &name) {
    const XPURuntimeLib &lib = GetXPURuntimeLib();
    std::lock_guard<std::mutex> lock(mutex_);
    if (program_ == nullptr) {
      TVM_FFI_CHECK(fmt_ == kXPUFormatSPIRV || fmt_ == kXPUFormatNative,
                    RuntimeError)
          << "XPU module with format `" << fmt_
          << "` carries no device binary and cannot be launched";
      int format =
          fmt_ == kXPUFormatSPIRV ? kTLXPUBinarySPIRV : kTLXPUBinaryNative;
      TVM_FFI_CHECK(lib.program_create(code_.data(), code_.size(), format,
                                       build_options_.c_str(), &program_) == 0,
                    RuntimeError)
          << "Failed to create XPU program: " << lib.Error();
    }
    void *kernel = nullptr;
    std::string symbol = "__sycl_kernel_" + name;
    if (lib.get_kernel(program_, queue, symbol.c_str(), &kernel) != 0) {
      TVM_FFI_THROW(RuntimeError)
          << "Failed to load XPU kernel " << name << ": " << lib.Error();
    }
    return kernel;
  }

  /*! \brief Argument alignments of kernel \p name, empty if unknown. */
  std::vector<std::pair<int64_t, std::string>>
  ArgAlignments(const std::string &name) const {
    auto it = alignments_.find(name);
    return it == alignments_.end() ? decltype(it->second)() : it->second;
  }

private:
  ffi::Bytes code_;
  ffi::String fmt_;
  ffi::Map<ffi::String, FunctionInfo> fmap_;
  ffi::Map<ffi::String, ffi::String> source_;
  XPUArgAlignments alignments_;
  // Driver build options for SPIR-V, empty for a native zebin.
  ffi::String build_options_;
  std::mutex mutex_;
  void *program_{nullptr};
};

class XPUWrappedFunc {
public:
  void Init(XPUModuleNode *module, ffi::ObjectPtr<ffi::Object> module_ref,
            std::string name, const FunctionInfo &info) {
    module_ = module;
    module_ref_ = std::move(module_ref);
    name_ = std::move(name);
    launch_param_config_.Init(info->arg_types.size(), info->launch_param_tags);
    for (const DLDataType &t : info->arg_types) {
      bool is_pointer = t.code == kDLOpaqueHandle;
      arg_is_pointer_.push_back(is_pointer ? 1 : 0);
      arg_sizes_.push_back(is_pointer ? sizeof(void *)
                                      : static_cast<size_t>((t.bits + 7) / 8));
    }
    arg_alignments_ = module->ArgAlignments(name_);
  }

  void operator()(ffi::PackedArgs args, ffi::Any *rv, void **void_args) const {
    ThreadWorkLoad wl = launch_param_config_.Extract(args);
    TVM_FFI_CHECK(!wl.use_cluster_launch(), RuntimeError)
        << "XPU backend does not support cluster launch (" << name_ << ")";
    // wl.dyn_shmem_size sizes the local memory argument of kernels whose
    // shared memory size is symbolic; fixed-size shared memory is allocated
    // inside the kernel.
    int device_id = current_device_id;
    void *queue = TVMFFIEnvGetStream(kDLOneAPI, device_id);
    const XPURuntimeLib &lib = GetXPURuntimeLib();
    if (queue == nullptr) {
      // No XPU tensor argument, so TVM-FFI captured no torch.xpu stream.
      TVM_FFI_CHECK(lib.default_queue(device_id, &queue) == 0, RuntimeError)
          << "No sycl::queue for XPU device " << device_id << " to launch "
          << name_ << ": " << lib.Error();
    }
    CheckAlignment(void_args);
    void *kernel = module_->GetKernel(queue, name_);
    // CUDA-style x/y/z extents map to SYCL dimensions 2/1/0.
    std::array<size_t, 3> local = {wl.block_dim(2), wl.block_dim(1),
                                   wl.block_dim(0)};
    std::array<size_t, 3> global = {wl.grid_dim(2) * local[0],
                                    wl.grid_dim(1) * local[1],
                                    wl.grid_dim(0) * local[2]};
    // A zero extent is an error, as CUDA's launch rejects it (issue #1993):
    // a dynamic grid dimension of 0 usually means an empty input the host
    // code did not guard.
    for (int i = 0; i < 3; ++i) {
      TVM_FFI_CHECK(wl.grid_dim(i) > 0 && wl.block_dim(i) > 0, ValueError)
          << "XPU kernel " << name_ << " launched with an empty grid=("
          << wl.grid_dim(0) << ", " << wl.grid_dim(1) << ", " << wl.grid_dim(2)
          << "), block=(" << wl.block_dim(0) << ", " << wl.block_dim(1) << ", "
          << wl.block_dim(2) << "); every dimension must be at least 1";
    }
    const int flags = launch_param_config_.use_cooperative_launch()
                          ? kTLXPULaunchRootSync
                          : 0;
    if (lib.launch(queue, kernel, global.data(), local.data(),
                   static_cast<int>(arg_sizes_.size()), void_args,
                   arg_sizes_.data(), arg_is_pointer_.data(), wl.dyn_shmem_size,
                   flags) != 0) {
      TVM_FFI_THROW(RuntimeError)
          << "Failed to launch XPU kernel " << name_ << " with grid=("
          << wl.grid_dim(0) << ", " << wl.grid_dim(1) << ", " << wl.grid_dim(2)
          << "), block=(" << wl.block_dim(0) << ", " << wl.block_dim(1) << ", "
          << wl.block_dim(2) << "): " << lib.Error();
    }
  }

private:
  void CheckAlignment(void **void_args) const {
    for (size_t i = 0; i < arg_alignments_.size() && i < arg_sizes_.size();
         ++i) {
      const auto &[alignment, arg_name] = arg_alignments_[i];
      if (alignment <= 1 || !arg_is_pointer_[i]) {
        continue;
      }
      auto address =
          reinterpret_cast<uintptr_t>(*static_cast<void **>(void_args[i]));
      if (address % static_cast<uintptr_t>(alignment) == 0) {
        continue;
      }
      TVM_FFI_THROW(ValueError)
          << "XPU kernel " << name_ << ": argument " << arg_name
          << " is at address 0x" << std::hex << address << std::dec
          << ", which is not " << alignment << "-byte aligned, but the kernel "
          << "accesses it with " << alignment << "-byte vector loads or "
          << "stores. Pass a tensor whose data is " << alignment
          << "-byte aligned, for example by calling .clone() on it.";
    }
  }

  XPUModuleNode *module_{nullptr};
  ffi::ObjectPtr<ffi::Object> module_ref_;
  std::string name_;
  LaunchParamConfig launch_param_config_;
  std::vector<size_t> arg_sizes_;
  std::vector<int> arg_is_pointer_;
  std::vector<std::pair<int64_t, std::string>> arg_alignments_;
};

ffi::Optional<ffi::Function>
XPUModuleNode::GetFunction(const ffi::String &name) {
  auto info = fmap_.Get(name);
  if (!info.has_value()) {
    return ffi::Function();
  }
  XPUWrappedFunc f;
  f.Init(this, ffi::GetObjectPtr<ffi::Object>(this), name, info.value());
  return runtime::PackFuncVoidAddr(f, info.value()->arg_types,
                                   info.value()->arg_extra_tags);
}

ffi::Module XPUModuleLoadFromBytes(const ffi::Bytes &bytes) {
  support::BytesInStream stream(bytes);
  ffi::String fmt;
  ffi::Map<ffi::String, FunctionInfo> fmap;
  ffi::Bytes code;
  stream.Read(&fmt);
  TVM_FFI_ICHECK(stream.Read(&fmap));
  stream.Read(&code);
  XPUArgAlignments alignments;
  if (!stream.Read(&alignments)) {
    alignments.clear();
  }
  // Modules saved before build options were recorded have none.
  std::string build_options;
  if (!stream.Read(&build_options)) {
    build_options.clear();
  }
  return XPUModuleCreate(std::move(code), std::move(fmt), std::move(fmap),
                         ffi::Map<ffi::String, ffi::String>(),
                         std::move(alignments), ffi::String(build_options));
}

} // namespace

ffi::Module XPUModuleCreate(ffi::Bytes code, ffi::String fmt,
                            ffi::Map<ffi::String, FunctionInfo> fmap,
                            ffi::Map<ffi::String, ffi::String> source,
                            XPUArgAlignments alignments,
                            ffi::String build_options) {
  auto n = ffi::make_object<XPUModuleNode>(
      std::move(code), std::move(fmt), std::move(fmap), std::move(source),
      std::move(alignments), std::move(build_options));
  return ffi::Module(n);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("ffi.Module.load_from_bytes.xpu", XPUModuleLoadFromBytes)
      // A host-mapped buffer (T.annotate_host_mapped_buffers) is a pinned CPU
      // tensor: USM host memory, which XPU kernels address as the host does.
      .def("tl.xpu.get_host_mapped_pointer",
           [](void *host_ptr) -> void * {
             // Empty buffers have no storage to check.
             if (host_ptr == nullptr) {
               return nullptr;
             }
             const XPURuntimeLib &lib = GetXPURuntimeLib();
             if (lib.check_host_pointer(host_ptr) != 0) {
               TVM_FFI_THROW(ValueError)
                   << "Host-mapped buffer requires pinned host memory of the "
                      "XPU (torch.empty(..., pin_memory=True) with XPU as "
                      "the accelerator): "
                   << lib.last_error();
             }
             return host_ptr;
           })
      .def_packed("device_api.oneapi", [](ffi::PackedArgs, ffi::Any *rv) {
        *rv = static_cast<void *>(XPUDeviceAPI::Global());
      });
}

} // namespace xpu
} // namespace tl
} // namespace tvm
