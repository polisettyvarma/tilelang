/*!
 * \file tl/xpu/runtime/xpu_rt.cc
 * \brief SYCL / Level Zero side of the XPU runtime (libtilelang_xpu_rt.so).
 *
 * Built with icpx -fsycl and loaded by libtilelang with dlopen; see
 * xpu_rt_api.h. Device binaries are turned into Level Zero modules once per
 * (context, device) and wrapped as SYCL kernels with the Level Zero interop
 * API, so launches run on PyTorch's own sycl::queue.
 */
#include "xpu_rt_api.h"

#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#define TL_XPU_RT_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

thread_local std::string last_error;

int Fail(const std::string &msg) {
  last_error = msg;
  return -1;
}

const char *ZeResultName(ze_result_t r) {
  switch (r) {
  case ZE_RESULT_SUCCESS:
    return "ZE_RESULT_SUCCESS";
  case ZE_RESULT_ERROR_MODULE_BUILD_FAILURE:
    return "ZE_RESULT_ERROR_MODULE_BUILD_FAILURE";
  case ZE_RESULT_ERROR_INVALID_KERNEL_NAME:
    return "ZE_RESULT_ERROR_INVALID_KERNEL_NAME";
  case ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY:
    return "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY";
  case ZE_RESULT_ERROR_UNSUPPORTED_FEATURE:
    return "ZE_RESULT_ERROR_UNSUPPORTED_FEATURE";
  default:
    return "ze_result_t error";
  }
}

std::string ZeError(const char *what, ze_result_t r) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%x", static_cast<unsigned>(r));
  return std::string(what) + " failed with " + ZeResultName(r) + " (" + buf +
         ")";
}

struct Kernel {
  sycl::kernel kernel;
  // Level Zero argument count; one more than the caller's arguments when the
  // kernel takes a launch-sized local memory argument.
  uint32_t num_args;
};

struct DeviceProgram {
  ze_module_handle_t module{nullptr};
  std::unique_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
  std::map<std::string, std::unique_ptr<Kernel>> kernels;
};

struct Program {
  std::vector<unsigned char> binary;
  int format{kTLXPUBinarySPIRV};
  std::string build_options;
  std::mutex mutex;
  // Keyed by native (ze context, ze device).
  std::map<std::pair<void *, void *>, DeviceProgram> devices;
};

DeviceProgram &GetDeviceProgram(Program *prog, const sycl::context &ctx,
                                const sycl::device &dev) {
  auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
  auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
  auto key =
      std::make_pair(static_cast<void *>(zctx), static_cast<void *>(zdev));
  auto it = prog->devices.find(key);
  if (it != prog->devices.end()) {
    return it->second;
  }
  ze_module_desc_t desc = {};
  desc.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  desc.format = prog->format == kTLXPUBinaryNative ? ZE_MODULE_FORMAT_NATIVE
                                                   : ZE_MODULE_FORMAT_IL_SPIRV;
  desc.inputSize = prog->binary.size();
  desc.pInputModule = prog->binary.data();
  desc.pBuildFlags = prog->build_options.c_str();
  ze_module_handle_t zmod = nullptr;
  ze_module_build_log_handle_t log = nullptr;
  ze_result_t r = zeModuleCreate(zctx, zdev, &desc, &zmod, &log);
  if (r != ZE_RESULT_SUCCESS) {
    std::string msg = ZeError("zeModuleCreate", r);
    if (log != nullptr) {
      size_t size = 0;
      zeModuleBuildLogGetString(log, &size, nullptr);
      std::string text(size, '\0');
      zeModuleBuildLogGetString(log, &size, text.data());
      zeModuleBuildLogDestroy(log);
      msg += "\nBuild log:\n" + text;
    }
    throw std::runtime_error(msg);
  }
  if (log != nullptr) {
    zeModuleBuildLogDestroy(log);
  }
  DeviceProgram dp;
  dp.module = zmod;
  dp.bundle =
      std::make_unique<sycl::kernel_bundle<sycl::bundle_state::executable>>(
          sycl::make_kernel_bundle<sycl::backend::ext_oneapi_level_zero,
                                   sycl::bundle_state::executable>(
              {zmod, sycl::ext::oneapi::level_zero::ownership::transfer}, ctx));
  return prog->devices.emplace(key, std::move(dp)).first->second;
}

template <size_t N> struct Bytes {
  unsigned char data[N];
};

template <size_t N>
void SetArgBytes(sycl::handler &h, int index, const void *value) {
  Bytes<N> b;
  std::memcpy(b.data, value, N);
  h.set_arg(index, b);
}

} // namespace

TL_XPU_RT_EXPORT int tl_xpu_rt_abi_version(void) {
  return TL_XPU_RT_ABI_VERSION;
}

TL_XPU_RT_EXPORT const char *tl_xpu_rt_last_error(void) {
  return last_error.c_str();
}

TL_XPU_RT_EXPORT int tl_xpu_rt_program_create(const void *binary, size_t size,
                                              int format,
                                              const char *build_options,
                                              void **out_program) {
  try {
    auto *prog = new Program();
    const auto *bytes = static_cast<const unsigned char *>(binary);
    prog->binary.assign(bytes, bytes + size);
    prog->format = format;
    prog->build_options = build_options ? build_options : "";
    *out_program = prog;
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT void tl_xpu_rt_program_destroy(void *program) {
  // Kernel bundles own their Level Zero modules (ownership::transfer).
  delete static_cast<Program *>(program);
}

TL_XPU_RT_EXPORT int tl_xpu_rt_get_kernel(void *program, void *queue,
                                          const char *kernel_name,
                                          void **out_kernel) {
  try {
    auto *prog = static_cast<Program *>(program);
    auto *q = static_cast<sycl::queue *>(queue);
    if (q->get_backend() != sycl::backend::ext_oneapi_level_zero) {
      return Fail("XPU runtime requires a Level Zero backed sycl::queue");
    }
    std::lock_guard<std::mutex> lock(prog->mutex);
    sycl::context ctx = q->get_context();
    DeviceProgram &dp = GetDeviceProgram(prog, ctx, q->get_device());
    auto it = dp.kernels.find(kernel_name);
    if (it == dp.kernels.end()) {
      ze_kernel_desc_t kdesc = {};
      kdesc.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
      kdesc.pKernelName = kernel_name;
      ze_kernel_handle_t zk = nullptr;
      ze_result_t r = zeKernelCreate(dp.module, &kdesc, &zk);
      if (r != ZE_RESULT_SUCCESS) {
        return Fail(ZeError("zeKernelCreate", r) + " for " + kernel_name);
      }
      ze_kernel_properties_t props = {};
      props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      r = zeKernelGetProperties(zk, &props);
      if (r != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(zk);
        return Fail(ZeError("zeKernelGetProperties", r) + " for " +
                    kernel_name);
      }
      auto kernel = std::make_unique<Kernel>(
          Kernel{sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
                     {*dp.bundle, zk,
                      sycl::ext::oneapi::level_zero::ownership::transfer},
                     ctx),
                 props.numKernelArgs});
      it = dp.kernels.emplace(kernel_name, std::move(kernel)).first;
    }
    *out_kernel = it->second.get();
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

// Device `device_id` as PyTorch numbers it: the Level Zero GPUs in platform
// order. Throws for a device that does not exist.
static const sycl::device &XPUDevice(int device_id) {
  static const std::vector<sycl::device> gpus = [] {
    std::vector<sycl::device> out;
    for (const sycl::platform &p : sycl::platform::get_platforms()) {
      if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        continue;
      }
      for (const sycl::device &d :
           p.get_devices(sycl::info::device_type::gpu)) {
        out.push_back(d);
      }
    }
    return out;
  }();
  if (device_id < 0 || device_id >= static_cast<int>(gpus.size())) {
    throw std::runtime_error("XPU device " + std::to_string(device_id) +
                             " does not exist (" + std::to_string(gpus.size()) +
                             " Level Zero GPUs)");
  }
  return gpus[device_id];
}

// PyTorch's context for a device: its platform's default context.
static sycl::context XPUContext(const sycl::device &dev) {
  return dev.get_platform().ext_oneapi_get_default_context();
}

static sycl::queue *DefaultQueue(int device_id) {
  static std::mutex mutex;
  // Never destroyed: kernels may still be queued at process exit.
  static auto *queues = new std::map<int, std::unique_ptr<sycl::queue>>();
  std::lock_guard<std::mutex> lock(mutex);
  auto it = queues->find(device_id);
  if (it == queues->end()) {
    const sycl::device &dev = XPUDevice(device_id);
    it = queues
             ->emplace(device_id, std::make_unique<sycl::queue>(
                                      XPUContext(dev), dev,
                                      sycl::property::queue::in_order()))
             .first;
  }
  return it->second.get();
}

TL_XPU_RT_EXPORT int tl_xpu_rt_default_queue(int device_id, void **out_queue) {
  try {
    *out_queue = DefaultQueue(device_id);
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT int tl_xpu_rt_check_host_pointer(const void *ptr) {
  try {
    // All GPUs share their platform's default context.
    const sycl::context ctx = XPUContext(XPUDevice(0));
    const sycl::usm::alloc kind = sycl::get_pointer_type(ptr, ctx);
    if (kind == sycl::usm::alloc::host) {
      return 0;
    }
    return Fail(kind == sycl::usm::alloc::unknown
                    ? "not USM host memory of PyTorch's XPU context (ordinary "
                      "pageable CPU memory, or memory pinned for another "
                      "device)"
                    : "a device or shared USM allocation, not host memory");
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT int tl_xpu_rt_alloc_device(int device_id, size_t nbytes,
                                            size_t alignment, void **out_ptr) {
  try {
    const sycl::device &dev = XPUDevice(device_id);
    void *ptr = sycl::aligned_alloc_device(std::max<size_t>(alignment, 1),
                                           std::max<size_t>(nbytes, 1), dev,
                                           XPUContext(dev));
    if (ptr == nullptr) {
      return Fail("cannot allocate " + std::to_string(nbytes) +
                  " bytes on XPU device " + std::to_string(device_id));
    }
    *out_ptr = ptr;
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT int tl_xpu_rt_free_device(int device_id, void *queue,
                                           void *ptr) {
  try {
    if (ptr == nullptr) {
      return 0;
    }
    auto *q = queue != nullptr ? static_cast<sycl::queue *>(queue)
                               : DefaultQueue(device_id);
    if (q->ext_oneapi_get_state() ==
        sycl::ext::oneapi::experimental::queue_state::recording) {
      // A recording queue cannot be waited for, and freeing the workspace
      // would leave the graph's replays using released memory.
      return Fail("T.alloc_global workspaces cannot be captured in an XPU "
                  "graph (torch.xpu.graph): pass a buffer allocated with "
                  "torch as a kernel argument instead");
    }
    q->wait();
    sycl::free(ptr, XPUContext(XPUDevice(device_id)));
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT int
tl_xpu_rt_launch(void *queue, void *kernel, const size_t global[3],
                 const size_t local[3], int num_args, void *const *arg_values,
                 const size_t *arg_sizes, const int *arg_is_pointer,
                 size_t dyn_local_bytes, int flags) {
  try {
    auto *q = static_cast<sycl::queue *>(queue);
    auto *kern = static_cast<Kernel *>(kernel);
    sycl::kernel *k = &kern->kernel;
    const bool dyn_local =
        kern->num_args == static_cast<uint32_t>(num_args) + 1;
    if (!dyn_local && kern->num_args != static_cast<uint32_t>(num_args)) {
      return Fail("kernel takes " + std::to_string(kern->num_args) +
                  " arguments, but " + std::to_string(num_args) +
                  " were passed");
    }
    sycl::nd_range<3> range(sycl::range<3>(global[0], global[1], global[2]),
                            sycl::range<3>(local[0], local[1], local[2]));
    const bool root_sync = (flags & kTLXPULaunchRootSync) != 0;
    if (root_sync) {
      namespace syclex = sycl::ext::oneapi::experimental;
      // Level Zero records a root-sync (cooperative) launch, but cannot
      // instantiate a graph holding one (urGraphInstantiateGraphExp returns
      // UR_RESULT_ERROR_UNSUPPORTED_FEATURE); say so at the launch instead.
      if (q->ext_oneapi_get_state() == syclex::queue_state::recording) {
        return Fail("a kernel that synchronizes its whole grid (T.sync_grid) "
                    "cannot be captured in an XPU graph (torch.xpu.graph): "
                    "Level Zero graphs do not support root-sync launches; "
                    "launch it outside the graph");
      }
      // A grid-wide barrier needs every work-group resident at once.
      const size_t groups = range.get_group_range().size();
      const size_t max_groups = k->ext_oneapi_get_info<
          syclex::info::kernel_queue_specific::max_num_work_groups>(
          *q, range.get_local_range(), dyn_local ? dyn_local_bytes : 0);
      if (groups > max_groups) {
        return Fail("the kernel synchronizes its whole grid (T.sync_grid), "
                    "so all its work-groups must be resident at once, but " +
                    std::to_string(groups) +
                    " work-groups were launched and "
                    "the device holds at most " +
                    std::to_string(max_groups) +
                    " of this kernel's work-groups");
      }
    }
    q->submit([&](sycl::handler &h) {
      for (int i = 0; i < num_args; ++i) {
        if (arg_is_pointer[i]) {
          h.set_arg(i, *static_cast<void *const *>(arg_values[i]));
          continue;
        }
        switch (arg_sizes[i]) {
        case 1:
          SetArgBytes<1>(h, i, arg_values[i]);
          break;
        case 2:
          SetArgBytes<2>(h, i, arg_values[i]);
          break;
        case 4:
          SetArgBytes<4>(h, i, arg_values[i]);
          break;
        case 8:
          SetArgBytes<8>(h, i, arg_values[i]);
          break;
        default:
          throw std::runtime_error("unsupported kernel argument size " +
                                   std::to_string(arg_sizes[i]));
        }
      }
      if (dyn_local) {
        // The kernel's trailing work_group_memory<unsigned char[]> argument.
        h.set_arg(num_args,
                  sycl::local_accessor<unsigned char, 1>(
                      sycl::range<1>(std::max<size_t>(dyn_local_bytes, 1)), h));
      }
      if (root_sync) {
        namespace syclex = sycl::ext::oneapi::experimental;
        syclex::nd_launch(h,
                          syclex::launch_config(
                              range, syclex::properties{syclex::use_root_sync}),
                          *k);
      } else {
        h.parallel_for(range, *k);
      }
    });
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}
