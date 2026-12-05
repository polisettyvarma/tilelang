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

struct DeviceProgram {
  ze_module_handle_t module{nullptr};
  std::unique_ptr<sycl::kernel_bundle<sycl::bundle_state::executable>> bundle;
  std::map<std::string, std::unique_ptr<sycl::kernel>> kernels;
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
      auto kernel = std::make_unique<sycl::kernel>(
          sycl::make_kernel<sycl::backend::ext_oneapi_level_zero>(
              {*dp.bundle, zk,
               sycl::ext::oneapi::level_zero::ownership::transfer},
              ctx));
      it = dp.kernels.emplace(kernel_name, std::move(kernel)).first;
    }
    *out_kernel = it->second.get();
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}

TL_XPU_RT_EXPORT int
tl_xpu_rt_launch(void *queue, void *kernel, const size_t global[3],
                 const size_t local[3], int num_args, void *const *arg_values,
                 const size_t *arg_sizes, const int *arg_is_pointer) {
  try {
    auto *q = static_cast<sycl::queue *>(queue);
    auto *k = static_cast<sycl::kernel *>(kernel);
    sycl::nd_range<3> range(sycl::range<3>(global[0], global[1], global[2]),
                            sycl::range<3>(local[0], local[1], local[2]));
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
      h.parallel_for(range, *k);
    });
    return 0;
  } catch (const std::exception &e) {
    return Fail(e.what());
  }
}
