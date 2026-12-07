/*!
 * \file tl/xpu/target.cc
 * \brief Intel XPU (SYCL / Level Zero) target kind registration.
 *
 * TVM does not register a oneAPI target kind, so TileLang owns it, in the same
 * way it owns the Ascend kind. The DLPack device type is kDLOneAPI (14), which
 * is what PyTorch XPU tensors report through DLPack.
 *
 * Hardware limits come from a per-architecture table, keyed by `arch`, so
 * `{"kind": "xpu", "arch": "bmg"}` gets correct values without a device to
 * query. TVM applies attribute defaults before the canonicalizer runs, so these
 * attributes have no schema default: the canonicalizer fills only the ones the
 * user left unset. When a device is visible, tilelang/xpu/target.py further
 * fills unset values from torch.xpu.
 */

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/target/target.h>
#include <tvm/target/target_kind.h>

#include <cstdint>
#include <string>

#include "dlpack/dlpack.h"

namespace tvm {
namespace {

namespace refl = tvm::ffi::reflection;

/*! \brief Per-work-group hardware limits of one Intel GPU architecture. */
struct XPUArchLimits {
  const char *arch;
  // Shared local memory available to one work-group, in bytes.
  int64_t max_shared_memory_per_block;
  // Maximum work-group size.
  int64_t max_threads_per_block;
};

// Values match what torch.xpu reports on the device (local_mem_size,
// max_work_group_size). Add an entry only after measuring on hardware.
constexpr XPUArchLimits kXPUArchLimits[] = {
    // Battlemage (Xe2), e.g. Arc Pro B60.
    {"bmg", 128 * 1024, 1024},
};

// Used when `arch` is unset or not in the table: limits every supported
// architecture satisfies.
constexpr XPUArchLimits kXPUFallbackLimits = {"", 64 * 1024, 1024};

const XPUArchLimits &LookupXPUArchLimits(const std::string &arch) {
  for (const XPUArchLimits &limits : kXPUArchLimits) {
    if (arch == limits.arch) {
      return limits;
    }
  }
  return kXPUFallbackLimits;
}

void SetIfUnset(ffi::Map<ffi::String, ffi::Any> *target, const char *key,
                int64_t value) {
  if (!target->count(key)) {
    target->Set(key, value);
  }
}

ffi::Map<ffi::String, ffi::Any>
CanonicalizeXPUTarget(ffi::Map<ffi::String, ffi::Any> target) {
  std::string arch;
  if (auto it = target.find("arch"); it != target.end()) {
    arch = (*it).second.cast<ffi::String>();
  }
  const XPUArchLimits &limits = LookupXPUArchLimits(arch);
  SetIfUnset(&target, "max_shared_memory_per_block",
             limits.max_shared_memory_per_block);
  SetIfUnset(&target, "max_threads_per_block", limits.max_threads_per_block);
  // TVM passes read max_num_threads; keep it equal to the work-group limit
  // unless set explicitly.
  int64_t max_threads = target.at("max_threads_per_block").cast<int64_t>();
  SetIfUnset(&target, "max_num_threads", max_threads);
  // Xe2 runs sub-groups of 16 or 32 work-items. DPAS and 2D block I/O need
  // 16, so T.gemm uses FMA at 32.
  if (auto it = target.find("thread_warp_size"); it != target.end()) {
    int64_t size = (*it).second.cast<int64_t>();
    if (size != 16 && size != 32) {
      TVM_FFI_THROW(ValueError)
          << "XPU thread_warp_size (the sub-group size) must be 16 or 32, got "
          << size;
    }
  }
  return target;
}

} // namespace

TVM_REGISTER_TARGET_KIND("xpu", kDLOneAPI)
    // ocloc device name of the GPU architecture, e.g. "bmg".
    .add_attr_option<ffi::String>("arch")
    // Filled per architecture by CanonicalizeXPUTarget.
    .add_attr_option<int64_t>("max_num_threads")
    .add_attr_option<int64_t>("max_threads_per_block")
    .add_attr_option<int64_t>("max_shared_memory_per_block")
    // The sub-group size kernels are compiled with (TL_XPU_KERNEL): 16, which
    // DPAS and 2D block I/O on Xe2 require, or 32.
    .add_attr_option<int64_t>("thread_warp_size", refl::DefaultValue(16))
    // SYCL kernels return void.
    .add_attr_option<bool>("supports_kernel_status_return",
                           refl::DefaultValue(false))
    .set_default_keys({"xpu", "gpu"})
    .set_target_canonicalizer(CanonicalizeXPUTarget);

} // namespace tvm
