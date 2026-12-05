/*!
 * \file tl/xpu/runtime/xpu_module.h
 * \brief Runtime module for Intel XPU SYCL kernels.
 */
#ifndef TVM_TL_XPU_RUNTIME_XPU_MODULE_H_
#define TVM_TL_XPU_RUNTIME_XPU_MODULE_H_

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>

#include "runtime/metadata.h"

namespace tvm {
namespace tl {
namespace xpu {

/*! \brief Module kind; also selects ffi.Module.load_from_bytes.xpu. */
constexpr const char *kXPUModuleKind = "xpu";
/*! \brief Device binary formats stored in the module. */
constexpr const char *kXPUFormatSPIRV = "spv";
constexpr const char *kXPUFormatNative = "zebin";
/*! \brief Format of a module that only carries generated SYCL source. */
constexpr const char *kXPUFormatSource = "sycl";

/*!
 * \brief Create an XPU runtime module.
 * \param code Device binary (SPIR-V or zebin), empty for source-only modules.
 * \param fmt One of kXPUFormat*.
 * \param fmap Kernel argument and launch metadata.
 * \param source Inspectable sources keyed by format, e.g. {"sycl": ...}.
 */
ffi::Module XPUModuleCreate(ffi::Bytes code, ffi::String fmt,
                            ffi::Map<ffi::String, runtime::FunctionInfo> fmap,
                            ffi::Map<ffi::String, ffi::String> source);

} // namespace xpu
} // namespace tl
} // namespace tvm

#endif // TVM_TL_XPU_RUNTIME_XPU_MODULE_H_
