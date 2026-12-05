# Intel XPU backend: source files and build configuration.
#
# SYCL source generation, op lowering, the runtime module (serialization,
# argument packing, launch configuration) and the "device_api.oneapi" stub are
# plain C++ with no oneAPI dependency, so they are always compiled into
# libtilelang.
#
# USE_XPU additionally builds libtilelang_xpu_rt.so with icpx. That small
# library performs the SYCL / Level Zero calls behind a C ABI
# (src/xpu/runtime/xpu_rt_api.h) and is dlopen-ed on the first XPU launch, so
# libtilelang never links libsycl and resolves PyTorch's copy at run time.
file(GLOB TILE_LANG_XPU_ALWAYS_SRCS
  src/xpu/*.cc
  src/xpu/codegen/*.cc
  src/xpu/op/*.cc
  src/xpu/transform/*.cc
  src/xpu/runtime/xpu_module.cc
)
list(APPEND TILE_LANG_SRCS ${TILE_LANG_XPU_ALWAYS_SRCS})

if(NOT USE_XPU)
  return()
endif()

set(_tilelang_icpx_hints)
if(NOT USE_XPU MATCHES "^(ON|on|On|TRUE|true|1)$")
  # USE_XPU may name a oneAPI root, e.g. /opt/intel/oneapi.
  list(APPEND _tilelang_icpx_hints "${USE_XPU}/compiler/latest/bin" "${USE_XPU}/bin")
endif()
list(APPEND _tilelang_icpx_hints
  "$ENV{ONEAPI_ROOT}/compiler/latest/bin"
  /opt/intel/oneapi/compiler/latest/bin
)
find_program(TILELANG_ICPX icpx HINTS ${_tilelang_icpx_hints})
unset(_tilelang_icpx_hints)
if(NOT TILELANG_ICPX)
  message(FATAL_ERROR
    "USE_XPU requires the oneAPI DPC++ compiler (icpx). Install the Intel "
    "oneAPI Base Toolkit, or pass -DUSE_XPU=<oneAPI root> / "
    "-DTILELANG_ICPX=<path to icpx>.")
endif()
message(STATUS "XPU Backend is enabled (icpx: ${TILELANG_ICPX})")

set(_xpu_rt_src "${CMAKE_CURRENT_SOURCE_DIR}/src/xpu/runtime/xpu_rt.cc")
set(_xpu_rt_out "${CMAKE_BINARY_DIR}/lib/libtilelang_xpu_rt.so")
add_custom_command(
  OUTPUT "${_xpu_rt_out}"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
  # -static-intel keeps the Intel compiler runtime (libsvml, libimf, ...) out
  # of DT_NEEDED; libsycl.so.9 resolves to PyTorch's copy at load time.
  COMMAND "${TILELANG_ICPX}" -fsycl -std=c++20 -O2 -fPIC -shared
          -static-intel -fvisibility=hidden -Wl,--as-needed
          -I "${CMAKE_CURRENT_SOURCE_DIR}/src/xpu/runtime"
          "${_xpu_rt_src}" -lze_loader -o "${_xpu_rt_out}"
  DEPENDS "${_xpu_rt_src}"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/xpu/runtime/xpu_rt_api.h"
  COMMENT "Building libtilelang_xpu_rt.so with icpx"
  VERBATIM
)
add_custom_target(tilelang_xpu_rt ALL DEPENDS "${_xpu_rt_out}")
install(FILES "${_xpu_rt_out}" DESTINATION tilelang/lib)
unset(_xpu_rt_src)
unset(_xpu_rt_out)
