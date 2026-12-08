// Device-side printing for T.print on Intel XPU.
//
// The shared T.print frontend emits debug_print_var, debug_print_buffer_value
// and debug_print_msg calls; these are their SYCL implementations, with the
// output format of the CUDA and HIP versions. Block and thread indices are
// printed CUDA-style (x is SYCL dimension 2).
//
// SYCL device printf needs its format string in the constant address space,
// so each format is a static array in that space.
#pragma once

#include "common.h"

#include <sycl/ext/oneapi/experimental/builtins.hpp>

#ifdef __SYCL_DEVICE_ONLY__
#define TL_XPU_CONSTANT_AS __attribute__((opencl_constant))
#else
#define TL_XPU_CONSTANT_AS
#endif

namespace tl {
namespace debug {

TL_DEVICE sycl::nd_item<3> item() {
  return sycl::ext::oneapi::this_work_item::get_nd_item<3>();
}

} // namespace debug
} // namespace tl

#define TL_XPU_PRINT_IDS(it)                                                   \
  (int)(it).get_group(2), (int)(it).get_group(1), (int)(it).get_group(0),      \
      (int)(it).get_local_id(2), (int)(it).get_local_id(1),                    \
      (int)(it).get_local_id(0)

#define TL_XPU_PRINT_PREFIX                                                    \
  "msg='%s' BlockIdx=(%d, %d, %d), ThreadIdx=(%d, %d, %d): "

#define TL_XPU_PRINT(FMT, ...)                                                 \
  do {                                                                         \
    static const TL_XPU_CONSTANT_AS char __tl_fmt[] = FMT;                     \
    sycl::ext::oneapi::experimental::printf(__tl_fmt, __VA_ARGS__);            \
  } while (0)

template <typename T> struct PrintTraits {
  static TL_DEVICE void print_var(const char *msg, T val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(TL_XPU_PRINT_PREFIX "dtype=unknown value=%p\n", msg,
                 TL_XPU_PRINT_IDS(it), (const void *)&val);
  }
  static TL_DEVICE void print_buffer(const char *msg, const char *buf_name,
                                     int index, T val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(
        TL_XPU_PRINT_PREFIX "buffer=%s, index=%d, dtype=unknown value=%p\n",
        msg, TL_XPU_PRINT_IDS(it), buf_name, index, (const void *)&val);
  }
};

#define TL_XPU_DEFINE_PRINT_TRAIT(TYPE, NAME, FORMAT, CAST_TYPE)               \
  template <> struct PrintTraits<TYPE> {                                       \
    static TL_DEVICE void print_var(const char *msg, TYPE val) {               \
      auto it = tl::debug::item();                                             \
      TL_XPU_PRINT(TL_XPU_PRINT_PREFIX "dtype=" NAME " value=" FORMAT "\n",    \
                   msg, TL_XPU_PRINT_IDS(it), (CAST_TYPE)val);                 \
    }                                                                          \
    static TL_DEVICE void print_buffer(const char *msg, const char *buf_name,  \
                                       int index, TYPE val) {                  \
      auto it = tl::debug::item();                                             \
      TL_XPU_PRINT(TL_XPU_PRINT_PREFIX "buffer=%s, index=%d, dtype=" NAME      \
                                       " value=" FORMAT "\n",                  \
                   msg, TL_XPU_PRINT_IDS(it), buf_name, index,                 \
                   (CAST_TYPE)val);                                            \
    }                                                                          \
  }

TL_XPU_DEFINE_PRINT_TRAIT(char, "char", "%d", int);
TL_XPU_DEFINE_PRINT_TRAIT(signed char, "signed char", "%d", int);
TL_XPU_DEFINE_PRINT_TRAIT(unsigned char, "unsigned char", "%u", unsigned int);
TL_XPU_DEFINE_PRINT_TRAIT(short, "short", "%d", int);
TL_XPU_DEFINE_PRINT_TRAIT(unsigned short, "unsigned short", "%u", unsigned int);
TL_XPU_DEFINE_PRINT_TRAIT(int, "int", "%d", int);
TL_XPU_DEFINE_PRINT_TRAIT(unsigned int, "uint", "%u", unsigned int);
TL_XPU_DEFINE_PRINT_TRAIT(long, "long", "%ld", long);
TL_XPU_DEFINE_PRINT_TRAIT(unsigned long, "ulong", "%lu", unsigned long);
TL_XPU_DEFINE_PRINT_TRAIT(long long, "long long", "%lld", long long);
TL_XPU_DEFINE_PRINT_TRAIT(unsigned long long, "unsigned long long", "%llu",
                          unsigned long long);

TL_XPU_DEFINE_PRINT_TRAIT(float, "float", "%f", float);
TL_XPU_DEFINE_PRINT_TRAIT(double, "double", "%lf", double);
TL_XPU_DEFINE_PRINT_TRAIT(half_t, "half_t", "%f", float);
TL_XPU_DEFINE_PRINT_TRAIT(bfloat16_t, "bfloat16_t", "%f", float);

template <> struct PrintTraits<bool> {
  static TL_DEVICE void print_var(const char *msg, bool val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(TL_XPU_PRINT_PREFIX "dtype=bool value=%s\n", msg,
                 TL_XPU_PRINT_IDS(it), val ? "true" : "false");
  }
  static TL_DEVICE void print_buffer(const char *msg, const char *buf_name,
                                     int index, bool val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(
        TL_XPU_PRINT_PREFIX "buffer=%s, index=%d, dtype=bool value=%s\n", msg,
        TL_XPU_PRINT_IDS(it), buf_name, index, val ? "true" : "false");
  }
};

template <typename T> struct PrintTraits<T *> {
  static TL_DEVICE void print_var(const char *msg, T *val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(TL_XPU_PRINT_PREFIX "dtype=pointer value=%p\n", msg,
                 TL_XPU_PRINT_IDS(it), (const void *)val);
  }
  static TL_DEVICE void print_buffer(const char *msg, const char *buf_name,
                                     int index, T *val) {
    auto it = tl::debug::item();
    TL_XPU_PRINT(TL_XPU_PRINT_PREFIX
                 "buffer=%s, index=%d, dtype=pointer value=%p\n",
                 msg, TL_XPU_PRINT_IDS(it), buf_name, index, (const void *)val);
  }
};

template <typename T> TL_DEVICE void debug_print_var(const char *msg, T var) {
  PrintTraits<T>::print_var(msg, var);
}

template <typename T>
TL_DEVICE void debug_print_buffer_value(const char *msg, const char *buf_name,
                                        int index, T var) {
  PrintTraits<T>::print_buffer(msg, buf_name, index, var);
}

TL_DEVICE void debug_print_msg(const char *msg) {
  auto it = tl::debug::item();
  TL_XPU_PRINT("msg='%s' BlockIdx=(%d, %d, %d), ThreadIdx=(%d, %d, %d)\n", msg,
               TL_XPU_PRINT_IDS(it));
}

#ifdef __SYCL_DEVICE_ONLY__
// SYCL's device assert, which IGC implements: it prints the message with the
// work-item's ids, and the SYCL runtime then aborts the host process, as a
// failed assert in SYCL device code does.
extern "C" SYCL_EXTERNAL void
__devicelib_assert_fail(const char *expr, const char *file, int32_t line,
                        const char *func, uint64_t gid0, uint64_t gid1,
                        uint64_t gid2, uint64_t lid0, uint64_t lid1,
                        uint64_t lid2);
#endif

// Kernel-body asserts (T.device_assert, and assert statements in a kernel).
// A failing work-item reports the message and its ids, x first; the process
// then aborts. CUDA instead raises the error at the next synchronization;
// SYCL defines no recoverable form. (__builtin_trap is no substitute: IGC
// treats it as unreachable and removes the failing branch, message and all.)
TL_DEVICE void device_assert_with_msg(bool cond, const char *msg) {
  if (!cond) {
#ifdef __SYCL_DEVICE_ONLY__
    auto it = tl::debug::item();
    __devicelib_assert_fail(msg, "TileLang kernel", 0, "", it.get_global_id(2),
                            it.get_global_id(1), it.get_global_id(0),
                            it.get_local_id(2), it.get_local_id(1),
                            it.get_local_id(0));
#endif
  }
}

TL_DEVICE void device_assert(bool cond) {
  device_assert_with_msg(cond, "(no message)");
}
