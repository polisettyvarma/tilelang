/*!
 * \file tl/xpu/runtime/xpu_rt_api.h
 * \brief C ABI between libtilelang and libtilelang_xpu_rt.
 *
 * libtilelang owns the XPU runtime module (serialization, argument packing and
 * launch configuration) but must not link libsycl: a wheel has to import on
 * hosts without oneAPI, and a second libsycl copy next to PyTorch's would break
 * queue interop. The SYCL / Level Zero work therefore lives in
 * libtilelang_xpu_rt, built with icpx and loaded lazily with dlopen on first
 * launch. It resolves libsycl.so from the process, which is PyTorch's copy.
 *
 * Every entry point returns 0 on success. On failure the message is available
 * from tl_xpu_rt_last_error() on the calling thread.
 */
#ifndef TVM_TL_XPU_RUNTIME_XPU_RT_API_H_
#define TVM_TL_XPU_RUNTIME_XPU_RT_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Bumped whenever a signature below changes. */
#define TL_XPU_RT_ABI_VERSION 5

/*! \brief Device binary formats accepted by tl_xpu_rt_program_create. */
enum TLXPUBinaryFormat {
  kTLXPUBinarySPIRV = 0,
  kTLXPUBinaryNative = 1,
};

typedef int (*tl_xpu_rt_abi_version_t)(void);
typedef const char *(*tl_xpu_rt_last_error_t)(void);

/*! \brief Wrap a device binary; it is copied, and built lazily per device. */
typedef int (*tl_xpu_rt_program_create_t)(const void *binary, size_t size,
                                          int format, const char *build_options,
                                          void **out_program);
typedef void (*tl_xpu_rt_program_destroy_t)(void *program);

/*!
 * \brief Look up a kernel of \p program for the context/device of \p queue.
 * \param queue A `sycl::queue*`, e.g. from TVMFFIEnvGetStream(kDLOneAPI, id).
 * The returned handle is owned by the program and cached per device.
 */
typedef int (*tl_xpu_rt_get_kernel_t)(void *program, void *queue,
                                      const char *kernel_name,
                                      void **out_kernel);

/*!
 * \brief A queue for device \p device_id when the caller installed none.
 *
 * TVM-FFI installs the current torch.xpu stream only when a kernel receives an
 * XPU tensor. A kernel without one cannot touch PyTorch memory, so it runs on
 * this cached in-order queue on the device's default context instead.
 */
typedef int (*tl_xpu_rt_default_queue_t)(int device_id, void **out_queue);

/*!
 * \brief Allocate \p nbytes of device memory on device \p device_id.
 *
 * The memory is USM device memory of the device's default context, which is
 * PyTorch's, so kernels on PyTorch's queues can use it. TileLang needs it for
 * T.alloc_global workspaces; tensors are allocated by PyTorch.
 */
typedef int (*tl_xpu_rt_alloc_device_t)(int device_id, size_t nbytes,
                                        size_t alignment, void **out_ptr);

/*!
 * \brief Free memory from tl_xpu_rt_alloc_device once \p queue is idle.
 *
 * Launches are asynchronous and the host frees a workspace right after the
 * kernel that uses it is enqueued, so the queue is waited for first.
 * \p queue may be null; the device's default queue is waited for then.
 */
typedef int (*tl_xpu_rt_free_device_t)(int device_id, void *queue, void *ptr);

/*!
 * \brief Enqueue \p kernel on \p queue with an nd_range<3>.
 * \param global SYCL global range in SYCL dimension order (dim 2 fastest).
 * \param local SYCL work-group range in the same order.
 * \param arg_values Address of each argument value.
 * \param arg_sizes Size in bytes of each argument value.
 * \param arg_is_pointer Nonzero when the argument is a USM pointer.
 * \param dyn_local_bytes Size of the work-group local memory argument that
 * follows the \p num_args arguments in a kernel whose shared memory size is
 * only known at launch. Ignored for kernels without that argument.
 * \param flags kTLXPULaunchRootSync for a kernel that synchronizes its whole
 * grid (T.sync_grid): every work-group must be resident at once, so the
 * launch fails if the grid is larger than the device can hold, as CUDA's
 * cooperative launch does.
 */
typedef int (*tl_xpu_rt_launch_t)(void *queue, void *kernel,
                                  const size_t global[3], const size_t local[3],
                                  int num_args, void *const *arg_values,
                                  const size_t *arg_sizes,
                                  const int *arg_is_pointer,
                                  size_t dyn_local_bytes, int flags);

/*! \brief tl_xpu_rt_launch flags. */
enum TLXPULaunchFlags {
  kTLXPULaunchRootSync = 1,
};

/*!
 * \brief Check that \p ptr points into USM host memory of the GPUs' default
 * context, PyTorch's (a pinned CPU tensor: torch.empty(..., pin_memory=True)
 * on XPU). Kernels on any device of that context read and write such memory
 * at the address the host uses, so it is passed to them unchanged
 * (T.annotate_host_mapped_buffers). Fails for any other pointer.
 */
typedef int (*tl_xpu_rt_check_host_pointer_t)(const void *ptr);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // TVM_TL_XPU_RUNTIME_XPU_RT_API_H_
