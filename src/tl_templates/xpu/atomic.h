// Atomics for TileLang's Intel XPU backend.
//
// Pointers are generic, so atomic_ref uses the generic address space.
// 32/64-bit types use native atomics; 16-bit floats use a compare-and-swap
// loop on the enclosing 32-bit word. The trailing memory_order argument
// follows std::memory_order numbering (0 relaxed, 2 acquire, 3 release,
// 4 acq_rel, 5 seq_cst).
#pragma once

#include "common.h"

namespace tl {
namespace detail {

template <typename T>
using atomic_ref_t =
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::generic_space>;

TL_DEVICE sycl::memory_order ToSyclOrder(int order) {
  switch (order) {
  case 2:
    return sycl::memory_order::acquire;
  case 3:
    return sycl::memory_order::release;
  case 4:
    return sycl::memory_order::acq_rel;
  case 5:
    return sycl::memory_order::seq_cst;
  default:
    return sycl::memory_order::relaxed;
  }
}

template <typename T>
constexpr bool is_native_atomic_v =
    (sizeof(T) == 4 || sizeof(T) == 8) &&
    (std::is_integral_v<T> || std::is_floating_point_v<T>);

// Read-modify-write a 16-bit value through its enclosing 32-bit word.
template <typename T, typename F> TL_DEVICE T Atomic16(T *address, F f) {
  static_assert(sizeof(T) == 2);
  uintptr_t addr = reinterpret_cast<uintptr_t>(address);
  auto *word = reinterpret_cast<uint32_t *>(addr & ~uintptr_t(3));
  const int shift = (addr & 2) ? 16 : 0;
  atomic_ref_t<uint32_t> ref(*word);
  uint32_t old = ref.load();
  while (true) {
    uint16_t old_bits = static_cast<uint16_t>(old >> shift);
    T old_val = __builtin_bit_cast(T, old_bits);
    T new_val = f(old_val);
    uint16_t new_bits = __builtin_bit_cast(uint16_t, new_val);
    uint32_t desired =
        (old & ~(uint32_t(0xffff) << shift)) | (uint32_t(new_bits) << shift);
    if (ref.compare_exchange_weak(old, desired)) {
      return old_val;
    }
  }
}

template <typename T, typename F> TL_DEVICE T AtomicCAS(T *address, F f) {
  if constexpr (sizeof(T) == 2) {
    return Atomic16(address, f);
  } else {
    using U = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
    atomic_ref_t<U> ref(*reinterpret_cast<U *>(address));
    U old = ref.load();
    while (true) {
      T old_val = __builtin_bit_cast(T, old);
      U desired = __builtin_bit_cast(U, static_cast<T>(f(old_val)));
      if (ref.compare_exchange_weak(old, desired)) {
        return old_val;
      }
    }
  }
}

} // namespace detail
} // namespace tl

template <typename T1, typename T2>
TL_DEVICE T1 AtomicAddRet(T1 *address, T2 val, int memory_order = 0) {
  T1 v = static_cast<T1>(val);
  if constexpr (tl::detail::is_native_atomic_v<T1>) {
    return tl::detail::atomic_ref_t<T1>(*address).fetch_add(
        v, tl::detail::ToSyclOrder(memory_order));
  } else {
    return tl::detail::AtomicCAS(address, [v](T1 old) {
      return static_cast<T1>(float(old) + float(v));
    });
  }
}

template <typename T1, typename T2>
TL_DEVICE void AtomicAdd(T1 *address, T2 val, int memory_order = 0) {
  AtomicAddRet(address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE void AtomicAdd(T1 &address, T2 val, int memory_order = 0) {
  AtomicAddRet(&address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE T1 AtomicMaxRet(T1 *address, T2 val, int memory_order = 0) {
  T1 v = static_cast<T1>(val);
  if constexpr (tl::detail::is_native_atomic_v<T1>) {
    return tl::detail::atomic_ref_t<T1>(*address).fetch_max(
        v, tl::detail::ToSyclOrder(memory_order));
  } else {
    return tl::detail::AtomicCAS(
        address, [v](T1 old) { return float(old) > float(v) ? old : v; });
  }
}

template <typename T1, typename T2>
TL_DEVICE void AtomicMax(T1 *address, T2 val, int memory_order = 0) {
  AtomicMaxRet(address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE void AtomicMax(T1 &address, T2 val, int memory_order = 0) {
  AtomicMaxRet(&address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE T1 AtomicMinRet(T1 *address, T2 val, int memory_order = 0) {
  T1 v = static_cast<T1>(val);
  if constexpr (tl::detail::is_native_atomic_v<T1>) {
    return tl::detail::atomic_ref_t<T1>(*address).fetch_min(
        v, tl::detail::ToSyclOrder(memory_order));
  } else {
    return tl::detail::AtomicCAS(
        address, [v](T1 old) { return float(old) < float(v) ? old : v; });
  }
}

template <typename T1, typename T2>
TL_DEVICE void AtomicMin(T1 *address, T2 val, int memory_order = 0) {
  AtomicMinRet(address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE void AtomicMin(T1 &address, T2 val, int memory_order = 0) {
  AtomicMinRet(&address, val, memory_order);
}

template <typename T1, typename T2>
TL_DEVICE void AtomicOr(T1 *address, T2 val, int memory_order = 0) {
  tl::detail::atomic_ref_t<T1>(*address).fetch_or(
      static_cast<T1>(val), tl::detail::ToSyclOrder(memory_order));
}

// The vector adds take the values as a pointer or as a vector (half2,
// float4, ...), as CUDA's do: both index with val[i].
template <typename T1, typename T2>
TL_DEVICE void AtomicAddx2(T1 *address, const T2 &val, int memory_order = 0) {
  AtomicAdd(address, val[0], memory_order);
  AtomicAdd(address + 1, val[1], memory_order);
}

template <typename T1, typename T2>
TL_DEVICE void AtomicAddx4(T1 *address, const T2 &val, int memory_order = 0) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    AtomicAdd(address + i, val[i], memory_order);
  }
}

// Vector adds that return the previous values as V (float2, half4, ...).
// Each element is its own atomic, as in AtomicAddx2 / AtomicAddx4.
template <typename V, int N, typename T1, typename T2>
TL_DEVICE V AtomicAddxNRet(T1 *address, const T2 &val, int memory_order) {
  V prev;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    prev[i] = AtomicAddRet(address + i, val[i], memory_order);
  }
  return prev;
}

template <typename V, typename T1, typename T2>
TL_DEVICE V AtomicAddx2Ret(T1 *address, const T2 &val, int memory_order = 0) {
  return AtomicAddxNRet<V, 2>(address, val, memory_order);
}

template <typename V, typename T1, typename T2>
TL_DEVICE V AtomicAddx4Ret(T1 *address, const T2 &val, int memory_order = 0) {
  return AtomicAddxNRet<V, 4>(address, val, memory_order);
}

template <typename T> TL_DEVICE T AtomicLoad(T *address, int memory_order) {
  if constexpr (tl::detail::is_native_atomic_v<T>) {
    return tl::detail::atomic_ref_t<T>(*address).load(
        tl::detail::ToSyclOrder(memory_order));
  } else {
    return tl::detail::AtomicCAS(address, [](T old) { return old; });
  }
}

template <typename T1, typename T2>
TL_DEVICE void AtomicStore(T1 *address, T2 value, int memory_order) {
  T1 v = static_cast<T1>(value);
  if constexpr (tl::detail::is_native_atomic_v<T1>) {
    tl::detail::atomic_ref_t<T1>(*address).store(
        v, tl::detail::ToSyclOrder(memory_order));
  } else {
    tl::detail::AtomicCAS(address, [v](T1) { return v; });
  }
}
