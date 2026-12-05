"""Target detection and normalization for Intel XPU.

The TVM target kind ``xpu`` is registered by TileLang (``src/xpu/target.cc``)
with DLPack device type kDLOneAPI. ``arch`` holds the ocloc device name of the
GPU, for example ``xpu -arch=bmg``.
"""

from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import TargetLike, register_target_detector, register_target_normalizer

XPU_KIND = "xpu"

# IP version prefix (major.minor) reported by torch.xpu -> ocloc device name.
_IP_VERSION_TO_ARCH = {
    "20.1": "bmg",
    "20.2": "bmg",
    "20.4": "lnl-m",
    "35.11": "cri",
}


def _target_ffi_api():
    from tilelang import _ffi_api

    return _ffi_api


def _torch_xpu():
    try:
        import torch
    except ImportError:
        return None
    xpu = getattr(torch, "xpu", None)
    if xpu is None:
        return None
    try:
        return xpu if xpu.is_available() else None
    except Exception:
        return None


def arch_from_ip_version(version: str | None) -> str | None:
    if not version:
        return None
    parts = str(version).split(".")
    if len(parts) < 2:
        return None
    return _IP_VERSION_TO_ARCH.get(f"{parts[0]}.{parts[1]}")


def check_xpu_availability() -> bool:
    return _torch_xpu() is not None


def _detect_xpu_device_attrs(device: int | None = None) -> dict[str, object]:
    xpu = _torch_xpu()
    if xpu is None:
        return {}
    index = xpu.current_device() if device is None else device
    props = xpu.get_device_properties(index)
    attrs: dict[str, object] = {}
    arch = arch_from_ip_version(getattr(props, "version", None))
    if arch is not None:
        attrs["arch"] = arch
    local_mem = getattr(props, "local_mem_size", None)
    if local_mem:
        attrs["max_shared_memory_per_block"] = int(local_mem)
    max_wg = getattr(props, "max_work_group_size", None)
    if max_wg:
        attrs["max_num_threads"] = int(max_wg)
        attrs["max_threads_per_block"] = int(max_wg)
    return attrs


def _with_detected_attrs(target: Target) -> Target:
    """Fill attributes left at their defaults from the current torch.xpu device.

    Defaults come from the per-architecture table in src/xpu/target.cc.
    Nothing is filled when the user names an architecture other than the local
    device's, so cross-compilation keeps that architecture's table values.
    """

    detected = _detect_xpu_device_attrs()
    if not detected:
        return target
    config = dict(target.export())
    if config.get("arch") and config["arch"] != detected.get("arch"):
        return target
    default_config: dict[str, object] = {"kind": XPU_KIND}
    if config.get("arch"):
        default_config["arch"] = config["arch"]
    defaults = Target(default_config).export()
    changed = False
    for key, value in detected.items():
        if config.get(key) == defaults.get(key) and config.get(key) != value:
            config[key] = value
            changed = True
    return Target(config) if changed else target


def _detect_xpu_target() -> Target | None:
    if not check_xpu_availability():
        return None
    return _with_detected_attrs(Target(XPU_KIND))


def normalize_xpu_target(target: TargetLike) -> Target | None:
    if isinstance(target, Target):
        parsed = target
    elif isinstance(target, dict):
        if target.get("kind") != XPU_KIND:
            return None
        parsed = Target(target)
    elif isinstance(target, str):
        text = target.strip()
        if text.split(" ", 1)[0] != XPU_KIND:
            return None
        parsed = Target(text)
    else:
        return None
    if parsed.kind.name != XPU_KIND:
        return None
    return _with_detected_attrs(parsed)


def target_is_xpu(target: Target) -> bool:
    return bool(_target_ffi_api().TargetIsXPU(target))


def target_get_arch(target: Target | str | None) -> str | None:
    if target is None:
        return None
    if isinstance(target, str):
        target = Target(target)
    arch = target.attrs.get("arch")
    return str(arch) if arch else None


register_target_detector(XPU_KIND, _detect_xpu_target, override=True)
register_target_normalizer(XPU_KIND, normalize_xpu_target, override=True)
