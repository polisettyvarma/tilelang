"""Intel GPU offline compiler (ocloc) helpers for the XPU backend.

ocloc turns the SPIR-V that icpx produces into a native binary (zebin) for
one GPU architecture. Loading a zebin skips the driver's JIT, and building it
ahead of time lets us read the register spill size and rebuild with the large
register file when the default one spills, as Intel's Triton backend does
(third_party/intel/backend/compiler.py: make_zebin).

The ocloc shipped with the GPU driver (/usr/bin/ocloc) is preferred, because
it matches the driver that loads the binary.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import struct
import subprocess
from collections.abc import Sequence
from functools import cache

from tvm.contrib import utils

# The large register file doubles the registers per hardware thread and halves
# the number of threads per core, so the largest work-group halves too: 1024
# work-items at the default 128 registers, 512 at 256.
LARGE_GRF_FLAG = "-cl-intel-256-GRF-per-thread"
LARGE_GRF_MAX_WORK_GROUP_SIZE = 512
# IGC picks 128 or 256 registers per kernel from its register pressure. It
# does not consider the work-group size, so it is only used where 256 fits.
AUTO_GRF_FLAG = "-cl-intel-enable-auto-large-GRF-mode"
GRF_FLAGS = (LARGE_GRF_FLAG, AUTO_GRF_FLAG, "-cl-intel-128-GRF-per-thread")
GRF_MODES = ("auto", "128", "256")

# Rebuild with the large register file once a build spills this many bytes
# per hardware thread. Triton waits for 1024 (REBUILD_SPILL_BYTES_PER_THREAD),
# but any spill is worth avoiding here: a 192-byte spill in a BMG causal
# attention kernel (bhsd, D=128, 64x32 tiles, 128 threads) made IGC produce
# NaN rows, and without the spill the kernels also run faster.
REBUILD_SPILL_BYTES = 1

# Bumped when build_native's register-file choice changes, so cached binaries
# built under an older policy are rebuilt.
GRF_POLICY_VERSION = "2"

_SPILL_SIZE_RE = re.compile(rb"spill_size\s*[:=]\s*(\d+)")


@cache
def find_ocloc() -> str | None:
    """Locate ocloc: $TILELANG_OCLOC, then PATH, then /usr/bin. None if absent."""

    explicit = os.environ.get("TILELANG_OCLOC")
    if explicit:
        if not os.path.isfile(explicit):
            raise RuntimeError(f"TILELANG_OCLOC={explicit} does not exist")
        return explicit
    found = shutil.which("ocloc")
    if found:
        return found
    return "/usr/bin/ocloc" if os.path.isfile("/usr/bin/ocloc") else None


@cache
def get_ocloc_version() -> str:
    path = find_ocloc()
    if path is None:
        return ""
    try:
        out = subprocess.run([path, "--version"], check=False, capture_output=True, text=True).stdout
    except OSError:
        return ""
    return out.splitlines()[0].strip() if out else ""


def toolchain_stamp() -> dict[str, str]:
    """Identity of the ocloc used for native binaries, and of how build_native
    picks the register file, for cache keys."""
    return {"ocloc": get_ocloc_version(), "ocloc_grf_policy": GRF_POLICY_VERSION}


def compile_spirv_to_zebin(spirv: bytes, device: str, options: Sequence[str] = (), verbose: bool = False) -> bytes:
    """Compile a SPIR-V module to a native zebin for `device` (e.g. "bmg")."""

    ocloc = find_ocloc()
    if ocloc is None:
        raise RuntimeError("Cannot find ocloc. Install the Intel GPU driver's ocloc, add it to PATH, or set TILELANG_OCLOC.")
    temp = utils.tempdir()
    src = temp.relpath("kernel.spv")
    out_dir = temp.relpath("out")
    os.makedirs(out_dir)
    with open(src, "wb") as f:
        f.write(spirv)
    cmd = [ocloc, "compile", "-q", "-file", src, "-spirv_input", "-device", device, "-out_dir", out_dir, "-output", "kernel"]
    if options:
        cmd += ["-options", " ".join(options)]
    if verbose:
        print(shlex.join(cmd))
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    # ocloc names the binary itself (kernel.bin today); take what it wrote.
    outputs = sorted(os.listdir(out_dir))
    if proc.returncode != 0 or len(outputs) != 1:
        raise RuntimeError(
            f"ocloc failed to build the XPU kernel for {device} (exit {proc.returncode}):\n{proc.stdout}{proc.stderr}\nCommand: {shlex.join(cmd)}"
        )
    with open(os.path.join(out_dir, outputs[0]), "rb") as f:
        return f.read()


def _elf_section(data: bytes, name: bytes) -> bytes | None:
    """Return the contents of section `name` of a little-endian ELF64 image."""

    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)

    def header(i):
        # sh_name, sh_offset, sh_size
        base = shoff + i * shentsize
        return struct.unpack_from("<I", data, base)[0], *struct.unpack_from("<QQ", data, base + 0x18)

    _, str_off, str_size = header(shstrndx)
    names = data[str_off : str_off + str_size]
    for i in range(shnum):
        name_off, off, size = header(i)
        end = names.find(b"\0", name_off)
        if names[name_off:end] == name:
            return data[off : off + size]
    return None


def zebin_spill_size(zebin: bytes) -> int:
    """Largest per-thread spill size, in bytes, over the kernels of a zebin."""

    info = _elf_section(zebin, b".ze_info")
    if info is None:
        return 0
    return max((int(m) for m in _SPILL_SIZE_RE.findall(info)), default=0)


def build_native(spirv: bytes, device: str, max_threads_per_block: int = -1, options: Sequence[str] = (), grf_mode: str = "auto") -> bytes:
    """Build a zebin, choosing the register file size.

    `max_threads_per_block` is the largest work-group of the module's kernels,
    or -1 if unknown. `grf_mode` is "128", "256", or "auto": IGC's choice
    where the work-group fits 256 registers, then 256 if that build spills.
    With an unknown or larger work-group, "auto" builds with 128 registers.
    Options that already pick a register file are used as given.
    """

    if grf_mode not in GRF_MODES:
        raise ValueError(f"XPU register file mode must be one of {GRF_MODES}, got {grf_mode!r}")
    fits_large = 0 < max_threads_per_block <= LARGE_GRF_MAX_WORK_GROUP_SIZE
    if any(flag in options for flag in GRF_FLAGS) or grf_mode == "128":
        return compile_spirv_to_zebin(spirv, device, options)
    if grf_mode == "256":
        if not fits_large:
            raise ValueError(
                f"256 registers per thread allow work-groups of up to {LARGE_GRF_MAX_WORK_GROUP_SIZE} work-items, "
                f"but the kernel uses {max_threads_per_block}"
            )
        return compile_spirv_to_zebin(spirv, device, [*options, LARGE_GRF_FLAG])
    if not fits_large:
        return compile_spirv_to_zebin(spirv, device, options)
    zebin = compile_spirv_to_zebin(spirv, device, [*options, AUTO_GRF_FLAG])
    if zebin_spill_size(zebin) < REBUILD_SPILL_BYTES:
        return zebin
    return compile_spirv_to_zebin(spirv, device, [*options, LARGE_GRF_FLAG])
