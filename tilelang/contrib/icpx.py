"""Intel oneAPI DPC++ (icpx) helpers for the XPU backend.

Kernels are compiled device-only to SPIR-V. With a known architecture,
tilelang/contrib/ocloc.py then builds a native binary from it; otherwise the
driver JIT-compiles the SPIR-V when the module is loaded.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from functools import cache
from pathlib import Path

from tvm.contrib import utils

# SPIR-V extensions the generated code may use. They are only emitted when the
# corresponding built-ins appear in the source.
SPIRV_EXTENSIONS = (
    "+SPV_INTEL_bfloat16_conversion",
    "+SPV_INTEL_split_barrier",
    "+SPV_INTEL_2d_block_io",
    "+SPV_INTEL_subgroup_matrix_multiply_accumulate",
)

_DEFAULT_ONEAPI_ROOTS = ("/opt/intel/oneapi",)


@cache
def find_icpx() -> str:
    """Locate icpx: $TILELANG_ICPX, PATH, then $ONEAPI_ROOT or /opt/intel/oneapi."""

    explicit = os.environ.get("TILELANG_ICPX")
    if explicit:
        if not os.path.isfile(explicit):
            raise RuntimeError(f"TILELANG_ICPX={explicit} does not exist")
        return explicit
    found = shutil.which("icpx")
    if found:
        return found
    roots = [os.environ.get("ONEAPI_ROOT", ""), *_DEFAULT_ONEAPI_ROOTS]
    for root in roots:
        if not root:
            continue
        candidate = Path(root, "compiler", "latest", "bin", "icpx")
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "Cannot find the Intel oneAPI DPC++ compiler (icpx), which the XPU backend needs to compile kernels. "
        "Install the oneAPI Base Toolkit, add icpx to PATH, or set TILELANG_ICPX."
    )


@cache
def get_icpx_version() -> str:
    try:
        out = subprocess.run([find_icpx(), "--version"], check=False, capture_output=True, text=True).stdout
    except (OSError, RuntimeError):
        return ""
    return out.splitlines()[0].strip() if out else ""


def toolchain_stamp() -> dict[str, str]:
    """Identity of the active icpx toolchain for cache keys."""
    return {"icpx": get_icpx_version()}


def normalize_options(options: str | Sequence[str] | None) -> list[str]:
    if not options:
        return []
    if isinstance(options, str):
        options = [options]
    return [token for option in options for token in shlex.split(str(option))]


# icpx flags that ask for device debug information or no optimization, and the
# IGC (ocloc / driver build) options with the same meaning. IGC drops the debug
# information in the SPIR-V unless it is asked for it again.
_DEBUG_INFO_FLAGS = frozenset({"-g", "-g1", "-g2", "-g3", "-ggdb", "-gline-tables-only", "-gline-directives-only"})
_NO_OPT_FLAGS = frozenset({"-O0"})
IGC_DEBUG_INFO_OPTION = "-g"
IGC_NO_OPT_OPTION = "-cl-opt-disable"


def igc_debug_options(options: Sequence[str]) -> list[str]:
    """IGC options matching the debug flags among icpx `options`.

    `-g` (or another debug-info level) becomes `-g`, and `-O0` becomes
    `-cl-opt-disable`, so a debug build keeps its line tables and variables
    through the native or driver build of the SPIR-V. The last -O flag wins,
    as in icpx.
    """

    tokens = list(options)
    result = []
    if any(token in _DEBUG_INFO_FLAGS for token in tokens):
        result.append(IGC_DEBUG_INFO_OPTION)
    levels = [token for token in tokens if token.startswith("-O")]
    if levels and levels[-1] in _NO_OPT_FLAGS:
        result.append(IGC_NO_OPT_OPTION)
    return result


def _artifact_paths(temp, output_dir: str | None) -> tuple[str, str]:
    """Source and SPIR-V paths: in the temp dir, or kept under `output_dir`."""

    if not output_dir:
        return temp.relpath("kernel.cpp"), temp.relpath("kernel.spv")
    os.makedirs(output_dir, exist_ok=True)
    fd, src = tempfile.mkstemp(prefix="tilelang_xpu_kernel_", suffix=".cpp", dir=output_dir)
    os.close(fd)
    return src, os.path.splitext(src)[0] + ".spv"


def compile_sycl_to_spirv(
    code: str,
    include_dirs: Sequence[str] = (),
    options: Sequence[str] = (),
    verbose: bool = False,
    output_dir: str | None = None,
) -> bytes:
    """Compile SYCL device source to a SPIR-V module and return its bytes.

    With `output_dir` (pass config `xpu.kernels_output_dir`), the source icpx
    compiles and the SPIR-V are kept there, so the paths in the debug
    information point at a file that still exists.
    """

    temp = utils.tempdir()
    src, out = _artifact_paths(temp, output_dir)
    with open(src, "w", encoding="utf-8") as f:
        f.write(code)
    cmd = [
        find_icpx(),
        "-fsycl",
        "-fsycl-device-only",
        "-fsycl-device-obj=spirv",
        "-std=c++20",
        "-O3",
        "-Xspirv-translator",
        "-spirv-ext=" + ",".join(SPIRV_EXTENSIONS),
    ]
    for inc in include_dirs:
        cmd += ["-I", inc]
    cmd += list(options)
    cmd += [src, "-o", out]
    if verbose:
        print(shlex.join(cmd))
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"icpx failed to compile XPU kernel:\n{proc.stdout}{proc.stderr}\nCommand: {shlex.join(cmd)}\n\nSource:\n{code}")
    with open(out, "rb") as f:
        return f.read()
