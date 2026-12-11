#!/usr/bin/env python3
"""Generate TileLang's operation support matrix.

Collects, for every operation exported by the TileLang language dialects:

* which backend dialects export it (``tilelang.<backend>.language.__all__``);
* for tile operations, which backends register a lowering
  (``Register*Impl`` in ``src/<backend>/op``);
* which tests and examples use it, under which backend gates (static AST
  scan);

and renders a Markdown document. Everything is read from the source tree, so
the output does not depend on which backends the local build enables. Backend
limits and fallbacks live in each backend's guide, linked from the column
headers. ``--check`` compares a regenerated
document with the committed one, ignoring the provenance header.

Run from the repository root with the repository on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import ast
import collections
import datetime
import importlib
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()

# Backend key -> (column title, dialect module, source directory). A backend
# guide at tilelang/<package>/README.md, when present, is linked from the
# column header.
BACKENDS = {
    "cuda": ("CUDA", "tilelang.cuda.language", "src/cuda"),
    "hip": ("ROCm", "tilelang.rocm.language", "src/rocm"),
    "xpu": ("XPU", "tilelang.xpu.language", "src/xpu"),
    "metal": ("Metal", "tilelang.metal.language", "src/metal"),
    "webgpu": ("WebGPU", "tilelang.webgpu.language", "src/webgpu"),
    "cpu": ("CPU", "tilelang.cpu.language", "src/cpu"),
    "ascend": ("Ascend", "tilelang.ascend.language", "src/ascend"),
}

# Category by the defining module's last component. Modules not listed are
# frontend utilities (types, builders, symbolics) and are skipped.
CATEGORIES = [
    ("tile", "Tile operations"),
    ("atomic", "Atomics"),
    ("memory", "Memory, buffers and annotations"),
    ("kernel", "Kernels, loops and scheduling"),
    ("builtin", "Builtins: threads, warps, synchronization, I/O"),
    ("math", "Math and TIR intrinsics"),
    ("dialect", "Backend intrinsics and emitters"),
]
MODULE_CATEGORY = {
    "copy_op": "tile",
    "fill_op": "tile",
    "gemm_op": "tile",
    "gemm_sp_op": "tile",
    "reduce_op": "tile",
    "scan_op": "tile",
    "logical": "tile",
    "atomic": "atomic",
    "allocate": "memory",
    "annotations": "memory",
    "customize": "math",
    "kernel": "kernel",
    "loop": "kernel",
    "tile_schedule": "kernel",
    "warp_specialize": "kernel",
    "schedule_hint": "kernel",
    "mode": "kernel",
    "builtin": "builtin",
    "intrinsics": "builtin",
    "warpgroup": "builtin",
    "cluster": "builtin",
    "pdl": "builtin",
    "prefetch": "builtin",
    "print": "builtin",
    "sync": "builtin",
    "dma": "builtin",
    "simd": "builtin",
    "vmi": "builtin",
    "math_intrinsics": "math",
    "math": "math",
    "op": "math",  # tvm.tirx.op and tilelang.language.tir.op
    "random": "math",
    "fp8": "math",
    "tir": "math",
    "common": "memory",  # import_source
}

# Tile operation -> backend lowering registry (Register<Impl>Impl).
TILE_IMPL = {
    "copy": "Copy",
    "async_copy": "Copy",
    "transpose": "Transpose",
    "fill": "Fill",
    "clear": "Fill",
    "gemm": "Gemm",
    "gemm_blockscaled": "GemmBlockScaled",
    "gemm_sp": "GemmSP",
    "reduce": "Reduce",
    "reduce_sum": "Reduce",
    "reduce_max": "Reduce",
    "reduce_min": "Reduce",
    "reduce_abssum": "Reduce",
    "reduce_absmax": "Reduce",
    "reduce_bitand": "Reduce",
    "reduce_bitor": "Reduce",
    "reduce_bitxor": "Reduce",
    "finalize_reducer": "FinalizeReducer",
    "cumsum": "CumSum",
    "cummax": "CumMax",
    "atomic_add": "AtomicAdd",
    "atomic_max": "AtomicReduce",
    "atomic_min": "AtomicReduce",
}

# Gate (decorator or marker name) -> backends it allows.
GATES = {
    "requires_cuda": {"cuda"},
    "requires_cutedsl": {"cuda"},
    "requires_ldgstg": {"cuda"},
    "requires_rocm": {"hip"},
    "requires_hip_codegen": {"hip"},
    "requires_cdna": {"hip"},
    "requires_gfx950": {"hip"},
    "requires_xpu": {"xpu"},
    "requires_metal": {"metal"},
    "requires_metal4": {"metal"},
    "requires_ascend": {"ascend"},
    "requires_llvm": {"cpu"},
    "requires_gpu": {"cuda", "hip"},
    "requires_cuda_or_cdna": {"cuda", "hip"},
    "requires_cuda_or_cdna_or_xpu": {"cuda", "hip", "xpu"},
    "requires_cdna_or_xpu": {"hip", "xpu"},
}
DIR_HINTS = [
    ("testing/python/cuda/", "cuda"),
    ("testing/python/amd/", "hip"),
    ("testing/python/xpu/", "xpu"),
    ("testing/python/metal/", "metal"),
    ("testing/python/webgpu/", "webgpu"),
    ("testing/python/cpu/", "cpu"),
    ("testing/python/llvm/", "cpu"),
    ("testing/ascend/", "ascend"),
    ("examples/ascend/", "ascend"),
]
TARGET_STRINGS = {
    "cuda": "cuda",
    "hip": "hip",
    "rocm": "hip",
    "xpu": "xpu",
    "metal": "metal",
    "webgpu": "webgpu",
    "llvm": "cpu",
    "c": "cpu",
}

HEADER_BEGIN = "<!-- op-matrix:header:begin -->"
HEADER_END = "<!-- op-matrix:header:end -->"


# --------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------


def _category(obj) -> str | None:
    module = getattr(obj, "__module__", None) or ""
    if module.startswith(("tvm_ffi", "typing", "types", "builtins")):
        return None
    if module.endswith(("script.builder.ir", "eager.builder", "symbolics", "frame", "meta", "dtypes", "utils", "proxy", "expr")):
        return None
    return MODULE_CATEGORY.get(module.rsplit(".", 1)[-1])


def collect_ops() -> tuple[dict, dict]:
    """Return ({op: {category, module, backends}}, {backend: import error})."""
    ops: dict[str, dict] = {}
    errors = {}
    common = set(importlib.import_module("tilelang.language.common").__all__)
    for key, (_, module_name, _) in BACKENDS.items():
        try:
            module = importlib.import_module(module_name)
        except Exception as err:  # noqa: BLE001 - report any import failure
            errors[key] = f"{type(err).__name__}: {err}"
            continue
        for name in getattr(module, "__all__", []):
            obj = getattr(module, name, None)
            if obj is None or inspect.isclass(obj) or not callable(obj):
                continue
            category = _category(obj)
            if category is None:
                continue
            if name not in common and category not in ("tile", "atomic", "memory", "kernel"):
                category = "dialect" if category != "builtin" else "builtin"
            entry = ops.setdefault(name, {"category": category, "module": obj.__module__, "backends": set(), "common": name in common})
            entry["backends"].add(key)
    return ops, errors


def registered_impls() -> dict[str, set[str]]:
    found = {}
    pattern = re.compile(r"Register(\w+?)Impl\(")
    for key, (_, _, src) in BACKENDS.items():
        names = set()
        for path in (ROOT / src).rglob("*.cc"):
            names.update(pattern.findall(path.read_text(errors="ignore")))
        found[key] = names
    return found


# --------------------------------------------------------------------------
# Test and example coverage
# --------------------------------------------------------------------------


class _FileScan(ast.NodeVisitor):
    """Per-function ops used, local calls and pinned targets."""

    def __init__(self, aliases):
        self.aliases = aliases
        self.funcs = {}
        self.stack = []

    def _add(self, field, values):
        # Credit the enclosing top-level function: kernels are usually nested
        # prim_funcs returned by the helper a test calls. Module-level code
        # is kept apart.
        name = self.stack[0] if self.stack else "<module>"
        self.funcs.setdefault(name, _empty())[field].update(values)

    def visit_FunctionDef(self, node):
        if not self.stack:
            self.funcs.setdefault(node.name, _empty())
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in self.aliases:
            self._add("ops", {node.attr})
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name):
            self._add("calls", {node.func.id})
        for kw in node.keywords:
            if kw.arg == "target":
                self._add("targets", _targets_in(kw.value))
        self.generic_visit(node)

    def visit_Dict(self, node):
        for k, v in zip(node.keys, node.values):
            if isinstance(k, ast.Constant) and k.value == "kind":
                self._add("targets", _targets_in(v))
        self.generic_visit(node)


def _empty():
    return {"ops": set(), "calls": set(), "targets": set()}


def _targets_in(node) -> set[str]:
    found = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            kind = sub.value.split()[0].split("-")[0] if sub.value else ""
            if kind in TARGET_STRINGS:
                found.add(TARGET_STRINGS[kind])
    return found


def _lang_aliases(tree) -> dict[str, str]:
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("tilelang") and a.name.endswith("language") and a.asname:
                    aliases[a.asname] = a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                full = f"{node.module}.{a.name}"
                if full.startswith("tilelang") and full.endswith("language"):
                    aliases[a.asname or a.name] = full
    return aliases


def _gate_names(node) -> list[str]:
    names = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr.startswith("requires_"):
            names.append(sub.attr)
        elif isinstance(sub, ast.Name) and sub.id.startswith("requires_"):
            names.append(sub.id)
    return names


def _gate_backends(decorators) -> set[str] | None:
    """Backends allowed by stacked gates; None when ungated."""
    allowed = None
    for dec in decorators:
        call = dec if isinstance(dec, ast.Call) else None
        func = call.func if call else dec
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name == "requires_any" and call:
            union = set()
            for arg in call.args:
                for gate in _gate_names(arg):
                    union |= _gate_set(gate)
            this = union
        elif name.startswith("requires_"):
            this = _gate_set(name)
            if not this:
                continue
        else:
            continue
        allowed = this if allowed is None else allowed & this
    return allowed


def _gate_set(name: str) -> set[str]:
    if name in GATES:
        return set(GATES[name])
    if name.startswith("requires_cuda_compute_version"):
        return {"cuda", "xpu"} if name.endswith("_or_xpu") else {"cuda"}
    return set()


def scan_file(path: Path) -> list[dict]:
    """Return one record per test function (or one per example script)."""
    try:
        tree = ast.parse(path.read_text(errors="ignore"))
    except SyntaxError:
        return []
    aliases = _lang_aliases(tree)
    if not aliases:
        return []
    scan = _FileScan(set(aliases))
    scan.visit(tree)
    rel = path.relative_to(ROOT).as_posix()
    dir_hint = {b for prefix, b in DIR_HINTS if rel.startswith(prefix)}

    module_gate = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets):
            values = node.value.elts if isinstance(node.value, (ast.List, ast.Tuple)) else [node.value]
            module_gate = _gate_backends(values)

    def reach(name, seen):
        if name in seen or name not in scan.funcs:
            return
        seen.add(name)
        for callee in scan.funcs[name]["calls"]:
            reach(callee, seen)

    def union(names):
        out = _empty()
        for n in names:
            for k in out:
                out[k] |= scan.funcs[n][k]
        del out["calls"]
        return out

    records = []
    tests = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            tests.append((node.name, node.decorator_list))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                    tests.append((item.name, node.decorator_list + item.decorator_list))
    kind = "example" if rel.startswith("examples/") and not path.name.startswith("test_") else "test"
    if kind == "example":
        info = union(scan.funcs.keys())  # an example script runs as a whole
        records.append({"file": rel, "test": None, "kind": kind, "backends": dir_hint or {"any"}, **info})
        return records
    for name, decorators in tests:
        seen = set()
        reach(name, seen)
        info = union(seen)
        gate = _gate_backends(decorators)
        if module_gate is not None:
            gate = module_gate if gate is None else gate & module_gate
        if gate is not None:
            backends = gate
        elif dir_hint:
            backends = dir_hint
        elif info["targets"]:
            backends = set(info["targets"])
        else:
            backends = {"any"}
        records.append({"file": rel, "test": name, "kind": kind, "backends": backends, **info})
    return records


def scan_coverage() -> list[dict]:
    records = []
    for base in ("testing", "examples"):
        for path in sorted((ROOT / base).rglob("*.py")):
            if path.name.startswith(("test_", "example_")) or (
                base == "examples" and path.name != "__init__.py" and not path.name.startswith("_")
            ):
                records.extend(scan_file(path))
    return records


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def git_provenance() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        except OSError:
            return ""

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git("rev-parse", "HEAD"),
        "short": git("rev-parse", "--short", "HEAD"),
        "subject": git("log", "-1", "--format=%s"),
        "dirty": bool(dirty),
    }


def render(data: dict, out_dir: Path) -> str:
    ops, impls, records = data["ops"], data["impls"], data["records"]
    keys = list(BACKENDS)

    def title(k):
        name = BACKENDS[k][0]
        guide = _guide(k)
        return f"[{name}]({os.path.relpath(guide, out_dir)})" if guide.exists() else name

    titles = [title(k) for k in keys]
    prov = data["provenance"]

    # op -> backend ("any" for ungated) -> files
    tests = collections.defaultdict(lambda: collections.defaultdict(set))
    for rec in records:
        for op in rec["ops"]:
            if op not in ops:
                continue
            if rec["kind"] == "example":
                continue
            for b in rec["backends"]:
                tests[op][b].add(rec["file"])

    lines = []
    w = lines.append
    w(HEADER_BEGIN)
    w("")
    w("<!-- Generated by .agents/skills/tilelang-op-matrix/scripts/op_matrix.py; do not edit by hand. -->")
    w("")
    commit = f"`{prov['short']}`" + (" plus uncommitted changes" if prov["dirty"] else "")
    w(f"- **Generated at commit:** {commit} ({prov['subject']})")
    w(f"- **Date:** {data['date']}")
    w("")
    w(HEADER_END)
    w("")
    w("# TileLang operation support matrix")
    w("")
    w("Which backend dialects export each TileLang operation, which backends lower")
    w("the tile operations, and for which backends tests use them. Everything is")
    w("read from the source tree; nothing depends on the build or the hardware that")
    w("generated this file.")
    w("")
    w("A backend's own module (`tilelang.<backend>.language`) lists what that")
    w("backend declares. Tests import either that module or `tilelang.language`")
    w("(the CUDA dialect), so an operation missing from a backend's module can")
    w("still appear in that backend's tests.")
    w("")
    w("## Legend")
    w("")
    w("| Mark | Meaning |")
    w("| --- | --- |")
    w("| ✅ | Tile operation with a lowering registered for the backend |")
    w("| ❌ | Tile operation exported, but no lowering registered: compiling it fails |")
    w("| ⚪ | Exported by the backend's dialect; this table does not check its lowering |")
    w("| — | Not in the backend's dialect module, and no test for that backend uses it |")
    w("| 🧪 | At least one test for that backend uses the operation (alone: the operation is not in the backend's dialect module) |")
    w("")
    w("A test is for a backend when its gates (`requires_*` decorators,")
    w("`pytestmark`), its directory, or a pinned `target=` allow that backend;")
    w("ungated tests run on whichever device is present and are not credited to a")
    w("backend. A test uses every operation in the test function and in the")
    w("top-level helpers it calls in the same file. 🧪 says a test exists, not that")
    w("the operation works: the test may run it, check only its generated code, or")
    w("check that it is rejected. To list the tests and examples using an")
    w("operation, run `op_matrix.py --show <op>`.")
    guides = [BACKENDS[k][0] for k in keys if _guide(k).exists()]
    if guides:
        w("")
        w(f"Backends with a guide ({', '.join(guides)}) link to it from the table")
        w("headers; the guides document limits and fallbacks.")
    w("")

    by_cat = collections.defaultdict(list)
    for name, entry in ops.items():
        by_cat[entry["category"]].append(name)
    w("## Contents")
    w("")
    for cat, title in CATEGORIES:
        if by_cat.get(cat):
            w(f"- [{title}](#{_anchor(title)}) ({len(by_cat[cat])})")
    w("")
    for cat, title in CATEGORIES:
        names = sorted(by_cat.get(cat, []), key=str.lower)
        if not names:
            continue
        w(f"## {title}")
        w("")
        w("| Operation | " + " | ".join(titles) + " |")
        w("| --- | " + " | ".join(":---:" for _ in titles) + " |")
        for name in names:
            entry = ops[name]
            cells = []
            for k in keys:
                if k not in entry["backends"]:
                    # Kernels use tilelang.language (the CUDA facade) on every
                    # backend, so an op missing from a backend's own dialect
                    # module can still be tested there.
                    cells.append("🧪" if tests[name].get(k) else "—")
                    continue
                if name in TILE_IMPL:
                    mark = "✅" if TILE_IMPL[name] in impls.get(k, set()) else "❌"
                else:
                    mark = "⚪"
                cells.append(mark + (" 🧪" if tests[name].get(k) else ""))
            w(f"| `T.{name}` | " + " | ".join(cells) + " |")
        w("")

    return "\n".join(lines).rstrip() + "\n"


def show_op(data: dict, name: str) -> int:
    if name.startswith("T."):
        name = name[2:]
    if name not in data["ops"]:
        print(f"unknown operation: {name}", file=sys.stderr)
        return 1
    rows = collections.defaultdict(set)
    for rec in data["records"]:
        if name in rec["ops"]:
            key = rec["file"] if rec["kind"] == "example" else f"{rec['file']}::{rec['test']}"
            rows[key] |= {"example"} if rec["kind"] == "example" else rec["backends"]
    for key in sorted(rows):
        print(f"{key}\t{','.join(sorted(rows[key]))}")
    return 0


def _guide(key: str) -> Path:
    """tilelang/<package>/README.md for a backend (may not exist)."""
    return ROOT / BACKENDS[key][1].rsplit(".", 1)[0].replace(".", "/") / "README.md"


def _anchor(title: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")


def strip_header(text: str) -> str:
    if HEADER_BEGIN in text and HEADER_END in text:
        return text.split(HEADER_END, 1)[1]
    return text


# --------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--out", default="docs/op_support_matrix.md", help="Markdown output (default: %(default)s)")
    parser.add_argument("--json", help="Also write the raw data as JSON")
    parser.add_argument("--check", action="store_true", help="Exit 1 if --out differs from a fresh render (provenance header ignored)")
    parser.add_argument("--show", metavar="OP", help="Print every test and example using OP (with backends) and exit")
    args = parser.parse_args(argv)

    ops, errors = collect_ops()
    for key, err in errors.items():
        print(f"warning: cannot import {BACKENDS[key][1]}: {err}", file=sys.stderr)
    data = {
        "ops": ops,
        "import_errors": errors,
        "impls": registered_impls(),
        "records": scan_coverage(),
        "provenance": git_provenance(),
        "date": datetime.date.today().isoformat(),
    }
    if args.show:
        return show_op(data, args.show)
    if args.json:
        Path(args.json).write_text(json.dumps(data, default=lambda o: sorted(o) if isinstance(o, set) else str(o), indent=1))

    out = ROOT / args.out
    text = render(data, out.parent)
    if args.check:
        if not out.exists() or strip_header(out.read_text()) != strip_header(text):
            print(f"{args.out} is out of date; regenerate it with op_matrix.py", file=sys.stderr)
            return 1
        print(f"{args.out} is up to date")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {args.out}: {len(ops)} operations, {len(data['records'])} test/example records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
