#!/usr/bin/env python3
"""
Build a Lean 4 module declared with `py_module <mod_name>` into a native
CPython C-API extension module (`<mod_name><EXT_SUFFIX>`).

Example:
    python3 scripts/build_ext.py --lean-lib DemoExt --module leanpy_demo --out-dir build/ext
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import sysconfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from py_config import find_include


def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd, env=env)


def find_init_symbol(root_dir: str, lean_lib: str) -> str:
    ir_c = os.path.join(root_dir, ".lake", "build", "ir", *lean_lib.split(".")) + ".c"
    if not os.path.exists(ir_c):
        raise FileNotFoundError(f"Expected generated C file not found: {ir_c}")
    with open(ir_c, "r", encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"LEAN_EXPORT\s+lean_object\*\s+(initialize_[A-Za-z0-9_]+)\(uint8_t", text)
    if not m:
        raise RuntimeError(f"Could not locate initialize_* symbol in {ir_c}")
    return m.group(1)


def find_static_lib(lib_dir: str, lib_name: str) -> str:
    # Lake may prefix static libraries with package name (e.g. liblean_x2dpython_DemoExt.a)
    exact = os.path.join(lib_dir, f"lib{lib_name}.a")
    if os.path.exists(exact):
        return exact
    matches = glob.glob(os.path.join(lib_dir, f"*{lib_name}.a"))
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Prefer shortest match ending in _{lib_name}.a
        for m in sorted(matches, key=len):
            if m.endswith(f"_{lib_name}.a"):
                return m
        return matches[0]
    raise FileNotFoundError(f"Could not find static archive for {lib_name} in {lib_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build a native CPython extension from a Lean 4 library.")
    parser.add_argument("--lean-lib", required=True, help="Lake lean_lib name (e.g. DemoExt)")
    parser.add_argument("--module", required=True, help="Python module name used in `py_module <name>`")
    parser.add_argument("--doc", default="Native Lean 4 extension module built with LeanPy", help="Module docstring")
    parser.add_argument("--out-dir", default="build/ext", help="Output directory for the compiled .so")
    parser.add_argument("--no-lake", action="store_true", help="Skip running `lake build`")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if not args.no_lake:
        lake_env = os.environ.copy()
        lake_env["LEANPY_PYTHON"] = sys.executable
        run(["lake", "build", f"{args.lean_lib}:static", "LeanPy:static", "libleanpy_c"], cwd=root_dir, env=lake_env)

    lean_prefix = subprocess.check_output(["lean", "--print-prefix"], text=True).strip()
    lean_inc = os.path.join(lean_prefix, "include")
    lean_libdir = subprocess.check_output(["lean", "--print-libdir"], text=True).strip()
    py_inc = find_include()
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    init_sym = find_init_symbol(root_dir, args.lean_lib)
    setup_sym = f"leanpy_init_{args.module}"

    lib_dir = os.path.join(root_dir, ".lake", "build", "lib")
    ext_lib = find_static_lib(lib_dir, args.lean_lib)
    leanpy_lib = find_static_lib(lib_dir, "LeanPy")
    c_bridge_lib = find_static_lib(lib_dir, "leanpy_c")

    shim_c = os.path.join(out_dir, f"{args.module}_init.c")
    shim_o = os.path.join(out_dir, f"{args.module}_init.o")
    out_so = os.path.join(out_dir, f"{args.module}{ext_suffix}")

    escaped_doc = args.doc.replace("\\", "\\\\").replace('"', '\\"')
    with open(shim_c, "w", encoding="utf-8") as f:
        f.write(
            '#include "leanpy.h"\n\n'
            f'LEANPY_MODULE_INIT({args.module}, "{escaped_doc}", {init_sym}, {setup_sym})\n'
        )

    cc = os.environ.get("CC", "cc")
    run([
        cc, "-c", "-fPIC", "-O2", "-Wall", "-Wextra",
        f"-I{lean_inc}",
        f"-I{py_inc}",
        f"-I{os.path.join(root_dir, 'csrc')}",
        shim_c, "-o", shim_o,
    ])

    if sys.platform == "darwin":
        link_cmd = [
            cc, "-bundle", "-undefined", "dynamic_lookup",
            shim_o,
            f"-Wl,-force_load,{ext_lib}",
            leanpy_lib,
            c_bridge_lib,
            f"-L{lean_libdir}",
            "-lleanshared",
            "-lInit_shared",
            f"-Wl,-rpath,{lean_libdir}",
            "-o", out_so,
        ]
    else:
        link_cmd = [
            cc, "-shared",
            shim_o,
            "-Wl,--whole-archive", ext_lib, "-Wl,--no-whole-archive",
            leanpy_lib,
            c_bridge_lib,
            f"-L{lean_libdir}",
            "-lleanshared",
            "-lInit_shared",
            f"-Wl,-rpath,{lean_libdir}",
            "-o", out_so,
        ]

    run(link_cmd)
    print(f"\nBuilt native Python extension: {out_so}")


if __name__ == "__main__":
    main()
