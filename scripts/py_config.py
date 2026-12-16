#!/usr/bin/env python3
"""Query Python C-API include/link flags for LeanPy builds."""
import os
import sys
import sysconfig


def find_include():
    inc = sysconfig.get_path("include")
    if inc and os.path.exists(os.path.join(inc, "Python.h")):
        return inc
    inc_py = sysconfig.get_config_var("INCLUDEPY")
    if inc_py and os.path.exists(os.path.join(inc_py, "Python.h")):
        return inc_py
    # macOS CLT fallback
    base = sys.base_prefix
    for cand in [
        os.path.join(base, "Headers"),
        os.path.join(base, "include", f"python{sys.version_info.major}.{sys.version_info.minor}"),
    ]:
        if os.path.exists(os.path.join(cand, "Python.h")):
            return cand
    return inc or ""


def find_lib():
    libdir = sysconfig.get_config_var("LIBDIR") or ""
    ldlib = sysconfig.get_config_var("LDLIBRARY") or ""
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    # Check standard libpythonX.Y.(dylib|so|a)
    for d in [libdir, os.path.join(sys.base_prefix, "lib")]:
        if d and os.path.isdir(d):
            for name in [ldlib, f"libpython{ver}.dylib", f"libpython{ver}.so", f"libpython{ver}.a"]:
                if name and os.path.exists(os.path.join(d, name)):
                    return d, f"python{ver}"
    # macOS Framework fallback (e.g. Xcode / CLT Python3.framework)
    if "Python3.framework" in sys.base_prefix:
        fw_path = os.path.join(sys.base_prefix, "Python3")
        if os.path.exists(fw_path):
            return sys.base_prefix, fw_path
    return libdir, f"python{ver}"


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    inc = find_include()
    libdir, libname = find_lib()
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    if mode == "include":
        print(inc)
    elif mode == "libdir":
        print(libdir)
    elif mode == "libname":
        print(libname)
    elif mode == "ext-suffix":
        print(ext_suffix)
    elif mode == "embed-ldflags":
        if os.path.exists(libname):
            print(f"{libname} -Wl,-rpath,{libdir}")
        else:
            flags = [f"-L{libdir}", f"-l{libname}"]
            if sys.platform == "darwin":
                flags.append(f"-Wl,-rpath,{libdir}")
            elif sys.platform.startswith("linux"):
                flags.append(f"-Wl,-rpath,{libdir}")
            print(" ".join(flags))
    elif mode == "python-exe":
        print(sys.executable)
    else:
        print(f"PYTHON={sys.executable}")
        print(f"INCLUDE={inc}")
        print(f"LIBDIR={libdir}")
        print(f"LIBNAME={libname}")
        print(f"EXT_SUFFIX={ext_suffix}")


if __name__ == "__main__":
    main()
