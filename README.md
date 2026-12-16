# LeanPy

A low-overhead, 1:1 bidirectional binding library between **Lean 4** and **CPython** — combining **SwiftPython / PythonKit**-style dynamic Python interop from Lean with **nanobind**-style native CPython extension modules from Lean.

## Architecture: Symmetric Reference-Counted Interop

Both Lean 4 (Perceus RC) and CPython use deterministic reference counting. LeanPy bridges the two runtimes directly at the object level with minimal overhead:

| Direction | Representation | Lifetime & Thread Safety |
|---|---|---|
| **Python → Lean** (`PyObject`) | Lean `lean_external_class` storing `PyObject*` directly as `m_data` | Copying a `PyObject` in Lean bumps only Lean's RC (no GIL traffic). Dropping the last Lean reference runs a finalizer that acquires the GIL (fast-path `PyGILState_Check()` when already held) and calls `Py_DECREF`. `Py_AtExit` guards against teardown races. |
| **Lean → Python** (`LeanPyObj`) | Compact **24-byte** CPython heap type (`PyObject_HEAD` + `lean_object*`) | `lean_mark_mt` ensures atomic cross-thread RC before handing to Python. `tp_dealloc` calls `lean_dec` and releases the heap type cleanly. |
| **Callables** (`LeanPyFunc`) | **PEP 590 Vectorcall** + `tp_descr_get` descriptor | Zero tuple allocation for positional calls (~9.5M calls/sec Python → Lean on Apple Silicon). Attaching a `LeanPyFunc` to a class makes it a bound method automatically. |
| **Buffers** (`LeanPyBuffer` / `PyBuffer`) | **PEP 3118** `Py_buffer` protocol | Zero-copy read-only views over Lean `ByteArray` (`"B"`) and `FloatArray` (`"d"`) for Python `memoryview`, `bytes`, `array.array`, and NumPy. |

## Features

- **1:1 Identity & Zero Leaks**: `PyObject` roundtrips preserve exact pointer identity (`a is b`), and `LeanPyObj` unboxes in O(1) with zero serialization.
- **Full Python Object Protocol (`LeanPy.Protocol`)**: attributes, PEP 590 calls + kwargs, indexing/slicing, numeric operators, rich comparisons, `ForIn` (`for x in pyObj do ...`), and context managers (`withContext`).
- **1:1 Type Conversions (`LeanPy.Convert`)**: `ToPy` / `FromPy` for `PyObject`, `Unit`, `Bool`, arbitrary-precision `Int` & `Nat` (O(1) scalar fast path + exact big-int fallback), fixed-width ints (`Int64`, `UInt64`, `Int32`, `UInt32`, `UInt8`, `USize`), `Float`, UTF-8 `String`, `ByteArray`, `FloatArray`, `Option`, `Prod`, `Array`, `List`, and `Std.HashMap`.
- **Automatic Arbitrary-Arity Callables (`LeanPy.Callable`)**: `PyCallDispatch` wraps pure or `IO` Lean functions of any arity into PEP 590 vectorcall callables.
- **Nanobind-Style Classes (`LeanPy.Class`)**: `PyType α` + `declare_py_class` binds any Lean type as a subclassable CPython heap class with `__init__`, read-only/read-write `@property`, methods, functional mutating methods (`defMutMethod`), `@staticmethod`, `@classmethod`, and dunders (`__repr__`, `__str__`, `__eq__`, `__hash__`, `__len__`, `__getitem__`, `__call__`, `__add__`, `__sub__`, `__mul__`, `__neg__`).
- **Bidirectional Exceptions & GIL Control**: Python exceptions bridge into `IO.Error`; Lean `IO.Error` maps to `leanpy.LeanError` (or standard Python exceptions like `ValueError`/`TypeError`). `Py.allowThreads` releases the GIL during parallel Lean work.

## Quick Start

### 1. Lean-Hosted Mode (SwiftPython / `@dynamicMemberLookup` + `@dynamicCallable`)

```lean
import LeanPy
open LeanPy LeanPy.Dynamic

def main : IO Unit := Py.withPython do
  let plt ← Py.import "matplotlib.pyplot"
  let np  ← Py.import "numpy"

  let fig ← plt.figure (figsize := (8.0, 6.0))
  let _ ← fig.axes[0].plot (np.asarray xs) (np.asarray ys) (label := "sin(x)") (linewidth := 2.0)
  let _ ← fig.axes[0].set_title "Computed in Lean 4"
  let _ ← fig.legend ()
  let _ ← plt.savefig "sine.png" (dpi := 150)
  Py.finalize
```

Build and run the Lean-hosted demo and test suite:

```bash
lake build lean-host-demo test-lean-to-py
.lake/build/bin/lean-host-demo
.lake/build/bin/test-lean-to-py
```

### 2. Python-Hosted Mode (Native CPython Extension, nanobind style)

```lean
import LeanPy
open LeanPy

structure Vec2 where x : Float; y : Float deriving BEq
declare_py_class Vec2 as vec2Cell

py_module leanpy_demo (m) do
  m.defFn "add" (fun (a b : Int) => a + b)
  let _ ← m.defClassCell vec2Cell "Vec2" "2D vector" fun cls => do
    cls.defInit Vec2.mk
    cls.defPropertyRW "x" Vec2.x (fun v x => { v with x })
    cls.defPropertyRW "y" Vec2.y (fun v y => { v with y })
    cls.defMethod "norm" (fun v => Float.sqrt (v.x * v.x + v.y * v.y))
    cls.defAdd (fun a b => ⟨a.x + b.x, a.y + b.y⟩)
    cls.defEq
```

Build the native `.so` extension and run Python tests:

```bash
python3 scripts/build_ext.py --lean-lib DemoExt --module leanpy_demo
PYTHONPATH=build/ext python3 tests/test_py_to_lean.py
```

Set `LEANPY_PYTHON=/path/to/python3` to target a specific Python interpreter (auto-detects `uv python find` or `python3` by default).

## Optional Lean 4 Compiler Patch

`LeanPy` runs on **vanilla Lean 4** out of the box via scoped term elaborators in [LeanPy/Dynamic.lean](LeanPy/Dynamic.lean) (`open LeanPy.Dynamic`).

For native compiler-level support (no `open LeanPy.Dynamic`, native `|>.` pipe projections, and full `InfoTree` hover metadata), see the standalone `git apply`-ready patch against Lean 4 v4.37.0 in [patches/lean4-dynamic-lookup-callable.patch](patches/lean4-dynamic-lookup-callable.patch).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).


