# Usage Guide & API Overview

## Module Layout

| Module | Contents |
|---|---|
| [LeanPy/Core.lean](../LeanPy/Core.lean) | `PyObject`, `Py.init`, `Py.finalize`, `Py.withPython`, `Py.allowThreads`, `Py.none`, primitive FFI, RC introspection |
| [LeanPy/Protocol.lean](../LeanPy/Protocol.lean) | Full Python object protocol: attributes, calls/kwargs, indexing, arithmetic, comparisons, `ForIn`, `withContext`, `Py.import`, `Py.eval`, `Py.exec` |
| [LeanPy/Convert.lean](../LeanPy/Convert.lean) | `ToPy` and `FromPy` typeclasses, `Py.to`, `PyObject.as`, typed attribute/item helpers |
| [LeanPy/Callable.lean](../LeanPy/Callable.lean) | `PyCallDispatch`, `Py.fn`, `Py.fn0`, `Py.fnKw`, `Py.fnRaw`, `Py.property`, `Py.staticMethod`, `Py.classMethod` |
| [LeanPy/Buffer.lean](../LeanPy/Buffer.lean) | `PyBuffer`, `Py.byteArrayBuffer`, `Py.floatArrayBuffer`, `Py.getBuffer`, zero-copy `FloatArray` instances |
| [LeanPy/Class.lean](../LeanPy/Class.lean) | `PyType α`, `PyClass α`, `PyTypeCell α`, `defInit`, `defInitNamed`, `defInitOverload`, `defMethod`, `defMethodNamed`, `defMutMethod`, `defProperty`, `defPropertyRW`, `dynamicAttr`, dunders |
| [LeanPy/Enum.lean](../LeanPy/Enum.lean) | `PyEnum α`, `PyEnumCell α`, `PyEnumClass α` — Python `enum.Enum` & `enum.IntEnum` bindings |
| [LeanPy/Module.lean](../LeanPy/Module.lean) | `PyModule` builder (`defFn`, `defFn0`, `defFnNamed`, `defFnKw`, `defOverload`, `defClass`, `defClassCell`, `defEnumCell`, `defException`, `defSubmodule`, `setAttr`, `registerInSysModules`) |
| [LeanPy/Syntax.lean](../LeanPy/Syntax.lean) | `declare_py_class`, `declare_py_enum`, `py_list![]`, `py_tuple![]`, `py_dict!{}`, `py_module` |
| [LeanPy/Dynamic.lean](../LeanPy/Dynamic.lean) | `DynamicMemberLookup`, `DynamicCallable`, `ToDynamicArg`, `GetElem` (`open LeanPy.Dynamic`) |

## Type Conversions (`ToPy` / `FromPy`)

| Lean Type | Python Type | Notes |
|---|---|---|
| `PyObject` | any object | Zero-copy identity (`a is b`) |
| `Unit` | `None` | Exact check on `FromPy` |
| `Bool` | `bool` | Truthiness via `PyObject_IsTrue` |
| `Int` | `int` | O(1) scalar fast path; exact arbitrary-precision fallback for >64-bit ints |
| `Nat` | `int` | O(1) scalar fast path; rejects negative ints with `ValueError` |
| `Int64`, `UInt64`, `Int32`, `UInt32`, `UInt8`, `USize` | `int` | Range-checked on `FromPy` (`OverflowError`) |
| `Float` | `float` | `double` (`PyFloat_FromDouble` / `PyFloat_AsDouble`) |
| `String` | `str` | Full UTF-8 |
| `ByteArray` | `bytes` / buffer | `FromPy` accepts any contiguous buffer object |
| `FloatArray` | `leanpy.Buffer` / buffer / sequence | `ToPy` returns a zero-copy float64 PEP 3118 buffer; `FromPy` fast-copies `"d"` buffers and falls back to float sequences |
| `Option α` | `None` or `α` | `none` ↔ `None` |
| `α × β` | 2-`tuple` | `FromPy` accepts any 2-element sequence |
| `Array α`, `List α` | `list` / sequence | `FromPy` accepts any iterable |
| `Std.HashMap κ ν` | `dict` | Roundtrips key/value pairs |
| Any `[PyClass α]` | Custom Python class | O(1) 24-byte `LeanPyObj` box/unbox |

## Calling Python from Lean

### Explicit Protocol API

```lean
import LeanPy
open LeanPy

def exampleExplicit : IO Unit := Py.withPython do
  let json ← Py.import "json"
  let payload ← py_dict!{
    "lang" => "Lean 4",
    "nums" => #[1, 2, 3]
  }
  let text ← (← json.callMethodKw "dumps" #[payload] #[("indent", ← Py.to (2 : Int))]).as String
  IO.println text

  -- Iterate any Python iterable with `for ... in ...`
  let pyList ← Py.to (#[10, 20, 30] : Array Int)
  let mut sum : Int := 0
  for item in pyList do
    sum := sum + (← item.as Int)

  -- Python `with` context manager
  let ctx ← Py.eval "open('/dev/null', 'r')"
  ctx.withContext fun f => do
    let _ ← f.callMethod "read"
```

For terse dot-member and keyword-call syntax (`json.dumps payload (indent := 2)`), see [doc/dynamic-syntax.md](dynamic-syntax.md).

## Exporting Lean Functions & Classes to Python

### Functions, Named Defaults & Overloads

`m.defFn` automatically wraps pure or `IO` Lean functions of any arity using `PyCallDispatch`:

```lean
m.defFn "add" (fun (a b : Int) => a + b) "Add two integers."
m.defFn0 "answer" (fun () => (42 : Int)) "Zero-argument pure thunk."
m.defFnNamed "scale" #[Py.arg "x", Py.argDefault "factor" (2 : Int)]
  (fun (x factor : Int) => x * factor)
m.defOverload "show_val" #[
  Py.overloadCase (fun (x : Int) => s!"int:{x}"),
  Py.overloadCase (fun (x : String) => s!"str:{x}")
]
m.defFnKw "variadic" (fun args kwargs => do
  -- `args : Array PyObject`, `kwargs : Array (String × PyObject)`
  Py.to (args.size + kwargs.size))
```

### Enums & Custom Exceptions

```lean
inductive Color where | red | green | blue deriving BEq
declare_py_enum Color as colorCell

py_module my_ext (m) do
  let _ ← m.defEnumCell colorCell "Color"
    #[("RED", 1, .red), ("GREEN", 2, .green), ("BLUE", 3, .blue)]
  let myErr ← m.defException "MyError" Option.none "Custom exception."
  m.defFn "fail" (fun (msg : String) => (Py.raiseException myErr msg : IO Unit))
```

### Classes

Register a Lean type with `declare_py_class` so it automatically gets `ToPy` and `FromPy` instances:

```lean
structure Vec2 where
  x : Float
  y : Float
  deriving BEq

declare_py_class Vec2 as vec2Cell

py_module my_ext (m) do
  let _ ← m.defClassCell vec2Cell "Vec2" "2D vector" fun cls => do
    cls.defInit Vec2.mk
    cls.defPropertyRW "x" Vec2.x (fun v x => { v with x })
    cls.defPropertyRW "y" Vec2.y (fun v y => { v with y })
    cls.defMethod "dot" (fun (a b : Vec2) => a.x * b.x + a.y * b.y)
    cls.defMutMethod "translate" (fun v (dx dy : Float) => Vec2.mk (v.x + dx) (v.y + dy))
    cls.defStaticMethod "origin" (pure (Vec2.mk 0.0 0.0) : IO Vec2)
    cls.defRepr (fun v => s!"Vec2({v.x}, {v.y})")
    cls.defEq
    cls.defAdd (fun a b => ⟨a.x + b.x, a.y + b.y⟩)
    cls.defSub (fun a b => ⟨a.x - b.x, a.y - b.y⟩)
    cls.defNeg (fun a => ⟨-a.x, -a.y⟩)

  -- Functions using `Vec2` or `Array Vec2` marshal in O(1) automatically
  m.defFn "sum_vecs" (fun (vs : Array Vec2) =>
    vs.foldl (fun a b => ⟨a.x + b.x, a.y + b.y⟩) ⟨0.0, 0.0⟩)
```

Python code can also subclass exported Lean classes normally (`class TaggedVec2(my_ext.Vec2): ...`).

## Zero-Copy Buffers & DLPack Tensors

### Lean → Python (PEP 3118 + `__dlpack__` / `__dlpack_device__`)

Every `leanpy.Buffer` implements **both** PEP 3118 (`memoryview`, `bytes`, `numpy.asarray`) and DLPack (`numpy.from_dlpack`, `torch.from_dlpack`, `jax.dlpack.from_dlpack`, `mlx.core.from_dlpack`):

```lean
-- 1D ByteArray & FloatArray
let fa : FloatArray := ⟨#[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]⟩
let pyBuf ← Py.floatArrayBuffer fa      -- or `Py.to fa`

-- N-dimensional FloatArray or typed ByteArray tensor
let mat ← Py.floatArrayTensor fa #[2, 3]
let i32 ← Py.byteArrayTensor ba #[4, 4] DLDataType.int32

-- Arbitrary external / GPU / Metal / CUDA pointer kept alive by any Lean `owner`
let gpu ← Py.dlpackExportRaw owner rawPtr #[64, 64] DLDataType.float32
  (device := .metal) (deviceId := 0) (byteOffset := 0) (strides := some #[64, 1])
```

### Python → Lean (`PyBuffer` & `DLTensor`)

```lean
-- PEP 3118 buffer protocol
let buf ← Py.getBuffer pyObj
let x0  ← buf.getFloat64 0      -- O(1) zero-copy indexed read
let fa  ← buf.toFloatArray      -- single C memcpy into FloatArray
buf.release                     -- optional early release (also automatic on GC)

-- DLPack N-D tensor (from PyTorch, JAX, NumPy, MLX, CuPy, or leanpy.Buffer)
let t ← Py.fromDLPack pyTensor  -- or `pyTensor.as DLTensor`
let shape ← t.shape             -- Array Int64
let strides ← t.strides         -- element strides
let dev ← t.deviceType          -- .cpu, .cuda, .metal, ...
let ptr ← t.dataPtr             -- effective (data + byte_offset) address
let val ← t.getFloat64 #[1, 2]  -- zero-copy strided CPU read
let pyAgain ← t.toPy            -- zero-copy re-export back to Python!
t.release                       -- optional early deleter invocation
```

## Building Native Python Extensions

1. Add a `lean_lib` target in `lakefile.lean` containing your `py_module <mod_name> (m) do ...` declaration.
2. Run [scripts/build_ext.py](../scripts/build_ext.py):

```bash
python3 scripts/build_ext.py \
  --lean-lib DemoExt \
  --module leanpy_demo \
  --out-dir build/ext
```

This builds the Lean static archives via Lake, discovers the `initialize_*` symbol automatically, generates the `PyInit_<mod_name>` C shim, and links `build/ext/<mod_name><EXT_SUFFIX>` (`-bundle -undefined dynamic_lookup` on macOS, `-shared` on Linux).

## Conformance Test Suite

Run all 7 nanobind-inspired conformance test modules (functions, classes, containers, NDArray/DLPack, exceptions, enums, and multithreading):

```bash
python3 scripts/build_ext.py --lean-lib NbTestExt --module nb_compat_ext --out-dir build/ext
PYTHONPATH=build/ext python3 tests/nanobind_compat/run_all.py
```

See [tests/nanobind_compat/ATTRIBUTION.md](../tests/nanobind_compat/ATTRIBUTION.md) for attribution details.

## Dynamic Modules in Lean-Hosted Mode

You can also expose Lean functions and classes to embedded Python code at runtime without building a `.so`:

```lean
let mod ← PyModule.create "lean_live" "Dynamic Lean module"
mod.defFn "square" (fun (n : Int) => n * n)
mod.registerInSysModules "lean_live"
-- Python code executed via `Py.exec` / `Py.eval` can now `import lean_live`!
```
