# LeanPy

Use Python libraries directly from Lean 4, or write Lean 4 code and import it directly in Python.

LeanPy runs both languages in the same process—no network calls, no subprocesses, and no data serialization. Values keep their identity when passed back and forth, memory is cleaned up automatically on both sides, and numeric arrays can be shared between Lean and Python (including NumPy) without copying data.

## Calling Python from Lean

Import any Python library and call its functions, methods, and attributes directly from Lean:

```lean
import LeanPy
open LeanPy LeanPy.Dynamic

def main : IO Unit := Py.withPython do
  let plt ← Py.import "matplotlib.pyplot"
  let np  ← Py.import "numpy"

  let mut xs := FloatArray.emptyWithCapacity 200
  let mut ys := FloatArray.emptyWithCapacity 200
  for i in [:200] do
    let x := i.toFloat * 0.05
    xs := xs.push x
    ys := ys.push (Float.sin x)

  let fig ← plt.figure (figsize := (8.0, 6.0))
  let _ ← fig.axes[0].plot (np.asarray xs) (np.asarray ys) (label := "sin(x)") (linewidth := 2.0)
  let _ ← fig.axes[0].set_title "Computed in Lean 4"
  let _ ← fig.legend ()
  let _ ← plt.savefig "sine.png" (dpi := 150)
  Py.finalize
```

Build and run the included Lean-to-Python demo and test suite:

```bash
lake build lean-host-demo test-lean-to-py
.lake/build/bin/lean-host-demo
.lake/build/bin/test-lean-to-py
```

## Calling Lean from Python

Export Lean functions and data types as a native Python module:

```lean
import LeanPy
open LeanPy

structure Vec2 where
  x : Float
  y : Float
  deriving BEq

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

Build the Python module and use it from Python:

```bash
python3 scripts/build_ext.py --lean-lib DemoExt --module leanpy_demo
PYTHONPATH=build/ext python3 tests/test_py_to_lean.py
```

```python
import leanpy_demo as m

print(m.add(10**40, 23))          # arbitrary-precision integers work seamlessly
v = m.Vec2(3.0, 4.0)
print(v.norm(), v + m.Vec2(1, 2)) # 5.0 (4.000000, 6.000000)
```

## Highlights

- **Both directions in one library**: call Python from Lean executables, import compiled Lean modules from Python, and pass callbacks back and forth.
- **Automatic memory management**: Lean and Python objects are freed automatically as soon as neither side references them.
- **Fast calls and shared arrays**: low-overhead function calls (~10M+ Python-to-Lean calls/sec on Apple Silicon) and direct sharing of byte arrays, float arrays, and N-dimensional CPU/GPU tensors with NumPy, PyTorch, JAX, and MLX without copying.
- **Natural type conversions**: booleans, arbitrary-size integers, floats, strings, bytes, tuples, lists, dictionaries, options, custom Lean types, and functions convert automatically.
- **Clear error handling**: Python exceptions become Lean errors, and Lean errors become Python exceptions.
- **Works on standard Lean 4**: no custom compiler required.

## Selecting a Python Interpreter

By default, LeanPy detects your Python installation via `uv python find` or `python3`. To choose a specific interpreter, set `LEANPY_PYTHON`:

```bash
LEANPY_PYTHON=/path/to/python3 lake build test-lean-to-py
```

## Documentation

- [Usage Guide & API Overview](doc/guide.md) — type conversions, custom classes, buffers, callbacks, and building Python extensions
- [Architecture & Memory Model](doc/architecture.md) — reference counting, thread safety, calling conventions, and buffer internals
- [Dynamic Member Lookup & Calling](doc/dynamic-syntax.md) — how dot-access and keyword calls work on standard Lean 4, plus the optional compiler patch

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
