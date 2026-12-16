# Dynamic Member Lookup & Dynamic Calling

LeanPy brings Swift-style `@dynamicMemberLookup` and `@dynamicCallable` to Lean 4 so Python objects can be used with natural dot-access, indexing, and keyword arguments.

## Usage on Vanilla Lean 4

Open `LeanPy.Dynamic` in any file or declaration:

```lean
import LeanPy
open LeanPy LeanPy.Dynamic

def demo : IO Unit := Py.withPython do
  let math ← Py.import "math"
  let pi ← (← math.pi).as Float
  let floored ← (← math.floor (math.sqrt 10.0)).as Int

  let json ← Py.import "json"
  let d ← py_dict!{ "b" => (2 : Int), "a" => (1 : Int) }
  let s ← (← json.dumps d (sort_keys := true)).as String

  -- Chained member lookup + `GetElem` indexing + keyword args + 0-arg `()`
  let plt ← Py.import "matplotlib.pyplot"
  let fig ← plt.figure (figsize := (8.0, 6.0))
  let _ ← fig.axes[0].set_title "Hello from Lean 4"
  let _ ← fig.legend ()
```

### Rules & Precedence

- **Real Lean fields and methods always win**: `fig.refCount`, `obj.as Float`, `obj.getAttr "x"`, `Array.push`, etc. resolve normally via Lean's built-in elaborator.
- **Mixed real-then-dynamic chains**: if `ctx` is an ordinary Lean `structure` containing a field `plt : PyObject`, `ctx.plt.figure (figsize := (10.0, 5.0))` resolves `.plt` as a real structure projection and `.figure` dynamically.
- **Zero-argument calls**: pass literal `()` (`fig.legend ()`, `plt.close ()`) to invoke a Python callable with 0 positional arguments. Calls with only keyword arguments (`plt.figure (figsize := (8.0, 6.0))`) need no `()`.
- **Nested calls**: `ToDynamicArg (IO PyObject) (IO PyObject)` lets you write `plt.plot (np.asarray xs) (np.asarray ys)` without nested `←` arrows.

## Extensibility via Typeclasses

The mechanism in [LeanPy/Dynamic.lean](../LeanPy/Dynamic.lean) is driven by three general typeclasses—not hardcoded to `PyObject`:

```lean
class DynamicMemberLookup (α : Type) (ρ : outParam Type) where
  dynamicMember : α → String → ρ

class ToDynamicArg (α : Type) (Arg : Type) where
  toDynamicArg : α → Arg

class DynamicCallable (α : Type) (Arg : outParam Type) (ρ : outParam Type) where
  dynamicCall : α → Array Arg → Array (String × Arg) → ρ
```

Any user type (e.g. JSON values, JS/WASM handles, RPC proxies) can implement these classes and get the exact same syntax under `open LeanPy.Dynamic`.

## How It Works on Stock Lean 4

[LeanPy/Dynamic.lean](../LeanPy/Dynamic.lean) registers three scoped term elaborators (`@[scoped term_elab ident]`, `@[scoped term_elab proj]`, `@[scoped term_elab app]`) that:
1. Fast-reject normal Lean identifiers, projections, and function applications via `throwUnsupportedSyntax`.
2. Reuse `Lean.Elab.Term.expandApp` so Lean's native `(key := val)` named-argument syntax works out of the box.
3. Run `synthesizeSyntheticMVarsUsingDefault` on each argument so numeric/scientific literals (`9.0`, `150`, `(8.0, 6.0)`) default to `Float` / `Nat` before `ToDynamicArg` synthesis.

## Optional Lean 4 Compiler Patch

For native compiler-level support—eliminating `open LeanPy.Dynamic`, removing the `import Lean.Elab.App` compile-time dependency, and gaining native `|>.` pipe projections and full `InfoTree` hover metadata—see [patches/lean4-dynamic-lookup-callable.patch](../patches/lean4-dynamic-lookup-callable.patch).

The 182-line patch targets `leanprover/lean4` `v4.37.0` across two files:
- `src/lean/Init/Coe.lean`: defines universe-polymorphic `DynamicMemberLookup`, `ToDynamicArg`, and `DynamicCallable` next to `CoeFun`.
- `src/lean/Lean/Elab/App.lean`:
  - Adds `LValResolution.dynamicMember` and a `tryDynamicMemberLookup?` fallback on the error path of `resolveLVal`.
  - Adds `tryDynamicCall` in `synthesizePendingAndNormalizeFunType` right after `coerceToFunction?`.

To test against a local `lean4` checkout at `v4.37.0`:

```bash
git -C /path/to/lean4 apply /path/to/lean-python/patches/lean4-dynamic-lookup-callable.patch
```
