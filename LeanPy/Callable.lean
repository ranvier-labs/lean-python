import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert

namespace LeanPy

/-- Raw low-level Python callable signature (PEP 590 vectorcall target). -/
abbrev PyRawFn := Array PyObject → Option (Array (String × PyObject)) → IO PyObject

namespace Py

/-- Wrap a raw Lean closure into a PEP 590 vectorcall `PyObject` (`leanpy.LeanFunc`).
    Also implements `tp_descr_get`, so attaching it to a Python class makes it a
    bound instance method automatically. -/
@[extern "leanpy_func_new"]
opaque fnRaw (name : @& String) (doc : @& String) (fn : PyRawFn) : IO PyObject

@[extern "leanpy_property_new"]
opaque property (fget : @& PyObject) (fset : @& Option PyObject := Option.none) (doc : @& String := "") : IO PyObject

@[extern "leanpy_staticmethod_new"]
opaque staticMethod (fn : @& PyObject) : IO PyObject

@[extern "leanpy_classmethod_new"]
opaque classMethod (fn : @& PyObject) : IO PyObject

end Py

/--
Recursive nanobind-style typeclass that automatically marshals positional Python
arguments via `FromPy` into any arbitrary-arity Lean pure or `IO` function and
marshals the return value back via `ToPy`.
-/
class PyCallDispatch (α : Type) where
  arity : Nat
  dispatch : α → Array PyObject → Nat → IO PyObject

instance (priority := low) {ρ : Type} [ToPy ρ] : PyCallDispatch ρ where
  arity := 0
  dispatch v args idx := do
    if args.size != idx then
      throw <| IO.userError s!"TypeError: expected {idx} positional argument(s), got {args.size}"
    ToPy.toPy v

instance {ρ : Type} [ToPy ρ] : PyCallDispatch (IO ρ) where
  arity := 0
  dispatch act args idx := do
    if args.size != idx then
      throw <| IO.userError s!"TypeError: expected {idx} positional argument(s), got {args.size}"
    let r ← act
    ToPy.toPy r

instance (priority := high) {α β : Type} [FromPy α] [PyCallDispatch β] : PyCallDispatch (α → β) where
  arity := 1 + PyCallDispatch.arity (α := β)
  dispatch f args idx := do
    if h : idx < args.size then
      let a ← FromPy.fromPy args[idx]
      PyCallDispatch.dispatch (f a) args (idx + 1)
    else
      let expected := idx + 1 + PyCallDispatch.arity (α := β)
      throw <| IO.userError s!"TypeError: expected {expected} positional argument(s), got {args.size}"

namespace Py

/-- Wrap any Lean function (pure or `IO`, any arity) as a low-overhead PEP 590
    vectorcall Python callable. -/
def fn {α : Type} (name : String) (f : α) [PyCallDispatch α] (doc : String := "") : IO PyObject :=
  fnRaw name doc fun args kwargs? => do
    if let some kw := kwargs? then
      if h : 0 < kw.size then
        throw <| IO.userError s!"TypeError: {name}() got unexpected keyword argument '{kw[0].1}'"
    PyCallDispatch.dispatch f args 0

/-- Wrap a 0-argument pure Lean thunk `Unit → ρ` as a 0-argument Python callable `f()`. -/
def fn0 {ρ : Type} (name : String) (f : Unit → ρ) [ToPy ρ] (doc : String := "") : IO PyObject :=
  fnRaw name doc fun args kwargs? => do
    if let some kw := kwargs? then
      if !kw.isEmpty then
        throw <| IO.userError s!"TypeError: {name}() takes no keyword arguments"
    if !args.isEmpty then
      throw <| IO.userError s!"TypeError: {name}() takes 0 positional arguments, got {args.size}"
    ToPy.toPy (f ())

/-- Wrap a variadic Lean function accepting `(args : Array PyObject)` and optional
    `kwargs` into a Python callable. -/
def fnKw (name : String)
    (f : Array PyObject → Array (String × PyObject) → IO PyObject)
    (doc : String := "") : IO PyObject :=
  fnRaw name doc fun args kwargs? =>
    f args (kwargs?.getD #[])

end Py

end LeanPy
