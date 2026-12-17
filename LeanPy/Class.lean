import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert
import LeanPy.Callable

namespace LeanPy

namespace RawObj

@[extern "leanpy_type_new"]
opaque typeNew (name : @& String) (doc : @& String) : IO PyObject

@[extern "leanpy_type_new_ex"]
opaque typeNewEx (name : @& String) (doc : @& String) (dynamicAttr : Bool) : IO PyObject

@[extern "leanpy_obj_box"]
opaque box {α : Type} (pyType : @& PyObject) (val : α) : IO PyObject

@[extern "leanpy_obj_set_raw"]
opaque setRaw {α : Type} (inst : @& PyObject) (val : α) : IO Unit

@[extern "leanpy_obj_unbox"]
opaque unbox (α : Type) (pyType : @& PyObject) (inst : @& PyObject) : IO α

end RawObj

/--
A strongly-typed handle to a dynamically created CPython heap class inheriting
from `leanpy.LeanObj`. Every Python instance of this class is a compact 24-byte
CPython object holding an owned, MT-marked `lean_object*` of type `α`.
-/
structure PyType (α : Type) where
  pyObj : PyObject

/--
Typeclass associating a Lean type `α` with its Python heap class `PyType α`.
Provides automatic `ToPy α` and `FromPy α` instances via O(1) pointer boxing/unboxing.
-/
class PyClass (α : Type) where
  pyType : IO (PyType α)

/-- Mutable cell used to cache a `PyType α` once created (e.g. via `initialize`). -/
structure PyTypeCell (α : Type) where
  ref : IO.Ref (Option (PyType α))

instance {α : Type} : Nonempty (PyTypeCell α) :=
  ⟨⟨Classical.choice inferInstance⟩⟩

namespace PyTypeCell

def mkNew (α : Type) : IO (PyTypeCell α) := do
  return ⟨← IO.mkRef none⟩

def get {α : Type} (cell : PyTypeCell α) (typeName : String := "<unregistered>") : IO (PyType α) := do
  match ← cell.ref.get with
  | some ty => return ty
  | none => throw <| IO.userError s!"RuntimeError: PyClass '{typeName}' has not been registered yet"

def getOrCreate {α : Type} (cell : PyTypeCell α) (name : String) (doc : String := "")
    (dynamicAttr : Bool := false) : IO (PyType α) := do
  match ← cell.ref.get with
  | some ty => return ty
  | none =>
    let pyObj ← RawObj.typeNewEx name doc dynamicAttr
    let ty : PyType α := ⟨pyObj⟩
    cell.ref.set (some ty)
    return ty

def set {α : Type} (cell : PyTypeCell α) (ty : PyType α) : IO Unit :=
  cell.ref.set (some ty)

end PyTypeCell

instance (priority := low) {α : Type} [PyClass α] : ToPy α where
  toPy val := do
    let ty ← PyClass.pyType (α := α)
    RawObj.box ty.pyObj val

instance (priority := low) {α : Type} [PyClass α] : FromPy α where
  fromPy obj := do
    let ty ← PyClass.pyType (α := α)
    RawObj.unbox α ty.pyObj obj

/-- Recursive dispatcher for `__init__(self, ...)` constructors returning `cls` or `IO cls`. -/
class PyInitDispatch (cls : Type) (fn : Type) where
  arity : Nat
  dispatchInit : fn → Array PyObject → Nat → IO cls

instance (priority := low) {cls : Type} : PyInitDispatch cls cls where
  arity := 0
  dispatchInit v args idx := do
    if args.size != idx then
      throw <| IO.userError s!"TypeError: __init__() expected {idx - 1} argument(s), got {args.size - 1}"
    return v

instance {cls : Type} : PyInitDispatch cls (IO cls) where
  arity := 0
  dispatchInit act args idx := do
    if args.size != idx then
      throw <| IO.userError s!"TypeError: __init__() expected {idx - 1} argument(s), got {args.size - 1}"
    act

instance (priority := high) {cls α β : Type} [FromPy α] [PyInitDispatch cls β] : PyInitDispatch cls (α → β) where
  arity := 1 + PyInitDispatch.arity (cls := cls) (fn := β)
  dispatchInit f args idx := do
    if h : idx < args.size then
      let a ← FromPy.fromPy args[idx]
      PyInitDispatch.dispatchInit (f a) args (idx + 1)
    else
      let expected := (idx - 1) + 1 + PyInitDispatch.arity (cls := cls) (fn := β)
      throw <| IO.userError s!"TypeError: __init__() expected {expected} argument(s), got {args.size - 1}"

namespace PyType

/-- Create a new CPython heap class inheriting from `leanpy.LeanObj`.
    Set `dynamicAttr := true` (like `nb::dynamic_attr()`) to give instances a per-instance `__dict__`. -/
def create (α : Type) (name : String) (doc : String := "") (dynamicAttr : Bool := false) : IO (PyType α) := do
  let pyObj ← RawObj.typeNewEx name doc dynamicAttr
  return ⟨pyObj⟩

/-- O(1) box a Lean value `val : α` into a 24-byte CPython instance of `ty`. -/
def box {α : Type} (ty : PyType α) (val : α) : IO PyObject :=
  RawObj.box ty.pyObj val

/-- O(1) type-checked unbox of a Python instance of `ty` back to `α`. -/
def unbox {α : Type} (ty : PyType α) (obj : PyObject) : IO α :=
  RawObj.unbox α ty.pyObj obj

/-- Check `isinstance(obj, ty)`. -/
def isInstance {α : Type} (ty : PyType α) (obj : PyObject) : IO Bool :=
  obj.isInstance ty.pyObj

/-- Replace the underlying `lean_object*` stored in a `LeanPyObj` instance. -/
def setRaw {α : Type} (_ty : PyType α) (inst : PyObject) (val : α) : IO Unit :=
  RawObj.setRaw inst val

/-- Bind `__init__(self, ...)` using any Lean constructor (pure or `IO`, any arity). -/
def defInit {α fn : Type} (ty : PyType α) (ctor : fn) [PyInitDispatch α fn] (doc : String := "") : IO Unit := do
  let f ← Py.fnRaw "__init__" doc fun args kwargs? => do
    if let some kw := kwargs? then
      if h : 0 < kw.size then
        throw <| IO.userError s!"TypeError: __init__() got unexpected keyword argument '{kw[0].1}'"
    if h : 0 < args.size then
      let val ← PyInitDispatch.dispatchInit (cls := α) ctor args 1
      RawObj.setRaw args[0] val
      Py.none
    else
      throw <| IO.userError "TypeError: __init__() missing required 'self' argument"
  ty.pyObj.setAttr "__init__" f

/-- Bind an instance method `self.name(...)` with automatic `self : α` unboxing and
    automatic argument/return marshaling via `PyCallDispatch`. -/
def defMethod {α β : Type} (ty : PyType α) (name : String) (f : α → β) [PyCallDispatch β]
    (doc : String := "") : IO Unit := do
  let fn ← Py.fnRaw name doc fun args kwargs? => do
    if let some kw := kwargs? then
      if h : 0 < kw.size then
        throw <| IO.userError s!"TypeError: {name}() got unexpected keyword argument '{kw[0].1}'"
    if h : 0 < args.size then
      let selfVal ← ty.unbox args[0]
      PyCallDispatch.dispatch (f selfVal) args 1
    else
      throw <| IO.userError s!"TypeError: {name}() missing required 'self' argument"
  ty.pyObj.setAttr name fn

/-- Bind a method that updates `self`'s stored Lean value in-place (functional update
    `self → ... → α`, great for Pythonic mutating methods over immutable Lean structs!). -/
def defMutMethod {α fn : Type} (ty : PyType α) (name : String) (f : α → fn) [PyInitDispatch α fn]
    (doc : String := "") : IO Unit := do
  let pyFn ← Py.fnRaw name doc fun args kwargs? => do
    if let some kw := kwargs? then
      if h : 0 < kw.size then
        throw <| IO.userError s!"TypeError: {name}() got unexpected keyword argument '{kw[0].1}'"
    if h : 0 < args.size then
      let selfVal ← ty.unbox args[0]
      let newVal ← PyInitDispatch.dispatchInit (cls := α) (f selfVal) args 1
      RawObj.setRaw args[0] newVal
      Py.none
    else
      throw <| IO.userError s!"TypeError: {name}() missing required 'self' argument"
  ty.pyObj.setAttr name pyFn

/-- Bind a `@staticmethod`. -/
def defStaticMethod {α β : Type} (ty : PyType α) (name : String) (f : β) [PyCallDispatch β]
    (doc : String := "") : IO Unit := do
  let fn ← Py.fn name f doc
  let sm ← Py.staticMethod fn
  ty.pyObj.setAttr name sm

/-- Bind a `@classmethod` receiving `(cls : PyObject)`. -/
def defClassMethod {α β : Type} (ty : PyType α) (name : String) (f : PyObject → β) [PyCallDispatch β]
    (doc : String := "") : IO Unit := do
  let fn ← Py.fn name f doc
  let cm ← Py.classMethod fn
  ty.pyObj.setAttr name cm

/-- Bind a read-only `@property` getter. -/
def defProperty {α β : Type} (ty : PyType α) (name : String) (getter : α → β) [ToPy β]
    (doc : String := "") : IO Unit := do
  let fget ← Py.fnRaw name doc fun args _ => do
    if h : args.size = 1 then
      let selfVal ← ty.unbox args[0]
      ToPy.toPy (getter selfVal)
    else
      throw <| IO.userError s!"TypeError: property getter '{name}' expected 1 arg"
  let prop ← Py.property fget none doc
  ty.pyObj.setAttr name prop

/-- Bind a read-only `@property` whose getter runs in `IO`. -/
def defPropertyIO {α β : Type} (ty : PyType α) (name : String) (getter : α → IO β) [ToPy β]
    (doc : String := "") : IO Unit := do
  let fget ← Py.fnRaw name doc fun args _ => do
    if h : args.size = 1 then
      let selfVal ← ty.unbox args[0]
      ToPy.toPy (← getter selfVal)
    else
      throw <| IO.userError s!"TypeError: property getter '{name}' expected 1 arg"
  let prop ← Py.property fget none doc
  ty.pyObj.setAttr name prop

/-- Bind a read-write `@property` where `setter` returns the updated `α` value
    stored back into the Python instance! -/
def defPropertyRW {α β : Type} (ty : PyType α) (name : String)
    (getter : α → β) (setter : α → β → α) [ToPy β] [FromPy β] (doc : String := "") : IO Unit := do
  let fget ← Py.fnRaw name doc fun args _ => do
    if h : args.size = 1 then
      let selfVal ← ty.unbox args[0]
      ToPy.toPy (getter selfVal)
    else
      throw <| IO.userError s!"TypeError: property getter '{name}' expected 1 arg"
  let fset ← Py.fnRaw s!"set_{name}" doc fun args _ => do
    if h : args.size = 2 then
      let selfVal ← ty.unbox args[0]
      let newVal ← FromPy.fromPy args[1]
      RawObj.setRaw args[0] (setter selfVal newVal)
      Py.none
    else
      throw <| IO.userError s!"TypeError: property setter '{name}' expected 2 args"
  let prop ← Py.property fget (some fset) doc
  ty.pyObj.setAttr name prop

/-! ### Standard Python Dunder Shortcuts -/

def defRepr {α : Type} (ty : PyType α) (f : α → String) : IO Unit :=
  ty.defMethod "__repr__" f

def defStr {α : Type} (ty : PyType α) (f : α → String) : IO Unit :=
  ty.defMethod "__str__" f

/-- Bind `__init__(self, ...)` with named parameters and optional defaults. -/
def defInitNamed {α fn : Type} (ty : PyType α) (specs : Array Py.ArgSpec) (ctor : fn)
    [PyInitDispatch α fn] (doc : String := "") : IO Unit := do
  let f ← Py.fnRaw "__init__" doc fun args kwargs? => do
    if h : 0 < args.size then
      let selfObj := args[0]
      let rest := args.extract 1 args.size
      let resolved ← Py.resolveNamedArgs "__init__" specs rest kwargs?
      let full := #[selfObj] ++ resolved
      let val ← PyInitDispatch.dispatchInit (cls := α) ctor full 1
      RawObj.setRaw selfObj val
      Py.none
    else
      throw <| IO.userError "TypeError: __init__() missing required 'self' argument"
  ty.pyObj.setAttr "__init__" f

/-- Build an `__init__` overload arm for `defInitOverload`. -/
def initCase {α fn : Type} (_ty : PyType α) (ctor : fn) [PyInitDispatch α fn] : PyRawFn :=
  fun args kwargs? => do
    if let some kw := kwargs? then
      if h : 0 < kw.size then
        throw <| IO.userError s!"TypeError: __init__() got unexpected keyword argument '{kw[0].1}'"
    if h : 0 < args.size then
      let val ← PyInitDispatch.dispatchInit (cls := α) ctor args 1
      RawObj.setRaw args[0] val
      Py.none
    else
      throw <| IO.userError "TypeError: __init__() missing required 'self' argument"

/-- Bind an overloaded `__init__` supporting multiple constructor signatures. -/
def defInitOverload {α : Type} (ty : PyType α) (arms : Array PyRawFn) (doc : String := "") : IO Unit := do
  let f ← Py.overload "__init__" arms doc
  ty.pyObj.setAttr "__init__" f

/-- Bind an instance method with named parameters and optional defaults. -/
def defMethodNamed {α β : Type} (ty : PyType α) (name : String) (specs : Array Py.ArgSpec)
    (f : α → β) [PyCallDispatch β] (doc : String := "") : IO Unit := do
  let fn ← Py.fnRaw name doc fun args kwargs? => do
    if h : 0 < args.size then
      let selfVal ← ty.unbox args[0]
      let rest := args.extract 1 args.size
      let resolved ← Py.resolveNamedArgs name specs rest kwargs?
      PyCallDispatch.dispatch (f selfVal) resolved 0
    else
      throw <| IO.userError s!"TypeError: {name}() missing required 'self' argument"
  ty.pyObj.setAttr name fn

/-- Bind `__eq__`, returning `NotImplemented` cleanly if `other` is not an instance of `ty`. -/
def defEqFn {α : Type} (ty : PyType α) (eq : α → α → Bool) : IO Unit := do
  let fn ← Py.fnRaw "__eq__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      if ← ty.isInstance args[1] then
        let b ← ty.unbox args[1]
        Py.fromBool (eq a b)
      else
        Py.notImplemented
    else
      throw <| IO.userError "TypeError: __eq__() expected 2 arguments"
  ty.pyObj.setAttr "__eq__" fn

def defEq {α : Type} [BEq α] (ty : PyType α) : IO Unit :=
  ty.defEqFn (· == ·)

def defLt {α : Type} (ty : PyType α) (lt : α → α → Bool) : IO Unit := do
  let fn ← Py.fnRaw "__lt__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      if ← ty.isInstance args[1] then
        Py.fromBool (lt a (← ty.unbox args[1]))
      else
        Py.notImplemented
    else
      throw <| IO.userError "TypeError: __lt__() expected 2 arguments"
  ty.pyObj.setAttr "__lt__" fn

def defLe {α : Type} (ty : PyType α) (le : α → α → Bool) : IO Unit := do
  let fn ← Py.fnRaw "__le__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      if ← ty.isInstance args[1] then
        Py.fromBool (le a (← ty.unbox args[1]))
      else
        Py.notImplemented
    else
      throw <| IO.userError "TypeError: __le__() expected 2 arguments"
  ty.pyObj.setAttr "__le__" fn

def defBool {α : Type} (ty : PyType α) (f : α → Bool) : IO Unit :=
  ty.defMethod "__bool__" f

def defSetItem {α κ ν : Type} (ty : PyType α) (f : α → κ → ν → IO α)
    [FromPy κ] [FromPy ν] : IO Unit := do
  let fn ← Py.fnRaw "__setitem__" "" fun args _ => do
    if h : args.size = 3 then
      let selfVal ← ty.unbox args[0]
      let k ← FromPy.fromPy args[1]
      let v ← FromPy.fromPy args[2]
      let newVal ← f selfVal k v
      RawObj.setRaw args[0] newVal
      Py.none
    else
      throw <| IO.userError "TypeError: __setitem__() expected 3 arguments"
  ty.pyObj.setAttr "__setitem__" fn

def defContains {α κ : Type} (ty : PyType α) (f : α → κ → Bool) [FromPy κ] : IO Unit :=
  ty.defMethod "__contains__" f

def defIter {α : Type} (ty : PyType α) (f : α → IO PyObject) : IO Unit :=
  ty.defMethod "__iter__" f

def defAbs {α β : Type} (ty : PyType α) (f : α → β) [ToPy β] : IO Unit :=
  ty.defMethod "__abs__" f

def defHash {α : Type} (ty : PyType α) (f : α → Int64) : IO Unit :=
  ty.defMethod "__hash__" f

def defLen {α : Type} (ty : PyType α) (f : α → Nat) : IO Unit :=
  ty.defMethod "__len__" f

def defGetItem {α κ ν : Type} [FromPy κ] [ToPy ν] (ty : PyType α) (f : α → κ → IO ν) : IO Unit :=
  ty.defMethod "__getitem__" f

def defCall {α β : Type} [PyCallDispatch β] (ty : PyType α) (f : α → β) : IO Unit :=
  ty.defMethod "__call__" f

def defAdd {α : Type} (ty : PyType α) (f : α → α → α) : IO Unit := do
  let fn ← Py.fnRaw "__add__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      let b ← ty.unbox args[1]
      ty.box (f a b)
    else
      throw <| IO.userError "TypeError: __add__() expected 2 arguments"
  ty.pyObj.setAttr "__add__" fn

def defSub {α : Type} (ty : PyType α) (f : α → α → α) : IO Unit := do
  let fn ← Py.fnRaw "__sub__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      let b ← ty.unbox args[1]
      ty.box (f a b)
    else
      throw <| IO.userError "TypeError: __sub__() expected 2 arguments"
  ty.pyObj.setAttr "__sub__" fn

def defMul {α : Type} (ty : PyType α) (f : α → α → α) : IO Unit := do
  let fn ← Py.fnRaw "__mul__" "" fun args _ => do
    if h : args.size = 2 then
      let a ← ty.unbox args[0]
      let b ← ty.unbox args[1]
      ty.box (f a b)
    else
      throw <| IO.userError "TypeError: __mul__() expected 2 arguments"
  ty.pyObj.setAttr "__mul__" fn

def defNeg {α : Type} (ty : PyType α) (f : α → α) : IO Unit := do
  let fn ← Py.fnRaw "__neg__" "" fun args _ => do
    if h : args.size = 1 then
      let a ← ty.unbox args[0]
      ty.box (f a)
    else
      throw <| IO.userError "TypeError: __neg__() expected 1 argument"
  ty.pyObj.setAttr "__neg__" fn

end PyType

namespace Py

/-- Box an arbitrary Lean value into a generic `leanpy.LeanObj` Python handle. -/
def boxRaw {α : Type} (val : α) : IO PyObject := do
  let base ← baseObjType
  RawObj.box base val

end Py

end LeanPy
