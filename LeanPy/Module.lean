import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert
import LeanPy.Callable
import LeanPy.Class
import LeanPy.Buffer
import LeanPy.Enum

namespace LeanPy

namespace RawMod

@[extern "leanpy_module_new"]
opaque moduleNew (name : @& String) (doc : @& String) : IO PyObject

end RawMod

/--
Nanobind-style builder handle for populating a Python module (either dynamically
in Lean-hosted mode or inside a native CPython extension `PyInit_<name>`).
-/
structure PyModule where
  pyObj : PyObject

namespace PyModule

/-- Wrap an existing Python module `PyObject` (e.g. passed into a native extension init). -/
def ofObj (obj : PyObject) : PyModule := ⟨obj⟩

/-- Dynamically create a new Python module object. -/
def create (name : String) (doc : String := "") : IO PyModule := do
  return ⟨← RawMod.moduleNew name doc⟩

/-- Set any attribute on the module (converting via `ToPy`). -/
def setAttr {α : Type} (m : PyModule) (name : String) (val : α) [ToPy α] : IO Unit :=
  m.pyObj.setAttrVal name val

/-- Export any Lean function (pure or `IO`, any arity) on this module. -/
def defFn {α : Type} (m : PyModule) (name : String) (f : α) [PyCallDispatch α]
    (doc : String := "") : IO Unit := do
  let fn ← Py.fn name f doc
  m.pyObj.setAttr name fn

/-- Export a 0-argument pure thunk `Unit → ρ` on this module. -/
def defFn0 {ρ : Type} (m : PyModule) (name : String) (f : Unit → ρ) [ToPy ρ]
    (doc : String := "") : IO Unit := do
  let fn ← Py.fn0 name f doc
  m.pyObj.setAttr name fn

/-- Export a variadic/kwargs Lean function on this module. -/
def defFnKw (m : PyModule) (name : String)
    (f : Array PyObject → Array (String × PyObject) → IO PyObject)
    (doc : String := "") : IO Unit := do
  let fn ← Py.fnKw name f doc
  m.pyObj.setAttr name fn

/-- Export a Lean function with named parameters and optional default values. -/
def defFnNamed {α : Type} (m : PyModule) (name : String) (specs : Array Py.ArgSpec) (f : α)
    [PyCallDispatch α] (doc : String := "") : IO Unit := do
  let fn ← Py.fnNamed name specs f doc
  m.pyObj.setAttr name fn

/-- Export an overloaded Lean function supporting multiple argument signatures. -/
def defOverload (m : PyModule) (name : String) (arms : Array PyRawFn)
    (doc : String := "") : IO Unit := do
  let fn ← Py.overload name arms doc
  m.pyObj.setAttr name fn

/-- Define and attach a custom Python exception subclass on this module. -/
def defException (m : PyModule) (name : String) (base? : Option PyObject := Option.none)
    (doc : String := "") : IO PyObject := do
  let modName ← m.pyObj.getAttrAs String "__name__"
  let exc ← Py.newException s!"{modName}.{name}" base? doc
  m.pyObj.setAttr name exc
  return exc

/-- Define and attach a new Python heap class backed by Lean type `α`. -/
def defClass (m : PyModule) (α : Type) (name : String) (doc : String := "")
    (configure : PyType α → IO Unit) (dynamicAttr : Bool := false) : IO (PyType α) := do
  let ty ← PyType.create α name doc dynamicAttr
  configure ty
  m.pyObj.setAttr name ty.pyObj
  return ty

/-- Define, register into a `PyTypeCell α` (backing `PyClass α`), and attach a Python
    class backed by Lean type `α`. Subsequent functions using `α` automatically marshal
    via O(1) pointer boxing/unboxing! -/
def defClassCell {α : Type} (m : PyModule) (cell : PyTypeCell α) (name : String) (doc : String := "")
    (configure : PyType α → IO Unit) (dynamicAttr : Bool := false) : IO (PyType α) := do
  let ty ← cell.getOrCreate name doc dynamicAttr
  configure ty
  m.pyObj.setAttr name ty.pyObj
  return ty

/-- Define and register a Python `enum.Enum` or `enum.IntEnum` backed by a Lean type `α`. -/
def defEnumCell {α : Type} (m : PyModule) (cell : PyEnumCell α) (name : String)
    (entries : Array (String × Int × α)) (isIntEnum : Bool := false) : IO (PyEnum α) := do
  let e ← PyEnum.create name entries isIntEnum
  cell.set e
  m.pyObj.setAttr name e.pyObj
  return e

/-- Create and attach a nested submodule `m.<name>`. -/
def defSubmodule (m : PyModule) (name : String) (doc : String := "")
    (configure : PyModule → IO Unit) : IO PyModule := do
  let sub ← create name doc
  configure sub
  m.pyObj.setAttr name sub.pyObj
  return sub

/-- Register this dynamically created module into Python's `sys.modules[name]` so
    Python code can `import <name>` even in Lean-hosted mode! -/
def registerInSysModules (m : PyModule) (name : String) : IO Unit := do
  let sys ← Py.import "sys"
  let mods ← sys.getAttr "modules"
  mods.setItemVal name m.pyObj

end PyModule

end LeanPy
