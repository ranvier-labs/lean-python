import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert

namespace LeanPy

/--
A handle to a Python `enum.Enum` / `enum.IntEnum` class mapped 1:1 to a Lean
finite inductive type `α`.
-/
structure PyEnum (α : Type) where
  pyObj : PyObject
  entries : Array (String × Int × α)
  isIntEnum : Bool := false

/-- Mutable cell caching a registered `PyEnum α` (backing `ToPy α` / `FromPy α`). -/
structure PyEnumCell (α : Type) where
  ref : IO.Ref (Option (PyEnum α))

instance {α : Type} : Nonempty (PyEnumCell α) :=
  ⟨⟨Classical.choice inferInstance⟩⟩

class PyEnumClass (α : Type) where
  pyEnum : IO (PyEnum α)

namespace PyEnumCell

def mkNew (α : Type) : IO (PyEnumCell α) := do
  return ⟨← IO.mkRef none⟩

def get {α : Type} (cell : PyEnumCell α) (name : String := "<unregistered>") : IO (PyEnum α) := do
  match ← cell.ref.get with
  | some e => return e
  | none => throw <| IO.userError s!"RuntimeError: PyEnum '{name}' has not been registered yet"

def set {α : Type} (cell : PyEnumCell α) (e : PyEnum α) : IO Unit :=
  cell.ref.set (some e)

end PyEnumCell

namespace PyEnum

/-- Create a real Python `enum.Enum` or `enum.IntEnum` class backed by `entries`. -/
def create {α : Type} (name : String) (entries : Array (String × Int × α))
    (isIntEnum : Bool := false) : IO (PyEnum α) := do
  let enumMod ← Py.import "enum"
  let baseCls ← enumMod.getAttr (if isIntEnum then "IntEnum" else "Enum")
  let members ← Py.dict
  for (memberName, intVal, _) in entries do
    members.setItemVal memberName intVal
  let pyCls ← baseCls.call #[← Py.to name, members]
  return { pyObj := pyCls, entries, isIntEnum }

/-- Convert a Lean enum value `v : α` to its Python `Enum` member. -/
def toPy {α : Type} [BEq α] (e : PyEnum α) (v : α) : IO PyObject := do
  for (memberName, _, cand) in e.entries do
    if cand == v then
      return ← e.pyObj.getAttr memberName
  throw <| IO.userError "ValueError: unknown Lean enum variant"

/-- Convert a Python `Enum` (or `int` when `isIntEnum`) back to `α`. -/
def fromPy {α : Type} (e : PyEnum α) (obj : PyObject) : IO α := do
  if ← obj.isInstance e.pyObj then
    let val ← (← obj.getAttr "value").as Int
    for (_, intVal, cand) in e.entries do
      if intVal == val then
        return cand
    throw <| IO.userError s!"ValueError: unknown enum value {val}"
  else if e.isIntEnum then
    let val ← obj.as Int
    for (_, intVal, cand) in e.entries do
      if intVal == val then
        return cand
    throw <| IO.userError s!"ValueError: {val} is not a valid IntEnum value"
  else
    throw <| IO.userError s!"TypeError: expected {← e.pyObj.getAttrAs String "__name__"} enum member, got {← obj.repr}"

end PyEnum

instance (priority := low) {α : Type} [PyEnumClass α] [BEq α] : ToPy α where
  toPy v := do (← PyEnumClass.pyEnum (α := α)).toPy v

instance (priority := low) {α : Type} [PyEnumClass α] : FromPy α where
  fromPy o := do (← PyEnumClass.pyEnum (α := α)).fromPy o

end LeanPy
