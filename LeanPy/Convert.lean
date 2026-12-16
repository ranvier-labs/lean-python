import Std.Data.HashMap
import LeanPy.Core
import LeanPy.Protocol

namespace LeanPy

/-- Convert a Lean value into a Python `PyObject`. -/
class ToPy (α : Type) where
  toPy : α → IO PyObject

/-- Convert a Python `PyObject` into a Lean value. -/
class FromPy (α : Type) where
  fromPy : PyObject → IO α

/-- Convenience helper: convert any Lean value with `[ToPy α]` into a `PyObject`. -/
def Py.to {α : Type} [ToPy α] (x : α) : IO PyObject := ToPy.toPy x

/-- Convenience helper: convert a `PyObject` into a Lean type `α` with `[FromPy α]`. -/
def PyObject.as (α : Type) [FromPy α] (o : PyObject) : IO α := FromPy.fromPy o

/-! ### Identity instance (zero-copy 1:1!) -/

instance : ToPy PyObject where
  toPy := pure

instance : FromPy PyObject where
  fromPy := pure

/-! ### Primitive & Scalar Instances -/

instance : ToPy Unit where
  toPy _ := Py.none

instance : FromPy Unit where
  fromPy o := do
    if ← o.isNone then pure ()
    else throw <| IO.userError s!"TypeError: expected None, got {← o.repr}"

instance : ToPy Bool where
  toPy := Py.fromBool

instance : FromPy Bool where
  fromPy := PyObject.toBool

instance : ToPy Int where
  toPy := Py.fromInt

instance : FromPy Int where
  fromPy := PyObject.toInt

instance : ToPy Nat where
  toPy := Py.fromNat

instance : FromPy Nat where
  fromPy := PyObject.toNat

instance : ToPy Int64 where
  toPy := Py.fromInt64

instance : FromPy Int64 where
  fromPy := PyObject.toInt64

instance : ToPy UInt64 where
  toPy := Py.fromUInt64

instance : FromPy UInt64 where
  fromPy := PyObject.toUInt64

instance : ToPy Int32 where
  toPy n := Py.fromInt64 n.toInt64

instance : FromPy Int32 where
  fromPy o := do
    let v ← o.toInt64
    if v < -2147483648 || v > 2147483647 then
      throw <| IO.userError s!"OverflowError: {v} out of Int32 range"
    return v.toInt32

instance : ToPy UInt32 where
  toPy n := Py.fromUInt64 n.toUInt64

instance : FromPy UInt32 where
  fromPy o := do
    let v ← o.toUInt64
    if v > 4294967295 then
      throw <| IO.userError s!"OverflowError: {v} out of UInt32 range"
    return v.toUInt32

instance : ToPy UInt8 where
  toPy n := Py.fromUInt64 n.toUInt64

instance : FromPy UInt8 where
  fromPy o := do
    let v ← o.toUInt64
    if v > 255 then
      throw <| IO.userError s!"OverflowError: {v} out of UInt8 range"
    return v.toUInt8

instance : ToPy USize where
  toPy n := Py.fromUInt64 n.toUInt64

instance : FromPy USize where
  fromPy o := do
    let v ← o.toUInt64
    return v.toUSize

instance : ToPy Float where
  toPy := Py.fromFloat

instance : FromPy Float where
  fromPy := PyObject.toFloat

instance : ToPy String where
  toPy := Py.fromString

instance : FromPy String where
  fromPy := PyObject.toString

instance : ToPy ByteArray where
  toPy := Py.fromBytes

instance : FromPy ByteArray where
  fromPy := PyObject.toBytes

/-! ### Container Instances -/

instance {α : Type} [ToPy α] : ToPy (Option α) where
  toPy
    | none => Py.none
    | some x => ToPy.toPy x

instance {α : Type} [FromPy α] : FromPy (Option α) where
  fromPy o := do
    if ← o.isNone then return none
    else return some (← FromPy.fromPy o)

instance {α β : Type} [ToPy α] [ToPy β] : ToPy (α × β) where
  toPy p := do
    let a ← ToPy.toPy p.1
    let b ← ToPy.toPy p.2
    Py.tuple #[a, b]

instance {α β : Type} [FromPy α] [FromPy β] : FromPy (α × β) where
  fromPy o := do
    let arr ← o.toArray
    if h : arr.size = 2 then
      return (← FromPy.fromPy arr[0], ← FromPy.fromPy arr[1])
    else
      throw <| IO.userError s!"ValueError: expected 2-element sequence, got length {arr.size}"

instance {α : Type} [ToPy α] : ToPy (Array α) where
  toPy xs := do
    let mut pyItems := Array.mkEmpty xs.size
    for x in xs do
      pyItems := pyItems.push (← ToPy.toPy x)
    Py.list pyItems

instance {α : Type} [FromPy α] : FromPy (Array α) where
  fromPy o := do
    let arr ← o.toArray
    let mut res := Array.mkEmpty arr.size
    for item in arr do
      res := res.push (← FromPy.fromPy item)
    return res

instance {α : Type} [ToPy α] : ToPy (List α) where
  toPy xs := ToPy.toPy xs.toArray

instance {α : Type} [FromPy α] : FromPy (List α) where
  fromPy o := do
    let arr : Array α ← FromPy.fromPy o
    return arr.toList

instance {κ ν : Type} [BEq κ] [Hashable κ] [ToPy κ] [ToPy ν] : ToPy (Std.HashMap κ ν) where
  toPy m := do
    let d ← Py.dict
    for (k, v) in m.toList do
      let pk ← ToPy.toPy k
      let pv ← ToPy.toPy v
      d.setItem pk pv
    return d

instance {κ ν : Type} [BEq κ] [Hashable κ] [FromPy κ] [FromPy ν] : FromPy (Std.HashMap κ ν) where
  fromPy o := do
    let items ← Py.dictItems o
    let mut m : Std.HashMap κ ν := {}
    for (pk, pv) in items do
      let k ← FromPy.fromPy pk
      let v ← FromPy.fromPy pv
      m := m.insert k v
    return m

/-! ### Ergonomic Typed Helpers on PyObject -/

namespace PyObject

def getAttrAs (α : Type) [FromPy α] (obj : PyObject) (name : String) : IO α := do
  let v ← obj.getAttr name
  FromPy.fromPy v

def setAttrVal {α : Type} [ToPy α] (obj : PyObject) (name : String) (val : α) : IO Unit := do
  let pv ← ToPy.toPy val
  obj.setAttr name pv

def getItemAs (α : Type) {κ : Type} [FromPy α] [ToPy κ] (obj : PyObject) (key : κ) : IO α := do
  let pk ← ToPy.toPy key
  let v ← obj.getItem pk
  FromPy.fromPy v

def setItemVal {κ ν : Type} [ToPy κ] [ToPy ν] (obj : PyObject) (key : κ) (val : ν) : IO Unit := do
  let pk ← ToPy.toPy key
  let pv ← ToPy.toPy val
  obj.setItem pk pv

end PyObject

end LeanPy
