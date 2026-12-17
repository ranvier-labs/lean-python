import LeanPy.Module

namespace LeanPy

/--
Declare a global `PyTypeCell` and `PyClass` instance for a Lean type `T`, enabling
automatic O(1) `ToPy T` and `FromPy T` conversions everywhere!

Usage:
```lean
structure Vec2 where x : Float; y : Float
declare_py_class Vec2 as vec2PyTypeCell
```
Then register it on a module with `m.defClassCell vec2PyTypeCell "Vec2" ...`.
-/
macro "declare_py_class" ty:ident "as" cellName:ident : command => do
  let tyNameStr := Lean.Syntax.mkStrLit ty.getId.toString
  `(
    initialize $cellName : LeanPy.PyTypeCell $ty ← LeanPy.PyTypeCell.mkNew $ty
    instance : LeanPy.PyClass $ty where
      pyType := ($cellName).get $tyNameStr
  )

/-- Declare a global `PyEnumCell` and `PyEnumClass` instance for a Lean enum type `E`. -/
macro "declare_py_enum" ty:ident "as" cellName:ident : command => do
  let tyNameStr := Lean.Syntax.mkStrLit ty.getId.toString
  `(
    initialize $cellName : LeanPy.PyEnumCell $ty ← LeanPy.PyEnumCell.mkNew $ty
    instance : LeanPy.PyEnumClass $ty where
      pyEnum := ($cellName).get $tyNameStr
  )

/-- Build a Python `list` from heterogeneous Lean values (each converted via `ToPy`). -/
syntax "py_list![" term,* "]" : term
macro_rules
  | `(py_list![ $[$elems],* ]) =>
    `(do
        let mut arr : Array LeanPy.PyObject := #[]
        $[arr := arr.push (← LeanPy.Py.to $elems)]*
        LeanPy.Py.list arr)

/-- Build a Python `tuple` from heterogeneous Lean values (each converted via `ToPy`). -/
syntax "py_tuple![" term,* "]" : term
macro_rules
  | `(py_tuple![ $[$elems],* ]) =>
    `(do
        let mut arr : Array LeanPy.PyObject := #[]
        $[arr := arr.push (← LeanPy.Py.to $elems)]*
        LeanPy.Py.tuple arr)

/-- Build a Python `dict` from `k => v` entries (converting keys & values via `ToPy`). -/
syntax "py_dict!{" (term " => " term),* "}" : term
macro_rules
  | `(py_dict!{ $[ $ks => $vs ],* }) =>
    `(do
        let d ← LeanPy.Py.dict
        $[d.setItemVal $ks $vs]*
        pure d)

/--
Declare a native Python extension module entry point (`@[export leanpy_init_<name>]`).

Usage:
```lean
py_module leanpy_demo (m) do
  m.defFn "add" (fun (a b : Int) => a + b)
```
Pair with `LEANPY_MODULE_INIT(leanpy_demo, "...", initialize_MyMod, leanpy_init_leanpy_demo)`
or build directly with `scripts/build_ext.py`!
-/
macro "py_module" modName:ident "(" mVar:ident ")" "do" body:doSeq : command => do
  let exportSym := Lean.mkIdent (Lean.Name.mkSimple s!"leanpy_init_{modName.getId.toString}")
  let fnName := Lean.mkIdent (Lean.Name.mkSimple s!"leanpyInit_{modName.getId.toString}")
  `(
    @[export $exportSym]
    def $fnName (rawMod : LeanPy.PyObject) : IO Unit :=
      let $mVar : LeanPy.PyModule := LeanPy.PyModule.ofObj rawMod
      do $body
  )

end LeanPy
