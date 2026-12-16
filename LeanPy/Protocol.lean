import LeanPy.Core

namespace LeanPy

namespace Py

/-! ### Containers & Imports -/

@[extern "leanpy_tuple_new"]
opaque tuple (items : @& Array PyObject) : IO PyObject

@[extern "leanpy_list_new"]
opaque list (items : @& Array PyObject) : IO PyObject

@[extern "leanpy_dict_new"]
opaque dict : IO PyObject

@[extern "leanpy_dict_items"]
opaque dictItems (d : @& PyObject) : IO (Array (PyObject × PyObject))

@[extern "leanpy_slice_new"]
opaque slice (start : @& PyObject) (stop : @& PyObject) (step : @& PyObject) : IO PyObject

/-- Import a Python module by dotted name (e.g. `Py.import "math"` or `Py.import "os.path"`). -/
@[extern "leanpy_import"]
opaque «import» (modName : @& String) : IO PyObject

/-- Return the Python `__builtins__` dictionary. -/
@[extern "leanpy_builtins"]
opaque builtins : IO PyObject

@[extern "leanpy_eval"]
opaque evalIn (expr : @& String) (globals : @& PyObject) (locals : @& PyObject) : IO PyObject

@[extern "leanpy_exec"]
opaque execIn (stmt : @& String) (globals : @& PyObject) (locals : @& PyObject) : IO Unit

/-- Evaluate a Python expression in a fresh globals dict (or supplied globals). -/
def eval (expr : String) (globals? : Option PyObject := Option.none) : IO PyObject := do
  let g ← match globals? with
    | .some g => pure g
    | .none => dict
  evalIn expr g g

/-- Execute Python statements in a globals dict (returning the globals dict). -/
def exec (stmt : String) (globals? : Option PyObject := Option.none) : IO PyObject := do
  let g ← match globals? with
    | .some g => pure g
    | .none => dict
  execIn stmt g g
  return g

end Py

namespace PyObject

/-! ### Attribute Access -/

@[extern "leanpy_getattr"]
opaque getAttr (obj : @& PyObject) (name : @& String) : IO PyObject

@[extern "leanpy_setattr"]
opaque setAttr (obj : @& PyObject) (name : @& String) (val : @& PyObject) : IO Unit

@[extern "leanpy_delattr"]
opaque delAttr (obj : @& PyObject) (name : @& String) : IO Unit

@[extern "leanpy_hasattr"]
opaque hasAttr (obj : @& PyObject) (name : @& String) : IO Bool

/-! ### PEP 590 Vectorcall Invocation -/

@[extern "leanpy_call"]
opaque call (callable : @& PyObject) (args : @& Array PyObject := #[]) : IO PyObject

@[extern "leanpy_call_kw"]
opaque callKw (callable : @& PyObject) (args : @& Array PyObject := #[])
    (kwargs : @& Array (String × PyObject) := #[]) : IO PyObject

def call0 (callable : PyObject) : IO PyObject :=
  callable.call #[]

def call1 (callable : PyObject) (a1 : PyObject) : IO PyObject :=
  callable.call #[a1]

def call2 (callable : PyObject) (a1 a2 : PyObject) : IO PyObject :=
  callable.call #[a1, a2]

def call3 (callable : PyObject) (a1 a2 a3 : PyObject) : IO PyObject :=
  callable.call #[a1, a2, a3]

def callMethod (obj : PyObject) (name : String) (args : Array PyObject := #[]) : IO PyObject := do
  let m ← obj.getAttr name
  m.call args

def callMethodKw (obj : PyObject) (name : String) (args : Array PyObject := #[])
    (kwargs : Array (String × PyObject) := #[]) : IO PyObject := do
  let m ← obj.getAttr name
  m.callKw args kwargs

/-! ### Subscript / Mapping / Sequence Protocol -/

@[extern "leanpy_getitem"]
opaque getItem (obj : @& PyObject) (key : @& PyObject) : IO PyObject

@[extern "leanpy_setitem"]
opaque setItem (obj : @& PyObject) (key : @& PyObject) (val : @& PyObject) : IO Unit

@[extern "leanpy_delitem"]
opaque delItem (obj : @& PyObject) (key : @& PyObject) : IO Unit

@[extern "leanpy_len"]
opaque len (obj : @& PyObject) : IO Nat

@[extern "leanpy_contains"]
opaque contains (obj : @& PyObject) (item : @& PyObject) : IO Bool

@[extern "leanpy_seq_to_array"]
opaque toArray (obj : @& PyObject) : IO (Array PyObject)

/-! ### Display & Introspection -/

@[extern "leanpy_repr"]
opaque repr (obj : @& PyObject) : IO String

@[extern "leanpy_str"]
opaque str (obj : @& PyObject) : IO String

@[extern "leanpy_type_of"]
opaque typeOf (obj : @& PyObject) : IO PyObject

@[extern "leanpy_isinstance"]
opaque isInstance (obj : @& PyObject) (cls : @& PyObject) : IO Bool

@[extern "leanpy_hash"]
opaque hash (obj : @& PyObject) : IO Int64

@[extern "leanpy_dir"]
opaque dir (obj : @& PyObject) : IO PyObject

/-! ### Rich Comparisons -/

@[extern "leanpy_richcompare_bool"]
private opaque richCompareBool (a : @& PyObject) (b : @& PyObject) (op : UInt8) : IO Bool

def pyLt (a b : PyObject) : IO Bool := richCompareBool a b 0
def pyLe (a b : PyObject) : IO Bool := richCompareBool a b 1
def pyEq (a b : PyObject) : IO Bool := richCompareBool a b 2
def pyNe (a b : PyObject) : IO Bool := richCompareBool a b 3
def pyGt (a b : PyObject) : IO Bool := richCompareBool a b 4
def pyGe (a b : PyObject) : IO Bool := richCompareBool a b 5

/-! ### Numeric Protocol -/

@[extern "leanpy_binop"]
private opaque binOp (a : @& PyObject) (b : @& PyObject) (op : UInt8) : IO PyObject

@[extern "leanpy_unop"]
private opaque unOp (a : @& PyObject) (op : UInt8) : IO PyObject

def add (a b : PyObject) : IO PyObject := binOp a b 0
def sub (a b : PyObject) : IO PyObject := binOp a b 1
def mul (a b : PyObject) : IO PyObject := binOp a b 2
def trueDiv (a b : PyObject) : IO PyObject := binOp a b 3
def floorDiv (a b : PyObject) : IO PyObject := binOp a b 4
def mod (a b : PyObject) : IO PyObject := binOp a b 5
def matMul (a b : PyObject) : IO PyObject := binOp a b 6
def pow (a b : PyObject) : IO PyObject := binOp a b 7
def bitAnd (a b : PyObject) : IO PyObject := binOp a b 8
def bitOr (a b : PyObject) : IO PyObject := binOp a b 9
def bitXor (a b : PyObject) : IO PyObject := binOp a b 10

def neg (a : PyObject) : IO PyObject := unOp a 0
def pos (a : PyObject) : IO PyObject := unOp a 1
def abs (a : PyObject) : IO PyObject := unOp a 2
def invert (a : PyObject) : IO PyObject := unOp a 3

/-! ### Iteration Protocol -/

@[extern "leanpy_iter"]
opaque iter (obj : @& PyObject) : IO PyObject

@[extern "leanpy_iter_next"]
opaque next (iterator : @& PyObject) : IO (Option PyObject)

/-- Support `for x in pyObj do ...` directly over any Python iterable in `IO`! -/
instance : ForIn IO PyObject PyObject where
  forIn obj init f := do
    let it ← obj.iter
    let mut acc := init
    while true do
      match ← it.next with
      | none => break
      | some item =>
        match ← f item acc with
        | .done a => return a
        | .yield a => acc := a
    return acc

/-! ### Context Manager Protocol (`with` statement) -/

/-- Execute `body` inside a Python context manager (`__enter__` / `__exit__`),
    guaranteeing `__exit__` runs even if `body` throws an `IO.Error`. -/
def withContext {α : Type} (ctx : PyObject) (body : PyObject → IO α) : IO α := do
  let val ← ctx.callMethod "__enter__"
  try
    let res ← body val
    let pyNone ← Py.none
    let _ ← ctx.callMethod "__exit__" #[pyNone, pyNone, pyNone]
    return res
  catch e =>
    let pyNone ← Py.none
    try
      let _ ← ctx.callMethod "__exit__" #[pyNone, pyNone, pyNone]
    catch _ => pure ()
    throw e

end PyObject

end LeanPy
