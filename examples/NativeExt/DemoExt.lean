import LeanPy

open LeanPy

namespace DemoExt

structure Vec2 where
  x : Float
  y : Float
  deriving BEq, Repr

declare_py_class Vec2 as vec2Cell

def Vec2.dot (a b : Vec2) : Float := a.x * b.x + a.y * b.y
def Vec2.norm (a : Vec2) : Float := Float.sqrt (a.dot a)
def Vec2.scale (a : Vec2) (s : Float) : Vec2 := ⟨a.x * s, a.y * s⟩

def fib (n : Nat) : Nat :=
  let rec go : Nat → Nat → Nat → Nat
    | 0, a, _ => a
    | k + 1, a, b => go k b (a + b)
  go n 0 1

def centroid (vecs : Array Vec2) : IO Vec2 := do
  if vecs.isEmpty then
    throw <| IO.userError "ValueError: centroid requires a non-empty sequence"
  let mut sx := 0.0
  let mut sy := 0.0
  for v in vecs do
    sx := sx + v.x
    sy := sy + v.y
  let n := vecs.size.toFloat
  return ⟨sx / n, sy / n⟩

def makeFloatRange (n : Nat) : FloatArray := Id.run do
  let mut fa := FloatArray.emptyWithCapacity n
  for i in [:n] do
    fa := fa.push i.toFloat
  return fa

def sumFloats (fa : FloatArray) : Float :=
  fa.data.foldl (· + ·) 0.0

def makeByteSeq (n : Nat) : ByteArray := Id.run do
  let mut ba := ByteArray.emptyWithCapacity n
  for i in [:n] do
    ba := ba.push (i % 256).toUInt8
  return ba

py_module leanpy_demo (m) do
  -- Basic functions & arbitrary-precision integers
  m.defFn "add" (fun (a b : Int) => a + b) "Add two arbitrary-precision integers."
  m.defFn "fib" fib "Compute the n-th Fibonacci number (arbitrary precision Nat)."
  m.defFn "big_pow" (fun (base exp : Nat) => base ^ exp) "Arbitrary precision Nat power."
  m.defFn "greet" (fun (name : String) => s!"Hello from Lean 4, {name}!")
  m.defFn0 "answer" (fun () => (42 : Int)) "Return 42."

  -- Variadic / kwargs function
  m.defFnKw "format_call" (fun args kwargs => do
    let mut parts : Array String := #[]
    for a in args do
      parts := parts.push (← a.str)
    for (k, v) in kwargs do
      parts := parts.push s!"{k}={← v.str}"
    Py.to (String.intercalate ", " parts.toList)
  ) "Format positional and keyword arguments."

  -- 1:1 PyObject identity & reference counting introspection
  m.defFn "identity" (fun (obj : PyObject) => obj) "Return the exact same PyObject (O(1))."
  m.defFn "py_refcount" (fun (obj : PyObject) => obj.refCount)
  m.defFn "lean_refcount" (fun (obj : PyObject) => obj.leanRefCount)

  -- Re-entrant Python callbacks (Python -> Lean -> Python -> Lean)
  m.defFn "apply_twice" (fun (pyFn x : PyObject) => show IO PyObject from do
    let y ← pyFn.call1 x
    pyFn.call1 y
  ) "Call a Python callable twice: f(f(x))."

  m.defFn "map_py" (fun (pyFn : PyObject) (xs : Array PyObject) => show IO (Array PyObject) from do
    let mut out := Array.mkEmpty xs.size
    for x in xs do
      out := out.push (← pyFn.call1 x)
    return out
  ) "Map a Python callable over a list inside Lean."

  -- Nanobind-style Lean class `Vec2`
  let _ ← m.defClassCell vec2Cell "Vec2" "2D vector backed by a 24-byte LeanPyObj." fun cls => do
    cls.defInit Vec2.mk "Construct Vec2(x, y)."
    cls.defPropertyRW "x" Vec2.x (fun v x => { v with x }) "X coordinate."
    cls.defPropertyRW "y" Vec2.y (fun v y => { v with y }) "Y coordinate."
    cls.defMethod "dot" Vec2.dot "Dot product with another Vec2."
    cls.defMethod "norm" Vec2.norm "Euclidean norm."
    cls.defMethod "scale" Vec2.scale "Return scaled Vec2."
    cls.defMutMethod "translate" (fun v (dx dy : Float) => Vec2.mk (v.x + dx) (v.y + dy))
      "Translate in-place (functional update of stored Lean object)."
    cls.defStaticMethod "unit_x" (pure (Vec2.mk 1.0 0.0) : IO Vec2)
    cls.defRepr (fun v => s!"Vec2({v.x}, {v.y})")
    cls.defStr (fun v => s!"({v.x}, {v.y})")
    cls.defEq
    cls.defAdd (fun a b => ⟨a.x + b.x, a.y + b.y⟩)
    cls.defSub (fun a b => ⟨a.x - b.x, a.y - b.y⟩)
    cls.defNeg (fun a => ⟨-a.x, -a.y⟩)

  -- Function taking Array Vec2 and returning Vec2 (uses PyClass Vec2 automatically!)
  m.defFn "centroid" centroid "Compute the centroid of a list of Vec2."

  -- Zero-copy PEP 3118 & DLPack buffers/tensors
  m.defFn "make_float_buffer" makeFloatRange "Return a zero-copy float64 leanpy.Buffer."
  m.defFn "sum_floats" sumFloats "Sum any float64 buffer (zero-copy memcpy) or list of floats."
  m.defFn "make_byte_buffer" (fun (n : Nat) => Py.byteArrayBuffer (makeByteSeq n))
    "Return a zero-copy uint8 leanpy.Buffer."
  m.defFn "make_matrix" (fun (rows cols : Nat) => show IO PyObject from do
    let fa := makeFloatRange (rows * cols)
    Py.floatArrayTensor fa #[rows.toInt64, cols.toInt64]
  ) "Return a 2D zero-copy float64 DLPack + PEP 3118 tensor."
  m.defFn "dlpack_roundtrip" (fun (t : DLTensor) => t.toPy)
    "Import a DLPack tensor zero-copy into Lean and re-export it zero-copy."
  m.defFn "dlpack_sum_f64" (fun (t : DLTensor) => show IO Float from do
    let fa ← t.toFloatArray
    return sumFloats fa
  ) "Sum any CPU float64 DLPack tensor (contiguous or strided)."
  m.defFn "dlpack_data_ptr" (fun (t : DLTensor) => t.dataPtr)
    "Return the effective data pointer of a DLPack tensor."
  m.defFn "dlpack_device" (fun (t : DLTensor) => show IO (UInt32 × UInt32) from do
    return ((← t.deviceType).toCode, ← t.deviceId)
  ) "Return (device_type, device_id) of a DLPack tensor."

  -- Exception bridging
  m.defFn "fail_lean" (throw (IO.userError "boom from Lean") : IO Unit)
  m.defFn "fail_value_error" (fun (msg : String) =>
    (throw (IO.userError s!"ValueError: {msg}") : IO Unit))
  m.defFn "catch_py_error" (fun (pyFn : PyObject) => show IO String from do
    try
      let r ← pyFn.call0
      return s!"ok:{← r.str}"
    catch e =>
      return s!"caught:{e}"
  )

  -- Module constants & nested submodule
  m.setAttr "VERSION" "0.1.0"
  let _ ← m.defSubmodule "extra" "Nested submodule" fun sub => do
    sub.defFn "triple" (fun (x : Int) => x * 3)

end DemoExt
