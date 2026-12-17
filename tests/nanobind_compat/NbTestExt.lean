/-
LeanPy conformance fixture module (`nb_compat_ext`).
Test scenarios inspired by Wenzel Jakob's nanobind test suite
(https://github.com/wjakob/nanobind), reimplemented from scratch in Lean 4.
-/
import LeanPy

open LeanPy

namespace NbTestExt

/-! ### Types for Class, Enum, Exception, and Thread Tests -/

structure Dog where
  name : String
  age  : Int
  deriving BEq, Repr

declare_py_class Dog as dogCell

structure DynBag where
  label : String
  deriving BEq, Repr

declare_py_class DynBag as dynBagCell

structure IntSeq where
  items : Array Int
  deriving BEq, Repr

declare_py_class IntSeq as intSeqCell

structure Adder where
  bias : Int
  deriving BEq, Repr

declare_py_class Adder as adderCell

structure AtomicCounter where
  ref : IO.Ref Nat

declare_py_class AtomicCounter as atomicCounterCell

inductive Color where
  | red
  | green
  | blue
  deriving BEq, Repr

declare_py_enum Color as colorEnumCell

inductive Mode where
  | read
  | write
  | append
  deriving BEq, Repr

declare_py_enum Mode as modeEnumCell

/-! ### Helper Computations -/

private def sumRangeLean (n : Nat) : Nat := Id.run do
  let mut acc : Nat := 0
  for i in [:n] do
    acc := acc + i
  return acc

private def makeUInt8Matrix (rows cols : Nat) : ByteArray := Id.run do
  let mut ba := ByteArray.emptyWithCapacity (rows * cols)
  for i in [:(rows * cols)] do
    ba := ba.push (i % 256).toUInt8
  return ba

private def makeF64Data (n : Nat) : FloatArray := Id.run do
  let mut fa := FloatArray.emptyWithCapacity n
  for i in [:n] do
    fa := fa.push i.toFloat
  return fa

/-! ### Native Extension Module Definition -/

py_module nb_compat_ext (m) do
  -- ========================================================================
  -- 1. Functions: arity, named args + defaults, overloads, kwargs, callbacks
  -- ========================================================================
  m.defFn0 "f0" (fun () => (123 : Int)) "Zero-argument function."
  m.defFn "f1" (fun (a : Int) => a + 1) "One-argument function."
  m.defFn "f2" (fun (a b : Int) => a + b) "Two-argument function."
  m.defFn "f4" (fun (a b c d : Int) => a + b * 10 + c * 100 + d * 1000)

  m.defFnNamed "kw_defaults"
    #[Py.arg "a", Py.argDefault "b" (10 : Int), Py.argDefault "c" (100 : Int)]
    (fun (a b c : Int) => a + b + c)
    "Function with required + defaulted named arguments."

  m.defFnNamed "kw_opt"
    #[Py.argDefault "x" (Option.none : Option Int)]
    (fun (x : Option Int) => x.getD (-1))

  m.defOverload "ov" #[
    Py.overloadCase (fun (x : Int) => s!"int:{x}"),
    Py.overloadCase (fun (x : Float) => s!"float:{x}"),
    Py.overloadCase (fun (x : String) => s!"str:{x}"),
    Py.overloadCase (fun (a b : Int) => s!"pair:{a + b}")
  ] "Overloaded function dispatching across int, float, str, and (int, int)."

  m.defOverload "ov_kw" #[
    Py.overloadNamedCase "ov_kw" #[Py.arg "x", Py.argDefault "scale" (2 : Int)]
      (fun (x scale : Int) => x * scale),
    Py.overloadNamedCase "ov_kw" #[Py.arg "s", Py.argDefault "times" (2 : Nat)]
      (fun (s : String) (times : Nat) => String.join (List.replicate times s))
  ]

  m.defFnKw "echo_varargs" (fun args kwargs => do
    let pos ← Py.tuple args
    let kw ← Py.dict
    for (k, v) in kwargs do
      kw.setItemVal k v
    Py.tuple #[pos, kw]
  )

  -- Higher-order callbacks (Python -> Lean -> Python) and returning Lean closures
  m.defFn "invoke_cb" (fun (cb : PyObject) (x : Int) => show IO Int from do
    (← cb.call1 (← Py.to x)).as Int)
  m.defFn "make_multiplier" (fun (k : Int) => show IO PyObject from do
    Py.fn "mult" (fun (x : Int) => x * k) "Closure capturing Lean state.")

  -- ========================================================================
  -- 2. Classes: overloaded __init__, properties, dynamic_attr, dunders, subclassing
  -- ========================================================================
  let _ ← m.defClassCell dogCell "Dog" "Class with overloaded init, properties, and dunders." fun cls => do
    cls.defInitOverload #[
      cls.initCase (Dog.mk "unnamed" 0),
      cls.initCase (fun (name : String) => Dog.mk name 1),
      cls.initCase Dog.mk
    ]
    cls.defPropertyRW "name" Dog.name (fun d n => { d with name := n }) "Dog's name."
    cls.defPropertyRW "age" Dog.age (fun d a => { d with age := a }) "Dog's age."
    cls.defProperty "is_puppy" (fun d => decide (d.age < 2)) "Read-only computed property."
    cls.defMethod "bark" (fun d => s!"{d.name}: woof!")
    cls.defMethodNamed "greet"
      #[Py.argDefault "loud" false]
      (fun d (loud : Bool) => if loud then s!"WOOF {d.name.toUpper}!" else s!"woof {d.name}")
    cls.defMutMethod "have_birthday" (fun d => Dog.mk d.name (d.age + 1))
    cls.defStaticMethod "species" (pure "Canis familiaris" : IO String)
    cls.defClassMethod "from_name" (fun (_cls : PyObject) (name : String) => Dog.mk name 0)
    cls.defRepr (fun d => s!"Dog('{d.name}', {d.age})")
    cls.defStr (fun d => s!"{d.name} ({d.age})")
    cls.defEq
    cls.defLt (fun a b => decide (a.age < b.age))
    cls.defLe (fun a b => decide (a.age ≤ b.age))
    cls.defHash (fun d => hash d.name |>.toInt64)
    cls.defBool (fun d => decide (d.age > 0))

  let _ ← m.defClassCell dynBagCell "DynBag" "Class with per-instance __dict__ (dynamic_attr)."
      (dynamicAttr := true) fun cls => do
    cls.defInit DynBag.mk
    cls.defProperty "label" DynBag.label

  let _ ← m.defClassCell intSeqCell "IntSeq" "Sequence class with len, getitem, setitem, contains, iter." fun cls => do
    cls.defInit (fun (xs : Array Int) => IntSeq.mk xs)
    cls.defLen (fun s => s.items.size)
    cls.defGetItem (fun s (i : Int) => show IO Int from do
      let idx : Int := if i < 0 then (s.items.size : Int) + i else i
      if idx < 0 then
        throw <| IO.userError "IndexError: IntSeq index out of range"
      let u := idx.toNat
      if h : u < s.items.size then pure s.items[u]
      else throw <| IO.userError "IndexError: IntSeq index out of range")
    cls.defSetItem (fun s (i : Int) (v : Int) => show IO IntSeq from do
      let idx : Int := if i < 0 then (s.items.size : Int) + i else i
      if idx < 0 then
        throw <| IO.userError "IndexError: IntSeq assignment index out of range"
      let u := idx.toNat
      if u < s.items.size then pure ⟨s.items.set! u v⟩
      else throw <| IO.userError "IndexError: IntSeq assignment index out of range")
    cls.defContains (fun s (v : Int) => s.items.contains v)
    cls.defIter (fun s => do (← Py.to s.items).iter)
    cls.defEq

  let _ ← m.defClassCell adderCell "Adder" "Callable class implementing __call__ and __abs__." fun cls => do
    cls.defInit Adder.mk
    cls.defCall (fun a (x : Int) => a.bias + x)
    cls.defAbs (fun a => Int.natAbs a.bias)

  m.defFn "dog_ages" (fun (dogs : Array Dog) => dogs.map Dog.age)

  -- ========================================================================
  -- 3. Containers & Scalars (STL-equivalent roundtrips)
  -- ========================================================================
  m.defFn "rt_bool" (fun (x : Bool) => x)
  m.defFn "rt_int" (fun (x : Int) => x)
  m.defFn "rt_nat" (fun (x : Nat) => x)
  m.defFn "rt_int64" (fun (x : Int64) => x)
  m.defFn "rt_uint64" (fun (x : UInt64) => x)
  m.defFn "rt_int32" (fun (x : Int32) => x)
  m.defFn "rt_uint32" (fun (x : UInt32) => x)
  m.defFn "rt_uint8" (fun (x : UInt8) => x)
  m.defFn "rt_float" (fun (x : Float) => x)
  m.defFn "rt_str" (fun (x : String) => x)
  m.defFn "rt_bytes" (fun (x : ByteArray) => x)
  m.defFn "rt_opt_int" (fun (x : Option Int) => x)
  m.defFn "rt_pair" (fun (x : String × Int) => x)
  m.defFn "rt_list_int" (fun (x : List Int) => x)
  m.defFn "rt_nested" (fun (x : Array (Array Int)) => x)
  m.defFn "rt_map" (fun (x : Std.HashMap String Int) => x)
  m.defFn "rt_map_nested" (fun (x : Std.HashMap String (Array Int)) => x)

  -- ========================================================================
  -- 4. NDArray / DLPack & PEP 3118 Buffers
  -- ========================================================================
  m.defFn "make_scalar_f64" (fun (v : Float) => show IO PyObject from do
    Py.floatArrayTensor ⟨#[v]⟩ #[])
  m.defFn "make_empty_f64" (fun (cols : Int64) => show IO PyObject from do
    Py.floatArrayTensor ⟨#[]⟩ #[0, cols])
  m.defFn "make_f64_2d" (fun (r c : Nat) => show IO PyObject from do
    Py.floatArrayTensor (makeF64Data (r * c)) #[r.toInt64, c.toInt64])
  m.defFn "make_u8_2d" (fun (r c : Nat) => show IO PyObject from do
    Py.byteArrayTensor (makeUInt8Matrix r c) #[r.toInt64, c.toInt64] DLDataType.uint8)
  m.defFn "make_metal_stub" (fun (addr off : UInt64) (r c : Int64) => show IO PyObject from do
    Py.dlpackExportRaw ("metal-stub" : String) addr #[r, c] DLDataType.float32
      (device := .metal) (deviceId := 0) (byteOffset := off))

  m.defFn "dl_meta" (fun (t : DLTensor) => show IO PyObject from do
    let d ← Py.dict
    d.setItemVal "ndim" (← t.ndim)
    d.setItemVal "shape" (← t.shape)
    d.setItemVal "strides" (← t.strides)
    d.setItemVal "device_type" (← t.deviceType).toCode
    d.setItemVal "device_id" (← t.deviceId)
    let dt ← t.dtype
    d.setItemVal "dtype" (dt.code.toCode, dt.bits)
    d.setItemVal "byte_offset" (← t.byteOffset)
    d.setItemVal "data_ptr" (← t.dataPtr)
    d.setItemVal "byte_len" (← t.byteLen)
    d.setItemVal "contiguous" (← t.isContiguous)
    return d)

  m.defFn "dl_get_f64" (fun (t : DLTensor) (idx : Array Int64) => t.getFloat64 idx)
  m.defFn "dl_get_f32" (fun (t : DLTensor) (idx : Array Int64) => t.getFloat32 idx)
  m.defFn "dl_get_i64" (fun (t : DLTensor) (idx : Array Int64) => t.getInt64 idx)
  m.defFn "dl_get_i32" (fun (t : DLTensor) (idx : Array Int64) => t.getInt32 idx)
  m.defFn "dl_get_u64" (fun (t : DLTensor) (idx : Array Int64) => t.getUInt64 idx)
  m.defFn "dl_get_u8"  (fun (t : DLTensor) (idx : Array Int64) => t.getUInt8 idx)
  m.defFn "dl_get_bool" (fun (t : DLTensor) (idx : Array Int64) => t.getBool idx)
  m.defFn "dl_to_f64_list" (fun (t : DLTensor) => show IO (Array Float) from do
    return (← t.toFloatArray).data)
  m.defFn "dl_to_bytes" (fun (t : DLTensor) => t.toByteArray)
  m.defFn "dl_reexport" (fun (t : DLTensor) => t.toPy)

  -- ========================================================================
  -- 5. Exceptions (built-in, custom hierarchy, re-entrant propagation)
  -- ========================================================================
  let customErr ← m.defException "CustomError" Option.none "Base custom LeanPy exception."
  let subErr ← m.defException "SubCustomError" (Option.some customErr) "Subclass of CustomError."

  m.defFn "raise_custom" (fun (msg : String) =>
    (Py.raiseException customErr msg : IO Unit))
  m.defFn "raise_sub_custom" (fun (msg : String) =>
    (Py.raiseException subErr msg : IO Unit))
  m.defFn "raise_std" (fun (kind msg : String) =>
    (throw (IO.userError s!"{kind}: {msg}") : IO Unit))
  m.defFn "reenter_and_propagate" (fun (pyFn : PyObject) => show IO PyObject from do
    pyFn.call0)
  m.defFn "reenter_and_catch" (fun (pyFn : PyObject) => show IO String from do
    try
      let _ ← pyFn.call0
      return "no-error"
    catch e =>
      return toString e)

  -- ========================================================================
  -- 6. Enums (Enum and IntEnum)
  -- ========================================================================
  let _ ← m.defEnumCell colorEnumCell "Color"
    #[("RED", 1, Color.red), ("GREEN", 2, Color.green), ("BLUE", 3, Color.blue)]
    (isIntEnum := false)

  let _ ← m.defEnumCell modeEnumCell "Mode"
    #[("READ", 1, Mode.read), ("WRITE", 2, Mode.write), ("APPEND", 4, Mode.append)]
    (isIntEnum := true)

  m.defFn "color_name" (fun (c : Color) => show String from match c with
    | .red => "red" | .green => "green" | .blue => "blue")
  m.defFn "next_color" (fun (c : Color) => show Color from match c with
    | .red => Color.green | .green => Color.blue | .blue => Color.red)
  m.defFn "mode_code" (fun (md : Mode) => show Int from match md with
    | .read => 1 | .write => 2 | .append => 4)
  m.defFn "rt_mode" (fun (md : Mode) => md)

  -- ========================================================================
  -- 7. Multithreading & GIL release (`Py.allowThreads`)
  -- ========================================================================
  m.defFn "nogil_sum" (fun (n : Nat) => show IO Nat from do
    Py.allowThreads (pure (sumRangeLean n)))

  let _ ← m.defClassCell atomicCounterCell "SharedCounter" "Thread-safe counter class." fun cls => do
    cls.defInit (fun (init : Nat) => show IO AtomicCounter from do
      return ⟨← IO.mkRef init⟩)
    cls.defMethod "inc" (fun (c : AtomicCounter) (delta : Nat) => show IO Nat from do
      c.ref.modifyGet fun v => (v + delta, v + delta))
    cls.defPropertyIO "value" (fun (c : AtomicCounter) => c.ref.get)

end NbTestExt
