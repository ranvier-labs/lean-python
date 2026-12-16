import LeanPy

open LeanPy

private def assertEq {α : Type} [BEq α] [Repr α] (label : String) (actual expected : α) : IO Unit := do
  if actual != expected then
    throw <| IO.userError s!"ASSERTION FAILED [{label}]: expected {repr expected}, got {repr actual}"

private def assertTrue (label : String) (cond : Bool) : IO Unit := do
  if !cond then
    throw <| IO.userError s!"ASSERTION FAILED [{label}]: condition was false"

structure Counter where
  val : Int
  tag : String := "c"
  deriving BEq, Repr

declare_py_class Counter as counterCell

def testPrimitives : IO Unit := do
  IO.println "  [1] Primitives & arbitrary-precision integers..."
  assertEq "unit" (← (← Py.to ()).as Unit) ()
  assertEq "bool true" (← (← Py.to true).as Bool) true
  assertEq "bool false" (← (← Py.to false).as Bool) false
  assertEq "small int" (← (← Py.to (-12345 : Int)).as Int) (-12345)
  assertEq "small nat" (← (← Py.to (987654321 : Nat)).as Nat) 987654321

  -- Arbitrary precision > 64-bit positive & negative
  let bigPos : Int := (2 : Int) ^ 200 + 123456789
  let bigNeg : Int := -((3 : Int) ^ 150) - 42
  assertEq "big int pos" (← (← Py.to bigPos).as Int) bigPos
  assertEq "big int neg" (← (← Py.to bigNeg).as Int) bigNeg
  let bigNat : Nat := 2 ^ 256 - 1
  assertEq "big nat" (← (← Py.to bigNat).as Nat) bigNat

  -- Reject negative int -> Nat
  let mut caughtNegNat := false
  try
    let _ : Nat ← (← Py.to (-5 : Int)).as Nat
  catch _ => caughtNegNat := true
  assertTrue "negative int -> Nat fails" caughtNegNat

  -- Fixed-width ints & floats
  assertEq "int64 min" (← (← Py.to (-9223372036854775808 : Int64)).as Int64) (-9223372036854775808)
  assertEq "uint64 max" (← (← Py.to (18446744073709551615 : UInt64)).as UInt64) 18446744073709551615
  assertEq "int32" (← (← Py.to (-42 : Int32)).as Int32) (-42)
  assertEq "uint32" (← (← Py.to (42 : UInt32)).as UInt32) 42
  assertEq "uint8" (← (← Py.to (255 : UInt8)).as UInt8) 255
  assertEq "float" (← (← Py.to (3.25 : Float)).as Float) 3.25

  -- UTF-8 & emoji strings + ByteArray
  let utf8 := "Lean 4 ↔ Python 🐍 λ∀∃"
  assertEq "utf8 string" (← (← Py.to utf8).as String) utf8
  let bytes : ByteArray := ⟨#[0, 1, 127, 128, 255]⟩
  assertEq "bytes" (← (← Py.to bytes).as ByteArray).data bytes.data

def testContainersAndProtocol : IO Unit := do
  IO.println "  [2] Containers, protocol, operators, iteration & context managers..."
  let optSome : Option Int := some 99
  let optNone : Option Int := none
  assertEq "option some" (← (← Py.to optSome).as (Option Int)) (some 99)
  assertEq "option none" (← (← Py.to optNone).as (Option Int)) none

  let pair : String × Int := ("age", 7)
  assertEq "pair" (← (← Py.to pair).as (String × Int)) pair

  let arr : Array Int := #[10, 20, 30]
  assertEq "array" (← (← Py.to arr).as (Array Int)) arr

  let lst : List String := ["a", "b", "c"]
  assertEq "list" (← (← Py.to lst).as (List String)) lst

  let mut hm : Std.HashMap String Int := {}
  hm := hm.insert "one" 1
  hm := hm.insert "two" 2
  let hmBack ← (← Py.to hm).as (Std.HashMap String Int)
  assertEq "hashmap one" (hmBack.get? "one") (some 1)
  assertEq "hashmap two" (hmBack.get? "two") (some 2)
  assertEq "hashmap size" hmBack.size 2

  -- Macros: py_list!, py_tuple!, py_dict!
  let pl ← py_list![(1 : Int), "two", true]
  assertEq "py_list! len" (← pl.len) 3
  assertEq "py_list![1]" (← pl.getItemAs String (1 : Int)) "two"

  let pt ← py_tuple![(10 : Int), (20 : Int)]
  assertEq "py_tuple! len" (← pt.len) 2

  let pd ← py_dict!{ "k" => (123 : Int), "s" => "ok" }
  assertEq "py_dict![k]" (← pd.getItemAs Int "k") 123
  assertTrue "contains k" (← pd.contains (← Py.to "k"))

  -- Operators & comparisons
  let a ← Py.to (10 : Int)
  let b ← Py.to (3 : Int)
  assertEq "add" (← (← a.add b).as Int) 13
  assertEq "sub" (← (← a.sub b).as Int) 7
  assertEq "mul" (← (← a.mul b).as Int) 30
  assertEq "floordiv" (← (← a.floorDiv b).as Int) 3
  assertEq "mod" (← (← a.mod b).as Int) 1
  assertEq "pow" (← (← a.pow b).as Int) 1000
  assertEq "neg" (← (← a.neg).as Int) (-10)
  assertTrue "lt" (← b.pyLt a)
  assertTrue "eq" (← a.pyEq (← Py.to (10 : Int)))

  -- Keyword arguments
  let builtins ← Py.builtins
  let intFn ← builtins.getItem (← Py.to "int")
  let hexVal ← (← intFn.callKw #[← Py.to "ff"] #[("base", ← Py.to (16 : Int))]).as Int
  assertEq "callKw int('ff', base=16)" hexVal 255

  -- ForIn iteration
  let pyList ← Py.to (#[1, 2, 3, 4, 5] : Array Int)
  let mut total : Int := 0
  for item in pyList do
    total := total + (← item.as Int)
  assertEq "forIn sum" total 15

  -- Context manager (`__enter__` / `__exit__`) on both normal & error paths
  let g ← Py.exec "
events = []
class Ctx:
    def __enter__(self):
        events.append('enter')
        return 42
    def __exit__(self, exc_type, exc_val, exc_tb):
        events.append('exit')
        return False
"
  let ctxCls ← g.getItem (← Py.to "Ctx")
  let ctx ← ctxCls.call0
  let v ← ctx.withContext fun entered => entered.as Int
  assertEq "ctx value" v 42
  let events ← g.getItemAs (Array String) "events"
  assertEq "ctx events" events #["enter", "exit"]

  -- Verify __exit__ runs even when Lean body throws
  let ctx2 ← ctxCls.call0
  let mut bodyThrew := false
  try
    let _ : Unit ← ctx2.withContext fun _ => throw (IO.userError "abort")
  catch _ => bodyThrew := true
  assertTrue "ctx body threw" bodyThrew
  let events2 ← g.getItemAs (Array String) "events"
  assertEq "ctx exit on error" events2 #["enter", "exit", "enter", "exit"]

def testReferenceCountingAndIdentity : IO Unit := do
  IO.println "  [3] Reference counting & 1:1 pointer identity (zero leaks)..."
  -- Create a fresh non-interned Python object (a dict) whose refcount starts at 1!
  let d ← Py.dict
  let rc0 ← d.refCount
  assertEq "fresh dict refcount == 1" rc0 1

  -- Copying a `PyObject` handle in Lean bumps Lean RC, NOT Python RC!
  let dAlias := d
  assertTrue "isSame alias" (← d.isSame dAlias)
  assertEq "Lean copy does not bump Py_REFCNT" (← d.refCount) 1

  -- Passing `d` into Python and back 5,000 times via borrowed FFI + vectorcall
  let idPy ← Py.eval "lambda x: x"
  for _ in [:5000] do
    let out ← idPy.call1 d
    assertTrue "identity preserved" (← out.isSame d)
  let gc ← Py.import "gc"
  let _ ← gc.callMethod "collect"
  assertEq "refcount after 5000 roundtrips == 1" (← d.refCount) 1

  -- Passing `d` through a Lean function exposed to Python (Python -> Lean -> Python)
  let leanId ← Py.fn "lean_id" (fun (x : PyObject) => x)
  for _ in [:5000] do
    let out ← leanId.call1 d
    assertTrue "lean_id identity preserved" (← out.isSame d)
  let _ ← gc.callMethod "collect"
  assertEq "refcount after 5000 Lean->Py->Lean->Py roundtrips == 1" (← d.refCount) 1

  -- Verify Lean class boxing RC: creating & destroying 2,000 Counter instances in Python
  let mod ← PyModule.create "rc_test_mod"
  let _ ← mod.defClassCell counterCell "Counter" "" fun cls => do
    cls.defInit (fun (v : Int) => Counter.mk v "py")
    cls.defPropertyRW "val" Counter.val (fun c v => { c with val := v })
    cls.defMethod "inc" (fun c (d : Int) => Counter.mk (c.val + d) c.tag)
    cls.defEq
  let g ← Py.dict
  g.setItemVal "Counter" (← mod.pyObj.getAttr "Counter")
  let _ ← Py.exec
    "total = 0\nfor i in range(2000):\n    c = Counter(i)\n    c2 = c.inc(1)\n    total += c2.val\n    del c, c2\n"
    (some g)
  let _ ← gc.callMethod "collect"
  assertEq "2000 Counter loop sum" (← g.getItemAs Int "total") (2000 * 2001 / 2)

  -- Verify MT refcount of a runtime heap-allocated boxed Lean object
  let dynTag := s!"dyn-{← d.refCount}"
  let c ← Py.to (Counter.mk 77 dynTag)
  let lrc ← c.leanRefCount
  -- MT refcount in Lean 4 is negative (e.g. -1 when exclusively owned by Python)
  assertTrue s!"boxed Lean object is MT-marked (m_rc={lrc})" (lrc < 0)
  let cBack ← c.as Counter
  assertEq "unboxed Counter" cBack (Counter.mk 77 dynTag)

def testZeroCopyBuffers : IO Unit := do
  IO.println "  [4] Zero-copy PEP 3118 buffers (ByteArray & FloatArray)..."
  let fa : FloatArray := ⟨#[1.0, 2.5, 3.5, 10.0]⟩
  let pyBuf ← Py.floatArrayBuffer fa
  let g ← Py.dict
  g.setItemVal "fbuf" pyBuf
  let _ ← Py.exec
    "mv = memoryview(fbuf)\nassert mv.format == 'd'\nassert mv.ndim == 1\nassert mv.shape == (4,)\nassert mv.readonly is True\nassert list(mv) == [1.0, 2.5, 3.5, 10.0]\nmv.release()\n"
    (some g)

  -- Roundtrip back to Lean FloatArray via PEP 3118 buffer
  let faBack ← pyBuf.as FloatArray
  assertEq "FloatArray size" faBack.size 4
  assertEq "FloatArray data" faBack.data #[1.0, 2.5, 3.5, 10.0]

  -- ByteArray zero-copy buffer + PyBuffer indexed reads in Lean
  let ba : ByteArray := ⟨#[10, 20, 30, 40, 50]⟩
  let pyBBuf ← Py.byteArrayBuffer ba
  let view ← Py.getBuffer pyBBuf
  assertEq "PyBuffer len" (← view.byteLen) 5
  assertEq "PyBuffer fmt" (← view.format) "B"
  assertEq "PyBuffer[2]" (← view.getByte 2) 30
  assertEq "PyBuffer toByteArray" (← view.toByteArray).data ba.data
  view.release

  -- FloatArray PyBuffer indexed f64 read from Python array('d')
  let arrayMod ← Py.import "array"
  let pyArr ← arrayMod.callMethod "array" #[← Py.to "d", ← Py.to (#[4.25, -8.5] : Array Float)]
  let fview ← Py.getBuffer pyArr
  assertEq "array('d') fmt" (← fview.format) "d"
  assertEq "array('d')[0]" (← fview.getFloat64 0) 4.25
  assertEq "array('d')[1]" (← fview.getFloat64 1) (-8.5)
  fview.release

def testExceptionsAndMultithreading : IO Unit := do
  IO.println "  [5] Exception bridging & multi-threaded Lean Task GIL safety..."
  let mut caughtPy := false
  try
    let _ ← Py.eval "1 / 0"
  catch e =>
    let msg := toString e
    assertTrue s!"ZeroDivisionError in '{msg}'" (msg.startsWith "ZeroDivisionError:")
    caughtPy := true
  assertTrue "caught Python ZeroDivisionError" caughtPy

  -- Spawn background Lean Tasks that drop PyObjects and call into Python under GIL!
  let sharedObj ← Py.dict
  let mut tasks : Array (Task (Except IO.Error Int)) := #[]
  for i in [:8] do
    let localRef := sharedObj
    let t ← IO.asTask do
      -- Touch Python from worker OS thread (exercises PyGILState_Ensure/Release)
      let pyI ← Py.to (i : Int)
      let doubled ← pyI.add pyI
      let _ ← localRef.refCount
      doubled.as Int
    tasks := tasks.push t
  let mut sum : Int := 0
  for t in tasks do
    let r ← IO.ofExcept t.get
    sum := sum + r
  assertEq "MT tasks sum" sum 56
  let gc ← Py.import "gc"
  let _ ← gc.callMethod "collect"
  assertEq "sharedObj refcount after MT tasks == 1" (← sharedObj.refCount) 1

structure PlotCtx where
  plt : PyObject

open LeanPy.Dynamic in
def testDynamicMemberAndCallable : IO Unit := do
  IO.println "  [6] Swift-style @dynamicMemberLookup & @dynamicCallable..."
  -- 1. Direct module member lookup & typed calls without any macros or Py.to!
  let math ← Py.import "math"
  let pi ← (← math.pi).as Float
  assertTrue "math.pi" (pi > 3.14 && pi < 3.15)

  let root ← (← math.sqrt 9.0).as Float
  assertEq "math.sqrt 9.0" root 3.0

  -- 2. Nested dynamic calls as arguments (no inner `←` needed!)
  let floored ← (← math.floor (math.sqrt 10.0)).as Int
  assertEq "math.floor (math.sqrt 10.0)" floored 3

  -- 3. Native Lean `(key := val)` keyword arguments!
  let json ← Py.import "json"
  let d ← py_dict!{ "b" => (2 : Int), "a" => (1 : Int) }
  let dumped ← (← json.dumps d (sort_keys := true)).as String
  assertEq "json.dumps with kwarg" dumped "{\"a\": 1, \"b\": 2}"

  -- 4. Matplotlib-style chained member lookup + `GetElem` indexing + 0-arg `()` + kwargs + FloatArray!
  let g ← Py.exec "
class Axis:
    def __init__(self):
        self.title = ''
        self.plots = []
    def set_title(self, t):
        self.title = t
        return self
    def plot(self, xs, ys, label='', linewidth=1.0):
        self.plots.append((list(memoryview(xs)), list(memoryview(ys)), label, linewidth))
        return self

class Figure:
    def __init__(self, figsize=(6.0, 4.0)):
        self.figsize = figsize
        self.axes = [Axis()]
        self.legend_called = False
    def legend(self):
        self.legend_called = True

class Plt:
    def figure(self, figsize=(6.0, 4.0)):
        return Figure(figsize)

plt = Plt()
"
  let plt ← g["plt"]
  let fig ← plt.figure (figsize := (8.0, 6.0))
  let xs : FloatArray := ⟨#[0.0, 1.0, 2.0]⟩
  let ys : FloatArray := ⟨#[0.0, 1.0, 4.0]⟩
  let _ ← fig.axes[0].set_title "Computed in Lean 4"
  let _ ← fig.axes[0].plot xs ys (label := "x^2") (linewidth := 2.5)
  let _ ← fig.legend ()

  -- Mixed real Lean struct field followed by dynamic lookup + dynamic call (`ctx.plt.figure ...`)!
  let ctx : PlotCtx := ⟨plt⟩
  let fig2 ← ctx.plt.figure (figsize := (10.0, 5.0))
  assertEq "mixed real->dynamic chain" (← (← fig2.figsize).as (Float × Float)) (10.0, 5.0)

  -- Real Lean methods (`as`, `refCount`) still take precedence over dynamic lookup!
  assertEq "fig.axes[0].title" (← (← fig.axes[0].title).as String) "Computed in Lean 4"
  assertEq "fig.legend_called" (← (← fig.legend_called).as Bool) true
  assertEq "fig.figsize" (← (← fig.figsize).as (Float × Float)) (8.0, 6.0)
  assertEq "plot count" (← (← fig.axes[0].plots).len) 1
  assertTrue "real PyObject.refCount still works" ((← fig.refCount) >= 1)

def testDLPack : IO Unit := do
  IO.println "  [7] Zero-copy DLPack (N-D tensors, strides, Metal device, roundtrip)..."
  -- 1. 2x3 FloatArray N-D tensor (PEP 3118 2D memoryview + DLPack export & import)
  let fa : FloatArray := ⟨#[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]⟩
  let mat ← Py.floatArrayTensor fa #[2, 3]
  let dev ← (← mat.callMethod "__dlpack_device__").as (Int × Int)
  assertEq "__dlpack_device__ cpu" dev (1, 0)

  let g ← Py.dict
  g.setItemVal "mat" mat
  let _ ← Py.exec
    "mv = memoryview(mat)\nassert mv.shape == (2, 3)\nassert mv.format == 'd'\nassert mv[1, 2] == 5.0\nmv.release()\n# Also test unconsumed capsule cleanup\ncap = mat.__dlpack__()\ndel cap\n"
    (some g)

  -- Import via __dlpack__ into Lean DLTensor
  let t ← Py.fromDLPack mat
  assertEq "DLTensor ndim" (← t.ndim) 2
  assertEq "DLTensor shape" (← t.shape) #[2, 3]
  assertEq "DLTensor strides" (← t.strides) #[3, 1]
  assertEq "DLTensor deviceType" (← t.deviceType) DLDeviceType.cpu
  assertEq "DLTensor deviceId" (← t.deviceId) 0
  assertEq "DLTensor dtype" (← t.dtype) DLDataType.float64
  assertEq "DLTensor byteLen" (← t.byteLen) 48
  assertTrue "DLTensor isContiguous" (← t.isContiguous)
  assertEq "DLTensor[1,2]" (← t.getFloat64 #[1, 2]) 5.0
  assertEq "DLTensor toFloatArray" (← t.toFloatArray).data fa.data

  -- Zero-copy re-export preserves exact raw data pointer!
  let ptr1 ← t.dataPtr
  let mat2 ← t.toPy
  let t2 ← Py.fromDLPack mat2
  let ptr2 ← t2.dataPtr
  assertEq "zero-copy re-export exact pointer" ptr2 ptr1
  assertEq "t2[1,0]" (← t2.getFloat64 #[1, 0]) 3.0
  t2.release

  -- 2. Non-CPU (Metal) external raw pointer export + import
  let rawBase : UInt64 := 0x12345000
  let rawOff : UInt64 := 64
  let metalBuf ← Py.dlpackExportRaw ("metal-owner" : String) rawBase #[4, 8]
    DLDataType.float32 (device := .metal) (deviceId := 1) (byteOffset := rawOff)
    (strides := some #[16, 1])
  let mdev ← (← metalBuf.callMethod "__dlpack_device__").as (Int × Int)
  assertEq "metal __dlpack_device__" mdev (8, 1)

  -- CPU PEP 3118 memoryview must reject non-CPU buffer cleanly
  let mut caughtNonCpuBuf := false
  try
    let _ ← Py.getBuffer metalBuf
  catch _ => caughtNonCpuBuf := true
  assertTrue "CPU Py_buffer rejects Metal tensor" caughtNonCpuBuf

  let mt ← Py.fromDLPack metalBuf
  assertEq "metal deviceType" (← mt.deviceType) DLDeviceType.metal
  assertEq "metal deviceId" (← mt.deviceId) 1
  assertEq "metal dtype" (← mt.dtype) DLDataType.float32
  assertEq "metal shape" (← mt.shape) #[4, 8]
  assertEq "metal strides" (← mt.strides) #[16, 1]
  assertEq "metal byteOffset" (← mt.byteOffset) rawOff
  assertEq "metal dataPtr" (← mt.dataPtr) (rawBase + rawOff)
  assertEq "metal isContiguous" (← mt.isContiguous) false
  mt.release

def main : IO Unit := Py.withPython do
  IO.println "Running LeanPy Lean-hosted test suite..."
  testPrimitives
  testContainersAndProtocol
  testReferenceCountingAndIdentity
  testZeroCopyBuffers
  testExceptionsAndMultithreading
  testDynamicMemberAndCallable
  testDLPack
  Py.finalize
  IO.println "ALL LEAN-HOSTED TESTS PASSED!"
