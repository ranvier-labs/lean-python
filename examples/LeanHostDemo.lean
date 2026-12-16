import LeanPy

open LeanPy

structure Point where
  x : Float
  y : Float
  deriving BEq, Repr

declare_py_class Point as pointCell

def main : IO Unit := Py.withPython do
  IO.println "=== LeanPy: Lean-Hosted Demo ==="

  -- 1. Import Python standard library modules & call idiomatically
  let math ← Py.import "math"
  let pi ← math.getAttrAs Float "pi"
  let sqrtFn ← math.getAttr "sqrt"
  let s ← (← sqrtFn.call1 (← Py.to (2.0 : Float))).as Float
  IO.println s!"math.pi = {pi}, math.sqrt(2) = {s}"

  -- 2. JSON roundtrip via Lean containers & py_dict!
  let json ← Py.import "json"
  let payload ← py_dict!{
    "lang" => "Lean 4",
    "version" => (4 : Int),
    "tags" => #["rc", "zero-copy", "nanobind"]
  }
  let dumped ← (← json.callMethod "dumps" #[payload]).as String
  IO.println s!"json.dumps => {dumped}"

  -- 3. Iterate any Python iterable directly in Lean `for ... in ...`
  let pyRange ← (← (← Py.builtins).getItem (← Py.to "range")).call1 (← Py.to (5 : Int))
  let mut sum : Int := 0
  for item in pyRange do
    sum := sum + (← item.as Int)
  IO.println s!"sum(range(5)) = {sum}"

  -- 4. Expose a Lean function AND Lean class dynamically to Python!
  let mod ← PyModule.create "lean_live" "Dynamic Lean module"
  mod.defFn "square" (fun (n : Int) => n * n)
  let _ ← mod.defClassCell pointCell "Point" "2D Point backed by Lean" fun cls => do
    cls.defInit Point.mk
    cls.defProperty "x" Point.x
    cls.defProperty "y" Point.y
    cls.defMethod "norm" (fun p => Float.sqrt (p.x * p.x + p.y * p.y))
    cls.defAdd (fun a b => ⟨a.x + b.x, a.y + b.y⟩)
    cls.defEq
    cls.defRepr (fun p => s!"Point({p.x}, {p.y})")
  mod.registerInSysModules "lean_live"

  let res ← Py.eval "import_res" (some (← Py.exec "
import lean_live
p = lean_live.Point(3.0, 4.0)
q = p + lean_live.Point(1.0, 2.0)
import_res = f'{p!r} norm={p.norm():.1f}, q={q!r}, sq(9)={lean_live.square(9)}'
"))
  IO.println s!"Python running Lean class: {← res.as String}"

  -- 5. Zero-copy FloatArray -> Python memoryview
  let fa : FloatArray := ⟨#[1.5, 2.5, 3.5, 4.5]⟩
  let pyBuf ← Py.floatArrayBuffer fa
  let globals ← Py.dict
  globals.setItemVal "buf" pyBuf
  let mvSum ← (← Py.eval "sum(memoryview(buf))" (some globals)).as Float
  IO.println s!"Zero-copy memoryview sum = {mvSum}"

  Py.finalize
