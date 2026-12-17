import Lake
open Lake DSL

/-- Resolve the Python executable: `LEANPY_PYTHON` env var > `uv python find` > `python3`. -/
def findPython : IO String := do
  if let some p ← IO.getEnv "LEANPY_PYTHON" then
    if !p.isEmpty then return p
  try
    let out ← IO.Process.output { cmd := "uv", args := #["python", "find"] }
    if out.exitCode == 0 then
      let p := out.stdout.trimAscii.toString
      if !p.isEmpty then return p
  catch _ => pure ()
  return "python3"

/-- Query `scripts/py_config.py <mode>`. -/
def queryPyConfig (pkgDir : System.FilePath) (mode : String) : IO String := do
  let py ← findPython
  let cfgScript := (pkgDir / "scripts" / "py_config.py").toString
  let out ← IO.Process.output { cmd := py, args := #[cfgScript, mode] }
  if out.exitCode != 0 then
    throw <| IO.userError s!"py_config.py ({mode}) failed: {out.stderr}"
  return out.stdout.trimAscii.toString

/-- Link arguments for executables that embed CPython (Lean-hosted mode). -/
def pyEmbedLinkArgs (pkgDir : System.FilePath) : IO (Array String) := do
  let raw ← queryPyConfig pkgDir "embed-ldflags"
  return (raw.splitOn " ").filter (!·.isEmpty) |>.toArray

package «lean-python» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

target leanpy.o pkg : System.FilePath := do
  let oFile := pkg.buildDir / "c" / "leanpy.o"
  let srcJob ← inputTextFile <| pkg.dir / "csrc" / "leanpy.c"
  let hdrJob ← inputTextFile <| pkg.dir / "csrc" / "leanpy.h"
  let pyInc ← queryPyConfig pkg.dir "include"
  let weakArgs := #[
    "-I", (← getLeanIncludeDir).toString,
    "-I", (pkg.dir / "csrc").toString
  ]
  let traceArgs := #["-I", pyInc, "-fPIC", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter"]
  let depJob := srcJob.zipWith (fun src _ => src) hdrJob
  buildO oFile depJob weakArgs traceArgs "cc" getLeanTrace

extern_lib libleanpy_c pkg := do
  let name := nameToStaticLib "leanpy_c"
  let obj ← leanpy.o.fetch
  buildStaticLib (pkg.staticLibDir / name) #[obj]

@[default_target]
lean_lib «LeanPy» where

lean_lib «DemoExt» where
  srcDir := "examples/NativeExt"
  roots := #[`DemoExt]

lean_lib «NbTestExt» where
  srcDir := "tests/nanobind_compat"
  roots := #[`NbTestExt]

lean_exe «lean-host-demo» where
  srcDir := "examples"
  root := `LeanHostDemo
  moreLinkArgs := run_io (pyEmbedLinkArgs __dir__)

lean_exe «test-lean-to-py» where
  srcDir := "tests"
  root := `TestLeanToPy
  moreLinkArgs := run_io (pyEmbedLinkArgs __dir__)
