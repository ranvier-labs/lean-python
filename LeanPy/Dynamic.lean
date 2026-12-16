import Lean.Elab.App
import LeanPy.Core
import LeanPy.Protocol
import LeanPy.Convert

namespace LeanPy

/-!
# Real `@dynamicMemberLookup` and `@dynamicCallable` for Lean 4

Swift-style dynamic member lookup and dynamic callable dispatch, implemented as
extensible Lean 4 typeclasses backed by scoped `TermElab` hooks:

- `DynamicMemberLookup α ρ`: resolves unknown `x.foo` dot-lookups via `dynamicMember x "foo"`.
- `DynamicCallable α Arg ρ`: resolves calls `f a b (k := v)` via `dynamicCall f #[...] #[("k", ...)]`.
- `ToDynamicArg α Arg`: converts each call argument automatically into `Arg`.

Real Lean methods/fields (e.g. `obj.as`, `obj.refCount`, `obj.getAttr`) always take
precedence over dynamic lookup.

Enable in any file or section with `open LeanPy.Dynamic`.
-/

/-- Swift-style `@dynamicMemberLookup`: resolves unknown dot-accesses `x.foo`
    on values of type `α` via `dynamicMember x "foo"`. -/
class DynamicMemberLookup (α : Type) (ρ : outParam Type) where
  dynamicMember : α → String → ρ

/-- Conversion of an individual call argument of type `α` to a `DynamicCallable`'s `Arg`. -/
class ToDynamicArg (α : Type) (Arg : Type) where
  toDynamicArg : α → Arg

/-- Swift-style `@dynamicCallable`: allows invoking values of type `α` with arbitrary
    positional arguments and native Lean `(key := val)` keyword arguments. -/
class DynamicCallable (α : Type) (Arg : outParam Type) (ρ : outParam Type) where
  dynamicCall : α → Array Arg → Array (String × Arg) → ρ

/-! ### `PyObject` & Chained `IO PyObject` Instances -/

instance : DynamicMemberLookup PyObject (IO PyObject) where
  dynamicMember obj name := obj.getAttr name

instance : DynamicMemberLookup (IO PyObject) (IO PyObject) where
  dynamicMember act name := do (← act).getAttr name

instance (priority := high) : ToDynamicArg PyObject (IO PyObject) where
  toDynamicArg := pure

instance (priority := high) : ToDynamicArg (IO PyObject) (IO PyObject) where
  toDynamicArg := id

instance {α : Type} [ToPy α] : ToDynamicArg α (IO PyObject) where
  toDynamicArg := ToPy.toPy

instance (priority := low) {α : Type} [ToPy α] : ToDynamicArg (IO α) (IO PyObject) where
  toDynamicArg act := do ToPy.toPy (← act)

instance : DynamicCallable PyObject (IO PyObject) (IO PyObject) where
  dynamicCall fn pos kw := do
    let pyPos ← pos.mapM id
    let pyKw ← kw.mapM fun (k, v) => do return (k, ← v)
    fn.callKw pyPos pyKw

instance : DynamicCallable (IO PyObject) (IO PyObject) (IO PyObject) where
  dynamicCall fnAct pos kw := do
    let fn ← fnAct
    let pyPos ← pos.mapM id
    let pyKw ← kw.mapM fun (k, v) => do return (k, ← v)
    fn.callKw pyPos pyKw

/-! ### Native `obj[k]` Indexing via `GetElem` -/

instance {κ : Type} [ToPy κ] : GetElem PyObject κ (IO PyObject) (fun _ _ => True) where
  getElem obj k _ := do
    let pk ← Py.to k
    obj.getItem pk

instance {κ : Type} [ToPy κ] : GetElem (IO PyObject) κ (IO PyObject) (fun _ _ => True) where
  getElem objAct k _ := do
    let obj ← objAct
    let pk ← Py.to k
    obj.getItem pk

/-! ### Scoped Term Elaborators (`open LeanPy.Dynamic`) -/

namespace Dynamic

open Lean Meta Elab Term

/-- Split a compound name `a.b.c` into `("a", [`b, `c])` if it has at least one dot. -/
private def splitCompoundName (n : Name) : Option (Name × List Name) :=
  let comps := n.components
  match comps with
  | root :: rest@(_ :: _) => some (root, rest)
  | _ => none

/-- Fresh metavariable specifically of type `Type` (`Sort 1`). -/
private def mkFreshType0MVar : MetaM Expr :=
  mkFreshExprMVar (some (mkSort Level.one))

/-- Check whether `field` resolves to a real Lean declaration or structure field on `ty`. -/
private def isRealFieldOrMethod (ty : Expr) (field : Name) : MetaM Bool := do
  let ty ← whnfR ty
  let some typeName := ty.getAppFn.constName? | return false
  let env ← getEnv
  if env.contains (typeName ++ field) then
    return true
  if isStructure env typeName then
    if (findField? env typeName field).isSome then
      return true
  return false

/-- Try to synthesize `DynamicMemberLookup.dynamicMember baseExpr "field"` when `field`
    is not already a real Lean field/method on `baseExpr`'s type. -/
private def tryDynamicMember (baseExpr : Expr) (field : Name) : TermElabM (Option Expr) := do
  let baseTy ← whnfR (← inferType baseExpr)
  if baseTy.isMVar then return none
  if ← isRealFieldOrMethod baseTy field then
    return none
  let retTy ← mkFreshType0MVar
  let cls ← mkAppM ``DynamicMemberLookup #[baseTy, retTy]
  match ← trySynthInstance cls with
  | .some inst =>
    let retTy ← instantiateMVars retTy
    let res ← mkAppOptM ``DynamicMemberLookup.dynamicMember
      #[baseTy, retTy, inst, baseExpr, mkStrLit field.toString]
    return some res
  | _ => return none

/-- Detect literal `()` unit syntax used for 0-argument dynamic calls like `plt.legend ()`. -/
private def isUnitLitArg (a : Arg) : Bool :=
  match a with
  | .stx s =>
    match s with
    | `(()) => true
    | _ => false
  | .expr _ => false

/-- Scoped `@dynamicMemberLookup` elaborator for compound identifiers `x.foo.bar`,
    supporting mixed real structure fields followed by dynamic lookups (e.g. `state.plt.plot`). -/
@[scoped term_elab ident]
def elabDynamicIdent : TermElab := fun stx _expectedType? => do
  let some (root, fields) := splitCompoundName stx.getId | throwUnsupportedSyntax
  let some ldecl := (← getLCtx).findFromUserName? root | throwUnsupportedSyntax
  let mut cur := ldecl.toExpr
  let mut usedDynamic := false
  let env ← getEnv
  for f in fields do
    if !usedDynamic then
      let curTy ← whnfR (← inferType cur)
      if let some typeName := curTy.getAppFn.constName? then
        if isStructure env typeName && (findField? env typeName f).isSome then
          cur ← mkProjection cur f
          continue
    let some next ← tryDynamicMember cur f | throwUnsupportedSyntax
    cur := next
    usedDynamic := true
  if !usedDynamic then
    throwUnsupportedSyntax
  return cur

/-- Scoped `@dynamicMemberLookup` elaborator for projections `(expr).foo` and `arr[i].foo`. -/
@[scoped term_elab proj]
def elabDynamicProj : TermElab := fun stx _expectedType? => do
  if stx.getNumArgs != 3 || !stx[2].isIdent then
    throwUnsupportedSyntax
  let baseStx := stx[0]
  let field := stx[2].getId
  let baseExpr ← elabTerm baseStx none
  let some res ← tryDynamicMember baseExpr field | throwUnsupportedSyntax
  return res

/-- Quick pre-check to reject normal Lean function applications in O(1) without backtracking. -/
private def maybeDynamicCallee (fnStx : Syntax) : TermElabM Bool := do
  if fnStx.isIdent then
    match splitCompoundName fnStx.getId with
    | some (root, f1 :: rest) =>
      let some ldecl := (← getLCtx).findFromUserName? root | return false
      if rest.isEmpty && (← isRealFieldOrMethod ldecl.type f1) then
        return false
      return true
    | _ =>
      let some ldecl := (← getLCtx).findFromUserName? fnStx.getId | return false
      let ty ← whnfR ldecl.type
      return !ty.isForall && !ty.isMVar
  else if fnStx.isOfKind ``Lean.Parser.Term.proj
       || fnStx.isOfKind ``Lean.Parser.Term.paren
       || (match fnStx with | `($_[$_]) => true | _ => false) then
    return true
  else
    return false

/-- Scoped `@dynamicCallable` elaborator for `fn a1 a2 (k1 := v1) (k2 := v2)`. -/
@[scoped term_elab app]
def elabDynamicApp : TermElab := fun stx _expectedType? => do
  let (fnStx, namedArgs, posArgs, ellipsis) ← expandApp stx
  if ellipsis then
    throwUnsupportedSyntax
  if !(← maybeDynamicCallee fnStx) then
    throwUnsupportedSyntax

  let fnExpr ← elabTerm fnStx none
  let fnTy ← whnfR (← inferType fnExpr)
  if fnTy.isForall || fnTy.isMVar then
    throwUnsupportedSyntax

  let argTy ← mkFreshType0MVar
  let retTy ← mkFreshType0MVar
  let cls ← mkAppM ``DynamicCallable #[fnTy, argTy, retTy]
  let .some callInst ← trySynthInstance cls | throwUnsupportedSyntax
  let argTy ← instantiateMVars argTy
  let retTy ← instantiateMVars retTy

  -- Treat a single literal `()` positional argument as 0 Python positional args (`f ()` => `f()`).
  let effectivePosArgs :=
    if posArgs.size == 1 && isUnitLitArg posArgs[0]! then #[] else posArgs

  let convArg (a : Arg) : TermElabM Expr := do
    let e ← match a with
      | .stx s => elabTerm s none
      | .expr e => pure e
    synthesizeSyntheticMVarsUsingDefault
    let eTy ← instantiateMVars (← inferType e)
    let toArgCls ← mkAppM ``ToDynamicArg #[eTy, argTy]
    let toArgInst ← synthInstance toArgCls
    mkAppOptM ``ToDynamicArg.toDynamicArg #[eTy, argTy, toArgInst, e]

  let mut posExprs : Array Expr := Array.mkEmpty effectivePosArgs.size
  for a in effectivePosArgs do
    posExprs := posExprs.push (← convArg a)

  let strTy := Lean.mkConst ``String
  let pairTy ← mkAppM ``Prod #[strTy, argTy]
  let mut kwExprs : Array Expr := Array.mkEmpty namedArgs.size
  for na in namedArgs do
    let valExpr ← convArg na.val
    let pairExpr ← mkAppOptM ``Prod.mk #[strTy, argTy, mkStrLit na.name.toString, valExpr]
    kwExprs := kwExprs.push pairExpr

  let posArr ← mkArrayLit argTy posExprs.toList
  let kwArr ← mkArrayLit pairTy kwExprs.toList
  mkAppOptM ``DynamicCallable.dynamicCall #[fnTy, argTy, retTy, callInst, fnExpr, posArr, kwArr]

end Dynamic

end LeanPy
