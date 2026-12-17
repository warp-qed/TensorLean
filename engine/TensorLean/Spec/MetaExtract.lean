import Lean
import PtxSem.Semantics.Launch
import Spec.Lowering.MemSpec
import TensorLean.Spec.Discovery

/-!
# Lean 4 MetaM `.olean` Specification Extractor (`TensorLean.Spec.MetaExtract`)

Loads compiled official `Lowered.*` and `specs/` `.olean` modules directly via Lean 4's
`importModules` and `MetaM`, decoding kernel-elaborated `Expr` ASTs instead of fragile text/regex
scanning of `.lean` source files:
- Extracts `params : List Frontend.Param` (`name`, `offset`, `size`)
- Extracts `binding : Spec.Lowering.Binding` (`.param`, `.tensorMap`, `.compileTime`,
  `.compileTimeReal`, `.compileTimeString`, `.sreg`)
- Extracts `block : Dim3`, `cluster : Dim3`, `divisibleBy`, `stateViews` from `MemSpec.of`
- Extracts `Sizes` structure fields and exact elaborated types via `Lean.getStructureInfo?`
- Resolves the referenced `Spec.KernelSpec` constant in the same `Environment` and inspects its
  elaborated `Pre`, `f_math`, `f_machine`, and `Layout` expressions (tolerances, input ranges,
  output/input views).
-/

namespace TensorLean.Spec

open Lean Meta PtxSem.Semantics

/-- Extracted view summary decoded from an elaborated `Spec.TensorLayout` expression. -/
structure MetaViewInfo where
  isOutput   : Bool
  varExpr    : String
  hasLayout  : Bool
  hasBox     : Bool
  hasSwizzle : Bool
  tolerance  : Option String := none
  deriving Repr

/-- Structured `MemSpec` metadata decoded directly from a compiled Lean 4 `.olean` module. -/
structure MetaMemSpec where
  loweredModule       : String
  entryNamespace      : String
  specFullName        : String
  specShortName       : String
  specModule          : String
  blockShape          : Dim3 := ⟨32, 1, 1⟩
  clusterShape        : Dim3 := ⟨1, 1, 1⟩
  paramsTable         : List (String × Nat × Nat) := []
  bindingTable        : List (String × String × Nat × String) := []
  tensorMapBindings   : List (String × String × Nat × String) := []
  compileTimeTable    : List (String × Int) := []
  dtypeTable          : List (String × String) := []
  divisibleBy         : List (String × Nat) := []
  stateInputViews     : List Nat := []
  stateOutputViews    : List Nat := []
  sizeFieldTypes      : List (String × String) := []
  specInputViews      : List MetaViewInfo := []
  specOutputViews     : List MetaViewInfo := []
  specPreConstants    : List String := []
  specMathConstants   : List String := []
  deriving Repr

private def decodeNatLit? (e : Expr) : MetaM (Option Nat) := do
  let e ← whnf e
  if let some n := e.rawNatLit? then
    return some n
  match e with
  | .lit (.natVal n) => return some n
  | _ =>
    if e.isAppOfArity ``OfNat.ofNat 3 then
      return e.appFn!.appArg!.rawNatLit?
    return none

private partial def decodeIntLit? (e : Expr) : MetaM (Option Int) := do
  let e ← whnf e
  if let some n := e.rawNatLit? then
    return some (Int.ofNat n)
  if e.isAppOfArity ``Int.ofNat 1 then
    return (← decodeNatLit? e.appArg!).map Int.ofNat
  if e.isAppOfArity ``Int.negSucc 1 then
    return (← decodeNatLit? e.appArg!).map (fun n => -(Int.ofNat n + 1))
  if e.isAppOfArity ``Neg.neg 3 then
    return (← decodeIntLit? e.appArg!).map (-·)
  if e.isAppOfArity ``OfNat.ofNat 3 then
    return (← decodeNatLit? e.appFn!.appArg!).map Int.ofNat
  return none

private def decodeStringLit? (e : Expr) : MetaM (Option String) := do
  let e ← whnf e
  match e with
  | .lit (.strVal s) => return some s
  | _ => return none

private def decodeBoolLit? (e : Expr) : MetaM (Option Bool) := do
  let e ← whnf e
  if e.isConstOf ``Bool.true then return some true
  if e.isConstOf ``Bool.false then return some false
  return none

private partial def decodeListExpr (e : Expr) : MetaM (List Expr) := do
  let e ← whnf e
  if e.isAppOf ``List.nil then
    return []
  if e.isAppOfArity ``List.cons 3 then
    let head := e.appFn!.appArg!
    let tail ← decodeListExpr e.appArg!
    return head :: tail
  return []

private def decodeDim3? (e : Expr) : MetaM (Option Dim3) := do
  let e ← whnf e
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``PtxSem.Semantics.Dim3.mk && args.size == 3 then
    let some x ← decodeNatLit? args[0]! | return none
    let some y ← decodeNatLit? args[1]! | return none
    let some z ← decodeNatLit? args[2]! | return none
    return some ⟨x, y, z⟩
  return none

private def decodeParam? (e : Expr) : MetaM (Option (String × Nat × Nat)) := do
  let e ← whnf e
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``Frontend.Param.mk && args.size == 3 then
    let some nm ← decodeStringLit? args[0]! | return none
    let some off ← decodeNatLit? args[1]! | return none
    let some sz ← decodeNatLit? args[2]! | return none
    return some (nm, off, sz)
  return none

/-- Render an elaborated `Spec.Lowering.SrcType` expression into canonical dot-syntax compatible
    with `SpecLower.parseSrcTypeMeta` (e.g. `.pointer (.float .bf16)`, `.int .w32 true`). -/
private partial def renderSrcType (e : Expr) : MetaM String := do
  let e ← whnf e
  let fn := e.getAppFn
  let args := e.getAppArgs
  if fn.isConstOf ``Spec.Lowering.SrcType.pointer && args.size == 1 then
    return s!"(.pointer {← renderSrcType args[0]!})"
  if fn.isConstOf ``Spec.Lowering.SrcType.float && args.size == 1 then
    let fmt := args[0]!.getAppFn.constName?.map (·.getString!) |>.getD "fp32"
    return s!"(.float .{fmt})"
  if fn.isConstOf ``Spec.Lowering.SrcType.int && args.size == 2 then
    let w := args[0]!.getAppFn.constName?.map (·.getString!) |>.getD "w32"
    let sgn := (← decodeBoolLit? args[1]!).getD true
    return s!"(.int .{w} {sgn})"
  if fn.isConstOf ``Spec.Lowering.SrcType.bool then
    return ".bool"
  return (← ppExpr e).pretty

/-- Decode the `(String × PtxVar)` association list inside `def binding : Binding` under `lambdaLetTelescope`. -/
private def decodeBindingEntries (bindingConst : Name) :
    MetaM (List (String × String × Nat × String) ×
           List (String × String × Nat × String) ×
           List (String × Int) ×
           List (String × String)) := do
  let env ← getEnv
  let some ci := env.find? bindingConst | return ([], [], [], [])
  let some val := ci.value? | return ([], [], [], [])
  lambdaLetTelescope val fun _ body => do
    let fn := body.getAppFn
    let args := body.getAppArgs
    let some listExpr :=
      if fn.isConstOf ``List.lookup && args.size ≥ 5 then some args[4]!
      else if fn.isConstOf ``List.cons || fn.isConstOf ``List.nil then some body
      else none
      | return ([], [], [], [])
    let items ← decodeListExpr listExpr
    let mut bindings : List (String × String × Nat × String) := []
    let mut tmaps : List (String × String × Nat × String) := []
    let mut cts : List (String × Int) := []
    let mut dtypes : List (String × String) := []
    for item in items do
      let item ← whnf item
      if item.isAppOfArity ``Prod.mk 4 then
        let args := item.getAppArgs
        if let some srcName ← decodeStringLit? args[2]! then
          let pv ← whnf args[3]!
          let pvFn := pv.getAppFn
          let pvArgs := pv.getAppArgs
          if pvFn.isConstOf ``Spec.Lowering.PtxVar.param && pvArgs.size == 3 then
            let ptxNm := (← decodeStringLit? pvArgs[0]!).getD ""
            let subOff := (← decodeNatLit? pvArgs[1]!).getD 0
            let tyStr ← renderSrcType pvArgs[2]!
            bindings := bindings ++ [(srcName, ptxNm, subOff, tyStr)]
          else if pvFn.isConstOf ``Spec.Lowering.PtxVar.tensorMap && pvArgs.size == 4 then
            let ptxNm := (← decodeStringLit? pvArgs[0]!).getD ""
            let subOff := (← decodeNatLit? pvArgs[1]!).getD 0
            let fld ← whnf pvArgs[2]!
            let tyStr ← renderSrcType pvArgs[3]!
            if fld.isConstOf ``Spec.Lowering.TensorMapField.base then
              tmaps := tmaps ++ [(srcName, ptxNm, subOff, tyStr)]
            else
              bindings := bindings ++ [(srcName, ptxNm, subOff, tyStr)]
          else if pvFn.isConstOf ``Spec.Lowering.PtxVar.compileTime && pvArgs.size == 1 then
            if let some z ← decodeIntLit? pvArgs[0]! then
              cts := cts ++ [(srcName, z)]
          else if pvFn.isConstOf ``Spec.Lowering.PtxVar.compileTimeString && pvArgs.size == 1 then
            if let some s ← decodeStringLit? pvArgs[0]! then
              dtypes := dtypes ++ [(srcName, s)]
    return (bindings, tmaps, cts, dtypes)

/-- Extract the underlying `KernelSpec` constant name from the first argument of `MemSpec.of`. -/
private partial def findSpecConstName : Expr → Option Name
  | .lam _ _ body _ => findSpecConstName body
  | .letE _ _ _ body _ => findSpecConstName body
  | e =>
    match e.getAppFn.constName? with
    | some n => some n
    | none => none

/-- Extract fields `(fieldName, prettyType)` of a `structure Sizes` declaration. -/
private def decodeSizesStructure (sizesName : Name) : MetaM (List (String × String)) := do
  let env ← getEnv
  let some info := getStructureInfo? env sizesName | return []
  let mut out : List (String × String) := []
  for f in info.fieldInfo do
    if let some projCi := env.find? f.projFn then
      -- Project function type has shape `Sizes → <FieldType>`
      let tyStr ← forallTelescope projCi.type fun _ body => do
        return (← ppExpr body).pretty
      out := out ++ [(f.fieldName.toString, tyStr)]
  return out

private def decodeStateViews (svName : Name) : MetaM (List Nat × List Nat) := do
  let env ← getEnv
  let some ci := env.find? svName | return ([], [])
  let some val := ci.value? | return ([], [])
  let val ← whnf val
  let fn := val.getAppFn
  let args := val.getAppArgs
  if fn.isConstOf ``Spec.Lowering.StateViews.mk && args.size == 2 then
    let ins := (← (← decodeListExpr args[0]!).mapM decodeNatLit?).filterMap id
    let outs := (← (← decodeListExpr args[1]!).mapM decodeNatLit?).filterMap id
    return (ins, outs)
  return ([], [])

private def decodeDivisibleBy (divName : Name) : MetaM (List (String × Nat)) := do
  let env ← getEnv
  let some ci := env.find? divName | return []
  let some val := ci.value? | return []
  let items ← decodeListExpr val
  let mut out : List (String × Nat) := []
  for it in items do
    let it ← whnf it
    if it.isAppOfArity ``Prod.mk 4 then
      let args := it.getAppArgs
      if let (some s, some n) := (← decodeStringLit? args[2]!, ← decodeNatLit? args[3]!) then
        out := out ++ [(s, n)]
  return out

/-- Collect notable constant names referenced inside an expression (for `Pre`/`f_math` classification). -/
private def collectNotableConsts (e : Expr) : List String :=
  let interesting (n : Name) : Bool :=
    let s := n.toString
    s.startsWith "Spec." || s.startsWith "CUDA." || s.startsWith "CuTe." ||
    s.startsWith "Real." || s.startsWith "Finset."
  (e.getUsedConstants.toList.filter interesting |>.map Name.toString).eraseDups

/-- Walk a `KernelSpec` definition body under `lambdaLetTelescope` and inspect `KernelSpec.mk`. -/
private def inspectKernelSpecBody (e : Expr) :
    MetaM (List String × List String × List MetaViewInfo × List MetaViewInfo) := do
  lambdaLetTelescope e fun _ body => do
    let fn := body.getAppFn
    let args := body.getAppArgs
    if fn.isConstOf ``Spec.KernelSpec.mk && args.size ≥ 7 then
      -- KernelSpec.mk {In Out State} Pre f_machine f_math Layout
      let preExpr := args[3]!
      let mathExpr := args[5]!
      let layoutExpr := args[6]!
      let preConsts := collectNotableConsts preExpr
      let mathConsts := collectNotableConsts mathExpr
      let (inViews, outViews) ← inspectLayoutOption layoutExpr
      return (preConsts, mathConsts, inViews, outViews)
    return (collectNotableConsts body, [], [], [])
where
  inspectView (isOut : Bool) (e : Expr) : MetaM MetaViewInfo := do
    let pp ← if e.hasLooseBVars then pure "<expr>" else pure (← ppExpr e).pretty
    let consts := e.getUsedConstants.toList.map Name.toString
    let hasBox := consts.any (fun c => c == "Spec.TensorLayout.withBox" || (c.splitOn "box").length > 1)
    let hasSwz := consts.any (fun c => (c.splitOn "swizzle").length > 1 || (c.splitOn "Swizzle").length > 1)
    let hasLay := (pp.splitOn "layout").length > 1 || consts.any (· == "Spec.TensorLayout.of")
    let tol? : Option String :=
      if consts.contains "Spec.Tolerance.scaled" then some "scaled"
      else if consts.contains "Spec.Tolerance.allclose" then some "allclose"
      else if consts.contains "Spec.Tolerance.intermediate" then some "intermediate"
      else none
    return {
      isOutput := isOut
      varExpr := (pp.take 96).toString.replace "\n" " "
      hasLayout := hasLay
      hasBox := hasBox
      hasSwizzle := hasSwz
      tolerance := tol?
    }
  inspectLayoutOption (e : Expr) : MetaM (List MetaViewInfo × List MetaViewInfo) := do
    if e.hasLooseBVars then return ([], [])
    let e ← whnf e
    if e.isAppOf ``Option.some && e.getAppArgs.size == 2 then
      let lay ← whnf e.getAppArgs[1]!
      let fn := lay.getAppFn
      let args := lay.getAppArgs
      if fn.isConstOf ``Spec.Layout.mk && args.size ≥ 5 then
        let ins ← (← decodeListExpr args[3]!).mapM (inspectView false)
        let outs ← (← decodeListExpr args[4]!).mapM (inspectView true)
        return (ins, outs)
    return ([], [])

/-- Decode one `<entryNamespace>.memSpec` declaration inside the loaded `Environment`. -/
private def decodeMemSpecDecl (loweredModule : String) (memSpecName : Name) : MetaM (Option MetaMemSpec) := do
  let env ← getEnv
  let some ci := env.find? memSpecName | return none
  let some val := ci.value? | return none
  let ns := memSpecName.getPrefix
  let entryNs := ns.toString

  lambdaLetTelescope val fun _ body => do
    let args := body.getAppArgs
    if !body.getAppFn.isConstOf ``Spec.Lowering.MemSpec.of || args.size < 14 then
      return none

    -- MemSpec.of {𝕜} [Field 𝕜] [LinearOrder 𝕜] {Sizes State In Out}
    --   spec(7) params(8) binding(9) block(10) divisibleBy(11) stateViews(12) tensorDescs(13) cluster(14?)
    let specArg := args[7]!
    let blockArg := args[10]!
    let clusterArg? := if args.size > 14 then some args[14]! else none

    let blockShape := (← decodeDim3? blockArg).getD ⟨32, 1, 1⟩
    let clusterShape ← match clusterArg? with
      | some ca => pure ((← decodeDim3? ca).getD ⟨1, 1, 1⟩)
      | none => pure ⟨1, 1, 1⟩

    let specConst? := findSpecConstName specArg
    let specFullName := specConst?.map Name.toString |>.getD ""
    let specShortName := specConst?.map (·.getString!) |>.getD ""
    let specModule :=
      match specConst?.bind (fun n => env.getModuleIdxFor? n) with
      | some midx => (env.header.moduleNames[midx.toNat]!).toString
      | none => specConst?.map (·.getPrefix.toString) |>.getD ""

    -- Decode params
    let paramsTable ←
      match env.find? (ns ++ `params) |>.bind (·.value?) with
      | some pval =>
        let items ← decodeListExpr pval
        pure ((← items.mapM decodeParam?).filterMap id)
      | none => pure []

    let (bindingTable, tmaps, cts, dtypes) ← decodeBindingEntries (ns ++ `binding)
    let divisibleBy ← decodeDivisibleBy (ns ++ `divisibleBy)
    let (stIns, stOuts) ← decodeStateViews (ns ++ `stateViews)
    let sizeFieldTypes ← decodeSizesStructure (ns ++ `Sizes)

    let (preConsts, mathConsts, inViews, outViews) ←
      match specConst?.bind (fun n => env.find? n |>.bind (·.value?)) with
      | some sv => inspectKernelSpecBody sv
      | none => pure ([], [], [], [])

    return some {
      loweredModule := loweredModule
      entryNamespace := entryNs
      specFullName := specFullName
      specShortName := specShortName
      specModule := specModule
      blockShape := blockShape
      clusterShape := clusterShape
      paramsTable := paramsTable
      bindingTable := bindingTable
      tensorMapBindings := tmaps
      compileTimeTable := cts
      dtypeTable := dtypes
      divisibleBy := divisibleBy
      stateInputViews := stIns
      stateOutputViews := stOuts
      sizeFieldTypes := sizeFieldTypes
      specInputViews := inViews
      specOutputViews := outViews
      specPreConstants := preConsts
      specMathConstants := mathConsts
    }

/-- Convert a dotted module string `"Lowered.CUDA..."` into a Lean `Name`. -/
private def parseModuleName (modStr : String) : Name :=
  (modStr.splitOn ".").foldl (init := Name.anonymous) fun acc part =>
    if part.isEmpty then acc else Name.str acc part

/-- Extract all `MemSpec` entries from a compiled official `Lowered.*` module via Lean 4 `MetaM`.
    Requires `LEAN_PATH` to include `proofs/.lake/build/lib/lean`, `specs/.lake/build/lib/lean`,
    and `lean/.lake/build/lib/lean`. -/
def extractMetaMemSpecs (loweredModule : String) (entryFilter? : Option String := none) :
    IO (Except String (List MetaMemSpec)) := do
  try
    let sysroot ← Lean.findSysroot
    Lean.initSearchPath sysroot
    let modName := parseModuleName loweredModule
    let env ← Lean.importModules #[{ module := modName }] {} (trustLevel := 0)
    let some modIdx := env.getModuleIdx? modName
      | return .error s!"Module `{loweredModule}` loaded without module index"
    let modData := env.header.moduleData[modIdx.toNat]!
    let memSpecNames := modData.constNames.toList.filter fun n =>
      match n with
      | .str parent "memSpec" =>
        match entryFilter? with
        | none => true
        | some want => parent.toString == want || (parent.toString.splitOn want).length > 1
      | _ => false
    if memSpecNames.isEmpty then
      return .error s!"No `*.memSpec` declarations found in `{loweredModule}`"
    let coreCtx : Core.Context := {
      fileName := "<MetaExtract>"
      fileMap := FileMap.ofString ""
      maxHeartbeats := 0
    }
    let coreState : Core.State := { env := env }
    let action : MetaM (List MetaMemSpec) := do
      let mut out : List MetaMemSpec := []
      for n in memSpecNames do
        if let some m ← decodeMemSpecDecl loweredModule n then
          out := out ++ [m]
      return out
    let ((res, _), _) ← (action.run {} {}).toIO coreCtx coreState
    return .ok res
  catch e =>
    return .error s!"MetaM extraction failed for `{loweredModule}`: {e}"

/-- Merge kernel-elaborated `MetaMemSpec` ground truth into an `OfficialSpecInfo` (overriding all
    brittle text-parsed parameter/binding/block/size tables with exact `.olean` values). -/
def MetaMemSpec.enrichOfficialSpecInfo (m : MetaMemSpec) (base : OfficialSpecInfo) : OfficialSpecInfo :=
  { base with
    loweredModule := m.loweredModule
    specModule := if m.specModule.isEmpty then base.specModule else m.specModule
    specFullName := if m.specFullName.isEmpty then base.specFullName else m.specFullName
    specShortName := if m.specShortName.isEmpty then base.specShortName else m.specShortName
    entryNamespace := m.entryNamespace
    blockShape := m.blockShape
    paramCount := if m.paramsTable.isEmpty then base.paramCount else m.paramsTable.length
    paramsTable := if m.paramsTable.isEmpty then base.paramsTable else m.paramsTable
    bindingTable := if m.bindingTable.isEmpty then base.bindingTable else m.bindingTable
    tensorMapBindings := if m.tensorMapBindings.isEmpty then base.tensorMapBindings else m.tensorMapBindings
    compileTimeTable := if m.compileTimeTable.isEmpty then base.compileTimeTable else m.compileTimeTable
    dtypeTable := if m.dtypeTable.isEmpty then base.dtypeTable else m.dtypeTable
    sizeFields := if m.sizeFieldTypes.isEmpty then base.sizeFields else m.sizeFieldTypes.map Prod.fst
    sizeFieldTypes := if m.sizeFieldTypes.isEmpty then base.sizeFieldTypes else m.sizeFieldTypes }

/-- Format a human-readable summary of a `MetaMemSpec` extracted via Lean 4 `MetaM`. -/
def MetaMemSpec.formatSummary (m : MetaMemSpec) : String :=
  let szStr := String.intercalate ", " (m.sizeFieldTypes.map fun (k, t) => s!"{k}: {t}")
  let outTols := m.specOutputViews.filterMap (·.tolerance)
  let lines := [
    s!"Lowered Module  : {m.loweredModule}",
    s!"Entry Namespace : {m.entryNamespace}",
    s!"KernelSpec      : {m.specFullName} (from {m.specModule})",
    s!"Block / Cluster : ({m.blockShape.x}, {m.blockShape.y}, {m.blockShape.z}) / ({m.clusterShape.x}, {m.clusterShape.y}, {m.clusterShape.z})",
    s!"Params          : {m.paramsTable.length} PTX params",
    s!"Bindings        : {m.bindingTable.length} scalar/ptr, {m.tensorMapBindings.length} TMA maps, {m.compileTimeTable.length} compileTime, {m.dtypeTable.length} dtypes",
    s!"Sizes           : [{szStr}]",
    s!"State Views     : inputs={m.stateInputViews}, outputs={m.stateOutputViews}",
    s!"DivisibleBy     : {m.divisibleBy.length} constraints",
    s!"Layout Views    : {m.specInputViews.length} inputs, {m.specOutputViews.length} outputs (tolerances={outTols})",
    s!"Pre Constants   : {String.intercalate ", " (m.specPreConstants.take 8)}",
    s!"Math Constants  : {String.intercalate ", " (m.specMathConstants.take 8)}"
  ]
  String.intercalate "\n" lines

end TensorLean.Spec
