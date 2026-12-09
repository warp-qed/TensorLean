import Reconstruct.StmtCert
import TensorLean.Cert.TermEmit
import TensorLean.Cert.GenericFrameEmit
import TensorLean.Spec.Discovery
import TensorLean.Spec.ValHelpers

/-!
# Generic End-to-End Post-Memory Value Proof Synthesizer (`TensorLean.Cert.GenericValEmit`)

Zero kernel-name hardcoding, zero `True := trivial`, zero `rfl` tautologies, zero `sorryAx`,
zero `native_decide`!

Runs `Reconstruct.StmtCert.symExecStmt` directly on compiled PTX `body : Stmt` and synthesizes
a complete, Lean-kernel-verified proof of the **literal official postcondition**:

  `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)`

for every finished multi-CTA execution `g_f` reachable via
`Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f`!

Currently supports (purely structurally from `symExecStmt` + `OfficialSpecInfo`):
1. **`affine1DFBin`**: Any 1D affine FP32 binary elementwise kernel
   `out[i] = a[i] ⊕ b[i]` (`⊕ ∈ {+, -, *}` via `add/sub/mul.rn.f32`, e.g. `vec_add`).
2. **`affine1DFma`**: Any 1D affine FP32 FMA elementwise kernel
   `out[i] = alpha * x[i] + bias` (via `fma.rn.f32`, e.g. `scale_bias`).
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert PtxSem.Symbolic.Reconstruct.PureCert
open PtxSem.Symbolic.Reconstruct.Summary
open TensorLean.Spec TensorLean.Spec.ValHelpers

/-- Helper: check if `haystack` contains `needle`. -/
private def gvStrContains (haystack needle : String) : Bool :=
  (haystack.splitOn needle).length > 1

/-- Determine PTX `Width` from a param byte size (`4 → .w32`, `8 → .w64`, `2 → .w16`, `1 → .w8`). -/
private def paramWidthOfSize : Nat → Option Width
  | 1 => some .w8
  | 2 => some .w16
  | 4 => some .w32
  | 8 => some .w64
  | _ => none

/-- Build a minimal `KernelSummary` (`ntid`, `params`, `isIntParam`) from `OfficialSpecInfo`. -/
def buildSummaryForSymExec (sp : OfficialSpecInfo) : Option (KernelSummary × List (Nat × Width × Bool × String × Nat × Nat × String)) := do
  let mut kparams : List (Nat × Width) := []
  let mut metaRows : List (Nat × Width × Bool × String × Nat × Nat × String) := []
  for ((pName, baseOff, pSz), pIdx) in sp.paramsTable.zipIdx do
    let w ← paramWidthOfSize pSz
    match sp.bindingTable.find? (fun e => e.2.1 == pName && e.2.2.1 == 0) with
    | some (srcVar, _, subOff, tyExpr) =>
      let isInt := !(gvStrContains tyExpr ".float" && !gvStrContains tyExpr ".pointer")
      kparams := kparams ++ [(baseOff + subOff, w)]
      metaRows := metaRows ++ [(baseOff + subOff, w, isInt, srcVar, pIdx, subOff, tyExpr)]
    | none => none
  let intParamTerms : List SymTerm := metaRows.filterMap fun (off, w, isInt, _, _, _, _) =>
    if isInt then some (.var (.param off w)) else none
  let tagWrite : WriteSummary := {
    guard := .const 1
    addr := .const 0
    bytes := 4
    span := 1
    elem := { view := 0, indices := intParamTerms }
    value := .const 0
    reads := []
    writerCta := []
    writerThread := .const 0
  }
  let E : KernelSummary := {
    ntid := sp.blockShape.size
    params := kparams
    writes := [tagWrite]
  }
  some (E, metaRows)

/-- Match `mad.lo(ctaid.x, B, tid)` produced by `symExecStmt` (`sregTermBlock` uses `.var .tid` for 1D blocks). -/
private def matchSymMadIdx (t : SymTerm) (B : Nat) : Option Basic :=
  match t with
  | .app3 (.madLo ⟨bIdx, .w32⟩) (.var (.sreg .ctaidX)) (.const cB) (.var .tid) =>
    if cB == (B : Int) then some bIdx else none
  | .app3 (.madLo ⟨bIdx, .w32⟩) (.const cB) (.var (.sreg .ctaidX)) (.var .tid) =>
    if cB == (B : Int) then some bIdx else none
  | _ => none

/-- Match `idx < N` write guard and underlying `ite` guard produced by `symExecStmt`. -/
private def matchSymLtGuard (g idxTerm : SymTerm) : Option (AffineGuardKind × Nat × SymTerm) :=
  match g with
  | .app1 .pnot inner@(.app2 (.setp .ge ⟨bCmp, .w32⟩) lhs (.var (.param nOff .w32))) =>
    if lhs == idxTerm then some (.pnotGe bCmp, nOff, inner) else none
  | .app1 .pnot inner@(.app2 (.setp .le ⟨bCmp, .w32⟩) (.var (.param nOff .w32)) rhs) =>
    if rhs == idxTerm then some (.pnotLe bCmp, nOff, inner) else none
  | inner@(.app2 (.setp .lt ⟨bCmp, .w32⟩) lhs (.var (.param nOff .w32))) =>
    if lhs == idxTerm then some (.lt bCmp, nOff, inner) else none
  | _ => none

/-- Match `add64(param off .w64, mulWide(idxTerm, 4))`. -/
private def matchSymAffineAddr4 (addr idxTerm : SymTerm) : Option (Nat × Basic × Basic) :=
  match addr with
  | .app2 (.ibin .add ⟨bAdd, .w64⟩) (.var (.param off .w64))
      (.app2 (.mulWide ⟨bMul, .w32⟩) idx (.const 4)) =>
    if idx == idxTerm then some (off, bMul, bAdd) else none
  | .app2 (.ibin .add ⟨bAdd, .w64⟩)
      (.app2 (.mulWide ⟨bMul, .w32⟩) idx (.const 4)) (.var (.param off .w64)) =>
    if idx == idxTerm then some (off, bMul, bAdd) else none
  | _ => none

/-- Lookup `(inputIdx, fieldName, varName, paramIdx, totalOff)` by byte offset for a 1D input tensor. -/
private def lookupInputByOff (sp : OfficialSpecInfo) (off : Nat) (wantLayout : Bool) :
    Option (Nat × String × String × Nat × Nat) := do
  for (inIdx, fld, vName, hasLay) in sp.inputVarItems do
    if hasLay == wantLayout then
      match sp.bindingTable.find? (fun e => e.1 == vName) with
      | some (_, pName, subOff, _) =>
        match sp.paramsTable.zipIdx.find? (fun ((nm, _, _), _) => nm == pName) with
        | some ((_, baseOff, _), pIdx) =>
          if baseOff + subOff == off then
            return (inIdx, fld, vName, pIdx, off)
        | none => pure ()
      | none => pure ()
  none

/-- Lookup `(paramIdx, subOff, totalOff, srcTypeExpr)` for a source variable name. -/
private def lookupVarMeta (sp : OfficialSpecInfo) (varName : String) :
    Option (Nat × Nat × Nat × String) :=
  match sp.bindingTable.find? (fun e => e.1 == varName) with
  | none => none
  | some (_, pName, subOff, tyExpr) =>
    match sp.paramsTable.zipIdx.find? (fun ((nm, _, _), _) => nm == pName) with
    | none => none
    | some ((_, baseOff, _), pIdx) => some (pIdx, subOff, baseOff + subOff, tyExpr)

/-- Structural plan for real end-to-end `SGridStep*` → `MemSpec.post` value proof. -/
inductive GenericValPlan where
  | affine1DFBin
      (blockX       : Nat)
      (bIdx         : Basic)
      (guardKind    : AffineGuardKind)
      (bMul         : Basic)
      (bAdd         : Basic)
      (fop          : FBin)
      (fmods        : FMods)
      (aInIdx       : Nat)
      (aField       : String)
      (aVar         : String)
      (aOff         : Nat)
      (bInIdx       : Nat)
      (bField       : String)
      (bVar         : String)
      (bOff         : Nat)
      (outField     : String)
      (outVar       : String)
      (outOff       : Nat)
      (nVar         : String)
      (nOff         : Nat)
      (sizeField    : String)
      (inputCount   : Nat)
      (sizeInputIdx : Nat)
      (gridInputIdx : Nat)
      (readsSwapped : Bool)
      (paramRows    : List (Nat × Width × Bool × String × Nat × Nat × String))
  | affine1DFma
      (blockX       : Nat)
      (bIdx         : Basic)
      (guardKind    : AffineGuardKind)
      (bMul         : Basic)
      (bAdd         : Basic)
      (fmods        : FMods)
      (xInIdx       : Nat)
      (xField       : String)
      (xVar         : String)
      (xOff         : Nat)
      (alphaInIdx   : Nat)
      (alphaField   : String)
      (alphaVar     : String)
      (alphaOff     : Nat)
      (biasInIdx    : Nat)
      (biasField    : String)
      (biasVar      : String)
      (biasOff      : Nat)
      (outField     : String)
      (outVar       : String)
      (outOff       : Nat)
      (nVar         : String)
      (nOff         : Nat)
      (sizeField    : String)
      (inputCount   : Nat)
      (sizeInputIdx : Nat)
      (gridInputIdx : Nat)
      (paramRows    : List (Nat × Width × Bool × String × Nat × Nat × String))
  | scalar0Fma
      (fmods        : FMods)
      (xInIdx       : Nat)
      (xField       : String)
      (xVar         : String)
      (xOff         : Nat)
      (alphaInIdx   : Nat)
      (alphaField   : String)
      (alphaVar     : String)
      (alphaOff     : Nat)
      (biasInIdx    : Nat)
      (biasField    : String)
      (biasVar      : String)
      (biasOff      : Nat)
      (outField     : String)
      (outVar       : String)
      (outOff       : Nat)
      (inputCount   : Nat)
      (gridInputIdx : Nat)
      (paramRows    : List (Nat × Width × Bool × String × Nat × Nat × String))
  deriving Repr

/-- Purely structural recognition via `Reconstruct.StmtCert.symExecStmt` (ZERO kernel-name hardcoding). -/
def detectGenericVal (body : Stmt) (sp : OfficialSpecInfo) : Option GenericValPlan := do
  if !stmtIsNoCollAsync body then none
  if sp.blockShape.y != 1 || sp.blockShape.z != 1 || sp.blockShape.x == 0 then none
  let B := sp.blockShape.x
  let (E, paramRows) ← buildSummaryForSymExec sp
  let _ := E
  let ps : List ParamSpec := paramRows.map fun (off, w, isInt, _, _, _, _) => (off, w, isInt)
  let res ← pureExecStmtFull sp.blockShape ps initPureRegs0 body
  if !res.stvBases.isEmpty || !res.iteGuards.isEmpty then none
  let outVar ← sp.outVarName
  let outField ← sp.outFieldName
  let gdIdx ← sp.gridInputIdx
  let (_, _, outTotOff, _) ← lookupVarMeta sp outVar
  -- Case C: Single-thread 1-element scalar FMA (in-place or out-of-place), e.g. `scalar_axpy`
  if B == 1 && sp.sizeFieldName.isNone then
    if !(stmtHasAtMostOneStore body).2 then none
    match res.writes with
    | [sw] =>
      if sw.width != .w32 || sw.guard != .const 1 then none
      match sw.addr, sw.val with
      | .var (.param outOff .w64),
        .app3 (.ffma m .f32) (.var (.param alphaOff .w32))
          (.app1 (.initCell .w32) (.var (.param xOff .w64)))
          (.var (.param biasOff .w32)) =>
        if outOff != outTotOff || m.sat != false then none
        if res.reads != [⟨.const 1, .var (.param xOff .w64), .w32⟩] then none
        let (xInIdx, xField, xVar, _, _) ← lookupInputByOff sp xOff true
        let (alphaInIdx, alphaField, alphaVar, _, _) ← lookupInputByOff sp alphaOff false
        let (biasInIdx, biasField, biasVar, _, _) ← lookupInputByOff sp biasOff false
        some (.scalar0Fma m xInIdx xField xVar xOff alphaInIdx alphaField alphaVar alphaOff
          biasInIdx biasField biasVar biasOff outField outVar outOff sp.inputCount gdIdx paramRows)
      | _, _ => none
    | _ => none
  else
  let nVar ← sp.sizeVarName
  let sf ← sp.sizeFieldName
  let szIdx ← sp.sizeInputIdx
  let (_, _, nTotOff, _) ← lookupVarMeta sp nVar
  match res.writes with
  | [sw] =>
    if sw.width != .w32 then none
    let (outOff, bIdx, bMul, bAdd, idxTerm) ←
      match sw.addr with
      | .app2 (.ibin .add ⟨bAdd, .w64⟩) (.var (.param o .w64))
          (.app2 (.mulWide ⟨bMul, .w32⟩) idx (.const 4)) =>
        match matchSymMadIdx idx B with
        | some bIdx => some (o, bIdx, bMul, bAdd, idx)
        | none => none
      | _ => none
    if outOff != outTotOff then none
    let (gKind, nOff, _) ← matchSymLtGuard sw.guard idxTerm
    if nOff != nTotOff then none
    -- Case A: `fbin op m .f32 (initCell .w32 addrA) (initCell .w32 addrB)`
    match sw.val with
    | .app2 (.fbin op m .f32) (.app1 (.initCell .w32) addrA) (.app1 (.initCell .w32) addrB) =>
      if m.sat != false then none
      if !(op == .add || op == .sub || op == .mul) then none
      let (aOff, bMulA, bAddA) ← matchSymAffineAddr4 addrA idxTerm
      let (bOff, bMulB, bAddB) ← matchSymAffineAddr4 addrB idxTerm
      if bMulA != bMul || bAddA != bAdd || bMulB != bMul || bAddB != bAdd then none
      let (aInIdx, aField, aVar, _, _) ← lookupInputByOff sp aOff true
      let (bInIdx, bField, bVar, _, _) ← lookupInputByOff sp bOff true
      let readsSwapped ←
        if res.reads == [⟨sw.guard, addrA, .w32⟩, ⟨sw.guard, addrB, .w32⟩] then some false
        else if res.reads == [⟨sw.guard, addrB, .w32⟩, ⟨sw.guard, addrA, .w32⟩] then some true
        else none
      some (.affine1DFBin B bIdx gKind bMul bAdd op m
        aInIdx aField aVar aOff bInIdx bField bVar bOff
        outField outVar outOff nVar nOff sf sp.inputCount szIdx gdIdx readsSwapped paramRows)
    -- Case B: `ffma m .f32 (param alphaOff .w32) (initCell .w32 addrX) (param biasOff .w32)`
    | .app3 (.ffma m .f32) (.var (.param alphaOff .w32)) (.app1 (.initCell .w32) addrX) (.var (.param biasOff .w32)) =>
      if m.sat != false then none
      let (xOff, bMulX, bAddX) ← matchSymAffineAddr4 addrX idxTerm
      if bMulX != bMul || bAddX != bAdd then none
      let (xInIdx, xField, xVar, _, _) ← lookupInputByOff sp xOff true
      let (alphaInIdx, alphaField, alphaVar, _, _) ← lookupInputByOff sp alphaOff false
      let (biasInIdx, biasField, biasVar, _, _) ← lookupInputByOff sp biasOff false
      if res.reads != [⟨sw.guard, addrX, .w32⟩] then none
      some (.affine1DFma B bIdx gKind bMul bAdd m
        xInIdx xField xVar xOff alphaInIdx alphaField alphaVar alphaOff
        biasInIdx biasField biasVar biasOff
        outField outVar outOff nVar nOff sf sp.inputCount szIdx gdIdx paramRows)
    | _ => none
  | _ => none

private def emitFModsExpr (m : FMods) : String :=
  let rndStr := match m.rnd with
    | none => "none"
    | some .rn => "some .rn"
    | some .rz => "some .rz"
    | some .rm => "some .rm"
    | some .rp => "some .rp"
  s!"\{ rnd := {rndStr}, ftz := {m.ftz}, sat := {m.sat} }"

private def emitFBinOp : FBin → String × String
  | .add => (".add", "TensorLean.Spec.ValHelpers.evalVal_fbin_add_f32")
  | .sub => (".sub", "TensorLean.Spec.ValHelpers.evalVal_fbin_sub_f32")
  | .mul => (".mul", "TensorLean.Spec.ValHelpers.evalVal_fbin_mul_f32")
  | _ => (".add", "TensorLean.Spec.ValHelpers.evalVal_fbin_add_f32")

private def buildNamedInputsRcases (total : Nat) (named : List (Nat × String)) : String :=
  let names := (List.range total).map fun i =>
    match named.find? (fun p => p.1 == i) with
    | some (_, nm) => nm
    | none => "_"
  "⟨" ++ String.intercalate ", " names ++ "⟩"

/-- Emit `summaryE : KernelSummary`, `paramSpecs : List ParamSpec`, `paramSpecs_valid`,
    and `summary_launchFits : summaryE.LaunchFits ⟨B, 1, 1⟩ L`. -/
private def emitSummaryAndLaunchFits (B : Nat) (paramRows : List (Nat × Width × Bool × String × Nat × Nat × String)) :
    List String :=
  let paramPairs := paramRows.map fun (off, w, _, _, _, _, _) => s!"({off}, {emitWidth w})"
  let paramSpecItems := paramRows.map fun (off, w, isInt, _, _, _, _) => s!"({off}, {emitWidth w}, {isInt})"
  let intTerms := paramRows.filterMap fun (off, w, isInt, _, _, _, _) =>
    if isInt then some s!"SymTerm.var (.param {off} {emitWidth w})" else none
  let mkBranch (ind : String) (off : Nat) (w : Width) (isInt : Bool) (srcVar : String) (pIdx subOff : Nat) (tyExpr : String) : List String :=
    let wStr := emitWidth w
    if isInt then
      [ s!"{ind}subst hp",
        s!"{ind}have hf := TensorLean.Spec.ValHelpers.cuda_param_fits_gen hL {reprStr srcVar}",
        s!"{ind}  (params[{pIdx}]'(by decide)) {subOff} ({tyExpr}) {wStr} rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
        s!"{ind}have hoff : (params[{pIdx}]'(by decide)).offset + {subOff} = {off} := rfl",
        s!"{ind}rw [hoff] at hf; exact Or.inl hf" ]
    else
      [ s!"{ind}subst hp",
        s!"{ind}have hf := TensorLean.Spec.ValHelpers.cuda_param_float_gen hL {reprStr srcVar}",
        s!"{ind}  (params[{pIdx}]'(by decide)) {subOff} .fp32 {wStr} rfl (List.getElem_mem _) rfl",
        s!"{ind}have hoff : (params[{pIdx}]'(by decide)).offset + {subOff} = {off} := rfl",
        s!"{ind}rw [hoff] at hf; obtain ⟨x, hx⟩ := hf",
        s!"{ind}exact Or.inr ⟨by decide, .fp32, x, hx⟩" ]
  let rec buildCases : List (Nat × Width × Bool × String × Nat × Nat × String) → List String
    | [] => []
    | [(off, w, isInt, srcVar, pIdx, subOff, tyExpr)] =>
      mkBranch "  " off w isInt srcVar pIdx subOff tyExpr
    | (off, w, isInt, srcVar, pIdx, subOff, tyExpr) :: rest =>
      let body := mkBranch "    " off w isInt srcVar pIdx subOff tyExpr
      let headWithDot := match body with
        | first :: tail => ("  · " ++ (first.drop 4).toString) :: tail
        | [] => []
      ["  rcases hp with hp | hp"] ++ headWithDot ++ buildCases rest
  [ "private def summaryE : KernelSummary := {",
    s!"  ntid := {B}",
    s!"  params := [{String.intercalate ", " paramPairs}]",
    "  writes := [{ guard := .const 1, addr := .const 0, bytes := 4, span := 1,",
    s!"               elem := \{ view := 0, indices := [{String.intercalate ", " intTerms}] },",
    "               value := .const 0, reads := [], writerCta := [], writerThread := .const 0 }]",
    "}",
    "",
    s!"private def paramSpecs : List ParamSpec := [{String.intercalate ", " paramSpecItems}]",
    "",
    "private theorem paramSpecs_valid : ParamSpecsValid summaryE paramSpecs :=",
    "  paramSpecsValid_of_check (by decide)",
    "",
    "private theorem summary_launchFits {L : Launch 𝕜} (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L) :",
    s!"    summaryE.LaunchFits ⟨{B}, 1, 1⟩ L := by",
    "  refine ⟨hL.1, by simp [summaryE, Dim3.size], hL.2.1, hL.2.2.1, hL.2.2.2.1, ?_⟩",
    "  intro p hp",
    "  simp only [summaryE, List.mem_cons, List.not_mem_nil, or_false] at hp"
  ] ++ buildCases paramRows

/-- Emit a COMPLETE, standalone `Functional.lean` proving literal
    `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)` directly over `SGridStep*`! -/
def emitGenericFunctionalCertificate (ptxSrc entryName nsPrefix : String) (sp : OfficialSpecInfo)
    (plan : GenericValPlan) : String :=
  let specImports :=
    if sp.loweredModule == "UserSpec" then ["import UserSpec"]
    else [s!"import {sp.loweredModule}"]
  let openSpec :=
    if sp.specModule == "UserSpec" then []
    else [s!"open {sp.specModule} ({sp.specShortName})"]
  let header := [
    "import Reconstruct.StmtElab",
    "import Reconstruct.PureCert",
    "import Reconstruct.SummaryTactic",
    "import TensorLean.Spec.ConcreteHelpers",
    "import TensorLean.Spec.ValHelpers",
    "import TensorLean.Spec.TerminationVal"
  ] ++ specImports ++ [
    "",
    s!"/-! Auto-generated standalone Total End-to-End Functional & Termination certificate for `{entryName}`.",
    "Proves BOTH operational multi-CTA `SGridStep*` termination AND literal",
    "`(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)` directly over concrete `SGridStep*` execution.",
    "Zero `True := trivial`, zero `rfl` spec tautology, zero `sorryAx`, zero `native_decide`. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedSimpArgs false",
    "set_option linter.unusedVariables false",
    "set_option maxHeartbeats 16000000",
    "set_option maxRecDepth 400000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal Frontend",
    "open PtxSem.Symbolic.Reconstruct.PureCert",
    "open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert PtxSem.Symbolic.Reconstruct.PureCert",
    "open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.Summary",
    "open PtxSem.Symbolic.Reconstruct.StructuralCert PtxSem.Symbolic.Reconstruct.SummaryTactic",
    "open TensorLean.Spec.TerminationVal",
    "open Spec Spec.Lowering Spec.Numerics",
    s!"open {sp.entryNamespace}"
  ] ++ openSpec ++ [
    "",
    s!"namespace {nsPrefix}.Functional",
    "",
    s!"def ptx : String := {reprStr ptxSrc}",
    "",
    s!"def body : Stmt := stmt_of% ptx {reprStr entryName}",
    ""
  ]

  let bodyLines : List String := match plan with
  | .affine1DFBin B bIdx gKind bMul bAdd fop fmods
      aInIdx aField aVar aOff bInIdx bField bVar bOff
      outField outVar outOff nVar nOff sizeField inputCount szIdx gdIdx readsSwapped paramRows =>
    let bIdxStr := emitBasic bIdx
    let bMulStr := emitBasic bMul
    let bAddStr := emitBasic bAdd
    let (fopStr, fopLemma) := emitFBinOp fop
    let fmodsStr := emitFModsExpr fmods
    let (iteExpr, pcExpr, guardLemma, iteEvalExpr) := match gKind with
      | .pnotGe bCmp =>
        (s!"SymTerm.app2 (.setp .ge ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "SymTerm.app1 .pnot expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_ge32",
         s!"if idx < sz₀.{sizeField} then false else true")
      | .pnotLe bCmp =>
        (s!"SymTerm.app2 (.setp .le ⟨{emitBasic bCmp}, .w32⟩) (.var (.param {nOff} .w32)) tidxTerm",
         "SymTerm.app1 .pnot expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_le32",
         s!"if idx < sz₀.{sizeField} then false else true")
      | .lt bCmp =>
        (s!"SymTerm.app2 (.setp .lt ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_setp_lt32",
         s!"if idx < sz₀.{sizeField} then true else false")
    let _ := iteEvalExpr
    let _ := iteExpr
    let _ := match gKind with | .lt _ => false | _ => true
    let readsMatch :=
      if readsSwapped then
        "      | [rB, rA] => rB.width == .w32 && rA.width == .w32 && symTermEq rB.guard expectedGuard && symTermEq rA.guard expectedGuard && symTermEq rB.addr expectedAddrB && symTermEq rA.addr expectedAddrA"
      else
        "      | [rA, rB] => rA.width == .w32 && rB.width == .w32 && symTermEq rA.guard expectedGuard && symTermEq rB.guard expectedGuard && symTermEq rA.addr expectedAddrA && symTermEq rB.addr expectedAddrB"
    let rcasesIn := buildNamedInputsRcases inputCount [(aInIdx, "hA_in"), (bInIdx, "hB_in"), (szIdx, "hN_in"), (gdIdx, "hG_in")]
    let aPIdx := (paramRows.find? (fun r => r.1 == aOff)).map (·.2.2.2.2.1) |>.getD 0
    let bPIdx := (paramRows.find? (fun r => r.1 == bOff)).map (·.2.2.2.2.1) |>.getD 1
    let outPIdx := (paramRows.find? (fun r => r.1 == outOff)).map (·.2.2.2.2.1) |>.getD 2
    let nPIdx := (paramRows.find? (fun r => r.1 == nOff)).map (·.2.2.2.2.1) |>.getD 3
    -- Cleanly emit `eval_a_addr`, `eval_b_addr`, `eval_out_addr` individually so `lowered_simp` closes each in 1 line!
    [ "private def tidxTerm : SymTerm :=",
      s!"  SymTerm.app3 (.madLo ⟨{bIdxStr}, .w32⟩) (.var (.sreg .ctaidX)) (.const {B}) (.var .tid)",
      "",
      "private def expectedIteGuard : SymTerm :=",
      s!"  {iteExpr}",
      "",
      "private def expectedGuard : SymTerm :=",
      s!"  {pcExpr}",
      "",
      "private def expectedTermGuard : SymTerm :=",
      "  SymTerm.app2 (.pbin .and) (.const 1) expectedGuard",
      "",
      "private def expectedAddrA : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩) (.var (.param {aOff} .w64)) (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const 4))",
      "",
      "private def expectedAddrB : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩) (.var (.param {bOff} .w64)) (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const 4))",
      "",
      "private def expectedAddrOut : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩) (.var (.param {outOff} .w64)) (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const 4))",
      "",
      "private def expectedVal : SymTerm :=",
      s!"  SymTerm.app2 (.fbin {fopStr} {fmodsStr} .f32) (.app1 (.initCell .w32) expectedAddrA) (.app1 (.initCell .w32) expectedAddrB)",
      "",
      "private def expectedWrite : SymGlobalWrite :=",
      "  ⟨expectedGuard, expectedAddrOut, .w32, expectedVal⟩",
      ""
    ] ++ [
      "section EndToEndPostProof",
      "variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "  [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
      ""
    ] ++ emitSummaryAndLaunchFits B paramRows ++ [
      "",
      "private def checkSymExec : Option PureExecResult → Bool",
      "  | some res =>",
      "    res.stvBases.isEmpty &&",
      "    res.iteGuards.isEmpty &&",
      "    (match res.writes with | [sw] => sw.width == .w32 && symTermEq sw.guard expectedGuard && symTermEq sw.addr expectedAddrOut && symTermEq sw.val expectedVal | _ => false) &&",
      "    (match res.reads with",
      readsMatch,
      "      | _ => false)",
      "  | none => false",
      "",
      "private theorem body_noCollAsync : stmtIsNoCollAsync body = true := by rfl",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkSymExec_eq :",
      s!"    checkSymExec (TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨{B}, 1, 1⟩ paramSpecs initPureRegs0 body) = true := by rfl",
      "",
      "private def checkTermExec : Option SimpleF32Res → Bool",
      "  | some res =>",
      "    res.reads.all (fun r => symTermEq r.1 expectedTermGuard && (symTermEq r.2 expectedAddrA || symTermEq r.2 expectedAddrB)) &&",
      "    res.writes.all (fun w => symTermEq w.1 expectedTermGuard && symTermEq w.2 expectedAddrOut)",
      "  | none => false",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkTermExec_eq :",
      s!"    checkTermExec (pureSimpleF32Total ⟨{B}, 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body) = true := by rfl",
      "",
      "private theorem eval_a_addr {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (ha : MemRead.intAt? L.param {aOff} .w64 = some (paramInt L {aOff} .w64)) (k : ℕ) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr aVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {aOff} .w64 + (k : ℤ) * 4) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, ha]",
      "",
      "private theorem eval_b_addr {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (hb : MemRead.intAt? L.param {bOff} .w64 = some (paramInt L {bOff} .w64)) (k : ℕ) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr bVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {bOff} .w64 + (k : ℤ) * 4) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hb]",
      "",
      "private theorem eval_out_addr {M : Type} [MemRead M 𝕜] {L : Launch 𝕜} {M₀ : M}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) (k : ℕ) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr outVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64 + (k : ℤ) * 4) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "",
      "private structure PreFacts (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : Sizes) (i : (memSpec (𝕜 := 𝕜)).In sz) : Prop where",
      s!"  hloadA : L.param.load {aOff} .w64 = some (.int (paramInt L {aOff} .w64))",
      s!"  hintA  : MemRead.intAt? L.param {aOff} .w64 = some (paramInt L {aOff} .w64)",
      s!"  ha_0   : 0 ≤ paramInt L {aOff} .w64",
      s!"  ha_lt  : paramInt L {aOff} .w64 < 2 ^ 64",
      s!"  hloadB : L.param.load {bOff} .w64 = some (.int (paramInt L {bOff} .w64))",
      s!"  hintB  : MemRead.intAt? L.param {bOff} .w64 = some (paramInt L {bOff} .w64)",
      s!"  hb_0   : 0 ≤ paramInt L {bOff} .w64",
      s!"  hb_lt  : paramInt L {bOff} .w64 < 2 ^ 64",
      s!"  hloadO : L.param.load {outOff} .w64 = some (.int (paramInt L {outOff} .w64))",
      s!"  hintO  : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)",
      s!"  ho_0   : 0 ≤ paramInt L {outOff} .w64",
      s!"  ho_lt  : paramInt L {outOff} .w64 < 2 ^ 64",
      s!"  hloadN : L.param.load {nOff} .w32 = some (.int (paramInt L {nOff} .w32))",
      s!"  hN_eq  : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ)",
      s!"  hN_lt  : sz.{sizeField} < 2 ^ 31",
      s!"  hgx    : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B}",
      "  hgy    : L.nctaid.y = 1",
      "  hgz    : L.nctaid.z = 1",
      s!"  hA_ld  : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {aOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"    M₀.load (paramInt L {aOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{aField}[k] : 𝕜) : ExtReal 𝕜))",
      s!"  hB_ld  : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {bOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"    M₀.load (paramInt L {bOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{bField}[k] : 𝕜) : ExtReal 𝕜))",
      "",
      "private theorem extract_pre_facts {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes}",
      "    {s : (memSpec (𝕜 := 𝕜)).State sz} {i : (memSpec (𝕜 := 𝕜)).In sz}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hpre : (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀) :",
      "    PreFacts L M₀ sz i := by",
      s!"  have hpA := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr aVar} (params[{aPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpB := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr bVar} (params[{bPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpO := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr outVar} (params[{outPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpN := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr nVar} (params[{nPIdx}]'(by decide)) 0 (.int .w32 true) .w32 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hoA : (params[{aPIdx}]'(by decide)).offset + 0 = {aOff} := rfl; rw [hoA] at hpA",
      s!"  have hoB : (params[{bPIdx}]'(by decide)).offset + 0 = {bOff} := rfl; rw [hoB] at hpB",
      s!"  have hoO : (params[{outPIdx}]'(by decide)).offset + 0 = {outOff} := rfl; rw [hoO] at hpO",
      s!"  have hoN : (params[{nPIdx}]'(by decide)).offset + 0 = {nOff} := rfl; rw [hoN] at hpN",
      s!"  dsimp only [LoweredSpec.of, MemSpec.of, memSpec, {sp.specShortName}, Spec.Lowering.lower] at hpre",
      "  rcases hpre with ⟨_, hLow⟩",
      "  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow",
      s!"  rcases hLow with {rcasesIn}",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hpN.2.1] at hN_in hG_in",
      s!"  have hN_signed : signedBits .w32 (paramInt L {nOff} .w32) = (sz.{sizeField} : ℤ) := by omega",
      s!"  have hN_eq : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ) ∧ sz.{sizeField} < 2 ^ 31 := by",
      s!"    have hnn : 0 ≤ signedBits .w32 (paramInt L {nOff} .w32) := by omega",
      "    have ⟨hlt, hs⟩ := (signedBits_nonneg_iff_of_fits hpN.2.2.1 hpN.2.2.2).mp hnn",
      "    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩",
      "  rw [hN_signed] at hG_in",
      s!"  have hgx : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B} := by",
      "    have h1 := hG_in.1; rw [Int.tdiv_eq_ediv_of_nonneg (by omega)] at h1; omega",
      "  have hgy : L.nctaid.y = 1 := by omega",
      "  have hgz : L.nctaid.z = 1 := by omega",
      s!"  have hA_ld : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {aOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"      M₀.load (paramInt L {aOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{aField}[k] : 𝕜) : ExtReal 𝕜)) := by",
      "    intro k",
      "    have hk := hA_in ⟨k, ()⟩",
      "    simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none] at hk",
      "    dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor, memSpec, MemSpec.of] at hk",
      "    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte] at hk",
      "    rw [eval_a_addr (M₀ := M₀) hpA.2.1 k.val] at hk",
      "    dsimp only [deref] at hk",
      "    exact load_of_same_float (f := .fp32) (w := .w32) rfl hk",
      s!"  have hB_ld : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {bOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"      M₀.load (paramInt L {bOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{bField}[k] : 𝕜) : ExtReal 𝕜)) := by",
      "    intro k",
      "    have hk := hB_in ⟨k, ()⟩",
      "    simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none] at hk",
      "    dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor, memSpec, MemSpec.of] at hk",
      "    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte] at hk",
      "    rw [eval_b_addr (M₀ := M₀) hpB.2.1 k.val] at hk",
      "    dsimp only [deref] at hk",
      "    exact load_of_same_float (f := .fp32) (w := .w32) rfl hk",
      "  exact ⟨hpA.1, hpA.2.1, hpA.2.2.1, hpA.2.2.2, hpB.1, hpB.2.1, hpB.2.2.1, hpB.2.2.2,",
      "    hpO.1, hpO.2.1, hpO.2.2.1, hpO.2.2.2, hpN.1, hN_eq.1, hN_eq.2, hgx, hgy, hgz, hA_ld, hB_ld⟩",
      "",
      s!"private theorem functional_core \{L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true)) :",
      s!"    (∀ \{g_f : SGridConfig 𝕜 L.nctaid.size {B}},",
      "      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f →",
      "      g_f.Finished →",
      "      (memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)) ∧",
      s!"    (paramInt L {aOff} .w64 % 4 = 0 → paramInt L {bOff} .w64 % 4 = 0 →",
      s!"      ∃ g_f : SGridConfig 𝕜 L.nctaid.size {B},",
      "        Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished) := by",
      "  have hSp' := hSp; dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'",
      "  have F₀ := extract_pre_facts hL hpre₀",
      "  have hLaunch := summary_launchFits hL",
      "  have hmem₀ := hall sz₀ s₀ i₀ hpre₀",
      s!"  cases hsym : TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨{B}, 1, 1⟩ paramSpecs initPureRegs0 body with",
      "  | none => have h := checkSymExec_eq; rw [hsym] at h; simp [checkSymExec] at h",
      "  | some res =>",
      "    have hchk := checkSymExec_eq; rw [hsym] at hchk",
      "    simp only [checkSymExec, Bool.and_eq_true, List.isEmpty_iff] at hchk",
      "    obtain ⟨⟨⟨hstv_nil, hite_eq⟩, hw_chk⟩, hr_chk⟩ := hchk",
      "    cases hw_eq : res.writes with",
      "    | nil => simp [hw_eq] at hw_chk",
      "    | cons sw0 swRest =>",
      "      cases swRest with",
      "      | cons _ _ => simp [hw_eq] at hw_chk",
      "      | nil =>",
      "        simp only [hw_eq, Bool.and_eq_true, beq_iff_eq] at hw_chk",
      "        obtain ⟨⟨⟨hsw_w, hsw_g⟩, hsw_a⟩, hsw_v⟩ := hw_chk",
      "        have hsw_eq : sw0 = expectedWrite := by",
      "          cases sw0",
      "          simp only [expectedWrite, SymGlobalWrite.mk.injEq]",
      "          exact ⟨(symTermEq_iff _ _).mp hsw_g, (symTermEq_iff _ _).mp hsw_a, hsw_w, (symTermEq_iff _ _).mp hsw_v⟩",
      "        subst hsw_eq",
      "        cases hr_eq : res.reads with",
      "        | nil => simp [hr_eq] at hr_chk",
      "        | cons r0 hrRest =>",
      "          cases hrRest with",
      "          | nil => simp [hr_eq] at hr_chk",
      "          | cons r1 hrRest2 =>",
      "            cases hrRest2 with",
      "            | cons _ _ => simp [hr_eq] at hr_chk",
      "            | nil =>",
      "              simp only [hr_eq, Bool.and_eq_true, beq_iff_eq] at hr_chk",
      "              obtain ⟨⟨⟨⟨⟨hr0w, hr1w⟩, hr0g⟩, hr1g⟩, hr0a⟩, hr1a⟩ := hr_chk",
      s!"              have hr0_eq : r0 = ⟨expectedGuard, {if readsSwapped then "expectedAddrB" else "expectedAddrA"}, .w32⟩ := by",
      "                cases r0; simp only [SymGlobalRead.mk.injEq]",
      "                exact ⟨(symTermEq_iff _ _).mp hr0g, (symTermEq_iff _ _).mp hr0a, hr0w⟩",
      s!"              have hr1_eq : r1 = ⟨expectedGuard, {if readsSwapped then "expectedAddrA" else "expectedAddrB"}, .w32⟩ := by",
      "                cases r1; simp only [SymGlobalRead.mk.injEq]",
      "                exact ⟨(symTermEq_iff _ _).mp hr1g, (symTermEq_iff _ _).mp hr1a, hr1w⟩",
      "              subst hr0_eq; subst hr1_eq",
      "              -- Per-thread evaluation helpers for `tidxTerm`, `expectedGuard`, `expectedAddrA/B/Out`",
      s!"              have htidx_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  let cx := (L.nctaid.pos c.val).x; let tx := i.val",
      s!"                  cx * {B} + tx < 2 ^ 31 ∧",
      s!"                  tidxTerm.eval (envIntOf (gridEnvV L {B} c i)) = some ((cx * {B} + tx : ℕ) : ℤ) := by",
      "                intro c i; dsimp only",
      "                have hcx_lt : (L.nctaid.pos c.val).x < L.nctaid.x := (dim3_pos_lt c.isLt).1",
      s!"                have hcx_mul : (L.nctaid.pos c.val).x * {B} < sz₀.{sizeField} := by",
      s!"                  have h1 : (L.nctaid.pos c.val).x < (sz₀.{sizeField} + {B - 1}) / {B} := F₀.hgx ▸ hcx_lt; omega",
      s!"                have htx_lt : i.val < {B} := i.isLt",
      s!"                have hlt31 : (L.nctaid.pos c.val).x * {B} + i.val < 2 ^ 31 := by have := F₀.hN_lt; omega",
      "                refine ⟨hlt31, TensorLean.Spec.ValHelpers.eval_madLo32_linear_tid",
      s!"                  (B := {B}) (cx := (L.nctaid.pos c.val).x) (tx := i.val)",
      s!"                  (TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_ctaidX c i)",
      s!"                  (TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_tid c i)",
      "                  (by omega) (by decide) (by omega) (by omega)⟩",
      s!"              have hguard_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  expectedGuard.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                    some (.int (if (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} then 1 else 0)) := by",
      "                intro c i",
      "                obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"                have hEnvN : envIntOf (gridEnvV L {B} c i) (.param {nOff} .w32) = some (sz₀.{sizeField} : ℤ) := by",
      s!"                  rw [TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadN, F₀.hN_eq]",
      "                exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf",
      s!"                  ({guardLemma} htidx hEnvN hlt31 F₀.hN_lt)",
      s!"              have hite_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  ∀ g ∈ res.iteGuards, ∃ b : Bool, g.evalVal (gridEnvV L {B} c i) M₀ = some (.int (if b then 1 else 0)) := by",
      "                intro _ _ _ hg; rw [hite_eq] at hg; cases hg",
      -- Address evaluation helpers for A, B, Out when idx < N
      s!"              have haddrA_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} →",
      s!"                  expectedAddrA.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                    some (.int (paramInt L {aOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4)) := by",
      "                intro c i hlt",
      "                obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"                have hinM := (hmem₀.1 _ rfl).1 _ (List.Mem.head _) _ rfl ⟨⟨(L.nctaid.pos c.val).x * {B} + i.val, hlt⟩, ()⟩ _ _ .w32 (eval_a_addr (M₀ := M₀) F₀.hintA _) rfl",
      s!"                have h64_hi : paramInt L {aOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      s!"                have hbn : ((paramInt L {aOff} .w64).toNat : ℤ) = paramInt L {aOff} .w64 := Int.toNat_of_nonneg F₀.ha_0",
      s!"                have hEnvA : envIntOf (gridEnvV L {B} c i) (.param {aOff} .w64) = some ((paramInt L {aOff} .w64).toNat : ℤ) := by",
      s!"                  rw [hbn]; exact TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadA",
      s!"                have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {aOff})",
      s!"                  (base := (paramInt L {aOff} .w64).toNat) (idx := (L.nctaid.pos c.val).x * {B} + i.val) (elemBytes := 4)",
      "                  hEnvA htidx hlt31 (by decide) (by rw [hbn]; exact F₀.ha_lt) (by rw [hbn]; exact h64_hi)",
      "                rw [hbn] at hev; exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf hev",
      s!"              have haddrB_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} →",
      s!"                  expectedAddrB.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                    some (.int (paramInt L {bOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4)) := by",
      "                intro c i hlt",
      "                obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"                have hinM := (hmem₀.1 _ rfl).1 _ (List.Mem.tail _ (List.Mem.head _)) _ rfl ⟨⟨(L.nctaid.pos c.val).x * {B} + i.val, hlt⟩, ()⟩ _ _ .w32 (eval_b_addr (M₀ := M₀) F₀.hintB _) rfl",
      s!"                have h64_hi : paramInt L {bOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      s!"                have hbn : ((paramInt L {bOff} .w64).toNat : ℤ) = paramInt L {bOff} .w64 := Int.toNat_of_nonneg F₀.hb_0",
      s!"                have hEnvB : envIntOf (gridEnvV L {B} c i) (.param {bOff} .w64) = some ((paramInt L {bOff} .w64).toNat : ℤ) := by",
      s!"                  rw [hbn]; exact TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadB",
      s!"                have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {bOff})",
      s!"                  (base := (paramInt L {bOff} .w64).toNat) (idx := (L.nctaid.pos c.val).x * {B} + i.val) (elemBytes := 4)",
      "                  hEnvB htidx hlt31 (by decide) (by rw [hbn]; exact F₀.hb_lt) (by rw [hbn]; exact h64_hi)",
      "                rw [hbn] at hev; exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf hev",
      s!"              have haddrO_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                  (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} →",
      s!"                  expectedAddrOut.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                    some (.int (paramInt L {outOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4)) := by",
      "                intro c i hlt",
      "                obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"                have hinM := (hmem₀.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨⟨(L.nctaid.pos c.val).x * {B} + i.val, hlt⟩, ()⟩ _ _ .w32 (eval_out_addr (M₀ := M₀) F₀.hintO _) rfl",
      s!"                have h64_hi : paramInt L {outOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      s!"                have hbn : ((paramInt L {outOff} .w64).toNat : ℤ) = paramInt L {outOff} .w64 := Int.toNat_of_nonneg F₀.ho_0",
      s!"                have hEnvO : envIntOf (gridEnvV L {B} c i) (.param {outOff} .w64) = some ((paramInt L {outOff} .w64).toNat : ℤ) := by",
      s!"                  rw [hbn]; exact TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadO",
      s!"                have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {outOff})",
      s!"                  (base := (paramInt L {outOff} .w64).toNat) (idx := (L.nctaid.pos c.val).x * {B} + i.val) (elemBytes := 4)",
      "                  hEnvO htidx hlt31 (by decide) (by rw [hbn]; exact F₀.ho_lt) (by rw [hbn]; exact h64_hi)",
      "                rw [hbn] at hev; exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf hev",
      -- Discharge `hfitM0`
      s!"              have hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin {B}) a_r w_r,",
      s!"                  readsFootprint (gridEnvV L {B} c i) M₀ res.reads a_r w_r →",
      "                  ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r := by",
      "                intro c i a_r w_r ⟨sr, hsr_mem, hsr_g, hsr_a, hsr_w, _⟩ v hv",
      "                rw [hr_eq] at hsr_mem",
      "                simp only [List.mem_cons, List.not_mem_nil, or_false] at hsr_mem",
      "                have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                  rcases hsr_mem with rfl | rfl <;>",
      "                  · have hg := hguard_all c i; rw [hg] at hsr_g; by_contra hge; simp [hge] at hsr_g",
      "                rcases hsr_mem with rfl | rfl",
      "                · subst hsr_w",
      s!"                  have ha := {if readsSwapped then "haddrB_all" else "haddrA_all"} c i hlt",
      "                  rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"                  have hld := (F₀.{if readsSwapped then "hB_ld" else "hA_ld"} ⟨_, hlt⟩).2",
      "                  have har : (paramInt L " ++ s!"{if readsSwapped then bOff else aOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4).toNat = a_r := by omega",
      "                  rw [har] at hld; exact TensorLean.Spec.ValHelpers.load_fp32_intFits hld v hv",
      "                · subst hsr_w",
      s!"                  have ha := {if readsSwapped then "haddrA_all" else "haddrB_all"} c i hlt",
      "                  rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"                  have hld := (F₀.{if readsSwapped then "hA_ld" else "hB_ld"} ⟨_, hlt⟩).2",
      "                  have har : (paramInt L " ++ s!"{if readsSwapped then aOff else bOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4).toNat = a_r := by omega",
      "                  rw [har] at hld; exact TensorLean.Spec.ValHelpers.load_fp32_intFits hld v hv",
      -- Discharge `hstv`
      s!"              have hstv : ∀ (c : Fin L.nctaid.size) (i : Fin {B}) b, b ∈ res.stvBases →",
      s!"                  ∀ p : Nat, b.addr.evalVal (gridEnvV L {B} c i) M₀ = some (.int p) →",
      "                  p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64 := by",
      "                intro _ _ b hb; rw [hstv_nil] at hb; cases hb",
      -- Discharge `GridReadsSeeInitial`
      s!"              have hrsi : GridReadsSeeInitial M₀ (gridEnvV L {B}) (fun _ _ => res.writes)",
      s!"                  (fun c i => readsFootprint (gridEnvV L {B} c i) M₀ res.reads) := by",
      "                intro c₁ i₁ sw a_w hsw hrun_w c₂ i₂ a_r w_r ⟨sr, hsr_mem, hsr_g, hsr_a, hsr_w, _⟩",
      "                rw [hw_eq, List.mem_singleton] at hsw; subst hsw",
      "                have hlt₁ : (L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val < sz₀." ++ sizeField ++ " := by",
      "                  have hg := hguard_all c₁ i₁; have hg1 := hrun_w.1; dsimp only [expectedWrite] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "                have haw_eq : (a_w : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val : ℕ) : ℤ) * 4 := by",
      "                  have ha := haddrO_all c₁ i₁ hlt₁; have ha1 := hrun_w.2.1; dsimp only [expectedWrite] at ha1; rw [ha] at ha1; injection ha1 with ha1; injection ha1 with ha1; exact ha1.symm",
      "                rw [hr_eq] at hsr_mem; simp only [List.mem_cons, List.not_mem_nil, or_false] at hsr_mem",
      "                have hlt₂ : (L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val < sz₀." ++ sizeField ++ " := by",
      "                  rcases hsr_mem with rfl | rfl <;>",
      "                  · have hg := hguard_all c₂ i₂; rw [hg] at hsr_g; by_contra hge; simp [hge] at hsr_g",
      "                have hdisj_int : a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w := by",
      "                  have hapart := (hmem₀.2.1 _ rfl 0 _ rfl ⟨⟨_, hlt₁⟩, ()⟩ _ .w32 ⟨_, rfl, _, eval_out_addr (M₀ := M₀) F₀.hintO _, rfl⟩).1",
      "                  rcases hsr_mem with rfl | rfl",
      "                  · subst hsr_w",
      s!"                    have ha := {if readsSwapped then "haddrB_all" else "haddrA_all"} c₂ i₂ hlt₂",
      "                    rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"                    have hsep := hapart {if readsSwapped then bInIdx else aInIdx} _ rfl (fun h => by cases h.1) ⟨⟨_, hlt₂⟩, ()⟩ _ .w32 ⟨_, rfl, _, {if readsSwapped then "eval_b_addr" else "eval_a_addr"} (M₀ := M₀) F₀.{if readsSwapped then "hintB" else "hintA"} _, rfl⟩",
      "                    simp only [Width.bytes] at hsep; omega",
      "                  · subst hsr_w",
      s!"                    have ha := {if readsSwapped then "haddrA_all" else "haddrB_all"} c₂ i₂ hlt₂",
      "                    rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"                    have hsep := hapart {if readsSwapped then aInIdx else bInIdx} _ rfl (fun h => by cases h.1) ⟨⟨_, hlt₂⟩, ()⟩ _ .w32 ⟨_, rfl, _, {if readsSwapped then "eval_a_addr" else "eval_b_addr"} (M₀ := M₀) F₀.{if readsSwapped then "hintA" else "hintB"} _, rfl⟩",
      "                    simp only [Width.bytes] at hsep; omega",
      "                have hwr : w_r = .w32 := by rcases hsr_mem with rfl | rfl <;> exact hsr_w.symm",
      "                subst hwr",
      "                exact ⟨hdisj_int, fun y cell hy => hNoStraddle y cell hy a_w a_r hdisj_int⟩",
      -- Discharge `GridOneWriter`
      s!"              have hone : GridOneWriter M₀ (gridEnvV L {B}) (fun _ _ => res.writes) := by",
      "                intro c₁ i₁ sw₁ a₁ hsw₁ hrun₁ c₂ i₂ sw₂ a₂ hsw₂ hrun₂ hov",
      "                rw [hw_eq, List.mem_singleton] at hsw₁ hsw₂; subst hsw₁; subst hsw₂",
      "                have hlt₁ : (L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val < sz₀." ++ sizeField ++ " := by",
      "                  have hg := hguard_all c₁ i₁; have hg1 := hrun₁.1; dsimp only [expectedWrite] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "                have hlt₂ : (L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val < sz₀." ++ sizeField ++ " := by",
      "                  have hg := hguard_all c₂ i₂; have hg2 := hrun₂.1; dsimp only [expectedWrite] at hg2; rw [hg] at hg2; by_contra hge; simp [hge] at hg2",
      "                have ha₁ : (a₁ : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val : ℕ) : ℤ) * 4 := by",
      "                  have ha := haddrO_all c₁ i₁ hlt₁; have h1 := hrun₁.2.1; dsimp only [expectedWrite] at h1; rw [ha] at h1; injection h1 with h1; injection h1 with h1; exact h1.symm",
      "                have ha₂ : (a₂ : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val : ℕ) : ℤ) * 4 := by",
      "                  have ha := haddrO_all c₂ i₂ hlt₂; have h2 := hrun₂.2.1; dsimp only [expectedWrite] at h2; rw [ha] at h2; injection h2 with h2; injection h2 with h2; exact h2.symm",
      "                simp only [expectedWrite, Width.bytes] at hov ⊢",
      "                exact ⟨by omega, trivial⟩",
      -- Build `sim`/`aux` once for both post-memory soundness and operational termination!
      s!"              let sim := TensorLean.Spec.ValHelpers.simOfPureExecFull paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) body_noCollAsync hsym hfitM0 hstv hite_all",
      s!"              let aux := TensorLean.Spec.ValHelpers.auxOfPureExecFull paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) body_noCollAsync hsym hfitM0 hstv hite_all",
      s!"              have hw8 : ∀ (c : Fin L.nctaid.size) (i : Fin {B}), ∀ sw ∈ (fun (_ : Fin L.nctaid.size) (_ : Fin {B}) => res.writes) c i, sw.width.bytes ≤ 8 :=",
      "                fun _ _ sw hsw => by rw [hw_eq, List.mem_singleton] at hsw; subst hsw; decide",
      "              constructor",
      "              {",
      "              intro g_f hrun hfin",
      "              have hsound := sgrid_finished_finalMem_sound_of_noClc",
      "                (sim := sim) (aux := aux)",
      "                (hnoClc := fun _ loc hloc op hop => by rw [hloc] at hop; cases hop)",
      "                regs hcells hm8 hrsi hone hw8 hrun hfin",
      -- Now prove literal `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)`!
      s!"              dsimp only [memSpec, MemSpec.of, LoweredSpec.of, {sp.specShortName}, Spec.Lowering.lower]",
      "              intro sz s input hpre",
      "              have F := extract_pre_facts hL hpre",
      s!"              have hNeq : sz.{sizeField} = sz₀.{sizeField} := by have := F.hN_eq.symm.trans F₀.hN_eq; omega",
      "              intro view hview",
      "              simp only [List.mem_filter, List.mem_singleton] at hview",
      "              obtain ⟨rfl, _⟩ := hview",
      "              intro ⟨k, _⟩",
      "              have hk0 : k.val < sz₀." ++ sizeField ++ " := hNeq ▸ k.isLt",
      s!"              have hcx_lt : k.val / {B} < L.nctaid.x := by rw [F₀.hgx]; omega",
      s!"              have hgrid : InGrid L {B} ⟨k.val / {B}, 0, 0⟩ (k.val % {B}) := ⟨hcx_lt, by simp [F₀.hgy], by simp [F₀.hgz], Nat.mod_lt _ (by decide)⟩",
      "              obtain ⟨c, i, hpos, hival⟩ := exists_fin_of_inGrid hgrid",
      s!"              have hidx_eq : (L.nctaid.pos c.val).x * {B} + i.val = k.val := by rw [hpos, hival]; dsimp; omega",
      s!"              have hrun_sw : expectedWrite.RunsAt (gridEnvV L {B} c i) M₀ (paramInt L {outOff} .w64 + (k.val : ℤ) * 4).toNat := by",
      "                have hg := hguard_all c i; rw [hidx_eq] at hg",
      "                have ha := haddrO_all c i (hidx_eq ▸ hk0); rw [hidx_eq] at ha",
      s!"                have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F₀.ho_0; omega",
      s!"                have hcast : (((paramInt L {outOff} .w64 + (k.val : ℤ) * 4).toNat : ℕ) : ℤ) = paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := Int.toNat_of_nonneg hnn",
      "                refine ⟨by simpa [expectedWrite, hk0] using hg, by simpa [expectedWrite, hcast] using ha, ?_⟩",
      "                simp only [expectedWrite, Width.bytes]; omega",
      s!"              obtain ⟨c', i', sw', v, hsw'_mem, _, hrun', hrd', hag'⟩ := hsound.2.1 c i expectedWrite _ (by rw [hw_eq]; exact List.mem_singleton_self _) hrun_sw",
      "              rw [hw_eq, List.mem_singleton] at hsw'_mem; subst hsw'_mem",
      "              have hlt' : (L.nctaid.pos c'.val).x * " ++ s!"{B}" ++ " + i'.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c' i'; have hg1 := hrun'.1; dsimp only [expectedWrite, summaryE] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "              have hidx' : (L.nctaid.pos c'.val).x * " ++ s!"{B}" ++ " + i'.val = k.val := by",
      "                have ha := haddrO_all c' i' hlt'; have ha1 := hrun'.2.1; dsimp only [expectedWrite, summaryE] at ha1; rw [ha] at ha1; injection ha1 with ha1; injection ha1 with ha1",
      s!"                have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F₀.ho_0; omega",
      "                omega",
      "              have ha'_ev : expectedAddrA.evalVal (gridEnvV L " ++ s!"{B}" ++ " c' i') M₀ = some (.int (paramInt L " ++ s!"{aOff}" ++ " .w64 + (k.val : ℤ) * 4).toNat) := by",
      "                have ha := haddrA_all c' i' hlt'; rw [hidx'] at ha",
      s!"                have hnn : 0 ≤ paramInt L {aOff} .w64 + (k.val : ℤ) * 4 := (F.hA_ld k).1",
      "                rwa [Int.toNat_of_nonneg hnn]",
      "              have hb'_ev : expectedAddrB.evalVal (gridEnvV L " ++ s!"{B}" ++ " c' i') M₀ = some (.int (paramInt L " ++ s!"{bOff}" ++ " .w64 + (k.val : ℤ) * 4).toNat) := by",
      "                have hb := haddrB_all c' i' hlt'; rw [hidx'] at hb",
      s!"                have hnn : 0 ≤ paramInt L {bOff} .w64 + (k.val : ℤ) * 4 := (F.hB_ld k).1",
      "                rwa [Int.toNat_of_nonneg hnn]",
      s!"              have hval_ev : expectedWrite.val.evalVal (gridEnvV L {B} c' i') M₀ =",
      s!"                  some (.num .fp32 (((input.{aField}[k] {match fop with | .sub => "-" | .mul => "*" | _ => "+"} input.{bField}[k] : 𝕜) : ExtReal 𝕜))) := by",
      s!"                exact {fopLemma} rfl",
      "                  (TensorLean.Spec.ValHelpers.evalVal_initCell_of_load ha'_ev (F.hA_ld k).2)",
      "                  (TensorLean.Spec.ValHelpers.evalVal_initCell_of_load hb'_ev (F.hB_ld k).2)",
      "              have hv_eq := Val.Agree.eq_of_num (hag' _ hval_ev)",
      "              subst hv_eq",
      "              simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none]",
      "              dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor]",
      "              simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte]",
      "              rw [eval_out_addr (M₀ := CellFnMem.of g_f.global) F.hintO k.val]",
      "              dsimp only [deref]",
      s!"              have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F.ho_0; omega",
      "              rw [TensorLean.Spec.ValHelpers.read_cellFnMem_fp32_of_rd hnn hrd']",
      "              rfl",
      "              }",
      "              {",
      "                intro hAlignA hAlignB",
      "                have hinv0 := GridInv.init (sim := sim) (aux := aux) regs hcells hm8 hrsi",
      "                cases hterm : pureSimpleF32Total ⟨" ++ s!"{B}" ++ ", 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body with",
      "                | none => have hc := checkTermExec_eq; rw [hterm] at hc; simp [checkTermExec] at hc",
      "                | some tres =>",
      "                  have hc := checkTermExec_eq; rw [hterm] at hc",
      "                  simp only [checkTermExec, Bool.and_eq_true, List.all_eq_true] at hc",
      "                  obtain ⟨hr_all, hw_all⟩ := hc",
      "                  refine sgrid_simpleF32_terminates paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) hterm ?_ ?_ ?_",
      "                  · intro off hoff; simp [paramSpecs] at hoff",
      "                  · intro c i r hr hgd",
      "                    have hrc := hr_all r hr; simp only [Bool.and_eq_true, Bool.or_eq_true, symTermEq_iff] at hrc",
      "                    obtain ⟨hrg, hra⟩ := hrc; rw [hrg] at hgd",
      "                    have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                      have hg := hguard_all c i; simp only [expectedTermGuard, summaryE, SymTerm.evalVal, hg, Fn2.evalVal, Fn2.isData, Fn2.eval] at hgd",
      "                      by_contra hge; simp [hge] at hgd",
      "                    have hg1 : expectedGuard.evalVal (gridEnvV L " ++ s!"{B}" ++ " c i) M₀ = some (.int 1) := by",
      "                      simpa [hlt] using hguard_all c i",
      "                    rcases hra with hraA | hraB",
      "                    · rw [hraA]",
      "                      have ha := haddrA_all c i hlt",
      "                      have hld := F₀.hA_ld ⟨_, hlt⟩",
      "                      have hinM := (hmem₀.1 _ rfl).1 _ " ++ (if aInIdx == 0 then "(List.Mem.head _)" else "(List.Mem.tail _ (List.Mem.head _))") ++ " _ rfl ⟨⟨_, hlt⟩, ()⟩ _ _ .w32 (eval_a_addr (M₀ := M₀) F₀.hintA _) rfl",
      "                      have h64 : paramInt L " ++ s!"{aOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      "                      refine ⟨_, _, ha, hld.1, h64, by omega, hld.2, fun g hreach => ?_⟩",
      "                      obtain ⟨_, _, _, hmemInv⟩ := hinv0.star hone hw8 hreach",
      "                      refine hmemInv.readsEq c i _ .w32 ⟨⟨expectedGuard, expectedAddrA, .w32⟩, ?_, hg1, ?_, rfl, by simp [Width.bytes]; omega⟩",
      "                      · rw [hr_eq]; simp",
      "                      · rwa [Int.toNat_of_nonneg hld.1]",
      "                    · rw [hraB]",
      "                      have hb := haddrB_all c i hlt",
      "                      have hld := F₀.hB_ld ⟨_, hlt⟩",
      "                      have hinM := (hmem₀.1 _ rfl).1 _ " ++ (if bInIdx == 0 then "(List.Mem.head _)" else "(List.Mem.tail _ (List.Mem.head _))") ++ " _ rfl ⟨⟨_, hlt⟩, ()⟩ _ _ .w32 (eval_b_addr (M₀ := M₀) F₀.hintB _) rfl",
      "                      have h64 : paramInt L " ++ s!"{bOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      "                      refine ⟨_, _, hb, hld.1, h64, by omega, hld.2, fun g hreach => ?_⟩",
      "                      obtain ⟨_, _, _, hmemInv⟩ := hinv0.star hone hw8 hreach",
      "                      refine hmemInv.readsEq c i _ .w32 ⟨⟨expectedGuard, expectedAddrB, .w32⟩, ?_, hg1, ?_, rfl, by simp [Width.bytes]; omega⟩",
      "                      · rw [hr_eq]; simp",
      "                      · rwa [Int.toNat_of_nonneg hld.1]",
      "                  · intro c i w hw hgd",
      "                    have hwc := hw_all w hw; simp only [Bool.and_eq_true, symTermEq_iff] at hwc",
      "                    obtain ⟨hwg, hwa⟩ := hwc; rw [hwg] at hgd; rw [hwa]",
      "                    have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                      have hg := hguard_all c i; simp only [expectedTermGuard, summaryE, SymTerm.evalVal, hg, Fn2.evalVal, Fn2.isData, Fn2.eval] at hgd",
      "                      by_contra hge; simp [hge] at hgd",
      "                    have hinM := (hmem₀.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨⟨_, hlt⟩, ()⟩ _ _ .w32 (eval_out_addr (M₀ := M₀) F₀.hintO _) rfl",
      "                    have h64 : paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      "                    exact ⟨_, haddrO_all c i hlt, by have := F₀.ho_0; omega, h64, by have := F₀.ho_0; omega⟩",
      "              }",
      "",
      s!"/-- **End-to-End Post-Memory Functional Correctness (`{sp.specShortName}`)**",
      "Proves directly over concrete multi-CTA `SGridStep*` execution that every finished state `g_f`",
      "satisfies the literal official postcondition `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)`",
      s!"(i.e. `g_f.global[{outVar} + 4*k] = f_math.{outField}[k]` for every `k < sz.{sizeField}`). -/",
      "theorem functional_holds {L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true))",
      s!"    \{g_f : SGridConfig 𝕜 L.nctaid.size {B}}",
      "    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)",
      "    (hfin : g_f.Finished) :",
      "    (memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global) :=",
      "  (functional_core hL hSp hcells hm8 hAlignOut hNoStraddle).1 hrun hfin",
      "",
      s!"/-- **Operational Multi-CTA `SGridStep*` Termination (`{sp.specShortName}`)**",
      "Proves directly over concrete `SGridStep L` (zero abstract `SyncBridge`/`NoCircularWait`) that",
      "every valid launch reaches a `g_f.Finished` state. -/",
      "theorem functional_terminates {L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignA : paramInt L {aOff} .w64 % 4 = 0)",
      s!"    (hAlignB : paramInt L {bOff} .w64 % 4 = 0)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true)) :",
      s!"    ∃ g_f : SGridConfig 𝕜 L.nctaid.size {B},",
      "      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished :=",
      "  (functional_core hL hSp hcells hm8 hAlignOut hNoStraddle).2 hAlignA hAlignB",
      "",
      "end EndToEndPostProof",
      "",
      "#print axioms functional_holds",
      "#print axioms functional_terminates"
    ]
  | .scalar0Fma fmods xInIdx xField xVar xOff alphaInIdx alphaField alphaVar alphaOff
      biasInIdx biasField biasVar biasOff _outField outVar outOff inputCount gdIdx paramRows =>
    let fmodsStr := emitFModsExpr fmods
    let rcasesIn := buildNamedInputsRcases inputCount
      [(xInIdx, "hX_in"), (alphaInIdx, "hAlpha_in"), (biasInIdx, "hBias_in"), (gdIdx, "hG_in")]
    let xPIdx := (paramRows.find? (fun r => r.1 == xOff)).map (·.2.2.2.2.1) |>.getD 0
    let outPIdx := (paramRows.find? (fun r => r.1 == outOff)).map (·.2.2.2.2.1) |>.getD 0
    let alphaPIdx := (paramRows.find? (fun r => r.1 == alphaOff)).map (·.2.2.2.2.1) |>.getD 1
    let biasPIdx := (paramRows.find? (fun r => r.1 == biasOff)).map (·.2.2.2.2.1) |>.getD 2
    [ s!"private def expectedAddrX : SymTerm := .var (.param {xOff} .w64)",
      s!"private def expectedAddrOut : SymTerm := .var (.param {outOff} .w64)",
      "private def expectedVal : SymTerm :=",
      s!"  SymTerm.app3 (.ffma {fmodsStr} .f32) (.var (.param {alphaOff} .w32)) (.app1 (.initCell .w32) expectedAddrX) (.var (.param {biasOff} .w32))",
      "private def expectedWrite : SymGlobalWrite :=",
      "  ⟨.const 1, expectedAddrOut, .w32, expectedVal⟩",
      "",
      "section EndToEndPostProof",
      "variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "  [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
      ""
    ] ++ emitSummaryAndLaunchFits 1 paramRows ++ [
      "",
      "private def checkSymExec : Option PureExecResult → Bool",
      "  | some res =>",
      "    res.stvBases.isEmpty &&",
      "    res.iteGuards.isEmpty &&",
      "    (match res.writes with | [sw] => sw.width == .w32 && symTermEq sw.guard (.const 1) && symTermEq sw.addr expectedAddrOut && symTermEq sw.val expectedVal | _ => false) &&",
      "    (match res.reads with | [rX] => rX.width == .w32 && symTermEq rX.guard (.const 1) && symTermEq rX.addr expectedAddrX | _ => false)",
      "  | none => false",
      "",
      "private theorem body_noCollAsync : stmtIsNoCollAsync body = true := by rfl",
      "private theorem body_oneStore : (TensorLean.Spec.ValHelpers.stmtHasAtMostOneStore body).2 = true := by rfl",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkSymExec_eq :",
      "    checkSymExec (TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨1, 1, 1⟩ paramSpecs initPureRegs0 body) = true := by rfl",
      "",
      "private def checkTermExec : Option SimpleF32Res → Bool",
      "  | some res =>",
      "    res.reads.all (fun r => symTermEq r.1 (.const 1) && symTermEq r.2 expectedAddrX) &&",
      "    res.writes.all (fun w => symTermEq w.1 (.const 1) && symTermEq w.2 expectedAddrOut)",
      "  | none => false",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkTermExec_eq :",
      "    checkTermExec (pureSimpleF32Total ⟨1, 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body) = true := by rfl",
      "",
      "private theorem eval_x_addr {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (hx : MemRead.intAt? L.param {xOff} .w64 = some (paramInt L {xOff} .w64)) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr xVar} + ((0 : Fin 1).val : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {xOff} .w64) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hx]",
      "  simp",
      "",
      "private theorem eval_out_addr {M : Type} [MemRead M 𝕜] {L : Launch 𝕜} {M₀ : M}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr outVar} + ((0 : Fin 1).val : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "  simp",
      "",
      "private structure PreFacts (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : Sizes) (i : (memSpec (𝕜 := 𝕜)).In sz) : Prop where",
      s!"  hloadX : L.param.load {xOff} .w64 = some (.int (paramInt L {xOff} .w64))",
      s!"  hintX  : MemRead.intAt? L.param {xOff} .w64 = some (paramInt L {xOff} .w64)",
      s!"  hx_0   : 0 ≤ paramInt L {xOff} .w64",
      s!"  hloadO : L.param.load {outOff} .w64 = some (.int (paramInt L {outOff} .w64))",
      s!"  hintO  : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)",
      s!"  ho_0   : 0 ≤ paramInt L {outOff} .w64",
      s!"  hloadAl : MemRead.load L.param {alphaOff} .w32 = some (.num .fp32 ((i.{alphaField} : 𝕜) : ExtReal 𝕜))",
      s!"  hloadBi : MemRead.load L.param {biasOff} .w32 = some (.num .fp32 ((i.{biasField} : 𝕜) : ExtReal 𝕜))",
      "  hgx    : L.nctaid.x = 1",
      "  hgy    : L.nctaid.y = 1",
      "  hgz    : L.nctaid.z = 1",
      s!"  hX_ld  : M₀.load (paramInt L {xOff} .w64).toNat .w32 = some (.num .fp32 ((i.{xField}[(0 : Fin 1)] : 𝕜) : ExtReal 𝕜))",
      "",
      "private theorem extract_pre_facts {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes}",
      "    {s : (memSpec (𝕜 := 𝕜)).State sz} {i : (memSpec (𝕜 := 𝕜)).In sz}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hpre : (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀) :",
      "    PreFacts L M₀ sz i := by",
      s!"  have hpX := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr xVar} (params[{xPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpO := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr outVar} (params[{outPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hoX : (params[{xPIdx}]'(by decide)).offset + 0 = {xOff} := rfl; rw [hoX] at hpX",
      s!"  have hoO : (params[{outPIdx}]'(by decide)).offset + 0 = {outOff} := rfl; rw [hoO] at hpO",
      s!"  dsimp only [LoweredSpec.of, MemSpec.of, memSpec, {sp.specShortName}, Spec.Lowering.lower] at hpre",
      "  rcases hpre with ⟨_, hLow⟩",
      "  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow",
      s!"  rcases hLow with {rcasesIn}",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params] at hG_in",
      "  have hgx : L.nctaid.x = 1 := by omega",
      "  have hgy : L.nctaid.y = 1 := by omega",
      "  have hgz : L.nctaid.z = 1 := by omega",
      s!"  have hloadAl : MemRead.load L.param {alphaOff} .w32 = some (.num .fp32 ((i.{alphaField} : 𝕜) : ExtReal 𝕜)) := by",
      "    have h0 := hAlpha_in ()",
      "    simp only [Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte, Spec.Lowering.Tolerance.elemHolds_none, SrcValue.Same] at h0",
      s!"    have hf := TensorLean.Spec.ValHelpers.cuda_param_float_gen hL {reprStr alphaVar} (params[{alphaPIdx}]'(by decide)) 0 .fp32 .w32 rfl (List.getElem_mem _) rfl",
      "    obtain ⟨x, hx⟩ := hf",
      s!"    have hev := TensorLean.Spec.ValHelpers.eval_var_float_param (binding := binding) (params := params) (M₀ := M₀) {reprStr alphaVar} (params[{alphaPIdx}]'(by decide)) 0 .fp32 .w32 x rfl rfl rfl hx",
      "    rw [hev] at h0; simp only [Option.some.injEq, SrcValue.real.injEq] at h0; subst h0",
      s!"    have hoAl : (params[{alphaPIdx}]'(by decide)).offset + 0 = {alphaOff} := rfl; rw [hoAl] at hx; exact hx",
      s!"  have hloadBi : MemRead.load L.param {biasOff} .w32 = some (.num .fp32 ((i.{biasField} : 𝕜) : ExtReal 𝕜)) := by",
      "    have h0 := hBias_in ()",
      "    simp only [Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte, Spec.Lowering.Tolerance.elemHolds_none, SrcValue.Same] at h0",
      s!"    have hf := TensorLean.Spec.ValHelpers.cuda_param_float_gen hL {reprStr biasVar} (params[{biasPIdx}]'(by decide)) 0 .fp32 .w32 rfl (List.getElem_mem _) rfl",
      "    obtain ⟨x, hx⟩ := hf",
      s!"    have hev := TensorLean.Spec.ValHelpers.eval_var_float_param (binding := binding) (params := params) (M₀ := M₀) {reprStr biasVar} (params[{biasPIdx}]'(by decide)) 0 .fp32 .w32 x rfl rfl rfl hx",
      "    rw [hev] at h0; simp only [Option.some.injEq, SrcValue.real.injEq] at h0; subst h0",
      s!"    have hoBi : (params[{biasPIdx}]'(by decide)).offset + 0 = {biasOff} := rfl; rw [hoBi] at hx; exact hx",
      s!"  have hX_ld : M₀.load (paramInt L {xOff} .w64).toNat .w32 = some (.num .fp32 ((i.{xField}[(0 : Fin 1)] : 𝕜) : ExtReal 𝕜)) := by",
      "    have hk := hX_in ⟨(0 : Fin 1), ()⟩",
      "    simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none] at hk",
      "    dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor, memSpec, MemSpec.of] at hk",
      "    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte] at hk",
      "    rw [eval_x_addr (M₀ := M₀) hpX.2.1] at hk",
      "    dsimp only [deref] at hk",
      "    exact (load_of_same_float (f := .fp32) (w := .w32) rfl hk).2",
      "  exact ⟨hpX.1, hpX.2.1, hpX.2.2.1, hpO.1, hpO.2.1, hpO.2.2.1, hloadAl, hloadBi, hgx, hgy, hgz, hX_ld⟩",
      "",
      s!"/-- **End-to-End Post-Memory Functional Correctness (`{sp.specShortName}`)**",
      "Proves directly over concrete `SGridStep*` execution (including in-place overwrite!) that every",
      "finished state `g_f` satisfies literal `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)`. -/",
      "theorem functional_holds {L : Launch 𝕜}",
      "    {regs : Fin L.nctaid.size → Fin 1 → RegFile 𝕜} {M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    {g_f : SGridConfig 𝕜 L.nctaid.size 1}",
      "    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)",
      "    (hfin : g_f.Finished) :",
      "    (memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global) := by",
      "  have hSp' := hSp; dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, _⟩ := hSp'",
      "  have F₀ := extract_pre_facts (sz := sz₀) hL hpre₀",
      "  have hLaunch := summary_launchFits hL",
      "  have hm1 : L.nctaid.size = 1 := by simp [Dim3.size, F₀.hgx, F₀.hgy, F₀.hgz]",
      "  cases hsym : TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨1, 1, 1⟩ paramSpecs initPureRegs0 body with",
      "  | none => have h := checkSymExec_eq; rw [hsym] at h; simp [checkSymExec] at h",
      "  | some res =>",
      "    have hchk := checkSymExec_eq; rw [hsym] at hchk",
      "    simp only [checkSymExec, Bool.and_eq_true, List.isEmpty_iff] at hchk",
      "    obtain ⟨⟨⟨hstv_nil, hite_eq⟩, hw_chk⟩, hr_chk⟩ := hchk",
      "    cases hw_eq : res.writes with",
      "    | nil => simp [hw_eq] at hw_chk",
      "    | cons sw0 swRest =>",
      "      cases swRest with",
      "      | cons _ _ => simp [hw_eq] at hw_chk",
      "      | nil =>",
      "        simp only [hw_eq, Bool.and_eq_true, beq_iff_eq] at hw_chk",
      "        obtain ⟨⟨⟨hsw_w, hsw_g⟩, hsw_a⟩, hsw_v⟩ := hw_chk",
      "        have hsw_eq : sw0 = expectedWrite := by",
      "          cases sw0; simp only [expectedWrite, SymGlobalWrite.mk.injEq]",
      "          exact ⟨(symTermEq_iff _ _).mp hsw_g, (symTermEq_iff _ _).mp hsw_a, hsw_w, (symTermEq_iff _ _).mp hsw_v⟩",
      "        subst hsw_eq",
      "        cases hr_eq : res.reads with",
      "        | nil => simp [hr_eq] at hr_chk",
      "        | cons r0 hrRest =>",
      "          cases hrRest with",
      "          | cons _ _ => simp [hr_eq] at hr_chk",
      "          | nil =>",
      "            simp only [hr_eq, Bool.and_eq_true, beq_iff_eq] at hr_chk",
      "            obtain ⟨⟨hr0w, hr0g⟩, hr0a⟩ := hr_chk",
      "            have hr0_eq : r0 = ⟨.const 1, expectedAddrX, .w32⟩ := by",
      "              cases r0; simp only [SymGlobalRead.mk.injEq]",
      "              exact ⟨(symTermEq_iff _ _).mp hr0g, (symTermEq_iff _ _).mp hr0a, hr0w⟩",
      "            subst hr0_eq",
      "            have hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin 1) a_r w_r,",
      "                readsFootprint (gridEnvV L 1 c i) M₀ res.reads a_r w_r →",
      "                ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r := by",
      "              intro c i a_r w_r ⟨sr, hsr_mem, _, hsr_a, hsr_w, _⟩ v hv",
      "              rw [hr_eq, List.mem_singleton] at hsr_mem; subst hsr_mem; subst hsr_w",
      s!"              have ha : expectedAddrX.evalVal (gridEnvV L 1 c i) M₀ = some (.int (paramInt L {xOff} .w64)) := by",
      "                simpa [expectedAddrX, SymTerm.evalVal, gridEnvV, threadEnv] using F₀.hloadX",
      "              rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"              have har : (paramInt L {xOff} .w64).toNat = a_r := by have := F₀.hx_0; omega",
      "              have hld := F₀.hX_ld; rw [har] at hld",
      "              exact TensorLean.Spec.ValHelpers.load_fp32_intFits hld v hv",
      "            have hstv : ∀ (c : Fin L.nctaid.size) (i : Fin 1) b, b ∈ res.stvBases →",
      "                ∀ p : Nat, b.addr.evalVal (gridEnvV L 1 c i) M₀ = some (.int p) →",
      "                p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64 := by",
      "              intro _ _ b hb; rw [hstv_nil] at hb; cases hb",
      "            have hite_all : ∀ (c : Fin L.nctaid.size) (i : Fin 1),",
      "                ∀ g ∈ res.iteGuards, ∃ b : Bool, g.evalVal (gridEnvV L 1 c i) M₀ = some (.int (if b then 1 else 0)) := by",
      "              intro _ _ _ hg; rw [hite_eq] at hg; cases hg",
      "            let c0 : Fin L.nctaid.size := ⟨0, by omega⟩",
      "            have hsim0 := TensorLean.Spec.ValHelpers.rawSimOfPureExecFull paramSpecs_valid hLaunch hcluster",
      "              (by decide) (by decide) (by decide) (by decide) hsym hfitM0 hstv hite_all c0 ⟨0, by decide⟩",
      "            dsimp only [summaryE] at hsim0",
      "            rw [hw_eq] at hsim0",
      s!"            have hrun_sw : expectedWrite.RunsAt (gridEnvV L 1 c0 0) M₀ (paramInt L {outOff} .w64).toNat := by",
      s!"              have ha : expectedAddrOut.evalVal (gridEnvV L 1 c0 0) M₀ = some (.int ((paramInt L {outOff} .w64).toNat : ℤ)) := by",
      "                rw [Int.toNat_of_nonneg F₀.ho_0]",
      "                simpa [expectedAddrOut, SymTerm.evalVal, gridEnvV, threadEnv] using F₀.hloadO",
      "              refine ⟨rfl, ha, ?_⟩",
      "              simp only [expectedWrite, Width.bytes]; omega",
      "            obtain ⟨v, hrd, hag⟩ := TensorLean.Spec.ValHelpers.sgrid_single_thread_inplace_of_oneStore",
      "              hm1 body_noCollAsync body_oneStore hsim0 regs hcluster hrun_sw hrun hfin",
      s!"            dsimp only [memSpec, MemSpec.of, LoweredSpec.of, {sp.specShortName}, Spec.Lowering.lower]",
      "            intro sz s input hpre",
      "            have F := extract_pre_facts (sz := sz) hL hpre",
      "            intro view hview",
      "            simp only [List.mem_filter, List.mem_singleton] at hview",
      "            obtain ⟨rfl, _⟩ := hview",
      "            intro ⟨k, _⟩",
      "            have hk0 : k = (0 : Fin 1) := Fin.eq_zero k; subst hk0",
      s!"            have hx_ev : expectedAddrX.evalVal (gridEnvV L 1 c0 0) M₀ = some (.int (paramInt L {xOff} .w64).toNat) := by",
      "              rw [Int.toNat_of_nonneg F.hx_0]",
      "              simpa [expectedAddrX, SymTerm.evalVal, gridEnvV, threadEnv] using F.hloadX",
      "            have hval_ev : expectedWrite.val.evalVal (gridEnvV L 1 c0 0) M₀ =",
      s!"                some (.num .fp32 (((input.{alphaField} * input.{xField}[(0 : Fin 1)] + input.{biasField} : 𝕜) : ExtReal 𝕜))) := by",
      "              exact TensorLean.Spec.ValHelpers.evalVal_ffma_f32 rfl",
      "                (by simp only [SymTerm.evalVal]; exact TensorLean.Spec.ValHelpers.gridEnvV_param_float c0 0 F.hloadAl)",
      "                (TensorLean.Spec.ValHelpers.evalVal_initCell_of_load hx_ev F.hX_ld)",
      "                (by simp only [SymTerm.evalVal]; exact TensorLean.Spec.ValHelpers.gridEnvV_param_float c0 0 F.hloadBi)",
      "            have hv_eq := Val.Agree.eq_of_num (hag _ hval_ev)",
      "            subst hv_eq",
      "            simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none]",
      "            dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor]",
      "            simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte]",
      "            rw [eval_out_addr (M₀ := CellFnMem.of g_f.global) F.hintO]",
      "            dsimp only [deref]",
      "            have hnn : 0 ≤ paramInt L " ++ s!"{outOff}" ++ " .w64 := F.ho_0",
      "            have hrd' : g_f.global.rd (paramInt L " ++ s!"{outOff}" ++ " .w64).toNat = some ⟨.w32, .num .fp32 (((input." ++ alphaField ++ " * input." ++ xField ++ "[(0 : Fin 1)] + input." ++ biasField ++ " : 𝕜) : ExtReal 𝕜))⟩ := hrd",
      "            rw [TensorLean.Spec.ValHelpers.read_cellFnMem_fp32_of_rd hnn (by simpa using hrd')]",
      "            rfl",
      "",
      s!"/-- **Operational `SGridStep*` Termination (`{sp.specShortName}`)**",
      "Proves directly over concrete `SGridStep L` (including in-place overwrite, zero abstract",
      "`SyncBridge`/`NoCircularWait`) that every valid launch reaches a `g_f.Finished` state. -/",
      "theorem functional_terminates {L : Launch 𝕜}",
      "    {regs : Fin L.nctaid.size → Fin 1 → RegFile 𝕜} {M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      s!"    (hAlignX : paramInt L {xOff} .w64 % 4 = 0)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0) :",
      "    ∃ g_f : SGridConfig 𝕜 L.nctaid.size 1,",
      "      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by",
      "  have hSp' := hSp; dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, _⟩ := hSp'",
      "  have F₀ := extract_pre_facts (sz := sz₀) hL hpre₀",
      "  have hLaunch := summary_launchFits hL",
      "  have hm1 : L.nctaid.size = 1 := by simp [Dim3.size, F₀.hgx, F₀.hgy, F₀.hgz]",
      "  have hpX := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL " ++ reprStr xVar ++ " (params[" ++ s!"{xPIdx}" ++ "]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      "  have hpO := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL " ++ reprStr outVar ++ " (params[" ++ s!"{outPIdx}" ++ "]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      "  have hoX : (params[" ++ s!"{xPIdx}" ++ "]'(by decide)).offset + 0 = " ++ s!"{xOff}" ++ " := rfl; rw [hoX] at hpX",
      "  have hoO : (params[" ++ s!"{outPIdx}" ++ "]'(by decide)).offset + 0 = " ++ s!"{outOff}" ++ " := rfl; rw [hoO] at hpO",
      "  cases hterm : pureSimpleF32Total ⟨1, 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body with",
      "  | none => have hc := checkTermExec_eq; rw [hterm] at hc; simp [checkTermExec] at hc",
      "  | some tres =>",
      "    have hc := checkTermExec_eq; rw [hterm] at hc",
      "    simp only [checkTermExec, Bool.and_eq_true, List.all_eq_true] at hc",
      "    obtain ⟨hr_all, hw_all⟩ := hc",
      "    refine sgrid_simpleF32_terminates_singleThread paramSpecs_valid hLaunch hcluster hm1 rfl (by decide) (by decide) (by decide) (by decide) hterm ?_ ?_ ?_",
      "    · intro off hoff",
      "      simp [paramSpecs] at hoff",
      "      rcases hoff with rfl | rfl",
      "      · exact ⟨_, F₀.hloadAl⟩",
      "      · exact ⟨_, F₀.hloadBi⟩",
      "    · intro c i r hr _",
      "      have hrc := hr_all r hr; simp only [Bool.and_eq_true, symTermEq_iff] at hrc",
      "      rw [hrc.2]",
      "      refine ⟨paramInt L " ++ s!"{xOff}" ++ " .w64, _, by simpa [expectedAddrX, SymTerm.evalVal, gridEnvV, threadEnv] using F₀.hloadX, F₀.hx_0, hpX.2.2.2, by have := F₀.hx_0; omega, F₀.hX_ld⟩",
      "    · intro c i w hw _",
      "      have hwc := hw_all w hw; simp only [Bool.and_eq_true, symTermEq_iff] at hwc",
      "      rw [hwc.2]",
      "      exact ⟨paramInt L " ++ s!"{outOff}" ++ " .w64, by simpa [expectedAddrOut, SymTerm.evalVal, gridEnvV, threadEnv] using F₀.hloadO, F₀.ho_0, hpO.2.2.2, by have := F₀.ho_0; omega⟩",
      "",
      "end EndToEndPostProof",
      "",
      "#print axioms functional_holds",
      "#print axioms functional_terminates"
    ]

  | .affine1DFma B bIdx gKind bMul bAdd fmods
      xInIdx xField xVar xOff alphaInIdx alphaField alphaVar alphaOff
      biasInIdx biasField biasVar biasOff
      _outField outVar outOff nVar nOff sizeField inputCount szIdx gdIdx paramRows =>
    let bIdxStr := emitBasic bIdx
    let bMulStr := emitBasic bMul
    let bAddStr := emitBasic bAdd
    let fmodsStr := emitFModsExpr fmods
    let (iteExpr, pcExpr, guardLemma) := match gKind with
      | .pnotGe bCmp =>
        (s!"SymTerm.app2 (.setp .ge ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "SymTerm.app1 .pnot expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_ge32")
      | .pnotLe bCmp =>
        (s!"SymTerm.app2 (.setp .le ⟨{emitBasic bCmp}, .w32⟩) (.var (.param {nOff} .w32)) tidxTerm",
         "SymTerm.app1 .pnot expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_le32")
      | .lt bCmp =>
        (s!"SymTerm.app2 (.setp .lt ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "expectedIteGuard",
         "TensorLean.Spec.ConcreteHelpers.eval_setp_lt32")
    let _ := match gKind with | .lt _ => false | _ => true
    let rcasesIn := buildNamedInputsRcases inputCount
      [(xInIdx, "hX_in"), (alphaInIdx, "hAlpha_in"), (biasInIdx, "hBias_in"), (szIdx, "hN_in"), (gdIdx, "hG_in")]
    let xPIdx := (paramRows.find? (fun r => r.1 == xOff)).map (·.2.2.2.2.1) |>.getD 0
    let outPIdx := (paramRows.find? (fun r => r.1 == outOff)).map (·.2.2.2.2.1) |>.getD 1
    let alphaPIdx := (paramRows.find? (fun r => r.1 == alphaOff)).map (·.2.2.2.2.1) |>.getD 2
    let biasPIdx := (paramRows.find? (fun r => r.1 == biasOff)).map (·.2.2.2.2.1) |>.getD 3
    let nPIdx := (paramRows.find? (fun r => r.1 == nOff)).map (·.2.2.2.2.1) |>.getD 4
    [ "private def tidxTerm : SymTerm :=",
      s!"  SymTerm.app3 (.madLo ⟨{bIdxStr}, .w32⟩) (.var (.sreg .ctaidX)) (.const {B}) (.var .tid)",
      "",
      "private def expectedIteGuard : SymTerm :=",
      s!"  {iteExpr}",
      "",
      "private def expectedGuard : SymTerm :=",
      s!"  {pcExpr}",
      "",
      "private def expectedTermGuard : SymTerm :=",
      "  SymTerm.app2 (.pbin .and) (.const 1) expectedGuard",
      "",
      "private def expectedAddrX : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩) (.var (.param {xOff} .w64)) (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const 4))",
      "",
      "private def expectedAddrOut : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩) (.var (.param {outOff} .w64)) (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const 4))",
      "",
      "private def expectedVal : SymTerm :=",
      s!"  SymTerm.app3 (.ffma {fmodsStr} .f32) (.var (.param {alphaOff} .w32)) (.app1 (.initCell .w32) expectedAddrX) (.var (.param {biasOff} .w32))",
      "",
      "private def expectedWrite : SymGlobalWrite :=",
      "  ⟨expectedGuard, expectedAddrOut, .w32, expectedVal⟩",
      "",
      "section EndToEndPostProof",
      "variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "  [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
      ""
    ] ++ emitSummaryAndLaunchFits B paramRows ++ [
      "",
      "private def checkSymExec : Option PureExecResult → Bool",
      "  | some res =>",
      "    res.stvBases.isEmpty &&",
      "    res.iteGuards.isEmpty &&",
      "    (match res.writes with | [sw] => sw.width == .w32 && symTermEq sw.guard expectedGuard && symTermEq sw.addr expectedAddrOut && symTermEq sw.val expectedVal | _ => false) &&",
      "    (match res.reads with | [rX] => rX.width == .w32 && symTermEq rX.guard expectedGuard && symTermEq rX.addr expectedAddrX | _ => false)",
      "  | none => false",
      "",
      "private theorem body_noCollAsync : stmtIsNoCollAsync body = true := by rfl",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkSymExec_eq :",
      s!"    checkSymExec (TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨{B}, 1, 1⟩ paramSpecs initPureRegs0 body) = true := by rfl",
      "",
      "private def checkTermExec : Option SimpleF32Res → Bool",
      "  | some res =>",
      "    res.reads.all (fun r => symTermEq r.1 expectedTermGuard && symTermEq r.2 expectedAddrX) &&",
      "    res.writes.all (fun w => symTermEq w.1 expectedTermGuard && symTermEq w.2 expectedAddrOut)",
      "  | none => false",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkTermExec_eq :",
      s!"    checkTermExec (pureSimpleF32Total ⟨{B}, 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body) = true := by rfl",
      "",
      "private theorem eval_x_addr {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (hx : MemRead.intAt? L.param {xOff} .w64 = some (paramInt L {xOff} .w64)) (k : ℕ) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr xVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {xOff} .w64 + (k : ℤ) * 4) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hx]",
      "",
      "private theorem eval_out_addr {M : Type} [MemRead M 𝕜] {L : Launch 𝕜} {M₀ : M}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) (k : ℕ) :",
      s!"    Spec.Lowering.eval binding params L M₀ (Layout.Expr.var {reprStr outVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64 + (k : ℤ) * 4) (.float .fp32)) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "",
      "private structure PreFacts (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : Sizes) (i : (memSpec (𝕜 := 𝕜)).In sz) : Prop where",
      s!"  hloadX : L.param.load {xOff} .w64 = some (.int (paramInt L {xOff} .w64))",
      s!"  hintX  : MemRead.intAt? L.param {xOff} .w64 = some (paramInt L {xOff} .w64)",
      s!"  hx_0   : 0 ≤ paramInt L {xOff} .w64",
      s!"  hx_lt  : paramInt L {xOff} .w64 < 2 ^ 64",
      s!"  hloadO : L.param.load {outOff} .w64 = some (.int (paramInt L {outOff} .w64))",
      s!"  hintO  : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)",
      s!"  ho_0   : 0 ≤ paramInt L {outOff} .w64",
      s!"  ho_lt  : paramInt L {outOff} .w64 < 2 ^ 64",
      s!"  hloadAl : MemRead.load L.param {alphaOff} .w32 = some (.num .fp32 ((i.{alphaField} : 𝕜) : ExtReal 𝕜))",
      s!"  hloadBi : MemRead.load L.param {biasOff} .w32 = some (.num .fp32 ((i.{biasField} : 𝕜) : ExtReal 𝕜))",
      s!"  hloadN : L.param.load {nOff} .w32 = some (.int (paramInt L {nOff} .w32))",
      s!"  hN_eq  : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ)",
      s!"  hN_lt  : sz.{sizeField} < 2 ^ 31",
      s!"  hgx    : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B}",
      "  hgy    : L.nctaid.y = 1",
      "  hgz    : L.nctaid.z = 1",
      s!"  hX_ld  : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {xOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"    M₀.load (paramInt L {xOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{xField}[k] : 𝕜) : ExtReal 𝕜))",
      "",
      "private theorem extract_pre_facts {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes}",
      "    {s : (memSpec (𝕜 := 𝕜)).State sz} {i : (memSpec (𝕜 := 𝕜)).In sz}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hpre : (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀) :",
      "    PreFacts L M₀ sz i := by",
      s!"  have hpX := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr xVar} (params[{xPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpO := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr outVar} (params[{outPIdx}]'(by decide)) 0 (.pointer (.float .fp32)) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpN := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr nVar} (params[{nPIdx}]'(by decide)) 0 (.int .w32 true) .w32 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hoX : (params[{xPIdx}]'(by decide)).offset + 0 = {xOff} := rfl; rw [hoX] at hpX",
      s!"  have hoO : (params[{outPIdx}]'(by decide)).offset + 0 = {outOff} := rfl; rw [hoO] at hpO",
      s!"  have hoN : (params[{nPIdx}]'(by decide)).offset + 0 = {nOff} := rfl; rw [hoN] at hpN",
      s!"  dsimp only [LoweredSpec.of, MemSpec.of, memSpec, {sp.specShortName}, Spec.Lowering.lower] at hpre",
      "  rcases hpre with ⟨_, hLow⟩",
      "  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow",
      s!"  rcases hLow with {rcasesIn}",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hpN.2.1] at hN_in hG_in",
      s!"  have hN_signed : signedBits .w32 (paramInt L {nOff} .w32) = (sz.{sizeField} : ℤ) := by omega",
      s!"  have hN_eq : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ) ∧ sz.{sizeField} < 2 ^ 31 := by",
      s!"    have hnn : 0 ≤ signedBits .w32 (paramInt L {nOff} .w32) := by omega",
      "    have ⟨hlt, hs⟩ := (signedBits_nonneg_iff_of_fits hpN.2.2.1 hpN.2.2.2).mp hnn",
      "    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩",
      "  rw [hN_signed] at hG_in",
      s!"  have hgx : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B} := by",
      "    have h1 := hG_in.1; rw [Int.tdiv_eq_ediv_of_nonneg (by omega)] at h1; omega",
      "  have hgy : L.nctaid.y = 1 := by omega",
      "  have hgz : L.nctaid.z = 1 := by omega",
      s!"  have hloadAl : MemRead.load L.param {alphaOff} .w32 = some (.num .fp32 ((i.{alphaField} : 𝕜) : ExtReal 𝕜)) := by",
      "    rw [Tolerance.holds_none] at hAlpha_in",
      "    have h0 := hAlpha_in ()",
      "    simp only [Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte, Spec.Lowering.Tolerance.elemHolds_none, SrcValue.Same] at h0",
      s!"    have hf := TensorLean.Spec.ValHelpers.cuda_param_float_gen hL {reprStr alphaVar} (params[{alphaPIdx}]'(by decide)) 0 .fp32 .w32 rfl (List.getElem_mem _) rfl",
      "    obtain ⟨x, hx⟩ := hf",
      s!"    have hev := TensorLean.Spec.ValHelpers.eval_var_float_param (binding := binding) (params := params) (M₀ := M₀) {reprStr alphaVar} (params[{alphaPIdx}]'(by decide)) 0 .fp32 .w32 x rfl rfl rfl hx",
      "    rw [hev] at h0; simp only [Option.some.injEq, SrcValue.real.injEq] at h0; subst h0",
      s!"    have hoAl : (params[{alphaPIdx}]'(by decide)).offset + 0 = {alphaOff} := rfl; rw [hoAl] at hx; exact hx",
      s!"  have hloadBi : MemRead.load L.param {biasOff} .w32 = some (.num .fp32 ((i.{biasField} : 𝕜) : ExtReal 𝕜)) := by",
      "    rw [Tolerance.holds_none] at hBias_in",
      "    have h0 := hBias_in ()",
      "    simp only [Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte, Spec.Lowering.Tolerance.elemHolds_none, SrcValue.Same] at h0",
      s!"    have hf := TensorLean.Spec.ValHelpers.cuda_param_float_gen hL {reprStr biasVar} (params[{biasPIdx}]'(by decide)) 0 .fp32 .w32 rfl (List.getElem_mem _) rfl",
      "    obtain ⟨x, hx⟩ := hf",
      s!"    have hev := TensorLean.Spec.ValHelpers.eval_var_float_param (binding := binding) (params := params) (M₀ := M₀) {reprStr biasVar} (params[{biasPIdx}]'(by decide)) 0 .fp32 .w32 x rfl rfl rfl hx",
      "    rw [hev] at h0; simp only [Option.some.injEq, SrcValue.real.injEq] at h0; subst h0",
      s!"    have hoBi : (params[{biasPIdx}]'(by decide)).offset + 0 = {biasOff} := rfl; rw [hoBi] at hx; exact hx",
      s!"  have hX_ld : ∀ (k : Fin sz.{sizeField}), 0 ≤ paramInt L {xOff} .w64 + (k.val : ℤ) * 4 ∧",
      s!"      M₀.load (paramInt L {xOff} .w64 + (k.val : ℤ) * 4).toNat .w32 = some (.num .fp32 ((i.{xField}[k] : 𝕜) : ExtReal 𝕜)) := by",
      "    intro k",
      "    have hk := hX_in ⟨k, ()⟩",
      "    simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none] at hk",
      "    dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor, memSpec, MemSpec.of] at hk",
      "    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte] at hk",
      "    rw [eval_x_addr (M₀ := M₀) hpX.2.1 k.val] at hk",
      "    dsimp only [deref] at hk",
      "    exact load_of_same_float (f := .fp32) (w := .w32) rfl hk",
      "  exact ⟨hpX.1, hpX.2.1, hpX.2.2.1, hpX.2.2.2, hpO.1, hpO.2.1, hpO.2.2.1, hpO.2.2.2,",
      "    hloadAl, hloadBi, hpN.1, hN_eq.1, hN_eq.2, hgx, hgy, hgz, hX_ld⟩",
      "",
      s!"private theorem functional_core \{L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true)) :",
      s!"    (∀ \{g_f : SGridConfig 𝕜 L.nctaid.size {B}},",
      "      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f →",
      "      g_f.Finished →",
      "      (memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)) ∧",
      s!"    (paramInt L {xOff} .w64 % 4 = 0 →",
      s!"      ∃ g_f : SGridConfig 𝕜 L.nctaid.size {B},",
      "        Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished) := by",
      "  have hSp' := hSp; dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'",
      "  have F₀ := extract_pre_facts hL hpre₀",
      "  have hLaunch := summary_launchFits hL",
      "  have hmem₀ := hall sz₀ s₀ i₀ hpre₀",
      s!"  cases hsym : TensorLean.Spec.ValHelpers.pureExecStmtFull ⟨{B}, 1, 1⟩ paramSpecs initPureRegs0 body with",
      "  | none => have h := checkSymExec_eq; rw [hsym] at h; simp [checkSymExec] at h",
      "  | some res =>",
      "    have hchk := checkSymExec_eq; rw [hsym] at hchk",
      "    simp only [checkSymExec, Bool.and_eq_true, List.isEmpty_iff] at hchk",
      "    obtain ⟨⟨⟨hstv_nil, hite_eq⟩, hw_chk⟩, hr_chk⟩ := hchk",
      "    cases hw_eq : res.writes with",
      "    | nil => simp [hw_eq] at hw_chk",
      "    | cons sw0 swRest =>",
      "      cases swRest with",
      "      | cons _ _ => simp [hw_eq] at hw_chk",
      "      | nil =>",
      "        simp only [hw_eq, Bool.and_eq_true, beq_iff_eq] at hw_chk",
      "        obtain ⟨⟨⟨hsw_w, hsw_g⟩, hsw_a⟩, hsw_v⟩ := hw_chk",
      "        have hsw_eq : sw0 = expectedWrite := by",
      "          cases sw0",
      "          simp only [expectedWrite, SymGlobalWrite.mk.injEq]",
      "          exact ⟨(symTermEq_iff _ _).mp hsw_g, (symTermEq_iff _ _).mp hsw_a, hsw_w, (symTermEq_iff _ _).mp hsw_v⟩",
      "        subst hsw_eq",
      "        cases hr_eq : res.reads with",
      "        | nil => simp [hr_eq] at hr_chk",
      "        | cons r0 hrRest =>",
      "          cases hrRest with",
      "          | cons _ _ => simp [hr_eq] at hr_chk",
      "          | nil =>",
      "            simp only [hr_eq, Bool.and_eq_true, beq_iff_eq] at hr_chk",
      "            obtain ⟨⟨hr0w, hr0g⟩, hr0a⟩ := hr_chk",
      "            have hr0_eq : r0 = ⟨expectedGuard, expectedAddrX, .w32⟩ := by",
      "              cases r0; simp only [SymGlobalRead.mk.injEq]",
      "              exact ⟨(symTermEq_iff _ _).mp hr0g, (symTermEq_iff _ _).mp hr0a, hr0w⟩",
      "            subst hr0_eq",
      s!"            have htidx_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                let cx := (L.nctaid.pos c.val).x; let tx := i.val",
      s!"                cx * {B} + tx < 2 ^ 31 ∧",
      s!"                tidxTerm.eval (envIntOf (gridEnvV L {B} c i)) = some ((cx * {B} + tx : ℕ) : ℤ) := by",
      "              intro c i; dsimp only",
      "              have hcx_lt : (L.nctaid.pos c.val).x < L.nctaid.x := (dim3_pos_lt c.isLt).1",
      s!"              have hcx_mul : (L.nctaid.pos c.val).x * {B} < sz₀.{sizeField} := by",
      s!"                have h1 : (L.nctaid.pos c.val).x < (sz₀.{sizeField} + {B - 1}) / {B} := F₀.hgx ▸ hcx_lt; omega",
      s!"              have htx_lt : i.val < {B} := i.isLt",
      s!"              have hlt31 : (L.nctaid.pos c.val).x * {B} + i.val < 2 ^ 31 := by have := F₀.hN_lt; omega",
      "              refine ⟨hlt31, TensorLean.Spec.ValHelpers.eval_madLo32_linear_tid",
      s!"                (B := {B}) (cx := (L.nctaid.pos c.val).x) (tx := i.val)",
      s!"                (TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_ctaidX c i)",
      s!"                (TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_tid c i)",
      "                (by omega) (by decide) (by omega) (by omega)⟩",
      s!"            have hguard_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                expectedGuard.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                  some (.int (if (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} then 1 else 0)) := by",
      "              intro c i",
      "              obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"              have hEnvN : envIntOf (gridEnvV L {B} c i) (.param {nOff} .w32) = some (sz₀.{sizeField} : ℤ) := by",
      s!"                rw [TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadN, F₀.hN_eq]",
      "              exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf",
      s!"                ({guardLemma} htidx hEnvN hlt31 F₀.hN_lt)",
      s!"            have hite_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                ∀ g ∈ res.iteGuards, ∃ b : Bool, g.evalVal (gridEnvV L {B} c i) M₀ = some (.int (if b then 1 else 0)) := by",
      "              intro _ _ _ hg; rw [hite_eq] at hg; cases hg",
      s!"            have haddrX_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} →",
      s!"                expectedAddrX.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                  some (.int (paramInt L {xOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4)) := by",
      "              intro c i hlt",
      "              obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"              have hinM := (hmem₀.1 _ rfl).1 _ (List.Mem.head _) _ rfl ⟨⟨(L.nctaid.pos c.val).x * {B} + i.val, hlt⟩, ()⟩ _ _ .w32 (eval_x_addr (M₀ := M₀) F₀.hintX _) rfl",
      s!"              have h64_hi : paramInt L {xOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      s!"              have hbn : ((paramInt L {xOff} .w64).toNat : ℤ) = paramInt L {xOff} .w64 := Int.toNat_of_nonneg F₀.hx_0",
      s!"              have hEnvX : envIntOf (gridEnvV L {B} c i) (.param {xOff} .w64) = some ((paramInt L {xOff} .w64).toNat : ℤ) := by",
      s!"                rw [hbn]; exact TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadX",
      s!"              have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {xOff})",
      s!"                (base := (paramInt L {xOff} .w64).toNat) (idx := (L.nctaid.pos c.val).x * {B} + i.val) (elemBytes := 4)",
      "                hEnvX htidx hlt31 (by decide) (by rw [hbn]; exact F₀.hx_lt) (by rw [hbn]; exact h64_hi)",
      "              rw [hbn] at hev; exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf hev",
      s!"            have haddrO_all : ∀ (c : Fin L.nctaid.size) (i : Fin {B}),",
      s!"                (L.nctaid.pos c.val).x * {B} + i.val < sz₀.{sizeField} →",
      s!"                expectedAddrOut.evalVal (gridEnvV L {B} c i) M₀ =",
      s!"                  some (.int (paramInt L {outOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4)) := by",
      "              intro c i hlt",
      "              obtain ⟨hlt31, htidx⟩ := htidx_all c i",
      s!"              have hinM := (hmem₀.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨⟨(L.nctaid.pos c.val).x * {B} + i.val, hlt⟩, ()⟩ _ _ .w32 (eval_out_addr (M₀ := M₀) F₀.hintO _) rfl",
      s!"              have h64_hi : paramInt L {outOff} .w64 + (((L.nctaid.pos c.val).x * {B} + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      s!"              have hbn : ((paramInt L {outOff} .w64).toNat : ℤ) = paramInt L {outOff} .w64 := Int.toNat_of_nonneg F₀.ho_0",
      s!"              have hEnvO : envIntOf (gridEnvV L {B} c i) (.param {outOff} .w64) = some ((paramInt L {outOff} .w64).toNat : ℤ) := by",
      s!"                rw [hbn]; exact TensorLean.Spec.ValHelpers.envIntOf_gridEnvV_param c i F₀.hloadO",
      s!"              have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {outOff})",
      s!"                (base := (paramInt L {outOff} .w64).toNat) (idx := (L.nctaid.pos c.val).x * {B} + i.val) (elemBytes := 4)",
      "                hEnvO htidx hlt31 (by decide) (by rw [hbn]; exact F₀.ho_lt) (by rw [hbn]; exact h64_hi)",
      "              rw [hbn] at hev; exact TensorLean.Spec.ValHelpers.evalVal_of_eval_intOf hev",
      s!"            have hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin {B}) a_r w_r,",
      s!"                readsFootprint (gridEnvV L {B} c i) M₀ res.reads a_r w_r →",
      "                ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r := by",
      "              intro c i a_r w_r ⟨sr, hsr_mem, hsr_g, hsr_a, hsr_w, _⟩ v hv",
      "              rw [hr_eq, List.mem_singleton] at hsr_mem; subst hsr_mem; subst hsr_w",
      "              have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c i; rw [hg] at hsr_g; by_contra hge; simp [hge] at hsr_g",
      "              have ha := haddrX_all c i hlt",
      "              rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      "              have hld := (F₀.hX_ld ⟨_, hlt⟩).2",
      "              have har : (paramInt L " ++ s!"{xOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4).toNat = a_r := by omega",
      "              rw [har] at hld; exact TensorLean.Spec.ValHelpers.load_fp32_intFits hld v hv",
      s!"            have hstv : ∀ (c : Fin L.nctaid.size) (i : Fin {B}) b, b ∈ res.stvBases →",
      s!"                ∀ p : Nat, b.addr.evalVal (gridEnvV L {B} c i) M₀ = some (.int p) →",
      "                p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64 := by",
      "              intro _ _ b hb; rw [hstv_nil] at hb; cases hb",
      s!"            have hrsi : GridReadsSeeInitial M₀ (gridEnvV L {B}) (fun _ _ => res.writes)",
      s!"                (fun c i => readsFootprint (gridEnvV L {B} c i) M₀ res.reads) := by",
      "              intro c₁ i₁ sw a_w hsw hrun_w c₂ i₂ a_r w_r ⟨sr, hsr_mem, hsr_g, hsr_a, hsr_w, _⟩",
      "              rw [hw_eq, List.mem_singleton] at hsw; subst hsw",
      "              rw [hr_eq, List.mem_singleton] at hsr_mem; subst hsr_mem; subst hsr_w",
      "              have hlt₁ : (L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c₁ i₁; have hg1 := hrun_w.1; dsimp only [expectedWrite] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "              have haw_eq : (a_w : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val : ℕ) : ℤ) * 4 := by",
      "                have ha := haddrO_all c₁ i₁ hlt₁; have ha1 := hrun_w.2.1; dsimp only [expectedWrite] at ha1; rw [ha] at ha1; injection ha1 with ha1; injection ha1 with ha1; exact ha1.symm",
      "              have hlt₂ : (L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c₂ i₂; rw [hg] at hsr_g; by_contra hge; simp [hge] at hsr_g",
      "              have hdisj_int : a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w := by",
      "                have hapart := (hmem₀.2.1 _ rfl 0 _ rfl ⟨⟨_, hlt₁⟩, ()⟩ _ .w32 ⟨_, rfl, _, eval_out_addr (M₀ := M₀) F₀.hintO _, rfl⟩).1",
      "                have ha := haddrX_all c₂ i₂ hlt₂",
      "                rw [ha] at hsr_a; injection hsr_a with hsr_a; injection hsr_a with hsr_a",
      s!"                have hsep := hapart {xInIdx} _ rfl (fun h => by cases h.1) ⟨⟨_, hlt₂⟩, ()⟩ _ .w32 ⟨_, rfl, _, eval_x_addr (M₀ := M₀) F₀.hintX _, rfl⟩",
      "                simp only [Width.bytes] at hsep; omega",
      "              exact ⟨hdisj_int, fun y cell hy => hNoStraddle y cell hy a_w a_r hdisj_int⟩",
      s!"            have hone : GridOneWriter M₀ (gridEnvV L {B}) (fun _ _ => res.writes) := by",
      "              intro c₁ i₁ sw₁ a₁ hsw₁ hrun₁ c₂ i₂ sw₂ a₂ hsw₂ hrun₂ hov",
      "              rw [hw_eq, List.mem_singleton] at hsw₁ hsw₂; subst hsw₁; subst hsw₂",
      "              have hlt₁ : (L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c₁ i₁; have hg1 := hrun₁.1; dsimp only [expectedWrite] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "              have hlt₂ : (L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val < sz₀." ++ sizeField ++ " := by",
      "                have hg := hguard_all c₂ i₂; have hg2 := hrun₂.1; dsimp only [expectedWrite] at hg2; rw [hg] at hg2; by_contra hge; simp [hge] at hg2",
      "              have ha₁ : (a₁ : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₁.val).x * " ++ s!"{B}" ++ " + i₁.val : ℕ) : ℤ) * 4 := by",
      "                have ha := haddrO_all c₁ i₁ hlt₁; have h1 := hrun₁.2.1; dsimp only [expectedWrite] at h1; rw [ha] at h1; injection h1 with h1; injection h1 with h1; exact h1.symm",
      "              have ha₂ : (a₂ : ℤ) = paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c₂.val).x * " ++ s!"{B}" ++ " + i₂.val : ℕ) : ℤ) * 4 := by",
      "                have ha := haddrO_all c₂ i₂ hlt₂; have h2 := hrun₂.2.1; dsimp only [expectedWrite] at h2; rw [ha] at h2; injection h2 with h2; injection h2 with h2; exact h2.symm",
      "              simp only [expectedWrite, Width.bytes] at hov ⊢",
      "              exact ⟨by omega, trivial⟩",
      s!"            let sim := TensorLean.Spec.ValHelpers.simOfPureExecFull paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) body_noCollAsync hsym hfitM0 hstv hite_all",
      s!"            let aux := TensorLean.Spec.ValHelpers.auxOfPureExecFull paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) body_noCollAsync hsym hfitM0 hstv hite_all",
      s!"            have hw8 : ∀ (c : Fin L.nctaid.size) (i : Fin {B}), ∀ sw ∈ (fun (_ : Fin L.nctaid.size) (_ : Fin {B}) => res.writes) c i, sw.width.bytes ≤ 8 :=",
      "              fun _ _ sw hsw => by rw [hw_eq, List.mem_singleton] at hsw; subst hsw; decide",
      "            constructor",
      "            {",
      "            intro g_f hrun hfin",
      "            have hsound := sgrid_finished_finalMem_sound_of_noClc",
      "              (sim := sim) (aux := aux)",
      "              (hnoClc := fun _ loc hloc op hop => by rw [hloc] at hop; cases hop)",
      "              regs hcells hm8 hrsi hone hw8 hrun hfin",
      s!"            dsimp only [memSpec, MemSpec.of, LoweredSpec.of, {sp.specShortName}, Spec.Lowering.lower]",
      "            intro sz s input hpre",
      "            have F := extract_pre_facts (sz := sz) hL hpre",
      s!"            have hNeq : sz.{sizeField} = sz₀.{sizeField} := by have := F.hN_eq.symm.trans F₀.hN_eq; omega",
      "            intro view hview",
      "            simp only [List.mem_filter, List.mem_singleton] at hview",
      "            obtain ⟨rfl, _⟩ := hview",
      "            intro ⟨k, _⟩",
      "            have hk0 : k.val < sz₀." ++ sizeField ++ " := hNeq ▸ k.isLt",
      s!"            have hcx_lt : k.val / {B} < L.nctaid.x := by rw [F₀.hgx]; omega",
      s!"            have hgrid : InGrid L {B} ⟨k.val / {B}, 0, 0⟩ (k.val % {B}) := ⟨hcx_lt, by simp [F₀.hgy], by simp [F₀.hgz], Nat.mod_lt _ (by decide)⟩",
      "            obtain ⟨c, i, hpos, hival⟩ := exists_fin_of_inGrid hgrid",
      s!"            have hidx_eq : (L.nctaid.pos c.val).x * {B} + i.val = k.val := by rw [hpos, hival]; dsimp; omega",
      s!"            have hrun_sw : expectedWrite.RunsAt (gridEnvV L {B} c i) M₀ (paramInt L {outOff} .w64 + (k.val : ℤ) * 4).toNat := by",
      "              have hg := hguard_all c i; rw [hidx_eq] at hg",
      "              have ha := haddrO_all c i (hidx_eq ▸ hk0); rw [hidx_eq] at ha",
      s!"              have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F₀.ho_0; omega",
      s!"              have hcast : (((paramInt L {outOff} .w64 + (k.val : ℤ) * 4).toNat : ℕ) : ℤ) = paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := Int.toNat_of_nonneg hnn",
      "              refine ⟨by simpa [expectedWrite, hk0] using hg, by simpa [expectedWrite, hcast] using ha, ?_⟩",
      "              simp only [expectedWrite, Width.bytes]; omega",
      s!"            obtain ⟨c', i', sw', v, hsw'_mem, _, hrun', hrd', hag'⟩ := hsound.2.1 c i expectedWrite _ (by rw [hw_eq]; exact List.mem_singleton_self _) hrun_sw",
      "            rw [hw_eq, List.mem_singleton] at hsw'_mem; subst hsw'_mem",
      "            have hlt' : (L.nctaid.pos c'.val).x * " ++ s!"{B}" ++ " + i'.val < sz₀." ++ sizeField ++ " := by",
      "              have hg := hguard_all c' i'; have hg1 := hrun'.1; dsimp only [expectedWrite, summaryE] at hg1; rw [hg] at hg1; by_contra hge; simp [hge] at hg1",
      "            have hidx' : (L.nctaid.pos c'.val).x * " ++ s!"{B}" ++ " + i'.val = k.val := by",
      "              have ha := haddrO_all c' i' hlt'; have ha1 := hrun'.2.1; dsimp only [expectedWrite, summaryE] at ha1; rw [ha] at ha1; injection ha1 with ha1; injection ha1 with ha1",
      s!"              have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F₀.ho_0; omega",
      "              omega",
      "            have hx'_ev : expectedAddrX.evalVal (gridEnvV L " ++ s!"{B}" ++ " c' i') M₀ = some (.int (paramInt L " ++ s!"{xOff}" ++ " .w64 + (k.val : ℤ) * 4).toNat) := by",
      "              have hx := haddrX_all c' i' hlt'; rw [hidx'] at hx",
      s!"              have hnn : 0 ≤ paramInt L {xOff} .w64 + (k.val : ℤ) * 4 := (F.hX_ld k).1",
      "              rwa [Int.toNat_of_nonneg hnn]",
      s!"            have hval_ev : expectedWrite.val.evalVal (gridEnvV L {B} c' i') M₀ =",
      s!"                some (.num .fp32 (((input.{alphaField} * input.{xField}[k] + input.{biasField} : 𝕜) : ExtReal 𝕜))) := by",
      "              exact TensorLean.Spec.ValHelpers.evalVal_ffma_f32 rfl",
      s!"                (by simp only [SymTerm.evalVal]; exact TensorLean.Spec.ValHelpers.gridEnvV_param_float c' i' F.hloadAl)",
      "                (TensorLean.Spec.ValHelpers.evalVal_initCell_of_load hx'_ev (F.hX_ld k).2)",
      s!"                (by simp only [SymTerm.evalVal]; exact TensorLean.Spec.ValHelpers.gridEnvV_param_float c' i' F.hloadBi)",
      "            have hv_eq := Val.Agree.eq_of_num (hag' _ hval_ev)",
      "            subst hv_eq",
      "            simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, cast_eq, Option.map_some, Spec.HasShape.shape_dim, Spec.HasShape.shape_scalar, Spec.Shape.getElem_eq_at, GetElem.getElem, Spec.Shape.at, Spec.Lowering.tensor_nil, Spec.Lowering.Tolerance.elemHolds_none]",
      "            dsimp (config := { instances := true }) only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.Lowering.instHasSpecEntryTypeα, Tensor]",
      "            simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte]",
      "            rw [eval_out_addr (M₀ := CellFnMem.of g_f.global) F.hintO k.val]",
      "            dsimp only [deref]",
      s!"            have hnn : 0 ≤ paramInt L {outOff} .w64 + (k.val : ℤ) * 4 := by have := F.ho_0; omega",
      "            rw [TensorLean.Spec.ValHelpers.read_cellFnMem_fp32_of_rd hnn hrd']",
      "            rfl",
      "            }",
      "            {",
      "              intro hAlignX",
      "              have hinv0 := GridInv.init (sim := sim) (aux := aux) regs hcells hm8 hrsi",
      "              cases hterm : pureSimpleF32Total ⟨" ++ s!"{B}" ++ ", 1, 1⟩ paramSpecs (.const 1) initPureRegs0 [] body with",
      "              | none => have hc := checkTermExec_eq; rw [hterm] at hc; simp [checkTermExec] at hc",
      "              | some tres =>",
      "                have hc := checkTermExec_eq; rw [hterm] at hc",
      "                simp only [checkTermExec, Bool.and_eq_true, List.all_eq_true] at hc",
      "                obtain ⟨hr_all, hw_all⟩ := hc",
      "                refine sgrid_simpleF32_terminates paramSpecs_valid hLaunch hcluster (by decide) (by decide) (by decide) (by decide) hterm ?_ ?_ ?_",
      "                · intro off hoff",
      "                  simp [paramSpecs] at hoff",
      "                  rcases hoff with rfl | rfl",
      "                  · exact ⟨_, F₀.hloadAl⟩",
      "                  · exact ⟨_, F₀.hloadBi⟩",
      "                · intro c i r hr hgd",
      "                  have hrc := hr_all r hr; simp only [Bool.and_eq_true, symTermEq_iff] at hrc",
      "                  obtain ⟨hrg, hra⟩ := hrc; rw [hrg] at hgd; rw [hra]",
      "                  have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                    have hg := hguard_all c i; simp only [expectedTermGuard, summaryE, SymTerm.evalVal, hg, Fn2.evalVal, Fn2.isData, Fn2.eval] at hgd",
      "                    by_contra hge; simp [hge] at hgd",
      "                  have hg1 : expectedGuard.evalVal (gridEnvV L " ++ s!"{B}" ++ " c i) M₀ = some (.int 1) := by",
      "                    simpa [hlt] using hguard_all c i",
      "                  have hx := haddrX_all c i hlt",
      "                  have hld := F₀.hX_ld ⟨_, hlt⟩",
      "                  have hinM := (hmem₀.1 _ rfl).1 _ (List.Mem.head _) _ rfl ⟨⟨_, hlt⟩, ()⟩ _ _ .w32 (eval_x_addr (M₀ := M₀) F₀.hintX _) rfl",
      "                  have h64 : paramInt L " ++ s!"{xOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      "                  refine ⟨_, _, hx, hld.1, h64, by omega, hld.2, fun g hreach => ?_⟩",
      "                  obtain ⟨_, _, _, hmemInv⟩ := hinv0.star hone hw8 hreach",
      "                  refine hmemInv.readsEq c i _ .w32 ⟨⟨expectedGuard, expectedAddrX, .w32⟩, ?_, hg1, ?_, rfl, by simp [Width.bytes]; omega⟩",
      "                  · rw [hr_eq]; simp",
      "                  · rwa [Int.toNat_of_nonneg hld.1]",
      "                · intro c i w hw hgd",
      "                  have hwc := hw_all w hw; simp only [Bool.and_eq_true, symTermEq_iff] at hwc",
      "                  obtain ⟨hwg, hwa⟩ := hwc; rw [hwg] at hgd; rw [hwa]",
      "                  have hlt : (L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val < sz₀." ++ sizeField ++ " := by",
      "                    have hg := hguard_all c i; simp only [expectedTermGuard, summaryE, SymTerm.evalVal, hg, Fn2.evalVal, Fn2.isData, Fn2.eval] at hgd",
      "                    by_contra hge; simp [hge] at hgd",
      "                  have hinM := (hmem₀.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨⟨_, hlt⟩, ()⟩ _ _ .w32 (eval_out_addr (M₀ := M₀) F₀.hintO _) rfl",
      "                  have h64 : paramInt L " ++ s!"{outOff}" ++ " .w64 + (((L.nctaid.pos c.val).x * " ++ s!"{B}" ++ " + i.val : ℕ) : ℤ) * 4 < 2 ^ 64 := by have := hinM.2; simp only [Width.bytes] at this; omega",
      "                  exact ⟨_, haddrO_all c i hlt, by have := F₀.ho_0; omega, h64, by have := F₀.ho_0; omega⟩",
      "            }",
      "",
      s!"/-- **End-to-End Post-Memory Functional Correctness (`{sp.specShortName}`)**",
      "Proves directly over concrete multi-CTA `SGridStep*` execution that every finished state `g_f`",
      "satisfies the literal official postcondition `(memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global)`. -/",
      "theorem functional_holds {L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true))",
      s!"    \{g_f : SGridConfig 𝕜 L.nctaid.size {B}}",
      "    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)",
      "    (hfin : g_f.Finished) :",
      "    (memSpec (𝕜 := 𝕜)).post L M₀ (CellFnMem.of g_f.global) :=",
      "  (functional_core hL hSp hcells hm8 hAlignOut hNoStraddle).1 hrun hfin",
      "",
      s!"/-- **Operational Multi-CTA `SGridStep*` Termination (`{sp.specShortName}`)**",
      "Proves directly over concrete `SGridStep L` (zero abstract `SyncBridge`/`NoCircularWait`) that",
      "every valid launch reaches a `g_f.Finished` state. -/",
      "theorem functional_terminates {L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hcells : MemRead.CellsDisjoint M₀)",
      "    (hm8 : M₀.CellsLe8)",
      s!"    (hAlignX : paramInt L {xOff} .w64 % 4 = 0)",
      s!"    (hAlignOut : paramInt L {outOff} .w64 % 4 = 0)",
      "    (hNoStraddle : ∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →",
      s!"      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →",
      "        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true)) :",
      s!"    ∃ g_f : SGridConfig 𝕜 L.nctaid.size {B},",
      "      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished :=",
      "  (functional_core hL hSp hcells hm8 hAlignOut hNoStraddle).2 hAlignX",
      "",
      "end EndToEndPostProof",
      "",
      "#print axioms functional_holds",
      "#print axioms functional_terminates"
    ]

  String.intercalate "\n" (header ++ bodyLines ++ ["", s!"end {nsPrefix}.Functional", ""])

end TensorLean.Cert
