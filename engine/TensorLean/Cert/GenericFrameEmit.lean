import Reconstruct.FootprintCert
import Reconstruct.FootprintCertT
import TensorLean.Cert.TermEmit
import TensorLean.Spec.Discovery

/-!
# Generic Affine / Scalar `SGridStep*` Frame & Footprint Synthesizer (`TensorLean.Cert.GenericFrameEmit`)

Zero kernel-name hardcoding! Purely from the operational footprint AST (`fpExecStmt`) and
the parsed `MemSpec` metadata (`OfficialSpecInfo` — works identically for arbitrary external
`--spec-file <MySpec.lean>` or official `Lowered.*` specs), automatically recognizes:

1. **`affine1D`**: Any 1D grid-indexed elementwise kernel (`idx = ctaid.x * B + tid.x` via
   `mad.lo`, guarded by `idx < N` via `setp.lt` / `¬setp.ge` / `¬setp.le`, storing 1 element of
   width `.w32` or `.w64` at `outBase + mul.wide(idx, elemBytes)`).
2. **`scalar0`**: Any single-thread scalar kernel (`block = ⟨1, 1, 1⟩`, unconditional store at
   `outBase = param outOff .w64`).

Synthesizes a standalone, zero-`sorryAx`, zero-`native_decide` end-to-end
`theorem sgrid_frame_and_footprint` proving directly over concrete multi-CTA `SGridStep*`:
  `(memSpec (𝕜 := 𝕜)).frame L M₀ (CellFnMem.of g.global)` AND `OutputCell` footprint soundness.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.FootprintCert
open PtxSem.Symbolic.Reconstruct.FootprintCertT
open TensorLean.Spec

/-- Kind of recognized `idx = ctaid.x * B + tid.x` linear index expression. -/
inductive AffineIdxKind where
  | madLo (bIdx : Basic)
  | shlOr (shiftBits : Nat)
  deriving Repr, DecidableEq

/-- Kind of recognized `idx < N` guard in a 1D affine store. -/
inductive AffineGuardKind where
  | pnotGe (bCmp : Basic)
  | pnotLe (bCmp : Basic)
  | lt (bCmp : Basic)
  deriving Repr, DecidableEq

/-- Structural plan recognized purely from `fpExecStmtT` AST + `OfficialSpecInfo` (no kernel names). -/
inductive GenericFramePlan where
  | affine1D
      (blockX       : Nat)
      (idxKind      : AffineIdxKind)
      (guardKind    : AffineGuardKind)
      (bMul         : Basic)
      (bAdd         : Basic)
      (outWidth     : Width)
      (outVar       : String)
      (outParamIdx  : Nat)
      (outSubOff    : Nat)
      (outTotalOff  : Nat)
      (outPtrTy     : String)
      (outElemTy    : String)
      (nVar         : String)
      (nParamIdx    : Nat)
      (nSubOff      : Nat)
      (nTotalOff    : Nat)
      (nSrcTy       : String)
      (sizeField    : String)
      (inputCount   : Nat)
      (sizeInputIdx : Nat)
      (gridInputIdx : Nat)
  | scalar0
      (outWidth     : Width)
      (outVar       : String)
      (outParamIdx  : Nat)
      (outSubOff    : Nat)
      (outTotalOff  : Nat)
      (outPtrTy     : String)
      (outElemTy    : String)
  deriving Repr

/-- Strip outer `.pointer (...)` wrapper to extract the element `SrcType` expression. -/
private def stripPointerSrcType (tyExpr : String) : Option String :=
  let s := tyExpr.trimAscii.toString
  let s := if s.startsWith "(" && s.endsWith ")" then ((s.drop 1).dropEnd 1).toString.trimAscii.toString else s
  if s.startsWith ".pointer " then
    some ((s.drop 9).toString.trimAscii.toString)
  else none

/-- Lookup `(paramIdx, subOff, totalOff, srcTypeExpr)` for a `binding` source variable `varName`. -/
private def lookupBindingParam (sp : OfficialSpecInfo) (varName : String) :
    Option (Nat × Nat × Nat × String) :=
  match sp.bindingTable.find? (fun e => e.1 == varName) with
  | none => none
  | some (_, pName, subOff, tyExpr) =>
    match sp.paramsTable.zipIdx.find? (fun ((nm, _, _), _) => nm == pName) with
    | none => none
    | some ((_, baseOff, _), pIdx) => some (pIdx, subOff, baseOff + subOff, tyExpr)

/-- Match `mad.lo(ctaid.x, B, tid.x)` or `(ctaid.x << k) | tid.x` with `B = 2^k`. -/
private def matchLinearIdx (t : SymTerm) (B : Nat) : Option AffineIdxKind :=
  match t with
  | .app3 (.madLo ⟨bIdx, .w32⟩) (.var (.sreg .ctaidX)) (.const cB) (.var (.sreg .tidX)) =>
    if cB == (B : Int) then some (.madLo bIdx) else none
  | .app3 (.madLo ⟨bIdx, .w32⟩) (.const cB) (.var (.sreg .ctaidX)) (.var (.sreg .tidX)) =>
    if cB == (B : Int) then some (.madLo bIdx) else none
  | .app2 (.ibin .or ⟨.b, .w32⟩)
      (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const k))
      (.var (.sreg .tidX)) =>
    if 0 ≤ k && k ≤ 31 && (2 ^ k.toNat == B) then some (.shlOr k.toNat) else none
  | .app2 (.ibin .or ⟨.b, .w32⟩)
      (.var (.sreg .tidX))
      (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const k)) =>
    if 0 ≤ k && k ≤ 31 && (2 ^ k.toNat == B) then some (.shlOr k.toNat) else none
  | _ => none

/-- Match `idx < N` guard against `.var (.param nOff .w32)`. -/
private def matchLtGuard (g idxTerm : SymTerm) : Option (AffineGuardKind × Nat) :=
  match g with
  | .app1 .pnot (.app2 (.setp .ge ⟨bCmp, .w32⟩) lhs (.var (.param nOff .w32))) =>
    if lhs == idxTerm then some (.pnotGe bCmp, nOff) else none
  | .app1 .pnot (.app2 (.setp .le ⟨bCmp, .w32⟩) (.var (.param nOff .w32)) rhs) =>
    if rhs == idxTerm then some (.pnotLe bCmp, nOff) else none
  | .app2 (.setp .lt ⟨bCmp, .w32⟩) lhs (.var (.param nOff .w32)) =>
    if lhs == idxTerm then some (.lt bCmp, nOff) else none
  | _ => none

/-- Match `add64(param outOff .w64, mulWide(idxTerm, elemBytes))`. -/
private def matchAffineAddr (addr : SymTerm) (B elemBytes : Nat) :
    Option (Nat × AffineIdxKind × Basic × Basic × SymTerm) :=
  match addr with
  | .app2 (.ibin .add ⟨bAdd, .w64⟩) (.var (.param outOff .w64))
      (.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const cEb)) =>
    if cEb == (elemBytes : Int) then
      match matchLinearIdx idxTerm B with
      | some idxKind => some (outOff, idxKind, bMul, bAdd, idxTerm)
      | none => none
    else none
  | .app2 (.ibin .add ⟨bAdd, .w64⟩)
      (.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const cEb)) (.var (.param outOff .w64)) =>
    if cEb == (elemBytes : Int) then
      match matchLinearIdx idxTerm B with
      | some idxKind => some (outOff, idxKind, bMul, bAdd, idxTerm)
      | none => none
    else none
  | _ => none

/-- Structurally recognize a generic `affine1D` or `scalar0` frame/footprint proof plan
    directly from `fpExecStmtT` + `OfficialSpecInfo` (zero kernel-name hardcoding). -/
def detectGenericFrame (stmt : Stmt) (sp : OfficialSpecInfo) : Option GenericFramePlan := do
  let out ← fpExecStmtT (stmtAsyncDsts stmt) [] [] .empty [] stmt
  if !out.loops.isEmpty then none
  match out.ops with
  | [.memStore _ [g] addr w 1] =>
    if sp.blockShape.y != 1 || sp.blockShape.z != 1 || sp.blockShape.x == 0 then none
    let B := sp.blockShape.x
    let (outOff, idxKind, bMul, bAdd, idxTerm) ← matchAffineAddr addr B w.bytes
    let (gKind, nOff) ← matchLtGuard g idxTerm
    let outVar ← sp.outVarName
    let nVar ← sp.sizeVarName
    let sf ← sp.sizeFieldName
    let szIdx ← sp.sizeInputIdx
    let gdIdx ← sp.gridInputIdx
    let (outPIdx, outSubOff, outTotOff, outPtrTy) ← lookupBindingParam sp outVar
    let (nPIdx, nSubOff, nTotOff, nSrcTy) ← lookupBindingParam sp nVar
    if outTotOff != outOff || nTotOff != nOff then none
    let outElemTy ← stripPointerSrcType outPtrTy
    some (.affine1D B idxKind gKind bMul bAdd w outVar outPIdx outSubOff outOff outPtrTy outElemTy
      nVar nPIdx nSubOff nOff nSrcTy sf sp.inputCount szIdx gdIdx)
  | [.memStore _ [] (.var (.param outOff .w64)) w 1] =>
    if sp.blockShape != ⟨1, 1, 1⟩ then none
    let outVar ← sp.outVarName
    let (outPIdx, outSubOff, outTotOff, outPtrTy) ← lookupBindingParam sp outVar
    if outTotOff != outOff then none
    let outElemTy ← stripPointerSrcType outPtrTy
    some (.scalar0 w outVar outPIdx outSubOff outOff outPtrTy outElemTy)
  | _ => none

/-- Build `rcases hLow with ⟨...⟩` pattern binding `hN_in` at `szIdx` and `hG_in` at `gdIdx`. -/
private def buildInputsRcasesPattern (total szIdx gdIdx : Nat) : String :=
  let names := (List.range total).map fun i =>
    if i == szIdx then "hN_in"
    else if i == gdIdx then "hG_in"
    else "_"
  "⟨" ++ String.intercalate ", " names ++ "⟩"

/-- Emit the complete, zero-`sorryAx`, zero-`native_decide` end-to-end `sgrid_frame_and_footprint`
    proof for ANY brand-new external or official kernel matching `GenericFramePlan`. -/
def emitGenericSgridFrame (sp : OfficialSpecInfo) (plan : GenericFramePlan) : List String :=
  match plan with
  | .affine1D B idxKind gKind bMul bAdd w outVar outPIdx outSubOff outOff outPtrTy outElemTy
      nVar nPIdx nSubOff nOff nSrcTy sizeField inputCount szIdx gdIdx =>
    let wStr := emitWidth w
    let eb := w.bytes
    let bMulStr := emitBasic bMul
    let bAddStr := emitBasic bAdd
    let (tidxTermDef, tidxEvalProof) := match idxKind with
      | .madLo bIdx =>
        (s!"  SymTerm.app3 (.madLo ⟨{emitBasic bIdx}, .w32⟩) (.var (.sreg .ctaidX)) (.const {B}) (.var (.sreg .tidX))",
         s!"                      TensorLean.Spec.ConcreteHelpers.eval_madLo32_linear (B := {B}) (cx := cx) (tx := tx) hEnvCx hEnvTx (by omega) (by decide) (by omega) (by omega)")
      | .shlOr k =>
        (s!"  SymTerm.app2 (.ibin .or ⟨.b, .w32⟩) (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const {k})) (.var (.sreg .tidX))",
         s!"                      TensorLean.Spec.ConcreteHelpers.eval_shl_or32_linear (k := {k}) (cx := cx) (tx := tx) hEnvCx hEnvTx (by decide) (by exact htx_lt) (by omega)")
    let (pcExpr, guardLemma, guardArgNote) := match gKind with
      | .pnotGe bCmp =>
        (s!"SymTerm.app1 .pnot (SymTerm.app2 (.setp .ge ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32)))",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_ge32",
         "pnotGe")
      | .pnotLe bCmp =>
        (s!"SymTerm.app1 .pnot (SymTerm.app2 (.setp .le ⟨{emitBasic bCmp}, .w32⟩) (.var (.param {nOff} .w32)) tidxTerm)",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_le32",
         "pnotLe")
      | .lt bCmp =>
        (s!"SymTerm.app2 (.setp .lt ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "TensorLean.Spec.ConcreteHelpers.eval_setp_lt32",
         "lt")
    let _ := guardArgNote
    let rcasesPat := buildInputsRcasesPattern inputCount szIdx gdIdx
    [ s!"/-! ## Generic Auto-Synthesized 1D Affine `SGridStep*` Frame & Footprint Bridge (`{sp.specShortName}`) -/",
      "",
      "private def tidxTerm : SymTerm :=",
      tidxTermDef,
      "",
      "private def expectedPc : SymTerm :=",
      s!"  {pcExpr}",
      "",
      "private def expectedAddr : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩)",
      s!"    (.var (.param {outOff} .w64))",
      s!"    (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const {eb}))",
      "",
      "private def checkFpSpec : Option FpExecOutT → Bool",
      "  | some out =>",
      "    out.loops.isEmpty &&",
      "    match out.ops with",
      s!"    | [.memStore _ [g] addr {wStr} 1] => symTermEq g expectedPc && symTermEq addr expectedAddr",
      "    | _ => false",
      "  | none => false",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkFpSpec_eq :",
      "    checkFpSpec (fpExecStmtT (stmtAsyncDsts body) [] [] .empty [] body) = true := by rfl",
      "",
      "section GenericSpecProof",
      "variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "  [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
      "",
      s!"/-- Every output cell of `{sp.specShortName}` lowered at `(L, M₀)`. -/",
      "def OutputCellOf (L : Launch 𝕜) (M₀ : Mem 𝕜) (b : Addr) (w : Width) : Prop :=",
      "  ∀ sz s i,",
      "    (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀ →",
      "    OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀ b w",
      "",
      "private theorem eval_out_addr {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) (k : ℕ) :",
      "    Spec.Lowering.eval binding params L M₀",
      s!"      (Layout.Expr.var {reprStr outVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64 + (k : ℤ) * {eb}) ({outElemTy})) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "",
      "private structure ConcretePreFacts (L : Launch 𝕜) (sz : Sizes) : Prop where",
      s!"  hntid     : L.ntid = some ⟨{B}, 1, 1⟩",
      s!"  hloadOut  : L.param.load {outOff} .w64 = some (.int (paramInt L {outOff} .w64))",
      s!"  hintOut   : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)",
      s!"  hout_0    : 0 ≤ paramInt L {outOff} .w64",
      s!"  hout_lt   : paramInt L {outOff} .w64 < 2 ^ 64",
      s!"  hloadN    : L.param.load {nOff} .w32 = some (.int (paramInt L {nOff} .w32))",
      s!"  hN_eq     : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ)",
      s!"  hN_lt     : sz.{sizeField} < 2 ^ 31",
      s!"  hgx       : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B}",
      "",
      "private theorem extract_concrete_pre {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes}",
      "    {s : (memSpec (𝕜 := 𝕜)).State sz} {i : (memSpec (𝕜 := 𝕜)).In sz}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hpre : (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀) :",
      "    ConcretePreFacts L sz := by",
      s!"  have hpOut := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr outVar}",
      s!"    (params[{outPIdx}]'(by decide)) {outSubOff} ({outPtrTy}) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hpN := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr nVar}",
      s!"    (params[{nPIdx}]'(by decide)) {nSubOff} ({nSrcTy}) .w32 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hoffOut : (params[{outPIdx}]'(by decide)).offset + {outSubOff} = {outOff} := rfl",
      s!"  have hoffN : (params[{nPIdx}]'(by decide)).offset + {nSubOff} = {nOff} := rfl",
      "  rw [hoffOut] at hpOut; rw [hoffN] at hpN",
      s!"  dsimp only [LoweredSpec.of, MemSpec.of, memSpec, {sp.specShortName}, Spec.Lowering.lower] at hpre",
      "  rcases hpre with ⟨_, hLow⟩",
      "  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow",
      s!"  rcases hLow with {rcasesPat}",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hpN.2.1] at hN_in hG_in",
      s!"  have hN_signed : signedBits .w32 (paramInt L {nOff} .w32) = (sz.{sizeField} : ℤ) := by omega",
      s!"  have hN_eq : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ) ∧ sz.{sizeField} < 2 ^ 31 := by",
      s!"    have hnn : 0 ≤ signedBits .w32 (paramInt L {nOff} .w32) := by omega",
      "    have ⟨hlt, hs⟩ := (signedBits_nonneg_iff_of_fits hpN.2.2.1 hpN.2.2.2).mp hnn",
      "    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩",
      "  rw [hN_signed] at hG_in",
      s!"  have hgx : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B} := by",
      "    have h1 := hG_in.1",
      "    rw [Int.tdiv_eq_ediv_of_nonneg (by omega)] at h1",
      "    omega",
      "  exact ⟨hL.1, hpOut.1, hpOut.2.1, hpOut.2.2.1, hpOut.2.2.2, hpN.1, hN_eq.1, hN_eq.2, hgx⟩",
      "",
      "private theorem outputCell_of_idx {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes}",
      s!"    (hintOut : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64))",
      s!"    \{k : ℕ} (hk : k < sz.{sizeField}) :",
      "    OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀",
      s!"      (paramInt L {outOff} .w64 + (k : ℤ) * {eb}) {wStr} := by",
      s!"  dsimp only [OutputCell, memSpec, MemSpec.of, {sp.specShortName}]",
      s!"  refine ⟨_, rfl, _, List.Mem.head _, _, rfl, ⟨⟨k, hk⟩, ()⟩, ({outElemTy}), ?_, rfl⟩",
      "  exact eval_out_addr (M₀ := M₀) hintOut k",
      "",
      s!"/-- End-to-end concrete multi-CTA `SGridStep*` frame & footprint soundness bound directly to",
      s!"    `{sp.specShortName}` (`memSpec.frame` + `OutputCell`), auto-synthesized with zero hardcoding. -/",
      "theorem sgrid_frame_and_footprint {L : Launch 𝕜}",
      s!"    \{regs : Fin L.nctaid.size → Fin {B} → RegFile 𝕜} \{M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hm8 : M₀.CellsLe8)",
      "    (hNoPair : ∀ a : Addr,",
      "      (∀ sz s i, (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀ →",
      "        ∀ p w, OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀ p w ∨",
      "               OutputBufferCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L p w →",
      "          (a : ℤ) + 8 ≤ p ∨ p + w.bytes ≤ a) →",
      "      ∀ base d lo hi, base < a → a < base + d.bytes → M₀.rd base ≠ some ⟨d, .pair lo hi⟩)",
      s!"    \{g : SGridConfig 𝕜 L.nctaid.size {B}}",
      "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
      "    (memSpec (𝕜 := 𝕜)).frame L M₀ (CellFnMem.of g.global) ∧",
      "    ∀ c : Fin L.nctaid.size, ∀ op ∈ (g.ctas c).sh.inflight,",
      "      AsyncOpAllowed (OutputCellOf L M₀) (fun _ _ => True) (stmtAsyncDsts body) op := by",
      "  have hSp' := hSp",
      "  dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'",
      "  have F₀ := extract_concrete_pre hL hpre₀",
      "  cases hfp : fpExecStmtT (stmtAsyncDsts body) [] [] .empty [] body with",
      "  | none =>",
      "    have hchk := checkFpSpec_eq; rw [hfp] at hchk; simp [checkFpSpec] at hchk",
      "  | some out =>",
      "    have hchk := checkFpSpec_eq; rw [hfp] at hchk",
      "    simp only [checkFpSpec, Bool.and_eq_true, List.isEmpty_iff] at hchk",
      "    obtain ⟨hloops_nil, hops_chk⟩ := hchk",
      "    cases hops : out.ops with",
      "    | nil => simp [hops] at hops_chk",
      "    | cons op0 rest =>",
      "      cases rest with",
      "      | cons _ _ => simp [hops] at hops_chk",
      "      | nil =>",
      "        cases op0 with",
      "        | store _ _ _ _ _ | load _ _ _ _ => simp [hops] at hops_chk",
      "        | memStore site0 pc0 addr0 w0 cnt0 =>",
      "          cases pc0 with",
      "          | nil => simp [hops] at hops_chk",
      "          | cons g0 pcRest =>",
      "            cases pcRest with",
      "            | cons _ _ => simp [hops] at hops_chk",
      "            | nil =>",
      "              cases w0 <;> simp [hops] at hops_chk",
      "              cases cnt0 with",
      "              | zero => simp at hops_chk",
      "              | succ cnt1 =>",
      "                cases cnt1 with",
      "                | succ _ => simp at hops_chk",
      "                | zero =>",
      "                  simp only [Bool.and_eq_true] at hops_chk",
      "                  have hg0 : g0 = expectedPc := (symTermEq_iff g0 expectedPc).mp hops_chk.1",
      "                  have haddr0 : addr0 = expectedAddr := (symTermEq_iff addr0 expectedAddr).mp hops_chk.2",
      "                  subst hg0; subst haddr0",
      "                  have hmain := sgrid_footprint_of_fpExecT_noPairStraddle",
      "                    (body := body) (hints := []) (assumes := []) (out := out)",
      "                    (L := L) (regs := regs) (M₀ := M₀)",
      "                    (AW := OutputCellOf L M₀) (AR := fun _ _ => True)",
      "                    hfp ?_ hm8 ?_ hsteps",
      "                  · refine ⟨fun a hfar_mem => ?_, hmain.2⟩",
      "                    change g.global.rd a = M₀.rd a",
      "                    have hfar_aw : ∀ b w, OutputCellOf L M₀ b w → b + w.bytes ≤ a ∨ a + 8 ≤ b := by",
      "                      intro b w haw",
      "                      have h := hfar_mem sz₀ s₀ i₀ hpre₀ (b : ℤ) w (Or.inl (haw sz₀ s₀ i₀ hpre₀))",
      "                      dsimp only [Addr] at *",
      "                      rcases h with h | h",
      "                      · right; exact_mod_cast h",
      "                      · left; exact_mod_cast h",
      "                    exact hmain.1 a hfar_aw (hNoPair a hfar_mem)",
      "                  · intro c tid",
      "                    let cx : ℕ := (L.nctaid.pos c.val).x",
      "                    let tx : ℕ := tid.val",
      "                    have hcx_lt : cx < L.nctaid.x := (dim3_pos_lt c.isLt).1",
      s!"                    have htx_lt : tx < {B} := tid.isLt",
      s!"                    have hcx_le : cx * {B} < sz₀.{sizeField} := by",
      s!"                      have h1 : cx < (sz₀.{sizeField} + {B - 1}) / {B} := F₀.hgx ▸ hcx_lt",
      "                      omega",
      s!"                    have hidx_lt31 : cx * {B} + tx < 2 ^ 31 := by",
      s!"                      have := F₀.hN_lt; omega",
      "                    let env : Var → Option ℤ := fun",
      "                      | .sreg .ctaidX => some (cx : ℤ)",
      "                      | .sreg .tidX => some (tx : ℤ)",
      s!"                      | .param {outOff} .w64 => some (paramInt L {outOff} .w64)",
      s!"                      | .param {nOff} .w32 => some (paramInt L {nOff} .w32)",
      "                      | _ => none",
      "                    have hcta_param : (L.cta c.val).param = L.param := Launch.param_cta L c.val",
      s!"                    have hcta_ntid : (L.cta c.val).ntid = some ⟨{B}, 1, 1⟩ := by",
      "                      unfold Launch.cta; simp [hcluster, Dim3.size, F₀.hntid]",
      "                    have hcta_ctaid : (L.cta c.val).ctaid = L.nctaid.pos c.val := by",
      "                      unfold Launch.cta; simp [hcluster, Dim3.size]",
      "                    have hcta_cluster : (L.cta c.val).cluster = ⟨1, 1, 1⟩ := by",
      "                      unfold Launch.cta; simp [hcluster, Dim3.size]",
      "                    have hEnvOk : FpEnvOk (L.cta c.val) tid.val env := {",
      "                      noInit := fun _ _ => rfl",
      "                      sreg32 := fun sr _ v hv z hz => by",
      "                        cases sr <;> simp [env] at hz",
      "                        · subst hz",
      "                          simp [Launch.sreg, hcta_ntid, Launch.localTid, Launch.clustered, hcta_cluster, Dim3.size] at hv",
      "                          rw [Nat.mod_eq_of_lt htx_lt] at hv; subst hv; exact ⟨rfl, by omega⟩",
      "                        · subst hz",
      "                          simp [Launch.sreg, hcta_ctaid, hcta_cluster, Launch.rankOf, Launch.clustered,",
      "                            Dim3.size, show ({ x := 1, y := 1, z := 1 } : Dim3).pos 0 = ⟨0, 0, 0⟩ from rfl] at hv",
      "                          subst hv; exact ⟨rfl, by omega⟩",
      "                      sreg64 := fun sr hw _ _ _ hz => by cases sr <;> simp [env, SReg.width] at hw hz",
      "                      param := fun off w v hv z hz => by",
      "                        rw [hcta_param] at hv; cases w <;> simp [env] at hz",
      s!"                        · by_cases hN_off : off = {nOff}",
      "                          · subst hN_off; simp at hz; subst hz",
      "                            rw [F₀.hloadN] at hv; injection hv with hv; subst hv",
      "                            have hN := F₀.hN_lt; have hNe := F₀.hN_eq",
      s!"                            have hmodN : paramInt L {nOff} .w32 % (2 ^ 32 : ℤ) = paramInt L {nOff} .w32 := Int.emod_eq_of_lt (by omega) (by omega)",
      "                            refine ⟨by simp [Val.bits?, Width.bits, hmodN], by simp [Val.Fits, Width.bits]; omega⟩",
      "                          · simp [hN_off] at hz",
      s!"                        · by_cases hOut_off : off = {outOff}",
      "                          · subst hOut_off; simp at hz; subst hz",
      "                            rw [F₀.hloadOut] at hv; injection hv with hv; subst hv",
      "                            have hout0 := F₀.hout_0; have houtlt := F₀.hout_lt",
      "                            refine ⟨by simp [Val.bits?, Width.bits, Int.emod_eq_of_lt hout0 houtlt], by simp [Val.Fits, Width.bits]; exact ⟨hout0, houtlt⟩⟩",
      "                          · simp [hOut_off] at hz",
      "                    }",
      "                    refine ⟨env, hEnvOk, (fun _ hp => by cases hp), ?_, (fun vc hvc => by rw [hloops_nil] at hvc; cases hvc)⟩",
      "                    intro op hop; rw [hops, List.mem_singleton] at hop; subst hop; intro hpc",
      "                    have hpc0 : expectedPc.eval env ≠ some 0 := hpc expectedPc List.mem_cons_self",
      "                    have hEnvCx : env (.sreg .ctaidX) = some (cx : ℤ) := rfl",
      "                    have hEnvTx : env (.sreg .tidX) = some (tx : ℤ) := rfl",
      s!"                    have hEnvOut : env (.param {outOff} .w64) = some (paramInt L {outOff} .w64) := rfl",
      s!"                    have hEnvN : env (.param {nOff} .w32) = some (sz₀.{sizeField} : ℤ) := by",
      s!"                      change some (paramInt L {nOff} .w32) = some (sz₀.{sizeField} : ℤ); rw [F₀.hN_eq]",
      s!"                    have htidx_ev : tidxTerm.eval env = some ((cx * {B} + tx : ℕ) : ℤ) :=",
      tidxEvalProof,
      "                    have hg_ev : expectedPc.eval env = some (if cx * " ++ s!"{B} + tx < sz₀.{sizeField} then 1 else 0) :=",
      s!"                      {guardLemma} htidx_ev hEnvN hidx_lt31 F₀.hN_lt",
      s!"                    have hlt_N : cx * {B} + tx < sz₀.{sizeField} := by",
      "                      by_contra hge; apply hpc0; rw [hg_ev]; simp [hge]",
      s!"                    have hcell0 : OutputCell ((memSpec (𝕜 := 𝕜)).spec sz₀) params binding L M₀ (paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb}) {wStr} :=",
      "                      outputCell_of_idx F₀.hintOut hlt_N",
      "                    have hinMem := TensorLean.Spec.ConcreteHelpers.outputCell_inMem_gen (hall sz₀ s₀ i₀ hpre₀).1 hcell0",
      s!"                    have h64_lo : 0 ≤ paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb} := hinMem.1",
      s!"                    have h64_hi : paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb} < 2 ^ 64 := by",
      s!"                      have h1 := hinMem.2; simp only [Width.bytes] at h1; omega",
      s!"                    have hbase_nat : ((paramInt L {outOff} .w64).toNat : ℤ) = paramInt L {outOff} .w64 := Int.toNat_of_nonneg F₀.hout_0",
      s!"                    have haddr_ev : expectedAddr.eval env = some (paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb}) := by",
      s!"                      have hev := TensorLean.Spec.ConcreteHelpers.eval_add64_mulWide (bMul := {bMulStr}) (bAdd := {bAddStr}) (outOff := {outOff})",
      s!"                        (base := (paramInt L {outOff} .w64).toNat) (idx := cx * {B} + tx) (elemBytes := {eb})",
      "                        (by rw [hbase_nat]; exact hEnvOut) htidx_ev hidx_lt31 (by decide) (by rw [hbase_nat]; exact F₀.hout_lt)",
      "                        (by rw [hbase_nat]; exact h64_hi)",
      "                      rw [hbase_nat] at hev; exact hev",
      s!"                    refine ⟨by decide, paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb}, haddr_ev, ?_⟩",
      "                    intro j hj; have hj0 : j = 0 := by omega",
      "                    subst hj0; simp only [Nat.zero_mul, add_zero]",
      "                    intro sz' s' i' hpre'",
      "                    have F' := extract_concrete_pre hL hpre'",
      s!"                    have hNeq : sz'.{sizeField} = sz₀.{sizeField} := by have := F'.hN_eq.symm.trans F₀.hN_eq; omega",
      s!"                    have htoNat : ((paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb}).toNat : ℤ) = paramInt L {outOff} .w64 + ((cx * {B} + tx : ℕ) : ℤ) * {eb} := Int.toNat_of_nonneg h64_lo",
      "                    rw [htoNat]; exact outputCell_of_idx F'.hintOut (hNeq ▸ hlt_N)",
      "                  · refine ⟨2 ^ 64 + 16, ?_, ?_⟩",
      "                    · intro b w haw",
      "                      have hlt := TensorLean.Spec.ConcreteHelpers.outputCell_inMem_gen (hall sz₀ s₀ i₀ hpre₀).1 (haw sz₀ s₀ i₀ hpre₀)",
      "                      left; have hle : (b : Nat) + w.bytes ≤ 2 ^ 64 := by exact_mod_cast hlt.2",
      "                      exact Nat.le_trans hle (by decide)",
      "                    · intro b w d haw _ _ _",
      "                      have hlt := TensorLean.Spec.ConcreteHelpers.outputCell_inMem_gen (hall sz₀ s₀ i₀ hpre₀).1 (haw sz₀ s₀ i₀ hpre₀)",
      "                      have hle : (b : Nat) + w.bytes ≤ 2 ^ 64 := by exact_mod_cast hlt.2",
      "                      exact Nat.ne_of_gt (Nat.lt_of_le_of_lt hle (by decide))",
      "",
      "end GenericSpecProof",
      "",
      "#print axioms sgrid_frame_and_footprint"
    ]
  | .scalar0 w outVar outPIdx outSubOff outOff outPtrTy outElemTy =>
    let wStr := emitWidth w
    [ s!"/-! ## Generic Auto-Synthesized Scalar `SGridStep*` Frame & Footprint Bridge (`{sp.specShortName}`) -/",
      "",
      s!"private def expectedAddr : SymTerm := .var (.param {outOff} .w64)",
      "",
      "private def checkFpSpec : Option FpExecOut → Bool",
      "  | some out =>",
      "    out.loops.isEmpty &&",
      "    match out.ops with",
      s!"    | [.memStore _ [] addr {wStr} 1] => symTermEq addr expectedAddr",
      "    | _ => false",
      "  | none => false",
      "",
      "set_option maxHeartbeats 8000000 in",
      "private theorem checkFpSpec_eq :",
      "    checkFpSpec (fpExecStmt (stmtAsyncDsts body) [] [] [] body) = true := by rfl",
      "",
      "section GenericSpecProof",
      "variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "  [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
      "",
      s!"/-- Every output cell of `{sp.specShortName}` lowered at `(L, M₀)`. -/",
      "def OutputCellOf (L : Launch 𝕜) (M₀ : Mem 𝕜) (b : Addr) (w : Width) : Prop :=",
      "  ∀ sz s i,",
      "    (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀ →",
      "    OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀ b w",
      "",
      "private theorem eval_out_addr0 {L : Launch 𝕜} {M₀ : Mem 𝕜}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) :",
      "    Spec.Lowering.eval binding params L M₀",
      s!"      (Layout.Expr.var {reprStr outVar} + ((0 : ℕ) : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64) ({outElemTy})) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "",
      "private theorem outputCell_zero {L : Launch 𝕜} {M₀ : Mem 𝕜} (sz : Sizes)",
      s!"    (hintOut : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) :",
      "    OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀",
      s!"      (paramInt L {outOff} .w64) {wStr} := by",
      s!"  dsimp only [OutputCell, memSpec, MemSpec.of, {sp.specShortName}]",
      s!"  refine ⟨_, rfl, _, List.Mem.head _, _, rfl, ⟨⟨0, by decide⟩, ()⟩, ({outElemTy}), ?_, rfl⟩",
      "  exact eval_out_addr0 (M₀ := M₀) hintOut",
      "",
      s!"/-- End-to-end concrete `SGridStep*` frame & footprint soundness bound directly to",
      s!"    `{sp.specShortName}` (`memSpec.frame` + `OutputCell`), auto-synthesized with zero hardcoding. -/",
      "theorem sgrid_frame_and_footprint {L : Launch 𝕜}",
      "    {regs : Fin L.nctaid.size → Fin 1 → RegFile 𝕜} {M₀ : Mem 𝕜}",
      "    (hL : CudaLaunchFits (memSpec (𝕜 := 𝕜)) L)",
      "    (hSp : (memSpec (𝕜 := 𝕜)).pre L M₀)",
      "    (hm8 : M₀.CellsLe8)",
      "    (hNoPair : ∀ a : Addr,",
      "      (∀ sz s i, (LoweredSpec.of ((memSpec (𝕜 := 𝕜)).spec sz) params binding L).pre s i M₀ →",
      "        ∀ p w, OutputCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L M₀ p w ∨",
      "               OutputBufferCell ((memSpec (𝕜 := 𝕜)).spec sz) params binding L p w →",
      "          (a : ℤ) + 8 ≤ p ∨ p + w.bytes ≤ a) →",
      "      ∀ base d lo hi, base < a → a < base + d.bytes → M₀.rd base ≠ some ⟨d, .pair lo hi⟩)",
      "    {g : SGridConfig 𝕜 L.nctaid.size 1}",
      "    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g) :",
      "    (memSpec (𝕜 := 𝕜)).frame L M₀ (CellFnMem.of g.global) ∧",
      "    ∀ c : Fin L.nctaid.size, ∀ op ∈ (g.ctas c).sh.inflight,",
      "      AsyncOpAllowed (OutputCellOf L M₀) (fun _ _ => True) (stmtAsyncDsts body) op := by",
      "  have hSp' := hSp",
      "  dsimp only [memSpec, MemSpec.of] at hSp'",
      "  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'",
      s!"  have hpOut := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL {reprStr outVar}",
      s!"    (params[{outPIdx}]'(by decide)) {outSubOff} ({outPtrTy}) .w64 rfl (List.getElem_mem _) rfl (fun _ h => nomatch h)",
      s!"  have hoffOut : (params[{outPIdx}]'(by decide)).offset + {outSubOff} = {outOff} := rfl",
      "  rw [hoffOut] at hpOut",
      "  cases hfp : fpExecStmtT (stmtAsyncDsts body) [] [] .empty [] body with",
      "  | none =>",
      "    have hchk := checkFpSpec_eq; rw [hfp] at hchk; simp [checkFpSpec] at hchk",
      "  | some out =>",
      "    have hchk := checkFpSpec_eq; rw [hfp] at hchk",
      "    simp only [checkFpSpec, Bool.and_eq_true, List.isEmpty_iff] at hchk",
      "    obtain ⟨hloops_nil, hops_chk⟩ := hchk",
      "    cases hops : out.ops with",
      "    | nil => simp [hops] at hops_chk",
      "    | cons op0 rest =>",
      "      cases rest with",
      "      | cons _ _ => simp [hops] at hops_chk",
      "      | nil =>",
      "        cases op0 with",
      "        | store _ _ _ _ _ | load _ _ _ _ => simp [hops] at hops_chk",
      "        | memStore site0 pc0 addr0 w0 cnt0 =>",
      "          cases pc0 with",
      "          | cons _ _ => simp [hops] at hops_chk",
      "          | nil =>",
      "            cases w0 <;> simp [hops] at hops_chk",
      "            cases cnt0 with",
      "            | zero => simp at hops_chk",
      "            | succ cnt1 =>",
      "              cases cnt1 with",
      "              | succ _ => simp at hops_chk",
      "              | zero =>",
      "                have haddr0 : addr0 = expectedAddr := (symTermEq_iff addr0 expectedAddr).mp hops_chk",
      "                subst haddr0",
      "                have hmain := sgrid_footprint_of_fpExec_noPairStraddle",
      "                  (body := body) (hints := []) (out := out)",
      "                  (L := L) (regs := regs) (M₀ := M₀)",
      "                  (AW := OutputCellOf L M₀) (AR := fun _ _ => True)",
      "                  hfp ?_ hm8 ?_ hsteps",
      "                · refine ⟨fun a hfar_mem => ?_, hmain.2⟩",
      "                  change g.global.rd a = M₀.rd a",
      "                  have hfar_aw : ∀ b w, OutputCellOf L M₀ b w → b + w.bytes ≤ a ∨ a + 8 ≤ b := by",
      "                    intro b w haw",
      "                    have h := hfar_mem sz₀ s₀ i₀ hpre₀ (b : ℤ) w (Or.inl (haw sz₀ s₀ i₀ hpre₀))",
      "                    dsimp only [Addr] at *",
      "                    rcases h with h | h",
      "                    · right; exact_mod_cast h",
      "                    · left; exact_mod_cast h",
      "                  exact hmain.1 a hfar_aw (hNoPair a hfar_mem)",
      "                · intro c tid",
      "                  let env : Var → Option ℤ := fun",
      s!"                    | .param {outOff} .w64 => some (paramInt L {outOff} .w64)",
      "                    | _ => none",
      "                  have hcta_param : (L.cta c.val).param = L.param := Launch.param_cta L c.val",
      "                  have hloadOut : L.param.load " ++ s!"{outOff}" ++ " .w64 = some (.int (paramInt L " ++ s!"{outOff}" ++ " .w64)) := hpOut.1",
      "                  have hout0 : 0 ≤ paramInt L " ++ s!"{outOff}" ++ " .w64 := hpOut.2.2.1",
      "                  have houtlt : paramInt L " ++ s!"{outOff}" ++ " .w64 < 2 ^ 64 := hpOut.2.2.2",
      "                  have hEnvOk : FpEnvOk (L.cta c.val) tid.val env := {",
      "                    noInit := fun _ _ => rfl",
      "                    sreg32 := fun sr _ _ _ _ hz => by cases sr <;> simp [env] at hz",
      "                    sreg64 := fun sr hw _ _ _ hz => by cases sr <;> simp [env, SReg.width] at hw hz",
      "                    param := fun off w v hv z hz => by",
      "                      rw [hcta_param] at hv; cases w <;> simp [env] at hz",
      s!"                      by_cases hOut_off : off = {outOff}",
      "                      · subst hOut_off; simp at hz; subst hz",
      "                        rw [hloadOut] at hv; injection hv with hv; subst hv",
      "                        refine ⟨by simp [Val.bits?, Width.bits, Int.emod_eq_of_lt hout0 houtlt], by simp [Val.Fits, Width.bits]; exact ⟨hout0, houtlt⟩⟩",
      "                      · simp [hOut_off] at hz",
      "                  }",
      "                  refine ⟨env, hEnvOk, ?_, fun vc hvc => by rw [hloops_nil] at hvc; cases hvc⟩",
      "                  intro op hop; rw [hops, List.mem_singleton] at hop; subst hop; intro _",
      s!"                  refine ⟨by decide, paramInt L {outOff} .w64, rfl, ?_⟩",
      "                  intro j hj; have hj0 : j = 0 := by omega",
      "                  subst hj0; simp only [Nat.zero_mul, add_zero]",
      "                  intro sz' s' i' _",
      s!"                  have htoNat : ((paramInt L {outOff} .w64).toNat : ℤ) = paramInt L {outOff} .w64 := Int.toNat_of_nonneg hpOut.2.2.1",
      "                  rw [htoNat]; exact outputCell_zero sz' hpOut.2.1",
      "                · refine ⟨2 ^ 64 + 16, ?_, ?_⟩",
      "                  · intro b w haw",
      "                    have hlt := TensorLean.Spec.ConcreteHelpers.outputCell_inMem_gen (hall sz₀ s₀ i₀ hpre₀).1 (haw sz₀ s₀ i₀ hpre₀)",
      "                    left; have hle : (b : Nat) + w.bytes ≤ 2 ^ 64 := by exact_mod_cast hlt.2",
      "                    exact Nat.le_trans hle (by decide)",
      "                  · intro b w d haw _ _ _",
      "                    have hlt := TensorLean.Spec.ConcreteHelpers.outputCell_inMem_gen (hall sz₀ s₀ i₀ hpre₀).1 (haw sz₀ s₀ i₀ hpre₀)",
      "                    have hle : (b : Nat) + w.bytes ≤ 2 ^ 64 := by exact_mod_cast hlt.2",
      "                    exact Nat.ne_of_gt (Nat.lt_of_le_of_lt hle (by decide))",
      "",
      "end GenericSpecProof",
      "",
      "#print axioms sgrid_frame_and_footprint"
    ]

end TensorLean.Cert
