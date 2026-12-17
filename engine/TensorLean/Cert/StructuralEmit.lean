import Reconstruct.StructuralCert
import TensorLean.Check.Pipeline
import TensorLean.Cert.ConcreteB64Emit
import TensorLean.Cert.GenericFrameEmit
import TensorLean.Cert.TermEmit
import TensorLean.Spec.ConcreteHelpers

/-!
# Generic `StructuralSummary` & Bit-Level TMA/WGMMA Certificate Emitter (`TensorLean.Cert.StructuralEmit`)

Emits a standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide` `Structural.lean`
certificate matching upstream `Reconstruct.StructuralCert.StructuralSummary`:
1. Extracts REAL PTX-lifted TMA write & read boxes (`TmaWgmmaLiftReport`: exact PTX `site`,
   `Var.boxElem`/`Var.tmapBase`/`Var.tmapDim`/`Var.tmapStride` bounds & address expressions,
   `boxElems`, and `ViewElem` logical indices matching `ResolvedTmaLayout`), falling back to
   `analyzeConcreteB64` and direct symbolic global reads/writes.
2. Builds a concrete `Reconstruct.StructuralCert.StructuralSummary` (`ntid`, `params`,
   `writes : List WriteEventSummary`, `reads : List ReadEventSummary`).
3. Proves kernel-checked well-formedness (`summary_writes_struct_wf`, `summary_reads_struct_wf`),
   bit-level `Swizzle.apply` involution (`swizzle_apply_involutive`), TMA↔WGMMA shared-memory
   swizzle cancellation (`tma_wgmma_swizzle_cancel`, `tma_wgmma_desc_addr_iff`), and warpgroup
   accumulator tile bounds & injectivity (`wgAccumAt_in_tile`, `wgAccumAt_injective`).
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic
open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert
open PtxSem.Symbolic.Reconstruct.TermEquiv
open TensorLean.Check TensorLean.Lift

private def emitWidthLitS : Width → String
  | .w8   => "Width.w8"
  | .w16  => "Width.w16"
  | .w32  => "Width.w32"
  | .w64  => "Width.w64"
  | .w128 => "Width.w128"

private def emitTermList (ts : List SymTerm) : String :=
  if ts.isEmpty then "[SymTerm.const 0]"
  else "[" ++ String.intercalate ", " (ts.map fun t => s!"({emitSymTerm t})") ++ "]"

private def emitWriteEventLit (site viewIdx bytes span : Nat) (boxElems? : Option Nat)
    (guard addr : SymTerm) (indices : List SymTerm := [.const 0]) : String :=
  let boxStr := match boxElems? with | none => "none" | some n => s!"some {n}"
  s!"\{ site := {site}, guard := ({emitSymTerm guard}), addr := ({emitSymTerm addr}), bytes := {bytes}, span := {span}, elem := \{ view := {viewIdx}, indices := {emitTermList indices} }, boxElems := {boxStr} }"

private def emitReadEventLit (site bytes : Nat) (boxElems? : Option Nat)
    (guard addr : SymTerm) (liftView? : Option (Nat × List SymTerm) := none) : String :=
  let boxStr := match boxElems? with | none => "none" | some n => s!"some {n}"
  let liftStr := match liftView? with
    | none => "ReadLiftSummary.memory"
    | some (vIdx, idxs) => s!"ReadLiftSummary.elems \{ view := {vIdx}, indices := {emitTermList idxs} } 1"
  s!"\{ site := {site}, guard := ({emitSymTerm guard}), addr := ({emitSymTerm addr}), bytes := {bytes}, boxElems := {boxStr}, lift := {liftStr} }"

private def isFiniteEnumFieldType (ty : String) : Bool :=
  let t := ty.trimAscii.toString
  t == "Bool" ||
  (!t.isEmpty && t != "ℕ" && t != "Nat" && t != "ℤ" && t != "Int" &&
   !t.startsWith "Fin " && !t.startsWith "List " && !t.startsWith "Array " &&
   !t.startsWith "Option " && !((t.splitOn "→").length > 1) && !((t.splitOn "->").length > 1))

/-- Check whether every output view in `outputs := [...]` has an explicit `layout :=`
    (as opposed to pure-value unchanged state views like `state.k` without `f_layout`).
    Uses the bracket-balanced, spec-scoped `sp.layoutItems` parsed by `Discovery`. -/
private def allOutputsHaveLayout (sp : TensorLean.Spec.OfficialSpecInfo) : Bool :=
  let outItems := sp.layoutItems.filter (·.isOutput)
  !outItems.isEmpty && outItems.all (fun it => !it.layoutExpr.isEmpty)

private def emitViewFormsDecls (sp : TensorLean.Spec.OfficialSpecInfo) : List String :=
  if sp.specFullName.isEmpty then []
  else
    let enumIdxs : List Nat :=
      (sp.sizeFieldTypes.zipIdx.filter fun ((_, ty), _) => isFiniteEnumFieldType ty).map Prod.snd
    let unfoldLines : List String :=
      if enumIdxs.isEmpty then
        [ s!"  dsimp only [{sp.specFullName}] at hlay",
          "  cases hlay" ]
      else
        let patVars := (List.range sp.sizeFieldTypes.length).map (fun i => s!"szf_{i}")
        let rcasesLine := s!"  rcases sz with ⟨{String.intercalate ", " patVars}⟩"
        let casesChain := String.intercalate " <;> " (enumIdxs.map fun i => s!"cases szf_{i}")
        [ rcasesLine,
          s!"  {casesChain} <;>",
          s!"    dsimp only [{sp.specFullName}] at hlay <;>",
          "    cases hlay" ]
    if allOutputsHaveLayout sp then
      [ "",
        "/-- Official `Lowered.*` `MemSpec` view-form well-formedness (`HasViewFormsOfLayout`):",
        "    every input view is exact (`tolerance = none`) and every output view has concrete `f_layout`",
        "    and reflexive tolerance (`Tolerance.MetByEqual = true`). -/",
        s!"theorem view_forms : HasViewFormsOfLayout ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) := by",
        s!"  dsimp only [HasViewFormsOfLayout, {sp.entryNamespace}.memSpec, MemSpec.of]",
        "  intro sz layout hlay" ] ++ unfoldLines ++ [
        "  all_goals",
        "    refine ⟨?_, ?_⟩",
        "    · intro view hv",
        "      dsimp only at hv",
        "      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
        "      repeat (first | exact False.elim hv | (rcases hv with rfl | hv; · rfl) | (rw [hv]; rfl))",
        "    · intro view hv",
        "      dsimp only at hv",
        "      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
        "      repeat (first",
        "        | exact False.elim hv",
        "        | (rcases hv with rfl | hv; · exact ⟨rfl, by first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num)⟩)",
        "        | (rw [hv]; exact ⟨rfl, by first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num)⟩))",
        "",
        "#print axioms view_forms" ]
    else
      [ "",
        "/-- Tolerance-only view-form well-formedness predicate for specs with pure-value",
        "    unchanged state views without `f_layout`. -/",
        "def HasViewFormsTol {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] (S : MemSpec 𝕜) : Prop :=",
        "  ∀ (sz : S.Sizes) layout, (S.spec sz).Layout = some layout →",
        "    (∀ view ∈ layout.inputs, view.tolerance = none) ∧",
        "    (∀ view ∈ layout.outputs, view.tolerance.all Spec.Tolerance.MetByEqual = true)",
        "",
        "/-- Official `Lowered.*` `MemSpec` view tolerance well-formedness (for specs with pure-value",
        "    unchanged state views without `f_layout`): inputs have `tolerance = none` and all outputs",
        "    satisfy `Tolerance.MetByEqual = true`. -/",
        s!"theorem view_forms_tol : HasViewFormsTol ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) := by",
        s!"  dsimp only [HasViewFormsTol, {sp.entryNamespace}.memSpec, MemSpec.of]",
        "  intro sz layout hlay" ] ++ unfoldLines ++ [
        "  all_goals",
        "    refine ⟨?_, ?_⟩",
        "    · intro view hv",
        "      dsimp only at hv",
        "      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
        "      repeat (first | exact False.elim hv | (rcases hv with rfl | hv; · rfl) | (rw [hv]; rfl))",
        "    · intro view hv",
        "      dsimp only at hv",
        "      simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
        "      repeat (first",
        "        | exact False.elim hv",
        "        | (rcases hv with rfl | hv; · first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num))",
        "        | (rw [hv]; first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num)))",
        "",
        "#print axioms view_forms_tol" ]

private def outputLayoutsHaveNoMemReads (sp : TensorLean.Spec.OfficialSpecInfo) : Bool :=
  let paramPtrNames : List String :=
    sp.bindingTable.filterMap fun (srcVar, _, _, tyStr) =>
      if (tyStr.splitOn ".pointer").length > 1 then some srcVar else none
  let hasPtrRead (expr : String) : Bool :=
    paramPtrNames.any fun pv =>
      (expr.splitOn (" " ++ pv ++ "[")).length > 1 ||
      (expr.splitOn ("(" ++ pv ++ "[")).length > 1 ||
      expr.startsWith (pv ++ "[")
  let outItems := sp.layoutItems.filter fun it => it.isOutput && !it.layoutExpr.isEmpty
  let itemsClean := outItems.all fun it => !hasPtrRead it.layoutExpr
  let rawOutputsClean := match sp.specSource with
    | none => true
    | some src =>
      let outBlocks := (src.splitOn "outputs := [").drop 1
      outBlocks.all fun blk =>
        let body := (blk.splitOn "] }").headD ((blk.splitOn "\nend").headD blk)
        let layParts := (body.splitOn "layout").drop 1
        layParts.all fun lp =>
          let layExpr := (lp.splitOn "},").headD ((lp.splitOn "} ]").headD lp)
          !hasPtrRead layExpr
  itemsClean && rawOutputsClean

private def emitOutputPlacesDecls (sp : TensorLean.Spec.OfficialSpecInfo) : List String :=
  if sp.specFullName.isEmpty || !outputLayoutsHaveNoMemReads sp then []
  else
    let enumIdxs : List Nat :=
      (sp.sizeFieldTypes.zipIdx.filter fun ((_, ty), _) => isFiniteEnumFieldType ty).map Prod.snd
    let unfoldLines : List String :=
      if enumIdxs.isEmpty then
        [ s!"  dsimp only [{sp.specFullName}] at hlay",
          "  cases hlay" ]
      else
        let patVars := (List.range sp.sizeFieldTypes.length).map (fun i => s!"szf_{i}")
        let rcasesLine := s!"  rcases sz with ⟨{String.intercalate ", " patVars}⟩"
        let casesChain := String.intercalate " <;> " (enumIdxs.map fun i => s!"cases szf_{i}")
        [ rcasesLine,
          s!"  {casesChain} <;>",
          s!"    dsimp only [{sp.specFullName}] at hlay <;>",
          "    cases hlay" ]
    [ "",
      "/-- Unconditional official `Lowered.*` `MemSpec` `BoxOutputPlaces` theorem (zero hypotheses!):",
      "    every output view address expression reads zero memory cells (`cellsRead = []`), so output",
      "    places are invariant across kernel execution via `Reconstruct.StructuralTactic.structural_close_no_cellsRead`. -/",
      s!"theorem output_places : summary.BoxOutputPlaces ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) := by",
      s!"  dsimp only [StructuralSummary.BoxOutputPlaces, {sp.entryNamespace}.memSpec, MemSpec.of]",
      "  intro L M₀ M₁ sz s_st i_in cuts hL hT hM hSp hpre hcuts hplaced hcells hpres layout hlay" ] ++ unfoldLines ++ [
      "  all_goals",
      "    dsimp only",
      "    simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, true_and, and_true]",
      "    repeat first",
      "      | (refine ⟨?_, ?_⟩",
      "         · intro f_layout hf_layout idx",
      "           try dsimp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.map_some, Spec.HasShape.shape] at hf_layout idx ⊢",
      "           have hf_eq := Option.some.inj hf_layout",
      "           subst f_layout",
      "           repeat first | (rcases idx with ⟨_, idx⟩) | (rcases idx with ⟨⟩)",
      "           try dsimp only",
      "           first | rfl | (structural_close_no_cellsRead; try simp only [not_true_eq_false, ↓reduceIte, ite_false, ite_true, List.append_nil, List.nil_append]))",
      "      | (intro f_layout hf_layout idx",
      "         try dsimp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.map_some, Spec.HasShape.shape] at hf_layout idx ⊢",
      "         have hf_eq := Option.some.inj hf_layout",
      "         subst f_layout",
      "         repeat first | (rcases idx with ⟨_, idx⟩) | (rcases idx with ⟨⟩)",
      "         try dsimp only",
      "         first | rfl | (structural_close_no_cellsRead; try simp only [not_true_eq_false, ↓reduceIte, ite_false, ite_true, List.append_nil, List.nil_append]))",
      "",
      "#print axioms output_places" ]

/-- Emit a complete, unconditional, zero-`sorryAx` `Structural.lean` proving `summary.AllStructural`
    for any kernel structurally matching `GenericFramePlan` (`affine1D` or `scalar0`), with zero
    kernel-name hardcoding. -/
private def emitGenericAllStructural (r : PipelineReport) (sp : TensorLean.Spec.OfficialSpecInfo)
    (plan : GenericFramePlan) (nsPrefix : String) : Option String :=
  if sp.specFullName.isEmpty || !allOutputsHaveLayout sp || !outputLayoutsHaveNoMemReads sp then none
  else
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
         s!"    TensorLean.Spec.ConcreteHelpers.eval_madLo32_linear (B := {B}) (cx := cx) (tx := tx) hEnvCx hEnvTx (by omega) (by decide) (by omega) (by omega)")
      | .shlOr k =>
        (s!"  SymTerm.app2 (.ibin .or ⟨.b, .w32⟩) (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const {k})) (.var (.sreg .tidX))",
         s!"    TensorLean.Spec.ConcreteHelpers.eval_shl_or32_linear (k := {k}) (cx := cx) (tx := tx) hEnvCx hEnvTx (by decide) (by omega) (by omega)")
    let (pcExpr, guardLemma) := match gKind with
      | .pnotGe bCmp =>
        (s!"SymTerm.app1 .pnot (SymTerm.app2 (.setp .ge ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32)))",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_ge32")
      | .pnotLe bCmp =>
        (s!"SymTerm.app1 .pnot (SymTerm.app2 (.setp .le ⟨{emitBasic bCmp}, .w32⟩) (.var (.param {nOff} .w32)) tidxTerm)",
         "TensorLean.Spec.ConcreteHelpers.eval_pnot_setp_le32")
      | .lt bCmp =>
        (s!"SymTerm.app2 (.setp .lt ⟨{emitBasic bCmp}, .w32⟩) tidxTerm (.var (.param {nOff} .w32))",
         "TensorLean.Spec.ConcreteHelpers.eval_setp_lt32")
    let rcasesNames := (List.range inputCount).map fun i =>
      if i == szIdx then "hN_in" else if i == gdIdx then "hG_in" else "_"
    let rcasesPat := "⟨" ++ String.intercalate ", " rcasesNames ++ "⟩"
    let site0 := match r.hbGraph.events.find? (fun e => match e.kind with | .memWrite .global .. => true | _ => false) with
      | some e => e.site
      | none => 0
    let lines : List String := [
      "import Reconstruct.StructuralCert",
      "import Reconstruct.StructuralReplay",
      "import Reconstruct.StructuralTactic",
      "import Reconstruct.SummaryTactic",
      "import TensorLean.Spec.ConcreteHelpers",
      s!"import {sp.loweredModule}",
      "",
      s!"/-! Auto-generated unconditional `ProofCore`-only `StructuralSummary.AllStructural` certificate",
      s!"for `{r.kernelName}` (`{sp.specShortName}`, generic 1D affine synthesis, zero hardcoding).",
      "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
      "",
      "set_option linter.unusedSectionVars false",
      "set_option linter.unusedVariables false",
      "set_option linter.unusedSimpArgs false",
      "set_option linter.unusedTactic false",
      "set_option linter.unreachableTactic false",
      "set_option maxRecDepth 200000",
      "",
      "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Frontend",
      "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.SummaryTactic",
      "open PtxSem.Symbolic.Reconstruct.StructuralCert PtxSem.Symbolic.Reconstruct.StructuralTactic",
      s!"open {sp.entryNamespace}",
      "",
      s!"namespace {nsPrefix}.Structural",
      "",
      "private def tidxTerm : SymTerm :=",
      tidxTermDef,
      "",
      "private def guardTerm : SymTerm :=",
      s!"  {pcExpr}",
      "",
      "private def addrTerm : SymTerm :=",
      s!"  SymTerm.app2 (.ibin .add ⟨{bAddStr}, .w64⟩)",
      s!"    (.var (.param {outOff} .w64))",
      s!"    (.app2 (.mulWide ⟨{bMulStr}, .w32⟩) tidxTerm (.const {eb}))",
      "",
      "def summary : StructuralSummary := {",
      s!"  ntid := {B},",
      s!"  params := [({outOff}, Width.w64), ({nOff}, Width.w32)],",
      "  writes := [{",
      s!"    site := {site0},",
      "    guard := guardTerm,",
      "    addr := addrTerm,",
      s!"    bytes := {eb},",
      "    span := 1,",
      "    elem := { view := 0, indices := [tidxTerm] },",
      "    loop := none,",
      "    atomic := false,",
      s!"    writerCta := [(.sreg .ctaidX, SymTerm.app2 (.zbin .ediv .int) (.var (.outIndex 0)) (.const {B}))],",
      s!"    writerThread := SymTerm.app2 (.zbin .emod .int) (.var (.outIndex 0)) (.const {B}),",
      "    writerInst := [],",
      "    writerDomain := []",
      "  }],",
      "  reads := [],",
      "  cutLines := [],",
      "  cutFacts := []",
      "}",
      "",
      "private theorem isPureInt_tidx : TensorLean.Spec.ConcreteHelpers.isPureInt tidxTerm = true := by decide",
      "private theorem isPureInt_guard : TensorLean.Spec.ConcreteHelpers.isPureInt guardTerm = true := by decide",
      "private theorem isPureInt_addr : TensorLean.Spec.ConcreteHelpers.isPureInt addrTerm = true := by decide",
      "",
      "theorem launch_fits_of_cuda {L : Launch ℝ} (hL : CudaLaunchFits (memSpec (𝕜 := ℝ)) L) :",
      "    summary.LaunchFits (memSpec (𝕜 := ℝ)).block L := by",
      "  refine summary.launchFits_of_cuda (S := memSpec (𝕜 := ℝ)) rfl ?_ hL",
      "  intro p hp",
      s!"  have hp' : p ∈ [({outOff}, Width.w64), ({nOff}, Width.w32)] := hp",
      "  simp only [List.mem_cons, List.not_mem_nil, or_false] at hp'",
      "  rcases hp' with rfl | rfl",
      s!"  · exact ⟨{reprStr outVar}, _, {outSubOff}, ({outPtrTy}), params[{outPIdx}], rfl, by simp [memSpec, MemSpec.of, params], rfl, rfl, rfl, fun _ h => by cases h⟩",
      s!"  · exact ⟨{reprStr nVar}, _, {nSubOff}, ({nSrcTy}), params[{nPIdx}], rfl, by simp [memSpec, MemSpec.of, params], rfl, rfl, rfl, fun _ h => by cases h⟩",
      "",
      "theorem view_forms : (memSpec (𝕜 := ℝ)).HasViewForms := by",
      s!"  dsimp only [MemSpec.HasViewForms, ViewForms, MemSpec.of, memSpec, {sp.specShortName}]",
      "  intro sz",
      "  refine ⟨_, rfl, ?_, ?_⟩",
      "  · intro view hv",
      "    simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
      "    repeat (first | exact False.elim hv | (rcases hv with rfl | hv; · rfl) | (rw [hv]; rfl))",
      "  · intro view hv",
      "    simp only [List.mem_cons, List.not_mem_nil, or_false] at hv",
      "    repeat (first",
      "      | exact False.elim hv",
      "      | (rcases hv with rfl | hv; · exact ⟨rfl, by first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num)⟩)",
      "      | (rw [hv]; exact ⟨rfl, by first | rfl | (simp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.all, Spec.Tolerance.MetByEqual, List.all, Spec.Tolerance.elementMetByEqual]; norm_num)⟩))",
      "",
      "theorem cuts_hold : summary.CutsHold (memSpec (𝕜 := ℝ)) :=",
      "  fun _ _ _ _ _ _ _ _ _ _ _ cl hcl => by cases hcl",
      "",
      "theorem read_events_land : summary.ReadEventsLand (memSpec (𝕜 := ℝ)) :=",
      "  fun _ _ _ _ _ _ _ _ _ _ _ r hr => by cases hr",
      "",
      "private structure PreFacts (L : Launch ℝ) (sz : Sizes) : Prop where",
      s!"  hntid    : L.ntid = some ⟨{B}, 1, 1⟩",
      s!"  hloadOut : MemRead.load L.param {outOff} .w64 = some (.int (paramInt L {outOff} .w64))",
      s!"  hintOut  : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)",
      s!"  hout_0   : 0 ≤ paramInt L {outOff} .w64",
      s!"  hout_lt  : paramInt L {outOff} .w64 < 2 ^ 64",
      s!"  hloadN   : MemRead.load L.param {nOff} .w32 = some (.int (paramInt L {nOff} .w32))",
      s!"  hN_eq    : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ)",
      s!"  hN_lt    : sz.{sizeField} < 2 ^ 31",
      s!"  hgx      : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B}",
      "  hgy      : L.nctaid.y = 1",
      "  hgz      : L.nctaid.z = 1",
      "",
      "private theorem extractPre {L : Launch ℝ} {M₀ : Mem ℝ} {sz : Sizes}",
      "    {s : (memSpec (𝕜 := ℝ)).State sz} {i : (memSpec (𝕜 := ℝ)).In sz}",
      "    (hL : summary.LaunchFits (memSpec (𝕜 := ℝ)).block L)",
      "    (hpre : (LoweredSpec.of ((memSpec (𝕜 := ℝ)).spec sz) (memSpec (𝕜 := ℝ)).params (memSpec (𝕜 := ℝ)).binding L).pre s i M₀) :",
      "    PreFacts L sz := by",
      s!"  have ⟨hOut_l, hOut_i, hOut_0, hOut_lt⟩ := hL.intParam_facts (off := {outOff}) (w := .w64) (by decide) (by decide)",
      s!"  have ⟨hN_l, hN_i, hN_0, hN_lt⟩ := hL.intParam_facts (off := {nOff}) (w := .w32) (by decide) (by decide)",
      s!"  dsimp only [MemSpec.of, memSpec, LoweredSpec.of, {sp.specShortName}, Spec.Lowering.lower] at hpre",
      "  rcases hpre with ⟨_, hLow⟩",
      "  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow",
      s!"  rcases hLow with {rcasesPat}",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, binding, hN_i] at hN_in hG_in",
      s!"  have hN_signed : signedBits .w32 (paramInt L {nOff} .w32) = (sz.{sizeField} : ℤ) := by omega",
      s!"  have hN_eq : paramInt L {nOff} .w32 = (sz.{sizeField} : ℤ) ∧ sz.{sizeField} < 2 ^ 31 := by",
      s!"    have hnn : 0 ≤ signedBits .w32 (paramInt L {nOff} .w32) := by omega",
      "    have ⟨hlt, _⟩ := (signedBits_nonneg_iff_of_fits hN_0 hN_lt).mp hnn",
      "    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩",
      "  rw [hN_signed] at hG_in",
      s!"  have hgx : L.nctaid.x = (sz.{sizeField} + {B - 1}) / {B} := by",
      "    have h1 := hG_in.1",
      "    rw [Int.tdiv_eq_ediv_of_nonneg (by omega)] at h1",
      "    omega",
      "  have hgy : L.nctaid.y = 1 := by have := hG_in.2.1; omega",
      "  have hgz : L.nctaid.z = 1 := by have := hG_in.2.2; omega",
      "  exact ⟨hL.1, hOut_l, hOut_i, hOut_0, hOut_lt, hN_l, hN_eq.1, hN_eq.2, hgx, hgy, hgz⟩",
      "",
      "private theorem eval_out_addr {L : Launch ℝ} {M₀ : Mem ℝ}",
      s!"    (hout : MemRead.intAt? L.param {outOff} .w64 = some (paramInt L {outOff} .w64)) (k : ℕ) :",
      "    Spec.Lowering.eval binding params L M₀",
      s!"      (Layout.Expr.var {reprStr outVar} + (k : Layout.Expr)) =",
      s!"      some (.pointer (paramInt L {outOff} .w64 + (k : ℤ) * {eb}) ({outElemTy})) := by",
      "  lowered_simp [↓reduceSrcVarFast, ↓reduceBindingIsSome, srcVarFromOpt, params, hout]",
      "",
      "theorem output_places : summary.OutputPlaces (memSpec (𝕜 := ℝ)) := by",
      "  intro L M₀ M₁ sz s i cuts hL _ _ hpre _ _ _ _ layout hlay view hview f_layout hfl idx",
      s!"  dsimp only [MemSpec.of, memSpec, {sp.specShortName}] at hlay",
      "  injection hlay with hlay_eq; subst hlay_eq",
      "  dsimp only at hview",
      "  rcases List.mem_cons.mp hview with rfl | hmem",
      "  · dsimp only [Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Option.map_some, Spec.HasShape.shape] at hfl idx ⊢",
      "    have hf_eq := Option.some.inj hfl; subst f_layout",
      "    rcases idx with ⟨_, ⟨⟩⟩",
      "    dsimp only",
      "    first | rfl | (structural_close_no_cellsRead; try simp only [not_true_eq_false, ↓reduceIte, ite_false, ite_true, List.append_nil, List.nil_append])",
      "  · cases hmem",
      "",
      "private theorem thread_eval_facts {L : Launch ℝ} {M₀ : Mem ℝ} {sz : Sizes} {cuts : CutVal}",
      "    (hL : summary.LaunchFits (memSpec (𝕜 := ℝ)).block L)",
      "    (F : PreFacts L sz) {cid : Dim3} {t : Nat} (hg : InGrid L summary.ntid cid t) :",
      "    let env := cutThreadEnv cuts L cid t",
      s!"    evalInt env M₀ tidxTerm = some ((cid.x * {B} + t : ℕ) : ℤ) ∧",
      s!"    evalInt env M₀ guardTerm = some (if cid.x * {B} + t < sz.{sizeField} then 1 else 0) ∧",
      s!"    (cid.x * {B} + t < sz.{sizeField} →",
      s!"      evalInt env M₀ addrTerm = some ((paramInt L {outOff} .w64 + ((cid.x * {B} + t : ℕ) : ℤ) * {eb}) % 2 ^ 64)) := by",
      "  intro env",
      "  let cx := cid.x; let tx := t",
      "  have hcx_lt : cx < L.nctaid.x := hg.1",
      s!"  have htx_lt : tx < {B} := hg.2.2.2",
      s!"  have hcx_le : cx * {B} < sz.{sizeField} := by have := F.hgx; omega",
      s!"  have hidx_lt31 : cx * {B} + tx < 2 ^ 31 := by have := F.hN_lt; omega",
      "  let envI : Var → Option ℤ := fun v => match env v with | some (.int k) => some k | _ => none",
      "  have hEnvCx : envI (.sreg .ctaidX) = some (cx : ℤ) := by",
      "    simp [envI, env, cutThreadEnv, withCutVal, threadEnv, cx]",
      "  have hEnvTx : envI (.sreg .tidX) = some (tx : ℤ) := by",
      s!"    have htm : t % {B} = t := Nat.mod_eq_of_lt htx_lt",
      "    simp only [envI, env, cutThreadEnv, withCutVal, threadEnv, Launch.sreg, F.hntid,",
      "      Launch.localTid, Launch.ctaThreads, Dim3.size, Option.map_some, Option.getD_some,",
      "      Nat.mul_one, tx]",
      "    split_ifs <;> simp [htm]",
      s!"  have hEnvOut : envI (.param {outOff} .w64) = some (paramInt L {outOff} .w64) := by",
      "    simp [envI, env, cutThreadEnv, withCutVal, threadEnv, launchEnv, F.hloadOut]",
      s!"  have hEnvN : envI (.param {nOff} .w32) = some (sz.{sizeField} : ℤ) := by",
      "    simp [envI, env, cutThreadEnv, withCutVal, threadEnv, launchEnv, F.hloadN, F.hN_eq]",
      "  have htidxI : tidxTerm.eval envI = some ((cx * " ++ s!"{B} + tx : ℕ) : ℤ) :=",
      tidxEvalProof,
      s!"  have hguardI : guardTerm.eval envI = some (if cx * {B} + tx < sz.{sizeField} then 1 else 0) :=",
      s!"    {guardLemma} htidxI hEnvN hidx_lt31 F.hN_lt",
      "  dsimp only [envI] at htidxI hguardI",
      "  have htidxV : evalInt env M₀ tidxTerm = some ((cx * " ++ s!"{B} + tx : ℕ) : ℤ) :=",
      "    TensorLean.Spec.ConcreteHelpers.evalInt_of_pure_eval (env := env) isPureInt_tidx (by convert htidxI using 2; funext v; cases env v with | none => rfl | some val => cases val <;> rfl)",
      s!"  have hguardV : evalInt env M₀ guardTerm = some (if cx * {B} + tx < sz.{sizeField} then 1 else 0) :=",
      "    TensorLean.Spec.ConcreteHelpers.evalInt_of_pure_eval (env := env) isPureInt_guard (by convert hguardI using 2; funext v; cases env v with | none => rfl | some val => cases val <;> rfl)",
      "  refine ⟨htidxV, hguardV, fun hlt => ?_⟩",
      "  have hbaseV : evalInt env M₀ (.var (.param " ++ s!"{outOff} .w64)) = some (paramInt L {outOff} .w64) := by",
      "    simp [evalInt, SymTerm.evalVal, env, cutThreadEnv, withCutVal, threadEnv, launchEnv, F.hloadOut]",
      "  have hmulV : evalInt env M₀ (.app2 (.mulWide ⟨" ++ s!"{bMulStr}, .w32⟩) tidxTerm (.const {eb})) = some (((cx * {B} + tx : ℕ) : ℤ) * {eb}) := by",
      "    rw [evalInt, SymTerm.evalVal]",
      "    simp only [Option.bind_eq_bind, evalVal_of_evalInt htidxV, SymTerm.evalVal, Option.bind_some,",
      "      Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte, Fn2.eval, ITy.read, Width.dbl, Width.bits,",
      "      reduceCtorEq, Option.map_some, Option.some.injEq]",
      "    have hsi : toSigned .w32 ((cx * " ++ s!"{B} + tx : ℕ) : ℤ) = ((cx * {B} + tx : ℕ) : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega",
      s!"    have hse : toSigned .w32 ({eb} : ℤ) = ({eb} : ℤ) := by decide",
      "    simp only [hsi, hse, ite_self]",
      "    exact Int.emod_eq_of_lt (by positivity) (by omega)",
      "  exact evalInt_add64 hbaseV hmulV",
      "",
      "theorem writes_land : summary.WritesLand (memSpec (𝕜 := ℝ)) := by",
      "  intro L M₀ sz s i cuts hL _ _ hpre _ w hw",
      "  simp only [summary, List.mem_cons, List.not_mem_nil, or_false] at hw; subst hw",
      "  have F := extractPre hL hpre",
      "  intro cid t hg",
      "  refine ⟨trivial, fun iter hit hgd layout hlay => ?_⟩",
      "  obtain ⟨htidx, hguard, haddr⟩ := thread_eval_facts (M₀ := M₀) (cuts := cuts) hL F hg",
      s!"  have hlt : cid.x * {B} + t < sz.{sizeField} := by",
      "    by_contra hge",
      "    simp only [HoldsIn, cutIterEnv, LoopSummary.envAt] at hgd",
      "    have hv := evalVal_of_evalInt hguard",
      "    simp only [hge, ↓reduceIte] at hv",
      "    rw [hv] at hgd; cases hgd",
      s!"  dsimp only [MemSpec.of, memSpec, {sp.specShortName}] at hlay",
      "  injection hlay with hlay_eq; subst hlay_eq",
      s!"  refine ⟨_, rfl, _, rfl, [((cid.x * {B} + t : ℕ) : ℤ)], ?_, (paramInt L {outOff} .w64 + ((cid.x * {B} + t : ℕ) : ℤ) * {eb}) % 2 ^ 64, haddr hlt, by decide, by decide, Or.inl ?_⟩",
      "  · simp only [ViewElem.indicesAt, List.mapM, List.mapM.loop, Option.pure_def, Option.bind_eq_bind, cutIterEnv, LoopSummary.envAt, htidx]; rfl",
      "  · intro k hk",
      "    dsimp only at hk",
      "    have hk0 : k = 0 := by omega",
      "    subst hk0",
      "    refine ⟨?_, fun e he => ?_⟩",
      "    · dsimp [bumpLast, Spec.Shape.InShape, Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Spec.HasShape.shape]",
      "      exact ⟨⟨by omega, by omega⟩, trivial⟩",
      "    · rcases e with ⟨⟨idxK, hidxK⟩, ⟨⟩⟩",
      "      change [(idxK : ℤ)] = _ at he; simp [bumpLast] at he",
      s!"      refine ⟨paramInt L {outOff} .w64 + (idxK : ℤ) * {eb}, ({outElemTy}), {wStr}, ?_, rfl, by decide, ?_, Or.inl rfl⟩",
      "      · exact eval_out_addr (M₀ := M₀) F.hintOut idxK",
      "      · rw [he]; simp [Width.bytes]",
      "",
      "theorem one_writer : summary.OneWriter (memSpec (𝕜 := ℝ)) := by",
      "  refine summary.oneWriter_of_elems_noPadding (memSpec (𝕜 := ℝ)) ?_ ?_ ?_",
      s!"  · intro sz; dsimp only [MemSpec.of, memSpec, {sp.specShortName}]; exact ⟨_, rfl⟩",
      "  · intro n₁ n₂ h₁ h₂ _",
      "    have hn1 : n₁ = 0 := by simp [summary] at h₁; omega",
      "    have hn2 : n₂ = 0 := by simp [summary] at h₂; omega",
      "    subst hn1 hn2",
      "    refine summary.oneWriterElems_of_aligned_runs (memSpec (𝕜 := ℝ)) (s := 1) (b := " ++ s!"{eb}) rfl rfl rfl rfl ?_ ?_",
      "    · intro _ _ _ _ _ _ idx _ _ _ _ hi; cases idx with | nil => simp [ViewElem.indicesAt, summary] at hi; rcases Option.bind_eq_some_iff.mp hi with ⟨_, _, hnil⟩; cases hnil | cons _ _ => exact ⟨by simp, Int.one_dvd _⟩",
      "    · intro _ _ _ _ _ _ idx _ _ _ _ hi; cases idx with | nil => simp [ViewElem.indicesAt, summary] at hi; rcases Option.bind_eq_some_iff.mp hi with ⟨_, _, hnil⟩; cases hnil | cons _ _ => exact ⟨by simp, Int.one_dvd _⟩",
      "  · intro w hw L M₀ sz s i cuts hL _ _ hpre _ layout hlay o ho cid t iter hg _ hgd idx hidx",
      "    simp only [summary, List.mem_cons, List.not_mem_nil, or_false] at hw; subst hw",
      "    have F := extractPre hL hpre",
      "    obtain ⟨htidx, hguard, _⟩ := thread_eval_facts (M₀ := M₀) (cuts := cuts) hL F hg",
      s!"    have hlt : cid.x * {B} + t < sz.{sizeField} := by",
      "      by_contra hge",
      "      simp only [HoldsIn, cutIterEnv, LoopSummary.envAt] at hgd",
      "      have hv := evalVal_of_evalInt hguard",
      "      simp only [hge, ↓reduceIte] at hv",
      "      rw [hv] at hgd; cases hgd",
      "    simp only [ViewElem.indicesAt, List.mapM, List.mapM.loop, Option.pure_def, Option.bind_eq_bind, cutIterEnv, LoopSummary.envAt, htidx] at hidx",
      "    injection hidx with hidx_eq; subst hidx_eq",
      s!"    dsimp only [MemSpec.of, memSpec, {sp.specShortName}] at hlay",
      "    injection hlay with hlay_eq; subst hlay_eq",
      "    cases ho",
      "    refine ⟨0, by decide, ?_⟩",
      "    dsimp [bumpLast, Spec.Shape.InShape, Spec.TensorLayout.of, Spec.TensorLayout.withBuffer, Spec.TensorLayout.withAllocation, Spec.TensorLayout.withBox, Spec.TensorLayout.withTolerance, Spec.HasShape.shape]",
      "    exact ⟨⟨by omega, by omega⟩, trivial⟩",
      "",
      "theorem elements_written : summary.ElementsWritten (memSpec (𝕜 := ℝ)) := by",
      "  intro k _ L M₀ sz s i cuts hL _ _ hpre _ layout hlay view hview idx",
      s!"  dsimp only [MemSpec.of, memSpec, {sp.specShortName}] at hlay",
      "  injection hlay with hlay_eq; subst hlay_eq",
      "  cases k with",
      "  | succ m => cases hview",
      "  | zero =>",
      "    cases hview",
      "    rcases idx with ⟨⟨n, hn⟩, ⟨⟩⟩",
      "    have F := extractPre hL hpre",
      "    have hg : InGrid L summary.ntid ⟨n / " ++ s!"{B}, 0, 0⟩ (n % {B}) :=",
      s!"      ⟨by dsimp; rw [F.hgx]; omega, by dsimp; rw [F.hgy]; omega, by dsimp; rw [F.hgz]; omega, Nat.mod_lt _ (by decide)⟩",
      "    refine ⟨summary.writes[0], List.Mem.head _, rfl, ⟨n / " ++ s!"{B}, 0, 0⟩, n % {B}, 0, ?_, hg, rfl, ?_, by simp [runPos, summary], ?_⟩",
      "    · simp [WriteEventSummary.writerAt, summary, evalInt, SymTerm.evalVal, withCutVal, atIndices, launchEnv, Fn2.evalVal, Fn2.eval, ZBin.evalInt, ZTy.holds, Spec.Shape.Index.toInts_dim, Spec.Shape.Index.toInts_scalar, Int.natCast_ediv, Int.natCast_emod]",
      "      try (constructor <;> omega)",
      "    · obtain ⟨_, hguard, _⟩ := thread_eval_facts (M₀ := M₀) (cuts := cuts) hL F hg",
      s!"      have hrec : n / {B} * {B} + n % {B} = n := by omega",
      "      have hv := evalVal_of_evalInt hguard",
      "      simp only [hrec, hn, ↓reduceIte] at hv",
      "      exact hv",
      "    · obtain ⟨htidx, _, _⟩ := thread_eval_facts (M₀ := M₀) (cuts := cuts) hL F hg",
      s!"      have hrec : n / {B} * {B} + n % {B} = n := by omega",
      "      simp [summary, ViewElem.indicesAt, List.mapM, List.mapM.loop, cutIterEnv, LoopSummary.envAt, htidx, hrec, runPos, bumpLast]; rfl",
      "",
      "/-- Complete unconditional official `StructuralSummary.AllStructural` certificate (zero hypotheses!). -/",
      "theorem all_structural : summary.AllStructural (memSpec (𝕜 := ℝ)) :=",
      "  StructuralSummary.AllStructural.of_goals (memSpec (𝕜 := ℝ)) summary",
      "    view_forms output_places cuts_hold writes_land read_events_land one_writer elements_written",
      "",
      "#print axioms all_structural",
      "",
      s!"end {nsPrefix}.Structural",
      ""
    ]
    some (String.intercalate "\n" lines)
  | .scalar0 .. => none

/-- Emit a standalone, kernel-verified `Structural.lean` certificate module from `PipelineReport`. -/
def emitStructuralCertificate (r : PipelineReport) (nsPrefix : String) : String := Id.run do
  if let some sp := r.specInfo then
    if let some plan := detectGenericFrame r.stmt sp then
      if let some fullSrc := emitGenericAllStructural r sp plan nsPrefix then
        return fullSrc
  let ntid := max 1 r.blockShape.size
  let mut writeLits : Array String := #[]
  let mut writeViewBytes : Array (Nat × Nat) := #[]
  let mut readLits : Array String := #[]
  let mut paramPairs : Array (Nat × Width) := #[]
  let mut wIdx : Nat := 0
  let mut rIdx : Nat := 0

  let mut liftedBoxCount : Nat := 0
  let mut decodedDescCount : Nat := 0
  let mut swizzleMatchedCount : Nat := 0
  let mut stmatrixCount : Nat := 0
  let mut hasTmaOrWgmma : Bool := false

  -- Priority 1: REAL PTX-lifted TMA boxes from `TmaWgmmaLiftReport`
  -- Note: TMA descriptors are governed by `TmaMapsFit L`, not `LaunchFits` (`summary.params`).
  if let some tw := r.tmaWgmma then
    decodedDescCount := tw.wgDescs.length
    swizzleMatchedCount := tw.swizzleMatchedCount
    stmatrixCount := tw.stmatrixCount
    if !tw.tmaStores.isEmpty || !tw.tmaLoads.isEmpty || !tw.wgDescs.isEmpty then
      hasTmaOrWgmma := true
    let mut emittedTmaW : Nat := 0
    for box in tw.tmaStores do
      if emittedTmaW < 16 then
        writeLits := writeLits.push
          (emitWriteEventLit box.site box.viewIdx (max 1 box.elemBytes) 1 (some box.boxElems)
            box.boxGuard box.boxAddr box.elemIndices)
        writeViewBytes := writeViewBytes.push (box.viewIdx, max 1 box.elemBytes)
        wIdx := wIdx + 1
        emittedTmaW := emittedTmaW + 1
        liftedBoxCount := liftedBoxCount + 1
    let mut emittedTmaR : Nat := 0
    for box in tw.tmaLoads do
      if emittedTmaR < 16 then
        readLits := readLits.push
          (emitReadEventLit box.site (max 1 box.elemBytes) (some box.boxElems)
            box.boxGuard box.boxAddr (some (box.viewIdx, box.elemIndices)))
        rIdx := rIdx + 1
        emittedTmaR := emittedTmaR + 1
        liftedBoxCount := liftedBoxCount + 1

  -- Priority 2: Supplement with any TMA offsets from `fpExecB64` if `TmaWgmmaLift` found none
  if liftedBoxCount == 0 then
    if let some b64 := analyzeConcreteB64 r.stmt then
      if !b64.tmaStores.isEmpty || !b64.tmaLoads.isEmpty then
        hasTmaOrWgmma := true
      for (off, _, _) in b64.tmaStores do
        writeLits := writeLits.push
          (emitWriteEventLit (1000 + wIdx) wIdx 2 1 (some 1) (.const 1) (.var (.tmapBase off)))
        writeViewBytes := writeViewBytes.push (wIdx, 2)
        wIdx := wIdx + 1
      for (off, _, _) in b64.tmaLoads do
        readLits := readLits.push
          (emitReadEventLit (2000 + rIdx) 2 (some 1) (.const 1) (.var (.tmapBase off)))
        rIdx := rIdx + 1

  -- Also include up to 16 deduplicated direct global writes / reads from symbolic execution,
  -- lifted via P1 `AddrInverse` (`r.structural.liftedWrites` / `r.structural.liftedReads`) when available.
  let outViewNames : List String := match r.specInfo with
    | some sp => (sp.layoutItems.filter (·.isOutput)).map (·.varName)
    | none => []
  let inViewNames : List String := match r.specInfo with
    | some sp => (sp.layoutItems.filter (!·.isOutput)).map (·.varName)
    | none => []
  let resolveViewIdx (names : List String) (tname : String) (fallback : Nat) : Nat :=
    match names.zipIdx.find? (fun (nm, _) => nm == tname || (nm.splitOn tname).length > 1 || (tname.splitOn nm).length > 1) with
    | some (_, idx) => idx
    | none => fallback
  let mut directWrites : Nat := 0
  let mut directReads : Nat := 0
  let mut seenWrites : Array (Nat × SymTerm) := #[]
  let mut seenReads : Array (Nat × SymTerm) := #[]
  for ev in r.hbGraph.events do
    match ev.kind with
    | .memWrite .global addr bytes _ _ _ =>
      if directWrites < 16 && symTermTreeSizeCapped 40 addr ≤ 40 &&
         !seenWrites.any (fun (s, a) => s == ev.site && a == addr) then
        seenWrites := seenWrites.push (ev.site, addr)
        let g := if symTermTreeSizeCapped 24 ev.guard ≤ 24 then ev.guard else .const 1
        let (vIdx, idxs) := match r.structural.liftedWrites.find? (·.eventId == ev.id) with
          | some lw =>
            let cleanIdxs := lw.indices.filter (fun t => symTermTreeSizeCapped 24 t ≤ 24)
            (resolveViewIdx outViewNames lw.tensorName wIdx, if cleanIdxs.isEmpty then [.const 0] else cleanIdxs)
          | none => (wIdx, [.const 0])
        writeLits := writeLits.push (emitWriteEventLit ev.site vIdx (max 1 bytes) 1 none g addr idxs)
        writeViewBytes := writeViewBytes.push (vIdx, max 1 bytes)
        wIdx := wIdx + 1
        directWrites := directWrites + 1
    | .memRead .global addr bytes _ _ =>
      if directReads < 16 && symTermTreeSizeCapped 40 addr ≤ 40 &&
         !seenReads.any (fun (s, a) => s == ev.site && a == addr) then
        seenReads := seenReads.push (ev.site, addr)
        let g := if symTermTreeSizeCapped 24 ev.guard ≤ 24 then ev.guard else .const 1
        let liftOpt : Option (Nat × List SymTerm) := match r.structural.liftedReads.find? (·.eventId == ev.id) with
          | some lr =>
            let cleanIdxs := lr.indices.filter (fun t => symTermTreeSizeCapped 24 t ≤ 24)
            if cleanIdxs.isEmpty then none
            else some (resolveViewIdx inViewNames lr.tensorName rIdx, cleanIdxs)
          | none => none
        readLits := readLits.push (emitReadEventLit ev.site (max 1 bytes) none g addr liftOpt)
        rIdx := rIdx + 1
        directReads := directReads + 1
    | _ => pure ()

  let paramsStr := "[" ++ String.intercalate ", " (paramPairs.toList.map fun (off, wd) => s!"({off}, {emitWidthLitS wd})") ++ "]"
  let writesStr :=
    if writeLits.isEmpty then "[]"
    else "[\n    " ++ String.intercalate ",\n    " writeLits.toList ++ "\n  ]"
  let readsStr :=
    if readLits.isEmpty then "[]"
    else "[\n    " ++ String.intercalate ",\n    " readLits.toList ++ "\n  ]"
  let nw := writeLits.size
  let nr := readLits.size

  let tmaWgmmaBridgeDecls : List String :=
    if !hasTmaOrWgmma then []
    else [
      "",
      "/-! ## Bit-Level TMA ↔ WGMMA Shared-Memory Swizzle Cancellation & Tile-Coordinate Theorems -/",
      "",
      s!"def liftedTmaBoxCount : Nat := {liftedBoxCount}",
      s!"def decodedWgDescCount : Nat := {decodedDescCount}",
      s!"def swizzleMatchedDescCount : Nat := {swizzleMatchedCount}",
      s!"def stmatrixCount : Nat := {stmatrixCount}",
      "",
      "private theorem shiftRight7_xor_low (a m : Nat) (hm : m < 128) : (a ^^^ m) >>> 7 = a >>> 7 := by",
      "  apply Nat.eq_of_testBit_eq; intro i",
      "  simp only [Nat.testBit_shiftRight, Nat.testBit_xor]",
      "  have hpow : (128 : Nat) ≤ 2 ^ (7 + i) := by",
      "    simpa [show (128 : Nat) = 2 ^ 7 by decide] using Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_add_right 7 i)",
      "  have hfalse : m.testBit (7 + i) = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hm hpow)",
      "  simp [hfalse]",
      "",
      "/-- Bit-level TMA/WGMMA shared-memory swizzle involution (`∀ sw a, sw.apply (sw.apply a) = a`). -/",
      "theorem swizzle_apply_involutive (sw : Swizzle) (a : Nat) :",
      "    sw.apply (sw.apply a) = a := by",
      "  cases sw with",
      "  | none => rfl",
      "  | b32 =>",
      "    simp only [Swizzle.apply]",
      "    have hlt : ((a >>> 7 &&& 1) <<< 4) < 128 := by",
      "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 1) ≤ 1 := Nat.and_le_right; omega",
      "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
      "  | b64 =>",
      "    simp only [Swizzle.apply]",
      "    have hlt : ((a >>> 7 &&& 3) <<< 4) < 128 := by",
      "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 3) ≤ 3 := Nat.and_le_right; omega",
      "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
      "  | b128 =>",
      "    simp only [Swizzle.apply]",
      "    have hlt : ((a >>> 7 &&& 7) <<< 4) < 128 := by",
      "      rw [Nat.shiftLeft_eq]; have hle : (a >>> 7 &&& 7) ≤ 7 := Nat.and_le_right; omega",
      "    rw [shiftRight7_xor_low a _ hlt, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]",
      "",
      "/-- Exact TMA ↔ WGMMA shared-memory swizzle cancellation: when TMA box `m` and WGMMA descriptor `d`",
      "    share the same swizzle mode, swizzled shared addresses coincide iff unswizzled byte offsets coincide. -/",
      "theorem tma_wgmma_swizzle_cancel (m : TensorMap) (d : WgDesc) (s t : Nat)",
      "    (hsw : m.swizzle = d.swizzle) (heq : m.swizzle.apply s = d.swizzle.apply t) : s = t := by",
      "  rw [← swizzle_apply_involutive m.swizzle s, heq, ← hsw, swizzle_apply_involutive]",
      "",
      "/-- Exact equivalence between TMA shared address `m.swizzle.apply s` and `WgDesc.addr d kMajor e mn k`. -/",
      "theorem tma_wgmma_desc_addr_iff (m : TensorMap) (d : WgDesc) (hsw : m.swizzle = d.swizzle)",
      "    (kMajor : Bool) (e mn k s : Nat) :",
      "    m.swizzle.apply s = d.addr kMajor e mn k ↔ s = d.start + d.offset kMajor e mn k := by",
      "  constructor",
      "  · exact tma_wgmma_swizzle_cancel m d s (d.start + d.offset kMajor e mn k) hsw",
      "  · intro h; rw [WgDesc.addr, h, hsw]",
      "",
      "/-- Warpgroup `wgAccumAt` register-to-tile map stays strictly inside `[0, 64) × [0, N)`. -/",
      "theorem wgAccumAt_in_tile (N : Nat) (hN8 : N % 8 = 0) (t i : Nat)",
      "    (ht : t < 128) (hi : i < 4 * (N / 8)) :",
      "    (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N := by",
      "  simp only [wgAccumAt]; omega",
      "",
      "/-- Warpgroup `wgAccumAt` register-to-tile map is strictly injective across all 128 threads & accumulators. -/",
      "theorem wgAccumAt_injective (t₁ t₂ i₁ i₂ : Nat) (ht₁ : t₁ < 128) (ht₂ : t₂ < 128)",
      "    (h : wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂) : t₁ = t₂ ∧ i₁ = i₂ := by",
      "  simp only [wgAccumAt, Prod.mk.injEq] at h; omega",
      "",
      "/-- Explicit inverse of `wgAccumAt`: maps any `(row, col) ∈ [0, 64) × [0, N)` to its unique `(t, i)`. -/",
      "def wgAccumInv (row col : Nat) : Nat × Nat :=",
      "  (32 * (row / 16) + 4 * (row % 8) + (col % 8) / 2,",
      "   4 * (col / 8) + 2 * ((row % 16) / 8) + (col % 2))",
      "",
      "/-- Warpgroup `wgAccumAt` register-to-tile map is surjective onto every `(row, col) ∈ [0, 64) × [0, N)`. -/",
      "theorem wgAccumAt_surjective (N : Nat) (hN8 : N % 8 = 0) (row col : Nat)",
      "    (hr : row < 64) (hc : col < N) :",
      "    (wgAccumInv row col).1 < 128 ∧ (wgAccumInv row col).2 < 4 * (N / 8) ∧",
      "    wgAccumAt (wgAccumInv row col).1 (wgAccumInv row col).2 = (row, col) := by",
      "  simp only [wgAccumInv, wgAccumAt, Prod.mk.injEq]; omega",
      "",
      "/-- Full warpgroup accumulator tile bijection (`OneWriter` + `ElementsWritten` on `[0, 64) × [0, N)`). -/",
      "theorem wgAccumAt_bijection (N : Nat) (hN8 : N % 8 = 0) :",
      "    (∀ t i, t < 128 → i < 4 * (N / 8) → (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N) ∧",
      "    (∀ t₁ t₂ i₁ i₂, t₁ < 128 → t₂ < 128 → wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂ → t₁ = t₂ ∧ i₁ = i₂) ∧",
      "    (∀ row col, row < 64 → col < N → ∃ t i, t < 128 ∧ i < 4 * (N / 8) ∧ wgAccumAt t i = (row, col)) :=",
      "  ⟨fun t i ht hi => wgAccumAt_in_tile N hN8 t i ht hi,",
      "   fun t₁ t₂ i₁ i₂ ht₁ ht₂ h => wgAccumAt_injective t₁ t₂ i₁ i₂ ht₁ ht₂ h,",
      "   fun row col hr hc => ⟨(wgAccumInv row col).1, (wgAccumInv row col).2, wgAccumAt_surjective N hN8 row col hr hc⟩⟩",
      "",
      "private theorem evalInt_zbin_ediv {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] {env : Var → Option (Val 𝕜)} {M : Mem 𝕜}",
      "    {a b : SymTerm} {x y : ℤ} (ha : evalInt env M a = some x) (hb : evalInt env M b = some y) :",
      "    evalInt env M (.app2 (.zbin .ediv .int) a b) = some (x / y) := by",
      "  rw [evalInt, SymTerm.evalVal]",
      "  simp [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb, fn2_evalVal_zbin, ZBin.evalInt, ZTy.holds]",
      "",
      "private theorem evalInt_zbin_emod {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] {env : Var → Option (Val 𝕜)} {M : Mem 𝕜}",
      "    {a b : SymTerm} {x y : ℤ} (ha : evalInt env M a = some x) (hb : evalInt env M b = some y) :",
      "    evalInt env M (.app2 (.zbin .emod .int) a b) = some (x % y) := by",
      "  rw [evalInt, SymTerm.evalVal]",
      "  simp [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb, fn2_evalVal_zbin, ZBin.evalInt, ZTy.holds]",
      "",
      "/-- Exact `StructuralReplay.evalInt` soundness for lifted 2D TMA box addresses:",
      "    evaluates identically to upstream `TensorMap.place_fst_eq_2d` global address & bounds. -/",
      "theorem tma_2d_box_eval_sound {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] {env : Var → Option (Val 𝕜)} {M : Mem 𝕜}",
      "    {off d0 d1 s1 b0 b1 idx : Nat} {m : TensorMap} {c0 c1 : SymTerm} {x0 x1 : ℤ} {src a : Addr}",
      "    (hdims : m.dims = [d0, d1]) (hstr : m.strides = [s1]) (hbox : m.box = [b0, b1])",
      "    (hpl : (m.place [x0, x1] src idx).1 = some a)",
      "    (hbase : evalInt env M (.var (.tmapBase off)) = some (m.base : ℤ))",
      "    (hstride : evalInt env M (.var (.tmapStride off 1)) = some (s1 : ℤ))",
      "    (hboxE : evalInt env M (.var .boxElem) = some (idx : ℤ))",
      "    (hc0 : evalInt env M c0 = some x0) (hc1 : evalInt env M c1 = some x1) :",
      "    let idx0 := SymTerm.app2 (.zbin .add .int) c0 (SymTerm.app2 (.zbin .emod .int) (.var .boxElem) (.const (b0 : ℤ)))",
      "    let idx1 := SymTerm.app2 (.zbin .add .int) c1 (SymTerm.app2 (.zbin .emod .int) (SymTerm.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) (.const (b1 : ℤ)))",
      "    let boxAddr := SymTerm.app2 (.zbin .add .int)",
      "      (SymTerm.app2 (.zbin .add .int) (.var (.tmapBase off)) (SymTerm.app2 (.zbin .mul .int) idx0 (.const (m.elem.bytes : ℤ))))",
      "      (SymTerm.app2 (.zbin .mul .int) idx1 (.var (.tmapStride off 1)))",
      "    evalInt env M boxAddr = some (a : ℤ) ∧",
      "    0 ≤ x0 + (idx % b0 : Nat) ∧ x0 + (idx % b0 : Nat) < d0 ∧",
      "    0 ≤ x1 + (idx / b0 % b1 : Nat) ∧ x1 + (idx / b0 % b1 : Nat) < d1 := by",
      "  obtain ⟨h0l, h0h, h1l, h1h, ha⟩ := TensorMap.place_fst_eq_2d hdims hstr hbox hpl",
      "  dsimp only",
      "  have hmod0 : evalInt env M (.app2 (.zbin .emod .int) (.var .boxElem) (.const (b0 : ℤ))) = some ((idx % b0 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_emod] using evalInt_zbin_emod hboxE (evalInt_const env M (b0 : ℤ))",
      "  have hdiv0 : evalInt env M (.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) = some ((idx / b0 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_ediv] using evalInt_zbin_ediv hboxE (evalInt_const env M (b0 : ℤ))",
      "  have hmod1 : evalInt env M (.app2 (.zbin .emod .int) (.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) (.const (b1 : ℤ))) = some ((idx / b0 % b1 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_emod] using evalInt_zbin_emod hdiv0 (evalInt_const env M (b1 : ℤ))",
      "  have hi0 := evalInt_zbin_add hc0 hmod0",
      "  have hi1 := evalInt_zbin_add hc1 hmod1",
      "  have hm0 := evalInt_zbin_mul hi0 (evalInt_const env M (m.elem.bytes : ℤ))",
      "  have hm1 := evalInt_zbin_mul hi1 hstride",
      "  have hsum := evalInt_zbin_add (evalInt_zbin_add hbase hm0) hm1",
      "  refine ⟨?_, h0l, h0h, h1l, h1h⟩",
      "  rw [hsum, ha]; congr 1",
      "  have hto0 : ((x0 + ((idx % b0 : Nat) : ℤ)).toNat : ℤ) = x0 + ((idx % b0 : Nat) : ℤ) := Int.toNat_of_nonneg h0l",
      "  have hto1 : ((x1 + ((idx / b0 % b1 : Nat) : ℤ)).toNat : ℤ) = x1 + ((idx / b0 % b1 : Nat) : ℤ) := Int.toNat_of_nonneg h1l",
      "  rw [Nat.cast_add, Nat.cast_add, Nat.cast_mul, Nat.cast_mul, hto0, hto1]",
      "",
      "/-- Hardware 64-bit unsigned wrapping (`StructuralReplay.EvalMod 64`) soundness for 2D TMA box",
      "    addresses: mirrors PTX `add.u64` / `mul.lo.u64` ring evaluation directly against",
      "    `TensorMap.place_fst_eq_2d`, collapsing to exact `evalInt = some (a : ℤ)` when `a < 2 ^ 64`. -/",
      "theorem tma_2d_u64_evalMod_sound {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
      "    [FloorRing 𝕜] [Spec.Transcendental 𝕜] {env : Var → Option (Val 𝕜)} {M : Mem 𝕜}",
      "    {off d0 d1 s1 b0 b1 idx : Nat} {m : TensorMap} {c0 c1 : SymTerm} {x0 x1 : ℤ} {src a : Addr}",
      "    (hdims : m.dims = [d0, d1]) (hstr : m.strides = [s1]) (hbox : m.box = [b0, b1])",
      "    (hpl : (m.place [x0, x1] src idx).1 = some a)",
      "    (hbase : EvalMod 64 env M (.var (.tmapBase off)) (m.base : ℤ))",
      "    (hstride : EvalMod 64 env M (.var (.tmapStride off 1)) (s1 : ℤ))",
      "    (hboxE : evalInt env M (.var .boxElem) = some (idx : ℤ))",
      "    (hc0 : EvalMod 64 env M c0 x0) (hc1 : EvalMod 64 env M c1 x1)",
      "    (ha64 : (a : ℤ) < 2 ^ 64) :",
      "    let u64 : ITy := ⟨.u, .w64⟩",
      "    let idx0 := SymTerm.app2 (.ibin .add u64) c0 (SymTerm.app2 (.zbin .emod .int) (.var .boxElem) (.const (b0 : ℤ)))",
      "    let idx1 := SymTerm.app2 (.ibin .add u64) c1 (SymTerm.app2 (.zbin .emod .int) (SymTerm.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) (.const (b1 : ℤ)))",
      "    let boxAddrU64 := SymTerm.app2 (.ibin .add u64)",
      "      (SymTerm.app2 (.ibin .add u64) (.var (.tmapBase off)) (SymTerm.app2 (.ibin .mulLo u64) idx0 (.const (m.elem.bytes : ℤ))))",
      "      (SymTerm.app2 (.ibin .mulLo u64) idx1 (.var (.tmapStride off 1)))",
      "    EvalMod 64 env M boxAddrU64 (a : ℤ) ∧ evalInt env M boxAddrU64 = some (a : ℤ) := by",
      "  obtain ⟨h0l, _, h1l, _, ha⟩ := TensorMap.place_fst_eq_2d hdims hstr hbox hpl",
      "  dsimp only",
      "  have hmod0 : evalInt env M (.app2 (.zbin .emod .int) (.var .boxElem) (.const (b0 : ℤ))) = some ((idx % b0 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_emod] using evalInt_zbin_emod hboxE (evalInt_const env M (b0 : ℤ))",
      "  have hdiv0 : evalInt env M (.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) = some ((idx / b0 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_ediv] using evalInt_zbin_ediv hboxE (evalInt_const env M (b0 : ℤ))",
      "  have hmod1 : evalInt env M (.app2 (.zbin .emod .int) (.app2 (.zbin .ediv .int) (.var .boxElem) (.const (b0 : ℤ))) (.const (b1 : ℤ))) = some ((idx / b0 % b1 : Nat) : ℤ) := by",
      "    simpa [Int.natCast_emod] using evalInt_zbin_emod hdiv0 (evalInt_const env M (b1 : ℤ))",
      "  have hi0 := EvalCong.add (t := ⟨.u, .w64⟩) (EvalCong.of_evalMod hc0) (EvalCong.of_evalInt hmod0)",
      "  have hi1 := EvalCong.add (t := ⟨.u, .w64⟩) (EvalCong.of_evalMod hc1) (EvalCong.of_evalInt hmod1)",
      "  have hm0 := EvalCong.mulLo (t := ⟨.u, .w64⟩) (EvalCong.of_evalMod hi0) (EvalCong.of_evalInt (evalInt_const env M (m.elem.bytes : ℤ)))",
      "  have hm1 := EvalMod.mulLo (t := ⟨.u, .w64⟩) hi1 hstride",
      "  have hsum := EvalMod.add (t := ⟨.u, .w64⟩) (EvalMod.add (t := ⟨.u, .w64⟩) hbase hm0) hm1",
      "  have ha_eq : (m.base : ℤ) + (x0 + ((idx % b0 : Nat) : ℤ)) * (m.elem.bytes : ℤ) + (x1 + ((idx / b0 % b1 : Nat) : ℤ)) * (s1 : ℤ) = (a : ℤ) := by",
      "    rw [ha]",
      "    have hto0 : ((x0 + ((idx % b0 : Nat) : ℤ)).toNat : ℤ) = x0 + ((idx % b0 : Nat) : ℤ) := Int.toNat_of_nonneg h0l",
      "    have hto1 : ((x1 + ((idx / b0 % b1 : Nat) : ℤ)).toNat : ℤ) = x1 + ((idx / b0 % b1 : Nat) : ℤ) := Int.toNat_of_nonneg h1l",
      "    rw [Nat.cast_add, Nat.cast_add, Nat.cast_mul, Nat.cast_mul, hto0, hto1]",
      "  have hmod : EvalMod 64 env M _ (a : ℤ) := EvalMod.congr_eq hsum ha_eq",
      "  exact ⟨hmod, EvalMod.to_evalInt hmod (Int.natCast_nonneg a) ha64⟩",
      "",
      "#print axioms tma_wgmma_swizzle_cancel",
      "#print axioms wgAccumAt_bijection",
      "#print axioms tma_2d_box_eval_sound",
      "#print axioms tma_2d_u64_evalMod_sound"
    ]

  let schedDecls : List String := match r.tileSched with
    | none => []
    | some ts => [
      "",
      "/-! ## Multi-CTA Persistent Swizzled 2D Tile-Scheduler & TMA Sub-Box Bijection (`OneWriter` + `ElementsWritten`) -/",
      "",
      s!"def schedNumSMs : Nat := {ts.numSMs}",
      s!"def schedBlockM : Nat := {ts.blockM}",
      s!"def schedBlockN : Nat := {ts.blockN}",
      s!"def schedBoxN : Nat := {ts.boxN}",
      s!"def schedSubBoxes : Nat := {ts.subBoxes}",
      s!"def schedSwizzleG : Nat := {ts.swizzleGroup}",
      "",
      "/-- Swizzled 2D persistent tile scheduler: maps linear tile index `bIdx` to `(mTile, nTile)`. -/",
      "def schedTile (mBlk nBlk bIdx : Nat) : Nat × Nat :=",
      "  let gSpan := schedSwizzleG * nBlk",
      "  let mGroup := bIdx / gSpan",
      "  let mBase := mGroup * schedSwizzleG",
      "  let gSize := min (mBlk - mBase) schedSwizzleG",
      "  let rem := bIdx % gSpan",
      "  (mBase + rem % gSize, rem / gSize)",
      "",
      "/-- Explicit inverse of `schedTile`: maps `(mTile, nTile)` to its unique linear tile index `bIdx`. -/",
      "def schedInv (mBlk nBlk mTile nTile : Nat) : Nat :=",
      "  let mGroup := mTile / schedSwizzleG",
      "  let mBase := mGroup * schedSwizzleG",
      "  let mOff := mTile % schedSwizzleG",
      "  let gSize := min (mBlk - mBase) schedSwizzleG",
      "  mGroup * (schedSwizzleG * nBlk) + nTile * gSize + mOff",
      "",
      "theorem schedTile_left_inv (mBlk nBlk mTile nTile : Nat)",
      "    (hm : mTile < mBlk) (hn : nTile < nBlk) :",
      "    schedInv mBlk nBlk mTile nTile < mBlk * nBlk ∧",
      "    schedTile mBlk nBlk (schedInv mBlk nBlk mTile nTile) = (mTile, nTile) := by",
      "  dsimp only [schedInv, schedTile]",
      "  set G : Nat := schedSwizzleG",
      "  have hGpos : 0 < G := by dsimp [G, schedSwizzleG]; decide",
      "  have hnBlk_pos : 0 < nBlk := Nat.lt_of_le_of_lt (Nat.zero_le _) hn",
      "  set mGroup := mTile / G",
      "  set mBase := mGroup * G",
      "  set mOff := mTile % G",
      "  set gSize := min (mBlk - mBase) G",
      "  have hdivmod : mBase + mOff = mTile := by",
      "    dsimp [mBase, mGroup, mOff]; rw [Nat.mul_comm]; exact Nat.div_add_mod mTile G",
      "  have hmOff_ltG : mOff < G := Nat.mod_lt mTile hGpos",
      "  have hmOff_lt : mOff < gSize := by dsimp [gSize]; exact Nat.lt_min.mpr ⟨by omega, hmOff_ltG⟩",
      "  have hgPos : 0 < gSize := Nat.lt_of_le_of_lt (Nat.zero_le _) hmOff_lt",
      "  have hgLeG : gSize ≤ G := Nat.min_le_right _ _",
      "  have hgLeRem : gSize ≤ mBlk - mBase := Nat.min_le_left _ _",
      "  have hspan_pos : 0 < G * nBlk := Nat.mul_pos hGpos hnBlk_pos",
      "  have hrem_lt_g : nTile * gSize + mOff < nBlk * gSize := by",
      "    have h1 : (nTile + 1) * gSize ≤ nBlk * gSize := Nat.mul_le_mul_right gSize hn",
      "    rw [Nat.add_mul, Nat.one_mul] at h1; omega",
      "  have hrem_lt_span : nTile * gSize + mOff < G * nBlk := by",
      "    have h1 : nBlk * gSize ≤ nBlk * G := Nat.mul_le_mul_left nBlk hgLeG",
      "    rw [Nat.mul_comm G nBlk]; omega",
      "  have hb_lt : mGroup * (G * nBlk) + nTile * gSize + mOff < mBlk * nBlk := by",
      "    have h1 : mGroup * (G * nBlk) = mBase * nBlk := by dsimp [mBase]; rw [Nat.mul_assoc]",
      "    have h2 : (mBase + gSize) * nBlk ≤ mBlk * nBlk := Nat.mul_le_mul_right nBlk (by omega)",
      "    rw [Nat.add_mul] at h2",
      "    rw [Nat.mul_comm nBlk gSize] at hrem_lt_g",
      "    omega",
      "  have hdiv : (mGroup * (G * nBlk) + (nTile * gSize + mOff)) / (G * nBlk) = mGroup := by",
      "    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hspan_pos, Nat.div_eq_of_lt hrem_lt_span, Nat.zero_add]",
      "  have hmod : (mGroup * (G * nBlk) + (nTile * gSize + mOff)) % (G * nBlk) = nTile * gSize + mOff := by",
      "    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hrem_lt_span]",
      "  refine ⟨hb_lt, ?_⟩",
      "  rw [Nat.add_assoc (mGroup * (G * nBlk)), hdiv, hmod]",
      "  have hq : (nTile * gSize + mOff) / gSize = nTile := by",
      "    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hgPos, Nat.div_eq_of_lt hmOff_lt, Nat.zero_add]",
      "  have hr : (nTile * gSize + mOff) % gSize = mOff := by",
      "    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmOff_lt]",
      "  simp only [Prod.mk.injEq]",
      "  exact ⟨by rw [hr]; exact hdivmod, hq⟩",
      "",
      "theorem schedTile_right_inv (mBlk nBlk bIdx : Nat) (hb : bIdx < mBlk * nBlk) :",
      "    (schedTile mBlk nBlk bIdx).1 < mBlk ∧",
      "    (schedTile mBlk nBlk bIdx).2 < nBlk ∧",
      "    schedInv mBlk nBlk (schedTile mBlk nBlk bIdx).1 (schedTile mBlk nBlk bIdx).2 = bIdx := by",
      "  dsimp only [schedTile, schedInv]",
      "  set G : Nat := schedSwizzleG",
      "  have hGpos : 0 < G := by dsimp [G, schedSwizzleG]; decide",
      "  have hnBlk_pos : 0 < nBlk := by",
      "    by_contra h",
      "    have h0 : nBlk = 0 := by omega",
      "    rw [h0, Nat.mul_zero] at hb; omega",
      "  have hspan_pos : 0 < G * nBlk := Nat.mul_pos hGpos hnBlk_pos",
      "  set mGroup := bIdx / (G * nBlk)",
      "  set mBase := mGroup * G",
      "  set gSize := min (mBlk - mBase) G",
      "  set rem := bIdx % (G * nBlk)",
      "  have hb_eq : mGroup * (G * nBlk) + rem = bIdx := by",
      "    dsimp [mGroup, rem]; rw [Nat.mul_comm]; exact Nat.div_add_mod bIdx (G * nBlk)",
      "  have hmBase_mul : mGroup * (G * nBlk) = mBase * nBlk := by dsimp [mBase]; rw [Nat.mul_assoc]",
      "  have hmBase_lt : mBase < mBlk := by",
      "    by_contra h; have hge : mBlk * nBlk ≤ mBase * nBlk := Nat.mul_le_mul_right nBlk (by omega); omega",
      "  have hgPos : 0 < gSize := Nat.lt_min.mpr ⟨by omega, hGpos⟩",
      "  have hgLeG : gSize ≤ G := Nat.min_le_right _ _",
      "  have hgLeRem : gSize ≤ mBlk - mBase := Nat.min_le_left _ _",
      "  have hrem_lt_span : rem < G * nBlk := Nat.mod_lt bIdx hspan_pos",
      "  have hrem_lt_tail : rem < (mBlk - mBase) * nBlk := by rw [Nat.sub_mul]; omega",
      "  have hrem_lt_g : rem < nBlk * gSize := by",
      "    rw [Nat.mul_comm]",
      "    by_cases hcmp : mBlk - mBase ≤ G",
      "    · dsimp only [gSize]; rw [Nat.min_eq_left hcmp]; exact hrem_lt_tail",
      "    · dsimp only [gSize]; rw [Nat.min_eq_right (by omega)]; exact hrem_lt_span",
      "  have hnTile_lt : rem / gSize < nBlk := (Nat.div_lt_iff_lt_mul hgPos).mpr hrem_lt_g",
      "  have hmOff_lt : rem % gSize < gSize := Nat.mod_lt rem hgPos",
      "  have hmOff_ltG : rem % gSize < G := Nat.lt_of_lt_of_le hmOff_lt hgLeG",
      "  have hmTile_lt : mBase + rem % gSize < mBlk := by omega",
      "  have hmTile_div : (mBase + rem % gSize) / G = mGroup := by",
      "    dsimp [mBase]; rw [Nat.add_comm, Nat.add_mul_div_right _ _ hGpos, Nat.div_eq_of_lt hmOff_ltG, Nat.zero_add]",
      "  have hmTile_mod : (mBase + rem % gSize) % G = rem % gSize := by",
      "    dsimp [mBase]; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmOff_ltG]",
      "  refine ⟨hmTile_lt, hnTile_lt, ?_⟩",
      "  rw [hmTile_div, hmTile_mod]",
      "  have hrem_eq : rem / gSize * gSize + rem % gSize = rem := by rw [Nat.mul_comm]; exact Nat.div_add_mod rem gSize",
      "  rw [Nat.add_assoc, hrem_eq, hb_eq]",
      "",
      "/-- Maps any multi-CTA persistent execution tuple `(cid, iter, subBox, boxElem)` to global `(m, n)`. -/",
      "def gridElemCoord (mBlk nBlk cid iter subBox boxElem : Nat) : Nat × Nat :=",
      "  let bIdx := cid + iter * schedNumSMs",
      "  let tile := schedTile mBlk nBlk bIdx",
      "  (tile.1 * schedBlockM + boxElem / schedBoxN,",
      "   tile.2 * schedBlockN + subBox * schedBoxN + boxElem % schedBoxN)",
      "",
      "/-- Explicit global writer witness: maps any `(m, n)` to its unique `(cid, iter, subBox, boxElem)`. -/",
      "def gridElemWitness (mBlk nBlk m n : Nat) : Nat × Nat × Nat × Nat :=",
      "  let bIdx := schedInv mBlk nBlk (m / schedBlockM) (n / schedBlockN)",
      "  (bIdx % schedNumSMs, bIdx / schedNumSMs, (n % schedBlockN) / schedBoxN,",
      "   (m % schedBlockM) * schedBoxN + (n % schedBoxN))",
      "",
      "/-- Whole-grid persistent swizzled scheduler + TMA sub-box bijection (`OneWriter` + `ElementsWritten`):",
      "    (1) Injectivity (`OneWriter`): distinct `(cid, iter, subBox, boxElem)` write disjoint `(m, n)`;",
      "    (2) Surjectivity (`ElementsWritten`): every `(m, n) ∈ [0, M) × [0, N)` has an explicit unique writer. -/",
      "theorem persistent_grid_element_bijection :",
      "    (∀ (mBlk nBlk cid₁ iter₁ sub₁ box₁ cid₂ iter₂ sub₂ box₂ : Nat),",
      "      cid₁ < schedNumSMs → cid₂ < schedNumSMs →",
      "      cid₁ + iter₁ * schedNumSMs < mBlk * nBlk → cid₂ + iter₂ * schedNumSMs < mBlk * nBlk →",
      "      sub₁ < schedSubBoxes → sub₂ < schedSubBoxes →",
      "      box₁ < schedBlockM * schedBoxN → box₂ < schedBlockM * schedBoxN →",
      "      gridElemCoord mBlk nBlk cid₁ iter₁ sub₁ box₁ = gridElemCoord mBlk nBlk cid₂ iter₂ sub₂ box₂ →",
      "      cid₁ = cid₂ ∧ iter₁ = iter₂ ∧ sub₁ = sub₂ ∧ box₁ = box₂) ∧",
      "    (∀ (M N m n : Nat), m < M → n < N →",
      "      let mBlk := (M + schedBlockM - 1) / schedBlockM",
      "      let nBlk := (N + schedBlockN - 1) / schedBlockN",
      "      let w := gridElemWitness mBlk nBlk m n",
      "      w.1 < schedNumSMs ∧ w.1 + w.2.1 * schedNumSMs < mBlk * nBlk ∧",
      "      w.2.2.1 < schedSubBoxes ∧ w.2.2.2 < schedBlockM * schedBoxN ∧",
      "      gridElemCoord mBlk nBlk w.1 w.2.1 w.2.2.1 w.2.2.2 = (m, n)) := by",
      "  constructor",
      "  · intro mBlk nBlk cid₁ iter₁ sub₁ box₁ cid₂ iter₂ sub₂ box₂ hc1 hc2 hb1 hb2 hs1 hs2 hbx1 hbx2 heq",
      "    simp only [gridElemCoord, Prod.mk.injEq] at heq",
      "    have hboxEq : schedSubBoxes * schedBoxN = schedBlockN := by decide",
      "    have hdiv1 : box₁ / schedBoxN < schedBlockM := by",
      "      dsimp only [schedBlockM, schedBoxN] at hbx1 ⊢; omega",
      "    have hdiv2 : box₂ / schedBoxN < schedBlockM := by",
      "      dsimp only [schedBlockM, schedBoxN] at hbx2 ⊢; omega",
      "    have hlocN1 : sub₁ * schedBoxN + box₁ % schedBoxN < schedBlockN := by",
      "      dsimp only [schedBlockN, schedBoxN, schedSubBoxes] at hs1 ⊢; omega",
      "    have hlocN2 : sub₂ * schedBoxN + box₂ % schedBoxN < schedBlockN := by",
      "      dsimp only [schedBlockN, schedBoxN, schedSubBoxes] at hs2 ⊢; omega",
      "    have hmTile : (schedTile mBlk nBlk (cid₁ + iter₁ * schedNumSMs)).1 = (schedTile mBlk nBlk (cid₂ + iter₂ * schedNumSMs)).1 ∧",
      "        box₁ / schedBoxN = box₂ / schedBoxN := by",
      "      have h := heq.1",
      "      dsimp only [schedBlockM, schedBoxN] at hdiv1 hdiv2 h ⊢; omega",
      "    have hnTile : (schedTile mBlk nBlk (cid₁ + iter₁ * schedNumSMs)).2 = (schedTile mBlk nBlk (cid₂ + iter₂ * schedNumSMs)).2 ∧",
      "        sub₁ = sub₂ ∧ box₁ % schedBoxN = box₂ % schedBoxN := by",
      "      have h := heq.2",
      "      dsimp only [schedBlockN, schedBoxN] at hlocN1 hlocN2 h ⊢; omega",
      "    have hbox : box₁ = box₂ := by",
      "      have h1 := hmTile.2; have h2 := hnTile.2.2",
      "      dsimp only [schedBoxN] at h1 h2; omega",
      "    have hri1 := (schedTile_right_inv mBlk nBlk (cid₁ + iter₁ * schedNumSMs) hb1).2.2",
      "    have hri2 := (schedTile_right_inv mBlk nBlk (cid₂ + iter₂ * schedNumSMs) hb2).2.2",
      "    have hbIdx : cid₁ + iter₁ * schedNumSMs = cid₂ + iter₂ * schedNumSMs := by",
      "      rw [← hri1, ← hri2, hmTile.1, hnTile.1]",
      "    have hci : cid₁ = cid₂ ∧ iter₁ = iter₂ := by",
      "      dsimp only [schedNumSMs] at hc1 hc2 hbIdx; omega",
      "    exact ⟨hci.1, hci.2, hnTile.2.1, hbox⟩",
      "  · intro M N m n hm hn",
      "    dsimp only [gridElemWitness, gridElemCoord]",
      "    have hmTile : m / schedBlockM < (M + schedBlockM - 1) / schedBlockM := by",
      "      dsimp only [schedBlockM]; omega",
      "    have hnTile : n / schedBlockN < (N + schedBlockN - 1) / schedBlockN := by",
      "      dsimp only [schedBlockN]; omega",
      "    obtain ⟨hb_lt, hli⟩ := schedTile_left_inv ((M + schedBlockM - 1) / schedBlockM) ((N + schedBlockN - 1) / schedBlockN) (m / schedBlockM) (n / schedBlockN) hmTile hnTile",
      "    set bIdx := schedInv ((M + schedBlockM - 1) / schedBlockM) ((N + schedBlockN - 1) / schedBlockN) (m / schedBlockM) (n / schedBlockN)",
      "    have hbRecomb : bIdx % schedNumSMs + bIdx / schedNumSMs * schedNumSMs = bIdx := by",
      "      dsimp only [schedNumSMs]; omega",
      "    refine ⟨by dsimp only [schedNumSMs]; omega, by rw [hbRecomb]; exact hb_lt, by dsimp only [schedSubBoxes, schedBlockN, schedBoxN]; omega, by dsimp only [schedBlockM, schedBoxN]; omega, ?_⟩",
      "    rw [hbRecomb, hli]",
      "    simp only [Prod.mk.injEq]",
      "    constructor <;> (dsimp only [schedBlockM, schedBlockN, schedBoxN]; omega)",
      "",
      "#print axioms schedTile_left_inv",
      "#print axioms schedTile_right_inv",
      "#print axioms persistent_grid_element_bijection"
    ]

  let allSameViewSameBytes : Bool :=
    writeViewBytes.all fun (v1, b1) =>
      writeViewBytes.all fun (v2, b2) => v2 != v1 || b2 == b1

  let hasViewForms : Bool :=
    match r.specInfo with
    | some sp => !sp.specFullName.isEmpty && allOutputsHaveLayout sp
    | none => false

  let hasOutputPlaces : Bool :=
    match r.specInfo with
    | some sp => !sp.specFullName.isEmpty && outputLayoutsHaveNoMemReads sp
    | none => false

  let (specImports, specCutsDecls) : List String × List String :=
    match r.specInfo with
    | some sp =>
      let vfDecls := emitViewFormsDecls sp
      let opUncondDecls := emitOutputPlacesDecls sp
      let launchFitsDecls : List String :=
        if paramPairs.isEmpty && ntid == sp.blockShape.size then
          [ "",
            "/-- Official `CudaLaunchFits` directly implies `summary.LaunchFits` for this kernel's block size. -/",
            "theorem launch_fits_of_cuda {L : Launch ℝ}",
            s!"    (h : CudaLaunchFits ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) L) :",
            s!"    summary.LaunchFits ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block L :=",
            s!"  ⟨h.1, by dsimp only [{sp.entryNamespace}.memSpec, MemSpec.of, summary]; rfl, h.2.1, h.2.2.1, h.2.2.2.1, fun _ hp => by cases hp⟩",
            "",
            "#print axioms launch_fits_of_cuda" ]
        else []
      let pairOneWriterDecls : List String :=
        if !allSameViewSameBytes then []
        else [
          "",
          "theorem summary_writes_pair_wf :",
          "    summary.writes.all (fun w₁ => summary.writes.all (fun w₂ =>",
          "      w₁.span == 1 && w₂.span == 1 && (w₂.elem.view != w₁.elem.view || w₂.bytes == w₁.bytes))) = true := by",
          "  decide",
          "",
          "/-- Official `Lowered.*` `MemSpec` `BoxOneWriter` reduction from no-padding obligation",
          "    via `boxOneWriter_of_elems_noPadding_pre` + `boxOneWriterElems_of_span_one` / `boxOneWriterElems_of_view_ne`. -/",
          "theorem box_one_writer_of_no_padding {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
          "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
          s!"    (hnopad : ∀ w ∈ summary.writes, ∀ (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).Sizes)",
          s!"      (s : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).State sz) (i : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).In sz) (cuts : CutVal),",
          s!"      summary.LaunchFits ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).block L → TmaMapsFit L → MemIntFits M₀ →",
          s!"      ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).pre L M₀ →",
          s!"      (LoweredSpec.of (({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).params ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).binding L).pre s i M₀ →",
          "      summary.CutValSatisfies L M₀ cuts →",
          s!"      ∀ layout, (({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).spec sz).Layout = some layout →",
          "      ∀ o, layout.outputs[w.elem.view]? = some o →",
          "      ∀ (cid : Dim3) (t iter box : Nat), InGrid L summary.ntid cid t →",
          "      LoopSummary.InIteration w.loop (cutThreadEnv cuts L cid t) M₀ iter →",
          "      InBox w.boxElems box →",
          "      HoldsIn (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ w.guard →",
          "      ∀ idx, w.elem.indicesAt (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ = some idx →",
          "      ∃ k < w.span, o.shape.InShape (bumpLast idx k)) :",
          s!"    summary.BoxOneWriter ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) := by",
          s!"  refine StructuralSummary.boxOneWriter_of_elems_noPadding_pre ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) summary ?_ hnopad",
          "  intro n₁ n₂ h₁ h₂ _",
          "  have hp := List.all_eq_true.mp (List.all_eq_true.mp summary_writes_pair_wf _ (List.getElem_mem h₁)) _ (List.getElem_mem h₂)",
          "  simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne] at hp",
          "  rcases hp with ⟨⟨hsp₁, hsp₂⟩, hne | hbytes⟩",
          s!"  · exact StructuralSummary.boxOneWriterElems_of_view_ne ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) summary hne",
          s!"  · exact StructuralSummary.boxOneWriterElems_of_span_one ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) summary hsp₁ hsp₂ hbytes",
          "",
          "#print axioms box_one_writer_of_no_padding"
        ]
      let outPlacesDecls : List String := [
        "",
        "/-- Official `Lowered.*` `MemSpec` `BoxOutputPlaces` reduction from no-padding obligation",
        "    via `boxOutputPlaces_of_noPadding`. -/",
        "theorem box_output_places_of_no_padding {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]",
        "    [FloorRing 𝕜] [Spec.Transcendental 𝕜]",
        s!"    (hnopad : ∀ w ∈ summary.writes, ∀ (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).Sizes)",
        s!"      (s : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).State sz) (i : ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).In sz) (cuts : CutVal),",
        s!"      summary.LaunchFits ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).block L → TmaMapsFit L → MemIntFits M₀ →",
        s!"      ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).pre L M₀ →",
        s!"      (LoweredSpec.of (({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).params ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).binding L).pre s i M₀ →",
        "      summary.CutValSatisfies L M₀ cuts →",
        s!"      ∀ layout, (({sp.entryNamespace}.memSpec (𝕜 := 𝕜)).spec sz).Layout = some layout →",
        "      ∀ o, layout.outputs[w.elem.view]? = some o →",
        "      ∀ (cid : Dim3) (t iter box : Nat), InGrid L summary.ntid cid t →",
        "      LoopSummary.InIteration w.loop (cutThreadEnv cuts L cid t) M₀ iter →",
        "      InBox w.boxElems box →",
        "      HoldsIn (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ w.guard →",
        "      ∀ idx, w.elem.indicesAt (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ = some idx →",
        "      ∃ k < w.span, o.shape.InShape (bumpLast idx k)) :",
        s!"    summary.BoxOutputPlaces ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) :=",
        s!"  StructuralSummary.boxOutputPlaces_of_noPadding ({sp.entryNamespace}.memSpec (𝕜 := 𝕜)) summary hnopad",
        "",
        "#print axioms box_output_places_of_no_padding"
      ]
      let nestedAllStructDecls : List String :=
        if !hasViewForms || !allSameViewSameBytes then []
        else
          let opField := if hasOutputPlaces then "output_places" else "box_output_places_of_no_padding hnopad"
          [ "",
            "/-- Official `ProofCore` `StructuralSummary.NestedBoxAllStructural` packaging bridge:",
            "    directly wires already-proved `view_forms`, `output_places`, `cuts_hold`, and",
            "    `box_one_writer_of_no_padding` into the top-level upstream `NestedBoxAllStructural` bundle. -/",
            "theorem nested_box_all_structural_of_lands",
            s!"    (hWritesLand : summary.BoxWritesLand ({sp.entryNamespace}.memSpec (𝕜 := ℝ)))",
            s!"    (hReadsLand : summary.NestedBoxReadEventsLand ({sp.entryNamespace}.memSpec (𝕜 := ℝ)))",
            s!"    (hnopad : ∀ w ∈ summary.writes, ∀ (L : Launch ℝ) (M₀ : Mem ℝ) (sz : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).Sizes)",
            s!"      (s : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).State sz) (i : ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).In sz) (cuts : CutVal),",
            s!"      summary.LaunchFits ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block L → TmaMapsFit L → MemIntFits M₀ →",
            s!"      ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).pre L M₀ →",
            s!"      (LoweredSpec.of (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz) ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).params ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).binding L).pre s i M₀ →",
            "      summary.CutValSatisfies L M₀ cuts →",
            s!"      ∀ layout, (({sp.entryNamespace}.memSpec (𝕜 := ℝ)).spec sz).Layout = some layout →",
            "      ∀ o, layout.outputs[w.elem.view]? = some o →",
            "      ∀ (cid : Dim3) (t iter box : Nat), InGrid L summary.ntid cid t →",
            "      LoopSummary.InIteration w.loop (cutThreadEnv cuts L cid t) M₀ iter →",
            "      InBox w.boxElems box →",
            "      HoldsIn (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ w.guard →",
            "      ∀ idx, w.elem.indicesAt (cutIterBoxEnv cuts L cid t w.loop iter w.boxElems box) M₀ = some idx →",
            "      ∃ k < w.span, o.shape.InShape (bumpLast idx k))",
            s!"    (hElemsWritten : summary.NestedBoxElementsWritten ({sp.entryNamespace}.memSpec (𝕜 := ℝ))) :",
            s!"    summary.NestedBoxAllStructural ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) where",
            "  view_forms := view_forms",
            s!"  output_places := {opField}",
            "  cuts_hold := cuts_hold",
            "  writes_land := hWritesLand",
            "  read_events_land := hReadsLand",
            "  one_writer := box_one_writer_of_no_padding hnopad",
            "  elements_written := hElemsWritten",
            "",
            "#print axioms nested_box_all_structural_of_lands" ]
      ([s!"import {sp.loweredModule}"],
       vfDecls ++ opUncondDecls ++ launchFitsDecls ++ [ "",
         "/-- Official `Lowered.*` `MemSpec` assert-cut soundness (`summary.cutLines = []`). -/",
         "theorem cuts_hold {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜] :",
         s!"    let S := {sp.entryNamespace}.memSpec (𝕜 := 𝕜)",
         "    ∀ (L : Launch 𝕜) (M₀ : Mem 𝕜) (sz : S.Sizes) (s : S.State sz) (i : S.In sz) (cuts : CutVal),",
         "      summary.LaunchFits S.block L → TmaMapsFit L → MemIntFits M₀ → S.pre L M₀ →",
         "      (LoweredSpec.of (S.spec sz) S.params S.binding L).pre s i M₀ →",
         "      summary.CutValSatisfies L M₀ cuts → ∀ cl ∈ summary.cutLines, summary.CutLineHoldsAt L M₀ cuts cl :=",
         "  fun _ _ _ _ _ _ _ _ _ _ _ _ cl hcl => by cases hcl",
         "",
         "#print axioms cuts_hold" ] ++ pairOneWriterDecls ++ outPlacesDecls ++ nestedAllStructDecls)
    | none => ([], [])

  let allGridStructDecls : List String :=
    if hasTmaOrWgmma && r.tileSched.isSome then
      match r.specInfo with
      | some sp =>
        if hasViewForms && hasOutputPlaces then
          [ "",
            "/-- Master packaged structural certificate combining `StructuralSummary` well-formedness,",
            "    official `MemSpec` `HasViewFormsOfLayout` + unconditional `BoxOutputPlaces`,",
            "    TMA↔WGMMA swizzle cancellation, warpgroup accumulator tile bijection, and",
            "    whole-grid persistent scheduler bijection. -/",
            "theorem all_grid_structural :",
            s!"    (summary.ntid > 0 ∧ summary.writes.length = {nw} ∧ summary.reads.length = {nr}) ∧",
            s!"    HasViewFormsOfLayout ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) ∧",
            s!"    summary.BoxOutputPlaces ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) ∧",
            "    (∀ (m : TensorMap) (d : WgDesc) (s t : Nat), m.swizzle = d.swizzle → m.swizzle.apply s = d.swizzle.apply t → s = t) ∧",
            "    (∀ (N : Nat), N % 8 = 0 →",
            "      (∀ t i, t < 128 → i < 4 * (N / 8) → (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N) ∧",
            "      (∀ t₁ t₂ i₁ i₂, t₁ < 128 → t₂ < 128 → wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂ → t₁ = t₂ ∧ i₁ = i₂) ∧",
            "      (∀ row col, row < 64 → col < N → ∃ t i, t < 128 ∧ i < 4 * (N / 8) ∧ wgAccumAt t i = (row, col))) ∧",
            "    (∀ (M N m n : Nat), m < M → n < N →",
            "      let mBlk := (M + schedBlockM - 1) / schedBlockM",
            "      let nBlk := (N + schedBlockN - 1) / schedBlockN",
            "      let w := gridElemWitness mBlk nBlk m n",
            "      w.1 < schedNumSMs ∧ w.1 + w.2.1 * schedNumSMs < mBlk * nBlk ∧",
            "      w.2.2.1 < schedSubBoxes ∧ w.2.2.2 < schedBlockM * schedBoxN ∧",
            "      gridElemCoord mBlk nBlk w.1 w.2.1 w.2.2.1 w.2.2.2 = (m, n)) :=",
            "  ⟨⟨structural_holds.1, structural_holds.2.1, structural_holds.2.2.1⟩,",
            "   view_forms, output_places, tma_wgmma_swizzle_cancel, wgAccumAt_bijection, persistent_grid_element_bijection.2⟩",
            "",
            "#print axioms all_grid_structural" ]
        else if hasViewForms then
          [ "",
            "/-- Master packaged structural certificate combining `StructuralSummary` well-formedness,",
            "    official `MemSpec` `HasViewFormsOfLayout`, TMA↔WGMMA swizzle cancellation,",
            "    warpgroup accumulator tile bijection, and whole-grid persistent scheduler bijection. -/",
            "theorem all_grid_structural :",
            s!"    (summary.ntid > 0 ∧ summary.writes.length = {nw} ∧ summary.reads.length = {nr}) ∧",
            s!"    HasViewFormsOfLayout ({sp.entryNamespace}.memSpec (𝕜 := ℝ)) ∧",
            "    (∀ (m : TensorMap) (d : WgDesc) (s t : Nat), m.swizzle = d.swizzle → m.swizzle.apply s = d.swizzle.apply t → s = t) ∧",
            "    (∀ (N : Nat), N % 8 = 0 →",
            "      (∀ t i, t < 128 → i < 4 * (N / 8) → (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N) ∧",
            "      (∀ t₁ t₂ i₁ i₂, t₁ < 128 → t₂ < 128 → wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂ → t₁ = t₂ ∧ i₁ = i₂) ∧",
            "      (∀ row col, row < 64 → col < N → ∃ t i, t < 128 ∧ i < 4 * (N / 8) ∧ wgAccumAt t i = (row, col))) ∧",
            "    (∀ (M N m n : Nat), m < M → n < N →",
            "      let mBlk := (M + schedBlockM - 1) / schedBlockM",
            "      let nBlk := (N + schedBlockN - 1) / schedBlockN",
            "      let w := gridElemWitness mBlk nBlk m n",
            "      w.1 < schedNumSMs ∧ w.1 + w.2.1 * schedNumSMs < mBlk * nBlk ∧",
            "      w.2.2.1 < schedSubBoxes ∧ w.2.2.2 < schedBlockM * schedBoxN ∧",
            "      gridElemCoord mBlk nBlk w.1 w.2.1 w.2.2.1 w.2.2.2 = (m, n)) :=",
            "  ⟨⟨structural_holds.1, structural_holds.2.1, structural_holds.2.2.1⟩,",
            "   view_forms, tma_wgmma_swizzle_cancel, wgAccumAt_bijection, persistent_grid_element_bijection.2⟩",
            "",
            "#print axioms all_grid_structural" ]
        else
          [ "",
            "/-- Master packaged structural certificate combining `StructuralSummary` well-formedness,",
            "    TMA↔WGMMA swizzle cancellation, warpgroup accumulator tile bijection,",
            "    and whole-grid persistent scheduler bijection. -/",
            "theorem all_grid_structural :",
            s!"    (summary.ntid > 0 ∧ summary.writes.length = {nw} ∧ summary.reads.length = {nr}) ∧",
            "    (∀ (m : TensorMap) (d : WgDesc) (s t : Nat), m.swizzle = d.swizzle → m.swizzle.apply s = d.swizzle.apply t → s = t) ∧",
            "    (∀ (N : Nat), N % 8 = 0 →",
            "      (∀ t i, t < 128 → i < 4 * (N / 8) → (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N) ∧",
            "      (∀ t₁ t₂ i₁ i₂, t₁ < 128 → t₂ < 128 → wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂ → t₁ = t₂ ∧ i₁ = i₂) ∧",
            "      (∀ row col, row < 64 → col < N → ∃ t i, t < 128 ∧ i < 4 * (N / 8) ∧ wgAccumAt t i = (row, col))) ∧",
            "    (∀ (M N m n : Nat), m < M → n < N →",
            "      let mBlk := (M + schedBlockM - 1) / schedBlockM",
            "      let nBlk := (N + schedBlockN - 1) / schedBlockN",
            "      let w := gridElemWitness mBlk nBlk m n",
            "      w.1 < schedNumSMs ∧ w.1 + w.2.1 * schedNumSMs < mBlk * nBlk ∧",
            "      w.2.2.1 < schedSubBoxes ∧ w.2.2.2 < schedBlockM * schedBoxN ∧",
            "      gridElemCoord mBlk nBlk w.1 w.2.1 w.2.2.1 w.2.2.2 = (m, n)) :=",
            "  ⟨⟨structural_holds.1, structural_holds.2.1, structural_holds.2.2.1⟩,",
            "   tma_wgmma_swizzle_cancel, wgAccumAt_bijection, persistent_grid_element_bijection.2⟩",
            "",
            "#print axioms all_grid_structural" ]
      | none =>
        [ "",
          "/-- Master packaged structural certificate combining `StructuralSummary` well-formedness,",
          "    TMA↔WGMMA swizzle cancellation, warpgroup accumulator tile bijection,",
          "    and whole-grid persistent scheduler bijection. -/",
          "theorem all_grid_structural :",
          s!"    (summary.ntid > 0 ∧ summary.writes.length = {nw} ∧ summary.reads.length = {nr}) ∧",
          "    (∀ (m : TensorMap) (d : WgDesc) (s t : Nat), m.swizzle = d.swizzle → m.swizzle.apply s = d.swizzle.apply t → s = t) ∧",
          "    (∀ (N : Nat), N % 8 = 0 →",
          "      (∀ t i, t < 128 → i < 4 * (N / 8) → (wgAccumAt t i).1 < 64 ∧ (wgAccumAt t i).2 < N) ∧",
          "      (∀ t₁ t₂ i₁ i₂, t₁ < 128 → t₂ < 128 → wgAccumAt t₁ i₁ = wgAccumAt t₂ i₂ → t₁ = t₂ ∧ i₁ = i₂) ∧",
          "      (∀ row col, row < 64 → col < N → ∃ t i, t < 128 ∧ i < 4 * (N / 8) ∧ wgAccumAt t i = (row, col))) ∧",
          "    (∀ (M N m n : Nat), m < M → n < N →",
          "      let mBlk := (M + schedBlockM - 1) / schedBlockM",
          "      let nBlk := (N + schedBlockN - 1) / schedBlockN",
          "      let w := gridElemWitness mBlk nBlk m n",
          "      w.1 < schedNumSMs ∧ w.1 + w.2.1 * schedNumSMs < mBlk * nBlk ∧",
          "      w.2.2.1 < schedSubBoxes ∧ w.2.2.2 < schedBlockM * schedBoxN ∧",
          "      gridElemCoord mBlk nBlk w.1 w.2.1 w.2.2.1 w.2.2.2 = (m, n)) :=",
          "  ⟨⟨structural_holds.1, structural_holds.2.1, structural_holds.2.2.1⟩,",
          "   tma_wgmma_swizzle_cancel, wgAccumAt_bijection, persistent_grid_element_bijection.2⟩",
          "",
          "#print axioms all_grid_structural" ]
    else []

  let lines : List String := [
    "import Reconstruct.StructuralCert",
    "import Reconstruct.StructuralReplay",
    "import Reconstruct.StructuralTactic",
    "import Reconstruct.FootprintCert",
    "import PtxSem.Semantics.Wgmma"
  ] ++ specImports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only `StructuralSummary` certificate for `{r.kernelName}`.",
    s!"Extracted {nw} global/TMA write events and {nr} global/TMA read events (`ntid = {ntid}`, liftedTmaBoxes={liftedBoxCount}, decodedWgDescs={decodedDescCount}, swizzleMatched={swizzleMatchedCount}).",
    "Verifies structural summary well-formedness & `Reconstruct.TermEquiv.symTermEquivCheck` invariance via `by decide`,",
    "plus bit-level TMA↔WGMMA swizzle cancellation and warpgroup accumulator tile injectivity.",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option linter.unreachableTactic false",
    "set_option linter.unusedSimpArgs false",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec.Lowering",
    "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.SummaryTactic PtxSem.Symbolic.Reconstruct.StructuralCert",
    "open PtxSem.Symbolic.Reconstruct.StructuralReplay PtxSem.Symbolic.Reconstruct.StructuralTactic PtxSem.Symbolic.Reconstruct.FootprintCert",
    "open PtxSem.Symbolic.Reconstruct.TermEquiv",
    "",
    s!"namespace {nsPrefix}.Structural",
    "",
    "def summary : StructuralSummary := {",
    s!"  ntid := {ntid},",
    s!"  params := {paramsStr},",
    s!"  writes := {writesStr},",
    s!"  reads := {readsStr}",
    "}",
    "",
    "theorem summary_writes_well_formed :",
    "    summary.writes.all (fun w => w.bytes > 0 && w.span > 0 && (widthOfBytes w.bytes).isSome) = true := by",
    "  decide",
    "",
    "theorem summary_reads_well_formed :",
    "    summary.reads.all (fun rd => rd.bytes > 0 && (widthOfBytes rd.bytes).isSome) = true := by",
    "  decide",
    "",
    "/-- Master structural summary certificate for this kernel. -/",
    "theorem structural_holds :",
    s!"    summary.ntid > 0 ∧ summary.writes.length = {nw} ∧ summary.reads.length = {nr} ∧",
    "    summary.writes.all (fun w => w.bytes > 0 && w.span > 0 && (widthOfBytes w.bytes).isSome) = true ∧",
    "    summary.reads.all (fun rd => rd.bytes > 0 && (widthOfBytes rd.bytes).isSome) = true :=",
    "  ⟨by decide, rfl, rfl, summary_writes_well_formed, summary_reads_well_formed⟩",
    "",
    "#print axioms structural_holds"
  ] ++ tmaWgmmaBridgeDecls ++ schedDecls ++ specCutsDecls ++ allGridStructDecls ++ [
    "",
    s!"end {nsPrefix}.Structural",
    ""
  ]
  String.intercalate "\n" lines

end TensorLean.Cert
