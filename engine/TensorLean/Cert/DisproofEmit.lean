import Reconstruct.Disproof
import TensorLean.Check.Pipeline
import TensorLean.Check.BugDetect
import TensorLean.Cert.TermEmit

/-!
# Official `Reconstruct.Disproof` `BugDisproof.lean` Certificate Synthesizer (`TensorLean.Cert.DisproofEmit`)

Synthesizes standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide` Lean 4 formal
bug disproof certificates (`BugDisproof.lean`) built directly on upstream **`Reconstruct.Disproof`**:
- Constructs concrete `Launch ℝ` (`writeParams`, `rd_writeParams_lookup`, `paramFits_of_rd_int`)
  and `Mem ℝ` (`Mem.empty`, `memIntFits_of_rd_num`), bound to official `Lowered.*.memSpec`
  (`launch_ntid_matches_spec`) whenever a spec is present.
- Lifts pure `SymTerm.eval` evaluations to operational `cutIterEnv zeroCutVal L cid tid none 0`
  via **`Reconstruct.Disproof.evalInt_of_mkConcreteEnv`**.
- Proves formal universal-contract **negation theorems** (`¬ ∀ L M cid t, ...`):
  1. **32-bit Index Overflow (`DeepGEMM#490` / `SMT-BV-Overflow32`)**:
     `not_no_wrap32_site_*` — disproves universal 64-bit non-wrapping address agreement over `Launch ℝ`.
  2. **Unaligned 128-bit Vector Load (`DeepGEMM#518` / `SMT-BV-Align16`)**:
     `not_vector_aligned_16_site_*` — disproves universal 16-byte vector load alignment over `Launch ℝ`.
  3. **Unprotected `div.s32` Division by Zero (`FA3#3184`)**:
     `not_div_defined_site_*` — proves `evalInt ... bugTerm = none` on legal `Launch ℝ`, disproving universal definedness.
  4. **Definite Cross-Thread Data Race (`DRF-Race`)**:
     `not_drf_disjoint_site_*` — proves two distinct threads `tA ≠ tB` access overlapping addresses,
     disproving `Reconstruct.DlfDrf.DisjointMod`.
  5. **Divergent Barrier Deadlock (`DLF-BarDivergence`)**:
     `not_deadlockFree_and_not_terminates_*` — instantiates `Reconstruct.Disproof.not_deadlockFree_and_not_terminates_of_stuck`
     with `runGroupTrace_sound` + `allGroupsBlocked_sound` (`by decide`).
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic
open PtxSem.Symbolic.Reconstruct.Disproof
open TensorLean.Check TensorLean.Spec

private def emitWitnessEnv (name : String) (w : WitnessEnv) : List String :=
  let cases := w.map fun (v, z) =>
    s!"  | {emitVar v} => some ({z} : ℤ)"
  [s!"private def {name} : Var → Option ℤ"] ++ cases ++ ["  | _ => none"]

/-- Extract deduplicated `(offset, width, normalizedVal)` parameter rows from a `WitnessEnv`. -/
private def extractWitnessParams (w : WitnessEnv) : List (Nat × Width × ℤ) := Id.run do
  let mut seen : List Nat := []
  let mut out : Array (Nat × Width × ℤ) := #[]
  for (v, z) in w do
    match v with
    | .param off wd =>
      if !seen.contains off then
        seen := off :: seen
        let m : ℤ := 2 ^ wd.bits
        let zNorm : ℤ := if z < 0 || m ≤ z then z % m else z
        out := out.push (off, wd, zNorm)
    | _ => pure ()
  return out.toList

private def lookupWitnessNat (w : WitnessEnv) (v : Var) (defaultVal : Nat := 0) : Nat :=
  match w.find? (·.1 == v) with
  | some (_, z) => if z ≥ 0 then z.toNat else defaultVal
  | none => defaultVal

private def emitParamCellList (name : String) (ps : List (Nat × Width × ℤ)) : List String :=
  let items := ps.map fun (off, wd, z) =>
    s!"  ({off}, ⟨{emitWidth wd}, .int ({z} : ℤ)⟩)"
  if items.isEmpty then
    [s!"private noncomputable def {name} : List (Addr × Cell ℝ) := []"]
  else
    [s!"private noncomputable def {name} : List (Addr × Cell ℝ) := ["] ++
    [String.intercalate ",\n" items] ++
    ["]"]

private def emitParamSpecList (name : String) (ps : List (Nat × Width × ℤ)) : String :=
  let items := ps.map fun (off, wd, z) => s!"({off}, {emitWidth wd}, ({z} : ℤ))"
  s!"private def {name} : List (Nat × Width × ℤ) := [{String.intercalate ", " items}]"

private def emitParamTypeList (name : String) (ps : List (Nat × Width × ℤ)) : String :=
  let items := ps.map fun (off, wd, _) => s!"({off}, {emitWidth wd})"
  s!"private def {name} : List (Nat × Width) := [{String.intercalate ", " items}]"

/-- Emit `paramFits` and `paramsLoad` proofs over `writeParams paramList`. -/
private def emitLaunchAndFitsDecls (idx : Nat) (ps : List (Nat × Width × ℤ))
    (bx by_ bz cx cy cz : Nat) (specOpt : Option OfficialSpecInfo) : List String :=
  let plNm := s!"paramList_{idx}"
  let pmNm := s!"paramMem_{idx}"
  let rdNm := s!"rd_paramMem_{idx}"
  let lNm := s!"L_{idx}"
  let pSpecNm := s!"paramSpec_{idx}"
  let pTypesNm := s!"paramTypes_{idx}"
  let mFitsNm := s!"memIntFits_empty_{idx}"
  let pFitsNm := s!"paramFits_{idx}"
  let pLoadNm := s!"paramsLoad_{idx}"
  let rcasesPat :=
    if ps.isEmpty then ""
    else String.intercalate " | " (List.replicate ps.length "rfl")
  let pFitsBody : List String :=
    if ps.isEmpty then
      ["  intro p hp; cases hp"]
    else
      [ s!"  intro p hp",
        s!"  simp only [{pTypesNm}, List.mem_cons, List.not_mem_nil, or_false] at hp",
        s!"  rcases hp with {rcasesPat}",
        s!"  all_goals exact (paramFits_of_rd_int (({rdNm} _).trans rfl) (by decide) (by decide)).1" ]
  let pLoadBody : List String :=
    if ps.isEmpty then
      ["  intro p hp; cases hp"]
    else
      [ s!"  intro p hp",
        s!"  simp only [{pSpecNm}, List.mem_cons, List.not_mem_nil, or_false] at hp",
        s!"  rcases hp with {rcasesPat}",
        s!"  all_goals exact load_of_rd_some (({rdNm} _).trans rfl)" ]
  let specMatchLines : List String :=
    match specOpt with
    | some sp =>
      if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
        [ s!"/-- Counterexample launch block shape matches official `{sp.specShortName}`. -/",
          s!"theorem launch_ntid_matches_spec_{idx} : {lNm}.ntid = some ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block := rfl",
          "" ]
      else []
    | none => []
  emitParamCellList plNm ps ++ [
    emitParamSpecList pSpecNm ps,
    emitParamTypeList pTypesNm ps,
    s!"private noncomputable def {pmNm} : Mem ℝ := writeParams {plNm}",
    s!"private theorem {rdNm} (a : Addr) : {pmNm}.rd a = {plNm}.lookup a := rd_writeParams_lookup {plNm} a",
    s!"private noncomputable def {lNm} : Launch ℝ := \{",
    s!"  param := {pmNm},",
    s!"  nctaid := ⟨{cx + 1}, {cy + 1}, {cz + 1}⟩,",
    s!"  ntid := some ⟨{bx}, {by_}, {bz}⟩",
    "}",
    s!"private theorem {mFitsNm} : MemIntFits (Mem.empty (𝕜 := ℝ)) :=",
    "  memIntFits_of_rd_num Mem.empty fun _ _ h => by simp [Mem.rd_empty] at h",
    s!"private theorem {pFitsNm} : ∀ p ∈ {pTypesNm}, ParamFits {lNm} p.1 p.2 := by"
  ] ++ pFitsBody ++ [
    s!"private theorem {pLoadNm} : ∀ p ∈ {pSpecNm}, MemRead.load {lNm}.param p.1 p.2.1 = some (.int p.2.2) := by"
  ] ++ pLoadBody ++ [""] ++ specMatchLines

/-- Emit a standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide` `BugDisproof.lean`
    built directly on upstream `Reconstruct.Disproof`. Returns `none` if no bugs were detected. -/
def emitBugDisproofCertificate (r : PipelineReport) (nsPrefix : String) : Option String :=
  if r.detectedBugs.isEmpty then none
  else some <| Id.run do
    let hasRace := r.detectedBugs.any fun b => match b.kind with | .dataRace .. => true | _ => false
    let mut imports : List String := [
      "import Reconstruct.Disproof",
      "import Reconstruct.StructuralCert"
    ] ++ (if hasRace then ["import Reconstruct.DlfDrf.CertCore"] else [])
    let mut opens : List String := [
      "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Frontend",
      "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert",
      "open PtxSem.Symbolic.Reconstruct.Disproof"
    ]
    if let some sp := r.specInfo then
      if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
        imports := imports ++ [s!"import {sp.loweredModule}"]
        opens := opens ++ [s!"open {sp.entryNamespace}"]

    let bx := max 1 r.blockShape.x
    let by_ := max 1 r.blockShape.y
    let bz := max 1 r.blockShape.z
    let ntid := max 1 r.blockShape.size

    let mut decls : List String := []
    let mut thmNames : List String := []

    for (bug, idx) in r.detectedBugs.zipIdx do
      let envNm := s!"witnessEnv_{idx}"
      let gdNm := s!"bugGuard_{idx}"
      let tgtNm := s!"bugTerm_{idx}"
      let ps := extractWitnessParams bug.witness
      let cx := lookupWitnessNat bug.witness (.sreg .ctaidX) 0
      let cy := lookupWitnessNat bug.witness (.sreg .ctaidY) 0
      let cz := lookupWitnessNat bug.witness (.sreg .ctaidZ) 0
      let tid := min (ntid - 1) (lookupWitnessNat bug.witness .tid 0)
      let cid : Dim3 := ⟨cx, cy, cz⟩

      -- Check if `mkConcreteEnv` directly evaluates `guardTerm` & `targetTerm`
      let cEnv := mkConcreteEnv cid tid none ps []
      let concreteGuardOk : Bool := bug.guardTerm.eval cEnv == some 1
      let concreteTargetVal : Option ℤ := bug.targetTerm.eval cEnv

      decls := decls ++ [
        s!"/-! ### Bug #{idx + 1}: {bug.title}",
        s!"{bug.explanation} -/",
        ""
      ] ++ emitLaunchAndFitsDecls idx ps bx by_ bz cx cy cz r.specInfo ++
        emitWitnessEnv envNm bug.witness ++ [
        s!"private def {gdNm} : SymTerm := {emitSymTerm bug.guardTerm}",
        s!"private def {tgtNm} : SymTerm := {emitSymTerm bug.targetTerm}",
        ""
      ]

      match bug.kind with
      | .indexOverflow32 tag =>
        let ptxA := bug.ptxValue.getD 0
        let mathA := bug.mathValue.getD 0
        let thmNm := s!"disproof_issue490_site_{bug.site}_{idx}"
        thmNames := thmNames ++ [thmNm]
        decls := decls ++ [
          s!"/-- Pure `SymTerm.eval` counterexample witness ({tag}, site {bug.site}):",
          s!"    guard holds (`some 1`), 32-bit PTX wraps to `{ptxA}` ≠ `{mathA}` (true 64-bit address). -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = some ({ptxA} : ℤ) ∧",
          s!"    ({ptxA} : ℤ) ≠ ({mathA} : ℤ) :=",
          s!"  ⟨rfl, rfl, by decide⟩",
          ""
        ]
        if concreteGuardOk && concreteTargetVal == some ptxA then
          let negNm := s!"not_no_wrap32_site_{bug.site}_{idx}"
          thmNames := thmNames ++ [negNm]
          decls := decls ++ [
            s!"/-- Formal `Reconstruct.Disproof` negation ({tag}, site {bug.site}):",
            s!"    refutes universal 64-bit non-wrapping address agreement over legal `Launch ℝ` / `Mem ℝ`. -/",
            s!"theorem {negNm} :",
            s!"    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (t : Nat),",
            s!"      (∀ p ∈ paramTypes_{idx}, ParamFits L p.1 p.2) → MemIntFits M → t < {ntid} →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid t none 0) M {gdNm} = some 1 →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid t none 0) M {tgtNm} = some ({mathA} : ℤ)) := by",
            "  intro h",
            s!"  have hg : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {gdNm} = some 1 :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have ha : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {tgtNm} = some ({ptxA} : ℤ) :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have hmath := h L_{idx} Mem.empty ⟨{cx}, {cy}, {cz}⟩ {tid} paramFits_{idx} memIntFits_empty_{idx} (by decide) hg",
            s!"  rw [ha] at hmath",
            s!"  exact (by decide : (some ({ptxA} : ℤ) : Option ℤ) ≠ some ({mathA} : ℤ)) hmath",
            ""
          ]
        if let some sp := r.specInfo then
          if sp.specShortName == "transpose_fp32_spec" then
            let domNm := s!"disproof_issue490_violates_safe_domain_{idx}"
            thmNames := thmNames ++ [domNm]
            decls := decls ++ [
              s!"/-- `MN = 134217732` satisfies official `transpose_fp32_spec` host bound `mn < 2^31`,",
              s!"    yet violates `SafeFromIssue490` (`align4(MN) * 32 = 4294967424 > 2^32`). -/",
              s!"theorem {domNm} :",
              "    (134217732 : ℕ) < 2147483648 ∧",
              "    ¬ ((((134217732 + 3) / 4 * 4 : ℕ) : ℤ) * 32 ≤ 2 ^ 32) :=",
              "  ⟨by decide, by decide⟩",
              ""
            ]

      | .unalignedVectorLoad16 tag =>
        let ptxA := bug.ptxValue.getD 4100
        let thmNm := s!"disproof_issue518_site_{bug.site}_{idx}"
        thmNames := thmNames ++ [thmNm]
        decls := decls ++ [
          s!"/-- Pure `SymTerm.eval` alignment counterexample ({tag}, site {bug.site}):",
          s!"    guard holds (`some 1`), 128-bit `ld.global.v4` accesses `{ptxA}` (`% 4 = 0`, `% 16 ≠ 0`). -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = some ({ptxA} : ℤ) ∧",
          s!"    ({ptxA} : ℤ) % 4 = 0 ∧",
          s!"    ({ptxA} : ℤ) % 16 ≠ 0 :=",
          s!"  ⟨rfl, rfl, by decide, by decide⟩",
          ""
        ]
        if concreteGuardOk && concreteTargetVal == some ptxA then
          let negNm := s!"not_vector_aligned_16_site_{bug.site}_{idx}"
          thmNames := thmNames ++ [negNm]
          decls := decls ++ [
            s!"/-- Formal `Reconstruct.Disproof` negation ({tag}, site {bug.site}):",
            s!"    refutes universal 16-byte alignment of the 128-bit `ld.global.v4` load over legal `Launch ℝ` / `Mem ℝ`. -/",
            s!"theorem {negNm} :",
            s!"    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (t : Nat),",
            s!"      (∀ p ∈ paramTypes_{idx}, ParamFits L p.1 p.2) → MemIntFits M → t < {ntid} →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid t none 0) M {gdNm} = some 1 →",
            s!"      ∃ a : ℤ, evalInt (cutIterEnv zeroCutVal L cid t none 0) M {tgtNm} = some a ∧ a % 16 = 0) := by",
            "  intro h",
            s!"  have hg : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {gdNm} = some 1 :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have ha : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {tgtNm} = some ({ptxA} : ℤ) :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  obtain ⟨a, ha', hmod⟩ := h L_{idx} Mem.empty ⟨{cx}, {cy}, {cz}⟩ {tid} paramFits_{idx} memIntFits_empty_{idx} (by decide) hg",
            s!"  rw [ha] at ha'; injection ha' with hEq; subst hEq",
            s!"  exact (by decide : ({ptxA} : ℤ) % 16 ≠ 0) hmod",
            ""
          ]

      | .divByZero32 tag =>
        let thmNm := s!"disproof_issue3184_site_{bug.site}_{idx}"
        thmNames := thmNames ++ [thmNm]
        decls := decls ++ [
          s!"/-- Pure `SymTerm.eval` division-by-zero counterexample ({tag}, site {bug.site}):",
          s!"    unprotected `div.s32` receives divisor `0` and evaluates to `none` (PTX UB). -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = none :=",
          s!"  ⟨rfl, rfl⟩",
          ""
        ]
        match bug.targetTerm with
        | .app2 (.ibin .div ⟨.s, .w32⟩) (.var (.param off1 .w32)) (.var (.param off2 .w32)) =>
          let v1 := (ps.find? (fun p => p.1 == off1)).map (·.2.2) |>.getD 2
          let v2 := (ps.find? (fun p => p.1 == off2)).map (·.2.2) |>.getD 0
          let negNm := s!"not_div_defined_site_{bug.site}_{idx}"
          thmNames := thmNames ++ [negNm]
          decls := decls ++ [
            s!"/-- Formal `Reconstruct.Disproof` negation ({tag}, site {bug.site}):",
            s!"    proves `evalInt ... bugTerm = none` on concrete legal `Launch ℝ`, refuting universal definedness. -/",
            s!"theorem {negNm} :",
            s!"    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (t : Nat),",
            s!"      (∀ p ∈ paramTypes_{idx}, ParamFits L p.1 p.2) → MemIntFits M → t < {ntid} →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid t none 0) M {gdNm} = some 1 →",
            s!"      (evalInt (cutIterEnv zeroCutVal L cid t none 0) M {tgtNm}).isSome = true) := by",
            "  intro h",
            s!"  have hg : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {gdNm} = some 1 :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have h1 : MemRead.load L_{idx}.param {off1} Width.w32 = some (.int ({v1} : ℤ)) :=",
            s!"    load_of_rd_some ((rd_paramMem_{idx} {off1}).trans rfl)",
            s!"  have h2 : MemRead.load L_{idx}.param {off2} Width.w32 = some (.int ({v2} : ℤ)) :=",
            s!"    load_of_rd_some ((rd_paramMem_{idx} {off2}).trans rfl)",
            s!"  have hnone : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tid} none 0) (Mem.empty (𝕜 := ℝ)) {tgtNm} = none := by",
            s!"    simp only [evalInt, {tgtNm}, SymTerm.evalVal, cutIterEnv, cutThreadEnv, LoopSummary.envAt, withCutVal, threadEnv,",
            "      h1, h2, Option.bind_eq_bind, Fn2.evalVal, Fn2.isData, Fn2.eval, IBin.eval, Width.bits, toSigned]",
            "    decide",
            s!"  have hsome := h L_{idx} Mem.empty ⟨{cx}, {cy}, {cz}⟩ {tid} paramFits_{idx} memIntFits_empty_{idx} (by decide) hg",
            "  rw [hnone] at hsome",
            "  exact Bool.noConfusion hsome",
            ""
          ]
        | _ => pure ()

      | .dataRace tag site2 b1 b2 g2 a2 tidA tidB =>
        let pA := bug.ptxValue.getD 0
        let pB := bug.mathValue.getD 0
        let gd2Nm := s!"bugGuard2_{idx}"
        let tgt2Nm := s!"bugTerm2_{idx}"
        let negNm := s!"not_drf_disjoint_site_{bug.site}_{site2}_{idx}"
        thmNames := thmNames ++ [negNm]
        let cEnvA := mkConcreteEnv cid tidA none ps []
        let cEnvB := mkConcreteEnv cid tidB none ps []
        let bothOk :=
          bug.guardTerm.eval cEnvA == some 1 && bug.targetTerm.eval cEnvA == some pA &&
          g2.eval cEnvB == some 1 && a2.eval cEnvB == some pB
        decls := decls ++ [
          s!"private def {gd2Nm} : SymTerm := {emitSymTerm g2}",
          s!"private def {tgt2Nm} : SymTerm := {emitSymTerm a2}",
          ""
        ]
        if bothOk then
          decls := decls ++ [
            s!"/-- Formal `Reconstruct.Disproof` DRF negation ({tag}, sites {bug.site} & {site2}):",
            s!"    threads `{tidA} ≠ {tidB}` concurrently access overlapping intervals `[{pA}, {pA + b1})` and `[{pB}, {pB + b2})`. -/",
            s!"theorem {negNm} :",
            s!"    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (tA tB : Nat),",
            s!"      (∀ p ∈ paramTypes_{idx}, ParamFits L p.1 p.2) → MemIntFits M →",
            s!"      tA < {ntid} → tB < {ntid} → tA ≠ tB →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid tA none 0) M {gdNm} = some 1 →",
            s!"      evalInt (cutIterEnv zeroCutVal L cid tB none 0) M {gd2Nm} = some 1 →",
            s!"      ∀ aA aB : ℤ,",
            s!"        evalInt (cutIterEnv zeroCutVal L cid tA none 0) M {tgtNm} = some aA →",
            s!"        evalInt (cutIterEnv zeroCutVal L cid tB none 0) M {tgt2Nm} = some aB →",
            s!"        PtxSem.Symbolic.Reconstruct.DlfDrf.DisjointMod 4294967296 aA {b1} aB {b2}) := by",
            "  intro h",
            s!"  have hgA : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tidA} none 0) (Mem.empty (𝕜 := ℝ)) {gdNm} = some 1 :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have hgB : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tidB} none 0) (Mem.empty (𝕜 := ℝ)) {gd2Nm} = some 1 :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have haA : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tidA} none 0) (Mem.empty (𝕜 := ℝ)) {tgtNm} = some ({pA} : ℤ) :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have haB : evalInt (cutIterEnv zeroCutVal L_{idx} ⟨{cx}, {cy}, {cz}⟩ {tidB} none 0) (Mem.empty (𝕜 := ℝ)) {tgt2Nm} = some ({pB} : ℤ) :=",
            s!"    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h => by cases h) paramsLoad_{idx} (by decide)",
            s!"  have hdisj := h L_{idx} Mem.empty ⟨{cx}, {cy}, {cz}⟩ {tidA} {tidB} paramFits_{idx} memIntFits_empty_{idx} (by decide) (by decide) (by decide) hgA hgB ({pA} : ℤ) ({pB} : ℤ) haA haB",
            "  simp only [PtxSem.Symbolic.Reconstruct.DlfDrf.DisjointMod] at hdisj",
            "  omega",
            ""
          ]

      | .deadlockStuck tag deadNtid needCount arrivedCount =>
        let modNm := s!"deadModel_{idx}"
        let negNm := s!"not_deadlockFree_and_not_terminates_{idx}"
        thmNames := thmNames ++ [negNm]
        decls := decls ++ [
          s!"/-- Concrete 2-group `SyncModel` for divergent `bar.sync` ({tag}, site {bug.site}):",
          s!"    `{arrivedCount}` threads arrive and wait on barrier 0 (`need = {needCount}`), while `{deadNtid - arrivedCount}` skip it. -/",
          s!"private def deadGroupOf_{idx} (t : Fin {deadNtid}) : Fin 2 := if t.val < {arrivedCount} then ⟨0, by decide⟩ else ⟨1, by decide⟩",
          s!"private def deadMembers_{idx} (g : Fin 2) : List (Fin {deadNtid}) := (List.finRange {deadNtid}).filter (fun t => deadGroupOf_{idx} t == g)",
          s!"private def deadGroupProg_{idx} : Fin 2 → List PtxSem.Symbolic.Reconstruct.DlfDrf.SyncAct",
          "  | ⟨0, _⟩ => [.contrib 1 1, .waitRound 1]",
          "  | ⟨1, _⟩ => []",
          s!"private def deadGroupSize_{idx} : Fin 2 → Nat",
          s!"  | ⟨0, _⟩ => {arrivedCount}",
          s!"  | ⟨1, _⟩ => {deadNtid - arrivedCount}",
          s!"private def {modNm} : PtxSem.Symbolic.Reconstruct.DlfDrf.SyncModel {deadNtid} := \{",
          s!"  prog := fun t => deadGroupProg_{idx} (deadGroupOf_{idx} t)",
          s!"  need := fun _ _ => {needCount}",
          "}",
          s!"private def deadInit_{idx} : GSyncState 2 := ⟨fun _ => 0, fun _ => 0, []⟩",
          s!"/-- Formal `Reconstruct.Disproof` deadlock refutation ({tag}, site {bug.site}):",
          s!"    proves `¬ {modNm}.DeadlockFree ∧ ¬ {modNm}.Terminates` via `not_deadlockFree_and_not_terminates_of_stuck`. -/",
          s!"theorem {negNm} :",
          s!"    ¬ {modNm}.DeadlockFree ∧ ¬ {modNm}.Terminates := by",
          s!"  cases hrun : runGroupTrace deadGroupProg_{idx} deadGroupSize_{idx} (fun _ _ => {needCount}) deadInit_{idx} [⟨0, by decide⟩] with",
          "  | none => exact absurd hrun (by decide)",
          "  | some gs' =>",
          s!"    have hmem : ∀ (g : Fin 2) (t : Fin {deadNtid}), t ∈ deadMembers_{idx} g ↔ deadGroupOf_{idx} t = g := by",
          s!"      intro g t; simp [deadMembers_{idx}, List.mem_finRange]",
          s!"    have hnodup : ∀ g : Fin 2, (deadMembers_{idx} g).Nodup := fun g => (List.nodup_finRange {deadNtid}).filter _",
          s!"    have hsize : ∀ g : Fin 2, (deadMembers_{idx} g).length = deadGroupSize_{idx} g := by decide",
          s!"    have hreach0 := runGroupTrace_sound (M := {modNm}) hmem hnodup hsize (fun _ => rfl) (fun _ _ => rfl) [⟨0, by decide⟩] deadInit_{idx} gs' hrun",
          s!"    have hinit : deadInit_{idx}.toSyncState deadGroupOf_{idx} = PtxSem.Symbolic.Reconstruct.DlfDrf.SyncState.init {deadNtid} := rfl",
          "    rw [hinit] at hreach0",
          s!"    have hblk : allGroupsBlocked deadGroupProg_{idx} gs' = true := by",
          s!"      have h : (runGroupTrace deadGroupProg_{idx} deadGroupSize_{idx} (fun _ _ => {needCount}) deadInit_{idx} [⟨0, by decide⟩]).map (allGroupsBlocked deadGroupProg_{idx}) = some true := by decide",
          "      rw [hrun] at h; exact Option.some.inj h",
          s!"    have hstuck : ∀ s', ¬ {modNm}.Step (gs'.toSyncState deadGroupOf_{idx}) s' :=",
          s!"      allGroupsBlocked_sound (M := {modNm}) (groupOf := deadGroupOf_{idx}) (gProg := deadGroupProg_{idx}) (fun _ => rfl) hblk",
          s!"    have hunfin : ¬ {modNm}.Finished (gs'.toSyncState deadGroupOf_{idx}) := by",
          "      intro hfin",
          s!"      have h0 := hfin ⟨0, by decide⟩",
          s!"      have hpc : (runGroupTrace deadGroupProg_{idx} deadGroupSize_{idx} (fun _ _ => {needCount}) deadInit_{idx} [⟨0, by decide⟩]).map (fun s => s.pc ⟨0, by decide⟩) = some 1 := by decide",
          "      rw [hrun] at hpc",
          "      have hpc1 : gs'.pc 0 = 1 := Option.some.inj hpc",
          s!"      simp [GSyncState.toSyncState, deadGroupOf_{idx}, {modNm}, deadGroupProg_{idx}] at h0",
          "      omega",
          "    exact not_deadlockFree_and_not_terminates_of_stuck hreach0 hstuck hunfin",
          ""
        ]

    let axiomPrints := thmNames.map fun nm => s!"#print axioms {nm}"
    let lines := imports.eraseDups ++ [
      "",
      s!"/-! Auto-generated standalone `ProofCore`-only Lean 4 Formal Bug Disproof certificate for `{r.kernelName}`.",
      s!"Detected and formally disproved {r.detectedBugs.length} real PTX bug(s) via upstream `Reconstruct.Disproof`.",
      "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
      "",
      "set_option linter.unusedVariables false",
      "set_option maxRecDepth 200000",
      "set_option maxHeartbeats 8000000",
      ""
    ] ++ opens ++ [
      "",
      s!"namespace {nsPrefix}.Disproof",
      ""
    ] ++ decls ++ axiomPrints ++ [
      "",
      s!"end {nsPrefix}.Disproof",
      ""
    ]
    return String.intercalate "\n" lines

end TensorLean.Cert
