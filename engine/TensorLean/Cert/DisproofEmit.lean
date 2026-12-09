import TensorLean.Check.Pipeline
import TensorLean.Check.BugDetect
import TensorLean.Cert.TermEmit

/-!
# Automatic Lean 4 `BugDisproof.lean` Certificate Synthesizer (`TensorLean.Cert.DisproofEmit`)

Automatically synthesizes a standalone, zero-`sorryAx`, zero-`native_decide` Lean 4 formal
bug disproof certificate (`BugDisproof.lean`) for every verified bug found by `BugDetect`:

- **DeepGEMM Issue #490 (32-bit `mad.lo.s32` / `mul.lo.s32` wraparound)**:
  Embeds the exact symbolically-executed PTX `SymTerm` (`guard` and `addr`) extracted from
  `kernel.ptx`, instantiates the concrete legal host witness `env`, and proves inside Lean's
  kernel (`by rfl` / `by decide`):
  1. `guard.eval env = some 1` (the buggy thread executes the access);
  2. `addr.eval env = some ptxAddr` (exact PTX 32-bit wraparound address);
  3. `ptxAddr ≠ mathAddr` (strict mismatch with the true 64-bit mathematical tensor address);
  4. When bound to `transpose_fp32_spec`, also proves `¬ (((134217732 + 3) / 4 * 4 : ℕ) : ℤ) * 32 ≤ 2 ^ 32`
     while `134217732 < 2147483648` (all host preconditions hold, violating `SafeFromIssue490`).

- **DeepGEMM Issue #518 (Unaligned 128-bit `ld.global.v4.u32` load on 4B-aligned FP32 slice)**:
  Embeds the exact extracted PTX `SymTerm` (`guard` and `addr`) of the 16-byte vector load
  and proves inside Lean's kernel (`by rfl` / `by decide`):
  `guard.eval env = some 1 ∧ addr.eval env = some ptxAddr ∧ ptxAddr % 4 = 0 ∧ ptxAddr % 16 ≠ 0`.

- **FA3 Issue #3184 (Unprotected `div.s32` division by zero)**:
  Proves inside Lean's kernel (`by rfl`) that PTX `div.s32` evaluates to `none` (PTX UB) on
  the valid boundary witness `B = 1, seqlen_q = [1], seqlen_k = [0], blocks_per_sm = 0`.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic
open TensorLean.Check TensorLean.Spec

private def emitWitnessEnv (name : String) (w : WitnessEnv) : List String :=
  let cases := w.map fun (v, z) =>
    s!"  | {emitVar v} => some ({z} : ℤ)"
  [s!"private def {name} : Var → Option ℤ"] ++ cases ++ ["  | _ => none"]

/-- Emit a standalone, zero-`sorryAx`, zero-`native_decide` `BugDisproof.lean` module
    for all bugs detected in `r`. Returns `none` if no bugs were detected. -/
def emitBugDisproofCertificate (r : PipelineReport) (nsPrefix : String) : Option String :=
  if r.detectedBugs.isEmpty then none
  else some <| Id.run do
    let mut imports : List String := [
      "import PtxSem.Symbolic.SymTerm",
      "import Reconstruct.StructuralCert"
    ]
    let mut opens : List String := [
      "open PtxSem.Semantics PtxSem.Symbolic"
    ]
    if let some sp := r.specInfo then
      imports := imports ++ [s!"import {sp.loweredModule}"]
      opens := opens ++ ["open Spec Spec.Lowering", s!"open {sp.entryNamespace}"]

    let mut decls : List String := []
    let mut thmNames : List String := []

    for (bug, idx) in r.detectedBugs.zipIdx do
      let envNm := s!"witnessEnv_{idx}"
      let gdNm := s!"bugGuard_{idx}"
      let tgtNm := s!"bugTerm_{idx}"
      decls := decls ++ [
        s!"/-! ### Bug #{idx + 1}: {bug.title}",
        s!"{bug.explanation} -/",
        ""
      ] ++ emitWitnessEnv envNm bug.witness ++ [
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
          s!"/-- Formal PTX counterexample disproof ({tag}, site {bug.site}):",
          s!"    on a valid host launch (`param < 2^31`), the access guard holds (`eval = some 1`),",
          s!"    yet 32-bit `mad.lo`/`mul.lo` wraps the PTX address to `{ptxA}` ≠ `{mathA}` (true 64-bit address). -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = some ({ptxA} : ℤ) ∧",
          s!"    ({ptxA} : ℤ) ≠ ({mathA} : ℤ) :=",
          s!"  ⟨rfl, rfl, by decide⟩",
          ""
        ]
        -- If bound to `transpose_fp32_spec`, also prove the counterexample satisfies `mn < 2^31`
        -- while violating `SafeFromIssue490` (`align4(MN) * 32 ≤ 2^32`).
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
          s!"/-- Formal PTX counterexample disproof ({tag}, site {bug.site}):",
          s!"    on a valid 4-byte-aligned FP32 tensor pointer (`{ptxA} % 4 = 0`), the 128-bit",
          s!"    `ld.global.v4` vector load guard holds (`eval = some 1`) and accesses misaligned",
          s!"    address `{ptxA}` (`{ptxA} % 16 ≠ 0`), violating PTX ISA 16-byte vector alignment. -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = some ({ptxA} : ℤ) ∧",
          s!"    ({ptxA} : ℤ) % 4 = 0 ∧",
          s!"    ({ptxA} : ℤ) % 16 ≠ 0 :=",
          s!"  ⟨rfl, rfl, by decide, by decide⟩",
          ""
        ]
      | .divByZero32 tag =>
        let thmNm := s!"disproof_issue3184_site_{bug.site}_{idx}"
        thmNames := thmNames ++ [thmNm]
        decls := decls ++ [
          s!"/-- Formal PTX counterexample disproof ({tag}, site {bug.site}):",
          s!"    unprotected `div.s32` receives divisor `0` (`blocks_per_sm = 0` when `seqlen_k = [0]`),",
          s!"    evaluating to `none` (PTX undefined behavior). -/",
          s!"theorem {thmNm} :",
          s!"    {gdNm}.eval {envNm} = some 1 ∧",
          s!"    {tgtNm}.eval {envNm} = none :=",
          s!"  ⟨rfl, rfl⟩",
          ""
        ]

    let axiomPrints := thmNames.map fun nm => s!"#print axioms {nm}"
    let lines := imports.eraseDups ++ [
      "",
      s!"/-! Auto-generated standalone Lean 4 Formal Bug Disproof certificate for `{r.kernelName}`.",
      s!"Detected and formally disproved {r.detectedBugs.length} real PTX bug(s).",
      "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
      "",
      "set_option linter.unusedVariables false",
      "set_option maxRecDepth 200000",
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
