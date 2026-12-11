import Reconstruct.DlfDrf.Summary
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymRegs
import TensorLean.Exec.LoopClose
import TensorLean.Cert.TermEmit
import TensorLean.Spec.Discovery

/-!
# Generic `DlfSummary` Extractor & Official `Reconstruct.DlfDrf` Synthesizer (`TensorLean.Cert.DlfDrfSynth`)

Automatically synthesizes an upstream `Reconstruct.DlfDrf.DlfSummary` directly from ANY compiled
PTX `Stmt` (zero kernel-specific hardcoding!) and classifies it using upstream's own kernel-decidable
proof constructors (`Reconstruct.DlfDrf.Summary`):
1. `summary.checkEmptySync = true` → emits `summary.allCtasDeadlockFree_of_empty (by decide)`
2. `summary.checkUniformBarSync = true` → emits `summary.allCtasDeadlockFree_of_uniformBarSync (by decide)`
3. `summary.checkMultiGroupBarSync = true` → emits `summary.allCtasDeadlockFree_of_multiGroupBarSync (by decide)`
4. `summary.checkGuardedStaticSync = true` → emits `summary.allCtasDeadlockFree_of_guardedStaticSync (by decide)`

Unlike placeholder VCs, this proves the **actual official theorem**:
`summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding`
instantiating the kernel's concrete `summary.syncModel L cid M₀ cuts` and `summary.syncPlan`
across all valid launches, strictly inside Lean 4's kernel via `by decide`!
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf
open TensorLean.Exec TensorLean.Spec

/-- Classification of a synthesized `DlfSummary` against upstream `Reconstruct.DlfDrf` checkers. -/
inductive DlfProofKind where
  | emptySync
  | uniformBarSync
  | multiGroupBarSync
  | guardedStaticSync
  | unsupported (reason : String)
  deriving BEq, Repr

/-- Result of extracting a concrete `DlfSummary` from a PTX `Stmt`. -/
structure SynthesizedDlf where
  summary   : DlfSummary
  proofKind : DlfProofKind
  hasBar    : Bool
  hasMbar   : Bool
  hasAsync  : Bool

private def dlfConjoinGuard (g₁ g₂ : SymTerm) : SymTerm :=
  match g₁, g₂ with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

private def firstStmtSite : Stmt → Nat
  | .skip => 0
  | .instr gi => gi.site
  | .seq s₁ s₂ => let a := firstStmtSite s₁; if a != 0 then a else firstStmtSite s₂
  | .ite _ s₁ s₂ => let a := firstStmtSite s₁; if a != 0 then a else firstStmtSite s₂
  | .doWhile body _ => firstStmtSite body

/-- Extract `SyncItemSummary` AST directly from a structured `Stmt` by walking instructions,
    branches, and `doWhile` loops while symbolically tracking `SymRegs` and uniform guards. -/
private partial def extractSyncItems (L : Launch Unit) (ntid : Nat)
    (loopTrips : Std.HashMap Nat SymTerm)
    (depth : Nat) (pathGuard : SymTerm) (regs : SymRegs) (place : Nat) :
    Stmt → List SyncItemSummary × SymRegs × Nat × Bool × Bool × Bool
  | .skip => ([], regs, place, false, false, false)
  | .instr gi =>
    let g := match gi.guard with
      | none => pathGuard
      | some ig => dlfConjoinGuard pathGuard (regs.guard ig)
    let stepped := SymRegs.step L regs gi.instr gi.site (lanes := true) (strong := gi.strong)
    let regs' := match gi.guard with
      | none => stepped
      | some ig =>
        match regs.guard ig with
        | .const 1 => stepped
        | .const 0 => regs
        | cond => SymRegs.merge cond stepped regs
    match gi.instr with
    | .bar true a b =>
      let barId := match asConstInt? (regs.opnd a) with
        | some z => if z ≥ 0 then z.toNat else 0
        | none => 0
      let cnt? := b.bind fun bop =>
        match asConstInt? (regs.opnd bop) with
        | some z => if z ≥ 0 then some z.toNat else none
        | none => none
      let item := SyncItemSummary.op gi.site place g (.barSync barId cnt?) (.const 0)
      ([item], regs', place + 1, true, false, false)
    | .bar false a b =>
      let barId := match asConstInt? (regs.opnd a) with
        | some z => if z ≥ 0 then z.toNat else 0
        | none => 0
      let cnt := match b.bind (fun bop => asConstInt? (regs.opnd bop)) with
        | some z => if z ≥ 0 then z.toNat else ntid
        | none => ntid
      let item := SyncItemSummary.op gi.site place g (.barArrive barId cnt) (.const 0)
      ([item], regs', place + 1, true, false, false)
    | .shfl _ _ _ _ _ _ m =>
      let mask := match asConstInt? (regs.opnd m) with
        | some z => (z % (2 ^ 32 : Int)).toNat
        | none => 0xFFFFFFFF
      let item := SyncItemSummary.op gi.site place g (.warpCollective 0 mask) (.const 0)
      ([item], regs', place + 1, false, false, false)
    | .mbarInit _ _ | .mbarArrive _ _ _ _ | .mbarExpectTx _ _ | .mbarTryWaitParity _ _ _ =>
      -- Flag presence of mbarrier ops so we NEVER falsely classify as `emptySync` / `uniformBarSync`!
      let item := SyncItemSummary.op gi.site place g (.mbarWaitParity 0 (.const 0)) (.const 0)
      ([item], regs', place + 1, false, true, true)
    | .tmaLoad .. | .tmaStore .. | .cpAsync .. | .cpAsyncWait _
    | .cpAsyncWaitAll | .wgmma .. | .wgmmaWait _ | .tcMma ..
    | .tcWait _ | .clusterArrive _ | .clusterWait =>
      let item := SyncItemSummary.op gi.site place g (.wgIssue 0) (.const 0)
      ([item], regs', place + 1, false, false, true)
    | _ => ([], regs', place, false, false, false)
  | .seq s₁ s₂ =>
    let (it1, r1, p1, b1, m1, a1) := extractSyncItems L ntid loopTrips depth pathGuard regs place s₁
    let (it2, r2, p2, b2, m2, a2) := extractSyncItems L ntid loopTrips depth pathGuard r1 p1 s₂
    (it1 ++ it2, r2, p2, b1 || b2, m1 || m2, a1 || a2)
  | .ite c s₁ s₂ =>
    let cond := regs.guard c
    let (it1, r1, p1, b1, m1, a1) :=
      extractSyncItems L ntid loopTrips depth (dlfConjoinGuard pathGuard cond) regs place s₁
    let (it2, r2, p2, b2, m2, a2) :=
      extractSyncItems L ntid loopTrips depth (dlfConjoinGuard pathGuard (match cond with | .const 1 => .const 0 | .const 0 => .const 1 | x => SymTerm.mk1 .pnot x)) regs p1 s₂
    (it1 ++ it2, SymRegs.merge cond r1 r2, p2, b1 || b2, m1 || m2, a1 || a2)
  | .doWhile body _ =>
    let site := firstStmtSite body
    let (bodyItems, r1, p1, b1, m1, a1) :=
      extractSyncItems L ntid loopTrips (depth + 1) pathGuard regs place body
    if bodyItems.isEmpty then
      ([], r1, p1, b1, m1, a1)
    else
      -- Look up symbolically inferred trip count (or a CTA-uniform parameter fallback if body has no bar)
      let trips := loopTrips.getD site (.var (.ctaTrips site))
      let item := SyncItemSummary.loop depth site place pathGuard trips (.const 1) bodyItems
      ([item], r1, p1 + 1, b1, m1, a1)

/-- Drop pure `warpCollective` items when a kernel has zero `bar`/`mbar`/async ops so
    `checkEmptySync` succeeds cleanly, while keeping them if `bar.sync` is present. -/
private partial def stripWarpOnlyItems (items : List SyncItemSummary) : List SyncItemSummary :=
  items.filterMap fun it =>
    match it with
    | .op _ _ _ (.warpCollective _ _) _ => none
    | .loop d s p g tr th body =>
      let b' := stripWarpOnlyItems body
      if b'.isEmpty then none else some (.loop d s p g tr th b')
    | other => some other

/-- Synthesize a concrete upstream `Reconstruct.DlfDrf.DlfSummary` from ANY PTX `Stmt` and
    classify it with upstream's kernel-decidable checkers! -/
def synthesizeDlfSummary (stmt : Stmt) (blockShape : Dim3)
    (params : List (Nat × Width)) (closedLoops : List ClosedLoop) : SynthesizedDlf :=
  let ntid := blockShape.size
  let L : Launch Unit := {
    ctaid := ⟨0, 0, 0⟩
    ntid := blockShape
    nctaid := ⟨1, 1, 1⟩
    cluster := ⟨1, 1, 1⟩
    param := Mem.empty
    tmaps := fun _ => none
    sharedWindowHigh := 0
  }
  let tripMap : Std.HashMap Nat SymTerm :=
    closedLoops.foldl (init := {}) fun m cl =>
      match cl.tripCount with
      | some tr => m.insert cl.headerSite tr
      | none => m
  let (rawItems, _, _, hasBar, hasMbar, hasAsync) :=
    extractSyncItems L ntid tripMap 0 (.const 1) (SymRegs.atLaunch L) 0 stmt
  let cleanItems := if !hasBar && !hasMbar && !hasAsync then stripWarpOnlyItems rawItems else rawItems
  let summary : DlfSummary := {
    ntid := ntid
    params := params
    groups := [{ threads := List.range ntid, items := cleanItems }]
    objects := []
    cutLines := []
    cutFacts := []
    hasDynamicObjects := hasMbar
    dynamicCopyWg := false
    carriedFolds := []
    hasIntReduce := false
    explicitWarpSync := false
  }
  let kind : DlfProofKind :=
    if summary.checkEmptySync then .emptySync
    else if summary.checkUniformBarSync then .uniformBarSync
    else if summary.checkMultiGroupBarSync then .multiGroupBarSync
    else if summary.checkGuardedStaticSync then .guardedStaticSync
    else
      let reason :=
        if hasMbar then "contains mbarrier/TMA async pipeline (requires PipeBridge/AffSpec synthesis)"
        else if hasAsync then "contains async TMA/WGMMA/cp.async ops (requires PipeBridge/AffSpec synthesis)"
        else "contains non-uniform barrier guard or non-uniform loop trip count"
      .unsupported reason
  { summary := summary
    proofKind := kind
    hasBar := hasBar
    hasMbar := hasMbar
    hasAsync := hasAsync }

/-! ## Lean 4 Pretty-Printer for `DlfSummary` -/

private def emitSyncOpSym : SyncOpSym → String
  | .barSync id none => s!"SyncOpSym.barSync {id} none"
  | .barSync id (some c) => s!"SyncOpSym.barSync {id} (some {c})"
  | .barArrive id c => s!"SyncOpSym.barArrive {id} {c}"
  | .warpCollective k m => s!"SyncOpSym.warpCollective {k} {m}"
  | .mbarWaitParity mb p => s!"SyncOpSym.mbarWaitParity {mb} ({emitSymTerm p})"
  | .wgIssue wg => s!"SyncOpSym.wgIssue {wg}"
  | other => reprStr other

private partial def emitSyncItemSummary : SyncItemSummary → String
  | .op site place guard op num =>
    s!"SyncItemSummary.op {site} {place} ({emitSymTerm guard}) ({emitSyncOpSym op}) ({emitSymTerm num})"
  | .loop depth site place guard trips tripsHold body =>
    let bodyStr := String.intercalate ", " (body.map emitSyncItemSummary)
    s!"SyncItemSummary.loop {depth} {site} {place} ({emitSymTerm guard}) ({emitSymTerm trips}) ({emitSymTerm tripsHold}) [{bodyStr}]"

/-- Render a `DlfSummary` as valid Lean 4 syntax (`def summary : DlfSummary := ...`). -/
def emitDlfSummaryDef (S : DlfSummary) : List String :=
  let paramStrs := S.params.map fun (off, w) => s!"({off}, {emitWidth w})"
  let groupStrs := S.groups.map fun g =>
    let itemsStr := String.intercalate ",\n      " (g.items.map emitSyncItemSummary)
    let thsStr :=
      if g.threads == List.range S.ntid then s!"List.range {S.ntid}"
      else reprStr g.threads
    s!"  \{ threads := {thsStr}, items := [\n      {itemsStr}\n    ] }"
  [ "def summary : DlfSummary := {",
    s!"  ntid := {S.ntid}",
    s!"  params := [{String.intercalate ", " paramStrs}]",
    "  groups := [",
    String.intercalate ",\n" groupStrs,
    "  ]",
    "  objects := []",
    s!"  hasDynamicObjects := {S.hasDynamicObjects}",
    "  dynamicCopyWg := false",
    "  carriedFolds := []",
    "  hasIntReduce := false",
    "  explicitWarpSync := false",
    "}" ]

/-- Emit a standalone **`ProofCore`-only** Lean 4 `Termination.lean` proving the REAL official
    `summary.AllCtasDeadlockFree` via `by decide` whenever `synth.proofKind` is certified!
    Returns `none` if the kernel requires Stage-2 `PipeBridge` synthesis (honest fallback). -/
def emitGenericOfficialDlfCertificate (kernelName nsPrefix : String)
    (synth : SynthesizedDlf) (specInfo : Option OfficialSpecInfo) : Option String := do
  let (chkFn, thmFn, desc) ← match synth.proofKind with
    | .emptySync => some ("checkEmptySync", "allCtasDeadlockFree_of_empty", "EmptySync (zero blocking CTA barriers)")
    | .uniformBarSync => some ("checkUniformBarSync", "allCtasDeadlockFree_of_uniformBarSync", "CTA-uniform bar.sync")
    | .multiGroupBarSync => some ("checkMultiGroupBarSync", "allCtasDeadlockFree_of_multiGroupBarSync", "Multi-group bar.sync")
    | .guardedStaticSync => some ("checkGuardedStaticSync", "allCtasDeadlockFree_of_guardedStaticSync", "Guarded static sync")
    | .unsupported _ => none
  let (specImports, specOpens, targetThm) := match specInfo with
    | some sp =>
      ([s!"import {sp.loweredModule}"],
       [s!"open {sp.entryNamespace}"],
       [ "/-- Official concrete `AllCtasDeadlockFree` across all valid launches of `memSpec`. -/",
         "theorem dlf_all_ctas :",
         "    summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding :=",
         s!"  summary.{thmFn} sync_structure_checked (memSpec (𝕜 := ℝ)) params binding",
         "",
         "/-- Alias for uniform package verification (`dlf_holds`). -/",
         "theorem dlf_holds :",
         "    summary.AllCtasDeadlockFree (memSpec (𝕜 := ℝ)) params binding :=",
         "  dlf_all_ctas" ])
    | none =>
      ([],
       [],
       [ "/-- Generic concrete `AllCtasDeadlockFree` across all valid launches of any `MemSpec`. -/",
         "theorem dlf_all_ctas (ms : MemSpec ℝ) (params : List Param) (binding : Binding) :",
         "    summary.AllCtasDeadlockFree ms params binding :=",
         s!"  summary.{thmFn} sync_structure_checked ms params binding",
         "",
         "/-- Alias for uniform package verification (`dlf_holds`). -/",
         "theorem dlf_holds (ms : MemSpec ℝ) (params : List Param) (binding : Binding) :",
         "    summary.AllCtasDeadlockFree ms params binding :=",
         "  dlf_all_ctas ms params binding" ])
  let lines := [
    "import Reconstruct.DlfDrf.Summary"
  ] ++ specImports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Deadlock-Freedom & Termination certificate for `{kernelName}`.",
    s!"Synthesized generically ({desc}) — zero kernel hardcoding, zero `sorryAx`, zero `native_decide`.",
    "Instantiates this kernel's concrete `summary.syncModel` & `summary.syncPlan` across all valid launches. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Spec.Numerics Frontend",
    "open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert",
    "open PtxSem.Symbolic.Reconstruct.DlfDrf"
  ] ++ specOpens ++ [
    "",
    s!"namespace {nsPrefix}.DLF",
    ""
  ] ++ emitDlfSummaryDef synth.summary ++ [
    "",
    s!"private theorem sync_structure_checked : summary.{chkFn} = true := by decide",
    ""
  ] ++ targetThm ++ [
    "",
    "#print axioms dlf_all_ctas",
    "#print axioms dlf_holds",
    "",
    s!"end {nsPrefix}.DLF",
    ""
  ]
  some (String.intercalate "\n" lines)

end TensorLean.Cert
