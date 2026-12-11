import Reconstruct.DlfDrf.PipeDlf
import TensorLean.Concurrency.AsyncPipe

/-!
# Generic `PipeDlf.AffSpec` Lean Certificate Emitter (`TensorLean.Cert.PipeBridgeSynth`)

Compiles any verified `Reconstruct.DlfDrf.PipeDlf.AffSpec` (`AS.checkAll = true`) from
`Concurrency.AsyncPipe` into a standalone **`ProofCore`-only** Lean 4 `Termination.lean`
certificate proved strictly inside Lean's kernel via `by decide` + `AffSpec.deadlockFree_of_checkAll`!
Zero `sorryAx`, zero `native_decide`, zero kernel-specific hardcoding.
-/

namespace TensorLean.Cert

open PtxSem.Symbolic.Reconstruct.DlfDrf TensorLean.Concurrency

private def emitAff (a : Aff) : String :=
  s!"(\{ aQ := ({a.aQ} : ℤ), aJ := ({a.aJ} : ℤ), aC := ({a.aC} : ℤ) } : Aff)"

private def emitAffOp : AffOp → String
  | .contrib o amt num r => s!"AffOp.contrib {o} {amt} {emitAff num} {emitAff r}"
  | .waitParity o par num r => s!"AffOp.waitParity {o} {par} {emitAff num} {emitAff r}"
  | .waitRound o num r => s!"AffOp.waitRound {o} {emitAff num} {emitAff r}"
  | .tmaCopy o sb ss b num r => s!"AffOp.tmaCopy {o} {sb} {ss} {b} {emitAff num} {emitAff r}"
  | .wgIssue w rd r => s!"AffOp.wgIssue {w} {emitAff rd} {emitAff r}"
  | .wgWait w rd r => s!"AffOp.wgWait {w} {emitAff rd} {emitAff r}"

private def emitAffOrderRule : AffOrderRule → String
  | .singleShot => "AffOrderRule.singleShot"
  | .selfSync => "AffOrderRule.selfSync"
  | .pairPingPong ob d mg pg => s!"AffOrderRule.pairPingPong {ob} ({d} : ℤ) {mg} {pg}"
  | .ringPingPong hops pg pi =>
    let hs := hops.map fun (a, b, d) => s!"({a}, {b}, ({d} : ℤ))"
    s!"AffOrderRule.ringPingPong [{String.intercalate ", " hs}] {pg} {pi}"

private def emitAffObj (ob : AffObj) : String :=
  let rns := ob.roundNeeds.map fun (j, n) => s!"({j}, {n})"
  let pns := ob.periodicNeeds.map toString
  let cuts := ob.cuts.map emitAff
  s!"\{ objId := {ob.objId}, need := {ob.need}, phases := {emitAff ob.phases}, rule := {emitAffOrderRule ob.rule}, cuts := [{String.intercalate ", " cuts}], stepM := {ob.stepM}, roundNeeds := [{String.intercalate ", " rns}], periodicNeeds := [{String.intercalate ", " pns}] }"

private def emitAffLoop (lp : AffLoop) : String :=
  let bs := lp.body.map emitAffOp
  s!"\{ tQ := {lp.tQ}, tC := ({lp.tC} : ℤ), body := [{String.intercalate ", " bs}] }"

private def emitAffGroup (g : AffGroup) : String :=
  let pres := g.pre.map emitAffOp
  let posts := g.post.map emitAffOp
  let lpStr := match g.loop? with
    | none => "none"
    | some lp => s!"some ({emitAffLoop lp})"
  s!"\{ threads := {reprStr g.threads}, pre := [{String.intercalate ", " pres}], loop? := {lpStr}, post := [{String.intercalate ", " posts}] }"

/-- Emit a standalone **`ProofCore`-only** Lean 4 `Termination.lean` proving parametric
    `(affSpec.toSyncModel q).DeadlockFree ∧ (affSpec.toSyncModel q).Terminates` for all `q ≥ 1`
    via `AffSpec.deadlockFree_of_checkAll (by decide)`. Returns `none` if `AS.checkAll = false`. -/
def emitPipeDlfCertificate (kernelName nsPrefix : String) (rep : AsyncPipeReport) : Option String := do
  if !rep.affSpecChecked then none
  let AS ← rep.synthesizedSpec
  let grpStrs := AS.groups.map emitAffGroup
  let objStrs := AS.objects.map emitAffObj
  let lines := [
    "import Reconstruct.DlfDrf.PipeDlf",
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only Parametric Async Pipeline DLF certificate for `{kernelName}`.",
    s!"Synthesized generically via `Concurrency.AsyncPipe` ({rep.discoveredMbars.length} mbarrier objects).",
    "Proves all 6 `SyncModel` conditions (`Exact`, `Enough`, `NoEarlyArrival`, `NoLapping`, `NoCircularWait`,",
    "`WellNumbered`), `DeadlockFree`, and `Terminates` for all `q ≥ 1` via `by decide`.",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedVariables false",
    "set_option maxHeartbeats 8000000",
    "set_option maxRecDepth 200000",
    "",
    "open PtxSem.Symbolic.Reconstruct.DlfDrf",
    "",
    s!"namespace {nsPrefix}.DLF",
    "",
    "def affSpec : AffSpec := {",
    s!"  ntid := {AS.ntid}",
    "  groups := [",
    String.intercalate ",\n    " grpStrs,
    "  ]",
    "  objects := [",
    String.intercalate ",\n    " objStrs,
    "  ]",
    "}",
    "",
    "private theorem affSpec_checked : affSpec.checkAll = true := by decide",
    "",
    "/-- Parametric async pipeline Deadlock-Freedom & Termination for every `q ≥ 1`. -/",
    "theorem dlf_holds (q : Nat) (hq : 1 ≤ q) :",
    "    (affSpec.toSyncModel q).DeadlockFree ∧ (affSpec.toSyncModel q).Terminates :=",
    "  AffSpec.deadlockFree_of_checkAll hq affSpec_checked",
    "",
    "#print axioms dlf_holds",
    "",
    s!"end {nsPrefix}.DLF",
    ""
  ]
  some (String.intercalate "\n" lines)

end TensorLean.Cert
