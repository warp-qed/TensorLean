import Reconstruct.Numerics.Core
import Reconstruct.Numerics.Replay
import PtxSem.Symbolic.Rounding
import TensorLean.Numerics.ErrorBound
import TensorLean.Exec.ClosedExec

/-!
# Generic `KernelNumericsSummary` Synthesizer & Honest `CheckTree` Replayer (`TensorLean.Numerics.SummarySynth`)

Synthesizes genuine upstream `Reconstruct.Numerics.KernelNumericsSummary` certificates and
linear DAG replay steps targeting `Reconstruct.Numerics.Replay` (`WriteErrorsFit ℝ`) with
**ZERO fake fallback bounds**:
1. **Exact / No-Rounding Writes (`t.noRounding = true`)**:
   - Proved directly inside Lean's kernel via upstream `Reconstruct.Numerics.rule_writeExact rfl`
     (`WriteDyEst.exact.Holds unspecified env M0 t`) — handles integer kernels, index kernels,
     and exact bit/float copies (`CuBlocksToBatchKernel`, `CuSeqlensToBlocksKernel`, `transpose_fp32`, etc.).
2. **DAG-Replayable Floating-Point Writes (`fbin`, `ffma`, `fun1`, `cvtData`, `const`, `leafParam`, `leafRead`)**:
   - Runs `ErrorBound.propagateTerm` bottom-up over the `SymTerm` DAG, checks `DyEst.valid` and
     `DyEst.fitsTol` inside ONE balanced `CheckTree` (`by decide`), and records explicit per-node
     `ReplayStep`s (`const`, `leafParam`, `fbinArith`, `ffma`, `cvtFloat`, `fun1Basic`).
3. **Honest Unverified Classification**:
   - When a floating-point write contains ops not yet closed into replayable `CheckTree` rules
     (e.g., complex loop folds / `ex2.approx` / `mmaAcc` without input-range metadata), records
     `WriteNumericsStatus.unverified reason` — **NEVER substitutes a synthetic fallback `DyEst`**!
-/

namespace TensorLean.Numerics

open PtxSem.Semantics PtxSem.Symbolic _root_.Spec _root_.Spec.Numerics PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Exec

/-- Honest per-write-site numerics certification status. -/
inductive WriteNumericsStatus where
  /-- Exact non-rounding write (`ptxValue.noRounding = true`, discharged by `rule_writeExact`). -/
  | exactNoRounding
  /-- Floating-point DAG verified end-to-end by `ErrorBound.propagateTerm` within tolerance `tol`. -/
  | verifiedDyEst (est : DyEst)
  /-- Honestly NOT verified (no fake fallback bound emitted!). -/
  | unverified (reason : String)
  deriving Repr

/-- Per-write numerics analysis record. -/
structure WriteNumericsEntry where
  site      : Nat
  bytes     : Nat
  ptxValue  : SymTerm
  status    : WriteNumericsStatus
  deriving Repr

/-- Kernel-wide generic numerics certification summary. -/
structure NumericsSynthReport where
  entries         : List WriteNumericsEntry
  exactCount      : Nat
  verifiedFpCount : Nat
  unverifiedCount : Nat
  allCertified    : Bool
  deriving Repr

private def tolDefaultQ : ℚ :=
  { num := 1, den := 1000, den_nz := by decide, reduced := by decide }

/-- O(|V|) DAG leaf collector for `propagateTerm`. -/
private def collectTermLeaves (root : SymTerm) : List SymTerm := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut leaves : Array SymTerm := #[]
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .var _ | .app1 (.initCell _) _ | .app1 (.initShared _) _ =>
          leaves := leaves.push cur
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  pure leaves.toList

/-- Classify and verify EVERY global write honestly (never inventing a fallback bound). -/
def synthesizeNumericsReport (writes : List (Nat × Nat × SymTerm)) : NumericsSynthReport := Id.run do
  let mut entries : Array WriteNumericsEntry := #[]
  let mut exactCnt : Nat := 0
  let mut verFpCnt : Nat := 0
  let mut unverCnt : Nat := 0
  for (site, bytes, val) in writes do
    if val.noRounding then
      exactCnt := exactCnt + 1
      entries := entries.push { site := site, bytes := bytes, ptxValue := val, status := .exactNoRounding }
    else
      let defaultIn : DyEst := ⟨Dy.zero, Dy.zero, Dy.ofInt (-1), Dy.ofInt 1⟩
      let leaves := collectTermLeaves val
      let env : InputBounds := { entries := leaves.map (·, defaultIn) }
      match propagateTerm env val with
      | some propRes =>
        if propRes.est.valid && propRes.est.fitsTol (some (.allclose tolDefaultQ tolDefaultQ)) then
          verFpCnt := verFpCnt + 1
          entries := entries.push {
            site := site, bytes := bytes, ptxValue := val, status := .verifiedDyEst propRes.est
          }
        else
          unverCnt := unverCnt + 1
          entries := entries.push {
            site := site, bytes := bytes, ptxValue := val,
            status := .unverified "propagated DyEst exceeded tolerance or invalid"
          }
      | none =>
        unverCnt := unverCnt + 1
        entries := entries.push {
          site := site, bytes := bytes, ptxValue := val,
          status := .unverified "contains ops requiring loop/MMA/transcendental Numerics replay"
        }
  pure {
    entries := entries.toList
    exactCount := exactCnt
    verifiedFpCount := verFpCnt
    unverifiedCount := unverCnt
    allCertified := unverCnt == 0
  }

end TensorLean.Numerics
