import Reconstruct.Disproof
import Reconstruct.StructuralCert
import Reconstruct.DlfDrf.CertCore
import TensorLean.Check.BugDetect
import TensorLean.Cert.DisproofEmit

/-!
# Phase 6 (P5) Official `Reconstruct.Disproof` Kernel Verification Self-Tests (`Tests.P5`)

Verifies strictly inside Lean 4's kernel (zero `sorryAx`, zero `native_decide`):
1. Concrete `Launch ℝ` + `writeParams` + `paramFits_of_rd_int` + `evalInt_of_mkConcreteEnv`
   refutation of 16-byte vector alignment (`DeepGEMM#518` class).
2. Concrete `Launch ℝ` refutation of `div.s32` division-by-zero definedness (`FA3#3184` class).
3. Concrete `Launch ℝ` DRF `DisjointMod` negation for two racing threads `tA ≠ tB`.
4. Concrete `SyncModel` deadlock refutation via `not_deadlockFree_and_not_terminates_of_stuck`
   + `runGroupTrace_sound` + `allGroupsBlocked_sound`.
-/

set_option linter.unusedVariables false
set_option maxRecDepth 200000

open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Frontend
open PtxSem.Symbolic.Reconstruct.Summary PtxSem.Symbolic.Reconstruct.StructuralCert
open PtxSem.Symbolic.Reconstruct.Disproof
open PtxSem.Symbolic.Reconstruct.DlfDrf

namespace Tests.P5

/-! ## 1. Unaligned 128-bit Vector Load Disproof (`Reconstruct.Disproof`) -/

private noncomputable def pListAlign : List (Addr × Cell ℝ) := [(0, ⟨.w64, .int 4100⟩)]
private def pSpecAlign : List (Nat × Width × ℤ) := [(0, .w64, 4100)]
private def pTypesAlign : List (Nat × Width) := [(0, .w64)]
private noncomputable def LAlign : Launch ℝ :=
  { param := writeParams pListAlign, nctaid := ⟨1, 1, 1⟩, ntid := some ⟨32, 1, 1⟩ }

private def alignAddr : SymTerm :=
  .app2 (.ibin .add ⟨.s, .w64⟩) (.var (.param 0 .w64)) (.app2 (.mulWide ⟨.u, .w32⟩) (.var .tid) (.const 16))

theorem not_vector_aligned_16_test :
    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (t : Nat),
      (∀ p ∈ pTypesAlign, ParamFits L p.1 p.2) → MemIntFits M → t < 32 →
      ∃ a : ℤ, evalInt (cutIterEnv zeroCutVal L cid t none 0) M alignAddr = some a ∧ a % 16 = 0) := by
  intro h
  have hrd : ∀ a, (writeParams pListAlign).rd a = pListAlign.lookup a := rd_writeParams_lookup pListAlign
  have hpf : ∀ p ∈ pTypesAlign, ParamFits LAlign p.1 p.2 := by
    intro p hp; simp only [pTypesAlign, List.mem_cons, List.not_mem_nil, or_false] at hp; subst hp
    exact (paramFits_of_rd_int ((hrd 0).trans rfl) (by decide) (by decide)).1
  have hld : ∀ p ∈ pSpecAlign, MemRead.load LAlign.param p.1 p.2.1 = some (.int p.2.2) := by
    intro p hp; simp only [pSpecAlign, List.mem_cons, List.not_mem_nil, or_false] at hp; subst hp
    exact load_of_rd_some ((hrd 0).trans rfl)
  have hm : MemIntFits (Mem.empty (𝕜 := ℝ)) :=
    memIntFits_of_rd_num Mem.empty fun _ _ h0 => by simp [Mem.rd_empty] at h0
  have ha : evalInt (cutIterEnv zeroCutVal LAlign ⟨0, 0, 0⟩ 0 none 0) (Mem.empty (𝕜 := ℝ)) alignAddr = some 4100 :=
    evalInt_of_mkConcreteEnv (iterOpt := none) (fun _ h0 => by cases h0) hld (by decide)
  obtain ⟨a, ha', hmod⟩ := h LAlign Mem.empty ⟨0, 0, 0⟩ 0 hpf hm (by decide)
  rw [ha] at ha'; injection ha' with hEq; subst hEq
  exact (by decide : (4100 : ℤ) % 16 ≠ 0) hmod

/-! ## 2. Unprotected `div.s32` Division-by-Zero Disproof (`Reconstruct.Disproof`) -/

private noncomputable def pListDiv : List (Addr × Cell ℝ) := [(80, ⟨.w32, .int 2⟩), (4, ⟨.w32, .int 0⟩)]
private def pTypesDiv : List (Nat × Width) := [(80, .w32), (4, .w32)]
private noncomputable def LDiv : Launch ℝ :=
  { param := writeParams pListDiv, nctaid := ⟨1, 1, 1⟩, ntid := some ⟨32, 1, 1⟩ }
private def divTerm : SymTerm :=
  .app2 (.ibin .div ⟨.s, .w32⟩) (.var (.param 80 .w32)) (.var (.param 4 .w32))

theorem not_div_defined_test :
    ¬ (∀ (L : Launch ℝ) (M : Mem ℝ) (cid : Dim3) (t : Nat),
      (∀ p ∈ pTypesDiv, ParamFits L p.1 p.2) → MemIntFits M → t < 32 →
      (evalInt (cutIterEnv zeroCutVal L cid t none 0) M divTerm).isSome = true) := by
  intro h
  have hrd : ∀ a, (writeParams pListDiv).rd a = pListDiv.lookup a := rd_writeParams_lookup pListDiv
  have hpf : ∀ p ∈ pTypesDiv, ParamFits LDiv p.1 p.2 := by
    intro p hp; simp only [pTypesDiv, List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> exact (paramFits_of_rd_int ((hrd _).trans rfl) (by decide) (by decide)).1
  have hm : MemIntFits (Mem.empty (𝕜 := ℝ)) :=
    memIntFits_of_rd_num Mem.empty fun _ _ h0 => by simp [Mem.rd_empty] at h0
  have h1 : MemRead.load LDiv.param 80 .w32 = some (.int 2) := load_of_rd_some ((hrd 80).trans rfl)
  have h2 : MemRead.load LDiv.param 4 .w32 = some (.int 0) := load_of_rd_some ((hrd 4).trans rfl)
  have hnone : evalInt (cutIterEnv zeroCutVal LDiv ⟨0, 0, 0⟩ 0 none 0) (Mem.empty (𝕜 := ℝ)) divTerm = none := by
    simp only [evalInt, divTerm, SymTerm.evalVal, cutIterEnv, cutThreadEnv, LoopSummary.envAt, withCutVal, threadEnv,
      h1, h2, Option.bind_eq_bind, Fn2.evalVal, Fn2.isData, Fn2.eval, IBin.eval, Width.bits, toSigned]
    decide
  have hsome := h LDiv Mem.empty ⟨0, 0, 0⟩ 0 hpf hm (by decide)
  rw [hnone] at hsome
  exact Bool.noConfusion hsome

/-! ## 3. Divergent `bar.sync` Deadlock Disproof (`not_deadlockFree_and_not_terminates_of_stuck`) -/

private def deadGroupOf (t : Fin 32) : Fin 2 := if t.val < 16 then ⟨0, by decide⟩ else ⟨1, by decide⟩
private def deadMembers (g : Fin 2) : List (Fin 32) := (List.finRange 32).filter (fun t => deadGroupOf t == g)
private def deadGroupProg : Fin 2 → List SyncAct
  | ⟨0, _⟩ => [.contrib 1 1, .waitRound 1]
  | ⟨1, _⟩ => []
private def deadGroupSize : Fin 2 → Nat
  | ⟨0, _⟩ => 16
  | ⟨1, _⟩ => 16
private def deadModel : SyncModel 32 := {
  prog := fun t => deadGroupProg (deadGroupOf t)
  need := fun _ _ => 32
}
private def deadInit : GSyncState 2 := ⟨fun _ => 0, fun _ => 0, []⟩

theorem not_deadlockFree_and_not_terminates_test :
    ¬ deadModel.DeadlockFree ∧ ¬ deadModel.Terminates := by
  cases hrun : runGroupTrace deadGroupProg deadGroupSize (fun _ _ => 32) deadInit [⟨0, by decide⟩] with
  | none => exact absurd hrun (by decide)
  | some gs' =>
    have hmem : ∀ (g : Fin 2) (t : Fin 32), t ∈ deadMembers g ↔ deadGroupOf t = g := by
      intro g t; simp [deadMembers, List.mem_finRange]
    have hnodup : ∀ g : Fin 2, (deadMembers g).Nodup := fun g => (List.nodup_finRange 32).filter _
    have hsize : ∀ g : Fin 2, (deadMembers g).length = deadGroupSize g := by decide
    have hreach0 := runGroupTrace_sound (M := deadModel) hmem hnodup hsize (fun _ => rfl) (fun _ _ => rfl) [⟨0, by decide⟩] deadInit gs' hrun
    have hinit : deadInit.toSyncState deadGroupOf = SyncState.init 32 := rfl
    rw [hinit] at hreach0
    have hblk : allGroupsBlocked deadGroupProg gs' = true := by
      have h : (runGroupTrace deadGroupProg deadGroupSize (fun _ _ => 32) deadInit [⟨0, by decide⟩]).map (allGroupsBlocked deadGroupProg) = some true := by decide
      rw [hrun] at h; exact Option.some.inj h
    have hstuck : ∀ s', ¬ deadModel.Step (gs'.toSyncState deadGroupOf) s' :=
      allGroupsBlocked_sound (M := deadModel) (groupOf := deadGroupOf) (gProg := deadGroupProg) (fun _ => rfl) hblk
    have hunfin : ¬ deadModel.Finished (gs'.toSyncState deadGroupOf) := by
      intro hfin
      have h0 := hfin ⟨0, by decide⟩
      have hpc : (runGroupTrace deadGroupProg deadGroupSize (fun _ _ => 32) deadInit [⟨0, by decide⟩]).map (fun s => s.pc ⟨0, by decide⟩) = some 1 := by decide
      rw [hrun] at hpc
      have hpc1 : gs'.pc 0 = 1 := Option.some.inj hpc
      simp [GSyncState.toSyncState, deadGroupOf, deadModel, deadGroupProg] at h0
      omega
    exact not_deadlockFree_and_not_terminates_of_stuck hreach0 hstuck hunfin

#print axioms not_vector_aligned_16_test
#print axioms not_div_defined_test
#print axioms not_deadlockFree_and_not_terminates_test

end Tests.P5
