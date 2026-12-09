import Reconstruct.PureCert
import Reconstruct.FinalValue
import TensorLean.Spec.BinSearchVal

/-!
# Operational `SGridStep*` Termination (`TensorLean.Spec.TerminationVal`)

Proves literal operational grid termination directly over `PtxSem.Semantics.SGridStep`:

  `∃ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished`

without any abstract `SyncBridge` / `NoCircularWait` / fairness axioms.
Covers:
1. Universal grid sequentialization (`sgrid_terminates_of_threadTerm`): runs each CTA `c : Fin m`
   and each thread `i : Fin n` sequentially to `.exited` via `SGridStep.cta` + `SCTAStep.thread`;
2. `TermStmt` operational progress rules matching `SymStmt` (including finite `.doWhile` loops
   unrolled by strong induction on `hi - lo`);
3. Single-instruction progress lemmas (`exec_next_*`) for integer, predicate, `selp`, `mov`,
   `movSReg`, `cvta.to.global`, `ld.param`, `ld.global`, `st.global`, `fbin.f32`, `ffma.f32`,
   `ret`, and `noEffect`;
4. `pureExecBlock_term` (register-allocation-invariant straight-line termination) and
   `sgrid_fa4BinSearch_terminates` (total operational termination for FA4 `CuBlocksToBatchKernel`).
5. `pureExecStmt_term` for straight-line / `.ite` / `.ret` FP32 kernels (`vec_add`, `scale_bias`,
   `scalar_axpy`).

Zero `sorryAx`, zero `native_decide`, zero SMT axioms.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

set_option maxHeartbeats 6000000
set_option maxRecDepth 65536

namespace TensorLean.Spec.TerminationVal

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert PtxSem.Symbolic.Reconstruct.PureCert
open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.Summary
open TensorLean.Spec.ValHelpers TensorLean.Spec.BinSearchVal

section Core

variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-! ## 1. Single-Thread `SGridStep` Lifting & Grid Sequentialization -/

/-- One `SGridStep L` executing thread `(c, i)` via `sexec`. -/
theorem sgrid_thread_step {m n : Nat} {L : Launch 𝕜}
    {g : SGridConfig 𝕜 m n} {c : Fin m} {i : Fin n}
    {t' : SThread 𝕜} {sh' : CTAShared 𝕜}
    (hnc : (g.ctas c).phase ≠ .canceled)
    (hrun : ((g.cta c).threads i).th.status = .running)
    (hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh = some (.next t' sh')) :
    let s' : SCTAConfig 𝕜 n := { threads := upd (g.cta c).threads i t', sh := sh' }
    let g' : SGridConfig 𝕜 m n := (g.set c s').setPhase c .running
    SGridStep L g g' ∧
    (g'.ctas c).phase ≠ .canceled ∧
    ((g'.cta c).threads i) = t' ∧
    (∀ i' ≠ i, (g'.cta c).threads i' = (g.cta c).threads i') ∧
    (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
    (g'.cta c).sh = sh' := by
  have hstep? : (g.cta c).step? (L.cta c.val) i = some (.next t' sh') := by
    simp [SCTAConfig.step?, hrun, hsex]
  have hcta : SCTAStep (L.cta c.val) (g.cta c) { threads := upd (g.cta c).threads i t', sh := sh' } :=
    SCTAStep.thread hstep?
  have hgs : SGridStep L g ((g.set c { threads := upd (g.cta c).threads i t', sh := sh' }).setPhase c .running) :=
    SGridStep.cta hnc hcta
  refine ⟨hgs, ?_, ?_, ?_, ?_, ?_⟩
  · simp [SGridConfig.setPhase, SGridConfig.set, upd]
  · simp [SGridConfig.cta, SGridConfig.setPhase, SGridConfig.set, upd]
  · intro i' hi'
    simp [SGridConfig.cta, SGridConfig.setPhase, SGridConfig.set, upd, hi']
  · intro c' hc'
    simp [SGridConfig.setPhase, SGridConfig.set, upd, hc']
  · cases sh'
    simp [SGridConfig.cta, SGridConfig.setPhase, SGridConfig.set, upd]

private theorem wg_clash_empty (i : Instr) : ({} : WgState).clash i = false := by
  unfold WgState.clash
  cases i <;> simp

private theorem wg_note_empty (i : Instr) : ({} : WgState).note i = {} := rfl

private theorem tc_hazard_empty (i : Instr) : ({} : TcState).hazard i = false := by
  simp [TcState.hazard]

private theorem tc_awaits_empty (tid : Nat) (i : Instr) (ops : List AsyncOp) :
    ({} : TcState).awaits tid i ops = false := by
  simp [TcState.awaits]

private theorem execAccess_of_clean {L : Launch 𝕜} {tid : Nat} {i : Instr}
    {th th' : Thread 𝕜} {sh sh' : CTAShared 𝕜}
    (hwg : th.wg = {}) (htc : th.tc = {}) (hwg' : th'.wg = {})
    (hex : exec L tid i th sh = .next th' sh') :
    execAccess L tid i th sh = .next th' sh' := by
  unfold execAccess
  rw [hwg, htc, wg_clash_empty, tc_hazard_empty, tc_awaits_empty]
  simp only [Bool.false_eq_true, ↓reduceIte, hex, hwg', wg_note_empty]
  cases th'; simp only at hwg'; subst hwg'; rfl

/-- Invariant ensuring every symbolically integer-valued 64-bit register holds a genuine `.int`
(never a packed `.pair`), so `Thread.addrIn?` succeeds on every global/param address. -/
def NoPair64 (envV : Var → Option (Val 𝕜)) (M₀ : Mem 𝕜) (r : SymRegs) (rf : RegFile 𝕜) : Prop :=
  ∀ (x : Reg B64) (z : ℤ), (r.get B64 x.idx).evalVal envV M₀ = some (.int z) →
    ∀ a b, rf.get x ≠ .pair a b

private theorem noPair64_init (envV : Var → Option (Val 𝕜)) (M₀ : Mem 𝕜)
    (hinitV : ∀ c i, envV (.initReg c i) = none) (rf : RegFile 𝕜) :
    NoPair64 envV M₀ PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0 rf := by
  intro x z hz
  simp [PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0, SymRegs.get, SymTerm.evalVal, hinitV] at hz

private theorem noPair64_of_set_pred {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r r' : SymRegs} {rf : RegFile 𝕜} {d : Reg .pred} {v : Bool}
    (hnp : NoPair64 envV M₀ r rf)
    (hother : ∀ (x : Reg B64) (z : ℤ), (r'.get B64 x.idx).evalVal envV M₀ = some (.int z) →
      ∃ z', (r.get B64 x.idx).evalVal envV M₀ = some (.int z')) :
    NoPair64 envV M₀ r' (rf.set d v) := by
  intro x z hz a b
  obtain ⟨z', hz'⟩ := hother x z hz
  exact hnp x z' hz' a b

private theorem noPair64_of_set_bits {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r r' : SymRegs} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {v : Val 𝕜}
    (hnp : NoPair64 envV M₀ r rf)
    (hother : ∀ (x : Reg B64), (w = .w64 → x.idx ≠ d.idx) →
      ∀ z, (r'.get B64 x.idx).evalVal envV M₀ = some (.int z) →
      ∃ z', (r.get B64 x.idx).evalVal envV M₀ = some (.int z'))
    (hd : w = .w64 → ∀ a b, v ≠ .pair a b) :
    NoPair64 envV M₀ r' (rf.set d v) := by
  intro x z hz a b
  cases w with
  | w64 =>
    by_cases hidx : x.idx = d.idx
    · have hx : x = d := by cases x; cases d; simp at hidx; subst hidx; rfl
      subst hx
      simpa [RegFile.set, RegFile.get, upd] using hd rfl a b
    · obtain ⟨z', hz'⟩ := hother x (fun _ => hidx) z hz
      simpa [RegFile.set, RegFile.get, upd, hidx] using hnp x z' hz' a b
  | w8 | w16 | w32 | w128 =>
    obtain ⟨z', hz'⟩ := hother x (fun h => by cases h) z hz
    exact hnp x z' hz' a b

private theorem opnd_b64_isInt {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} (a : Operand B64) {z : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hnp : NoPair64 envV M₀ r th.regs)
    (ha : (r.opnd a).evalVal envV M₀ = some (.int z)) :
    ∃ x : ℤ, th.eval a = .int x := by
  cases a with
  | reg x =>
    have hget := hr B64 x.idx
    obtain ⟨hag, _⟩ := hget.direct (.int z) ha
    cases hrx : th.regs.get x with
    | int v => exact ⟨v, by simp [Thread.eval, hrx]⟩
    | num _ _ => rw [hrx] at hag; cases hag
    | pair p q => exact absurd hrx (hnp x z ha p q)
  | imm v => exact ⟨v % 2 ^ Width.w64.bits, rfl⟩
  | shared off => exact ⟨(th.sharedBase + off) % 2 ^ Width.w64.bits, rfl⟩

/-- Operational termination of a statement `s` on thread `(c, i)` inside any grid state reachable
from `g₀` (preserving all other CTAs and all other threads in CTA `c`). -/
def TermStmt {m n : Nat} (L : Launch 𝕜) (g₀ : SGridConfig 𝕜 m n)
    (c : Fin m) (i : Fin n) (envV : Var → Option (Val 𝕜)) (M₀ : Mem 𝕜)
    (r : SymRegs) (s : Stmt) (r' : SymRegs) (e : Bool) : Prop :=
  ∀ (g : SGridConfig 𝕜 m n) (k : List Stmt),
    Relation.ReflTransGen (SGridStep L) g₀ g →
    (g.ctas c).phase ≠ .canceled →
    ((g.cta c).threads i).th.status = .running →
    ((g.cta c).threads i).th.wg = {} →
    ((g.cta c).threads i).th.tc = {} →
    ((g.cta c).threads i).cont = s :: k →
    r.DescribesVal envV M₀ ((g.cta c).threads i).th.regs →
    r.BaseReadsVal envV M₀ ((g.cta c).threads i).th →
    NoPair64 envV M₀ r ((g.cta c).threads i).th.regs →
    ∃ g' : SGridConfig 𝕜 m n,
      Relation.ReflTransGen (SGridStep L) g g' ∧
      (g'.ctas c).phase ≠ .canceled ∧
      (∀ i' ≠ i, (g'.cta c).threads i' = (g.cta c).threads i') ∧
      (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
      (e = true → ((g'.cta c).threads i).th.status = .exited) ∧
      (e = false →
        ((g'.cta c).threads i).th.status = .running ∧
        ((g'.cta c).threads i).th.wg = {} ∧
        ((g'.cta c).threads i).th.tc = {} ∧
        ((g'.cta c).threads i).cont = k ∧
        r'.DescribesVal envV M₀ ((g'.cta c).threads i).th.regs ∧
        r'.BaseReadsVal envV M₀ ((g'.cta c).threads i).th ∧
        NoPair64 envV M₀ r' ((g'.cta c).threads i).th.regs)

/-- **Universal Grid Sequentialization**: if EVERY thread `(c, i)` terminates from its initial
continuation `[body]` under `TermStmt`, then `SGridConfig.init body L regs M₀` reaches a finished
grid state `g_f` (`g_f.Finished`) via finitely many `SGridStep L` steps! -/
theorem sgrid_terminates_of_threadTerm {m n : Nat} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {regs : Fin m → Fin n → RegFile 𝕜}
    {envV : Fin m → Fin n → Var → Option (Val 𝕜)}
    (hinitV : ∀ c i code idx, envV c i (.initReg code idx) = none)
    (hinit : ∀ c i,
      PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0.DescribesVal (envV c i) M₀ (((SGridConfig.init body L regs M₀).cta c).threads i).th.regs ∧
      PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0.BaseReadsVal (envV c i) M₀ (((SGridConfig.init body L regs M₀).cta c).threads i).th)
    (hterm : ∀ c i, ∃ rFin e,
      TermStmt L (SGridConfig.init body L regs M₀) c i (envV c i) M₀ PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0 body rFin e) :
    ∃ g_f : SGridConfig 𝕜 m n,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by
  let g₀ := SGridConfig.init body L regs M₀
  have finish_cta_rem : ∀ (c : Fin m) (rem : Nat) (hrem : rem ≤ n) (g : SGridConfig 𝕜 m n),
      Relation.ReflTransGen (SGridStep L) g₀ g →
      (g.ctas c).phase ≠ .canceled →
      (∀ i : Fin n, i.val < n - rem → (g.cta c).exited i) →
      (∀ i : Fin n, n - rem ≤ i.val → (g.cta c).threads i = (g₀.cta c).threads i) →
      ∃ g' : SGridConfig 𝕜 m n,
        Relation.ReflTransGen (SGridStep L) g g' ∧
        (g'.ctas c).phase ≠ .canceled ∧
        (∀ i : Fin n, (g'.cta c).exited i) ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') := by
    intro c rem
    induction rem with
    | zero =>
      intro _ g _ hnc hex _
      refine ⟨g, .refl, hnc, fun i => hex i (by omega), fun _ _ => rfl⟩
    | succ rem' ih =>
      intro hrem g hreach hnc hex hunt
      let i₀ : Fin n := ⟨n - (rem' + 1), by omega⟩
      have hi₀_eq : (g.cta c).threads i₀ = (g₀.cta c).threads i₀ := hunt i₀ (by dsimp [i₀]; omega)
      have hi₀_stat : ((g.cta c).threads i₀).th.status = .running := by rw [hi₀_eq]; rfl
      have hi₀_wg : ((g.cta c).threads i₀).th.wg = {} := by rw [hi₀_eq]; rfl
      have hi₀_tc : ((g.cta c).threads i₀).th.tc = {} := by rw [hi₀_eq]; rfl
      have hi₀_cont : ((g.cta c).threads i₀).cont = [body] := by rw [hi₀_eq]; rfl
      obtain ⟨rFin, e, hT⟩ := hterm c i₀
      obtain ⟨hdesc, hbase⟩ := hinit c i₀
      rw [← hi₀_eq] at hdesc hbase
      obtain ⟨g1, h1, hnc1, hoth1, hctas1, heT, heF⟩ :=
        hT g [] hreach hnc hi₀_stat hi₀_wg hi₀_tc hi₀_cont hdesc hbase
          (noPair64_init (envV c i₀) M₀ (hinitV c i₀) _)
      have hex1 : ∀ i : Fin n, i.val < n - rem' → (g1.cta c).exited i := by
        intro i hi
        by_cases heq : i = i₀
        · subst heq
          cases e
          · exact Or.inr (heF rfl).2.2.2.1
          · exact Or.inl (heT rfl)
        · have hlt : i.val < n - (rem' + 1) := by
            have hne : i.val ≠ i₀.val := fun h => heq (Fin.ext h)
            dsimp [i₀] at hne; omega
          have hth_eq := hoth1 i heq
          simpa [SCTAConfig.exited, hth_eq] using hex i hlt
      have hunt1 : ∀ i : Fin n, n - rem' ≤ i.val → (g1.cta c).threads i = (g₀.cta c).threads i := by
        intro i hi
        have hne : i ≠ i₀ := fun heq => by subst heq; dsimp [i₀] at hi; omega
        rw [hoth1 i hne]
        exact hunt i (by omega)
      obtain ⟨g2, h2, hnc2, hex2, hctas2⟩ :=
        ih (by omega) g1 (hreach.trans h1) hnc1 hex1 hunt1
      refine ⟨g2, h1.trans h2, hnc2, hex2, fun c' hc' => ?_⟩
      rw [hctas2 c' hc', hctas1 c' hc']
  have finish_grid_rem : ∀ (remC : Nat) (hremC : remC ≤ m) (g : SGridConfig 𝕜 m n),
      Relation.ReflTransGen (SGridStep L) g₀ g →
      (∀ c : Fin m, c.val < m - remC → (g.ctas c).phase ≠ .canceled → ∀ i, (g.cta c).exited i) →
      (∀ c : Fin m, m - remC ≤ c.val → g.ctas c = g₀.ctas c) →
      ∃ g_f : SGridConfig 𝕜 m n,
        Relation.ReflTransGen (SGridStep L) g g_f ∧ g_f.Finished := by
    intro remC
    induction remC with
    | zero =>
      intro _ g _ hdone _
      exact ⟨g, .refl, fun c i hnc => hdone c (by omega) hnc i⟩
    | succ remC' ih =>
      intro hremC g hreach hdone huntC
      let c₀ : Fin m := ⟨m - (remC' + 1), by omega⟩
      have hc₀_eq : g.ctas c₀ = g₀.ctas c₀ := huntC c₀ (by dsimp [c₀]; omega)
      have hc₀_nc : (g.ctas c₀).phase ≠ .canceled := by
        rw [hc₀_eq]; intro h; cases h
      have hc₀_th : ∀ i : Fin n, (g.cta c₀).threads i = (g₀.cta c₀).threads i := by
        intro i; simp [SGridConfig.cta, hc₀_eq]
      obtain ⟨g1, h1, hnc1, hex1, hctas1⟩ :=
        finish_cta_rem c₀ n (le_refl n) g hreach hc₀_nc (fun i hi => by omega) (fun i _ => hc₀_th i)
      have hdone1 : ∀ c : Fin m, c.val < m - remC' → (g1.ctas c).phase ≠ .canceled → ∀ i, (g1.cta c).exited i := by
        intro c hc hnc i
        by_cases heq : c = c₀
        · subst heq; exact hex1 i
        · have hlt : c.val < m - (remC' + 1) := by
            have hne : c.val ≠ c₀.val := fun h => heq (Fin.ext h)
            dsimp [c₀] at hne; omega
          have hce := hctas1 c heq
          simpa [SGridConfig.cta, SCTAConfig.exited, hce] using hdone c hlt (by rwa [← hce]) i
      have huntC1 : ∀ c : Fin m, m - remC' ≤ c.val → g1.ctas c = g₀.ctas c := by
        intro c hc
        have hne : c ≠ c₀ := fun heq => by subst heq; dsimp [c₀] at hc; omega
        rw [hctas1 c hne]
        exact huntC c (by omega)
      obtain ⟨g_f, h2, hfin⟩ := ih (by omega) g1 (hreach.trans h1) hdone1 huntC1
      exact ⟨g_f, h1.trans h2, hfin⟩
  exact finish_grid_rem m (le_refl m) g₀ .refl (fun c hc => by omega) (fun _ _ => rfl)

/-! ## 2. Structural Combinators for `TermStmt` -/

theorem TermStmt.skip {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {r : SymRegs} :
    TermStmt L g₀ c i envV M₀ r .skip r false := by
  intro g k _ hnc hrun hwg htc hcont hr hbase hnp
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := k } (g.cta c).sh) := by
    simp [sexec, hcont]
  obtain ⟨hstep, hnc', hth', hoth', hctas', _⟩ := sgrid_thread_step hnc hrun hsex
  refine ⟨_, .single hstep, hnc', hoth', hctas', (fun h => by cases h), fun _ => ?_⟩
  simp [hth', hrun, hwg, htc, hr, hbase, hnp]

theorem TermStmt.seq {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ r₂ : SymRegs} {s₁ s₂ : Stmt} {e₂ : Bool}
    (h1 : TermStmt L g₀ c i envV M₀ r₀ s₁ r₁ false)
    (h2 : TermStmt L g₀ c i envV M₀ r₁ s₂ r₂ e₂) :
    TermStmt L g₀ c i envV M₀ r₀ (.seq s₁ s₂) r₂ e₂ := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := s₁ :: s₂ :: k } (g.cta c).sh) := by
    simp [sexec, hcont]
  obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, _⟩ := sgrid_thread_step hnc hrun hsex
  obtain ⟨g1, h1', hnc1, hoth1, hctas1, _, hf1⟩ :=
    h1 _ (s₂ :: k) (hreach.tail hstep0) hnc0 (by simp [hth0, hrun]) (by simp [hth0, hwg]) (by simp [hth0, htc])
      (by simp [hth0]) (by simp [hth0, hr]) (by simp [hth0, hbase]) (by simp [hth0, hnp])
  obtain ⟨hrun1, hwg1, htc1, hcont1, hr1, hbase1, hnp1⟩ := hf1 rfl
  obtain ⟨g2, h2', hnc2, hoth2, hctas2, heT2, heF2⟩ :=
    h2 g1 k ((hreach.tail hstep0).trans h1') hnc1 hrun1 hwg1 htc1 hcont1 hr1 hbase1 hnp1
  refine ⟨g2, (Relation.ReflTransGen.single hstep0).trans (h1'.trans h2'), hnc2, ?_, ?_, heT2, heF2⟩
  · intro i' hi'; rw [hoth2 i' hi', hoth1 i' hi', hoth0 i' hi']
  · intro c' hc'; rw [hctas2 c' hc', hctas1 c' hc', hctas0 c' hc']

private theorem guard_holds_of_evalVal_one {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {g : Guard} {rf : RegFile 𝕜}
    (hr : r.DescribesVal envV M₀ rf)
    (h1 : (r.guard g).evalVal envV M₀ = some (.int 1)) :
    g.holds rf = true := by
  have hg := readsVal_guard hr g
  have hres := hg (.int 1) h1
  simpa using hres

private theorem guard_holds_of_evalVal_zero {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {g : Guard} {rf : RegFile 𝕜}
    (hr : r.DescribesVal envV M₀ rf)
    (h0 : (r.guard g).evalVal envV M₀ = some (.int 0)) :
    g.holds rf = false := by
  have hg := readsVal_guard hr g
  have hres := hg (.int 0) h0
  simpa using hres

theorem TermStmt.ite_true {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ : SymRegs} {gd : Guard} {s₁ s₂ : Stmt} {e : Bool}
    (htrue : (r₀.guard gd).evalVal envV M₀ = some (.int 1))
    (h1 : TermStmt L g₀ c i envV M₀ r₀ s₁ r₁ e) :
    TermStmt L g₀ c i envV M₀ r₀ (.ite gd s₁ s₂) r₁ e := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hholds := guard_holds_of_evalVal_one hr htrue
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := s₁ :: k } (g.cta c).sh) := by
    simp [sexec, hcont, hholds]
  obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, _⟩ := sgrid_thread_step hnc hrun hsex
  obtain ⟨g1, h1', hnc1, hoth1, hctas1, heT, heF⟩ :=
    h1 _ k (hreach.tail hstep0) hnc0 (by simp [hth0, hrun]) (by simp [hth0, hwg]) (by simp [hth0, htc])
      (by simp [hth0]) (by simp [hth0, hr]) (by simp [hth0, hbase]) (by simp [hth0, hnp])
  refine ⟨g1, (Relation.ReflTransGen.single hstep0).trans h1', hnc1, ?_, ?_, heT, heF⟩
  · intro i' hi'; rw [hoth1 i' hi', hoth0 i' hi']
  · intro c' hc'; rw [hctas1 c' hc', hctas0 c' hc']

theorem TermStmt.ite_false {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ : SymRegs} {gd : Guard} {s₁ s₂ : Stmt} {e : Bool}
    (hfalse : (r₀.guard gd).evalVal envV M₀ = some (.int 0))
    (h2 : TermStmt L g₀ c i envV M₀ r₀ s₂ r₁ e) :
    TermStmt L g₀ c i envV M₀ r₀ (.ite gd s₁ s₂) r₁ e := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hholds := guard_holds_of_evalVal_zero hr hfalse
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := s₂ :: k } (g.cta c).sh) := by
    simp [sexec, hcont, hholds]
  obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, _⟩ := sgrid_thread_step hnc hrun hsex
  obtain ⟨g1, h1', hnc1, hoth1, hctas1, heT, heF⟩ :=
    h2 _ k (hreach.tail hstep0) hnc0 (by simp [hth0, hrun]) (by simp [hth0, hwg]) (by simp [hth0, htc])
      (by simp [hth0]) (by simp [hth0, hr]) (by simp [hth0, hbase]) (by simp [hth0, hnp])
  refine ⟨g1, (Relation.ReflTransGen.single hstep0).trans h1', hnc1, ?_, ?_, heT, heF⟩
  · intro i' hi'; rw [hoth1 i' hi', hoth0 i' hi']
  · intro c' hc'; rw [hctas1 c' hc', hctas0 c' hc']

theorem TermStmt.doWhile_base {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ : SymRegs} {b : Stmt} {gd : Guard}
    (hfalse : (r₁.guard gd).evalVal envV M₀ = some (.int 0))
    (hb : TermStmt L g₀ c i envV M₀ r₀ b r₁ false) :
    TermStmt L g₀ c i envV M₀ r₀ (.doWhile b gd) r₁ false := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hsex0 : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := b :: .ite gd (.doWhile b gd) .skip :: k } (g.cta c).sh) := by
    simp [sexec, hcont]
  obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, _⟩ := sgrid_thread_step hnc hrun hsex0
  obtain ⟨g1, h1', hnc1, hoth1, hctas1, _, hf1⟩ :=
    hb _ (.ite gd (.doWhile b gd) .skip :: k) (hreach.tail hstep0) hnc0
      (by simp [hth0, hrun]) (by simp [hth0, hwg]) (by simp [hth0, htc])
      (by simp [hth0]) (by simp [hth0, hr]) (by simp [hth0, hbase]) (by simp [hth0, hnp])
  obtain ⟨hrun1, hwg1, htc1, hcont1, hr1, hbase1, hnp1⟩ := hf1 rfl
  have hite := TermStmt.ite_false (L := L) (g₀ := g₀) (c := c) (i := i)
    (s₁ := .doWhile b gd) hfalse (TermStmt.skip (L := L) (g₀ := g₀) (c := c) (i := i) (r := r₁))
  obtain ⟨g2, h2', hnc2, hoth2, hctas2, heT2, heF2⟩ :=
    hite g1 k ((hreach.tail hstep0).trans h1') hnc1 hrun1 hwg1 htc1 hcont1 hr1 hbase1 hnp1
  refine ⟨g2, (Relation.ReflTransGen.single hstep0).trans (h1'.trans h2'), hnc2, ?_, ?_, heT2, heF2⟩
  · intro i' hi'; rw [hoth2 i' hi', hoth1 i' hi', hoth0 i' hi']
  · intro c' hc'; rw [hctas2 c' hc', hctas1 c' hc', hctas0 c' hc']

theorem TermStmt.doWhile_step {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ r₂ : SymRegs} {b : Stmt} {gd : Guard} {e : Bool}
    (htrue : (r₁.guard gd).evalVal envV M₀ = some (.int 1))
    (hb : TermStmt L g₀ c i envV M₀ r₀ b r₁ false)
    (hrest : TermStmt L g₀ c i envV M₀ r₁ (.doWhile b gd) r₂ e) :
    TermStmt L g₀ c i envV M₀ r₀ (.doWhile b gd) r₂ e := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hsex0 : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { (g.cta c).threads i with cont := b :: .ite gd (.doWhile b gd) .skip :: k } (g.cta c).sh) := by
    simp [sexec, hcont]
  obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, _⟩ := sgrid_thread_step hnc hrun hsex0
  obtain ⟨g1, h1', hnc1, hoth1, hctas1, _, hf1⟩ :=
    hb _ (.ite gd (.doWhile b gd) .skip :: k) (hreach.tail hstep0) hnc0
      (by simp [hth0, hrun]) (by simp [hth0, hwg]) (by simp [hth0, htc])
      (by simp [hth0]) (by simp [hth0, hr]) (by simp [hth0, hbase]) (by simp [hth0, hnp])
  obtain ⟨hrun1, hwg1, htc1, hcont1, hr1, hbase1, hnp1⟩ := hf1 rfl
  have hite := TermStmt.ite_true (L := L) (g₀ := g₀) (c := c) (i := i) (s₂ := .skip) htrue hrest
  obtain ⟨g2, h2', hnc2, hoth2, hctas2, heT2, heF2⟩ :=
    hite g1 k ((hreach.tail hstep0).trans h1') hnc1 hrun1 hwg1 htc1 hcont1 hr1 hbase1 hnp1
  refine ⟨g2, (Relation.ReflTransGen.single hstep0).trans (h1'.trans h2'), hnc2, ?_, ?_, heT2, heF2⟩
  · intro i' hi'; rw [hoth2 i' hi', hoth1 i' hi', hoth0 i' hi']
  · intro c' hc'; rw [hctas2 c' hc', hctas1 c' hc', hctas0 c' hc']

theorem TermStmt.weaken {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ r₁' : SymRegs} {s : Stmt} {e : Bool}
    (hbase : r₁'.base = r₁.base)
    (hpost : ∀ rf, r₁.DescribesVal envV M₀ rf → r₁'.DescribesVal envV M₀ rf)
    (hnpPost : ∀ rf, NoPair64 envV M₀ r₁ rf → NoPair64 envV M₀ r₁' rf)
    (h : TermStmt L g₀ c i envV M₀ r₀ s r₁ e) :
    TermStmt L g₀ c i envV M₀ r₀ s r₁' e := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase0 hnp0
  obtain ⟨g', h', hnc', hoth', hctas', heT, heF⟩ := h g k hreach hnc hrun hwg htc hcont hr hbase0 hnp0
  refine ⟨g', h', hnc', hoth', hctas', heT, fun hf => ?_⟩
  obtain ⟨hrun', hwg', htc', hcont', hr', hbase', hnp'⟩ := heF hf
  exact ⟨hrun', hwg', htc', hcont', hpost _ hr', by simpa [SymRegs.BaseReadsVal, hbase] using hbase', hnpPost _ hnp'⟩

theorem TermStmt.weakenPre {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₀ r₁ r₂ : SymRegs} {s : Stmt} {e : Bool}
    (hbase : r₁.base = r₀.base)
    (hpre : ∀ rf, r₀.DescribesVal envV M₀ rf → r₁.DescribesVal envV M₀ rf)
    (hnpPre : ∀ rf, NoPair64 envV M₀ r₀ rf → NoPair64 envV M₀ r₁ rf)
    (h : TermStmt L g₀ c i envV M₀ r₁ s r₂ e) :
    TermStmt L g₀ c i envV M₀ r₀ s r₂ e := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase0 hnp0
  exact h g k hreach hnc hrun hwg htc hcont (hpre _ hr)
    (by simpa [SymRegs.BaseReadsVal, hbase] using hbase0) (hnpPre _ hnp0)

theorem TermStmt.instr_ret {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {gi : GInstr}
    (hgd : gi.guard = none) (hret : gi.instr = .ret) :
    TermStmt L g₀ c i envV M₀ r (.instr gi) r true := by
  intro g k _ hnc hrun hwg htc hcont _ _ _
  have hex : exec (L.cta c.val) i.val gi.instr ((g.cta c).threads i).th (g.cta c).sh =
      .next { ((g.cta c).threads i).th with status := .exited } (g.cta c).sh := by
    simp [hret, exec]
  have hge : execG (L.cta c.val) i.val gi ((g.cta c).threads i).th (g.cta c).sh =
      .next { ((g.cta c).threads i).th with status := .exited } (g.cta c).sh := by
    simp only [execG, hgd]
    exact execAccess_of_clean hwg htc hwg hex
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { th := { ((g.cta c).threads i).th with status := .exited }, cont := k } (g.cta c).sh) := by
    simp [sexec, hcont, hret, hge]
  obtain ⟨hstep, hnc', hth', hoth', hctas', _⟩ := sgrid_thread_step hnc hrun hsex
  refine ⟨_, .single hstep, hnc', hoth', hctas', (fun _ => by simp [hth']), (fun h => by cases h)⟩

/-- Lift ANY single non-`bra`, non-`ret` instruction with an `exec = .next` progress witness into `TermStmt`! -/
theorem TermStmt.of_symStmt_instr {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {R_env : Nat → Width → Prop} {r r' : SymRegs} {gi : GInstr}
    (hgd : gi.guard = none)
    (hnbra : ∀ tgt, gi.instr ≠ .bra tgt)
    (hnret : gi.instr ≠ .ret)
    (hstep : ∀ (g : SGridConfig 𝕜 m n),
      Relation.ReflTransGen (SGridStep L) g₀ g →
      r.DescribesVal envV M₀ ((g.cta c).threads i).th.regs →
      r.BaseReadsVal envV M₀ ((g.cta c).threads i).th →
      NoPair64 envV M₀ r ((g.cta c).threads i).th.regs →
      ((g.cta c).threads i).th.status = .running →
      ((g.cta c).threads i).th.wg = {} →
      ((g.cta c).threads i).th.tc = {} →
      ∃ th' sh', exec (L.cta c.val) i.val gi.instr ((g.cta c).threads i).th (g.cta c).sh = .next th' sh' ∧
        th'.status = .running ∧
        th'.wg = {} ∧
        th'.tc = {} ∧
        r'.DescribesVal envV M₀ th'.regs ∧
        r'.BaseReadsVal envV M₀ th' ∧
        NoPair64 envV M₀ r' th'.regs) :
    TermStmt L g₀ c i envV M₀ r (.instr gi) r' false := by
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  obtain ⟨th', sh', hexec, hstat', hwg', htc', hr', hbase', hnp'⟩ := hstep g hreach hr hbase hnp hrun hwg htc
  have hge : execG (L.cta c.val) i.val gi ((g.cta c).threads i).th (g.cta c).sh = .next th' sh' := by
    simp only [execG, hgd]
    exact execAccess_of_clean hwg htc hwg' hexec
  have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh =
      some (.next { th := th', cont := k } sh') := by
    unfold sexec
    rw [hcont]
    cases hgi : gi.instr with
    | bra tgt => exact absurd hgi (hnbra tgt)
    | _ => simp [← hgi, hge]
  obtain ⟨hstep', hnc', hth', hoth', hctas', _⟩ := sgrid_thread_step hnc hrun hsex
  refine ⟨_, .single hstep', hnc', hoth', hctas', (fun h => by cases h), fun _ => ?_⟩
  simp [hth', hstat', hwg', htc', hr', hbase', hnp']

/-! ## 3. Single-Instruction `exec` Progress Lemmas -/

private theorem opnd_bits_of_readsVal_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {w : Width} {a : Operand (.bits w)} {x : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (ha : r.opnd a = .const x) :
    (th.eval a).bits? w = some x := by
  have hrv := hr.opnd hbase a
  rw [ha] at hrv
  obtain ⟨hag, _⟩ := hrv.direct (.int x) rfl
  exact hag.bits_eq.symm

private theorem opnd_bits_of_evalVal_int {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {w : Width} {a : Operand (.bits w)} {x : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (ha : (r.opnd a).evalVal envV M₀ = some (.int x)) :
    (th.eval a).bits? w = some x := by
  obtain ⟨hag, _⟩ := (hr.opnd hbase a).direct (.int x) ha
  exact hag.bits_eq.symm

private theorem baseReadsVal_next_set {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r r' : SymRegs} {th : Thread 𝕜} {τ : Ty} {d : Reg τ} {v : τ.Holds 𝕜}
    (hb : r'.base = r.base) (hbase : r.BaseReadsVal envV M₀ th) :
    r'.BaseReadsVal envV M₀ (th.set d v).next := by
  simpa [SymRegs.BaseReadsVal, hb, Thread.next, Thread.set] using hbase

private theorem symStmt_instr_pure_describesVal {L : Launch 𝕜} {tid : Nat}
    {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r₀ r₁ : SymRegs} {gi : GInstr} {th th' : Thread 𝕜} {sh sh' : CTAShared 𝕜}
    (hsym : SymStmt L tid envV M₀ R_env r₀ (.instr gi) r₁ [] false)
    (hnot_st : ∀ sp t w a v, gi.instr ≠ .st sp t w a v)
    (hnot_stv : ∀ sp t w a vs, gi.instr ≠ .stv sp t w a vs)
    (hr : r₀.DescribesVal envV M₀ th.regs)
    (hbase : r₀.BaseReadsVal envV M₀ th)
    (hrun : th.status = .running)
    (hreads : ∀ a_r w_r, R_env a_r w_r → sh.global.load a_r w_r = M₀.load a_r w_r)
    (hge : execG L tid gi th sh = .next th' sh') :
    r₁.DescribesVal envV M₀ th'.regs := by
  generalize hs_eq : Stmt.instr gi = s_i at hsym
  generalize hw_eq : ([] : List SymGlobalWrite) = ws_i at hsym
  generalize he_eq : false = e_i at hsym
  induction hsym with
  | instr_pure _ _ _ hst_step =>
    cases hs_eq
    exact (hst_step _ _ _ _ hr hbase hrun hreads hge).1
  | instr_st _ _ _ _ _ => cases hw_eq
  | instr_stv _ _ _ _ _ =>
    cases hs_eq; rename_i hgi' _; exact absurd hgi' (hnot_stv _ _ _ _ _)
  | instr_ret _ => cases he_eq
  | weaken _ hpost _ ih =>
    exact hpost _ (ih hr hbase hs_eq hw_eq he_eq)
  | _ => cases hs_eq

private theorem addrIn_global_of_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {a : Address B64} {addr : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs)
    (hnp : NoPair64 envV M₀ r th.regs)
    (ha_shape : (a matches .reg _ _) ∨ (a matches .imm _))
    (haddr : r.addr a = .const addr)
    (h0 : 0 ≤ addr) (hlt : addr < 2 ^ 64) :
    th.addrIn? .global a = some addr.toNat := by
  have bits_int : ∀ (x : Reg B64) (v : ℤ),
      (r.get B64 x.idx).evalVal envV M₀ = some (.int v) →
      Val.Agree .w64 (.int v) (th.regs.get x) →
      ∃ z : ℤ, th.int? (.reg x) = some z ∧ z % 2 ^ 64 = v % 2 ^ 64 := by
    intro x v hev hag
    cases hrx : th.regs.get x with
    | int z =>
      rw [hrx] at hag
      refine ⟨z, by simp [Thread.int?, Thread.eval, hrx], ?_⟩
      have hb := hag.bits_eq
      simp only [Val.bits?, Option.some.injEq] at hb
      rw [hb]
    | num fmt _ =>
      rw [hrx] at hag; cases hag
    | pair p q =>
      exact absurd hrx (hnp x v hev p q)
  cases a with
  | reg x off =>
    have hget := hr B64 x.idx
    simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, B64]
    by_cases hoff : off = 0
    · subst hoff
      simp only [SymRegs.addr, beq_self_eq_true, ↓reduceIte] at haddr
      have hev : (r.get B64 x.idx).evalVal envV M₀ = some (.int addr) := by rw [haddr]; rfl
      rw [haddr] at hget
      obtain ⟨hag, _⟩ := hget.direct (.int addr) rfl
      obtain ⟨z, hz, hmod⟩ := bits_int x addr hev hag
      rw [hz]
      simp only [Option.map_some, add_zero, Width.bits, Option.some.injEq]
      rw [hmod, Int.emod_eq_of_lt h0 hlt]
    · simp only [SymRegs.addr, hoff, ↓reduceIte] at haddr
      have hconst : ∃ b : ℤ, r.get B64 x.idx = .const b ∧ (b + off) % 2 ^ 64 = addr := by
        cases hgt : r.get B64 x.idx with
        | const b =>
          rw [hgt] at haddr
          simp only [SymTerm.mk2, Fn2.eval, IBin.eval, ITy.read, Width.bits, Option.map_some,
            SymTerm.const.injEq] at haddr
          exact ⟨b, rfl, haddr⟩
        | unknown =>
          rw [hgt] at haddr
          rw [← pureMk2_eq] at haddr
          cases off with
          | ofNat n =>
            cases n with
            | zero => exact absurd rfl hoff
            | succ _ => simp only [pureMk2, isUnknownTerm] at haddr; split_ifs at haddr <;> cases haddr
          | negSucc _ => simp only [pureMk2, isUnknownTerm] at haddr; split_ifs at haddr <;> cases haddr
        | var _ | app1 _ _ | app2 _ _ _ | app3 _ _ _ _ =>
          rw [hgt] at haddr
          rw [← pureMk2_eq] at haddr
          cases off with
          | ofNat n =>
            cases n with
            | zero => exact absurd rfl hoff
            | succ _ => simp only [pureMk2, isUnknownTerm] at haddr; split_ifs at haddr <;> cases haddr
          | negSucc _ => simp only [pureMk2, isUnknownTerm] at haddr; split_ifs at haddr <;> cases haddr
      obtain ⟨b, hb_eq, hmod_b⟩ := hconst
      have hev : (r.get B64 x.idx).evalVal envV M₀ = some (.int b) := by rw [hb_eq]; rfl
      rw [hb_eq] at hget
      obtain ⟨hag, _⟩ := hget.direct (.int b) rfl
      obtain ⟨z, hz, hz_mod⟩ := bits_int x b hev hag
      rw [hz]
      simp only [Option.map_some, Width.bits, Option.some.injEq]
      have hsum : (z + off) % 2 ^ 64 = addr := by
        rw [← hmod_b]; omega
      rw [hsum]
  | imm z =>
    simp only [SymRegs.addr, Width.bits, SymTerm.const.injEq] at haddr
    simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Width.bits, haddr]
  | wide _ _ => simp at ha_shape
  | shared _ => simp at ha_shape

private theorem noPair64_preserved_of_setInt {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r r' : SymRegs} {th : Thread 𝕜} {w : Width} {d : Reg (.bits w)} {z : ℤ}
    (hnp : NoPair64 envV M₀ r th.regs)
    (hother : ∀ (x : Reg B64), (Ty.bits w = B64 → x.idx ≠ d.idx) →
      ∀ v, (r'.get B64 x.idx).evalVal envV M₀ = some (.int v) →
      ∃ v', (r.get B64 x.idx).evalVal envV M₀ = some (.int v')) :
    NoPair64 envV M₀ r' (th.setInt d z).next.regs :=
  noPair64_of_set_bits hnp (fun x h => hother x (fun h' => by cases h'; exact h rfl)) (fun _ _ _ h => by cases h)

theorem exec_next_ibin_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {op : IBin} {t : ITy} {d : Reg (.bits t.width)} {a b : Operand (.bits t.width)} {x y z : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hnp : NoPair64 envV M₀ r th.regs)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y)
    (hev : Fn2.eval (.ibin op t) x y = some z) :
    ∃ th', exec L tid (.ibin op t d a b) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧
      (∃ v : Val 𝕜, th'.regs = th.regs.set d v ∧ (t.width = .w64 → ∀ p q, v ≠ .pair p q)) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbb := opnd_bits_of_readsVal_const hr hbase hb
  have hop : (op.eval t (t.read x) (t.read y)).isSome := by
    simp only [Fn2.eval, Option.map_eq_some_iff] at hev
    obtain ⟨r0, hr0, _⟩ := hev
    simp [hr0]
  obtain ⟨r0, hr0⟩ := Option.isSome_iff_exists.mp hop
  rcases t with ⟨tb, tw⟩
  cases tw with
  | w64 =>
    have ha64 : (r.opnd a).evalVal envV M₀ = some (.int x) := by rw [ha]; rfl
    have hb64 : (r.opnd b).evalVal envV M₀ = some (.int y) := by rw [hb]; rfl
    obtain ⟨xa, hxa⟩ := opnd_b64_isInt a hr hbase hnp ha64
    obtain ⟨yb, hyb⟩ := opnd_b64_isInt b hr hbase hnp hb64
    have hba' : (th.eval a).bits? .w64 = some x := hba
    have hbb' : (th.eval b).bits? .w64 = some y := hbb
    have hxa_x : xa = x := by rw [hxa] at hba'; simpa [Val.bits?] using hba'
    have hyb_y : yb = y := by rw [hyb] at hbb'; simpa [Val.bits?] using hbb'
    subst hxa_x; subst hyb_y
    simp only [exec, withIntOr, hxa, hyb, Val.bits?, hr0, withSome]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg],
      by simp [Thread.next, Thread.setInt, Thread.set, htc],
      ⟨.int (r0 % 2 ^ Width.w64.bits), rfl, fun _ _ _ h => by cases h⟩⟩
  | w8 | w16 | w32 | w128 =>
    simp only [exec]
    split
    · rename_i v _
      exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
        by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
        ⟨v, rfl, fun h => by cases h⟩⟩
    · simp only [withIntOr, hba, hbb, hr0, withSome]
      exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
        by simp [Thread.next, Thread.setInt, Thread.set, hwg],
        by simp [Thread.next, Thread.setInt, Thread.set, htc],
        ⟨.int (r0 % 2 ^ _), rfl, fun h => by cases h⟩⟩

theorem exec_next_shr_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {d : Reg (.bits t.width)} {a : Operand (.bits t.width)} {n : Operand B32} {x k : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hn : r.opnd n = .const k) :
    ∃ th', exec L tid (.shr t d a n) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ (∃ z : ℤ, th'.regs = th.regs.set d (.int z)) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbn := opnd_bits_of_readsVal_const hr hbase hn
  simp only [exec, withIntOr, withInt, hba, hbn]
  exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
    by simp [Thread.next, Thread.setInt, Thread.set, hwg],
    by simp [Thread.next, Thread.setInt, Thread.set, htc], ⟨_, rfl⟩⟩

theorem exec_next_shl_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {d : Reg (.bits t.width)} {a : Operand (.bits t.width)} {n : Operand B32} {x k : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hnp : NoPair64 envV M₀ r th.regs)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hn : r.opnd n = .const k) :
    ∃ th', exec L tid (.shl t d a n) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧
      (∃ v : Val 𝕜, th'.regs = th.regs.set d v ∧ (t.width = .w64 → ∀ p q, v ≠ .pair p q)) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbn := opnd_bits_of_readsVal_const hr hbase hn
  rcases t with ⟨tb, tw⟩
  cases tw with
  | w64 =>
    have ha64 : (r.opnd a).evalVal envV M₀ = some (.int x) := by rw [ha]; rfl
    obtain ⟨xa, hxa⟩ := opnd_b64_isInt a hr hbase hnp ha64
    have hba' : (th.eval a).bits? .w64 = some x := hba
    have hxa_x : xa = x := by rw [hxa] at hba'; simpa [Val.bits?] using hba'
    subst hxa_x
    have hls : ∀ s, laneShift true .w64 (Val.int (𝕜 := 𝕜) xa) s = none := fun _ => rfl
    simp only [exec, withInt, hbn, hxa, hls, withIntOr, Val.bits?]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg],
      by simp [Thread.next, Thread.setInt, Thread.set, htc],
      ⟨_, rfl, fun _ _ _ h => by cases h⟩⟩
  | w8 | w16 | w32 | w128 =>
    simp only [exec, withInt, hbn]
    split
    · split_ifs
      · exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
          ⟨_, rfl, fun h => by cases h⟩⟩
      · simp only [withIntOr, hba]
        exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
          by simp [Thread.next, Thread.setInt, Thread.set, hwg],
          by simp [Thread.next, Thread.setInt, Thread.set, htc],
          ⟨_, rfl, fun h => by cases h⟩⟩
    · simp only [withIntOr, hba]
      exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
        by simp [Thread.next, Thread.setInt, Thread.set, hwg],
        by simp [Thread.next, Thread.setInt, Thread.set, htc],
        ⟨_, rfl, fun h => by cases h⟩⟩

theorem exec_next_mulWide_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {d : Reg (.bits t.width.dbl)} {a b : Operand (.bits t.width)} {x y : ℤ}
    (htw : t.width ≠ .w64)
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y) :
    ∃ th', exec L tid (.mulWide t d a b) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ (∃ z : ℤ, th'.regs = th.regs.set d (.int z)) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbb := opnd_bits_of_readsVal_const hr hbase hb
  simp only [exec, htw, ↓reduceIte, withInt, hba, hbb]
  exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
    by simp [Thread.next, Thread.setInt, Thread.set, hwg],
    by simp [Thread.next, Thread.setInt, Thread.set, htc], ⟨_, rfl⟩⟩

theorem exec_next_madWide_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {d : Reg (.bits t.width.dbl)} {a b : Operand (.bits t.width)} {c : Operand (.bits t.width.dbl)}
    {x y w : ℤ}
    (htw : t.width ≠ .w64)
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y) (hc : r.opnd c = .const w) :
    ∃ th', exec L tid (.madWide t d a b c) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ (∃ z : ℤ, th'.regs = th.regs.set d (.int z)) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbb := opnd_bits_of_readsVal_const hr hbase hb
  have hbc := opnd_bits_of_readsVal_const hr hbase hc
  simp only [exec, htw, ↓reduceIte, withInt, hba, hbb, hbc]
  exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
    by simp [Thread.next, Thread.setInt, Thread.set, hwg],
    by simp [Thread.next, Thread.setInt, Thread.set, htc], ⟨_, rfl⟩⟩

theorem exec_next_setp_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {cmp : Cmp} {t : ITy} {d : Reg .pred} {a b : Operand (.bits t.width)} {x y : ℤ}
    (htb : t.basic ≠ .f)
    (hr : r.DescribesVal envV M₀ th.regs) (hbase : r.BaseReadsVal envV M₀ th)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y) :
    ∃ th', exec L tid (.setp cmp t d a b) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ (∃ b0 : Bool, th'.regs = th.regs.set d b0) := by
  have hba := opnd_bits_of_readsVal_const hr hbase ha
  have hbb := opnd_bits_of_readsVal_const hr hbase hb
  simp only [exec, htb, ↓reduceIte, withIntOr, hba, hbb]
  exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
    by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc], ⟨_, rfl⟩⟩

theorem exec_next_ld_global_w32 {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {d : Reg B32} {a : Address B64} {addr : ℤ} {v : Val 𝕜}
    (htw : t.width = .w32)
    (hr : r.DescribesVal envV M₀ th.regs)
    (hnp : NoPair64 envV M₀ r th.regs)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha_shape : (a matches .reg _ _) ∨ (a matches .imm _))
    (haddr : r.addr a = .const addr)
    (h0 : 0 ≤ addr) (hlt : addr < 2 ^ 64)
    (halign : addr.toNat % 4 = 0)
    (hld : sh.global.load addr.toNat .w32 = some v) :
    ∃ th', exec L tid (.ld .global t .w32 d a) th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ th'.regs = th.regs.set d v := by
  have hain := addrIn_global_of_const hr hnp ha_shape haddr h0 hlt
  have halign' : addr.toNat % t.width.bytes = 0 := by rw [htw]; exact halign
  have hld' : sh.global.load addr.toNat t.width = some v := by rw [htw]; exact hld
  have hwiden : t.widen .w32 v = some v := by simp [ITy.widen, htw]
  refine ⟨(th.set d v).next, ?_, by simp [Thread.next, Thread.set, hrun],
    by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc], rfl⟩
  simp [exec, hain, Launch.placeOf, Launch.spaceAt, Launch.read, withSome, halign', hld', hwiden]

theorem exec_next_st_global_w32 {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    {t : ITy} {a : Address B64} {v : Operand B32} {addr : ℤ}
    (htw : t.width = .w32)
    (hr : r.DescribesVal envV M₀ th.regs)
    (hnp : NoPair64 envV M₀ r th.regs)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (ha_shape : (a matches .reg _ _) ∨ (a matches .imm _))
    (haddr : r.addr a = .const addr)
    (h0 : 0 ≤ addr) (hlt : addr < 2 ^ 64)
    (halign : addr.toNat % 4 = 0) :
    ∃ th' sh', exec L tid (.st .global t .w32 a v) th sh = .next th' sh' ∧
      th'.status = .running ∧ th'.wg = {} ∧ th'.tc = {} ∧ th'.regs = th.regs := by
  have hain := addrIn_global_of_const hr hnp ha_shape haddr h0 hlt
  have halign' : addr.toNat % t.width.bytes = 0 := by rw [htw]; exact halign
  have hchop : Val.chop .w32 t.width (th.eval v) = some (th.eval v) := by rw [htw]; exact Val.chop_self _ _
  refine ⟨th.next, { sh with global := sh.global.store addr.toNat t.width (th.eval v) }, ?_,
    by simp [Thread.next, hrun], by simp [Thread.next, hwg], by simp [Thread.next, htc], rfl⟩
  simp [exec, hain, Launch.placeOf, Launch.spaceAt, CTAShared.write, withSome, halign', hchop]

/-! ## 4. Operational Termination of `pureExecBlock` & FA4 `CuBlocksToBatchKernel` -/

/-- Check that a straight-line block uses no `div`/`rem` and no `.f` `setp`, and that every
instruction's operands evaluate to defined integers under `env` (automatically satisfied by all
compiled PTX blocks with no dead-register reads). -/
def blockStepTotal (env : Var → Option ℤ) (st : BlockState) : Stmt → Prop
  | .skip => True
  | .seq s₁ s₂ =>
    blockStepTotal env st s₁ ∧
    ∀ st₁, pureExecBlock st s₁ = some st₁ → blockStepTotal env st₁ s₂
  | .instr { guard := none, instr := ins, .. } =>
    match ins with
    | .ibin op t _ a b => ((SymTerm.app2 (.ibin op t) (st.regs.opnd a) (st.regs.opnd b)).eval env).isSome
    | .shr t _ a n => ((st.regs.opnd a).eval env).isSome ∧ ((st.regs.opnd n).eval env).isSome
    | .shl t _ a n => ((st.regs.opnd a).eval env).isSome ∧ ((st.regs.opnd n).eval env).isSome
    | .mulWide t _ a b => ((st.regs.opnd a).eval env).isSome ∧ ((st.regs.opnd b).eval env).isSome
    | .madWide t _ a b c =>
      ((st.regs.opnd a).eval env).isSome ∧ ((st.regs.opnd b).eval env).isSome ∧ ((st.regs.opnd c).eval env).isSome
    | .setp _ t _ a b =>
      t.basic ≠ .f ∧ ((st.regs.opnd a).eval env).isSome ∧ ((st.regs.opnd b).eval env).isSome
    | .pbin .. | .pnot .. | .selp .. | .mov .. | .noEffect .. | .ld .. | .st .. => True
    | _ => False
  | _ => False

/-- Kernel-reducible syntactic checker ensuring EVERY instruction in a `pureExecBlock` block
only reads already-bound live registers and uses total ops (no `div`/`rem`, no `.f` `setp`). -/
def pureExecBlockTotal (st : BlockState) : Stmt → Option BlockState
  | .skip => some st
  | .seq s₁ s₂ => (pureExecBlockTotal st s₁).bind (pureExecBlockTotal · s₂)
  | .instr { guard := none, instr := ins, .. } =>
    let opndBound {τ : Ty} (o : Operand τ) : Bool :=
      match st.regs.opnd o with
      | .var (.initReg _ _) | .unknown => false
      | _ => true
    match ins with
    | .ibin op t d a b =>
      if (t.width == .w32 || t.width == .w64) && op != .div && op != .rem &&
         opndBound a && opndBound b then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.ibin op t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .shr t d a n =>
      if (t.width == .w32 || t.width == .w64) && opndBound a && opndBound n then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.shr t) (st.regs.opnd a) (st.regs.opnd n)) }
      else none
    | .shl t d a n =>
      if (t.width == .w32 || t.width == .w64) && opndBound a && opndBound n then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.shl t) (st.regs.opnd a) (st.regs.opnd n)) }
      else none
    | .mulWide t d a b =>
      if t.width == .w32 && opndBound a && opndBound b then
        some { st with regs := st.regs.set (.bits t.width.dbl) d.idx (.app2 (.mulWide t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .madWide t d a b c =>
      if t.width == .w32 && opndBound a && opndBound b && opndBound c then
        some { st with regs := st.regs.set (.bits t.width.dbl) d.idx (.app3 (.madWide t) (st.regs.opnd a) (st.regs.opnd b) (st.regs.opnd c)) }
      else none
    | .setp cmp t d a b =>
      if (t.width == .w32 || t.width == .w64) && t.basic != .f && opndBound a && opndBound b then
        some { st with regs := st.regs.set .pred d.idx (.app2 (.setp cmp t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .pbin op d a b =>
      if opndBound a && opndBound b then
        some { st with regs := st.regs.set .pred d.idx (.app2 (.pbin op) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .pnot d a =>
      if opndBound a then
        some { st with regs := st.regs.set .pred d.idx (.app1 .pnot (st.regs.opnd a)) }
      else none
    | .selp t d a b c =>
      if (t.width == .w32 || t.width == .w64) && opndBound a && opndBound b && opndBound c then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app3 .selp (st.regs.opnd c) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .mov (.bits w) d s =>
      if (w == .w32 || w == .w64) && opndBound s then
        some { st with regs := st.regs.set (.bits w) d.idx (st.regs.opnd s) }
      else none
    | .mov .pred d s =>
      if opndBound s then
        some { st with regs := st.regs.set .pred d.idx (st.regs.opnd s) }
      else none
    | .ld .global t .w32 d a =>
      if t.width == .w32 && st.ldAddr.isNone && st.st.isNone then
        match a with
        | .reg _ _ | .imm _ =>
          some { st with regs := st.regs.set B32 d.idx vCuVal, ldAddr := some (st.regs.addr a) }
        | _ => none
      else none
    | .st .global t .w32 a v =>
      if t.width == .w32 && st.st.isNone then
        match a with
        | .reg _ _ | .imm _ =>
          some { st with st := some (st.regs.addr a, st.regs.opnd v) }
        | _ => none
      else none
    | .noEffect _ => some st
    | _ => none
  | _ => none

/-- Helper: every term built solely from defined `env` vars and total ops evaluates to `some _`. -/
def termTotal (env : Var → Option ℤ) : SymTerm → Prop
  | .const _ => True
  | .var v => (env v).isSome
  | .unknown => False
  | .app1 .pnot a => termTotal env a
  | .app1 _ _ => False
  | .app2 (.ibin op _) a b => op ≠ .div ∧ op ≠ .rem ∧ termTotal env a ∧ termTotal env b
  | .app2 (.shr _) a b | .app2 (.shl _) a b | .app2 (.pbin _) a b => termTotal env a ∧ termTotal env b
  | .app2 (.mulWide t) a b => t.width ≠ .w64 ∧ termTotal env a ∧ termTotal env b
  | .app2 (.setp _ t) a b => t.basic ≠ .f ∧ termTotal env a ∧ termTotal env b
  | .app2 _ _ _ => False
  | .app3 (.madWide t) a b c => t.width ≠ .w64 ∧ termTotal env a ∧ termTotal env b ∧ termTotal env c
  | .app3 .selp c a b => termTotal env c ∧ termTotal env a ∧ termTotal env b
  | .app3 _ _ _ _ => False

theorem eval_isSome_of_termTotal {env : Var → Option ℤ} :
    ∀ {t : SymTerm}, termTotal env t → (t.eval env).isSome
  | .const _, _ => rfl
  | .var _, h => h
  | .unknown, h => False.elim h
  | .app1 f a, h => by
    cases f with
    | pnot =>
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal (t := a) h)
      simp only [SymTerm.eval, hx, Option.bind_eq_bind, Option.bind_some, Fn1.evalIn, Fn1.eval, Option.isSome_some]
    | _ => exact False.elim h
  | .app2 f a b, h => by
    cases f with
    | ibin op t =>
      obtain ⟨hnd, hnr, ha, hb⟩ := h
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal ha)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hb)
      have hop : (op.eval t (t.read x) (t.read y)).isSome := by
        cases op <;> simp [IBin.eval] at hnd hnr ⊢
      obtain ⟨r, hr⟩ := Option.isSome_iff_exists.mp hop
      simp [SymTerm.eval, hx, hy, Fn2.eval, hr]
    | shr t =>
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.1)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.2)
      simp [SymTerm.eval, hx, hy, Fn2.eval]
    | shl t =>
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.1)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.2)
      simp [SymTerm.eval, hx, hy, Fn2.eval]
    | pbin op =>
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.1)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal h.2)
      cases op <;> simp [SymTerm.eval, hx, hy, Fn2.eval]
    | mulWide t =>
      obtain ⟨hw, ha, hb⟩ := h
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal ha)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hb)
      simp [SymTerm.eval, hx, hy, Fn2.eval, hw]
    | setp cmp t =>
      obtain ⟨hb, ha, hbt⟩ := h
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal ha)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hbt)
      simp [SymTerm.eval, hx, hy, Fn2.eval]
    | _ => exact False.elim h
  | .app3 f a b c, h => by
    cases f with
    | madWide t =>
      obtain ⟨hw, ha, hb, hc⟩ := h
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal ha)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hb)
      obtain ⟨z, hz⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hc)
      simp [SymTerm.eval, hx, hy, hz, Fn3.eval, hw]
    | selp =>
      obtain ⟨hc, ha, hb⟩ := h
      obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hc)
      obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal ha)
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hb)
      by_cases hp1 : p = 1 <;> simp [SymTerm.eval, hp, hp1, hx, hy]
    | _ => exact False.elim h

/-- **Soundness of `pureExecBlockTotal`**: every block accepted by `pureExecBlockTotal`
(starting from a `PureRegs` whose entries are `termTotal env`) terminates operationally via
`TermStmt` AND matches `pureExecBlock` identically! -/
theorem pureExecBlockTotal_eq {st₀ st₁ : BlockState} {s : Stmt}
    (h : pureExecBlockTotal st₀ s = some st₁) : pureExecBlock st₀ s = some st₁ := by
  induction s generalizing st₀ st₁ with
  | skip => simpa [pureExecBlockTotal, pureExecBlock] using h
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlockTotal, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    simp [pureExecBlock, ih₁ h1, ih₂ h2]
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlockTotal] at h
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlockTotal] at h
    | none =>
      cases ins with
      | ibin op t d a b | shr t d a b | shl t d a b | mulWide t d a b | madWide t d a b _ | setp _ t d a b =>
        simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
        split_ifs at h with hcond
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne] at hcond
        split_ifs <;> simp_all
      | pbin _ _ _ _ | pnot _ _ =>
        simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
        split_ifs at h; exact h
      | selp _ _ _ _ _ =>
        simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
        split_ifs at h with hcond
        simp only [Bool.and_eq_true] at hcond
        simp only [hcond.1.1.1, ↓reduceIte]; exact h
      | mov τ d s =>
        cases τ with
        | bits w =>
          simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
          split_ifs at h with hcond
          simp only [Bool.and_eq_true] at hcond
          simp only [hcond.1, ↓reduceIte]; exact h
        | pred =>
          simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
          split_ifs at h; exact h
      | ld sp t w d a =>
        cases sp <;> try (simp [pureExecBlockTotal] at h; done)
        cases w <;> try (simp [pureExecBlockTotal] at h; done)
        simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
        split_ifs at h with hcond
        · simp only [hcond, ↓reduceIte]; exact h
      | st sp t w a v =>
        cases sp <;> try (simp [pureExecBlockTotal] at h; done)
        cases w <;> try (simp [pureExecBlockTotal] at h; done)
        simp only [pureExecBlockTotal, pureExecBlock] at h ⊢
        split_ifs at h with hcond
        · simp only [hcond, ↓reduceIte]; exact h
      | noEffect _ => simpa [pureExecBlockTotal, pureExecBlock] using h
      | _ => simp [pureExecBlockTotal] at h

/-- Check that every entry of `pr` is `termTotal env`. -/
def regsTotal (env : Var → Option ℤ) (pr : PureRegs) : Prop :=
  (∃ b, pr.base = .const b) ∧ ∀ kv ∈ pr.entries, termTotal env kv.2

private theorem regsTotal_set {env : Var → Option ℤ} {pr : PureRegs} {τ : Ty} {k : Nat} {v : SymTerm}
    (hpr : regsTotal env pr) (hv : termTotal env v) : regsTotal env (pr.set τ k v) := by
  refine ⟨hpr.1, fun kv hkv => ?_⟩
  have hsub : ∀ (l : List (RegKey × SymTerm)) (key : RegKey) (val : SymTerm) (x : RegKey × SymTerm),
      x ∈ assocSet l key val → x.2 = val ∨ x ∈ l := by
    intro l key val x hx
    induction l with
    | nil => simp [assocSet] at hx; rw [hx]; exact Or.inl rfl
    | cons y ys ih =>
      simp only [assocSet] at hx
      split_ifs at hx
      · simp only [List.mem_cons] at hx
        rcases hx with rfl | hys
        · exact Or.inl rfl
        · exact Or.inr (List.mem_cons_of_mem _ hys)
      · simp only [List.mem_cons] at hx
        rcases hx with rfl | hys
        · exact Or.inr (List.mem_cons_self ..)
        · rcases ih hys with rfl | hy
          · exact Or.inl rfl
          · exact Or.inr (List.mem_cons_of_mem _ hy)
  rcases hsub pr.entries (tyCode τ, k) v kv hkv with h1 | h1
  · rw [h1]; exact hv
  · exact hpr.2 kv h1

private theorem opnd_termTotal_of_bound {env : Var → Option ℤ} {pr : PureRegs} {τ : Ty}
    (hpr : regsTotal env pr) (o : Operand τ)
    (hb : (match pr.opnd o with | .var (.initReg _ _) | .unknown => false | _ => true) = true) :
    termTotal env (pr.opnd o) := by
  cases o with
  | reg x =>
    simp only [PureRegs.opnd, PureRegs.get] at hb ⊢
    cases hl : pr.entries.lookup (tyCode τ, x.idx) with
    | none => rw [hl] at hb; simp at hb
    | some t =>
      simp only [Option.getD_some]
      have hmem : ((tyCode τ, x.idx), t) ∈ pr.entries := by
        clear hb
        generalize hl_eq : pr.entries = es at hl ⊢
        clear hl_eq
        induction es with
        | nil => simp [List.lookup] at hl
        | cons kv rest ih =>
          rcases kv with ⟨k0, v0⟩
          simp only [List.lookup] at hl
          by_cases h : (tyCode τ, x.idx) == k0
          · have hk := beq_iff_eq.mp h; subst hk
            simp only [beq_self_eq_true, Option.some.injEq] at hl; subst hl
            exact List.mem_cons_self ..
          · simp only [h] at hl
            exact List.mem_cons_of_mem _ (ih hl)
      exact hpr.2 _ hmem
  | imm _ => cases τ <;> trivial
  | shared off =>
    cases τ with
    | pred => simp [PureRegs.opnd] at hb
    | bits w =>
      obtain ⟨b, hbase⟩ := hpr.1
      simp [PureRegs.opnd, PureRegs.sharedAddr, hbase, termTotal]

private theorem tyCode_eq_B64 {τ : Ty} (h : tyCode B64 = tyCode τ) : τ = B64 := by
  cases τ with
  | pred => simp [tyCode] at h
  | bits w => cases w <;> simp [tyCode] at h ⊢

private theorem noPair64_evalPureRegs_set_pred {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {pr : PureRegs} {rf : RegFile 𝕜} {d : Reg .pred} {vT : SymTerm} {val : Bool}
    (hnp : NoPair64 envV M₀ (evalPureRegs env pr) rf) :
    NoPair64 envV M₀ (evalPureRegs env (pr.set .pred d.idx vT)) (rf.set d val) :=
  noPair64_of_set_pred hnp (fun x z hz => by
    have heq : (evalPureRegs env (pr.set .pred d.idx vT)).get B64 x.idx = (evalPureRegs env pr).get B64 x.idx := by
      rw [evalPureRegs_get env hinit, evalPureRegs_get env hinit]
      simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
      have hne' : ((tyCode B64, x.idx) == (tyCode .pred, d.idx)) = false := by
        rw [beq_eq_false_iff_ne]; intro heq
        have hτ := tyCode_eq_B64 (Prod.mk.inj heq).1; cases hτ
      simp [hne']
    exact ⟨z, by rwa [← heq]⟩)

private theorem noPair64_evalPureRegs_set_bits {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {pr : PureRegs} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {vT : SymTerm} {val : Val 𝕜}
    (hnp : NoPair64 envV M₀ (evalPureRegs env pr) rf)
    (hd : w = .w64 → ∀ a b, val ≠ .pair a b) :
    NoPair64 envV M₀ (evalPureRegs env (pr.set (.bits w) d.idx vT)) (rf.set d val) :=
  noPair64_of_set_bits hnp (fun x hne z hz => by
    have heq : (evalPureRegs env (pr.set (.bits w) d.idx vT)).get B64 x.idx = (evalPureRegs env pr).get B64 x.idx := by
      rw [evalPureRegs_get env hinit, evalPureRegs_get env hinit]
      simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
      have hne' : ((tyCode B64, x.idx) == (tyCode (.bits w), d.idx)) = false := by
        rw [beq_eq_false_iff_ne]; intro heq
        obtain ⟨hτ, hidx⟩ := Prod.mk.inj heq
        have hw : w = .w64 := by cases tyCode_eq_B64 hτ; rfl
        exact hne hw hidx
      simp [hne']
    exact ⟨z, by rwa [← heq]⟩) hd

private theorem noPair64_toSymRegs_set_pred {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {pr : PureRegs} {rf : RegFile 𝕜} {d : Reg .pred} {vT : SymTerm} {val : Bool}
    (hnp : NoPair64 envV M₀ pr.toSymRegs rf) :
    NoPair64 envV M₀ (pr.set .pred d.idx vT).toSymRegs (rf.set d val) :=
  noPair64_of_set_pred hnp (fun x z hz => by
    have heq : (pr.set .pred d.idx vT).toSymRegs.get B64 x.idx = pr.toSymRegs.get B64 x.idx := by
      rw [PureRegs.toSymRegs_get, PureRegs.toSymRegs_get]
      simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
      have hne' : ((tyCode B64, x.idx) == (tyCode .pred, d.idx)) = false := by
        rw [beq_eq_false_iff_ne]; intro heq
        have hτ := tyCode_eq_B64 (Prod.mk.inj heq).1; cases hτ
      simp [hne']
    exact ⟨z, by rwa [← heq]⟩)

private theorem noPair64_toSymRegs_set_bits {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {pr : PureRegs} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {vT : SymTerm} {val : Val 𝕜}
    (hnp : NoPair64 envV M₀ pr.toSymRegs rf)
    (hd : w = .w64 → ∀ a b, val ≠ .pair a b) :
    NoPair64 envV M₀ (pr.set (.bits w) d.idx vT).toSymRegs (rf.set d val) :=
  noPair64_of_set_bits hnp (fun x hne z hz => by
    have heq : (pr.set (.bits w) d.idx vT).toSymRegs.get B64 x.idx = pr.toSymRegs.get B64 x.idx := by
      rw [PureRegs.toSymRegs_get, PureRegs.toSymRegs_get]
      simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
      have hne' : ((tyCode B64, x.idx) == (tyCode (.bits w), d.idx)) = false := by
        rw [beq_eq_false_iff_ne]; intro heq
        obtain ⟨hτ, hidx⟩ := Prod.mk.inj heq
        have hw : w = .w64 := by cases tyCode_eq_B64 hτ; rfl
        exact hne hw hidx
      simp [hne']
    exact ⟨z, by rwa [← heq]⟩) hd

/-- **Operational Termination of ANY `pureExecBlockTotal` Straight-Line Block**! -/
theorem pureExecBlockTotal_term {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {R_env : Nat → Width → Prop}
    (hinitV : ∀ code idx, envV (.initReg code idx) = none)
    {env : Var → Option ℤ} (hinit : ∀ code idx, env (.initReg code idx) = none)
    (hreads_ok : ∀ g, Relation.ReflTransGen (SGridStep L) g₀ g →
      ∀ a_r w_r, R_env a_r w_r → g.global.load a_r w_r = M₀.load a_r w_r)
    {st₀ st₁ : BlockState} {s : Stmt}
    (h : pureExecBlockTotal st₀ s = some st₁)
    (htot : regsTotal env st₀.regs)
    (hld_ok : ∀ addrT, st₀.ldAddr = none → st₁.ldAddr = some addrT →
      ∃ ldA cuV, addrT.eval env = some ldA ∧ 0 ≤ ldA ∧ ldA < 2 ^ 64 ∧ ldA.toNat % 4 = 0 ∧
        R_env ldA.toNat .w32 ∧ M₀.load ldA.toNat .w32 = some (.int cuV) ∧
        0 ≤ cuV ∧ cuV < 2 ^ Width.w32.bits ∧ env (.memRead 0 0) = some cuV)
    (hst_ok : ∀ addrT valT, st₀.st = none → st₁.st = some (addrT, valT) →
      ∃ stA stV, addrT.eval env = some stA ∧ 0 ≤ stA ∧ stA < 2 ^ 64 ∧ stA.toNat % 4 = 0 ∧
        valT.eval env = some stV) :
    TermStmt L g₀ c i envV M₀ (evalPureRegs env st₀.regs) s (evalPureRegs env st₁.regs) false ∧
    regsTotal env st₁.regs := by
  induction s generalizing st₀ st₁ with
  | skip =>
    simp only [pureExecBlockTotal, Option.some.injEq] at h; subst h
    exact ⟨TermStmt.skip, htot⟩
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlockTotal, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    have h1p := pureExecBlockTotal_eq h1
    have h2p := pureExecBlockTotal_eq h2
    have hld1 : ∀ addrT, st₀.ldAddr = none → sm.ldAddr = some addrT → _ := fun aT h0 hm =>
      hld_ok aT h0 (pureExecBlock_ld_mono h2p hm)
    have hld2 : ∀ addrT, sm.ldAddr = none → st₁.ldAddr = some addrT → _ := fun aT hm h1' => by
      have h0 : st₀.ldAddr = none := by
        cases h0' : st₀.ldAddr with
        | none => rfl
        | some a => rw [pureExecBlock_ld_mono h1p h0'] at hm; cases hm
      exact hld_ok aT h0 h1'
    have hst1 : ∀ addrT valT, st₀.st = none → sm.st = some (addrT, valT) → _ := fun aT vT h0 hm =>
      hst_ok aT vT h0 (pureExecBlock_st_mono h2p hm)
    have hst2 : ∀ addrT valT, sm.st = none → st₁.st = some (addrT, valT) → _ := fun aT vT hm h1' => by
      have h0 : st₀.st = none := by
        cases h0' : st₀.st with
        | none => rfl
        | some p => rw [pureExecBlock_st_mono h1p h0'] at hm; cases hm
      exact hst_ok aT vT h0 h1'
    obtain ⟨ht1, htot1⟩ := ih₁ h1 htot hld1 hst1
    obtain ⟨ht2, htot2⟩ := ih₂ h2 htot1 hld2 hst2
    exact ⟨ht1.seq ht2, htot2⟩
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlockTotal] at h
  | instr gi =>
    have hpe : pureExecBlock st₀ (.instr gi) = some st₁ := pureExecBlockTotal_eq h
    have hsym := pureExecBlock_sound (L := L.cta c.val) (tid := i.val) (envV := envV) (M₀ := M₀)
      (R_env := R_env) hinitV hinit hpe htot.1
      (fun aT h0 h1 => by
        obtain ⟨ldA, cuV, ha, h0', _, _, hR, hld, hcu0, hcuHi, hmem⟩ := hld_ok aT h0 h1
        exact ⟨ldA, cuV, ha, h0', hR, hld, hcu0, hcuHi, hmem⟩)
      (fun aT vT h0 h1 => by
        obtain ⟨stA, stV, ha, _, _, _, hv⟩ := hst_ok aT vT h0 h1
        exact ⟨by simp [ha], by simp [hv]⟩)
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlockTotal] at h
    | none =>
      have ofPure : ∀ (hnbra : ∀ tgt, ins ≠ .bra tgt) (hnret : ins ≠ .ret)
          (hnot_st : ∀ sp t w a v, ins ≠ .st sp t w a v)
          (hnot_stv : ∀ sp t w a vs, ins ≠ .stv sp t w a vs)
          (hprog : ∀ g, Relation.ReflTransGen (SGridStep L) g₀ g →
            (evalPureRegs env st₀.regs).DescribesVal envV M₀ ((g.cta c).threads i).th.regs →
            (evalPureRegs env st₀.regs).BaseReadsVal envV M₀ ((g.cta c).threads i).th →
            NoPair64 envV M₀ (evalPureRegs env st₀.regs) ((g.cta c).threads i).th.regs →
            ((g.cta c).threads i).th.status = .running →
            ((g.cta c).threads i).th.wg = {} →
            ((g.cta c).threads i).th.tc = {} →
            ∃ th' sh', exec (L.cta c.val) i.val ins ((g.cta c).threads i).th (g.cta c).sh = .next th' sh' ∧
              th'.status = .running ∧
              th'.wg = {} ∧
              th'.tc = {} ∧
              (evalPureRegs env st₁.regs).BaseReadsVal envV M₀ th' ∧
              NoPair64 envV M₀ (evalPureRegs env st₁.regs) th'.regs),
          st₁.st = st₀.st →
          TermStmt L g₀ c i envV M₀ (evalPureRegs env st₀.regs)
            (.instr { instr := ins, site := site, order := ord, strong := str, strongScope := scp })
            (evalPureRegs env st₁.regs) false := by
        intro hnbra hnret hnot_st hnot_stv hprog hst_eq
        refine TermStmt.of_symStmt_instr (R_env := R_env) rfl hnbra hnret fun g hreach hr hbase hnp hrun hwg htc => ?_
        obtain ⟨th', sh', hexec, hstat', hwg', htc', hbase', hnp'⟩ := hprog g hreach hr hbase hnp hrun hwg htc
        have hbw : blockWrites env st₀ st₁ = [] := by
          unfold blockWrites; rw [hst_eq]; cases st₀.st <;> rfl
        rw [hbw] at hsym
        have hge : execG (L.cta c.val) i.val
            { instr := ins, site := site, order := ord, strong := str, strongScope := scp }
            ((g.cta c).threads i).th (g.cta c).sh = .next th' sh' := by
          simp only [execG]
          exact execAccess_of_clean hwg htc hwg' hexec
        have hdesc' := symStmt_instr_pure_describesVal hsym hnot_st hnot_stv hr hbase hrun (hreads_ok g hreach) hge
        exact ⟨th', sh', hexec, hstat', hwg', htc', hdesc', hbase', hnp'⟩
      cases ins with
      | ibin op t d a b =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne] at hcond
        obtain ⟨⟨⟨⟨_, hnd⟩, hnr⟩, haB⟩, hbB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hbT := opnd_termTotal_of_bound htot b hbB
        have hvT : termTotal env (.app2 (.ibin op t) (st₀.regs.opnd a) (st₀.regs.opnd b)) := ⟨hnd, hnr, haT, hbT⟩
        obtain ⟨z, hz⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hvT)
        simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hz
        obtain ⟨x, hx, y, hy, hfn⟩ := hz
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot hvT⟩
        obtain ⟨th', hex, hst', hwg', htc', v, hregs', hnpV⟩ := exec_next_ibin_const hr hbase hnp hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 b hy) hfn
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_bits hinit hnp hnpV
      | shr t d a n =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
        obtain ⟨⟨_, haB⟩, hnB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hnT := opnd_termTotal_of_bound htot n hnB
        obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hnT)
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨haT, hnT⟩⟩
        obtain ⟨th', hex, hst', hwg', htc', v, hregs'⟩ := exec_next_shr_const hr hbase hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 n hk)
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_bits hinit hnp fun _ _ _ hc => by cases hc
      | shl t d a n =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
        obtain ⟨⟨_, haB⟩, hnB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hnT := opnd_termTotal_of_bound htot n hnB
        obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hnT)
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨haT, hnT⟩⟩
        obtain ⟨th', hex, hst', hwg', htc', v, hregs', hnpV⟩ := exec_next_shl_const hr hbase hnp hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 n hk)
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_bits hinit hnp hnpV
      | mulWide t d a b =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, beq_iff_eq] at hcond
        obtain ⟨⟨htw, haB⟩, hbB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hbT := opnd_termTotal_of_bound htot b hbB
        obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hbT)
        have hnw : t.width ≠ .w64 := by rw [htw]; decide
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨hnw, haT, hbT⟩⟩
        obtain ⟨th', hex, hst', hwg', htc', v, hregs'⟩ := exec_next_mulWide_const hnw hr hbase hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 b hy)
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_bits hinit hnp fun _ _ _ hc => by cases hc
      | madWide t d a b c' =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, beq_iff_eq] at hcond
        obtain ⟨⟨⟨htw, haB⟩, hbB⟩, hcB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hbT := opnd_termTotal_of_bound htot b hbB
        have hcT := opnd_termTotal_of_bound htot c' hcB
        obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hbT)
        obtain ⟨w, hw⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hcT)
        have hnw : t.width ≠ .w64 := by rw [htw]; decide
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨hnw, haT, hbT, hcT⟩⟩
        obtain ⟨th', hex, hst', hwg', htc', v, hregs'⟩ := exec_next_madWide_const hnw hr hbase hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 b hy)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 c' hw)
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_bits hinit hnp fun _ _ _ hc => by cases hc
      | setp cmp t d a b =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, bne_iff_ne] at hcond
        obtain ⟨⟨⟨_, hnf⟩, haB⟩, hbB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hbT := opnd_termTotal_of_bound htot b hbB
        obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨y, hy⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hbT)
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨hnf, haT, hbT⟩⟩
        obtain ⟨th', hex, hst', hwg', htc', b0, hregs'⟩ := exec_next_setp_const hnf hr hbase hrun hwg htc
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hx)
          (evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 b hy)
        refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
        rw [hregs']
        exact noPair64_evalPureRegs_set_pred hinit hnp
      | pbin op d a b =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true] at hcond
        have haT := opnd_termTotal_of_bound htot a hcond.1
        have hbT := opnd_termTotal_of_bound htot b hcond.2
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ _ hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨haT, hbT⟩⟩
        refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
          by simpa [SymRegs.BaseReadsVal, evalPureRegs, PureRegs.set, Thread.next, Thread.set] using hbase,
          noPair64_evalPureRegs_set_pred hinit hnp⟩
      | pnot d a =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with haB
        cases h
        have haT := opnd_termTotal_of_bound htot a haB
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ _ hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot haT⟩
        refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
          by simpa [SymRegs.BaseReadsVal, evalPureRegs, PureRegs.set, Thread.next, Thread.set] using hbase,
          noPair64_evalPureRegs_set_pred hinit hnp⟩
      | selp t d a b c' =>
        simp only [pureExecBlockTotal] at h
        split_ifs at h with hcond
        cases h
        simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
        obtain ⟨⟨⟨_, haB⟩, hbB⟩, hcB⟩ := hcond
        have haT := opnd_termTotal_of_bound htot a haB
        have hbT := opnd_termTotal_of_bound htot b hbB
        have hcT := opnd_termTotal_of_bound htot c' hcB
        obtain ⟨xa, hxa⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal haT)
        obtain ⟨xb, hxb⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hbT)
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
          regsTotal_set htot ⟨hcT, haT, hbT⟩⟩
        refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
          by simpa [SymRegs.BaseReadsVal, evalPureRegs, PureRegs.set, Thread.next, Thread.set] using hbase, ?_⟩
        rcases t with ⟨tb, tw⟩
        cases tw with
        | w64 =>
          have ha64 : ((evalPureRegs env st₀.regs).opnd a).evalVal envV M₀ = some (.int xa) := by
            rw [evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 a hxa]; rfl
          have hb64 : ((evalPureRegs env st₀.regs).opnd b).evalVal envV M₀ = some (.int xb) := by
            rw [evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 b hxb]; rfl
          obtain ⟨va, hva⟩ := opnd_b64_isInt a hr hbase hnp ha64
          obtain ⟨vb, hvb⟩ := opnd_b64_isInt b hr hbase hnp hb64
          exact noPair64_evalPureRegs_set_bits hinit hnp fun _ p q => by
            split_ifs <;> simp [hva, hvb]
        | w8 | w16 | w32 | w128 =>
          exact noPair64_evalPureRegs_set_bits hinit hnp fun hw => by cases hw
      | mov τ d s =>
        cases τ with
        | bits w =>
          simp only [pureExecBlockTotal] at h
          split_ifs at h with hcond
          cases h
          simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
          have hsT := opnd_termTotal_of_bound htot s hcond.2
          obtain ⟨xs, hxs⟩ := Option.isSome_iff_exists.mp (eval_isSome_of_termTotal hsT)
          refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_) rfl,
            regsTotal_set htot hsT⟩
          refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, Thread.set, hrun],
            by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
            by simpa [SymRegs.BaseReadsVal, evalPureRegs, PureRegs.set, Thread.next, Thread.set] using hbase, ?_⟩
          cases w with
          | w64 =>
            have hs64 : ((evalPureRegs env st₀.regs).opnd s).evalVal envV M₀ = some (.int xs) := by
              rw [evalPureRegs_opnd_eq_const env hinit st₀.regs htot.1 s hxs]; rfl
            obtain ⟨vs, hvs⟩ := opnd_b64_isInt s hr hbase hnp hs64
            exact noPair64_evalPureRegs_set_bits hinit hnp fun _ p q => by simp [hvs]
          | w8 | w16 | w32 | w128 =>
            exact noPair64_evalPureRegs_set_bits hinit hnp fun hw => by cases hw
        | pred =>
          simp only [pureExecBlockTotal] at h
          split_ifs at h with hsB
          cases h
          have hsT := opnd_termTotal_of_bound htot s hsB
          refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ _ hbase hnp hrun hwg htc => ?_) rfl,
            regsTotal_set htot hsT⟩
          refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, Thread.set, hrun],
            by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
            by simpa [SymRegs.BaseReadsVal, evalPureRegs, PureRegs.set, Thread.next, Thread.set] using hbase,
            noPair64_evalPureRegs_set_pred hinit hnp⟩
      | ld sp t w d a =>
        cases sp with
        | global =>
          cases w with
          | w32 =>
            simp only [pureExecBlockTotal] at h
            split_ifs at h with hcond
            simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hcond
            obtain ⟨⟨htw, hld0⟩, hst0⟩ := hcond
            cases a with
            | reg x off =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨ldA, cuV, haddrEv, h0, hlt, halign, hR, hMld, _, _, hmem⟩ :=
                hld_ok (st₀.regs.addr (.reg x off)) hld0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inl rfl) haddrEv
              have hcuT : termTotal env vCuVal := by simp [vCuVal, termTotal, hmem]
              refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g hreach hr hbase hnp hrun hwg htc => ?_) rfl,
                regsTotal_set htot hcuT⟩
              have hgl : (g.cta c).sh.global.load ldA.toNat .w32 = some (.int cuV) := by
                have hg_eq := hreads_ok g hreach ldA.toNat .w32 hR
                simpa [SGridConfig.global, SGridConfig.cta, hMld] using hg_eq
              obtain ⟨th', hex, hst', hwg', htc', hregs'⟩ := exec_next_ld_global_w32 htw hr hnp hrun hwg htc (Or.inl rfl)
                haddrC h0 hlt halign hgl
              refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
              rw [hregs']
              exact noPair64_evalPureRegs_set_bits hinit hnp fun hw => by cases hw
            | imm addr =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨ldA, cuV, haddrEv, h0, hlt, halign, hR, hMld, _, _, hmem⟩ :=
                hld_ok (st₀.regs.addr (τ := B64) (.imm addr)) hld0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inr rfl) haddrEv
              have hcuT : termTotal env vCuVal := by simp [vCuVal, termTotal, hmem]
              refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g hreach hr hbase hnp hrun hwg htc => ?_) rfl,
                regsTotal_set htot hcuT⟩
              have hgl : (g.cta c).sh.global.load ldA.toNat .w32 = some (.int cuV) := by
                have hg_eq := hreads_ok g hreach ldA.toNat .w32 hR
                simpa [SGridConfig.global, SGridConfig.cta, hMld] using hg_eq
              obtain ⟨th', hex, hst', hwg', htc', hregs'⟩ := exec_next_ld_global_w32 htw hr hnp hrun hwg htc (Or.inr rfl)
                haddrC h0 hlt halign hgl
              refine ⟨th', (g.cta c).sh, hex, hst', hwg', htc', baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), ?_⟩
              rw [hregs']
              exact noPair64_evalPureRegs_set_bits hinit hnp fun hw => by cases hw
            | wide _ _ | shared _ => simp at h
          | _ => simp [pureExecBlockTotal] at h
        | _ => simp [pureExecBlockTotal] at h
      | st sp t w a v =>
        cases sp with
        | global =>
          cases w with
          | w32 =>
            simp only [pureExecBlockTotal] at h
            split_ifs at h with hcond
            simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hcond
            obtain ⟨htw, hst0⟩ := hcond
            cases a with
            | reg x off =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨stA, _, haddrEv, h0, hlt, halign, _⟩ :=
                hst_ok (st₀.regs.addr (.reg x off)) (st₀.regs.opnd v) hst0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inl rfl) haddrEv
              refine ⟨TermStmt.of_symStmt_instr (R_env := R_env) rfl (fun _ h => by cases h)
                (fun h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_), htot⟩
              obtain ⟨th', sh', hex, hst', hwg', htc', hregs'⟩ := exec_next_st_global_w32 htw hr hnp hrun hwg htc
                (Or.inl rfl) haddrC h0 hlt halign
              exact ⟨th', sh', hex, hst', hwg', htc', hregs' ▸ hr,
                baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), hregs' ▸ hnp⟩
            | imm addr =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨stA, _, haddrEv, h0, hlt, halign, _⟩ :=
                hst_ok (st₀.regs.addr (τ := B64) (.imm addr)) (st₀.regs.opnd v) hst0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inr rfl) haddrEv
              refine ⟨TermStmt.of_symStmt_instr (R_env := R_env) rfl (fun _ h => by cases h)
                (fun h => by cases h) (fun g _ hr hbase hnp hrun hwg htc => ?_), htot⟩
              obtain ⟨th', sh', hex, hst', hwg', htc', hregs'⟩ := exec_next_st_global_w32 htw hr hnp hrun hwg htc
                (Or.inr rfl) haddrC h0 hlt halign
              exact ⟨th', sh', hex, hst', hwg', htc', hregs' ▸ hr,
                baseReadsVal_congr hbase rfl (exec_sharedBase_eq hex), hregs' ▸ hnp⟩
            | wide _ _ | shared _ => simp at h
          | _ => simp [pureExecBlockTotal] at h
        | _ => simp [pureExecBlockTotal] at h
      | noEffect msg =>
        simp only [pureExecBlockTotal, Option.some.injEq] at h; cases h
        refine ⟨ofPure (fun _ h => by cases h) (fun h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun _ _ _ _ _ h => by cases h) (fun g _ _ hbase hnp hrun hwg htc => ?_) rfl, htot⟩
        refine ⟨_, (g.cta c).sh, rfl, by simp [Thread.next, hrun], by simp [Thread.next, hwg],
          by simp [Thread.next, htc], by simpa [SymRegs.BaseReadsVal, Thread.next] using hbase, hnp⟩
      | _ => simp [pureExecBlockTotal] at h

/-! ## 5. Operational Termination of Straight-Line Prefixes (`purePrefixTotal`) -/

/-- Kernel-reducible totality checker for a pure, memory-free, branch-free prefix statement
(such as FA4 `sPrefix`) running in lockstep with `pureExecStmt`. -/
def purePrefixTotal (block : Dim3) (ps : List ParamSpec) (pr : PureRegs) : Stmt → Option PureRegs
  | .skip => some pr
  | .seq s₁ s₂ => (purePrefixTotal block ps pr s₁).bind (purePrefixTotal block ps · s₂)
  | .instr { guard := none, instr := ins, .. } =>
    let defV := paramSpecIntVar ps
    let intOk {τ : Ty} (o : Operand τ) : Bool := isTotalInt defV (pr.opnd o)
    let stepOk : Bool :=
      match ins with
      | .ld .param t w _ (.imm off) =>
        t.width == w && decide (0 ≤ off ∧ off < 2 ^ 64) && (off.toNat % t.width.bytes == 0) &&
        paramSpecHas ps off.toNat t.width
      | .cvtaToGlobal _ a => intOk a
      | .movSReg _ sr => sr.width == .w32
      | .ibin op _ _ a b => op != .div && op != .rem && intOk a && intOk b
      | .shr _ _ a n | .shl _ _ a n => intOk a && intOk n
      | .mulWide t _ a b => t.width != .w64 && t.width != .w128 && intOk a && intOk b
      | .madWide t _ a b c => t.width != .w64 && t.width != .w128 && intOk a && intOk b && intOk c
      | .madLo _ _ a b c => intOk a && intOk b && intOk c
      | .setp _ t _ a b => t.basic != .f && intOk a && intOk b
      | .pbin .. | .pnot .. | .noEffect .. => true
      | .selp t _ a b _ => t.width != .w64 || (intOk a && intOk b)
      | .mov τ _ s => match τ with | .bits .w64 => intOk s | _ => true
      | _ => false
    if stepOk then
      match pureStepInstr block ps pr ins with
      | some (pr', []) => some pr'
      | _ => none
    else none
  | _ => none

theorem purePrefixTotal_eq_pureExecStmt {block : Dim3} {ps : List ParamSpec} :
    ∀ {s : Stmt} {pr pr' : PureRegs},
      purePrefixTotal block ps pr s = some pr' →
      pureExecStmt block ps pr s = some ⟨pr', [], [], [], [], false⟩
  | .skip, pr, pr', h => by
    simp only [purePrefixTotal, Option.some.injEq] at h; subst h; rfl
  | .seq s₁ s₂, pr, pr', h => by
    simp only [purePrefixTotal, Option.bind_eq_some_iff] at h
    obtain ⟨pm, h1, h2⟩ := h
    simp [pureExecStmt, purePrefixTotal_eq_pureExecStmt h1, purePrefixTotal_eq_pureExecStmt h2]
  | .ite _ _ _, _, _, h => by simp [purePrefixTotal] at h
  | .doWhile _ _, _, _, h => by simp [purePrefixTotal] at h
  | .instr gi, pr, pr', h => by
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [purePrefixTotal] at h
    | none =>
      simp only [purePrefixTotal] at h
      split_ifs at h with hok
      cases hst : pureStepInstr block ps pr ins with
      | none => rw [hst] at h; cases h
      | some res =>
        rcases res with ⟨pr1, rs⟩
        cases rs with
        | cons _ _ => rw [hst] at h; cases h
        | nil =>
          rw [hst] at h; simp only [Option.some.injEq] at h; subst h
          have hnot_ret : ins ≠ .ret := by intro heq; subst heq; simp at hok
          have hnot_st : ∀ sp t w a v, ins ≠ .st sp t w a v := by intro _ _ _ _ _ heq; subst heq; simp at hok
          have hnot_stv : ∀ sp t w a vs, ins ≠ .stv sp t w a vs := by intro _ _ _ _ _ heq; subst heq; simp at hok
          unfold pureExecStmt
          dsimp only [gInstrGuardTermPure]
          cases ins with
          | ret => exact absurd rfl hnot_ret
          | st sp t w a v => exact absurd rfl (hnot_st sp t w a v)
          | stv sp t w a vs => exact absurd rfl (hnot_stv sp t w a vs)
          | _ => simp [hst, stepGuardedPure, guardReadsPure]

/-- Runtime invariant: every index in `f32s` holds a finite `.num .fp32 (x : 𝕜)` value in `rf`. -/
def IsF32Regs (f32s : List Nat) (rf : RegFile 𝕜) : Prop :=
  ∀ idx ∈ f32s, ∃ x : 𝕜, rf.get (τ := B32) ⟨idx⟩ = .num .fp32 (x : ExtReal 𝕜)

private theorem isF32Regs_set_b32_num {f32s : List Nat} {rf : RegFile 𝕜} {d : Reg B32} {x : 𝕜}
    (hf : IsF32Regs f32s rf) : IsF32Regs (d.idx :: f32s) (rf.set d (.num .fp32 (x : ExtReal 𝕜))) := by
  intro idx hidx
  simp only [List.mem_cons] at hidx
  rcases hidx with rfl | hmem
  · exact ⟨x, by simp [RegFile.set, RegFile.get, upd]⟩
  · by_cases heq : idx = d.idx
    · subst heq; exact ⟨x, by simp [RegFile.set, RegFile.get, upd]⟩
    · obtain ⟨y, hy⟩ := hf idx hmem
      exact ⟨y, by simpa [RegFile.set, RegFile.get, upd, heq] using hy⟩

private theorem isF32Regs_set_b32_filter {f32s : List Nat} {rf : RegFile 𝕜} {d : Reg B32} {v : Val 𝕜}
    (hf : IsF32Regs f32s rf) : IsF32Regs (f32s.filter (· != d.idx)) (rf.set d v) := by
  intro idx hidx
  simp only [List.mem_filter, bne_iff_ne] at hidx
  obtain ⟨y, hy⟩ := hf idx hidx.1
  exact ⟨y, by simpa [RegFile.set, RegFile.get, upd, hidx.2] using hy⟩

private theorem isF32Regs_set_pred {f32s : List Nat} {rf : RegFile 𝕜} {d : Reg .pred} {v : Bool}
    (hf : IsF32Regs f32s rf) : IsF32Regs f32s (rf.set d v) := hf

private theorem isF32Regs_set_bits_ne {f32s : List Nat} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {v : Val 𝕜}
    (hne : w ≠ .w32) (hf : IsF32Regs f32s rf) : IsF32Regs f32s (rf.set d v) := by
  cases w with
  | w32 => exact absurd rfl hne
  | w8 | w16 | w64 | w128 => exact hf

private theorem isF32Regs_set_bits_keep {f32s : List Nat} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {v : Val 𝕜}
    (hf : IsF32Regs f32s rf) :
    IsF32Regs (if w == .w32 then f32s.filter (· != d.idx) else f32s) (rf.set d v) := by
  cases w with
  | w32 => exact isF32Regs_set_b32_filter hf
  | w8 | w16 | w64 | w128 => exact isF32Regs_set_bits_ne (by intro h; cases h) hf

/-- Update to `f32s` across any prefix instruction accepted by `purePrefixTotal`. -/
def prefixF32Keep (ins : Instr) (f32s : List Nat) : List Nat :=
  match ins with
  | .ld .param _ .w32 d (.imm _) => f32s.filter (· != d.idx)
  | .movSReg d _ => f32s.filter (· != d.idx)
  | .ibin _ t d _ _ | .shr t d _ _ | .shl t d _ _ | .madLo t d _ _ _ | .selp t d _ _ _ =>
    if t.width == .w32 then f32s.filter (· != d.idx) else f32s
  | .mulWide t d _ _ | .madWide t d _ _ _ =>
    if t.width.dbl == .w32 then f32s.filter (· != d.idx) else f32s
  | .mov τ d _ => if τ == B32 then f32s.filter (· != d.idx) else f32s
  | _ => f32s

private theorem exec_next_of_prefixInstr {block : Dim3} {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L)
    (c : Fin L.nctaid.size) (i_th : Fin E.ntid)
    {pr pr' : PureRegs} {ins : Instr} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    (hpr : pr.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ th.regs)
    (hbase : pr.toSymRegs.BaseReadsVal (gridEnvV L E.ntid c i_th) M₀ th)
    (hnp : NoPair64 (gridEnvV L E.ntid c i_th) M₀ pr.toSymRegs th.regs)
    (hrun : th.status = .running) (hwg : th.wg = {}) (htc : th.tc = {})
    (hpref : purePrefixTotal block ps pr (.instr { instr := ins }) = some pr') :
    ∃ th', exec (L.cta c.val) i_th.val ins th sh = .next th' sh ∧ th'.status = .running ∧
      th'.wg = {} ∧ th'.tc = {} ∧ NoPair64 (gridEnvV L E.ntid c i_th) M₀ pr'.toSymRegs th'.regs ∧
      (∀ f32s, IsF32Regs f32s th.regs → IsF32Regs (prefixF32Keep ins f32s) th'.regs) := by
  have hdef : DefTotalInt (gridEnvV L E.ntid c i_th) (defIntVar E) :=
    defTotalInt_of_launchFits hL c i_th
  have int_eval : ∀ {w : Width} (a : Operand (.bits w)),
      isTotalInt (paramSpecIntVar ps) (pr.opnd a) = true →
      ∃ z : ℤ, (pr.toSymRegs.opnd a).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int z) := by
    intro w a ha
    have hmon : isTotalInt (defIntVar E) (pr.opnd a) = true := by
      have go : ∀ t, isTotalInt (paramSpecIntVar ps) t = true → isTotalInt (defIntVar E) t = true := by
        intro t
        induction t with
        | const _ => intro _; rfl
        | var v => intro hv; exact paramSpecIntVar_le_defIntVar hps v hv
        | unknown => intro hv; simp [isTotalInt] at hv
        | app1 f x ih =>
          intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢
          exact ⟨hv.1, ih hv.2⟩
        | app2 f x y ihx ihy =>
          intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢
          exact ⟨⟨hv.1.1, ihx hv.1.2⟩, ihy hv.2⟩
        | app3 f x y z ihx ihy ihz =>
          intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢
          exact ⟨⟨⟨hv.1.1.1, ihx hv.1.1.2⟩, ihy hv.1.2⟩, ihz hv.2⟩
      exact go _ ha
    obtain ⟨z, hz⟩ := evalVal_isInt_of_totalInt M₀ hdef hmon
    rw [← pr.toSymRegs_opnd a] at hz
    exact ⟨z, hz⟩
  have int_bits : ∀ {w : Width} (a : Operand (.bits w)),
      isTotalInt (paramSpecIntVar ps) (pr.opnd a) = true →
      ∃ x : ℤ, (th.eval a).bits? w = some x := by
    intro w a ha
    obtain ⟨z, hz⟩ := int_eval a ha
    exact ⟨z, opnd_bits_of_evalVal_int hpr hbase hz⟩
  cases ins with
  | ld sp t w d a =>
    cases sp with
    | param =>
      cases a with
      | imm off =>
        simp only [purePrefixTotal] at hpref
        split_ifs at hpref with hcond
        simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
        obtain ⟨⟨⟨htw, hoff0, hoff64⟩, halign⟩, hhas⟩ := hcond
        have hstep_pr : ∃ vT, pr' = pr.set (.bits w) d.idx vT := by
          cases hst : pureStepInstr block ps pr (.ld .param t w d (.imm off)) with
          | none => rw [hst] at hpref; cases hpref
          | some res =>
            rcases res with ⟨p1, rs⟩
            cases rs with
            | cons _ _ => rw [hst] at hpref; cases hpref
            | nil =>
              rw [hst] at hpref; simp only [Option.some.injEq] at hpref; subst hpref
              simp only [pureStepInstr, PureRegs.addr] at hst
              split_ifs at hst
              simp only [Option.some.injEq, Prod.mk.injEq] at hst
              exact ⟨_, hst.1.symm⟩
        obtain ⟨vT, rfl⟩ := hstep_pr
        have hmem := paramSpecHas_implies_mem hps hhas
        have hmem' : (off.toNat, t.width) ∈ E.params := by simpa [List.contains_eq_mem] using hmem
        have hld : ∃ v : Val 𝕜, (L.cta c.val).param.load off.toNat t.width = some v ∧ ∀ a b, v ≠ .pair a b := by
          rw [PtxSem.Symbolic.Reconstruct.StmtCert.launch_cta_param]
          rcases hL.2.2.2.2.2 (off.toNat, t.width) hmem' with ⟨hpf, _, _⟩ | ⟨_, fmt, x, hnum⟩
          · dsimp only at hpf
            have hpl := PtxSem.Symbolic.Reconstruct.Summary.load_param_of_fits hpf
            exact ⟨_, hpl, fun _ _ h => by cases h⟩
          · dsimp only at hnum
            exact ⟨_, hnum, fun _ _ h => by cases h⟩
        obtain ⟨v, hv, hnp_v⟩ := hld
        have hwid : t.widen w v = some v := by simp [ITy.widen, htw]
        have hain : th.addrIn? .param (.imm off) = some off.toNat := by
          simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Width.bits]
          rw [Int.emod_eq_of_lt hoff0 hoff64]
        refine ⟨(th.set d v).next, ?_, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc], ?_, ?_⟩
        · simp [exec, hain, Launch.placeOf, Launch.spaceAt, Launch.read, withSome, halign, hv, hwid]
        · simpa [Thread.next, Thread.set] using
            noPair64_toSymRegs_set_bits (d := d) (vT := vT) (val := v) hnp (fun _ => hnp_v)
        · intro f32s hf
          cases w with
          | w32 => simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_b32_filter (d := d) hf
          | w8 | w16 | w64 | w128 =>
            simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_bits_ne (d := d) (by intro h; cases h) hf
      | _ => simp [purePrefixTotal] at hpref
    | _ => simp [purePrefixTotal] at hpref
  | cvtaToGlobal d a =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with ha
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    obtain ⟨x, hx⟩ := int_bits a ha
    simp only [exec, withInt, hx]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
      fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_ne (d := d) (by intro h; cases h) hf⟩
  | movSReg d sr =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hsr
    simp only [pureStepInstr, hsr, ↓reduceIte, Option.some.injEq] at hpref; subst hpref
    rw [beq_iff_eq] at hsr
    have hnt : (L.cta c.val).ntid = some block := by
      have := hL.1; unfold Launch.cta; split_ifs <;> simp [this]
    have hsreg : ((L.cta c.val).sreg i_th.val sr).isSome := by
      cases sr <;> simp [SReg.width] at hsr <;> simp [Launch.sreg, hnt]
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp hsreg
    simp only [exec, hsr, ↓reduceIte, hv, withSome]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
      fun _ hf => isF32Regs_set_b32_filter hf⟩
  | ibin op t d a b =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    have hpr_set : ∃ vT, pr' = pr.set (.bits t.width) d.idx vT := by
      split_ifs at hpref
      · simp only [Option.some.injEq] at hpref; exact ⟨_, hpref.symm⟩
      · simp only [Option.some.injEq] at hpref; exact ⟨_, hpref.symm⟩
    obtain ⟨vT, rfl⟩ := hpr_set
    simp only [Bool.and_eq_true, bne_iff_ne] at hcond
    obtain ⟨⟨⟨hnd, hnr⟩, ha⟩, hb⟩ := hcond
    obtain ⟨x, hx⟩ := int_bits a ha
    obtain ⟨y, hy⟩ := int_bits b hb
    have hop : (op.eval t (t.read x) (t.read y)).isSome := by
      cases op <;> simp [IBin.eval] at hnd hnr ⊢
    obtain ⟨r0, hr0⟩ := Option.isSome_iff_exists.mp hop
    rcases t with ⟨tb, tw⟩
    cases tw with
    | w64 =>
      obtain ⟨za, hza⟩ := int_eval a ha
      obtain ⟨zb, hzb⟩ := int_eval b hb
      obtain ⟨va, hva⟩ := opnd_b64_isInt a hpr hbase hnp hza
      obtain ⟨vb, hvb⟩ := opnd_b64_isInt b hpr hbase hnp hzb
      have hx' : (th.eval a).bits? .w64 = some x := hx
      have hy' : (th.eval b).bits? .w64 = some y := hy
      have hva_x : va = x := by rw [hva] at hx'; simpa [Val.bits?] using hx'
      have hvb_y : vb = y := by rw [hvb] at hy'; simpa [Val.bits?] using hy'
      subst hva_x; subst hvb_y
      simp only [exec, withIntOr, hva, hvb, Val.bits?, hr0, withSome]
      exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
        by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
        by simpa [Thread.next, Thread.setInt, Thread.set] using
            noPair64_toSymRegs_set_bits (d := d) (vT := vT) hnp (fun _ _ _ h => by cases h),
        fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
    | w8 | w16 | w32 | w128 =>
      simp only [exec]
      split
      · exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
          by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
          by simpa [Thread.next, Thread.set] using
              noPair64_toSymRegs_set_bits (d := d) (vT := vT) hnp (fun hw => by cases hw),
          fun _ hf => by simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
      · simp only [withIntOr, hx, hy, hr0, withSome]
        exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
          by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
          by simpa [Thread.next, Thread.setInt, Thread.set] using
              noPair64_toSymRegs_set_bits (d := d) (vT := vT) hnp (fun hw => by cases hw),
          fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | shr t d a n =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true] at hcond
    obtain ⟨x, hx⟩ := int_bits a hcond.1
    obtain ⟨k, hk⟩ := int_bits n hcond.2
    simp only [exec, withIntOr, withInt, hx, hk]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
      fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | shl t d a n =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true] at hcond
    obtain ⟨x, hx⟩ := int_bits a hcond.1
    obtain ⟨k, hk⟩ := int_bits n hcond.2
    rcases t with ⟨tb, tw⟩
    cases tw with
    | w64 =>
      obtain ⟨za, hza⟩ := int_eval a hcond.1
      obtain ⟨va, hva⟩ := opnd_b64_isInt a hpr hbase hnp hza
      have hx' : (th.eval a).bits? .w64 = some x := hx
      have hva_x : va = x := by rw [hva] at hx'; simpa [Val.bits?] using hx'
      subst hva_x
      have hls : ∀ s, laneShift true .w64 (Val.int (𝕜 := 𝕜) va) s = none := fun _ => rfl
      simp only [exec, withInt, hk, hva, hls, withIntOr, Val.bits?]
      exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
        by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
        by simpa [Thread.next, Thread.setInt, Thread.set] using
            noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
        fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
    | w8 | w16 | w32 | w128 =>
      simp only [exec, withInt, hk]
      split
      · split_ifs
        · exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
            by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
            by simpa [Thread.next, Thread.set] using
                noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
            fun _ hf => by simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
        · simp only [withIntOr, hx]
          exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
            by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
            by simpa [Thread.next, Thread.setInt, Thread.set] using
                noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
            fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
      · simp only [withIntOr, hx]
        exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
          by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
          by simpa [Thread.next, Thread.setInt, Thread.set] using
              noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
          fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | mulWide t d a b =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true, bne_iff_ne] at hcond
    obtain ⟨⟨⟨h64, _⟩, ha⟩, hb⟩ := hcond
    obtain ⟨x, hx⟩ := int_bits a ha
    obtain ⟨y, hy⟩ := int_bits b hb
    simp only [exec, h64, ↓reduceIte, withInt, hx, hy]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
      fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | madWide t d a b c' =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true, bne_iff_ne] at hcond
    obtain ⟨⟨⟨⟨h64, _⟩, ha⟩, hb⟩, hc⟩ := hcond
    obtain ⟨x, hx⟩ := int_bits a ha
    obtain ⟨y, hy⟩ := int_bits b hb
    obtain ⟨z, hz⟩ := int_bits c' hc
    simp only [exec, h64, ↓reduceIte, withInt, hx, hy, hz]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
      fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | madLo t d a b c' =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true] at hcond
    obtain ⟨⟨ha, hb⟩, hc⟩ := hcond
    obtain ⟨x, hx⟩ := int_bits a ha
    obtain ⟨y, hy⟩ := int_bits b hb
    obtain ⟨z, hz⟩ := int_bits c' hc
    simp only [exec, withInt, hx, hy, hz]
    exact ⟨_, rfl, by simp [Thread.next, Thread.setInt, Thread.set, hrun],
      by simp [Thread.next, Thread.setInt, Thread.set, hwg], by simp [Thread.next, Thread.setInt, Thread.set, htc],
      by simpa [Thread.next, Thread.setInt, Thread.set] using
          noPair64_toSymRegs_set_bits (d := d) hnp (fun _ _ _ h => by cases h),
      fun _ hf => by simpa [Thread.next, Thread.setInt, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
  | setp cmp t d a b =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    simp only [Bool.and_eq_true, bne_iff_ne] at hcond
    obtain ⟨⟨hnf, ha⟩, hb⟩ := hcond
    obtain ⟨x, hx⟩ := int_bits a ha
    obtain ⟨y, hy⟩ := int_bits b hb
    simp only [exec, hnf, ↓reduceIte, withIntOr, hx, hy]
    exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
      by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
      by simpa [Thread.next, Thread.set] using
          noPair64_toSymRegs_set_pred (d := d) hnp,
      fun _ hf => isF32Regs_set_pred hf⟩
  | pbin op d a b =>
    simp only [purePrefixTotal, pureStepInstr, ↓reduceIte] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
      by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
      by simpa [Thread.next, Thread.set] using
          noPair64_toSymRegs_set_pred (d := d) hnp,
      fun _ hf => isF32Regs_set_pred hf⟩
  | pnot d a =>
    simp only [purePrefixTotal, pureStepInstr, ↓reduceIte] at hpref
    split_ifs at hpref
    simp only [Option.some.injEq] at hpref; subst hpref
    exact ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
      by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc],
      by simpa [Thread.next, Thread.set] using
          noPair64_toSymRegs_set_pred (d := d) hnp,
      fun _ hf => isF32Regs_set_pred hf⟩
  | selp t d a b c' =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr, Option.some.injEq] at hpref; subst hpref
    refine ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
      by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc], ?_,
      fun _ hf => by simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_bits_keep (d := d) hf⟩
    rcases t with ⟨tb, tw⟩
    cases tw with
    | w64 =>
      simp only [bne_self_eq_false, Bool.false_or, Bool.and_eq_true] at hcond
      obtain ⟨za, hza⟩ := int_eval a hcond.1
      obtain ⟨zb, hzb⟩ := int_eval b hcond.2
      obtain ⟨va, hva⟩ := opnd_b64_isInt a hpr hbase hnp hza
      obtain ⟨vb, hvb⟩ := opnd_b64_isInt b hpr hbase hnp hzb
      simpa [Thread.next, Thread.set] using
        noPair64_toSymRegs_set_bits (d := d) hnp (fun _ a' b' h => by
          split_ifs at h <;> simp [hva, hvb] at h)
    | w8 | w16 | w32 | w128 =>
      simpa [Thread.next, Thread.set] using
        noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw)
  | mov τ d s =>
    simp only [purePrefixTotal] at hpref
    split_ifs at hpref with hcond
    simp only [pureStepInstr, Option.some.injEq] at hpref; subst hpref
    refine ⟨_, rfl, by simp [Thread.next, Thread.set, hrun],
      by simp [Thread.next, Thread.set, hwg], by simp [Thread.next, Thread.set, htc], ?_, ?_⟩
    · cases τ with
      | pred =>
        simpa [Thread.next, Thread.set] using
          noPair64_toSymRegs_set_pred (d := d) hnp
      | bits w =>
        cases w with
        | w64 =>
          dsimp only at hcond
          obtain ⟨zs, hzs⟩ := int_eval s hcond
          obtain ⟨vs, hvs⟩ := opnd_b64_isInt s hpr hbase hnp hzs
          simpa [Thread.next, Thread.set] using
            noPair64_toSymRegs_set_bits (d := d) hnp (fun _ a' b' h => by simp [hvs] at h)
        | w8 | w16 | w32 | w128 =>
          simpa [Thread.next, Thread.set] using
            noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw)
    · intro f32s hf
      cases τ with
      | pred => exact isF32Regs_set_pred hf
      | bits w =>
        cases w with
        | w32 => simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_b32_filter (d := d) hf
        | w8 | w16 | w64 | w128 =>
          simpa [Thread.next, Thread.set, prefixF32Keep] using isF32Regs_set_bits_ne (d := d) (by intro h; cases h) hf
  | noEffect msg =>
    simp only [purePrefixTotal, pureStepInstr, ↓reduceIte, Option.some.injEq] at hpref; subst hpref
    exact ⟨_, rfl, by simp [Thread.next, hrun], by simp [Thread.next, hwg], by simp [Thread.next, htc],
      by simpa [Thread.next] using hnp, fun _ hf => hf⟩
  | _ => simp [purePrefixTotal] at hpref

/-- Operational termination of ANY pure memory-free prefix accepted by `purePrefixTotal`! -/
theorem purePrefixTotal_term {block : Dim3} {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {g₀ : SGridConfig 𝕜 L.nctaid.size E.ntid}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32) (hbsize : block.size < 2 ^ 32)
    (c : Fin L.nctaid.size) (i_th : Fin E.ntid) :
    ∀ {s : Stmt} {pr pr' : PureRegs},
      purePrefixTotal block ps pr s = some pr' →
      TermStmt L g₀ c i_th (gridEnvV L E.ntid c i_th) M₀ pr.toSymRegs s pr'.toSymRegs false
  | .skip, pr, pr', h => by
    simp only [purePrefixTotal, Option.some.injEq] at h; subst h
    exact TermStmt.skip
  | .seq s₁ s₂, pr, pr', h => by
    simp only [purePrefixTotal, Option.bind_eq_some_iff] at h
    obtain ⟨pm, h1, h2⟩ := h
    exact (purePrefixTotal_term hps hL hcluster hbx hby hbz hbsize c i_th h1).seq
      (purePrefixTotal_term hps hL hcluster hbx hby hbz hbsize c i_th h2)
  | .ite _ _ _, _, _, h => by simp [purePrefixTotal] at h
  | .doWhile _ _, _, _, h => by simp [purePrefixTotal] at h
  | .instr gi, pr, pr', h => by
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [purePrefixTotal] at h
    | none =>
      have hpe := purePrefixTotal_eq_pureExecStmt h
      have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
        (fun _ _ hr => by simp [readsFootprint] at hr)
        (fun _ hb => by cases hb)
        (fun _ hg => by cases hg)
      have hpref0 : purePrefixTotal block ps pr (.instr { instr := ins }) = some pr' := h
      have hnot_bra : ∀ tgt, ins ≠ .bra tgt := by
        intro tgt heq; subst heq; simp [purePrefixTotal] at h
      have hnot_ret : ins ≠ .ret := by
        intro heq; subst heq; simp [purePrefixTotal] at h
      have hnot_st : ∀ sp t w a v, ins ≠ .st sp t w a v := by
        intro _ _ _ _ _ heq; subst heq; simp [purePrefixTotal] at h
      have hnot_stv : ∀ sp t w a vs, ins ≠ .stv sp t w a vs := by
        intro _ _ _ _ _ heq; subst heq; simp [purePrefixTotal] at h
      have hbase_eq : pr'.toSymRegs.base = pr.toSymRegs.base := by
        simpa [PureRegs.toSymRegs_base] using pureExecStmt_base hpe
      refine TermStmt.of_symStmt_instr (R_env := readsFootprint (gridEnvV L E.ntid c i_th) M₀ [])
        rfl hnot_bra hnot_ret fun g _ hr hbase hnp hrun hwg htc => ?_
      obtain ⟨th', hex, hstat', hwg', htc', hnp', _⟩ := exec_next_of_prefixInstr hps hL c i_th hr hbase hnp hrun hwg htc hpref0
      have hge : execG (L.cta c.val) i_th.val
          { instr := ins, site := site, order := ord, strong := str, strongScope := scp }
          ((g.cta c).threads i_th).th (g.cta c).sh = .next th' (g.cta c).sh := by
        simp only [execG]
        exact execAccess_of_clean hwg htc hwg' hex
      have hdesc' := symStmt_instr_pure_describesVal hsym hnot_st hnot_stv hr hbase hrun
        (fun _ _ hr' => by simp [readsFootprint] at hr') hge
      exact ⟨th', (g.cta c).sh, hex, hstat', hwg', htc', hdesc',
        baseReadsVal_congr hbase hbase_eq (exec_sharedBase_eq hex), hnp'⟩

/-! ## 6. Total Operational Termination of FA4 `CuBlocksToBatchKernel` -/

/-- Kernel-reducible totality check for all sub-blocks of FA4 `CuBlocksToBatchKernel`
(100% register-allocation-, instruction-scheduling-, and commutativity-invariant). -/
def checkFa4TotalBlocks (ps : List ParamSpec) (cfg : Fa4Regs) : Stmt → Bool
  | .seq sPrefix (.seq
      (.ite _ .skip
        (.seq sInnerPre (.seq
          (.ite _ .skip
            (.seq sLoopInit (.doWhile sLoopBody _)))
          sEpilogue)))
      _) =>
    (purePrefixTotal ⟨128, 1, 1⟩ ps initPureRegs0 sPrefix).isSome &&
    (let ipInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                               (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid)]
     (pureExecBlockTotal { regs := ipInit } sInnerPre).isSome) &&
    (let liInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                               (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, .const 0)]
     (pureExecBlockTotal { regs := liInit } sLoopInit).isSome) &&
    (pureExecBlockTotal { regs := loopPureRegs cfg } sLoopBody).isSome &&
    (pureExecBlockTotal { regs := epiPureRegs cfg } sEpilogue).isSome
  | _ => false

/-- Combined value + operational-termination kernel-reducible checker for FA4 `CuBlocksToBatchKernel`. -/
def checkFa4Total (ps : List ParamSpec) (body : Stmt) : Bool :=
  checkFa4BinSearchBody ps body &&
  match inferFa4Regs ps body with
  | some cfg => checkFa4TotalBlocks ps cfg body
  | none => false

theorem checkFa4BinSearchBody_of_total {ps : List ParamSpec} {body : Stmt}
    (h : checkFa4Total ps body = true) : checkFa4BinSearchBody ps body = true := by
  simp only [checkFa4Total, Bool.and_eq_true] at h; exact h.1

private theorem regsTotal_mkPureRegs {env : Var → Option ℤ}
    {bs : List (Ty × Nat × SymTerm)}
    (hbs : ∀ x ∈ bs, termTotal env x.2.2) :
    regsTotal env (mkPureRegs bs) := by
  unfold mkPureRegs
  have go : ∀ (l : List (Ty × Nat × SymTerm)) (pr : PureRegs),
      regsTotal env pr → (∀ x ∈ l, termTotal env x.2.2) →
      regsTotal env (l.foldl (fun p (x : Ty × Nat × SymTerm) => p.set x.1 x.2.1 x.2.2) pr) := by
    intro l
    induction l with
    | nil => intro pr hpr _; exact hpr
    | cons x rest ih =>
      intro pr hpr hall
      exact ih _ (regsTotal_set hpr (hall x (List.mem_cons_self ..)))
        (fun y hy => hall y (List.mem_cons_of_mem _ hy))
  exact go bs initPureRegs0 ⟨⟨0, rfl⟩, fun _ h => by cases h⟩ hbs

private theorem mkPureRegs_base_eq (bs : List (Ty × Nat × SymTerm)) :
    (mkPureRegs bs).base = .const 0 := by
  unfold mkPureRegs
  have go : ∀ (l : List (Ty × Nat × SymTerm)) (pr : PureRegs), pr.base = .const 0 →
      (l.foldl (fun p (x : Ty × Nat × SymTerm) => p.set x.1 x.2.1 x.2.2) pr).base = .const 0 := by
    intro l
    induction l with
    | nil => intro pr hb; exact hb
    | cons x rest ih => intro pr hb; exact ih _ hb
  exact go bs initPureRegs0 rfl

private theorem evalPureRegs_base_eq (env : Var → Option ℤ) (pr : PureRegs) :
    (evalPureRegs env pr).base = pr.base := rfl

private theorem evalPureRegs_guard_eq (env : Var → Option ℤ) (hinit : ∀ c i, env (.initReg c i) = none)
    (pr : PureRegs) (g : Guard) (z : ℤ) (hz : (pr.guard g).eval env = some z) :
    (evalPureRegs env pr).guard g = .const z := by
  simp only [PureRegs.guard] at hz
  simp only [SymRegs.guard, evalPureRegs_get env hinit]
  cases hg : g.neg with
  | false =>
    simp only [hg, Bool.false_eq_true, ↓reduceIte] at hz ⊢
    rw [hz]
  | true =>
    simp only [hg, ↓reduceIte, pureMk1_eq] at hz ⊢
    have hmk : ∀ t : SymTerm, (SymTerm.mk1 .pnot t).eval env = some z →
        ∃ x : ℤ, t.eval env = some x ∧ 1 - x = z := by
      intro t ht
      have hnot_app : ∀ (u : SymTerm), SymTerm.mk1 .pnot u = .app1 .pnot u →
          (SymTerm.mk1 .pnot u).eval env = some z → ∃ x : ℤ, u.eval env = some x ∧ 1 - x = z := by
        intro u hu htu
        rw [hu] at htu
        simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at htu
        obtain ⟨x, hx, hfx⟩ := htu
        simp only [Fn1.evalIn, Fn1.eval, Option.some.injEq] at hfx
        exact ⟨x, hx, hfx⟩
      cases t with
      | const c =>
        simp only [SymTerm.mk1, Fn1.eval, SymTerm.eval, Option.some.injEq] at ht
        exact ⟨c, rfl, ht⟩
      | unknown => simp [SymTerm.mk1, SymTerm.eval] at ht
      | var v => exact hnot_app _ rfl ht
      | app1 f a =>
        exact hnot_app _ (by cases f <;> simp [SymTerm.mk1, SymTerm.laneHalf, SymTerm.truncOfZext]) ht
      | app2 f a b =>
        exact hnot_app _ (by cases f with
          | ibin op t => cases op <;> simp [SymTerm.mk1, SymTerm.laneHalf, SymTerm.halfOfPack, SymTerm.halfOfOr]
          | _ => simp [SymTerm.mk1, SymTerm.laneHalf, SymTerm.halfOfPack]) ht
      | app3 f a b c =>
        exact hnot_app _ (by cases f <;> simp [SymTerm.mk1, SymTerm.laneHalf]) ht
    obtain ⟨x, hx, h1x⟩ := hmk _ hz
    rw [hx, ← h1x]
    simp [SymTerm.mk1, Fn1.eval]

private theorem noPair64_of_subset {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r₁ r₂ : SymRegs} {rf : RegFile 𝕜}
    (hsub : ∀ (idx : Nat) (z : ℤ), (r₂.get B64 idx).evalVal envV M₀ = some (.int z) →
      ∃ z', (r₁.get B64 idx).evalVal envV M₀ = some (.int z'))
    (hnp : NoPair64 envV M₀ r₁ rf) : NoPair64 envV M₀ r₂ rf := by
  intro x z hz a b
  obtain ⟨z', hz'⟩ := hsub x.idx z hz
  exact hnp x z' hz' a b

private theorem noPair64_mkPureRegs_sub {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    (hinitV : ∀ code idx, envV (.initReg code idx) = none)
    {env : Var → Option ℤ} (hinit : ∀ code idx, env (.initReg code idx) = none)
    {r₁ : SymRegs} {rf : RegFile 𝕜} {pr₂ : PureRegs}
    (hsub : ∀ (idx : Nat) (z : ℤ), (pr₂.get B64 idx).eval env = some z →
      ∃ z', (r₁.get B64 idx).evalVal envV M₀ = some (.int z'))
    (hnp : NoPair64 envV M₀ r₁ rf) : NoPair64 envV M₀ (evalPureRegs env pr₂) rf := by
  refine noPair64_of_subset (fun idx z hz => ?_) hnp
  rw [evalPureRegs_get env hinit] at hz
  cases hv : (pr₂.get B64 idx).eval env with
  | none =>
    rw [hv] at hz; simp [SymTerm.evalVal, hinitV] at hz
  | some z0 =>
    exact hsub idx z0 hv

/-- Strong induction on `hi - lo` proving operational `TermStmt` termination of the FA4 binary-search
`.doWhile` loop directly over `SGridStep L`! -/
theorem termStmt_binSearch_doWhile {m n : Nat} {L : Launch 𝕜} {g₀ : SGridConfig 𝕜 m n}
    {c : Fin m} {i : Fin n} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {B tidIdx : ℕ} {cu : ℕ → ℤ} {cuBase outBase : ℤ} {cfg : Fa4Regs} {sLoopBody : Stmt} {stLB : BlockState}
    {addrT : SymTerm}
    (hinitV : ∀ code idx, envV (.initReg code idx) = none)
    (hreads_ok : ∀ g, Relation.ReflTransGen (SGridStep L) g₀ g →
      ∀ a_r w_r, cuReadSet cuBase B a_r w_r → g.global.load a_r w_r = M₀.load a_r w_r)
    (hrd_ne : cfg.rdCu ≠ cfg.rdOut) (hhi_lo : cfg.rHi ≠ cfg.rLo)
    (hhi_tid : cfg.rHi ≠ cfg.rTid) (hlo_tid : cfg.rLo ≠ cfg.rTid)
    (hpeTot : pureExecBlockTotal { regs := loopPureRegs cfg } sLoopBody = some stLB)
    (hst_none : stLB.st = none)
    (hld_some : stLB.ldAddr = some addrT)
    (hld_chk : isCuLoadAddrTerm vCuBase vHi vLo addrT = true)
    (hcu_eq : stLB.regs.get B64 cfg.rdCu = vCuBase)
    (hout_eq : stLB.regs.get B64 cfg.rdOut = vOutBase)
    (htid_eq : stLB.regs.get B32 cfg.rTid = vTid)
    (hupd : isBinSearchUpdateTerm vHi vLo vTid vCuVal
      (stLB.regs.get B32 cfg.rHi) (stLB.regs.get B32 cfg.rLo) = true)
    (hcond : isLoopCondTerm (stLB.regs.get B32 cfg.rHi) (stLB.regs.get B32 cfg.rLo)
      (stLB.regs.guard cfg.gLoop) = true)
    (h2B : 2 * B ≤ 2 ^ 31) (htid_lt31 : tidIdx < 2 ^ 31)
    (hcu0 : 0 ≤ cuBase) (hcuAlign : cuBase % 4 = 0)
    (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31) :
    ∀ (d : ℕ) (lo hi : ℕ), hi - lo = d → lo < hi → hi ≤ B →
      TermStmt L g₀ c i envV M₀
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 0) (loopPureRegs cfg))
        (.doWhile sLoopBody cfg.gLoop)
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 (TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo hi) 0)
          (epiPureRegs cfg))
        false := by
  intro d
  induction d using Nat.strongRecOn with
  | ind d ih =>
    intro lo hi hd hlt hhiB
    set mid : ℕ := lo + (hi - lo) / 2
    have hmid1_le : mid + 1 ≤ B := by omega
    let bIdx : Fin (B + 1) := ⟨mid + 1, by omega⟩
    set cuV : ℤ := cu (mid + 1)
    let env := mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 cuV
    have hinit : ∀ code idx, env (.initReg code idx) = none := fun _ _ => rfl
    have htot0 : regsTotal env (loopPureRegs cfg) := by
      refine regsTotal_mkPureRegs ?_
      intro x hx
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
      rcases hx with rfl | rfl | rfl | rfl | rfl <;>
        simp [vCuBase, vOutBase, vTid, vHi, vLo, termTotal, env, mkBlockEnv]
    have hcu_b := hcu_bound bIdx
    have hcu_load := hcu_ld bIdx
    dsimp only [bIdx] at hcu_b hcu_load
    have haddr_ev : addrT.eval env = some (cuBase + ((mid + 1 : ℕ) : ℤ) * 4) :=
      eval_isCuLoadAddrTerm hld_chk rfl rfl rfl hlt (by omega) hcu0 (by omega)
    have halign_mid : (cuBase + ((mid + 1 : ℕ) : ℤ) * 4).toNat % 4 = 0 := by omega
    have hbody := (pureExecBlockTotal_term (L := L) (g₀ := g₀) (c := c) (i := i) (envV := envV)
      (M₀ := M₀) (R_env := cuReadSet cuBase B) hinitV hinit hreads_ok hpeTot htot0
      (fun aT _ hsome => by
        rw [hld_some, Option.some.injEq] at hsome; subst hsome
        refine ⟨cuBase + ((mid + 1 : ℕ) : ℤ) * 4, cuV, haddr_ev, by omega, by omega, halign_mid,
          ⟨rfl, bIdx, by dsimp [bIdx]; omega⟩, hcu_load.1, hcu_load.2.1,
          by have := hcu_load.2.2; change cuV < 2 ^ 32; omega, rfl⟩)
      (fun _ _ _ hsome => by rw [hst_none] at hsome; cases hsome)).1
    have hpre_eq : ∀ τ k,
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 0) (loopPureRegs cfg)).get τ k =
        (evalPureRegs env (loopPureRegs cfg)).get τ k := by
      intro τ k
      rw [evalPureRegs_get _ (fun _ _ => rfl), evalPureRegs_get _ hinit]
      unfold loopPureRegs mkPureRegs
      simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet]
      repeat' (split_ifs <;> try rfl)
    have hbody0 : TermStmt L g₀ c i envV M₀
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 0) (loopPureRegs cfg))
        sLoopBody (evalPureRegs env stLB.regs) false :=
      TermStmt.weakenPre (r₁ := evalPureRegs env (loopPureRegs cfg)) rfl
        (fun _ hrf => PureRegs.describesVal_congr hpre_eq hrf)
        (fun _ hnp => noPair64_of_subset (fun idx z hz => ⟨z, by rwa [hpre_eq]⟩) hnp)
        hbody
    -- Evaluate updated `hi'`, `lo'`, and loop guard
    set lo' : ℕ := if cuV ≤ (tidIdx : ℤ) then mid + 1 else lo
    set hi' : ℕ := if cuV ≤ (tidIdx : ℤ) then hi else mid
    have hupd_ev := eval_isBinSearchUpdateTerm (env := env) hupd (lo := lo) (hi := hi) (tidIdx := tidIdx) (cuV := cuV)
      rfl rfl rfl rfl hlt (by omega) (by omega) hcu_load.2.1 hcu_load.2.2
    have hhi'_ev : (stLB.regs.get B32 cfg.rHi).eval env = some (hi' : ℤ) := hupd_ev.1
    have hlo'_ev : (stLB.regs.get B32 cfg.rLo).eval env = some (lo' : ℤ) := hupd_ev.2
    have hcond_ev : (stLB.regs.guard cfg.gLoop).eval env = some (if lo' < hi' then 1 else 0) :=
      eval_isLoopCondTerm hcond hhi'_ev hlo'_ev
        (by by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp only [hc, ↓reduceIte, hi', mid] <;> omega)
        (by by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp only [hc, ↓reduceIte, lo', mid] <;> omega)
    have hguard_val : ((evalPureRegs env stLB.regs).guard cfg.gLoop).evalVal envV M₀ =
        some (.int (if lo' < hi' then 1 else 0)) := by
      rw [evalPureRegs_guard_eq env hinit stLB.regs cfg.gLoop (if lo' < hi' then 1 else 0) hcond_ev]; rfl
    have hstep_eq : TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo hi =
        TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo' hi' := by
      rw [TensorLean.Loop.binSearch]; simp only [hlt, ↓reduceIte]
      by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp [hc, lo', hi', mid, cuV]
    by_cases hcont : lo' < hi'
    · -- Continue loop: `hi' - lo' < hi - lo = d`
      have hlt_d : hi' - lo' < d := by
        by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp only [hc, ↓reduceIte, lo', hi', mid] <;> omega
      have hhi'_le : hi' ≤ B := by
        by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp only [hc, ↓reduceIte, hi', mid] <;> omega
      have hguard1 : ((evalPureRegs env stLB.regs).guard cfg.gLoop).evalVal envV M₀ = some (.int 1) := by
        simpa [hcont] using hguard_val
      have hnext := ih (hi' - lo') hlt_d lo' hi' rfl hcont hhi'_le
      have hnext_pre : TermStmt L g₀ c i envV M₀ (evalPureRegs env stLB.regs) (.doWhile sLoopBody cfg.gLoop)
          (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0
            (TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo' hi') 0) (epiPureRegs cfg)) false := by
        refine TermStmt.weakenPre (by simp [evalPureRegs_base_eq, pureExecBlock_base (pureExecBlockTotal_eq hpeTot)])
          (fun rf hrf => ?_) (fun rf hnp => ?_) hnext
        · intro τ k
          rw [evalPureRegs_get _ (fun _ _ => rfl)]
          have h_cu := hrf B64 cfg.rdCu; rw [evalPureRegs_get env hinit, hcu_eq] at h_cu
          have h_out := hrf B64 cfg.rdOut; rw [evalPureRegs_get env hinit, hout_eq] at h_out
          have h_tid := hrf B32 cfg.rTid; rw [evalPureRegs_get env hinit, htid_eq] at h_tid
          have h_hi := hrf B32 cfg.rHi; rw [evalPureRegs_get env hinit, hhi'_ev] at h_hi
          have h_lo := hrf B32 cfg.rLo; rw [evalPureRegs_get env hinit, hlo'_ev] at h_lo
          cases hv : ((loopPureRegs cfg).get τ k).eval (mkBlockEnv cuBase outBase (B + 1) tidIdx hi' lo' 0 0) with
          | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
          | some z =>
            unfold loopPureRegs mkPureRegs at hv
            simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
            have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
              intro τ₁ τ₂ ht; cases τ₁ with
              | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
              | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
            by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
            · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vLo, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
              subst hv; exact h_lo
            · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
              by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rHi)
              · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vHi, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                subst hv; exact h_hi
              · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
                by_cases h3 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                  simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                  subst hv; exact h_tid
                · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hv
                  by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                  · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyInj hτ
                    simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                    subst hv; exact h_out
                  · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hv
                    by_cases h5 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                    · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyInj hτ
                      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                      subst hv; exact h_cu
                    · simp [h5, List.lookup, SymTerm.eval, mkBlockEnv] at hv
        · refine noPair64_mkPureRegs_sub hinitV (fun _ _ => rfl) (fun idx z hv => ?_) hnp
          unfold loopPureRegs mkPureRegs at hv
          simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
            tyCode, beq_iff_eq, Prod.mk.injEq] at hv
          by_cases h4 : idx = cfg.rdOut
          · subst h4; refine ⟨outBase, ?_⟩
            rw [evalPureRegs_get env hinit, hout_eq]; rfl
          · by_cases h5 : idx = cfg.rdCu
            · subst h5; refine ⟨cuBase, ?_⟩
              rw [evalPureRegs_get env hinit, hcu_eq]; rfl
            · simp [h4, h5, List.lookup, SymTerm.eval, mkBlockEnv] at hv
      rw [hstep_eq]
      exact TermStmt.doWhile_step hguard1 hbody0 hnext_pre
    · -- Exit loop: `lo' = hi'`, `binSearch ... lo hi = lo'`!
      have hguard0 : ((evalPureRegs env stLB.regs).guard cfg.gLoop).evalVal envV M₀ = some (.int 0) := by
        simpa [hcont] using hguard_val
      have hfin_val : TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo hi = lo' := by
        rw [hstep_eq, TensorLean.Loop.binSearch]; simp [hcont]
      rw [hfin_val]
      refine TermStmt.weaken (by simp [evalPureRegs_base_eq, pureExecBlock_base (pureExecBlockTotal_eq hpeTot), epiPureRegs, loopPureRegs, mkPureRegs_base_eq])
        (fun rf hrf => ?_) (fun rf hnp => ?_) (TermStmt.doWhile_base hguard0 hbody0)
      · intro τ k
        rw [evalPureRegs_get _ (fun _ _ => rfl)]
        have h_out := hrf B64 cfg.rdOut; rw [evalPureRegs_get env hinit, hout_eq] at h_out
        have h_tid := hrf B32 cfg.rTid; rw [evalPureRegs_get env hinit, htid_eq] at h_tid
        have h_lo := hrf B32 cfg.rLo; rw [evalPureRegs_get env hinit, hlo'_ev] at h_lo
        cases hv : ((epiPureRegs cfg).get τ k).eval (mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 lo' 0) with
        | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
        | some z =>
          unfold epiPureRegs mkPureRegs at hv
          simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
          have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
            intro τ₁ τ₂ ht; cases τ₁ with
            | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
            | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
          by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
          · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vRes, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
            subst hv; exact h_lo
          · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
            by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
            · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
              subst hv; exact h_tid
            · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
              by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
              · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                subst hv; exact h_out
              · simp [h3, List.lookup, SymTerm.eval, mkBlockEnv] at hv
      · refine noPair64_mkPureRegs_sub hinitV (fun _ _ => rfl) (fun idx z hv => ?_) hnp
        unfold epiPureRegs mkPureRegs at hv
        simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
          tyCode, beq_iff_eq, Prod.mk.injEq] at hv
        by_cases h3 : idx = cfg.rdOut
        · subst h3; refine ⟨outBase, ?_⟩
          rw [evalPureRegs_get env hinit, hout_eq]; rfl
        · simp [h3, List.lookup, SymTerm.eval, mkBlockEnv] at hv

/-- **Master Operational Multi-CTA `SGridStep*` Termination Theorem for FA4 `CuBlocksToBatchKernel`**:
For ANY register-allocated / scheduled PTX `body` passing `checkFa4Total` and `stmtIsNoCollAsync`,
the multi-CTA grid `SGridConfig.init body L regs M₀` reaches a finished state `g_f` (`g_f.Finished`)
in finitely many `SGridStep L` steps — ZERO abstract `SyncBridge` / `NoCircularWait` assumptions! -/
theorem sgrid_fa4BinSearch_terminates {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt}
    {B N : ℕ} {cu : ℕ → ℤ} {cuBase outBase : ℤ}
    {regs : Fin L.nctaid.size → Fin 128 → RegFile 𝕜}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits ⟨128, 1, 1⟩ L)
    (hntidE : E.ntid = 128)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hchkTot : checkFa4Total ps body = true)
    (hnc : stmtIsNoCollAsync body = true)
    (hdisj : MemRead.CellsDisjoint M₀)
    (hM0_le8 : M₀.CellsLe8)
    (hp0  : L.param.load 0 .w64 = some (.int cuBase))
    (hp8  : L.param.load 8 .w32 = some (.int ((B + 1 : ℕ) : ℤ)))
    (hp16 : L.param.load 16 .w64 = some (.int outBase))
    (hp24 : L.param.load 24 .w32 = some (.int (N : ℤ)))
    (h2B  : 2 * B ≤ 2 ^ 31) (hB1_lt : B + 1 < 2 ^ 31)
    (hN_lt : N < 2 ^ 31) (hgx : L.nctaid.x = (N + 127) / 128)
    (hgy : L.nctaid.y = 1) (hgz : L.nctaid.z = 1)
    (hcu0 : 0 ≤ cuBase) (hcuAlign : cuBase % 4 = 0)
    (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31)
    (hout0 : 0 ≤ outBase) (hout_bound : ∀ n : Fin N, outBase + (n.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hAlignOut : outBase % 4 = 0)
    (hDisjCuOut : ∀ (b : Fin (B + 1)) (n : Fin N),
      RangesCellDisjoint M₀ (outBase + (n.val : ℤ) * 4).toNat 4
        (cuBase + (b.val : ℤ) * 4).toNat 4) :
    ∃ g_f : SGridConfig 𝕜 L.nctaid.size 128,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by
  rcases E with ⟨ntidE, paramsE, writesE⟩
  dsimp only at hntidE
  subst hntidE
  have hchk := checkFa4BinSearchBody_of_total hchkTot
  -- 1. Establish `hreads_ok` for ALL reachable `g` from `GridInv.star`!
  let sim : ∀ (c : Fin L.nctaid.size) (i : Fin 128),
      ThreadSim (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c i) body := fun c i =>
    withNoCollAsync hnc
      ((symStmt_fa4BinSearch_body hps hL rfl hcluster hchk hp0 hp8 hp16 hp24
        h2B hB1_lt hN_lt hgx hcu0 hcu_bound hcu_ld hout0 hout_bound c i).choose_spec.toThreadSim
        (PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀))
  let aux : ∀ c : Fin L.nctaid.size,
      CTAAuxSound (L.cta c.val) (gridEnvV L 128 c) M₀ (fun _ => cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c) body (sim c) := fun c =>
    ctaAuxSound_of_noCollAsync hnc fun i =>
      (symStmt_fa4BinSearch_body hps hL rfl hcluster hchk hp0 hp8 hp16 hp24
        h2B hB1_lt hN_lt hgx hcu0 hcu_bound hcu_ld hout0 hout_bound c i).choose_spec.toThreadSim
        (PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀)
  have hrsi : GridReadsSeeInitial M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase)
      (fun _ _ => cuReadSet cuBase B) := by
    intro c i sw aw hsw hw _ _ ar wr hr
    obtain ⟨rfl, b, hb⟩ := hr
    simp only [fa4ThreadWrites] at hsw
    split at hsw <;> simp only [List.mem_singleton, List.not_mem_nil] at hsw
    · subst sw
      have ha := hw.2.1
      simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha
      rename_i hn
      have hd := hDisjCuOut b ⟨_, hn⟩
      dsimp only at hd
      have hread : (cuBase + (b.val : ℤ) * 4).toNat = ar := by omega
      rw [hread, ha, Int.toNat_natCast] at hd
      exact hd
  have hpos_x : ∀ c : Fin L.nctaid.size, (L.nctaid.pos c.val).x = c.val := by
    intro c
    have hlt : c.val < L.nctaid.x := by
      have := c.isLt; simp [Dim3.size, hgy, hgz] at this; exact this
    simp [Dim3.pos, Nat.mod_eq_of_lt hlt]
  have hone : GridOneWriter M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase) := by
    intro c i sw a hs hr c' i' sw' a' hs' hr' hov
    simp only [fa4ThreadWrites] at hs hs'
    split at hs <;> simp only [List.mem_singleton, List.not_mem_nil] at hs
    · split at hs' <;> simp only [List.mem_singleton, List.not_mem_nil] at hs'
      · subst sw; subst sw'
        obtain ⟨_, ha, _⟩ := hr
        obtain ⟨_, ha', _⟩ := hr'
        simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha ha'
        change a < a' + 4 ∧ a' < a + 4 at hov
        exact ⟨by omega, rfl⟩
  have hw8 : ∀ c i, ∀ sw ∈ fa4ThreadWrites L B N cu outBase c i, sw.width.bytes ≤ 8 := by
    intro c i sw hsw
    dsimp only [fa4ThreadWrites] at hsw
    split_ifs at hsw
    · rw [List.mem_singleton] at hsw; subst hsw; exact (by decide : 4 ≤ 8)
    · cases hsw
  have hinv0 : GridInv L M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase)
      (fun _ _ => cuReadSet cuBase B) body sim aux (SGridConfig.init body L regs M₀) :=
    GridInv.init regs hdisj hM0_le8 hrsi
  have hreads_ok : ∀ (c : Fin L.nctaid.size) (i : Fin 128) (g : SGridConfig 𝕜 L.nctaid.size 128),
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g →
      ∀ a_r w_r, cuReadSet cuBase B a_r w_r → g.global.load a_r w_r = M₀.load a_r w_r := by
    intro c i g hreach a_r w_r hr
    obtain ⟨_, _, _, hmemInv⟩ := hinv0.star hone hw8 hreach
    exact hmemInv.readsEq c i a_r w_r hr
  -- 2. Apply `sgrid_terminates_of_threadTerm`!
  refine sgrid_terminates_of_threadTerm (envV := gridEnvV L 128) (M₀ := M₀)
    (fun _ _ _ _ => rfl)
    (fun c i => by
      have h0 := PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀ (regs c i)
      refine ⟨h0.1, ?_⟩
      simpa [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init,
        Launch.sharedBase, Launch.cta, Launch.clustered, hcluster, Dim3.size, SymRegs.BaseReadsVal,
        PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0,
        PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0] using h0.2)
    fun c i => ?_
  -- 3. Unpack `checkFa4Total` and build `TermStmt` for thread `(c, i)`!
  simp only [checkFa4Total, checkFa4BinSearchBody, Bool.and_eq_true] at hchkTot
  obtain ⟨hchkBody, htotBlk⟩ := hchkTot
  cases hinf : inferFa4Regs ps body with
  | none => rw [hinf] at hchkBody; cases hchkBody
  | some cfg =>
    rw [hinf] at hchkBody htotBlk
    dsimp only [checkFa4WithRegs] at hchkBody
    dsimp only [checkFa4TotalBlocks] at htotBlk
    split at hchkBody
    · rename_i sPrefix gOob sInnerPre gEmpty sLoopInit sLoopBody gLoop sEpilogue sRet
      dsimp only at htotBlk
      simp only [Bool.and_eq_true, guardEq_iff, bne_iff_ne] at hchkBody htotBlk
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hrd_ne⟩, hhi_lo⟩, hhi_tid⟩, hlo_tid⟩, hcs_tid⟩, hcs_lo⟩, hRet⟩,
        hPre⟩, hIP⟩, hLI⟩, hLB⟩, hEpi⟩ := hchkBody
      obtain ⟨⟨⟨⟨hPreT, hIPT⟩, hLIT⟩, hLBT⟩, hEpiT⟩ := htotBlk
      cases sRet with
      | instr giRet =>
        rcases giRet with ⟨gdRet, insRet, retSite, retOrder, retStrong, retScope⟩
        cases gdRet with
        | some _ => simp [isRetStmt] at hRet
        | none =>
          cases insRet with
          | ret =>
            have hinitV : ∀ code idx, (gridEnvV L 128 c i) (.initReg code idx) = none := fun _ _ => rfl
            -- Unpack `purePrefixTotal` on `sPrefix`
            obtain ⟨prPre, hpref_eq⟩ := Option.isSome_iff_exists.mp hPreT
            have hpePre := purePrefixTotal_eq_pureExecStmt hpref_eq
            rw [hpePre] at hPre
            simp only [Bool.and_eq_true, symTermEq_iff] at hPre
            obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, _⟩, _⟩, _⟩, hPre_cs⟩, hPre_cu⟩, hPre_out⟩, hPre_tid⟩, hPre_oob⟩ := hPre
            let body0 : Stmt :=
              .seq sPrefix (.seq
                (.ite cfg.gOob .skip
                  (.seq sInnerPre (.seq
                    (.ite cfg.gEmpty .skip
                      (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop)))
                    sEpilogue)))
                (.instr { instr := .ret, site := retSite, order := retOrder, strong := retStrong, strongScope := retScope }))
            have hterm_pre : TermStmt L (SGridConfig.init body0 L regs M₀) c i (gridEnvV L 128 c i) M₀
                PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0 sPrefix prPre.toSymRegs false := by
              have hpt := purePrefixTotal_term (M₀ := M₀) (g₀ := SGridConfig.init body0 L regs M₀) hps hL hcluster
                (by decide) (by decide) (by decide) (by decide) c i hpref_eq
              simpa [PureRegs.toSymRegs_init] using hpt
            -- Evaluate prefix outputs in `gridEnvV L 128 c i`
            have hcx_lt_x : (L.nctaid.pos c.val).x < L.nctaid.x := by
              have hlt := c.isLt
              simp only [Dim3.size, hgy, hgz] at hlt
              simp only [Dim3.pos]
              exact Nat.mod_lt c.val (by omega)
            have hcx_lt : (L.nctaid.pos c.val).x < 2 ^ 24 := by
              rw [hgx] at hcx_lt_x; omega
            set tidIdx : ℕ := (L.nctaid.pos c.val).x * 128 + i.val
            have htid_lt31 : tidIdx < 2 ^ 31 := by
              have hi := i.isLt
              rw [hgx] at hcx_lt_x; omega
            have htid_ev : (prPre.get B32 cfg.rTid).evalVal (gridEnvV L 128 c i) M₀ = some (.int (tidIdx : ℤ)) :=
              evalVal_isFa4TidxTerm hPre_tid hcluster c i hcx_lt
            have hp24_ev : (SymTerm.var (.param 24 .w32)).evalVal (gridEnvV L 128 c i) M₀ = some (.int (N : ℤ)) := by
              simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp24
            have hgOob_ev : (prPre.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ =
                some (.int (if N ≤ tidIdx then 1 else 0)) := by
              rw [prPre.toSymRegs_guard]
              exact evalVal_isOobGuardTerm hPre_oob hp24_ev htid_ev hN_lt htid_lt31
            have hret_term : ∀ rFin, TermStmt L (SGridConfig.init body0 L regs M₀) c i (gridEnvV L 128 c i) M₀
                rFin (.instr { instr := .ret, site := retSite, order := retOrder, strong := retStrong, strongScope := retScope })
                rFin true := fun rFin => TermStmt.instr_ret rfl rfl
            by_cases hltN : tidIdx < N
            · -- Active thread (`tidIdx < N`)
              have hgOob0 : (prPre.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ = some (.int 0) := by
                simpa [Nat.not_le_of_lt hltN] using hgOob_ev
              let envBase := mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 0 0
              have hinitBase : ∀ code idx, envBase (.initReg code idx) = none := fun _ _ => rfl
              let ipInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                                        (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid)]
              -- Unpack `sInnerPre`
              obtain ⟨stIP, hpeIPT⟩ := Option.isSome_iff_exists.mp hIPT
              have hpeIP := pureExecBlockTotal_eq hpeIPT
              rw [hpeIP] at hIP
              simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hIP
              obtain ⟨⟨⟨⟨⟨⟨⟨hIP_ld, hIP_st⟩, hIP_cs⟩, hIP_cu⟩, hIP_out⟩, hIP_tid⟩, hIP_lo⟩, hIP_empty⟩ := hIP
              have htotIP : regsTotal envBase ipInit := by
                refine regsTotal_mkPureRegs fun x hx => ?_
                simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
                rcases hx with rfl | rfl | rfl | rfl <;>
                  simp [vB1, vCuBase, vOutBase, vTid, termTotal, envBase, mkBlockEnv]
              have htermIP_raw := (pureExecBlockTotal_term (L := L) (g₀ := SGridConfig.init body0 L regs M₀)
                (c := c) (i := i) (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                hinitV hinitBase (hreads_ok c i) hpeIPT htotIP
                (fun _ _ h => by rw [hIP_ld] at h; cases h)
                (fun _ _ _ h => by rw [hIP_st] at h; cases h)).1
              have htermIP : TermStmt L (SGridConfig.init body0 L regs M₀) c i (gridEnvV L 128 c i) M₀
                  prPre.toSymRegs sInnerPre (evalPureRegs envBase stIP.regs) false := by
                refine TermStmt.weakenPre (by rw [evalPureRegs_base_eq, mkPureRegs_base_eq, prPre.toSymRegs_base, pureExecStmt_base hpePre]; rfl)
                  (fun rf hrf => ?_) (fun rf hnp => ?_) htermIP_raw
                · intro τ k
                  rw [evalPureRegs_get envBase hinitBase]
                  have h_cs : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const ((B + 1 : ℕ) : ℤ)) (rf.get ⟨cfg.rCuShape⟩) := by
                    have h1 := hrf B32 cfg.rCuShape
                    rw [prPre.toSymRegs_get, hPre_cs] at h1
                    exact readsVal_to_const (Or.inl rfl) (by simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp8) h1
                  have h_cu : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const cuBase) (rf.get ⟨cfg.rdCu⟩) := by
                    have h1 := hrf B64 cfg.rdCu
                    rw [prPre.toSymRegs_get, hPre_cu] at h1
                    exact readsVal_to_const (Or.inr rfl) (by simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp0) h1
                  have h_out : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
                    have h1 := hrf B64 cfg.rdOut
                    rw [prPre.toSymRegs_get, hPre_out] at h1
                    exact readsVal_to_const (Or.inr rfl) (by simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp16) h1
                  have h_tid : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
                    have h1 := hrf B32 cfg.rTid
                    rw [prPre.toSymRegs_get] at h1
                    exact readsVal_to_const (Or.inl rfl) htid_ev h1
                  cases hv : (ipInit.get τ k).eval envBase with
                  | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
                  | some z =>
                    unfold ipInit mkPureRegs at hv
                    simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
                    have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
                      intro τ₁ τ₂ ht; cases τ₁ with
                      | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
                      | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
                    by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                    · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
                      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                      subst hv; exact h_tid
                    · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
                      by_cases h2 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                      · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
                        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                        subst hv; exact h_out
                      · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
                        by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                        · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                          subst hv; exact h_cu
                        · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hv
                          by_cases h4 : (tyCode τ, k) == (tyCode B32, cfg.rCuShape)
                          · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyInj hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vB1, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                            subst hv; exact h_cs
                          · simp [h4, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hv
                · refine noPair64_mkPureRegs_sub hinitV hinitBase (fun idx z hv => ?_) hnp
                  unfold ipInit mkPureRegs at hv
                  simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
                    tyCode, beq_iff_eq, Prod.mk.injEq] at hv
                  by_cases h2 : idx = cfg.rdOut
                  · subst h2; refine ⟨outBase, ?_⟩
                    rw [prPre.toSymRegs_get, hPre_out]
                    simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp16
                  · by_cases h3 : idx = cfg.rdCu
                    · subst h3; refine ⟨cuBase, ?_⟩
                      rw [prPre.toSymRegs_get, hPre_cu]
                      simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp0
                    · simp [h2, h3, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hv
              -- Evaluate `gEmpty` guard
              have hgEmpty_z : (stIP.regs.guard cfg.gEmpty).eval envBase = some (if B = 0 then 1 else 0) :=
                eval_isEmptyGuardTerm hIP_empty rfl (by omega)
              have hgEmpty_val : ((evalPureRegs envBase stIP.regs).guard cfg.gEmpty).evalVal (gridEnvV L 128 c i) M₀ =
                  some (.int (if B = 0 then 1 else 0)) := by
                rw [evalPureRegs_guard_eq envBase hinitBase stIP.regs cfg.gEmpty _ hgEmpty_z]; rfl
              set resVal : ℕ := TensorLean.Loop.binSearch cu (tidIdx : ℤ) 0 B
              let envEpi := mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 resVal 0
              have hinitEpi : ∀ code idx, envEpi (.initReg code idx) = none := fun _ _ => rfl
              -- Inner `.ite gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody gLoop))`
              have hterm_innerIte : TermStmt L (SGridConfig.init body0 L regs M₀) c i (gridEnvV L 128 c i) M₀
                  (evalPureRegs envBase stIP.regs)
                  (.ite cfg.gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop)))
                  (evalPureRegs envEpi (epiPureRegs cfg)) false := by
                by_cases hB0 : B = 0
                · have hres0 : resVal = 0 := by simp [resVal, hB0, TensorLean.Loop.binSearch]
                  have hgE1 : ((evalPureRegs envBase stIP.regs).guard cfg.gEmpty).evalVal (gridEnvV L 128 c i) M₀ = some (.int 1) := by
                    simpa [hB0] using hgEmpty_val
                  refine TermStmt.ite_true hgE1 (TermStmt.weaken
                    (by simp [evalPureRegs_base_eq, pureExecBlock_base hpeIP, epiPureRegs, mkPureRegs_base_eq])
                    (fun rf hrf => ?_) (fun rf hnp => ?_) TermStmt.skip)
                  · intro τ k
                    rw [evalPureRegs_get envEpi hinitEpi]
                    have h_out := hrf B64 cfg.rdOut; rw [evalPureRegs_get envBase hinitBase, hIP_out] at h_out
                    have h_tid := hrf B32 cfg.rTid; rw [evalPureRegs_get envBase hinitBase, hIP_tid] at h_tid
                    have h_lo := hrf B32 cfg.rLo; rw [evalPureRegs_get envBase hinitBase, hIP_lo] at h_lo
                    cases hv : ((epiPureRegs cfg).get τ k).eval envEpi with
                    | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
                    | some z =>
                      unfold epiPureRegs mkPureRegs at hv
                      simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
                      have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
                        intro τ₁ τ₂ ht; cases τ₁ with
                        | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
                        | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
                      by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                      · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
                        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vRes, SymTerm.eval, envEpi, mkBlockEnv, hres0, Option.some.injEq] at hv
                        subst hv; exact h_lo
                      · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
                        by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                        · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envEpi, mkBlockEnv, Option.some.injEq] at hv
                          subst hv; exact h_tid
                        · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
                          by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                          · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envEpi, mkBlockEnv, Option.some.injEq] at hv
                            subst hv; exact h_out
                          · simp [h3, List.lookup, SymTerm.eval, envEpi, mkBlockEnv] at hv
                  · refine noPair64_mkPureRegs_sub hinitV hinitEpi (fun idx z hv => ?_) hnp
                    unfold epiPureRegs mkPureRegs at hv
                    simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
                      tyCode, beq_iff_eq, Prod.mk.injEq] at hv
                    by_cases h3 : idx = cfg.rdOut
                    · subst h3; refine ⟨outBase, ?_⟩
                      rw [evalPureRegs_get envBase hinitBase, hIP_out]; rfl
                    · simp [h3, List.lookup, SymTerm.eval, envEpi, mkBlockEnv] at hv
                · have hBpos : 0 < B := Nat.pos_of_ne_zero hB0
                  have hgE0 : ((evalPureRegs envBase stIP.regs).guard cfg.gEmpty).evalVal (gridEnvV L 128 c i) M₀ = some (.int 0) := by
                    simpa [hB0] using hgEmpty_val
                  -- Unpack `sLoopInit`
                  let liInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                                            (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, .const 0)]
                  obtain ⟨stLI, hpeLIT⟩ := Option.isSome_iff_exists.mp hLIT
                  have hpeLI := pureExecBlockTotal_eq hpeLIT
                  rw [hpeLI] at hLI
                  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hLI
                  obtain ⟨⟨⟨⟨⟨⟨hLI_ld, hLI_st⟩, hLI_cu⟩, hLI_out⟩, hLI_tid⟩, hLI_hi⟩, hLI_lo⟩ := hLI
                  have htotLI : regsTotal envBase liInit := by
                    refine regsTotal_mkPureRegs fun x hx => ?_
                    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
                    rcases hx with rfl | rfl | rfl | rfl | rfl <;>
                      simp [vB1, vCuBase, vOutBase, vTid, termTotal, envBase, mkBlockEnv]
                  have htermLI_raw := (pureExecBlockTotal_term (L := L) (g₀ := SGridConfig.init body0 L regs M₀)
                    (c := c) (i := i) (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                    hinitV hinitBase (hreads_ok c i) hpeLIT htotLI
                    (fun _ _ h => by rw [hLI_ld] at h; cases h)
                    (fun _ _ _ h => by rw [hLI_st] at h; cases h)).1
                  have hhi_ev : (stLI.regs.get B32 cfg.rHi).eval envBase = some (B : ℤ) :=
                    eval_isBMinusOneTerm hLI_hi rfl (by omega)
                  have htermLI : TermStmt L (SGridConfig.init body0 L regs M₀) c i (gridEnvV L 128 c i) M₀
                      (evalPureRegs envBase stIP.regs) sLoopInit
                      (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx B 0 0 0) (loopPureRegs cfg)) false := by
                    refine TermStmt.weakenPre
                      (by rw [evalPureRegs_base_eq, evalPureRegs_base_eq, pureExecBlock_base hpeIP, mkPureRegs_base_eq, mkPureRegs_base_eq])
                      (fun rf hrf => ?_) (fun rf hnp => ?_)
                      (TermStmt.weaken
                        (by simp [evalPureRegs_base_eq, pureExecBlock_base hpeLI, loopPureRegs, mkPureRegs_base_eq])
                        (fun rf hrf => ?_) (fun rf hnp => ?_) htermLI_raw)
                    · intro τ k
                      rw [evalPureRegs_get envBase hinitBase]
                      have h_cs := hrf B32 cfg.rCuShape; rw [evalPureRegs_get envBase hinitBase, hIP_cs] at h_cs
                      have h_cu := hrf B64 cfg.rdCu; rw [evalPureRegs_get envBase hinitBase, hIP_cu] at h_cu
                      have h_out := hrf B64 cfg.rdOut; rw [evalPureRegs_get envBase hinitBase, hIP_out] at h_out
                      have h_tid := hrf B32 cfg.rTid; rw [evalPureRegs_get envBase hinitBase, hIP_tid] at h_tid
                      have h_lo := hrf B32 cfg.rLo; rw [evalPureRegs_get envBase hinitBase, hIP_lo] at h_lo
                      cases hv : (liInit.get τ k).eval envBase with
                      | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
                      | some z =>
                        unfold liInit mkPureRegs at hv
                        simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
                        have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
                          intro τ₁ τ₂ ht; cases τ₁ with
                          | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
                          | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
                        by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                        · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, SymTerm.eval, Option.some.injEq] at hv
                          subst hv; exact h_lo
                        · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
                          by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                          · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                            subst hv; exact h_tid
                          · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
                            by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                            · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                              subst hv; exact h_out
                            · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hv
                              by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                              · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyInj hτ
                                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                                subst hv; exact h_cu
                              · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hv
                                by_cases h5 : (tyCode τ, k) == (tyCode B32, cfg.rCuShape)
                                · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyInj hτ
                                  simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vB1, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hv
                                  subst hv; exact h_cs
                                · simp [h5, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hv
                    · refine noPair64_mkPureRegs_sub hinitV hinitBase (fun idx z hv => ?_) hnp
                      unfold liInit mkPureRegs at hv
                      simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
                        tyCode, beq_iff_eq, Prod.mk.injEq] at hv
                      by_cases h3 : idx = cfg.rdOut
                      · subst h3; refine ⟨outBase, ?_⟩
                        rw [evalPureRegs_get envBase hinitBase, hIP_out]; rfl
                      · by_cases h4 : idx = cfg.rdCu
                        · subst h4; refine ⟨cuBase, ?_⟩
                          rw [evalPureRegs_get envBase hinitBase, hIP_cu]; rfl
                        · simp [h3, h4, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hv
                    · intro τ k
                      rw [evalPureRegs_get _ (fun _ _ => rfl)]
                      have h_cu := hrf B64 cfg.rdCu; rw [evalPureRegs_get envBase hinitBase, hLI_cu] at h_cu
                      have h_out := hrf B64 cfg.rdOut; rw [evalPureRegs_get envBase hinitBase, hLI_out] at h_out
                      have h_tid := hrf B32 cfg.rTid; rw [evalPureRegs_get envBase hinitBase, hLI_tid] at h_tid
                      have h_hi := hrf B32 cfg.rHi; rw [evalPureRegs_get envBase hinitBase, hhi_ev] at h_hi
                      have h_lo := hrf B32 cfg.rLo; rw [evalPureRegs_get envBase hinitBase, hLI_lo] at h_lo
                      cases hv : ((loopPureRegs cfg).get τ k).eval (mkBlockEnv cuBase outBase (B + 1) tidIdx B 0 0 0) with
                      | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
                      | some z =>
                        unfold loopPureRegs mkPureRegs at hv
                        simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hv
                        have tyInj : ∀ {τ₁ τ₂ : Ty}, tyCode τ₁ = tyCode τ₂ → τ₁ = τ₂ := by
                          intro τ₁ τ₂ ht; cases τ₁ with
                          | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at ht
                          | bits w₁ => cases τ₂ with | pred => cases w₁ <;> simp [tyCode] at ht | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at ht ⊢
                        by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                        · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyInj hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vLo, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                          subst hv; exact h_lo
                        · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hv
                          by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rHi)
                          · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyInj hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vHi, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                            subst hv; exact h_hi
                          · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hv
                            by_cases h3 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                            · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyInj hτ
                              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                              subst hv; exact h_tid
                            · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hv
                              by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                              · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyInj hτ
                                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                                subst hv; exact h_out
                              · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hv
                                by_cases h5 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                                · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyInj hτ
                                  simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hv
                                  subst hv; exact h_cu
                                · simp [h5, List.lookup, SymTerm.eval, mkBlockEnv] at hv
                    · refine noPair64_mkPureRegs_sub hinitV (fun _ _ => rfl) (fun idx z hv => ?_) hnp
                      unfold loopPureRegs mkPureRegs at hv
                      simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet,
                        tyCode, beq_iff_eq, Prod.mk.injEq] at hv
                      by_cases h4 : idx = cfg.rdOut
                      · subst h4; refine ⟨outBase, ?_⟩
                        rw [evalPureRegs_get envBase hinitBase, hLI_out]; rfl
                      · by_cases h5 : idx = cfg.rdCu
                        · subst h5; refine ⟨cuBase, ?_⟩
                          rw [evalPureRegs_get envBase hinitBase, hLI_cu]; rfl
                        · simp [h4, h5, List.lookup, SymTerm.eval, mkBlockEnv] at hv
                  -- Unpack `sLoopBody` and run `.doWhile` termination induction!
                  obtain ⟨stLB, hpeLBT⟩ := Option.isSome_iff_exists.mp hLBT
                  have hpeLB := pureExecBlockTotal_eq hpeLBT
                  unfold loopPureRegs at hpeLB
                  rw [hpeLB] at hLB
                  simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hLB
                  obtain ⟨⟨⟨⟨⟨⟨hLB_st, hLB_ld⟩, hLB_cu⟩, hLB_out⟩, hLB_tid⟩, hLB_upd⟩, hLB_cond⟩ := hLB
                  cases hld_opt : stLB.ldAddr with
                  | none => rw [hld_opt] at hLB_ld; cases hLB_ld
                  | some addrT =>
                    rw [hld_opt] at hLB_ld
                    have hdw := termStmt_binSearch_doWhile (L := L) (g₀ := SGridConfig.init body0 L regs M₀)
                      (c := c) (i := i) (envV := gridEnvV L 128 c i) (M₀ := M₀) (outBase := outBase)
                      hinitV (hreads_ok c i) hrd_ne hhi_lo hhi_tid hlo_tid
                      hpeLBT hLB_st hld_opt hLB_ld hLB_cu hLB_out hLB_tid hLB_upd hLB_cond
                      h2B htid_lt31 hcu0 hcuAlign hcu_bound hcu_ld B 0 B rfl hBpos (le_refl B)
                    exact TermStmt.ite_false hgE0 (htermLI.seq hdw)
              -- Unpack `sEpilogue`
              obtain ⟨stEpi, hpeEpiT⟩ := Option.isSome_iff_exists.mp hEpiT
              have hpeEpi := pureExecBlockTotal_eq hpeEpiT
              unfold epiPureRegs at hpeEpi
              rw [hpeEpi] at hEpi
              simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hEpi
              obtain ⟨hEpi_ld, hEpi_st⟩ := hEpi
              cases hst_opt : stEpi.st with
              | none => rw [hst_opt] at hEpi_st; cases hEpi_st
              | some stPair =>
                rcases stPair with ⟨outAddrT, outValT⟩
                rw [hst_opt] at hEpi_st
                simp only [Bool.and_eq_true, symTermEq_iff] at hEpi_st
                obtain ⟨hOutAddr, rfl⟩ := hEpi_st
                have hout_b : outBase + (tidIdx : ℤ) * 4 + 4 ≤ 2 ^ 64 := hout_bound ⟨tidIdx, hltN⟩
                have hOutAddr_ev : outAddrT.eval envEpi = some (outBase + (tidIdx : ℤ) * 4) :=
                  eval_isBasePlusMul4 hOutAddr rfl
                    (fun u hu => by rw [symTermEq_iff] at hu; subst hu; rfl)
                    (by omega) hout0 (by omega)
                have htotEpi : regsTotal envEpi (epiPureRegs cfg) := by
                  refine regsTotal_mkPureRegs fun x hx => ?_
                  simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
                  rcases hx with rfl | rfl | rfl <;>
                    simp [vOutBase, vTid, vRes, termTotal, envEpi, mkBlockEnv]
                have htermEpi := (pureExecBlockTotal_term (L := L) (g₀ := SGridConfig.init body0 L regs M₀)
                  (c := c) (i := i) (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                  hinitV hinitEpi (hreads_ok c i) hpeEpiT htotEpi
                  (fun _ _ h => by rw [hEpi_ld] at h; cases h)
                  (fun aT vT _ hp => by
                    rw [hst_opt, Option.some.injEq, Prod.mk.injEq] at hp
                    obtain ⟨rfl, rfl⟩ := hp
                    exact ⟨outBase + (tidIdx : ℤ) * 4, (resVal : ℤ), hOutAddr_ev, by omega, by omega, by omega, rfl⟩)).1
                have hterm_inner := htermIP.seq (hterm_innerIte.seq htermEpi)
                have hterm_ite1 := TermStmt.ite_false (s₁ := .skip) hgOob0 hterm_inner
                exact ⟨_, true, hterm_pre.seq (hterm_ite1.seq (hret_term _))⟩
            · -- Inactive thread (`N ≤ tidIdx`): skips inner body and executes `ret`!
              have hgOob1 : (prPre.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ = some (.int 1) := by
                simpa [Nat.le_of_not_gt hltN] using hgOob_ev
              have hterm_ite1 := TermStmt.ite_true
                (L := L) (g₀ := SGridConfig.init body0 L regs M₀) (c := c) (i := i)
                (s₂ := .seq sInnerPre (.seq (.ite cfg.gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop))) sEpilogue))
                hgOob1 (TermStmt.skip (L := L) (g₀ := SGridConfig.init body0 L regs M₀) (c := c) (i := i) (r := prPre.toSymRegs))
              exact ⟨_, true, hterm_pre.seq (hterm_ite1.seq (hret_term _))⟩
          | _ => simp [isRetStmt] at hRet
      | _ => simp [isRetStmt] at hRet
    · cases hchkBody

/-! ## 7. Operational `SGridStep*` Termination for Loop-Free FP32 Kernels
(`vec_add`, `scale_bias`, `scalar_axpy`, etc.) -/

/-- Output of `pureSimpleF32Total`: symbolic post-registers, known-FP32 B32 register indices,
guarded global read addresses, guarded global write addresses, and exit flag. -/
structure SimpleF32Res where
  regs   : PureRegs
  f32s   : List Nat
  reads  : List (SymTerm × SymTerm)
  writes : List (SymTerm × SymTerm)
  exited : Bool
  deriving Repr

private def f32OpndOk (f32s : List Nat) : Operand B32 → Bool
  | .reg r => f32s.contains r.idx
  | _ => false

/-- Kernel-reducible operational totality checker for loop-free, barrier-free FP32 kernels
(covers `vec_add`, `scale_bias`, `scalar_axpy`, and any straight-line / `.ite` / `.ret` FP32 PTX). -/
def pureSimpleF32Total (block : Dim3) (ps : List ParamSpec) (gd : SymTerm) (pr : PureRegs)
    (f32s : List Nat) : Stmt → Option SimpleF32Res
  | .skip => some ⟨pr, f32s, [], [], false⟩
  | .seq s₁ s₂ =>
    match pureSimpleF32Total block ps gd pr f32s s₁ with
    | some ⟨pr1, f1, r1, w1, false⟩ =>
      match pureSimpleF32Total block ps gd pr1 f1 s₂ with
      | some ⟨pr2, f2, r2, w2, e2⟩ =>
        if !w1.isEmpty && !r2.isEmpty then none
        else some ⟨pr2, f2, r1 ++ r2, w1 ++ w2, e2⟩
      | none => none
    | _ => none
  | .ite g s₁ s₂ =>
    if isTotalPred (paramSpecIntVar ps) (pr.guard g) then
      let gd1 := .app2 (.pbin .and) gd (pr.guard g)
      let gd2 := .app2 (.pbin .and) gd (.app1 .pnot (pr.guard g))
      match pureSimpleF32Total block ps gd1 pr f32s s₁, pureSimpleF32Total block ps gd2 pr f32s s₂ with
      | some ⟨_, _, r1, w1, e1⟩, some ⟨_, _, r2, w2, e2⟩ =>
        if e1 == e2 then some ⟨initPureRegs0, [], r1 ++ r2, w1 ++ w2, e1⟩ else none
      | _, _ => none
    else none
  | .instr { guard := none, instr := ins, .. } =>
    let defV := paramSpecIntVar ps
    match ins with
    | .ret => some ⟨pr, f32s, [], [], true⟩
    | .ld .param t .w32 d (.imm off) =>
      if t.width == .w32 && decide (0 ≤ off ∧ off < 2 ^ 64) && (off.toNat % 4 == 0) &&
         paramSpecHas ps off.toNat .w32 then
        match pureStepInstr block ps pr ins with
        | some (pr', []) =>
          let isF32 := ps.any fun p => p.1 == off.toNat && p.2.1 == .w32 && !p.2.2
          let f' := if isF32 then d.idx :: f32s else f32s.filter (· != d.idx)
          some ⟨pr', f', [], [], false⟩
        | _ => none
      else none
    | .ld .global t .w32 d a =>
      match a with
      | .reg _ _ | .imm _ =>
        if t.width == .w32 && isTotalInt defV (pr.addr a) then
          match pureStepInstr block ps pr ins with
          | some (pr', [_]) => some ⟨pr', d.idx :: f32s, [(gd, pr.addr a)], [], false⟩
          | _ => none
        else none
      | _ => none
    | .st .global t .w32 a _ =>
      match a with
      | .reg _ _ | .imm _ =>
        if t.width == .w32 && isTotalInt defV (pr.addr a) then
          some ⟨pr, f32s, [], [(gd, pr.addr a)], false⟩
        else none
      | _ => none
    | .fbin op _ .f32 d a b =>
      if (op == .add || op == .sub || op == .mul) && f32OpndOk f32s a && f32OpndOk f32s b then
        match pureStepInstr block ps pr ins with
        | some (pr', []) => some ⟨pr', d.idx :: f32s, [], [], false⟩
        | _ => none
      else none
    | .ffma _ .f32 d a b c =>
      if f32OpndOk f32s a && f32OpndOk f32s b && f32OpndOk f32s c then
        match pureStepInstr block ps pr ins with
        | some (pr', []) => some ⟨pr', d.idx :: f32s, [], [], false⟩
        | _ => none
      else none
    | _ =>
      match purePrefixTotal block ps pr (.instr { instr := ins }) with
      | some pr' => some ⟨pr', prefixF32Keep ins f32s, [], [], false⟩
      | none => none
  | _ => none

private theorem isTotalInt_of_mk2_add64_const {defInt : Var → Bool} {t : SymTerm} {off : ℤ}
    (hoff : off ≠ 0)
    (h : isTotalInt defInt (SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) t (.const off)) = true) :
    isTotalInt defInt t = true := by
  cases t with
  | const _ => rfl
  | unknown =>
    rw [← pureMk2_eq] at h
    cases off with
    | ofNat n =>
      cases n with
      | zero => exact absurd rfl hoff
      | succ _ => simp only [pureMk2, isUnknownTerm] at h; split_ifs at h <;> simp [isTotalInt] at h
    | negSucc _ => simp only [pureMk2, isUnknownTerm] at h; split_ifs at h <;> simp [isTotalInt] at h
  | var _ | app1 _ _ | app2 _ _ _ | app3 _ _ _ _ =>
    have hnot_c : ∀ u : SymTerm, isUnknownTerm u = false → (∀ c, u ≠ .const c) →
        pureMk2 (.ibin .add ⟨.b, .w64⟩) u (.const off) = .app2 (.ibin .add ⟨.b, .w64⟩) u (.const off) := by
      intro u hu hnc
      cases u with
      | const c => exact absurd rfl (hnc c)
      | unknown => simp [isUnknownTerm] at hu
      | var _ | app1 _ _ | app2 _ _ _ | app3 _ _ _ _ =>
        cases off with
        | ofNat n =>
          cases n with
          | zero => exact absurd rfl hoff
          | succ _ => rfl
        | negSucc _ => rfl
    rw [← pureMk2_eq] at h
    rw [hnot_c _ rfl (fun _ hc => by cases hc)] at h
    unfold isTotalInt at h
    simp only [Bool.and_eq_true] at h
    exact h.1.2

private theorem evalVal_mk2_add64_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {t : SymTerm} {off addr b : ℤ} (hoff : off ≠ 0)
    (hb : t.evalVal envV M₀ = some (.int b))
    (h : (SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) t (.const off)).evalVal envV M₀ = some (.int addr)) :
    (b + off) % 2 ^ 64 = addr := by
  by_cases hu : isUnknownTerm t = true
  · cases t with
    | unknown => simp [SymTerm.evalVal] at hb
    | _ => simp [isUnknownTerm] at hu
  · by_cases hc : ∃ c, t = .const c
    · obtain ⟨c, rfl⟩ := hc
      simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at hb; subst hb
      simp only [SymTerm.mk2, Fn2.eval, IBin.eval, ITy.read, Width.bits, Option.map_some,
        SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at h
      exact h
    · have hnot_c : pureMk2 (.ibin .add ⟨.b, .w64⟩) t (.const off) =
          .app2 (.ibin .add ⟨.b, .w64⟩) t (.const off) := by
        cases t with
        | const c => exact absurd ⟨c, rfl⟩ hc
        | unknown => simp [isUnknownTerm] at hu
        | var _ | app1 _ _ | app2 _ _ _ | app3 _ _ _ _ =>
          cases off with
          | ofNat n =>
            cases n with
            | zero => exact absurd rfl hoff
            | succ _ => rfl
          | negSucc _ => rfl
      rw [← pureMk2_eq, hnot_c] at h
      simp [SymTerm.evalVal, hb, Fn2.evalVal, Fn2.isData, Fn2.eval, IBin.eval, ITy.read, Width.bits] at h
      exact h

private theorem addrIn_global_of_evalVal_int {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {defInt : Var → Bool} (hdef : DefTotalInt envV defInt)
    {r : SymRegs} {th : Thread 𝕜} {a : Address B64} {addr : ℤ}
    (hr : r.DescribesVal envV M₀ th.regs) (hnp : NoPair64 envV M₀ r th.regs)
    (ha_kind : (∃ x off, a = .reg x off) ∨ (∃ imm, a = .imm imm))
    (htot : isTotalInt defInt (r.addr a) = true)
    (haddr : (r.addr a).evalVal envV M₀ = some (.int addr))
    (h0 : 0 ≤ addr) (hlt : addr < 2 ^ 64) :
    th.addrIn? .global a = some addr.toNat := by
  rcases ha_kind with ⟨x, off, rfl⟩ | ⟨imm, rfl⟩
  · have hget := hr B64 x.idx
    by_cases hoff : off = 0
    · subst hoff
      simp only [SymRegs.addr, ↓reduceIte] at haddr
      obtain ⟨hag, _⟩ := hget.direct (.int addr) haddr
      cases hrx : th.regs.get x with
      | int z =>
        rw [hrx] at hag
        have hza : z = addr := by cases hag; rfl
        subst hza
        simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Thread.int?, Thread.eval, hrx, Option.map_some,
          add_zero, Width.bits, Option.some.injEq]
        rw [Int.emod_eq_of_lt h0 hlt]
      | num _ _ => rw [hrx] at hag; cases hag
      | pair p q => exact absurd hrx (hnp x addr haddr p q)
    · simp only [SymRegs.addr, hoff, ↓reduceIte] at haddr htot
      have hbtot := isTotalInt_of_mk2_add64_const hoff htot
      obtain ⟨b, hb⟩ := evalVal_isInt_of_totalInt M₀ hdef hbtot
      have hmod := evalVal_mk2_add64_const hoff hb haddr
      obtain ⟨hag, _⟩ := hget.direct (.int b) hb
      cases hrx : th.regs.get x with
      | int z =>
        rw [hrx] at hag
        have hzb : z = b := by cases hag; rfl
        subst hzb
        simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Thread.int?, Thread.eval, hrx, Option.map_some,
          Width.bits, Option.some.injEq, hmod]
      | num _ _ => rw [hrx] at hag; cases hag
      | pair p q => exact absurd hrx (hnp x b hb p q)
  · simp only [SymRegs.addr, Width.bits, SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at haddr
    simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Width.bits, haddr]

/-- Operational termination predicate for FP32 kernels, carrying `IsF32Regs` and tracking
whether global memory `g.global` is preserved (`noSt = true → g'.global = g.global`). -/
def TermStmtF32 {m n : Nat} (L : Launch 𝕜) (g₀ : SGridConfig 𝕜 m n)
    (c : Fin m) (i : Fin n) (envV : Var → Option (Val 𝕜)) (M₀ : Mem 𝕜)
    (r : SymRegs) (f32s : List Nat) (s : Stmt) (r' : SymRegs) (f32s' : List Nat)
    (e : Bool) (noSt : Bool) (glPred : Mem 𝕜 → Prop) : Prop :=
  ∀ (g : SGridConfig 𝕜 m n) (k : List Stmt),
    Relation.ReflTransGen (SGridStep L) g₀ g →
    glPred g.global →
    (g.ctas c).phase ≠ .canceled →
    ((g.cta c).threads i).th.status = .running →
    ((g.cta c).threads i).th.wg = {} →
    ((g.cta c).threads i).th.tc = {} →
    ((g.cta c).threads i).cont = s :: k →
    r.DescribesVal envV M₀ ((g.cta c).threads i).th.regs →
    r.BaseReadsVal envV M₀ ((g.cta c).threads i).th →
    NoPair64 envV M₀ r ((g.cta c).threads i).th.regs →
    IsF32Regs f32s ((g.cta c).threads i).th.regs →
    ∃ g' : SGridConfig 𝕜 m n,
      Relation.ReflTransGen (SGridStep L) g g' ∧
      (noSt = true → g'.global = g.global) ∧
      (g'.ctas c).phase ≠ .canceled ∧
      (∀ i' ≠ i, (g'.cta c).threads i' = (g.cta c).threads i') ∧
      (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
      (e = true → ((g'.cta c).threads i).th.status = .exited) ∧
      (e = false →
        ((g'.cta c).threads i).th.status = .running ∧
        ((g'.cta c).threads i).th.wg = {} ∧
        ((g'.cta c).threads i).th.tc = {} ∧
        ((g'.cta c).threads i).cont = k ∧
        r'.DescribesVal envV M₀ ((g'.cta c).threads i).th.regs ∧
        r'.BaseReadsVal envV M₀ ((g'.cta c).threads i).th ∧
        NoPair64 envV M₀ r' ((g'.cta c).threads i).th.regs ∧
        IsF32Regs f32s' ((g'.cta c).threads i).th.regs)

private theorem pureSimpleF32Total_base {block : Dim3} {ps : List ParamSpec} :
    ∀ {s : Stmt} {gd : SymTerm} {pr : PureRegs} {f32s : List Nat} {res : SimpleF32Res},
      pureSimpleF32Total block ps gd pr f32s s = some res →
      pr.base = .const 0 → res.regs.base = .const 0 := by
  intro s
  induction s with
  | skip =>
    intro _ _ _ _ h hb; simp only [pureSimpleF32Total, Option.some.injEq] at h; subst h; exact hb
  | seq s₁ s₂ ih₁ ih₂ =>
    intro gd pr f32s res h hb
    simp only [pureSimpleF32Total] at h
    cases h1 : pureSimpleF32Total block ps gd pr f32s s₁ with
    | none => rw [h1] at h; cases h
    | some r1 =>
      rcases r1 with ⟨pr1, f1, rd1, wr1, e1⟩
      rw [h1] at h
      cases e1 with
      | true => cases h
      | false =>
        dsimp only at h
        cases h2 : pureSimpleF32Total block ps gd pr1 f1 s₂ with
        | none => rw [h2] at h; cases h
        | some r2 =>
          rcases r2 with ⟨pr2, f2, rd2, wr2, e2⟩
          rw [h2] at h; dsimp only at h; split_ifs at h; simp only [Option.some.injEq] at h; subst h
          exact ih₂ (res := ⟨pr2, f2, rd2, wr2, e2⟩) h2 (ih₁ h1 hb)
  | ite g s₁ s₂ _ _ =>
    intro gd pr f32s res h _
    simp only [pureSimpleF32Total] at h
    split_ifs at h
    cases h1 : pureSimpleF32Total block ps (.app2 (.pbin .and) gd (pr.guard g)) pr f32s s₁ with
    | none => rw [h1] at h; cases h
    | some r1 =>
      cases h2 : pureSimpleF32Total block ps (.app2 (.pbin .and) gd (.app1 .pnot (pr.guard g))) pr f32s s₂ with
      | none => rw [h1, h2] at h; cases h
      | some r2 =>
        rcases r1 with ⟨pr1, f1, rd1, wr1, e1⟩
        rcases r2 with ⟨pr2, f2, rd2, wr2, e2⟩
        rw [h1, h2] at h; dsimp only at h
        split_ifs at h
        simp only [Option.some.injEq] at h; subst h; rfl
  | doWhile _ _ => intro _ _ _ _ h; simp [pureSimpleF32Total] at h
  | instr gi =>
    intro gd pr f32s res h hb
    rcases gi with ⟨gOpt, ins, _, _, _, _⟩
    cases gOpt with
    | some _ => simp [pureSimpleF32Total] at h
    | none =>
      have hprefix_base : ∀ {p' : PureRegs}, purePrefixTotal block ps pr (.instr { instr := ins }) = some p' →
          p'.base = .const 0 := fun hp => by
        rw [pureExecStmt_base (purePrefixTotal_eq_pureExecStmt hp)]; exact hb
      cases ins with
      | ret => simp only [pureSimpleF32Total, Option.some.injEq] at h; subst h; exact hb
      | ld sp t w d a =>
        cases sp with
        | param =>
          cases w with
          | w32 =>
            cases a with
            | imm off =>
              simp only [pureSimpleF32Total] at h
              split at h
              · cases hst : pureStepInstr block ps pr (.ld .param t .w32 d (.imm off)) with
                | none => rw [hst] at h; cases h
                | some p =>
                  rcases p with ⟨p', rs⟩; cases rs with
                  | cons _ _ => rw [hst] at h; cases h
                  | nil =>
                    rw [hst] at h; simp only [Option.some.injEq] at h; subst h
                    simp only [pureStepInstr, PureRegs.addr] at hst; split_ifs at hst
                    simp only [Option.some.injEq, Prod.mk.injEq] at hst; rw [← hst.1]; exact hb
              · cases h
            | reg _ _ | wide _ _ | shared _ => simp [pureSimpleF32Total, purePrefixTotal] at h
          | w8 | w16 | w64 | w128 =>
            simp only [pureSimpleF32Total] at h
            cases hp : purePrefixTotal block ps pr (.instr { instr := .ld .param t _ d a }) with
            | none => rw [hp] at h; cases h
            | some p' => rw [hp] at h; simp only [Option.some.injEq] at h; subst h; exact hprefix_base hp
        | global =>
          cases w with
          | w32 =>
            cases a with
            | reg _ _ | imm _ =>
              simp only [pureSimpleF32Total] at h; split_ifs at h
              cases hst : pureStepInstr block ps pr (.ld .global t .w32 d _) with
              | none => rw [hst] at h; cases h
              | some p =>
                rcases p with ⟨p', rs⟩; cases rs with
                | nil => rw [hst] at h; cases h
                | cons _ rs' =>
                  cases rs' with
                  | cons _ _ => rw [hst] at h; cases h
                  | nil =>
                    rw [hst] at h; simp only [Option.some.injEq] at h; subst h
                    simp only [pureStepInstr] at hst; split_ifs at hst
                    simp only [Option.some.injEq, Prod.mk.injEq] at hst; rw [← hst.1]; exact hb
            | wide _ _ | shared _ => simp [pureSimpleF32Total] at h
          | w8 | w16 | w64 | w128 => simp [pureSimpleF32Total, purePrefixTotal] at h
        | shared | generic => simp [pureSimpleF32Total, purePrefixTotal] at h
      | st sp t w a v =>
        cases sp with
        | global =>
          cases w with
          | w32 =>
            cases a with
            | reg _ _ | imm _ =>
              simp only [pureSimpleF32Total] at h; split_ifs at h
              simp only [Option.some.injEq] at h; subst h; exact hb
            | _ => simp [pureSimpleF32Total] at h
          | _ => simp [pureSimpleF32Total, purePrefixTotal] at h
        | _ => simp [pureSimpleF32Total, purePrefixTotal] at h
      | fbin op m ft d a b =>
        cases ft with
        | f32 =>
          simp only [pureSimpleF32Total] at h; split_ifs at h
          cases hst : pureStepInstr block ps pr (.fbin op m .f32 d a b) with
          | none => rw [hst] at h; cases h
          | some p =>
            rcases p with ⟨p', rs⟩; cases rs with
            | cons _ _ => rw [hst] at h; cases h
            | nil =>
              rw [hst] at h; simp only [Option.some.injEq] at h; subst h
              simp only [pureStepInstr, Option.some.injEq, Prod.mk.injEq] at hst; rw [← hst.1]; exact hb
        | _ => simp [pureSimpleF32Total, purePrefixTotal] at h
      | ffma m ft d a b c' =>
        cases ft with
        | f32 =>
          simp only [pureSimpleF32Total] at h; split_ifs at h
          cases hst : pureStepInstr block ps pr (.ffma m .f32 d a b c') with
          | none => rw [hst] at h; cases h
          | some p =>
            rcases p with ⟨p', rs⟩; cases rs with
            | cons _ _ => rw [hst] at h; cases h
            | nil =>
              rw [hst] at h; simp only [Option.some.injEq] at h; subst h
              simp only [pureStepInstr, Option.some.injEq, Prod.mk.injEq] at hst; rw [← hst.1]; exact hb
        | _ => simp [pureSimpleF32Total, purePrefixTotal] at h
      | _ =>
        simp only [pureSimpleF32Total] at h
        cases hp : purePrefixTotal block ps pr (.instr { instr := _ }) with
        | none => rw [hp] at h; cases h
        | some p' => rw [hp] at h; simp only [Option.some.injEq] at h; subst h; exact hprefix_base hp

private theorem evalVal_isPred_of_totalPred {envV : Var → Option (Val 𝕜)} (M₀ : Mem 𝕜)
    {defInt : Var → Bool} (hdef : DefTotalInt envV defInt) :
    ∀ {t : SymTerm}, isTotalPred defInt t = true →
      ∃ b : Bool, t.evalVal envV M₀ = some (.int (if b then 1 else 0)) := by
  intro t
  induction t with
  | const z =>
    intro hz
    cases z with
    | ofNat n =>
      cases n with
      | zero => exact ⟨false, rfl⟩
      | succ m =>
        cases m with
        | zero => exact ⟨true, rfl⟩
        | succ _ => unfold isTotalPred at hz; cases hz
    | negSucc _ => unfold isTotalPred at hz; cases hz
  | var _ | unknown => intro hz; simp [isTotalPred] at hz
  | app1 f a ih =>
    intro hz; cases f with
    | pnot =>
      obtain ⟨b, hb⟩ := ih hz
      cases b
      · exact ⟨true, by simp [SymTerm.evalVal, hb, Fn1.evalVal, Fn1.isData, Fn1.eval]⟩
      · exact ⟨false, by simp [SymTerm.evalVal, hb, Fn1.evalVal, Fn1.isData, Fn1.eval]⟩
    | _ => simp [isTotalPred] at hz
  | app2 f a b iha ihb =>
    intro hz; cases f with
    | pbin op =>
      simp only [isTotalPred, Bool.and_eq_true] at hz
      obtain ⟨ba, hba⟩ := iha hz.1
      obtain ⟨bb, hbb⟩ := ihb hz.2
      exact ⟨match op with | .and => ba && bb | .or => ba || bb | .xor => ba != bb, by
        cases op <;> cases ba <;> cases bb <;>
          simp [SymTerm.evalVal, hba, hbb, Fn2.evalVal, Fn2.isData, Fn2.eval]⟩
    | setp cmp t =>
      simp only [isTotalPred, Bool.and_eq_true] at hz
      obtain ⟨xa, hxa⟩ := evalVal_isInt_of_totalInt M₀ hdef hz.1.2
      obtain ⟨xb, hxb⟩ := evalVal_isInt_of_totalInt M₀ hdef hz.2
      rcases t with ⟨tb, tw⟩
      cases tb with
      | s =>
        exact ⟨cmp.eval (toSigned tw xa) (toSigned tw xb), by
          simp [SymTerm.evalVal, hxa, hxb, Fn2.evalVal, Fn2.isData, Fn2.eval]⟩
      | b | u =>
        exact ⟨cmp.eval xa xb, by
          simp [SymTerm.evalVal, hxa, hxb, Fn2.evalVal, Fn2.isData, Fn2.eval]⟩
      | f => simp at hz
    | _ => simp [isTotalPred] at hz
  | app3 f c' a b _ iha ihb =>
    intro hz; cases f with
    | selp =>
      simp only [isTotalPred, Bool.and_eq_true] at hz
      obtain ⟨xc, hxc⟩ := evalVal_isInt_of_totalInt M₀ hdef hz.1.1
      obtain ⟨ba, hba⟩ := iha hz.1.2
      obtain ⟨bb, hbb⟩ := ihb hz.2
      by_cases hc : xc = 1
      · exact ⟨ba, by simp [SymTerm.evalVal, hxc, hba, hbb, hc, Fn3.evalVal, Fn3.isData, Fn3.eval]⟩
      · exact ⟨bb, by simp [SymTerm.evalVal, hxc, hba, hbb, hc, Fn3.evalVal, Fn3.isData, Fn3.eval]⟩
    | _ => simp [isTotalPred] at hz

private theorem sgrid_set_same_sh_global {m n : Nat} (g : SGridConfig 𝕜 m n) (c : Fin m)
    (ts : Fin n → SThread 𝕜) :
    ((g.set c { threads := ts, sh := (g.cta c).sh }).setPhase c .running).global = g.global := by
  simp [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, SGridConfig.global]

/-- Soundness of `pureSimpleF32Total`: produces operational `TermStmtF32` termination for every
thread `(c, i_th)` under ANY global-memory invariant `glPred` that guarantees initial values at
active read addresses! Works for BOTH disjoint multi-CTA kernels (`vec_add`, `scale_bias`) AND
in-place single-thread kernels (`scalar_axpy`). -/
theorem pureSimpleF32Total_term {block : Dim3} {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {g₀ : SGridConfig 𝕜 L.nctaid.size E.ntid}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32) (hbsize : block.size < 2 ^ 32)
    (c : Fin L.nctaid.size) (i_th : Fin E.ntid)
    (hf32_param : ∀ off, (off, .w32, false) ∈ ps → ∃ x : 𝕜, L.param.load off .w32 = some (.num .fp32 (x : ExtReal 𝕜)))
    (glPred : Mem 𝕜 → Prop) :
    ∀ {s : Stmt} {gd : SymTerm} {pr : PureRegs} {f32s : List Nat} {res : SimpleF32Res},
      pureSimpleF32Total block ps gd pr f32s s = some res →
      pr.base = .const 0 →
      gd.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) →
      (∀ r ∈ res.reads, r.1.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) →
        ∃ (a : ℤ) (x : 𝕜), r.2.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int a) ∧
          0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0 ∧
          M₀.load a.toNat .w32 = some (.num .fp32 (x : ExtReal 𝕜)) ∧
          ∀ M, glPred M → M.load a.toNat .w32 = M₀.load a.toNat .w32) →
      (∀ w ∈ res.writes, w.1.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) →
        ∃ a, w.2.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int a) ∧
          0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0) →
      TermStmtF32 L g₀ c i_th (gridEnvV L E.ntid c i_th) M₀
        pr.toSymRegs f32s s res.regs.toSymRegs res.f32s res.exited res.writes.isEmpty
        (fun M => res.reads ≠ [] → glPred M) := by
  have hdef : DefTotalInt (gridEnvV L E.ntid c i_th) (defIntVar E) :=
    defTotalInt_of_launchFits hL c i_th
  have hinitV : ∀ code idx, (gridEnvV L E.ntid c i_th) (.initReg code idx) = none := fun _ _ => rfl
  have isTotalInt_lift : ∀ t, isTotalInt (paramSpecIntVar ps) t = true → isTotalInt (defIntVar E) t = true := by
    intro t
    induction t with
    | const _ => intro _; rfl
    | var v => intro hv; exact paramSpecIntVar_le_defIntVar hps v hv
    | unknown => intro hv; simp [isTotalInt] at hv
    | app1 _ _ ih => intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢; exact ⟨hv.1, ih hv.2⟩
    | app2 _ _ _ ih1 ih2 => intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢; exact ⟨⟨hv.1.1, ih1 hv.1.2⟩, ih2 hv.2⟩
    | app3 _ _ _ _ ih1 ih2 ih3 => intro hv; simp only [isTotalInt, Bool.and_eq_true] at hv ⊢; exact ⟨⟨⟨hv.1.1.1, ih1 hv.1.1.2⟩, ih2 hv.1.2⟩, ih3 hv.2⟩
  have isTotalPred_lift : ∀ t, isTotalPred (paramSpecIntVar ps) t = true → isTotalPred (defIntVar E) t = true := by
    intro t
    induction t with
    | const z => intro hz; unfold isTotalPred at hz ⊢; split at hz <;> simp_all
    | var _ | unknown => intro hz; simp [isTotalPred] at hz
    | app1 f a ih =>
      intro hz; cases f with | pnot => exact ih hz | _ => simp [isTotalPred] at hz
    | app2 f a b iha ihb =>
      intro hz; cases f with
      | pbin _ => simp only [isTotalPred, Bool.and_eq_true] at hz ⊢; exact ⟨iha hz.1, ihb hz.2⟩
      | setp _ t =>
        simp only [isTotalPred, Bool.and_eq_true] at hz ⊢
        exact ⟨⟨hz.1.1, isTotalInt_lift a hz.1.2⟩, isTotalInt_lift b hz.2⟩
      | _ => simp [isTotalPred] at hz
    | app3 f c' a b _ iha ihb =>
      intro hz; cases f with
      | selp =>
        simp only [isTotalPred, Bool.and_eq_true] at hz ⊢
        exact ⟨⟨isTotalInt_lift c' hz.1.1, iha hz.1.2⟩, ihb hz.2⟩
      | _ => simp [isTotalPred] at hz
  intro s
  induction s with
  | skip =>
    intro gd pr f32s res h _ _ _ _
    simp only [pureSimpleF32Total, Option.some.injEq] at h; subst h
    intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
    have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
        some (.next { (g.cta c).threads i_th with cont := k } (g.cta c).sh) := by simp [sexec, hcont]
    obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
    refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
      hnc', hoth', hctas', (fun h => by cases h), fun _ => ?_⟩
    simp [hth', hrun, hwg, htc, hr, hbase, hnp, hf]
  | seq s₁ s₂ ih₁ ih₂ =>
    intro gd pr f32s res h hbase0 hgd hreads hwrites
    simp only [pureSimpleF32Total] at h
    cases h1 : pureSimpleF32Total block ps gd pr f32s s₁ with
    | none => rw [h1] at h; cases h
    | some r1 =>
      rcases r1 with ⟨pr1, f1, rd1, wr1, e1⟩
      rw [h1] at h
      cases e1 with
      | true => cases h
      | false =>
        dsimp only at h
        cases h2 : pureSimpleF32Total block ps gd pr1 f1 s₂ with
        | none => rw [h2] at h; cases h
        | some r2 =>
          rcases r2 with ⟨pr2, f2, rd2, wr2, e2⟩
          rw [h2] at h; dsimp only at h
          split_ifs at h with hraw
          simp only [Option.some.injEq] at h; subst h
          have ht1 := ih₁ h1 hbase0 hgd (fun r hr => hreads r (List.mem_append_left _ hr))
            (fun w hw => hwrites w (List.mem_append_left _ hw))
          have ht2 := ih₂ h2 (pureSimpleF32Total_base h1 hbase0) hgd
            (fun r hr => hreads r (List.mem_append_right _ hr))
            (fun w hw => hwrites w (List.mem_append_right _ hw))
          intro g k hreach hgl hnc hrun hwg htc hcont hr hbase hnp hf
          have hsex0 : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
              some (.next { (g.cta c).threads i_th with cont := s₁ :: s₂ :: k } (g.cta c).sh) := by
            simp [sexec, hcont]
          obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, hgl0⟩ := sgrid_thread_step hnc hrun hsex0
          let g0' := (g.set c { threads := upd (g.cta c).threads i_th { (g.cta c).threads i_th with cont := s₁ :: s₂ :: k }, sh := (g.cta c).sh }).setPhase c .running
          have hgl0' : g0'.global = g.global := sgrid_set_same_sh_global g c _
          have hgl1_pre : rd1 ≠ [] → glPred g0'.global := fun hrd1 => by
            rw [hgl0']; exact hgl (by intro heq; simp only [List.append_eq_nil_iff] at heq; exact hrd1 heq.1)
          obtain ⟨g1, h1', hgl1, hnc1, hoth1, hctas1, _, hf1⟩ :=
            ht1 g0' (s₂ :: k) (hreach.tail hstep0) hgl1_pre hnc0
              (by simp [g0', hth0, hrun]) (by simp [g0', hth0, hwg]) (by simp [g0', hth0, htc])
              (by simp [g0', hth0]) (by simp [g0', hth0, hr]) (by simp [g0', hth0, hbase]) (by simp [g0', hth0, hnp]) (by simp [g0', hth0, hf])
          obtain ⟨hrun1, hwg1, htc1, hcont1, hr1, hbase1, hnp1, hf1'⟩ := hf1 rfl
          have hgl2_pre : rd2 ≠ [] → glPred g1.global := fun hrd2 => by
            have hwr1_empty : wr1.isEmpty = true := by
              cases hwe : wr1.isEmpty with
              | true => rfl
              | false =>
                exfalso; apply hraw
                have hrd2_ne : rd2.isEmpty = false := by cases rd2 with | nil => exact absurd rfl hrd2 | cons _ _ => rfl
                simp [hwe, hrd2_ne]
            rw [hgl1 hwr1_empty, hgl0']
            exact hgl (by intro heq; simp only [List.append_eq_nil_iff] at heq; exact hrd2 heq.2)
          obtain ⟨g2, h2', hgl2, hnc2, hoth2, hctas2, heT2, heF2⟩ :=
            ht2 g1 k ((hreach.tail hstep0).trans h1') hgl2_pre hnc1 hrun1 hwg1 htc1 hcont1 hr1 hbase1 hnp1 hf1'
          refine ⟨g2, (Relation.ReflTransGen.single hstep0).trans (h1'.trans h2'), ?_, hnc2, ?_, ?_, heT2, heF2⟩
          · intro hemp
            simp only [List.isEmpty_iff, List.append_eq_nil_iff] at hemp
            rw [hgl2 (by simp [hemp.2]), hgl1 (by simp [hemp.1]), hgl0']
          · intro i' hi'; rw [hoth2 i' hi', hoth1 i' hi', hoth0 i' hi']
          · intro c' hc'; rw [hctas2 c' hc', hctas1 c' hc', hctas0 c' hc']
  | ite gd_it s₁ s₂ ih₁ ih₂ =>
    intro gd pr f32s res h hbase0 hgd hreads hwrites
    simp only [pureSimpleF32Total] at h
    split_ifs at h with hgTot
    cases h1 : pureSimpleF32Total block ps (.app2 (.pbin .and) gd (pr.guard gd_it)) pr f32s s₁ with
    | none => rw [h1] at h; cases h
    | some r1 =>
      cases h2 : pureSimpleF32Total block ps (.app2 (.pbin .and) gd (.app1 .pnot (pr.guard gd_it))) pr f32s s₂ with
      | none => rw [h1, h2] at h; cases h
      | some r2 =>
        rcases r1 with ⟨pr1, f1, rd1, wr1, e1⟩
        rcases r2 with ⟨pr2, f2, rd2, wr2, e2⟩
        rw [h1, h2] at h; dsimp only at h
        split_ifs at h with heq
        simp only [Option.some.injEq] at h; subst h
        have he12 : e1 = e2 := beq_iff_eq.mp heq
        subst he12
        obtain ⟨b, hb⟩ := evalVal_isPred_of_totalPred M₀ hdef (isTotalPred_lift _ hgTot)
        have hbase_fin : ∀ (p : PureRegs), p.base = .const 0 →
            ∀ (th : Thread 𝕜), p.toSymRegs.BaseReadsVal (gridEnvV L E.ntid c i_th) M₀ th →
            initPureRegs0.toSymRegs.BaseReadsVal (gridEnvV L E.ntid c i_th) M₀ th := by
          intro p hp th hb'
          simpa [SymRegs.BaseReadsVal, initPureRegs0, PureRegs.toSymRegs_base, hp] using hb'
        have hdesc_init : ∀ rf : RegFile 𝕜, initPureRegs0.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf τ k => by
            have hget : initPureRegs0.toSymRegs.get τ k = .var (.initReg (tyCode τ) k) := by
              cases τ with
              | pred => simp [initPureRegs0, PureRegs.toSymRegs, PureRegs.get, SymRegs.get, tyCode]
              | bits w => cases w <;> simp [initPureRegs0, PureRegs.toSymRegs, PureRegs.get, SymRegs.get, tyCode]
            rw [hget]
            exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
        have hnp_init : ∀ rf : RegFile 𝕜, NoPair64 (gridEnvV L E.ntid c i_th) M₀ initPureRegs0.toSymRegs rf :=
          fun rf => noPair64_init (gridEnvV L E.ntid c i_th) M₀ hinitV rf
        cases b with
        | true =>
          have hgd1 : (SymTerm.app2 (.pbin .and) gd (pr.guard gd_it)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
            simp [SymTerm.evalVal, hgd, hb, Fn2.evalVal, Fn2.isData, Fn2.eval]
          have ht1 := ih₁ h1 hbase0 hgd1
            (fun r hr => hreads r (List.mem_append_left _ hr))
            (fun w hw => hwrites w (List.mem_append_left _ hw))
          intro g k hreach hgl hnc hrun hwg htc hcont hr hbase hnp hf
          have hholds : gd_it.holds ((g.cta c).threads i_th).th.regs = true :=
            guard_holds_of_evalVal_one hr (by simpa [pr.toSymRegs_guard] using hb)
          have hsex0 : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
              some (.next { (g.cta c).threads i_th with cont := s₁ :: k } (g.cta c).sh) := by
            simp [sexec, hcont, hholds]
          obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, hgl0⟩ := sgrid_thread_step hnc hrun hsex0
          let g0' := (g.set c { threads := upd (g.cta c).threads i_th { (g.cta c).threads i_th with cont := s₁ :: k }, sh := (g.cta c).sh }).setPhase c .running
          have hgl0' : g0'.global = g.global := sgrid_set_same_sh_global g c _
          have hgl1_pre : rd1 ≠ [] → glPred g0'.global := fun hrd1 => by
            rw [hgl0']; exact hgl (by intro heq; simp only [List.append_eq_nil_iff] at heq; exact hrd1 heq.1)
          obtain ⟨g1, h1', hgl1, hnc1, hoth1, hctas1, heT1, heF1⟩ :=
            ht1 g0' k (hreach.tail hstep0) hgl1_pre hnc0
              (by simp [g0', hth0, hrun]) (by simp [g0', hth0, hwg]) (by simp [g0', hth0, htc])
              (by simp [g0', hth0]) (by simp [g0', hth0, hr]) (by simp [g0', hth0, hbase]) (by simp [g0', hth0, hnp]) (by simp [g0', hth0, hf])
          refine ⟨g1, (Relation.ReflTransGen.single hstep0).trans h1', ?_, hnc1, ?_, ?_, heT1, fun hf0 => ?_⟩
          · intro hemp; simp only [List.isEmpty_iff, List.append_eq_nil_iff] at hemp; rw [hgl1 (by simp [hemp.1]), hgl0']
          · intro i' hi'; rw [hoth1 i' hi', hoth0 i' hi']
          · intro c' hc'; rw [hctas1 c' hc', hctas0 c' hc']
          · obtain ⟨hrun1, hwg1, htc1, hcont1, _, hbase1, _, _⟩ := heF1 hf0
            exact ⟨hrun1, hwg1, htc1, hcont1, hdesc_init _, hbase_fin pr1 (pureSimpleF32Total_base h1 hbase0) _ hbase1,
              hnp_init _, fun _ hx => by cases hx⟩
        | false =>
          have hgd2 : (SymTerm.app2 (.pbin .and) gd (.app1 .pnot (pr.guard gd_it))).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
            simp [SymTerm.evalVal, hgd, hb, Fn1.evalVal, Fn1.isData, Fn1.eval, Fn2.evalVal, Fn2.isData, Fn2.eval]
          have ht2 := ih₂ h2 hbase0 hgd2
            (fun r hr => hreads r (List.mem_append_right _ hr))
            (fun w hw => hwrites w (List.mem_append_right _ hw))
          intro g k hreach hgl hnc hrun hwg htc hcont hr hbase hnp hf
          have hholds : gd_it.holds ((g.cta c).threads i_th).th.regs = false :=
            guard_holds_of_evalVal_zero hr (by simpa [pr.toSymRegs_guard] using hb)
          have hsex0 : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
              some (.next { (g.cta c).threads i_th with cont := s₂ :: k } (g.cta c).sh) := by
            simp [sexec, hcont, hholds]
          obtain ⟨hstep0, hnc0, hth0, hoth0, hctas0, hgl0⟩ := sgrid_thread_step hnc hrun hsex0
          let g0' := (g.set c { threads := upd (g.cta c).threads i_th { (g.cta c).threads i_th with cont := s₂ :: k }, sh := (g.cta c).sh }).setPhase c .running
          have hgl0' : g0'.global = g.global := sgrid_set_same_sh_global g c _
          have hgl2_pre : rd2 ≠ [] → glPred g0'.global := fun hrd2 => by
            rw [hgl0']; exact hgl (by intro heq; simp only [List.append_eq_nil_iff] at heq; exact hrd2 heq.2)
          obtain ⟨g1, h1', hgl1, hnc1, hoth1, hctas1, heT1, heF1⟩ :=
            ht2 g0' k (hreach.tail hstep0) hgl2_pre hnc0
              (by simp [g0', hth0, hrun]) (by simp [g0', hth0, hwg]) (by simp [g0', hth0, htc])
              (by simp [g0', hth0]) (by simp [g0', hth0, hr]) (by simp [g0', hth0, hbase]) (by simp [g0', hth0, hnp]) (by simp [g0', hth0, hf])
          refine ⟨g1, (Relation.ReflTransGen.single hstep0).trans h1', ?_, hnc1, ?_, ?_, heT1, fun hf0 => ?_⟩
          · intro hemp; simp only [List.isEmpty_iff, List.append_eq_nil_iff] at hemp; rw [hgl1 (by simp [hemp.2]), hgl0']
          · intro i' hi'; rw [hoth1 i' hi', hoth0 i' hi']
          · intro c' hc'; rw [hctas1 c' hc', hctas0 c' hc']
          · obtain ⟨hrun1, hwg1, htc1, hcont1, _, hbase1, _, _⟩ := heF1 hf0
            exact ⟨hrun1, hwg1, htc1, hcont1, hdesc_init _, hbase_fin pr2 (pureSimpleF32Total_base h2 hbase0) _ hbase1,
              hnp_init _, fun _ hx => by cases hx⟩
  | doWhile _ _ => intro _ _ _ _ h; simp [pureSimpleF32Total] at h
  | instr gi =>
    intro gd pr f32s res h hbase0 hgd hreads hwrites
    rcases gi with ⟨gOpt, ins, site, ord, str, scp⟩
    cases gOpt with
    | some _ => simp [pureSimpleF32Total] at h
    | none =>
      -- Helper for any prefix instruction (not `ret`, not `ld.param.w32`, not `ld.global.w32`, not `st.global.w32`, not `fbin.f32`, not `ffma.f32`)
      have doPrefix : ∀ (p' : PureRegs),
          purePrefixTotal block ps pr (.instr { instr := ins }) = some p' →
          TermStmtF32 L g₀ c i_th (gridEnvV L E.ntid c i_th) M₀
            pr.toSymRegs f32s (.instr { instr := ins, site := site, order := ord, strong := str, strongScope := scp })
            p'.toSymRegs (prefixF32Keep ins f32s) false true (fun M => ([] : List (SymTerm × SymTerm)) ≠ [] → glPred M) := by
        intro p' hpref
        have hpe := purePrefixTotal_eq_pureExecStmt hpref
        have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
          (fun _ _ hr => by simp [readsFootprint] at hr)
          (fun _ hb => by cases hb)
          (fun _ hg => by cases hg)
        have hnot_bra : ∀ tgt, ins ≠ .bra tgt := fun tgt heq => by subst heq; simp [purePrefixTotal] at hpref
        have hnot_ret : ins ≠ .ret := fun heq => by subst heq; simp [purePrefixTotal] at hpref
        have hnot_st : ∀ sp t w a v, ins ≠ .st sp t w a v := fun _ _ _ _ _ heq => by subst heq; simp [purePrefixTotal] at hpref
        have hnot_stv : ∀ sp t w a vs, ins ≠ .stv sp t w a vs := fun _ _ _ _ _ heq => by subst heq; simp [purePrefixTotal] at hpref
        have hbase_eq : p'.toSymRegs.base = pr.toSymRegs.base := by
          simpa [PureRegs.toSymRegs_base] using pureExecStmt_base hpe
        intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
        obtain ⟨th', hex, hstat', hwg', htc', hnp', hf'⟩ := exec_next_of_prefixInstr hps hL c i_th hr hbase hnp hrun hwg htc hpref
        have hge : execG (L.cta c.val) i_th.val
            { instr := ins, site := site, order := ord, strong := str, strongScope := scp }
            ((g.cta c).threads i_th).th (g.cta c).sh = .next th' (g.cta c).sh := by
          simp only [execG]; exact execAccess_of_clean hwg htc hwg' hex
        have hdesc' := symStmt_instr_pure_describesVal hsym hnot_st hnot_stv hr hbase hrun
          (fun _ _ hr' => by simp [readsFootprint] at hr') hge
        have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
            some (.next { th := th', cont := k } (g.cta c).sh) := by
          cases ins with
          | bra tgt => exact absurd rfl (hnot_bra tgt)
          | ret => exact absurd rfl hnot_ret
          | _ => simp [sexec, hcont, hge]
        obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
        refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
          hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
        refine ⟨by rw [hth']; exact hstat', by rw [hth']; exact hwg', by rw [hth']; exact htc', by rw [hth'],
          by rw [hth']; exact hdesc', by rw [hth']; exact baseReadsVal_congr hbase hbase_eq (exec_sharedBase_eq hex),
          by rw [hth']; exact hnp', by rw [hth']; exact hf' f32s hf⟩
      unfold pureSimpleF32Total at h; dsimp only at h
      split at h
      · -- ret
        simp only [Option.some.injEq] at h; subst h
        intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
        have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
            some (.next { th := { ((g.cta c).threads i_th).th with status := .exited }, cont := k } (g.cta c).sh) := by
          simp [sexec, hcont, execG, execAccess, hwg, htc, wg_clash_empty, tc_hazard_empty, tc_awaits_empty,
            exec, wg_note_empty]
        obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
        exact ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
          hnc', hoth', hctas', fun _ => by simp [hth'], fun hc => by cases hc⟩
      · -- ld.param.w32
        rename_i t d off
        split at h
        · rename_i hcond
          cases hst : pureStepInstr block ps pr (.ld .param t .w32 d (.imm off)) with
          | none => rw [hst] at h; cases h
          | some p =>
            rcases p with ⟨p', rs⟩
            cases rs with
            | cons _ _ => rw [hst] at h; cases h
            | nil =>
              rw [hst] at h; simp only [Option.some.injEq] at h; subst h
              have hpref : purePrefixTotal block ps pr (.instr { instr := .ld .param t .w32 d (.imm off) }) = some p' := by
                have hcond' : (t.width == .w32 && decide (0 ≤ off ∧ off < 2 ^ 64) &&
                    (off.toNat % t.width.bytes == 0) && paramSpecHas ps off.toNat t.width) = true := by
                  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond ⊢
                  obtain ⟨⟨⟨htw', hoff'⟩, hal'⟩, hhas'⟩ := hcond
                  exact ⟨⟨⟨htw', hoff'⟩, by rw [htw']; exact hal'⟩, by rw [htw']; exact hhas'⟩
                unfold purePrefixTotal; dsimp only
                simp only [hcond', ↓reduceIte, hst]
              have hpe := purePrefixTotal_eq_pureExecStmt hpref
              have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
                (fun _ _ hr => by simp [readsFootprint] at hr) (fun _ hb => by cases hb) (fun _ hg => by cases hg)
              have hbase_eq : p'.toSymRegs.base = pr.toSymRegs.base := by
                simpa [PureRegs.toSymRegs_base] using pureExecStmt_base hpe
              simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcond
              obtain ⟨⟨⟨htw, hoff0, hoff64⟩, halign⟩, hhas⟩ := hcond
              intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
              obtain ⟨th', hex, hstat', hwg', htc', hnp', _⟩ := exec_next_of_prefixInstr hps hL c i_th hr hbase hnp hrun hwg htc hpref
              have hge : execG (L.cta c.val) i_th.val
                  { instr := .ld .param t .w32 d (.imm off), site := site, order := ord, strong := str, strongScope := scp }
                  ((g.cta c).threads i_th).th (g.cta c).sh = .next th' (g.cta c).sh := by
                simp only [execG]; exact execAccess_of_clean hwg htc hwg' hex
              have hdesc' := symStmt_instr_pure_describesVal hsym (fun _ _ _ _ _ hc => by cases hc)
                (fun _ _ _ _ _ hc => by cases hc) hr hbase hrun (fun _ _ hr' => by simp [readsFootprint] at hr') hge
              have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
                  some (.next { th := th', cont := k } (g.cta c).sh) := by simp [sexec, hcont, hge]
              obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
              refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
                hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
              refine ⟨by rw [hth']; exact hstat', by rw [hth']; exact hwg', by rw [hth']; exact htc', by rw [hth'],
                by rw [hth']; exact hdesc', by rw [hth']; exact baseReadsVal_congr hbase hbase_eq (exec_sharedBase_eq hex),
                by rw [hth']; exact hnp', ?_⟩
              have hain : ((g.cta c).threads i_th).th.addrIn? .param (.imm off) = some off.toNat := by
                simp only [Thread.addrIn?, Thread.addr?, Space.addrTy, Width.bits]
                rw [Int.emod_eq_of_lt hoff0 hoff64]
              have hth'_ld : ∃ v, (L.cta c.val).param.load off.toNat .w32 = some v ∧
                  th' = (((g.cta c).threads i_th).th.set d v).next := by
                have halign' : off.toNat % t.width.bytes = 0 := by rw [htw]; exact halign
                simp only [exec, hain, Launch.placeOf, Launch.spaceAt, Launch.read, withSome, halign',
                  reduceCtorEq, false_and, ↓reduceIte] at hex
                cases hld : (L.cta c.val).param.load off.toNat t.width with
                | none => rw [hld] at hex; cases hex
                | some v =>
                  rw [hld] at hex; simp [ITy.widen, htw] at hex
                  rw [htw] at hld
                  exact ⟨v, hld, hex.symm⟩
              obtain ⟨v, hv, hth'_eq⟩ := hth'_ld
              rw [hth', hth'_eq]
              dsimp only
              split_ifs with hIsF
              · simp only [List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hIsF
                obtain ⟨⟨o', w', b'⟩, hmem, ⟨ho, hw⟩, hb⟩ := hIsF
                dsimp only at ho hw hb; subst ho; subst hw; subst hb
                obtain ⟨xf, hxf⟩ := hf32_param off.toNat hmem
                rw [PtxSem.Symbolic.Reconstruct.StmtCert.launch_cta_param] at hv
                rw [hxf, Option.some.injEq] at hv; subst hv
                exact isF32Regs_set_b32_num hf
              · exact isF32Regs_set_b32_filter hf
        · cases h
      · -- ld.global.w32
        rename_i t d a
        cases a with
        | reg x off =>
          dsimp only at h
          split_ifs at h with hcond
          cases hst : pureStepInstr block ps pr (.ld .global t .w32 d (.reg x off)) with
          | none => rw [hst] at h; cases h
          | some p =>
            rcases p with ⟨p', rs⟩
            cases rs with
            | nil => rw [hst] at h; cases h
            | cons rd rs' =>
              cases rs' with
              | cons _ _ => rw [hst] at h; cases h
              | nil =>
                rw [hst] at h; simp only [Option.some.injEq] at h; subst h
                simp only [Bool.and_eq_true, beq_iff_eq] at hcond
                obtain ⟨htw, haddrTot⟩ := hcond
                obtain ⟨aZ, xf, haEv, h0, hlt, halign, hMld, hglEq⟩ := hreads _ (List.mem_cons_self ..) hgd
                have hp'_eq : p' = pr.set B32 d.idx (globalInitCellTerm t .w32 (pr.addr (.reg x off))) ∧
                    rd = ⟨.const 1, pr.addr (.reg x off), t.width⟩ := by
                  simp only [pureStepInstr, haddrTot, ↓reduceIte, Option.some.injEq, Prod.mk.injEq,
                    List.cons.injEq, and_true] at hst
                  exact ⟨hst.1.symm, hst.2.symm⟩
                obtain ⟨rfl, rfl⟩ := hp'_eq
                let giLd : GInstr := { instr := .ld .global t .w32 d (.reg x off), site := site, order := ord, strong := str, strongScope := scp }
                have hpe : pureExecStmt block ps pr (.instr giLd) =
                    some ⟨pr.set B32 d.idx (globalInitCellTerm t .w32 (pr.addr (.reg x off))), [],
                      [⟨.const 1, pr.addr (.reg x off), t.width⟩], [], [], false⟩ := by
                  unfold pureExecStmt; dsimp only [gInstrGuardTermPure, giLd]; rw [hst]; rfl
                have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
                  (fun a_r w_r hr' v hv => by
                    obtain ⟨r0, hr0, _, ha', hw'⟩ := hr'
                    simp only [List.mem_singleton] at hr0; subst hr0; dsimp only at ha' hw'
                    rw [haEv, Option.some.injEq, Val.int.injEq] at ha'
                    have ha_eq : a_r = aZ.toNat := by omega
                    subst ha_eq; rw [← hw'.1, htw, hMld, Option.some.injEq] at hv; subst hv; trivial)
                  (fun _ hb => by cases hb) (fun _ hg => by cases hg)
                intro g k _ hgl hnc hrun hwg htc hcont hr hbase hnp hf
                have hgl_true : glPred g.global := hgl (by simp)
                have ha_sym : (pr.toSymRegs.addr (.reg x off)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int aZ) := by
                  rwa [pr.toSymRegs_addr]
                have hain := addrIn_global_of_evalVal_int hdef hr hnp (Or.inl ⟨x, off, rfl⟩)
                  (by rw [pr.toSymRegs_addr]; exact isTotalInt_lift _ haddrTot) ha_sym h0 hlt
                have hld_g : (g.cta c).sh.global.load aZ.toNat .w32 = some (.num .fp32 (xf : ExtReal 𝕜)) := by
                  have := hglEq g.global hgl_true; simpa [SGridConfig.global, SGridConfig.cta, hMld] using this
                have hex : exec (L.cta c.val) i_th.val (.ld .global t .w32 d (.reg x off))
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp [exec, hain, Launch.placeOf, Launch.spaceAt, Launch.read, withSome, htw, Width.bytes, halign, hld_g, ITy.widen]
                have hge : execG (L.cta c.val) i_th.val giLd
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp only [execG, giLd]; exact execAccess_of_clean hwg htc (by simp [Thread.next, Thread.set, hwg]) hex
                have hrf_ok : ∀ a_r w_r, readsFootprint (gridEnvV L E.ntid c i_th) M₀
                    [⟨.const 1, pr.addr (.reg x off), t.width⟩] a_r w_r →
                    (g.cta c).sh.global.load a_r w_r = M₀.load a_r w_r := by
                  intro a_r w_r hr'
                  obtain ⟨r0, hr0, _, ha', hw'⟩ := hr'
                  simp only [List.mem_singleton] at hr0; subst hr0
                  dsimp only at ha' hw'; rw [← hw'.1]
                  rw [haEv, Option.some.injEq, Val.int.injEq] at ha'
                  have : a_r = aZ.toNat := by omega
                  subst this; rw [htw]; simpa [SGridConfig.global, SGridConfig.cta] using hglEq g.global hgl_true
                have hdesc' := symStmt_instr_pure_describesVal hsym (fun _ _ _ _ _ hc => by cases hc)
                  (fun _ _ _ _ _ hc => by cases hc) hr hbase hrun hrf_ok hge
                have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
                    some (.next { th := (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next, cont := k } (g.cta c).sh) := by
                  simp [sexec, hcont, ← show giLd = { instr := .ld .global t .w32 d (.reg x off), site := site, order := ord, strong := str, strongScope := scp } from rfl, hge]
                obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
                refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
                  hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
                exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
                  by rw [hth']; exact htc, by rw [hth'],
                  by rw [hth']; exact hdesc',
                  by rw [hth']; simpa [SymRegs.BaseReadsVal, PureRegs.toSymRegs_base, PureRegs.set, Thread.next, Thread.set] using hbase,
                  by rw [hth']; simpa [Thread.next, Thread.set] using noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
                  by rw [hth']; simpa [Thread.next, Thread.set] using isF32Regs_set_b32_num hf⟩
        | imm immA =>
          dsimp only at h
          split_ifs at h with hcond
          cases hst : pureStepInstr block ps pr (.ld .global t .w32 d (.imm immA)) with
          | none => rw [hst] at h; cases h
          | some p =>
            rcases p with ⟨p', rs⟩
            cases rs with
            | nil => rw [hst] at h; cases h
            | cons rd rs' =>
              cases rs' with
              | cons _ _ => rw [hst] at h; cases h
              | nil =>
                rw [hst] at h; simp only [Option.some.injEq] at h; subst h
                simp only [Bool.and_eq_true, beq_iff_eq] at hcond
                obtain ⟨htw, haddrTot⟩ := hcond
                obtain ⟨aZ, xf, haEv, h0, hlt, halign, hMld, hglEq⟩ := hreads _ (List.mem_cons_self ..) hgd
                have hp'_eq : p' = pr.set B32 d.idx (globalInitCellTerm t .w32 (pr.addr (τ := B64) (.imm immA))) ∧
                    rd = ⟨.const 1, pr.addr (τ := B64) (.imm immA), t.width⟩ := by
                  simp only [pureStepInstr, haddrTot, ↓reduceIte, Option.some.injEq, Prod.mk.injEq,
                    List.cons.injEq, and_true] at hst
                  exact ⟨hst.1.symm, hst.2.symm⟩
                obtain ⟨rfl, rfl⟩ := hp'_eq
                let giLd : GInstr := { instr := .ld .global t .w32 d (.imm immA), site := site, order := ord, strong := str, strongScope := scp }
                have hpe : pureExecStmt block ps pr (.instr giLd) =
                    some ⟨pr.set B32 d.idx (globalInitCellTerm t .w32 (pr.addr (τ := B64) (.imm immA))), [],
                      [⟨.const 1, pr.addr (τ := B64) (.imm immA), t.width⟩], [], [], false⟩ := by
                  unfold pureExecStmt; dsimp only [gInstrGuardTermPure, giLd]; rw [hst]; rfl
                have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
                  (fun a_r w_r hr' v hv => by
                    obtain ⟨r0, hr0, _, ha', hw'⟩ := hr'
                    simp only [List.mem_singleton] at hr0; subst hr0; dsimp only at ha' hw'
                    rw [haEv, Option.some.injEq, Val.int.injEq] at ha'
                    have ha_eq : a_r = aZ.toNat := by omega
                    subst ha_eq; rw [← hw'.1, htw, hMld, Option.some.injEq] at hv; subst hv; trivial)
                  (fun _ hb => by cases hb) (fun _ hg => by cases hg)
                intro g k _ hgl hnc hrun hwg htc hcont hr hbase hnp hf
                have hgl_true : glPred g.global := hgl (by simp)
                have ha_sym : (pr.toSymRegs.addr (τ := B64) (.imm immA)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int aZ) := by
                  rwa [pr.toSymRegs_addr]
                have hain := addrIn_global_of_evalVal_int hdef hr hnp (Or.inr ⟨immA, rfl⟩)
                  (by rw [pr.toSymRegs_addr]; exact isTotalInt_lift _ haddrTot) ha_sym h0 hlt
                have hld_g : (g.cta c).sh.global.load aZ.toNat .w32 = some (.num .fp32 (xf : ExtReal 𝕜)) := by
                  have := hglEq g.global hgl_true; simpa [SGridConfig.global, SGridConfig.cta, hMld] using this
                have hex : exec (L.cta c.val) i_th.val (.ld .global t .w32 d (.imm immA))
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp [exec, hain, Launch.placeOf, Launch.spaceAt, Launch.read, withSome, htw, Width.bytes, halign, hld_g, ITy.widen]
                have hge : execG (L.cta c.val) i_th.val giLd
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp only [execG, giLd]; exact execAccess_of_clean hwg htc (by simp [Thread.next, Thread.set, hwg]) hex
                have hrf_ok : ∀ a_r w_r, readsFootprint (gridEnvV L E.ntid c i_th) M₀
                    [⟨.const 1, pr.addr (τ := B64) (.imm immA), t.width⟩] a_r w_r →
                    (g.cta c).sh.global.load a_r w_r = M₀.load a_r w_r := by
                  intro a_r w_r hr'
                  obtain ⟨r0, hr0, _, ha', hw'⟩ := hr'
                  simp only [List.mem_singleton] at hr0; subst hr0
                  dsimp only at ha' hw'; rw [← hw'.1]
                  rw [haEv, Option.some.injEq, Val.int.injEq] at ha'
                  have : a_r = aZ.toNat := by omega
                  subst this; rw [htw]; simpa [SGridConfig.global, SGridConfig.cta] using hglEq g.global hgl_true
                have hdesc' := symStmt_instr_pure_describesVal hsym (fun _ _ _ _ _ hc => by cases hc)
                  (fun _ _ _ _ _ hc => by cases hc) hr hbase hrun hrf_ok hge
                have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
                    some (.next { th := (((g.cta c).threads i_th).th.set d (.num .fp32 (xf : ExtReal 𝕜))).next, cont := k } (g.cta c).sh) := by
                  simp [sexec, hcont, ← show giLd = { instr := .ld .global t .w32 d (.imm immA), site := site, order := ord, strong := str, strongScope := scp } from rfl, hge]
                obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
                refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
                  hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
                exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
                  by rw [hth']; exact htc, by rw [hth'],
                  by rw [hth']; exact hdesc',
                  by rw [hth']; simpa [SymRegs.BaseReadsVal, PureRegs.toSymRegs_base, PureRegs.set, Thread.next, Thread.set] using hbase,
                  by rw [hth']; simpa [Thread.next, Thread.set] using noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
                  by rw [hth']; simpa [Thread.next, Thread.set] using isF32Regs_set_b32_num hf⟩
        | wide _ _ | shared _ => cases h
      · -- st.global.w32
        rename_i t a v
        cases a with
        | reg x off =>
          dsimp only at h
          split_ifs at h with hcond
          simp only [Option.some.injEq] at h; subst h
          simp only [Bool.and_eq_true, beq_iff_eq] at hcond
          obtain ⟨htw, haddrTot⟩ := hcond
          obtain ⟨aZ, haEv, h0, hlt, halign⟩ := hwrites _ (List.mem_cons_self ..) hgd
          intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
          have ha_sym : (pr.toSymRegs.addr (.reg x off)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int aZ) := by
            rwa [pr.toSymRegs_addr]
          have hain := addrIn_global_of_evalVal_int hdef hr hnp (Or.inl ⟨x, off, rfl⟩)
            (by rw [pr.toSymRegs_addr]; exact isTotalInt_lift _ haddrTot) ha_sym h0 hlt
          have halign' : aZ.toNat % t.width.bytes = 0 := by rw [htw]; exact halign
          have hchop : Val.chop .w32 t.width (((g.cta c).threads i_th).th.eval v) =
              some (((g.cta c).threads i_th).th.eval v) := by rw [htw]; exact Val.chop_self _ _
          have hex : ∃ sh', exec (L.cta c.val) i_th.val (.st .global t .w32 (.reg x off) v)
              ((g.cta c).threads i_th).th (g.cta c).sh = .next ((g.cta c).threads i_th).th.next sh' := by
            refine ⟨{ (g.cta c).sh with global := (g.cta c).sh.global.store aZ.toNat t.width (((g.cta c).threads i_th).th.eval v) }, ?_⟩
            simp [exec, hain, Launch.placeOf, Launch.spaceAt, CTAShared.write, withSome, halign', hchop]
          obtain ⟨sh', hex⟩ := hex
          have hge : execG (L.cta c.val) i_th.val
              { instr := .st .global t .w32 (.reg x off) v, site := site, order := ord, strong := str, strongScope := scp }
              ((g.cta c).threads i_th).th (g.cta c).sh = .next ((g.cta c).threads i_th).th.next sh' := by
            simp only [execG]; exact execAccess_of_clean hwg htc (by simp [Thread.next, hwg]) hex
          have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
              some (.next { th := ((g.cta c).threads i_th).th.next, cont := k } sh') := by
            simp [sexec, hcont, hge]
          obtain ⟨hstep, hnc', hth', hoth', hctas', _⟩ := sgrid_thread_step hnc hrun hsex
          refine ⟨_, .single hstep, (fun hc => by cases hc), hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
          exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
            by rw [hth']; exact htc, by rw [hth'],
            by rw [hth']; exact hr,
            by rw [hth']; exact hbase,
            by rw [hth']; exact hnp,
            by rw [hth']; exact hf⟩
        | imm immA =>
          dsimp only at h
          split_ifs at h with hcond
          simp only [Option.some.injEq] at h; subst h
          simp only [Bool.and_eq_true, beq_iff_eq] at hcond
          obtain ⟨htw, haddrTot⟩ := hcond
          obtain ⟨aZ, haEv, h0, hlt, halign⟩ := hwrites _ (List.mem_cons_self ..) hgd
          intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
          have ha_sym : (pr.toSymRegs.addr (τ := B64) (.imm immA)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int aZ) := by
            rwa [pr.toSymRegs_addr]
          have hain := addrIn_global_of_evalVal_int hdef hr hnp (Or.inr ⟨immA, rfl⟩)
            (by rw [pr.toSymRegs_addr]; exact isTotalInt_lift _ haddrTot) ha_sym h0 hlt
          have halign' : aZ.toNat % t.width.bytes = 0 := by rw [htw]; exact halign
          have hchop : Val.chop .w32 t.width (((g.cta c).threads i_th).th.eval v) =
              some (((g.cta c).threads i_th).th.eval v) := by rw [htw]; exact Val.chop_self _ _
          have hex : ∃ sh', exec (L.cta c.val) i_th.val (.st .global t .w32 (.imm immA) v)
              ((g.cta c).threads i_th).th (g.cta c).sh = .next ((g.cta c).threads i_th).th.next sh' := by
            refine ⟨{ (g.cta c).sh with global := (g.cta c).sh.global.store aZ.toNat t.width (((g.cta c).threads i_th).th.eval v) }, ?_⟩
            simp [exec, hain, Launch.placeOf, Launch.spaceAt, CTAShared.write, withSome, halign', hchop]
          obtain ⟨sh', hex⟩ := hex
          have hge : execG (L.cta c.val) i_th.val
              { instr := .st .global t .w32 (.imm immA) v, site := site, order := ord, strong := str, strongScope := scp }
              ((g.cta c).threads i_th).th (g.cta c).sh = .next ((g.cta c).threads i_th).th.next sh' := by
            simp only [execG]; exact execAccess_of_clean hwg htc (by simp [Thread.next, hwg]) hex
          have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
              some (.next { th := ((g.cta c).threads i_th).th.next, cont := k } sh') := by
            simp [sexec, hcont, hge]
          obtain ⟨hstep, hnc', hth', hoth', hctas', _⟩ := sgrid_thread_step hnc hrun hsex
          refine ⟨_, .single hstep, (fun hc => by cases hc), hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
          exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
            by rw [hth']; exact htc, by rw [hth'],
            by rw [hth']; exact hr,
            by rw [hth']; exact hbase,
            by rw [hth']; exact hnp,
            by rw [hth']; exact hf⟩
        | wide _ _ | shared _ => cases h
      · -- fbin.f32
        rename_i op m d a b
        split_ifs at h with hcond
        cases hst : pureStepInstr block ps pr (.fbin op m .f32 d a b) with
        | none => rw [hst] at h; cases h
        | some p =>
          rcases p with ⟨p', rs⟩
          cases rs with
          | cons _ _ => rw [hst] at h; cases h
          | nil =>
            rw [hst] at h; simp only [Option.some.injEq] at h; subst h
            simp only [pureStepInstr, Option.some.injEq, Prod.mk.injEq] at hst
            obtain ⟨rfl, _⟩ := hst
            simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
            obtain ⟨⟨hop, haOk⟩, hbOk⟩ := hcond
            let giFb : GInstr := { instr := .fbin op m .f32 d a b, site := site, order := ord, strong := str, strongScope := scp }
            have hpe : pureExecStmt block ps pr (.instr giFb) =
                some ⟨pr.set B32 d.idx (pureMk2 (.fbin op m.recorded .f32) (pr.opnd a) (pr.opnd b)), [], [], [], [], false⟩ := by
              simp [giFb, pureExecStmt, gInstrGuardTermPure, pureStepInstr, stepGuardedPure, guardReadsPure]
            have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
              (fun _ _ hr' => by simp [readsFootprint] at hr') (fun _ hb => by cases hb) (fun _ hg => by cases hg)
            intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
            cases a with
            | reg ra =>
              cases b with
              | reg rb =>
                simp only [f32OpndOk, List.contains_eq_mem, decide_eq_true_eq] at haOk hbOk
                obtain ⟨xa, hxa⟩ := hf ra.idx haOk
                obtain ⟨xb, hxb⟩ := hf rb.idx hbOk
                have hbin : ∃ xr : 𝕜, FP.bin op (xa : ExtReal 𝕜) (xb : ExtReal 𝕜) = some (xr : ExtReal 𝕜) := by
                  rcases hop with (rfl | rfl) | rfl
                  · exact ⟨xa + xb, rfl⟩
                  · exact ⟨xa - xb, rfl⟩
                  · exact ⟨xa * xb, rfl⟩
                obtain ⟨xr, hxr⟩ := hbin
                set resF : 𝕜 := if m.sat then max 0 (min 1 xr) else xr
                have hsat_eq : (if m.sat then FP.sat (xr : ExtReal 𝕜) else (xr : ExtReal 𝕜)) = (resF : ExtReal 𝕜) := by
                  cases hm : m.sat
                  · simp [resF, hm]
                  · simp [resF, hm, FP.sat]
                have hex : exec (L.cta c.val) i_th.val (.fbin op m .f32 d (.reg ra) (.reg rb))
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp [exec, Thread.eval, hxa, hxb, FP.exactLanes, FP.elem, FP.ofVal, FTy.packed, FTy.fmt, hxr, hsat_eq, withSome]
                have hge : execG (L.cta c.val) i_th.val giFb
                    ((g.cta c).threads i_th).th (g.cta c).sh =
                    .next (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next (g.cta c).sh := by
                  simp only [execG, giFb]; exact execAccess_of_clean hwg htc (by simp [Thread.next, Thread.set, hwg]) hex
                have hdesc' := symStmt_instr_pure_describesVal hsym (fun _ _ _ _ _ hc => by cases hc)
                  (fun _ _ _ _ _ hc => by cases hc) hr hbase hrun (fun _ _ hr' => by simp [readsFootprint] at hr') hge
                have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
                    some (.next { th := (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next, cont := k } (g.cta c).sh) := by
                  simp [sexec, hcont, ← show giFb = { instr := .fbin op m .f32 d (.reg ra) (.reg rb), site := site, order := ord, strong := str, strongScope := scp } from rfl, hge]
                obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
                refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
                  hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
                exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
                  by rw [hth']; exact htc, by rw [hth'],
                  by rw [hth']; exact hdesc',
                  by rw [hth']; simpa [SymRegs.BaseReadsVal, PureRegs.toSymRegs_base, PureRegs.set, Thread.next, Thread.set] using hbase,
                  by rw [hth']; simpa [Thread.next, Thread.set] using noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
                  by rw [hth']; simpa [Thread.next, Thread.set] using isF32Regs_set_b32_num hf⟩
              | _ => simp [f32OpndOk] at hbOk
            | _ => simp [f32OpndOk] at haOk
      · -- ffma.f32
        rename_i m d a b c'
        split_ifs at h with hcond
        cases hst : pureStepInstr block ps pr (.ffma m .f32 d a b c') with
        | none => rw [hst] at h; cases h
        | some p =>
          rcases p with ⟨p', rs⟩
          cases rs with
          | cons _ _ => rw [hst] at h; cases h
          | nil =>
            rw [hst] at h; simp only [Option.some.injEq] at h; subst h
            simp only [pureStepInstr, Option.some.injEq, Prod.mk.injEq] at hst
            obtain ⟨rfl, _⟩ := hst
            simp only [Bool.and_eq_true] at hcond
            obtain ⟨⟨haOk, hbOk⟩, hcOk⟩ := hcond
            let giFma : GInstr := { instr := .ffma m .f32 d a b c', site := site, order := ord, strong := str, strongScope := scp }
            have hpe : pureExecStmt block ps pr (.instr giFma) =
                some ⟨pr.set B32 d.idx (pureMk3 (.ffma m.recorded .f32) (pr.opnd a) (pr.opnd b) (pr.opnd c')), [], [], [], [], false⟩ := by
              simp [giFma, pureExecStmt, gInstrGuardTermPure, pureStepInstr, stepGuardedPure, guardReadsPure]
            have hsym := pureExecStmt_sound (M₀ := M₀) hps hL hcluster hbx hby hbz hbsize c i_th hpe
              (fun _ _ hr' => by simp [readsFootprint] at hr') (fun _ hb => by cases hb) (fun _ hg => by cases hg)
            intro g k _ _ hnc hrun hwg htc hcont hr hbase hnp hf
            cases a with
            | reg ra =>
              cases b with
              | reg rb =>
                cases c' with
                | reg rc =>
                  simp only [f32OpndOk, List.contains_eq_mem, decide_eq_true_eq] at haOk hbOk hcOk
                  obtain ⟨xa, hxa⟩ := hf ra.idx haOk
                  obtain ⟨xb, hxb⟩ := hf rb.idx hbOk
                  obtain ⟨xc, hxc⟩ := hf rc.idx hcOk
                  set resF : 𝕜 := if m.sat then max 0 (min 1 (xa * xb + xc)) else (xa * xb + xc)
                  have hfma_eq : FP.fma (xa : ExtReal 𝕜) (xb : ExtReal 𝕜) (xc : ExtReal 𝕜) = some ((xa * xb + xc : 𝕜) : ExtReal 𝕜) := rfl
                  have hsat_eq : (if m.sat then FP.sat ((xa * xb + xc : 𝕜) : ExtReal 𝕜) else ((xa * xb + xc : 𝕜) : ExtReal 𝕜)) = (resF : ExtReal 𝕜) := by
                    cases hm : m.sat
                    · simp [resF, hm]
                    · simp [resF, hm, FP.sat]
                  have hex : exec (L.cta c.val) i_th.val (.ffma m .f32 d (.reg ra) (.reg rb) (.reg rc))
                      ((g.cta c).threads i_th).th (g.cta c).sh =
                      .next (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next (g.cta c).sh := by
                    simp only [exec, Thread.eval, hxa, hxb, hxc, FP.exactLanes, FP.elem, FP.ofVal, FTy.packed, FTy.fmt,
                      Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind, Option.bind_some, hfma_eq, hsat_eq, withSome]
                    rfl
                  have hge : execG (L.cta c.val) i_th.val giFma
                      ((g.cta c).threads i_th).th (g.cta c).sh =
                      .next (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next (g.cta c).sh := by
                    simp only [execG, giFma]; exact execAccess_of_clean hwg htc (by simp [Thread.next, Thread.set, hwg]) hex
                  have hdesc' := symStmt_instr_pure_describesVal hsym (fun _ _ _ _ _ hc => by cases hc)
                    (fun _ _ _ _ _ hc => by cases hc) hr hbase hrun (fun _ _ hr' => by simp [readsFootprint] at hr') hge
                  have hsex : sexec (L.cta c.val) i_th.val ((g.cta c).threads i_th) (g.cta c).sh =
                      some (.next { th := (((g.cta c).threads i_th).th.set d (.num .fp32 (resF : ExtReal 𝕜))).next, cont := k } (g.cta c).sh) := by
                    simp [sexec, hcont, ← show giFma = { instr := .ffma m .f32 d (.reg ra) (.reg rb) (.reg rc), site := site, order := ord, strong := str, strongScope := scp } from rfl, hge]
                  obtain ⟨hstep, hnc', hth', hoth', hctas', hgl'⟩ := sgrid_thread_step hnc hrun hsex
                  refine ⟨_, .single hstep, fun _ => sgrid_set_same_sh_global g c _,
                    hnc', hoth', hctas', (fun hc => by cases hc), fun _ => ?_⟩
                  exact ⟨by rw [hth']; exact hrun, by rw [hth']; exact hwg,
                    by rw [hth']; exact htc, by rw [hth'],
                    by rw [hth']; exact hdesc',
                    by rw [hth']; simpa [SymRegs.BaseReadsVal, PureRegs.toSymRegs_base, PureRegs.set, Thread.next, Thread.set] using hbase,
                    by rw [hth']; simpa [Thread.next, Thread.set] using noPair64_toSymRegs_set_bits (d := d) hnp (fun hw => by cases hw),
                    by rw [hth']; simpa [Thread.next, Thread.set] using isF32Regs_set_b32_num hf⟩
                | _ => simp [f32OpndOk] at hcOk
              | _ => simp [f32OpndOk] at hbOk
            | _ => simp [f32OpndOk] at haOk
      · -- catch-all prefix instruction
        cases hp : purePrefixTotal block ps pr (.instr { instr := ins }) with
        | none => rw [hp] at h; cases h
        | some p' =>
          rw [hp] at h; simp only [Option.some.injEq] at h; subst h
          exact doPrefix p' hp

/-- **Master Operational Multi-CTA `SGridStep*` Termination Theorem for Disjoint Loop-Free FP32 Kernels**
(`vec_add`, `scale_bias`, and any multi-CTA loop-free FP32 kernel whose active global loads stay at `M₀`). -/
theorem sgrid_simpleF32_terminates {block : Dim3} {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt} {res : SimpleF32Res}
    {regs : Fin L.nctaid.size → Fin E.ntid → RegFile 𝕜}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32) (hbsize : block.size < 2 ^ 32)
    (hchk : pureSimpleF32Total block ps (.const 1) initPureRegs0 [] body = some res)
    (hf32_param : ∀ off, (off, .w32, false) ∈ ps → ∃ x : 𝕜, L.param.load off .w32 = some (.num .fp32 (x : ExtReal 𝕜)))
    (hreads : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ r ∈ res.reads, r.1.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int 1) →
      ∃ (a : ℤ) (x : 𝕜), r.2.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int a) ∧
        0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0 ∧
        M₀.load a.toNat .w32 = some (.num .fp32 (x : ExtReal 𝕜)) ∧
        ∀ g, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g →
          g.global.load a.toNat .w32 = M₀.load a.toNat .w32)
    (hwrites : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ w ∈ res.writes, w.1.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int 1) →
      ∃ a, w.2.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int a) ∧
        0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0) :
    ∃ g_f : SGridConfig 𝕜 L.nctaid.size E.ntid,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by
  refine sgrid_terminates_of_threadTerm (envV := gridEnvV L E.ntid) (M₀ := M₀)
    (fun _ _ _ _ => rfl)
    (fun c i => by
      have h0 := PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀ (regs c i)
      refine ⟨h0.1, ?_⟩
      simpa [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init,
        Launch.sharedBase, Launch.cta, Launch.clustered, hcluster, Dim3.size, SymRegs.BaseReadsVal,
        PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0,
        PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0] using h0.2)
    fun c i => ?_
  let glP : Mem 𝕜 → Prop := fun M =>
    ∀ r ∈ res.reads, r.1.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int 1) →
      ∀ a, r.2.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int a) → M.load a.toNat .w32 = M₀.load a.toNat .w32
  have ht := pureSimpleF32Total_term (g₀ := SGridConfig.init body L regs M₀) hps hL hcluster
    hbx hby hbz hbsize c i hf32_param glP hchk rfl rfl
    (fun r hr hgd => by
      obtain ⟨a, x, ha, h0, hlt, halign, hM, _⟩ := hreads c i r hr hgd
      exact ⟨a, x, ha, h0, hlt, halign, hM, fun M hM' => hM' r hr hgd a ha⟩)
    (hwrites c i)
  refine ⟨res.regs.toSymRegs, res.exited, ?_⟩
  intro g k hreach hnc hrun hwg htc hcont hr hbase hnp
  have hgl : res.reads ≠ [] → glP g.global := fun _ r hr' hgd a ha => by
    obtain ⟨a', _, ha', _, _, _, _, hge⟩ := hreads c i r hr' hgd
    rw [ha, Option.some.injEq, Val.int.injEq] at ha'; subst ha'
    exact hge g hreach
  obtain ⟨g', hstep', _, hnc', hoth', hctas', heT, heF⟩ :=
    ht g k hreach hgl hnc hrun hwg htc hcont hr hbase hnp (fun _ hx => by cases hx)
  exact ⟨g', hstep', hnc', hoth', hctas', heT, fun hf0 => by
    obtain ⟨a1, a2, a3, a4, a5, a6, a7, _⟩ := heF hf0; exact ⟨a1, a2, a3, a4, a5, a6, a7⟩⟩

/-- **Operational `SGridStep*` Termination Theorem for Single-Thread In-Place FP32 Kernels**
(`scalar_axpy`, where `L.nctaid.size = 1` and `E.ntid = 1`, reading and overwriting the same address). -/
theorem sgrid_simpleF32_terminates_singleThread {block : Dim3} {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt} {res : SimpleF32Res}
    {regs : Fin L.nctaid.size → Fin E.ntid → RegFile 𝕜}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hm1 : L.nctaid.size = 1) (hn1 : E.ntid = 1)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32) (hbsize : block.size < 2 ^ 32)
    (hchk : pureSimpleF32Total block ps (.const 1) initPureRegs0 [] body = some res)
    (hf32_param : ∀ off, (off, .w32, false) ∈ ps → ∃ x : 𝕜, L.param.load off .w32 = some (.num .fp32 (x : ExtReal 𝕜)))
    (hreads : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ r ∈ res.reads, r.1.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int 1) →
      ∃ (a : ℤ) (x : 𝕜), r.2.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int a) ∧
        0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0 ∧
        M₀.load a.toNat .w32 = some (.num .fp32 (x : ExtReal 𝕜)))
    (hwrites : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ w ∈ res.writes, w.1.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int 1) →
      ∃ a, w.2.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int a) ∧
        0 ≤ a ∧ a < 2 ^ 64 ∧ a.toNat % 4 = 0) :
    ∃ g_f : SGridConfig 𝕜 L.nctaid.size E.ntid,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by
  let c0 : Fin L.nctaid.size := ⟨0, by omega⟩
  let i0 : Fin E.ntid := ⟨0, by omega⟩
  let g₀ := SGridConfig.init body L regs M₀
  have ht := pureSimpleF32Total_term (g₀ := g₀) hps hL hcluster hbx hby hbz hbsize c0 i0
    hf32_param (fun M => M = M₀) hchk rfl rfl
    (fun r hr hgd => by
      obtain ⟨a, x, ha, h0, hlt, halign, hM⟩ := hreads c0 i0 r hr hgd
      exact ⟨a, x, ha, h0, hlt, halign, hM, fun M hMeq => by rw [hMeq]⟩)
    (hwrites c0 i0)
  have h0 := PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c0 i0 M₀ (regs c0 i0)
  have hbase0 : PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0.BaseReadsVal (gridEnvV L E.ntid c0 i0) M₀
      (((g₀.cta c0).threads i0).th) := by
    simpa [g₀, SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init,
      Launch.sharedBase, Launch.cta, Launch.clustered, hcluster, Dim3.size, SymRegs.BaseReadsVal,
      PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0,
      PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0] using h0.2
  have hnp0 : NoPair64 (gridEnvV L E.ntid c0 i0) M₀ PtxSem.Symbolic.Reconstruct.StepVal.initSymRegs0
      (((g₀.cta c0).threads i0).th.regs) :=
    noPair64_init (gridEnvV L E.ntid c0 i0) M₀ (fun _ _ => rfl) _
  obtain ⟨g1, h1', _, hnc1, _, _, heT1, heF1⟩ :=
    ht g₀ [] .refl (fun _ => rfl) (by intro hc; cases hc) rfl rfl rfl rfl h0.1 hbase0 hnp0 (fun _ hx => by cases hx)
  cases he : res.exited with
  | true =>
    refine ⟨g1, h1', fun c i _ => ?_⟩
    have hc : c = c0 := Fin.ext (by omega)
    have hi : i = i0 := Fin.ext (by omega)
    subst hc; subst hi
    exact Or.inl (heT1 he)
  | false =>
    obtain ⟨_, _, _, hcont1, _, _, _, _⟩ := heF1 he
    refine ⟨g1, h1', fun c i _ => ?_⟩
    have hc : c = c0 := Fin.ext (by omega)
    have hi : i = i0 := Fin.ext (by omega)
    subst hc; subst hi
    exact Or.inr hcont1

end Core

end TensorLean.Spec.TerminationVal
