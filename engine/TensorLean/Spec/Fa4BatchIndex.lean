import TensorLean.Spec.BinSearchVal
import TensorLean.Spec.TerminationVal
import TensorLean.Spec.ValHelpers
import Spec.Lowering.MemSpec
import Reconstruct.SummaryTactic
import CuTe.flash_attention_4.src.flash_attn.cute.cu_blocks_kernel

/-!
# End-to-End Total Correctness of FA4 `CuBlocksToBatchKernel` (`TensorLean.Spec.Fa4BatchIndex`)

Zero-`sorryAx`, zero-`native_decide` total correctness bridge binding concrete multi-CTA
`SGridStep*` execution of FA4 `CuBlocksToBatchKernel` (SM90, SM100, and register-renamed
equivalents) directly to the official lowered `Spec.Lowering.MemSpec`:
1. **Operational Multi-CTA Termination**: `∃ g_f, SGridStep* (init ...) g_f ∧ g_f.Finished`
   (zero abstract `SyncBridge`/`NoCircularWait`), AND
2. **Literal Official Postcondition**:
   `∀ g_f, SGridStep* (init ...) g_f → g_f.Finished → ms.post L M₀ (CellFnMem.of g_f.global)`.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

namespace TensorLean.Spec.Fa4BatchIndex

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.Bridge PtxSem.Symbolic.Reconstruct.StructuralCert
open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert
open PtxSem.Symbolic.Reconstruct.PureCert PtxSem.Symbolic.Reconstruct.Summary
open PtxSem.Symbolic.Reconstruct.SummaryTactic
open _root_.Spec Spec.Lowering Frontend
open CuTe.flash_attention_4.src.flash_attn.cute.cu_blocks_kernel
open TensorLean.Spec.BinSearchVal TensorLean.Spec.TerminationVal

def parameters : List ParamSpec := [(0, .w64, true), (8, .w32, true), (16, .w64, true), (24, .w32, true)]

private def summary : KernelSummary :=
  { ntid := 128, params := parameters.map fun p => (p.1, p.2.1)
    writes := [{
      guard := .const 1, addr := .const 0, bytes := 4, span := 1,
      elem := {view := 0, indices := parameters.map fun p => .var (.param p.1 p.2.1)},
      value := .const 0, reads := [], writerCta := [], writerThread := .const 0 }] }

/-! ## 1. Register-Allocation-Invariant `.int`-Only Store Checker

Verifies statically (by `rfl`) that every `.st .global _ .w32` in `body` stores a guaranteed
`Val.int` (never `Val.pair`), starting from arbitrary initial `regs`, closing the `Val.Agree.intPair`
gap between `GridSoundVal` and `SrcType.decode (.int .w32 true)`. -/

private def opndIsInt32 (defs : List Nat) : Operand B32 → Bool
  | .imm _ => true
  | .reg r => defs.contains r.idx
  | .shared _ => false

private def instrIsInt32 (defs : List Nat) : Instr → Option (List Nat)
  | .ret => some defs
  | .noEffect _ => some defs
  | .ld sp t w d a =>
    match sp, w, a with
    | .param, .w32, .imm off =>
      if t.width == .w32 && (off == 8 || off == 24) then some (d.idx :: defs) else none
    | .global, .w32, _ => some (defs.filter (· != d.idx))
    | .param, .w64, _ => some defs
    | _, _, _ => none
  | .st sp t w _ v =>
    match sp, w with
    | .global, .w32 => if t.width == .w32 && opndIsInt32 defs v then some defs else none
    | _, _ => none
  | .ibin _ t d a b =>
    match t with
    | ⟨_, .w32⟩ =>
      if opndIsInt32 defs a && opndIsInt32 defs b then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | ⟨_, .w64⟩ => some defs
    | _ => none
  | .shl t d a b =>
    match t with
    | ⟨_, .w32⟩ =>
      if opndIsInt32 defs a && opndIsInt32 defs b then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | ⟨_, .w64⟩ => some defs
    | _ => none
  | .shr t d a b =>
    match t with
    | ⟨_, .w32⟩ =>
      if opndIsInt32 defs a && opndIsInt32 defs b then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | ⟨_, .w64⟩ => some defs
    | _ => none
  | .madLo t d a b c =>
    match t with
    | ⟨_, .w32⟩ =>
      if opndIsInt32 defs a && opndIsInt32 defs b && opndIsInt32 defs c then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | ⟨_, .w64⟩ => some defs
    | _ => none
  | .mulWide t _ _ _ => match t with | ⟨_, .w32⟩ => some defs | _ => none
  | .madWide t _ _ _ _ => match t with | ⟨_, .w32⟩ => some defs | _ => none
  | .setp _ _ _ _ _ => some defs
  | .pbin _ _ _ _ => some defs
  | .pnot _ _ => some defs
  | .cvtaToGlobal _ _ => some defs
  | .movSReg d _ => some (d.idx :: defs)
  | .mov τ d s =>
    match τ, d, s with
    | .bits .w32, d, s =>
      if opndIsInt32 defs s then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | .bits .w64, _, _ => some defs
    | .pred, _, _ => some defs
    | _, _, _ => none
  | .selp t d a b _ =>
    match t with
    | ⟨_, .w32⟩ =>
      if opndIsInt32 defs a && opndIsInt32 defs b then some (d.idx :: defs) else some (defs.filter (· != d.idx))
    | ⟨_, .w64⟩ => some defs
    | _ => none
  | .cvt _ _ dt st dw _ d _ =>
    match dt, st, dw, d with
    | .int _ _, .int _ _, .w32, d => some (defs.filter (· != d.idx))
    | .int _ _, .int _ _, .w64, _ => some defs
    | _, _, _, _ => none
  | _ => none

def intWriteStmt (defs : List Nat) : Stmt → Option (List Nat)
  | .skip => some defs
  | .seq s₁ s₂ => (intWriteStmt defs s₁).bind (intWriteStmt · s₂)
  | .ite _ s₁ s₂ =>
    match intWriteStmt defs s₁, intWriteStmt defs s₂ with
    | some d₁, some d₂ => some (d₁.filter (d₂.contains ·))
    | _, _ => none
  | .doWhile b _ =>
    match intWriteStmt defs b with
    | some d' => if defs.all (d'.contains ·) then some defs else none
    | none => none
  | .instr { guard := none, instr := ins, .. } => instrIsInt32 defs ins
  | _ => none

/-- Combined kernel-reducible checker for FA4 `CuBlocksToBatchKernel`:
    value soundness + operational totality + `.int`-only `.w32` global stores. -/
def checkFa4MemSpecTotal (body : Stmt) : Bool :=
  checkFa4Total parameters body && (intWriteStmt [] body).isSome

section IntWriteSoundness
variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

private def IsIntB32 (defs : List Nat) (rf : RegFile 𝕜) : Prop :=
  ∀ idx ∈ defs, ∃ z : ℤ, rf.b32 idx = .int z

private theorem isIntB32_mono {d₁ d₂ : List Nat} {rf : RegFile 𝕜}
    (hsub : ∀ x ∈ d₁, x ∈ d₂) (h : IsIntB32 d₂ rf) : IsIntB32 d₁ rf :=
  fun idx hidx => h idx (hsub idx hidx)

private theorem isIntB32_set_int {defs : List Nat} {rf : RegFile 𝕜} {d : Reg B32} {z : ℤ}
    (h : IsIntB32 defs rf) : IsIntB32 (d.idx :: defs) (rf.set d (.int z)) := by
  intro idx hidx
  simp only [List.mem_cons] at hidx
  rcases hidx with rfl | hmem
  · exact ⟨z, by simp [RegFile.set, upd]⟩
  · by_cases heq : idx = d.idx
    · subst heq; exact ⟨z, by simp [RegFile.set, upd]⟩
    · simp only [RegFile.set, upd, heq, ↓reduceIte]; exact h idx hmem

private theorem isIntB32_set_filter {defs : List Nat} {rf : RegFile 𝕜} {d : Reg B32} {v : Val 𝕜}
    (h : IsIntB32 defs rf) : IsIntB32 (defs.filter (· != d.idx)) (rf.set d v) := by
  intro idx hidx
  simp only [List.mem_filter, bne_iff_ne] at hidx
  simp only [RegFile.set, upd, hidx.2, ↓reduceIte]
  exact h idx hidx.1

private theorem isIntB32_set_other {defs : List Nat} {rf : RegFile 𝕜} {τ : Ty} {d : Reg τ} {v : τ.Holds 𝕜}
    (hne : τ ≠ B32) (h : IsIntB32 defs rf) : IsIntB32 defs (rf.set d v) := by
  cases τ with
  | pred => exact h
  | bits w =>
    cases w with
    | w32 => exact absurd rfl hne
    | w8 | w16 | w64 | w128 => exact h

private theorem opndIsInt32_eval {defs : List Nat} {th : Thread 𝕜} {o : Operand B32}
    (hnp : IsIntB32 defs th.regs) (hok : opndIsInt32 defs o = true) :
    ∃ z : ℤ, th.eval o = .int z := by
  cases o with
  | imm z => exact ⟨z % 2 ^ Width.w32.bits, rfl⟩
  | reg r =>
    simp only [opndIsInt32, List.contains_eq_mem, decide_eq_true_eq] at hok
    exact hnp r.idx hok
  | shared _ => simp [opndIsInt32] at hok

private theorem opndIsInt32_int? {defs : List Nat} {th : Thread 𝕜} {o : Operand B32}
    (hnp : IsIntB32 defs th.regs) (hok : opndIsInt32 defs o = true) :
    ∃ z : ℤ, th.int? o = some z := by
  obtain ⟨z, hz⟩ := opndIsInt32_eval hnp hok
  exact ⟨z, by simp [Thread.int?, hz]⟩

private inductive IntWriteCont : List Nat → List Stmt → Prop where
  | nil (defs : List Nat) : IntWriteCont defs []
  | cons {defs defs' : List Nat} {s : Stmt} {k : List Stmt}
      (hs : intWriteStmt defs s = some defs')
      (hk : IntWriteCont defs' k) : IntWriteCont defs (s :: k)
  | weaken {d₁ d₂ : List Nat} {k : List Stmt}
      (hsub : ∀ x ∈ d₁, x ∈ d₂)
      (hk : IntWriteCont d₁ k) : IntWriteCont d₂ k

private theorem exec_withSome_b32_filter {defs : List Nat} {th th' : Thread 𝕜} {sh sh' : CTAShared 𝕜}
    {d : Reg B32} {ov : Option (Val 𝕜)} {msg : String}
    (hnp : IsIntB32 defs th.regs)
    (hex : withSome ov msg (fun v => .next (th.set d v).next sh) = .next th' sh') :
    IsIntB32 (defs.filter (· != d.idx)) th'.regs := by
  cases ov with
  | none => cases hex
  | some v =>
    simp only [withSome, Outcome.next.injEq] at hex
    obtain ⟨rfl, rfl⟩ := hex
    simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp

private theorem exec_withSome_b32_unchanged {τ : Ty} (hne : τ ≠ B32)
    {defs : List Nat} {th th' : Thread 𝕜} {sh sh' : CTAShared 𝕜} {d : Reg τ} {ov : Option (τ.Holds 𝕜)} {msg : String}
    (hnp : IsIntB32 defs th.regs)
    (hex : withSome ov msg (fun v => .next (th.set d v).next sh) = .next th' sh') :
    IsIntB32 defs th'.regs := by
  cases ov with
  | none => cases hex
  | some v =>
    simp only [withSome, Outcome.next.injEq] at hex
    obtain ⟨rfl, rfl⟩ := hex
    simpa [Thread.next, Thread.set] using isIntB32_set_other hne hnp

private theorem exec_withIntOr_pred {P : Thread 𝕜 → CTAShared 𝕜 → Prop}
    {th th' : Thread 𝕜} {sh' : CTAShared 𝕜} {w : Width} {o : Operand (.bits w)}
    {fb : Outcome 𝕜} {k : ℤ → Outcome 𝕜}
    (hfb : fb = .next th' sh' → P th' sh')
    (hk : ∀ x, k x = .next th' sh' → P th' sh')
    (hex : withIntOr th o fb k = .next th' sh') : P th' sh' := by
  unfold withIntOr at hex
  cases h : (th.eval o).bits? w with
  | none => rw [h] at hex; exact hfb hex
  | some x => rw [h] at hex; exact hk x hex

private theorem exec_withInt_pred {P : Thread 𝕜 → CTAShared 𝕜 → Prop}
    {th th' : Thread 𝕜} {sh' : CTAShared 𝕜} {w : Width} {o : Operand (.bits w)}
    {k : ℤ → Outcome 𝕜}
    (hk : ∀ x, k x = .next th' sh' → P th' sh')
    (hex : withInt th o k = .next th' sh') : P th' sh' := by
  unfold withInt at hex
  cases h : (th.eval o).bits? w with
  | none => rw [h] at hex; cases hex
  | some x => rw [h] at hex; exact hk x hex

private theorem exec_instrIsInt32_regs {L_cta : Launch 𝕜} {tid : Nat}
    {defs defs' : List Nat} {th th' : Thread 𝕜} {sh sh' : CTAShared 𝕜}
    (hp8 : ∃ z, L_cta.param.load 8 .w32 = some (.int z))
    (hp24 : ∃ z, L_cta.param.load 24 .w32 = some (.int z))
    {ins : Instr}
    (hnp : IsIntB32 defs th.regs)
    (hchk : instrIsInt32 defs ins = some defs')
    (hex : exec L_cta tid ins th sh = .next th' sh') :
    IsIntB32 defs' th'.regs := by
  cases ins with
  | ret =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex; exact hnp
  | noEffect _ =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex; exact hnp
  | ld sp t w d a =>
    cases sp with
    | param =>
      cases w with
      | w32 =>
        cases a with
        | imm off =>
          simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
          simp only [Option.some.injEq] at hchk; subst hchk
          simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hcond
          obtain ⟨htw, hoff⟩ := hcond
          simp only [exec, withSome] at hex
          cases ha : th.addrIn? .param (.imm off) with
          | none => rw [ha] at hex; cases hex
          | some addr =>
            rw [ha] at hex; dsimp only at hex
            have haddr_eq : addr = off.toNat := by
              rcases hoff with rfl | rfl <;>
                (simp [Thread.addrIn?, Thread.addr?, Space.addrTy, Width.bits] at ha; exact ha.symm)
            subst haddr_eq
            cases hpl : L_cta.placeOf tid .param off.toNat t.width.bytes with
            | none => rw [hpl] at hex; cases hex
            | some p =>
              rw [hpl] at hex; dsimp only at hex; split_ifs at hex
              cases hld : (L_cta.read sh (L_cta.spaceAt .param off.toNat t.width.bytes)).load p t.width with
              | none => rw [hld] at hex; cases hex
              | some v =>
                rw [hld] at hex; dsimp only at hex
                cases hwid : t.widen .w32 v with
                | none => rw [hwid] at hex; cases hex
                | some v' =>
                  rw [hwid] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
                  have hv_eq : v = v' := by simp [ITy.widen, htw] at hwid; exact hwid
                  subst hv_eq
                  have hpl_eq : p = off.toNat := by simp [Launch.placeOf] at hpl; exact hpl.symm
                  subst hpl_eq
                  have hld' : L_cta.param.load off.toNat .w32 = some v := by
                    simpa [Launch.read, Launch.spaceAt, htw] using hld
                  have hv_int : ∃ z, v = .int z := by
                    rcases hoff with rfl | rfl
                    · obtain ⟨z, hz⟩ := hp8
                      change L_cta.param.load 8 .w32 = some v at hld'
                      rw [hz, Option.some.injEq] at hld'; exact ⟨z, hld'.symm⟩
                    · obtain ⟨z, hz⟩ := hp24
                      change L_cta.param.load 24 .w32 = some v at hld'
                      rw [hz, Option.some.injEq] at hld'; exact ⟨z, hld'.symm⟩
                  obtain ⟨z, rfl⟩ := hv_int
                  simpa [Thread.next, Thread.set] using isIntB32_set_int hnp
        | _ => cases hchk
      | w64 =>
        simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
        simp only [exec, withSome] at hex
        cases ha : th.addrIn? .param a with
        | none => rw [ha] at hex; cases hex
        | some addr =>
          rw [ha] at hex; dsimp only at hex
          cases hpl : L_cta.placeOf tid .param addr t.width.bytes with
          | none => rw [hpl] at hex; cases hex
          | some p =>
            rw [hpl] at hex; dsimp only at hex; split_ifs at hex
            cases hld : (L_cta.read sh (L_cta.spaceAt .param addr t.width.bytes)).load p t.width with
            | none => rw [hld] at hex; cases hex
            | some v =>
              rw [hld] at hex; dsimp only at hex
              cases hwid : t.widen .w64 v with
              | none => rw [hwid] at hex; cases hex
              | some v' =>
                rw [hwid] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
                simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
      | _ => cases hchk
    | global =>
      cases w with
      | w32 =>
        simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
        simp only [exec, withSome] at hex
        cases ha : th.addrIn? .global a with
        | none => rw [ha] at hex; cases hex
        | some addr =>
          rw [ha] at hex; dsimp only at hex
          cases hpl : L_cta.placeOf tid .global addr t.width.bytes with
          | none => rw [hpl] at hex; cases hex
          | some p =>
            rw [hpl] at hex; dsimp only at hex; split_ifs at hex
            cases hld : (L_cta.read sh (L_cta.spaceAt .global addr t.width.bytes)).load p t.width with
            | none => rw [hld] at hex; cases hex
            | some v =>
              rw [hld] at hex; dsimp only at hex
              cases hwid : t.widen .w32 v with
              | none => rw [hwid] at hex; cases hex
              | some v' =>
                rw [hwid] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
                simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp
      | _ => cases hchk
    | _ => cases hchk
  | st sp t w a v =>
    cases sp with
    | global =>
      cases w with
      | w32 =>
        simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
        simp only [Option.some.injEq] at hchk; subst hchk
        simp only [exec, withSome] at hex
        cases ha : th.addrIn? .global a with
        | none => rw [ha] at hex; cases hex
        | some addr =>
          rw [ha] at hex; dsimp only at hex
          cases hpl : L_cta.placeOf tid .global addr t.width.bytes with
          | none => rw [hpl] at hex; cases hex
          | some p =>
            rw [hpl] at hex; dsimp only at hex; split_ifs at hex
            cases hch : Val.chop .w32 t.width (th.eval v) with
            | none => rw [hch] at hex; cases hex
            | some vc =>
              rw [hch] at hex; dsimp only at hex
              cases hwr : sh.write (L_cta.spaceAt .global addr t.width.bytes) p t.width vc with
              | none => rw [hwr] at hex; cases hex
              | some sh1 =>
                rw [hwr] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex; exact hnp
      | _ => cases hchk
    | _ => cases hchk
  | ibin op t d a b =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [Bool.and_eq_true] at hcond
        obtain ⟨xa, hxa⟩ := opndIsInt32_eval hnp hcond.1
        obtain ⟨xb, hxb⟩ := opndIsInt32_eval hnp hcond.2
        simp only [exec, hxa, hxb, withIntOr, Val.bits?, withSome] at hex
        cases hev : op.eval ⟨tb, .w32⟩ (ITy.read ⟨tb, .w32⟩ xa) (ITy.read ⟨tb, .w32⟩ xb) with
        | none => rw [hev] at hex; cases hex
        | some z =>
          rw [hev] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
          simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_int hnp
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [exec] at hex
        split at hex
        · simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
          simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp
        · exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
            (fun hfb => exec_withSome_b32_filter hnp hfb)
            (fun xa hka => exec_withIntOr_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
              (fun hfb => exec_withSome_b32_filter hnp hfb)
              (fun xb hkb => by
                cases hev : op.eval ⟨tb, .w32⟩ (ITy.read ⟨tb, .w32⟩ xa) (ITy.read ⟨tb, .w32⟩ xb) with
                | none => simp [withSome, hev] at hkb
                | some z =>
                  simp only [withSome, hev, Outcome.next.injEq] at hkb; obtain ⟨rfl, rfl⟩ := hkb
                  simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_filter hnp)
              hka)
            hex
    | w64 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec] at hex
      split at hex
      · simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
        simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
      · exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun hfb => exec_withSome_b32_unchanged (τ := B64) (by decide) hnp hfb)
          (fun xa hka => exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
            (fun hfb => exec_withSome_b32_unchanged (τ := B64) (by decide) hnp hfb)
            (fun xb hkb => by
              cases hev : op.eval ⟨tb, .w64⟩ (ITy.read ⟨tb, .w64⟩ xa) (ITy.read ⟨tb, .w64⟩ xb) with
              | none => simp [withSome, hev] at hkb
              | some z =>
                simp only [withSome, hev, Outcome.next.injEq] at hkb; obtain ⟨rfl, rfl⟩ := hkb
                simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp)
            hka)
          hex
    | _ => cases hchk
  | shl t d a b =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [Bool.and_eq_true] at hcond
        obtain ⟨xa, hxa⟩ := opndIsInt32_eval hnp hcond.1
        obtain ⟨xb, hxb⟩ := opndIsInt32_eval hnp hcond.2
        simp only [exec, withInt, withIntOr, hxa, hxb, Val.bits?, Outcome.next.injEq] at hex
        obtain ⟨rfl, rfl⟩ := hex; simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_int hnp
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [exec] at hex
        refine exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs) (fun k hk => ?_) hex
        have hbyBits : Unit → withIntOr th a
            (withSome (laneShift true .w32 (th.eval a) k.toNat) "integer operand holds a float without exact bits"
              (fun r => .next (th.set d r).next sh))
            (fun x => .next (th.setInt d (x * 2 ^ min k.toNat Width.w32.bits)).next sh) = .next th' sh' →
            IsIntB32 (defs.filter (· != d.idx)) th'.regs := fun _ hbb =>
          exec_withIntOr_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
            (fun hfb => exec_withSome_b32_filter hnp hfb)
            (fun _ hkx => by
              simp only [Outcome.next.injEq] at hkx; obtain ⟨rfl, rfl⟩ := hkx
              simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_filter hnp)
            hbb
        cases hva : th.eval a with
        | int _ => rw [hva] at hk; dsimp only at hk; exact hbyBits () (by rw [hva]; exact hk)
        | num _ _ => rw [hva] at hk; dsimp only at hk; exact hbyBits () (by rw [hva]; exact hk)
        | pair lo hi =>
          cases lo with
          | num _ _ =>
            rw [hva] at hk; dsimp only [Width.half?] at hk
            split_ifs at hk
            · simp only [Outcome.next.injEq] at hk; obtain ⟨rfl, rfl⟩ := hk
              simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp
            · exact hbyBits () (by rw [hva]; exact hk)
          | int _ | pair _ _ => rw [hva] at hk; exact hbyBits () (by rw [hva]; exact hk)
    | w64 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec] at hex
      refine exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs) (fun k hk => ?_) hex
      have hbyBits : Unit → withIntOr th a
          (withSome (laneShift true .w64 (th.eval a) k.toNat) "integer operand holds a float without exact bits"
            (fun r => .next (th.set d r).next sh))
          (fun x => .next (th.setInt d (x * 2 ^ min k.toNat Width.w64.bits)).next sh) = .next th' sh' →
          IsIntB32 defs th'.regs := fun _ hbb =>
        exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun hfb => exec_withSome_b32_unchanged (τ := B64) (by decide) hnp hfb)
          (fun _ hkx => by
            simp only [Outcome.next.injEq] at hkx; obtain ⟨rfl, rfl⟩ := hkx
            simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp)
          hbb
      cases hva : th.eval a with
      | int _ => rw [hva] at hk; dsimp only at hk; exact hbyBits () (by rw [hva]; exact hk)
      | num _ _ => rw [hva] at hk; dsimp only at hk; exact hbyBits () (by rw [hva]; exact hk)
      | pair lo hi =>
        cases lo with
        | num _ _ =>
          rw [hva] at hk; dsimp only [Width.half?] at hk
          split_ifs at hk
          · simp only [Outcome.next.injEq] at hk; obtain ⟨rfl, rfl⟩ := hk
            simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
          · exact hbyBits () (by rw [hva]; exact hk)
        | int _ | pair _ _ => rw [hva] at hk; exact hbyBits () (by rw [hva]; exact hk)
    | _ => cases hchk
  | shr t d a b =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [Bool.and_eq_true] at hcond
        obtain ⟨xa, hxa⟩ := opndIsInt32_eval hnp hcond.1
        obtain ⟨xb, hxb⟩ := opndIsInt32_eval hnp hcond.2
        simp only [exec, withIntOr, withInt, hxa, hxb, Val.bits?, Outcome.next.injEq] at hex
        obtain ⟨rfl, rfl⟩ := hex; simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_int hnp
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [exec] at hex
        exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
          (fun hfb => exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
            (fun _ hkx => exec_withSome_b32_filter hnp hkx) hfb)
          (fun _ hka => exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
            (fun _ hkx => by
              simp only [Outcome.next.injEq] at hkx; obtain ⟨rfl, rfl⟩ := hkx
              simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_filter hnp) hka)
          hex
    | w64 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec] at hex
      exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun hfb => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun _ hkx => exec_withSome_b32_unchanged (τ := B64) (by decide) hnp hkx) hfb)
        (fun _ hka => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun _ hkx => by
            simp only [Outcome.next.injEq] at hkx; obtain ⟨rfl, rfl⟩ := hkx
            simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp) hka)
        hex
    | _ => cases hchk
  | madLo t d a b c =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [Bool.and_eq_true] at hcond
        obtain ⟨xa, hxa⟩ := opndIsInt32_eval hnp hcond.1.1
        obtain ⟨xb, hxb⟩ := opndIsInt32_eval hnp hcond.1.2
        obtain ⟨xc, hxc⟩ := opndIsInt32_eval hnp hcond.2
        simp only [exec, withInt, hxa, hxb, hxc, Val.bits?, Outcome.next.injEq] at hex
        obtain ⟨rfl, rfl⟩ := hex; simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_int hnp
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [exec] at hex
        exact exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
          (fun _ ha => exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
            (fun _ hb => exec_withInt_pred (P := fun th' _ => IsIntB32 (defs.filter (· != d.idx)) th'.regs)
              (fun _ hc => by
                simp only [Outcome.next.injEq] at hc; obtain ⟨rfl, rfl⟩ := hc
                simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_filter hnp) hb) ha) hex
    | w64 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec] at hex
      exact exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun _ ha => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun _ hb => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
            (fun _ hc => by
              simp only [Outcome.next.injEq] at hc; obtain ⟨rfl, rfl⟩ := hc
              simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp) hb) ha) hex
    | _ => cases hchk
  | mulWide t d a b =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec, reduceCtorEq, ↓reduceIte] at hex
      exact exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun _ ha => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun _ hb => by
            simp only [Outcome.next.injEq] at hb; obtain ⟨rfl, rfl⟩ := hb
            simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp) ha) hex
    | _ => cases hchk
  | madWide t d a b c =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec, reduceCtorEq, ↓reduceIte] at hex
      exact exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun _ ha => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun _ hb => exec_withInt_pred (P := fun th' _ => IsIntB32 defs th'.regs)
            (fun _ hc => by
              simp only [Outcome.next.injEq] at hc; obtain ⟨rfl, rfl⟩ := hc
              simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp) hb) ha) hex
    | _ => cases hchk
  | setp cmp t d a b =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec] at hex
    split_ifs at hex
    · exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun hfb => exec_withSome_b32_unchanged (τ := .pred) (by decide) hnp hfb)
        (fun _ hka => exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun hfb => exec_withSome_b32_unchanged (τ := .pred) (by decide) hnp hfb)
          (fun _ hkb => by
            simp only [Outcome.next.injEq] at hkb; obtain ⟨rfl, rfl⟩ := hkb
            simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := .pred) (by decide) hnp)
          hka)
        hex
    · exact exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
        (fun hfb => exec_withSome_b32_unchanged (τ := .pred) (by decide) hnp hfb)
        (fun _ hka => exec_withIntOr_pred (P := fun th' _ => IsIntB32 defs th'.regs)
          (fun hfb => exec_withSome_b32_unchanged (τ := .pred) (by decide) hnp hfb)
          (fun _ hkb => by
            simp only [Outcome.next.injEq] at hkb; obtain ⟨rfl, rfl⟩ := hkb
            simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := .pred) (by decide) hnp)
          hka)
        hex
  | pbin _ _ _ _ =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
    simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := .pred) (by decide) hnp
  | pnot _ _ =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
    simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := .pred) (by decide) hnp
  | cvtaToGlobal d s =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, withInt] at hex
    cases hb : (th.eval s).bits? .w64 with
    | none => rw [hb] at hex; cases hex
    | some z =>
      rw [hb] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
      simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
  | movSReg d r =>
    simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
    simp only [exec, withSome] at hex; split_ifs at hex
    cases hs : L_cta.sreg tid r with
    | none => rw [hs] at hex; cases hex
    | some v =>
      rw [hs] at hex; simp only [Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
      simpa [Thread.next, Thread.setInt, Thread.set] using isIntB32_set_int hnp
  | mov τ d s =>
    cases τ with
    | pred =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
      simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := .pred) (by decide) hnp
    | bits w =>
      cases w with
      | w32 =>
        simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
        simp only [instrIsInt32] at hchk; split_ifs at hchk with hs_ok
        · simp only [Option.some.injEq] at hchk; subst hchk
          obtain ⟨z, hz⟩ := opndIsInt32_eval hnp hs_ok
          simpa [Thread.next, Thread.set, hz] using isIntB32_set_int hnp
        · simp only [Option.some.injEq] at hchk; subst hchk
          simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp
      | w64 =>
        simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
        simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
        simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
      | _ => cases hchk
  | selp t d a b c =>
    rcases t with ⟨tb, w⟩
    cases w with
    | w32 =>
      simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
      simp only [instrIsInt32] at hchk; split_ifs at hchk with hcond
      · simp only [Option.some.injEq] at hchk; subst hchk
        simp only [Bool.and_eq_true] at hcond
        obtain ⟨za, hza⟩ := opndIsInt32_eval hnp hcond.1
        obtain ⟨zb, hzb⟩ := opndIsInt32_eval hnp hcond.2
        by_cases hc : th.eval c
        · simpa [Thread.next, Thread.set, hc, hza] using isIntB32_set_int hnp
        · simpa [Thread.next, Thread.set, hc, hzb] using isIntB32_set_int hnp
      · simp only [Option.some.injEq] at hchk; subst hchk
        simpa [Thread.next, Thread.set] using isIntB32_set_filter hnp
    | w64 =>
      simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
      simp only [exec, Outcome.next.injEq] at hex; obtain ⟨rfl, rfl⟩ := hex
      simpa [Thread.next, Thread.set] using isIntB32_set_other (τ := B64) (by decide) hnp
    | _ => cases hchk
  | cvt irnd m dt st dw sw d s =>
    cases dt with
    | int s1 w1 =>
      cases st with
      | int s2 w2 =>
        cases dw with
        | w32 =>
          simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
          simp only [exec] at hex
          have hput : ∀ (v : Val 𝕜),
              withSome ((CTy.int s1 w1).ity.widen .w32 v) "cvt of a non-integer into a wider register"
                (fun v => Outcome.next (th.set d v).next sh) = .next th' sh' →
              IsIntB32 (defs.filter (· != d.idx)) th'.regs :=
            fun _ hp => exec_withSome_b32_filter hnp hp
          cases hch : Val.chop sw (CTy.int s2 w2).width (th.eval s) with
          | none => rw [hch] at hex; cases hex
          | some v =>
            rw [hch] at hex; dsimp only [withSome] at hex
            by_cases hsat : m.sat = true
            · simp [hsat] at hex
            · simp only [hsat, ↓reduceIte] at hex
              cases hv : v with
              | int z =>
                rw [hv] at hex; dsimp only at hex
                cases hvb : Val.bits? w2 (Val.int z : Val 𝕜) with
                | none => rw [hvb] at hex; cases hex
                | some zb => rw [hvb] at hex; exact hput _ hex
              | num f x =>
                rw [hv] at hex; dsimp only at hex
                by_cases hcond : s2 = false ∧ f.regWidth? = some w2 ∧ w2.double? = some w1
                · simp only [hcond, ↓reduceIte] at hex; exact hput _ hex
                · simp only [hcond, ↓reduceIte] at hex
                  cases hvb : Val.bits? w2 (.num f x) with
                  | none => rw [hvb] at hex; cases hex
                  | some zb => rw [hvb] at hex; exact hput _ hex
              | pair lo hi =>
                rw [hv] at hex; dsimp only at hex
                by_cases hcond : w1.double? = some w2
                · simp only [hcond, ↓reduceIte] at hex; exact hput _ hex
                · simp only [hcond, ↓reduceIte] at hex
                  cases hvb : Val.bits? w2 (.pair lo hi) with
                  | none => rw [hvb] at hex; cases hex
                  | some zb => rw [hvb] at hex; exact hput _ hex
        | w64 =>
          simp only [instrIsInt32, Option.some.injEq] at hchk; subst hchk
          simp only [exec] at hex
          have hput : ∀ (v : Val 𝕜),
              withSome ((CTy.int s1 w1).ity.widen .w64 v) "cvt of a non-integer into a wider register"
                (fun v => Outcome.next (th.set d v).next sh) = .next th' sh' →
              IsIntB32 defs th'.regs :=
            fun _ hp => exec_withSome_b32_unchanged (τ := B64) (by decide) hnp hp
          cases hch : Val.chop sw (CTy.int s2 w2).width (th.eval s) with
          | none => rw [hch] at hex; cases hex
          | some v =>
            rw [hch] at hex; dsimp only [withSome] at hex
            by_cases hsat : m.sat = true
            · simp [hsat] at hex
            · simp only [hsat, ↓reduceIte] at hex
              cases hv : v with
              | int z =>
                rw [hv] at hex; dsimp only at hex
                cases hvb : Val.bits? w2 (Val.int z : Val 𝕜) with
                | none => rw [hvb] at hex; cases hex
                | some zb => rw [hvb] at hex; exact hput _ hex
              | num f x =>
                rw [hv] at hex; dsimp only at hex
                by_cases hcond : s2 = false ∧ f.regWidth? = some w2 ∧ w2.double? = some w1
                · simp only [hcond, ↓reduceIte] at hex; exact hput _ hex
                · simp only [hcond, ↓reduceIte] at hex
                  cases hvb : Val.bits? w2 (.num f x) with
                  | none => rw [hvb] at hex; cases hex
                  | some zb => rw [hvb] at hex; exact hput _ hex
              | pair lo hi =>
                rw [hv] at hex; dsimp only at hex
                by_cases hcond : w1.double? = some w2
                · simp only [hcond, ↓reduceIte] at hex; exact hput _ hex
                · simp only [hcond, ↓reduceIte] at hex
                  cases hvb : Val.bits? w2 (.pair lo hi) with
                  | none => rw [hvb] at hex; cases hex
                  | some zb => rw [hvb] at hex; exact hput _ hex
        | _ => cases hchk
      | _ => cases hchk
    | _ => cases hchk
  | _ => cases hchk

private theorem sexec_instr_next' {L : Launch 𝕜} {tid : Nat} {gi : GInstr} {k : List Stmt}
    {th : Thread 𝕜} {st' : SThread 𝕜} {sh sh' : CTAShared 𝕜}
    (h : sexec L tid ⟨th, .instr gi :: k⟩ sh = some (.next st' sh')) :
    ∃ th1, execG L tid gi th sh = .next th1 sh' ∧ st' = ⟨th1, k⟩ := by
  simp only [sexec] at h
  split at h
  · cases h
  · cases hge : execG L tid gi th sh with
    | next th1 sh1 =>
      rw [hge] at h
      simp only [Option.some.injEq, SOutcome.next.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨th1, rfl, rfl⟩
    | block => rw [hge] at h; cases h
    | wrong _ => rw [hge] at h; cases h

private theorem sexec_intWriteCont_pres {L_cta : Launch 𝕜} {tid : Nat}
    {defs : List Nat} {st st' : SThread 𝕜} {sh sh' : CTAShared 𝕜}
    (hnp : IsIntB32 defs st.th.regs)
    (hc : IntWriteCont defs st.cont)
    (hp8 : ∃ z, L_cta.param.load 8 .w32 = some (.int z))
    (hp24 : ∃ z, L_cta.param.load 24 .w32 = some (.int z))
    (hstep : sexec L_cta tid st sh = some (.next st' sh')) :
    ∃ defs', IsIntB32 defs' st'.th.regs ∧ IntWriteCont defs' st'.cont := by
  generalize hk_eq : st.cont = cont at hc
  induction hc generalizing st st' with
  | nil _ => rcases st with ⟨th, cont⟩; dsimp only at hk_eq; subst hk_eq; simp [sexec] at hstep
  | weaken hsub hk ih => exact ih (isIntB32_mono hsub hnp) hstep hk_eq
  | @cons defs defs' s k hs hk =>
    rcases st with ⟨th, cont⟩
    dsimp only at hk_eq hnp hstep; subst hk_eq
    cases s with
    | skip =>
      simp only [intWriteStmt, Option.some.injEq] at hs; subst hs
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
      exact ⟨defs, hnp, hk⟩
    | seq s₁ s₂ =>
      simp only [intWriteStmt, Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
      obtain ⟨m, hm1, hm2⟩ := hs
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
      exact ⟨defs, hnp, .cons hm1 (.cons hm2 hk)⟩
    | ite g s₁ s₂ =>
      simp only [intWriteStmt] at hs
      cases h1 : intWriteStmt defs s₁ with
      | none => rw [h1] at hs; cases hs
      | some d₁ =>
        cases h2 : intWriteStmt defs s₂ with
        | none => rw [h1, h2] at hs; cases hs
        | some d₂ =>
          rw [h1, h2] at hs; simp only [Option.some.injEq] at hs; subst hs
          simp only [sexec] at hstep
          split_ifs at hstep
          · simp only [Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
            exact ⟨defs, hnp, .cons h1 (.weaken (fun x hx => by simp at hx; exact hx.1) hk)⟩
          · simp only [Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
            exact ⟨defs, hnp, .cons h2 (.weaken (fun x hx => by simp at hx; exact hx.2) hk)⟩
    | doWhile b g =>
      simp only [intWriteStmt] at hs
      cases hb : intWriteStmt defs b with
      | none => rw [hb] at hs; cases hs
      | some d' =>
        rw [hb] at hs; dsimp only at hs; split_ifs at hs with hall
        simp only [Option.some.injEq] at hs; subst hs
        have hsub : ∀ x ∈ defs, x ∈ d' := fun x hx => by
          simp only [List.all_eq_true, List.contains_eq_mem, decide_eq_true_eq] at hall; exact hall x hx
        have hite_dw : intWriteStmt defs (.ite g (.doWhile b g) .skip) = some (defs.filter (defs.contains ·)) := by
          change (match (match intWriteStmt defs b with
            | some d' => if defs.all (d'.contains ·) then some defs else none
            | none => none), some defs with
            | some d₁, some d₂ => some (d₁.filter (d₂.contains ·))
            | _, _ => none) = some (defs.filter (defs.contains ·))
          rw [hb]; dsimp only; rw [hall]; rfl
        simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
        exact ⟨defs, hnp, .cons hb (.weaken hsub (.cons hite_dw (.weaken (fun x hx => by
          simp only [List.mem_filter, List.contains_eq_mem, decide_eq_true_eq]; exact ⟨hx, hx⟩) hk)))⟩
    | instr gi =>
      rcases gi with ⟨gOpt, ins, site, ord, str, scp⟩
      cases gOpt with
      | some _ => simp [intWriteStmt] at hs
      | none =>
        simp only [intWriteStmt] at hs
        obtain ⟨th1, hg, rfl⟩ := sexec_instr_next' hstep
        rcases execG_next_full hg with ⟨_, th'', hex, hregs⟩ | ⟨hgf, _, _⟩
        · exact ⟨defs', hregs ▸ exec_instrIsInt32_regs hp8 hp24 hnp hs hex, hk⟩
        · simp at hgf

private theorem guard_bool_eq_of_readsVal' {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {t : SymTerm} {b p : Bool}
    (h : ReadsVal envV M₀ .pred t p) (hb : t.evalVal envV M₀ = some (.int (if b then 1 else 0))) :
    b = p := by
  have h1 := h (.int (if b then 1 else 0)) hb
  cases b <;> cases p <;> simp at h1 ⊢

/-- Extract the head `intWriteStmt` check from `IntWriteCont defs (s :: k)`. -/
private theorem intWriteCont_head {defs : List Nat} {s : Stmt} {k : List Stmt}
    (hc : IntWriteCont defs (s :: k)) :
    ∃ d₀ d₁, (∀ x ∈ d₀, x ∈ defs) ∧ intWriteStmt d₀ s = some d₁ := by
  generalize hk_eq : s :: k = cont at hc
  induction hc generalizing s k with
  | nil _ => cases hk_eq
  | cons hs hk => cases hk_eq; exact ⟨_, _, fun _ h => h, hs⟩
  | weaken hsub hk ih =>
    obtain ⟨d₀, d₁, hsub', hs⟩ := ih hk_eq
    exact ⟨d₀, d₁, fun x hx => hsub x (hsub' x hx), hs⟩

/-- Strengthened single-step `SymStmt` soundness when `intWriteStmt` holds: every emitted write
operation in `ops` stores an exact `Val.int` (never `Val.pair`)! -/
private theorem sexec_step_symStmt_int {L_cta : Launch 𝕜} {tid : Nat}
    {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r₀ r₁ : SymRegs} {s : Stmt} {ws₁ : List SymGlobalWrite} {e : Bool}
    (hs : SymStmt L_cta tid envV M₀ R_env r₀ s r₁ ws₁ e) :
    ∀ {r₁' r_end : SymRegs} {k : List Stmt} {ws_k : List SymGlobalWrite}
      {th : Thread 𝕜} {st' : SThread 𝕜} {sh sh' : CTAShared 𝕜}
      {defs d' : List Nat},
      r₁'.base = r₁.base →
      (∀ rf : RegFile 𝕜, r₁.DescribesVal envV M₀ rf → r₁'.DescribesVal envV M₀ rf) →
      SymCont L_cta tid envV M₀ R_env r₁' k r_end ws_k →
      (e = true → ∀ sw ∈ ws_k, ∀ a, ¬ sw.RunsAt envV M₀ a) →
      r₀.DescribesVal envV M₀ th.regs →
      r₀.BaseReadsVal envV M₀ th →
      th.status = .running →
      (∀ a w, R_env a w → sh.global.load a w = M₀.load a w) →
      IsIntB32 defs th.regs →
      intWriteStmt defs s = some d' →
      sexec L_cta tid { th := th, cont := s :: k } sh = some (.next st' sh') →
      ∃ (r' : SymRegs) (ws_rem' : List SymGlobalWrite)
        (ops : List (SymGlobalWrite × Nat × Width × Val 𝕜)),
        r'.DescribesVal envV M₀ st'.th.regs ∧
        r'.BaseReadsVal envV M₀ st'.th ∧
        (st'.th.status = .exited → ∀ sw ∈ ws_rem', ∀ a, ¬ sw.RunsAt envV M₀ a) ∧
        SymCont L_cta tid envV M₀ R_env r' st'.cont r_end ws_rem' ∧
        sh'.global = ops.foldl (fun g (_, a, w, v) => g.store a w v) sh.global ∧
        ops.length ≤ 1 ∧
        (∀ op ∈ ops, op.1 ∈ ws₁ ∧ WriteMatches envV M₀ op.1 op.2.1 op.2.2.1 op.2.2.2 ∧
          ∃ z : ℤ, op.2.2.2 = .int z) ∧
        (∀ sw ∈ ws_rem', sw ∈ ws₁ ++ ws_k) ∧
        (∀ sw ∈ ws₁ ++ ws_k, ∀ a, sw.RunsAt envV M₀ a →
          (∃ a' w' v', (sw, a', w', v') ∈ ops) ∨ sw ∈ ws_rem') := by
  induction hs with
  | skip r =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk _ hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    exact ⟨r₁', ws_k, [], hpost th.regs hr, baseReadsVal_congr hbase hbase_eq rfl,
      (fun hex => by simp [hstat] at hex), hk, rfl, by simp, by simp, fun _ h => h, fun sw hsw _ _ => Or.inr hsw⟩
  | instr_pure hnbra hng hbase_i hstep_i =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk _ hr hbase hstat hreads _ _ hstep
    obtain ⟨th1, hge, rfl⟩ := sexec_instr_next' hstep
    obtain ⟨hr1, hne_exit⟩ := hstep_i th th1 sh sh' hr hbase hstat hreads hge
    have hglob : sh'.global = sh.global := by
      rcases execG_next_full hge with ⟨_, th'', he, _⟩ | ⟨_, _, rfl⟩
      · exact exec_global_frame hng he
      · rfl
    have hsb := execG_sharedBase_eq hge
    exact ⟨r₁', ws_k, [], hpost th1.regs hr1, baseReadsVal_congr hbase (hbase_eq.trans hbase_i) hsb,
      (fun hex => absurd hex hne_exit), hk, hglob, by simp, by simp, fun _ h => h, fun sw hsw _ _ => Or.inr hsw⟩
  | instr_ret hret =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase _ _ _ _ hstep
    obtain ⟨th1, hge, rfl⟩ := sexec_instr_next' hstep
    have hsb := execG_sharedBase_eq hge
    have ⟨hregs, hglob⟩ : th1.regs = th.regs ∧ sh'.global = sh.global := by
      rcases execG_next_full hge with ⟨_, th'', he, hrg⟩ | ⟨_, hrg, rfl⟩
      · rw [hret] at he
        obtain ⟨hrg', _, rfl⟩ := exec_ret_effect he
        exact ⟨hrg.trans hrg', rfl⟩
      · exact ⟨hrg, rfl⟩
    exact ⟨r₁', ws_k, [], hpost th1.regs (hregs ▸ hr), baseReadsVal_congr hbase hbase_eq hsb,
      (fun _ => hexit rfl), hk, hglob, by simp, by simp, fun _ h => h, fun sw hsw _ _ => Or.inr hsw⟩
  | @instr_st r gi sp t w a v hgi hsp hweq hguardDef haddr =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk _ hr hbase hstat _ hnp hiw hstep
    obtain ⟨th1, hge, rfl⟩ := sexec_instr_next' hstep
    have hsb := execG_sharedBase_eq hge
    have hst1 : th1.status = .running :=
      (execG_status_eq (fun _ _ he => by rw [hgi] at he; exact exec_st_status_eq he) hge).trans hstat
    obtain ⟨b, hb⟩ := hguardDef th.regs hr
    have hrg := readsVal_gInstrGuard hr gi
    have hbeq : b = gi.guard.all (·.holds th.regs) := guard_bool_eq_of_readsVal' hrg hb
    set sw0 : SymGlobalWrite := ⟨gInstrGuardTerm r gi, r.addr a, t.width, r.opnd v⟩
    rcases execG_next_full hge with ⟨hgt, th'', he, hregs⟩ | ⟨hgf, hregs, rfl⟩
    · rw [hgi] at he
      obtain ⟨hregs'', _, p, x, ha, hmod, hchop, hglob, _, hvalEq⟩ := exec_st_global_val hsp hr hbase he
      have hx_int : ∃ z : ℤ, x = .int z := by
        rcases gi with ⟨gOpt, ins, site, ord, str, scp⟩
        dsimp only at hgi; subst hgi
        cases gOpt with
        | some _ => simp [intWriteStmt] at hiw
        | none =>
          simp only [intWriteStmt] at hiw
          cases sp with
          | global =>
            cases w with
            | w32 =>
              simp only [instrIsInt32] at hiw; split_ifs at hiw with hcond
              simp only [Bool.and_eq_true, beq_iff_eq] at hcond
              obtain ⟨htw, hv_ok⟩ := hcond
              obtain ⟨zv, hzv⟩ := opndIsInt32_eval hnp hv_ok
              rw [htw, hzv, Val.chop_self] at hchop
              cases hchop; exact ⟨zv, rfl⟩
            | _ => simp [instrIsInt32] at hiw
          | _ => simp [instrIsInt32] at hiw
      have hb1 : (gInstrGuardTerm r gi).evalVal envV M₀ = some (.int 1) := by
        rw [hbeq, hgt] at hb; exact hb
      have hrun0 : sw0.RunsAt envV M₀ p := ⟨hb1, haddr th p hr hbase ha, hmod⟩
      have hmatch0 : WriteMatches envV M₀ sw0 p t.width x :=
        ⟨rfl, hrun0, fun u hu => (hvalEq hweq u hu).1⟩
      refine ⟨r₁', ws_k, [(sw0, p, t.width, x)],
        hpost th1.regs ((hregs.trans hregs'') ▸ hr),
        baseReadsVal_congr hbase hbase_eq hsb,
        (fun hex => by simp [hst1] at hex),
        hk, hglob, by simp, ?_, ?_, ?_⟩
      · intro op hop; simp only [List.mem_singleton] at hop; subst hop
        exact ⟨List.mem_cons_self, hmatch0, hx_int⟩
      · intro sw hsw; exact List.mem_cons_of_mem _ hsw
      · intro sw hsw a' _
        rcases List.mem_cons.mp hsw with rfl | hmem
        · exact Or.inl ⟨p, t.width, x, List.mem_cons_self⟩
        · exact Or.inr hmem
    · have hb0 : (gInstrGuardTerm r gi).evalVal envV M₀ = some (.int 0) := by
        rw [hbeq, hgf] at hb; exact hb
      refine ⟨r₁', ws_k, [],
        hpost th1.regs (hregs ▸ hr),
        baseReadsVal_congr hbase hbase_eq hsb,
        (fun hex => by simp [hst1] at hex),
        hk, rfl, by simp, by simp, fun sw hsw => List.mem_cons_of_mem _ hsw, ?_⟩
      intro sw hsw a' hrun'
      rcases List.mem_cons.mp hsw with rfl | hmem
      · exfalso; have h1 := hrun'.1; rw [hb0, Option.some.injEq, Val.int.injEq] at h1; omega
      · exact Or.inr hmem
  | @instr_stv r gi sp t w a vs hgi _ _ _ _ =>
    intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hiw _
    rcases gi with ⟨gOpt, ins, _, _, _, _⟩
    dsimp only at hgi; subst hgi
    cases gOpt <;> simp [intWriteStmt, instrIsInt32] at hiw
  | @seq r₀ r₁ r₂ s₁ s₂ ws₁ ws₂ e₁ e₂ hexit₁ hs₁ hs₂ _ _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit_all hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    have hexit₂ : e₂ = true → ∀ sw ∈ ws_k, ∀ a, ¬ sw.RunsAt envV M₀ a := fun h2 => hexit_all (by simp [h2])
    have hexit₁' : e₁ = true → ∀ sw ∈ ws₂ ++ ws_k, ∀ a, ¬ sw.RunsAt envV M₀ a := fun h1 sw h a => by
      rcases List.mem_append.mp h with h | h
      · exact hexit₁ h1 sw h a
      · exact hexit_all (by simp [h1]) sw h a
    have hk2 : SymCont L_cta tid envV M₀ R_env r₁ (s₂ :: k) r_end (ws₂ ++ ws_k) :=
      SymCont.weakenHead hbase_eq hpost hexit₂ hs₂ hk
    have hk1 : SymCont L_cta tid envV M₀ R_env r₀ (s₁ :: s₂ :: k) r_end (ws₁ ++ (ws₂ ++ ws_k)) :=
      SymCont.cons hexit₁' hs₁ hk2
    refine ⟨r₀, ws₁ ++ (ws₂ ++ ws_k), [], hr, hbase, (fun hex => by simp [hstat] at hex), hk1, rfl, by simp, by simp, ?_, ?_⟩
    · intro sw hsw; simpa [List.append_assoc] using hsw
    · intro sw hsw _ _; exact Or.inr (by simpa [List.append_assoc] using hsw)
  | @ite_true r₀ r₁ c s₁ s₂ ws e htrue hs₁ _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    have hc : c.holds th.regs = true := (guard_bool_eq_of_readsVal' (b := true) (readsVal_guard hr c) htrue).symm
    simp only [hc, ↓reduceIte]
    exact ⟨r₀, ws ++ ws_k, [], hr, hbase, (fun hex => by simp [hstat] at hex),
      SymCont.weakenHead hbase_eq hpost hexit hs₁ hk, rfl, by simp, by simp, fun _ h => h, fun _ h _ _ => Or.inr h⟩
  | @ite_false r₀ r₁ c s₁ s₂ ws e hfalse hs₂ _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    have hc : c.holds th.regs = false := (guard_bool_eq_of_readsVal' (b := false) (readsVal_guard hr c) hfalse).symm
    simp only [hc, Bool.false_eq_true, ↓reduceIte]
    exact ⟨r₀, ws ++ ws_k, [], hr, hbase, (fun hex => by simp [hstat] at hex),
      SymCont.weakenHead hbase_eq hpost hexit hs₂ hk, rfl, by simp, by simp, fun _ h => h, fun _ h _ _ => Or.inr h⟩
  | @ite_merge r₀ r₁ r₂ c s₁ s₂ ws₁ ws₂ e₁ e₂ hbase₁ hbase₂ hguardDef hdis₁ hdis₂ hfast hs₁ hs₂ _ _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    obtain ⟨b, hb⟩ := hguardDef th.regs hr
    have hrg := readsVal_guard hr c
    have hbeq : b = c.holds th.regs := guard_bool_eq_of_readsVal' hrg hb
    cases hch : c.holds th.regs with
    | true =>
      have hb1 : (r₀.guard c).evalVal envV M₀ = some (.int 1) := by rw [hbeq, hch] at hb; exact hb
      have hpost₁ : ∀ rf : RegFile 𝕜, r₁.DescribesVal envV M₀ rf → r₁'.DescribesVal envV M₀ rf :=
        fun rf hrf => hpost rf (SymRegs.DescribesVal.merge (p := true) (by simpa [hch] using hrg)
          (fun _ => hrf) (fun h => by cases h) (fun τ k d hd => hfast rf τ k d (Or.inl ⟨hb1, hrf⟩) hd))
      have hbase₁' : r₁'.base = r₁.base := by rw [hbase_eq, SymRegs.base_merge]
      have hexit₁ : e₁ = true → ∀ sw ∈ ws_k, ∀ a, ¬ sw.RunsAt envV M₀ a := fun h1 => hexit (by simp [h1])
      simp only [↓reduceIte]
      refine ⟨r₀, ws₁ ++ ws_k, [], hr, hbase, (fun hex => by simp [hstat] at hex),
        SymCont.weakenHead hbase₁' hpost₁ hexit₁ hs₁ hk, rfl, by simp, by simp, ?_, ?_⟩
      · intro sw hsw; rcases List.mem_append.mp hsw with h | h
        · exact List.mem_append_left _ (List.mem_append_left _ h)
        · exact List.mem_append_right _ h
      · intro sw hsw a hrun; rcases List.mem_append.mp hsw with h12 | hk_m
        · rcases List.mem_append.mp h12 with h1 | h2
          · exact Or.inr (List.mem_append_left _ h1)
          · exact False.elim (hdis₂ hb1 sw h2 a hrun)
        · exact Or.inr (List.mem_append_right _ hk_m)
    | false =>
      have hb0 : (r₀.guard c).evalVal envV M₀ = some (.int 0) := by rw [hbeq, hch] at hb; exact hb
      have hpost₂ : ∀ rf : RegFile 𝕜, r₂.DescribesVal envV M₀ rf → r₁'.DescribesVal envV M₀ rf :=
        fun rf hrf => hpost rf (SymRegs.DescribesVal.merge (p := false) (by simpa [hch] using hrg)
          (fun h => by cases h) (fun _ => hrf) (fun τ k d hd => hfast rf τ k d (Or.inr ⟨hb0, hrf⟩) hd))
      have hbase₂' : r₁'.base = r₂.base := by rw [hbase_eq, SymRegs.base_merge, hbase₁, hbase₂]
      have hexit₂ : e₂ = true → ∀ sw ∈ ws_k, ∀ a, ¬ sw.RunsAt envV M₀ a := fun h2 => hexit (by simp [h2])
      simp only [Bool.false_eq_true, ↓reduceIte]
      refine ⟨r₀, ws₂ ++ ws_k, [], hr, hbase, (fun hex => by simp [hstat] at hex),
        SymCont.weakenHead hbase₂' hpost₂ hexit₂ hs₂ hk, rfl, by simp, by simp, ?_, ?_⟩
      · intro sw hsw; rcases List.mem_append.mp hsw with h | h
        · exact List.mem_append_left _ (List.mem_append_right _ h)
        · exact List.mem_append_right _ h
      · intro sw hsw a hrun; rcases List.mem_append.mp hsw with h12 | hk_m
        · rcases List.mem_append.mp h12 with h1 | h2
          · exact False.elim (hdis₁ hb0 sw h1 a hrun)
          · exact Or.inr (List.mem_append_left _ h2)
        · exact Or.inr (List.mem_append_right _ hk_m)
  | @doWhile_base r₀ r₁ b c ws hfalse hbody _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk _ hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    have hite : SymStmt L_cta tid envV M₀ R_env r₁ (.ite c (.doWhile b c) .skip) r₁' [] false :=
      SymStmt.weaken hbase_eq hpost (SymStmt.ite_false hfalse (SymStmt.skip r₁))
    have hk_next : SymCont L_cta tid envV M₀ R_env r₀ (b :: .ite c (.doWhile b c) .skip :: k) r_end (ws ++ ([] ++ ws_k)) :=
      SymCont.cons (fun h => by cases h) hbody (SymCont.cons (fun h => by cases h) hite hk)
    exact ⟨r₀, ws ++ ws_k, [], hr, hbase, (fun hex => by simp [hstat] at hex),
      (by simpa using hk_next), rfl, by simp, by simp, fun _ h => h, fun _ h _ _ => Or.inr h⟩
  | @doWhile_step r₀ r₁ r₂ b c ws₁ ws₂ e htrue hbody hrest _ _ =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase hstat _ _ _ hstep
    simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep; obtain ⟨rfl, rfl⟩ := hstep
    have hite : SymStmt L_cta tid envV M₀ R_env r₁ (.ite c (.doWhile b c) .skip) r₁' ws₂ e :=
      SymStmt.weaken hbase_eq hpost (SymStmt.ite_true htrue hrest)
    have hk_next : SymCont L_cta tid envV M₀ R_env r₀ (b :: .ite c (.doWhile b c) .skip :: k) r_end (ws₁ ++ (ws₂ ++ ws_k)) :=
      SymCont.cons (fun h => by cases h) hbody (SymCont.cons hexit hite hk)
    refine ⟨r₀, ws₁ ++ (ws₂ ++ ws_k), [], hr, hbase, (fun hex => by simp [hstat] at hex),
      hk_next, rfl, by simp, by simp, (fun sw hsw => by simpa [List.append_assoc] using hsw),
      (fun sw hsw _ _ => Or.inr (by simpa [List.append_assoc] using hsw))⟩
  | weaken hbase_w hpost_w hs_inner ih =>
    intro r₁' r_end k ws_k th st' sh sh' defs d' hbase_eq hpost hk hexit hr hbase hstat hreads hnp hiw hstep
    exact ih (hbase_eq.trans hbase_w) (fun rf hrf => hpost rf (hpost_w rf hrf)) hk hexit hr hbase hstat hreads hnp hiw hstep

private theorem mem_store_preserves_other_int {M : Mem 𝕜} {a a' : Addr} {z z' : ℤ}
    (hdisj : MemRead.CellsDisjoint M) (hle8 : M.CellsLe8)
    (hal : a % 4 = 0)
    (hrd' : M.rd a' = some ⟨.w32, .int z'⟩)
    (hsep : a + 4 ≤ a' ∨ a' + 4 ≤ a) :
    (M.store a .w32 (.int z)).rd a' = some ⟨.w32, .int z'⟩ :=
  Mem.rd_store_disjoint_cell hdisj hle8 hal hrd' hsep

/-- Every finished `SGridStep*` execution of a checked FA4 kernel stores exact `Val.int`
(never `Val.pair`) at every output address `(outBase + n * 4).toNat`! -/
private theorem sgrid_fa4_outputs_exact_int {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt}
    {B N : ℕ} {cu : ℕ → ℤ} {cuBase outBase : ℤ}
    {regs : Fin L.nctaid.size → Fin 128 → RegFile 𝕜}
    {g_f : SGridConfig 𝕜 L.nctaid.size 128}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits ⟨128, 1, 1⟩ L)
    (hntidE : E.ntid = 128)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hchk : checkFa4BinSearchBody ps body = true)
    (hnp_chk : (intWriteStmt [] body).isSome = true)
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
    (hcu0 : 0 ≤ cuBase) (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31)
    (hout0 : 0 ≤ outBase) (hout_bound : ∀ n : Fin N, outBase + (n.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hAlignOut : outBase % 4 = 0)
    (hDisjCuOut : ∀ (b : Fin (B + 1)) (n : Fin N),
      RangesCellDisjoint M₀ (outBase + (n.val : ℤ) * 4).toNat 4
        (cuBase + (b.val : ℤ) * 4).toNat 4)
    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)
    (hfin : g_f.Finished) :
    ∀ n : Fin N,
      g_f.global.rd (outBase + (n.val : ℤ) * 4).toNat =
        some ⟨.w32, .int (TensorLean.Loop.binSearch cu (n.val : ℤ) 0 B)⟩ := by
  -- 1. First get `Val.Agree` at every `n : Fin N` from `sgrid_fa4BinSearch_post_sound`
  have hpost := sgrid_fa4BinSearch_post_sound hps hL hntidE hcluster hchk hnc hdisj hM0_le8
    hp0 hp8 hp16 hp24 h2B hB1_lt hN_lt hgx hgy hgz hcu0 hcu_bound hcu_ld
    hout0 hout_bound hAlignOut hDisjCuOut hrun hfin
  -- 2. Now prove every written output cell holds an exact `.int` (ruling out `Val.Agree.intPair`)!
  let symBody (c : Fin L.nctaid.size) (i : Fin 128) :=
    symStmt_fa4BinSearch_body hps hL hntidE hcluster hchk hp0 hp8 hp16 hp24
      h2B hB1_lt hN_lt hgx hcu0 hcu_bound hcu_ld hout0 hout_bound c i
  let sim0 : ∀ (c : Fin L.nctaid.size) (i : Fin 128),
      ThreadSim (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c i) body := fun c i =>
    (symBody c i).choose_spec.toThreadSim
      (PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀)
  let sim : ∀ (c : Fin L.nctaid.size) (i : Fin 128),
      ThreadSim (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c i) body := fun c i =>
    withNoCollAsync hnc (sim0 c i)
  let aux : ∀ c : Fin L.nctaid.size,
      CTAAuxSound (L.cta c.val) (gridEnvV L 128 c) M₀ (fun _ => cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c) body (sim c) := fun c =>
    ctaAuxSound_of_noCollAsync hnc (sim0 c)
  have hrsi : GridReadsSeeInitial M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase)
      (fun _ _ => cuReadSet cuBase B) := by
    intro c i sw aw hsw hw _ _ ar wr hr
    obtain ⟨rfl, b, hb⟩ := hr
    simp only [fa4ThreadWrites] at hsw
    split at hsw <;> simp only [List.mem_singleton, List.not_mem_nil] at hsw
    · subst sw
      have ha := hw.2.1; simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha
      rename_i hn
      have hd := hDisjCuOut b ⟨_, hn⟩; dsimp only at hd
      have hread : (cuBase + (b.val : ℤ) * 4).toNat = ar := by omega
      rw [hread, ha, Int.toNat_natCast] at hd; exact hd
  have hpos_x : ∀ c : Fin L.nctaid.size, (L.nctaid.pos c.val).x = c.val := by
    intro c
    have hlt : c.val < L.nctaid.x := by have := c.isLt; simp [Dim3.size, hgy, hgz] at this; exact this
    simp [Dim3.pos, Nat.mod_eq_of_lt hlt]
  have hone : GridOneWriter M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase) := by
    intro c i sw a hs hr c' i' sw' a' hs' hr' hov
    simp only [fa4ThreadWrites] at hs hs'
    split at hs <;> simp only [List.mem_singleton, List.not_mem_nil] at hs
    · split at hs' <;> simp only [List.mem_singleton, List.not_mem_nil] at hs'
      · subst sw; subst sw'
        obtain ⟨_, ha, _⟩ := hr; obtain ⟨_, ha', _⟩ := hr'
        simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha ha'
        change a < a' + 4 ∧ a' < a + 4 at hov
        exact ⟨by omega, rfl⟩
  have hw8 : ∀ c i, ∀ sw ∈ fa4ThreadWrites L B N cu outBase c i, sw.width.bytes ≤ 8 := by
    intro c i sw hsw
    dsimp only [fa4ThreadWrites] at hsw
    split_ifs at hsw
    · rw [List.mem_singleton] at hsw; subst hsw; exact (by decide : 4 ≤ 8)
    · cases hsw
  let Inv (g : SGridConfig 𝕜 L.nctaid.size 128) : Prop :=
    ∃ (σ : ∀ c i, (sim c i).State),
      (∀ c i, (sim c i).inv (σ c i) ((g.cta c).threads i)) ∧
      (∀ c, (aux c).localInv (g.ctas c).sh) ∧
      (∀ c, (g.ctas c).phase ≠ .canceled) ∧
      GridMemInv M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase)
        (fun _ _ => cuReadSet cuBase B) (fun c i sw => (sim c i).execd (σ c i) sw) g.global ∧
      (∀ c i, ∃ defs, IsIntB32 defs ((g.cta c).threads i).th.regs ∧ IntWriteCont defs ((g.cta c).threads i).cont) ∧
      (∀ c i sw a, sw ∈ fa4ThreadWrites L B N cu outBase c i →
        (sim c i).execd (σ c i) sw →
        sw.RunsAt (gridEnvV L 128 c i) M₀ a →
        ∃ z : ℤ, g.global.rd a = some ⟨.w32, .int z⟩)
  have hinv_init : Inv (SGridConfig.init body L regs M₀) := by
    obtain ⟨defsB, hdefsB⟩ := Option.isSome_iff_exists.mp hnp_chk
    refine ⟨fun c i => (sim c i).init (regs c i), ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro c i
      have hsb := Launch.sharedBase_cta L c.val i.val
      simpa [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init, hsb]
        using (sim c i).init_inv (regs c i)
    · intro c
      simpa [SGridConfig.init, SCTAConfig.init, CTAConfig.init] using (aux c).init_local
    · intro c; simp [SGridConfig.init]
    · have hex_eq : (fun c i sw => (sim c i).execd ((sim c i).init (regs c i)) sw) = (fun _ _ _ => False) := by
        funext c i sw; exact propext (iff_of_false ((sim c i).init_execd (regs c i) sw) id)
      rw [hex_eq]; exact GridMemInv.init hdisj hM0_le8 hrsi
    · intro c i
      refine ⟨[], (fun _ h => by cases h), ?_⟩
      simp only [SGridConfig.init, SGridConfig.cta, SCTAConfig.init]
      exact .cons hdefsB (.nil defsB)
    · intro c i sw _ _ hex _
      exact False.elim ((sim c i).init_execd (regs c i) sw hex)
  have hinv_step : ∀ {g g'}, Inv g → SGridStep L g g' → Inv g' := by
    intro g g' ⟨σ, hσ, hloc, hnc_g, hmem, hnpC, hintW⟩ hstep
    cases hstep with
    | @cta c s hnc_c hcta =>
      cases hcta with
      | thread hst =>
        rename_i i st' sh'
        have hloc' : (aux c).localInv sh'.toCTALocal :=
          (aux c).thread_local (g.cta c) i (σ c i) st' sh' (hσ c i) (hloc c) hst
        have hrun_i : ((g.cta c).threads i).th.status = .running := by
          unfold SCTAConfig.step? at hst; split_ifs at hst with hr; exact hr
        have hsex : sexec (L.cta c.val) i.val ((g.cta c).threads i) (g.cta c).sh = some (.next st' sh') := by
          unfold SCTAConfig.step? at hst; simp only [hrun_i, ↓reduceIte] at hst; exact hst
        obtain ⟨defs_i, hnp_i, hc_i⟩ := hnpC c i
        have hp8_c : ∃ z, (L.cta c.val).param.load 8 .w32 = some (.int z) :=
          ⟨((B + 1 : ℕ) : ℤ), by rw [launch_cta_param]; exact hp8⟩
        have hp24_c : ∃ z, (L.cta c.val).param.load 24 .w32 = some (.int z) :=
          ⟨(N : ℤ), by rw [launch_cta_param]; exact hp24⟩
        obtain ⟨defs', hnp', hc'⟩ := sexec_intWriteCont_pres hnp_i hc_i hp8_c hp24_c hsex
        -- Unpack `hσ c i` (`withNoCollAsync` wrapping `SymStmt.toThreadSim`) and apply `sexec_step_symStmt_int`!
        obtain ⟨⟨ws_rem, hr_ci, hbase_ci, _, hcont_ci, hsub_ci, hcov_ci⟩, hnc_ci⟩ := hσ c i
        generalize hk_eq : ((g.cta c).threads i).cont = cont at hcont_ci hc_i
        generalize hre_eq : (symBody c i).choose = r_end at hcont_ci
        cases hcont_ci with
        | nil =>
          rcases hth_eq : (g.cta c).threads i with ⟨th_i, cont_i⟩
          rw [hth_eq] at hk_eq hsex; dsimp only at hk_eq; subst hk_eq; simp [sexec] at hsex
        | @cons _ r₁ _ s_hd k_tl ws₁ ws_k e_s hexit_s hs_hd hk_tl =>
          subst hre_eq
          obtain ⟨d₀, d₁, hsub_d, hiw_hd⟩ := intWriteCont_head hc_i
          have hsex' : sexec (L.cta c.val) i.val { th := ((g.cta c).threads i).th, cont := s_hd :: k_tl } (g.cta c).sh =
              some (.next st' sh') := by
            rcases hth_eq : (g.cta c).threads i with ⟨th_i, cont_i⟩
            rw [hth_eq] at hk_eq hsex; dsimp only at hk_eq ⊢; subst hk_eq; exact hsex
          obtain ⟨r', ws_rem', ops, hr', hbase', hexit', hcont', hglob', hops_len, hops_in, hrem_sub, hrem_cov⟩ :=
            sexec_step_symStmt_int hs_hd rfl (fun _ h => h) hk_tl hexit_s hr_ci hbase_ci hrun_i
              (fun a_r w_r hr => hmem.readsEq c i a_r w_r hr) (isIntB32_mono hsub_d hnp_i) hiw_hd hsex'
          let execd' : SymGlobalWrite → Prop := fun sw => (σ c i).2 sw ∨ ∃ a w v, (sw, a, w, v) ∈ ops
          let σ' : (sim c i).State := (r', execd')
          have hinv' : (sim c i).inv σ' st' :=
            ⟨⟨ws_rem', hr', hbase', hexit', hcont',
              fun sw hsw => hsub_ci sw (hrem_sub sw hsw),
              fun sw hsw a hrun_a => by
                rcases hcov_ci sw hsw a hrun_a with h1 | h2
                · exact Or.inl (Or.inl h1)
                · rcases hrem_cov sw h2 a hrun_a with h3 | h4
                  · exact Or.inl (Or.inr h3)
                  · exact Or.inr h4⟩,
              (sexec_preserves_isNoCollAsync hnc_ci hsex).1⟩
          have hops_in' : ∀ op ∈ ops, op.1 ∈ fa4ThreadWrites L B N cu outBase c i ∧
              WriteMatches (gridEnvV L 128 c i) M₀ op.1 op.2.1 op.2.2.1 op.2.2.2 :=
            fun op hop => ⟨hsub_ci op.1 (List.mem_append_left _ (hops_in op hop).1), (hops_in op hop).2.1⟩
          let σ_new : ∀ c' i', (sim c' i').State := fun c' i' =>
            if h : c' = c then if h' : i' = i then h ▸ h' ▸ σ' else σ c' i' else σ c' i'
          have hmem' : GridMemInv M₀ (gridEnvV L 128) (fa4ThreadWrites L B N cu outBase)
              (fun _ _ => cuReadSet cuBase B) (fun c' i' sw => (sim c' i').execd (σ_new c' i') sw) sh'.global := by
            have hmem_upd := GridMemInv.store_list hone hw8 ops _ _ hmem hops_in'
            have hex_eq : (fun c' i' sw => (sim c' i').execd (σ_new c' i') sw) =
                (fun c' i' sw => (sim c' i').execd (σ c' i') sw ∨
                  (c' = c ∧ i' = i ∧ ∃ a w v, (sw, a, w, v) ∈ ops)) := by
              funext c' i' sw
              by_cases hc' : c' = c
              · subst hc'; by_cases hi' : i' = i
                · subst hi'; apply propext; simp [σ_new, σ', execd', sim, sim0, withNoCollAsync, SymStmt.toThreadSim]
                · apply propext; simp [σ_new, hi']
              · apply propext; simp [σ_new, hc']
            rw [hglob', hex_eq]; exact hmem_upd
          refine ⟨σ_new, ?_, ?_, ?_, ?_, ?_, ?_⟩
          · intro c' i'
            by_cases hc' : c' = c
            · subst hc'; by_cases hi' : i' = i
              · subst hi'; simpa [σ_new, SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hinv'
              · simpa [σ_new, hi', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hσ c' i'
            · simpa [σ_new, hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hσ c' i'
          · intro c'
            by_cases hc' : c' = c
            · subst hc'; simpa [SGridConfig.set, SGridConfig.setPhase, upd] using hloc'
            · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hloc c'
          · intro c'
            by_cases hc' : c' = c
            · subst hc'; simp [SGridConfig.set, SGridConfig.setPhase, upd]
            · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hnc_g c'
          · simpa [SGridConfig.set, SGridConfig.setPhase] using hmem'
          · intro c' i'
            by_cases hc' : c' = c
            · subst hc'; by_cases hi' : i' = i
              · subst hi'
                exact ⟨defs', by simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hnp',
                  by simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hc'⟩
              · simpa [hi', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hnpC c' i'
            · simpa [hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hnpC c' i'
          · intro c' i' sw' a' hsw' hex' hrun'
            change ∃ z : ℤ, sh'.global.rd a' = some ⟨.w32, .int z⟩
            have hsw'_w : sw'.width = .w32 := by
              dsimp only [fa4ThreadWrites] at hsw'; split_ifs at hsw'
              · rw [List.mem_singleton] at hsw'; subst hsw'; rfl
              · cases hsw'
            cases hops_eq : ops with
            | nil =>
              rw [hops_eq] at hglob'
              simp only [List.foldl_nil] at hglob'
              rw [hglob']
              have hold : (sim c' i').execd (σ c' i') sw' := by
                by_cases hc' : c' = c
                · subst hc'; by_cases hi' : i' = i
                  · subst hi'
                    simp only [σ_new, ↓reduceDIte, σ', execd', sim, SymStmt.toThreadSim, hops_eq,
                      List.not_mem_nil, exists_false, or_false] at hex'
                    exact hex'
                  · simpa [σ_new, hi'] using hex'
                · simpa [σ_new, hc'] using hex'
              exact hintW c' i' sw' a' hsw' hold hrun'
            | cons op0 opsRest =>
              cases opsRest with
              | cons _ _ => rw [hops_eq] at hops_len; simp at hops_len
              | nil =>
                rcases op0 with ⟨sw0, a0, w0, v0⟩
                have hop0 := hops_in (sw0, a0, w0, v0) (by rw [hops_eq]; exact List.mem_cons_self)
                dsimp only at hop0
                obtain ⟨hmem_ws1, ⟨hw0_eq, hrun0, _⟩, ⟨z0, rfl⟩⟩ := hop0
                have hsw0_mem : sw0 ∈ fa4ThreadWrites L B N cu outBase c i := hsub_ci sw0 (List.mem_append_left _ hmem_ws1)
                have hw0_32 : w0 = .w32 := by
                  rw [← hw0_eq]
                  dsimp only [fa4ThreadWrites] at hsw0_mem; split_ifs at hsw0_mem
                  · rw [List.mem_singleton] at hsw0_mem; subst hsw0_mem; rfl
                  · cases hsw0_mem
                subst hw0_32
                rw [hops_eq] at hglob'; simp only [List.foldl_cons, List.foldl_nil] at hglob'
                rw [hglob']
                by_cases ha_eq : a' = a0
                · subst ha_eq; rw [Mem.rd_store_self]; exact ⟨z0, rfl⟩
                · have hold : (sim c' i').execd (σ c' i') sw' := by
                    by_cases hc' : c' = c
                    · subst hc'; by_cases hi' : i' = i
                      · subst hi'
                        simp only [σ_new, ↓reduceDIte, σ', execd', sim, SymStmt.toThreadSim, hops_eq,
                          List.mem_singleton, Prod.mk.injEq] at hex'
                        rcases hex' with h1 | ⟨a1, w1, v1, rfl, rfl, rfl, rfl⟩
                        · exact h1
                        · exfalso
                          have h1 := hrun'.2.1; have h2 := hrun0.2.1
                          rw [h1, Option.some.injEq, Val.int.injEq] at h2
                          exact ha_eq (by omega)
                      · simpa [σ_new, hi'] using hex'
                    · simpa [σ_new, hc'] using hex'
                  obtain ⟨z', hz'⟩ := hintW c' i' sw' a' hsw' hold hrun'
                  have hsep : a0 + 4 ≤ a' ∨ a' + 4 ≤ a0 := by
                    by_contra hnot
                    push Not at hnot
                    have hov : a' < a0 + sw0.width.bytes ∧ a0 < a' + sw'.width.bytes := by
                      rw [hw0_eq, hsw'_w]; simp only [Width.bytes]; omega
                    have ⟨h_eq, _⟩ := hone c' i' sw' a' hsw' hrun' c i sw0 a0 hsw0_mem hrun0 hov
                    exact ha_eq h_eq
                  exact ⟨z', mem_store_preserves_other_int hmem.disjoint hmem.le8 (by simpa [hw0_eq, Width.bytes] using hrun0.2.2) hz' hsep⟩
      | barFire hbar =>
        rename_i key
        refine ⟨σ, fun c' i' => ?_, fun c' => ?_, ?_, ?_, fun c' i' => ?_, ?_⟩
        · by_cases hc' : c' = c
          · subst hc'
            simp only [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
            by_cases hb : ((g.ctas c').threads i').th.status = .atBar key.2 ∧ (L.cta c'.val).rankOf i'.val = key.1
            · simp only [hb, and_self, ↓reduceIte]
              exact (sim c' i').bar_resume (σ c' i') ((g.cta c').threads i') key.2 (hσ c' i') hb.1
            · simp only [hb, ↓reduceIte]; exact hσ c' i'
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hσ c' i'
        · by_cases hc' : c' = c
          · subst hc'; simpa [SGridConfig.set, SGridConfig.setPhase, upd] using (aux c').bar_local (g.cta c') key (hloc c') hbar
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hloc c'
        · intro c'
          by_cases hc' : c' = c
          · subst hc'; simp [SGridConfig.set, SGridConfig.setPhase, upd]
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hnc_g c'
        · simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, SCTAConfig.releaseBar] using hmem
        · by_cases hc' : c' = c
          · subst hc'
            obtain ⟨defs, hnp_d, hc_d⟩ := hnpC c' i'
            refine ⟨defs, ?_, ?_⟩
            · simp only [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
              by_cases hcond : ((g.ctas c').threads i').th.status = .atBar key.2 ∧ (L.cta c'.val).rankOf i'.val = key.1
              · simp only [hcond, and_self, ↓reduceIte, SCTAConfig.setStatus]; exact hnp_d
              · simp only [hcond, ↓reduceIte]; exact hnp_d
            · simp only [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
              by_cases hcond : ((g.ctas c').threads i').th.status = .atBar key.2 ∧ (L.cta c'.val).rankOf i'.val = key.1
              · simp only [hcond, and_self, ↓reduceIte, SCTAConfig.setStatus]; exact hc_d
              · simp only [hcond, ↓reduceIte]; exact hc_d
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hnpC c' i'
        · simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, SCTAConfig.releaseBar] using hintW
      | clusterFire hcl =>
        refine ⟨σ, fun c' i' => ?_, fun c' => ?_, ?_, ?_, fun c' i' => ?_, ?_⟩
        · by_cases hc' : c' = c
          · subst hc'; simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hσ c' i'
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hσ c' i'
        · by_cases hc' : c' = c
          · subst hc'; simpa [SGridConfig.set, SGridConfig.setPhase, upd] using (aux c').cluster_local (g.cta c') (hloc c') hcl
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hloc c'
        · intro c'
          by_cases hc' : c' = c
          · subst hc'; simp [SGridConfig.set, SGridConfig.setPhase, upd]
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, upd] using hnc_g c'
        · simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, SCTAConfig.releaseCluster] using hmem
        · by_cases hc' : c' = c
          · subst hc'; simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hnpC c' i'
          · simpa [hc', SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, upd] using hnpC c' i'
        · simpa [SGridConfig.set, SGridConfig.setPhase, SGridConfig.cta, SCTAConfig.releaseCluster] using hintW
      | asyncComplete hj _ _ =>
        have hinf : (g.cta c).sh.inflight = [] := hloc c
        simp [hinf] at hj
      | warp hgrp hearly hwarp =>
        rename_i t₀ ws ths sh'
        exfalso
        have hnot : ∀ w, (g.cta c).laneState t₀ ≠ .waiting w := by
          intro w hw; unfold SCTAConfig.laneState at hw; split at hw
          · rename_i hlt; dsimp only at hw; split at hw
            · cases hw
            · cases hcont : ((g.cta c).threads ⟨t₀, hlt⟩).cont with
              | nil => rw [hcont] at hw; cases hw
              | cons hd tl =>
                rw [hcont] at hw; cases hd with
                | skip | seq _ _ | ite _ _ _ | doWhile _ _ => cases hw
                | instr gi =>
                  dsimp only at hw; split at hw
                  · rename_i hcond
                    have hc := collective?_none_of_isNoCollAsync ((hσ c ⟨t₀, hlt⟩).2 (.instr gi) (by rw [hcont]; exact List.mem_cons_self))
                    simp [hc] at hcond
                  · cases hw
          · cases hw
        rw [group_of_not_waiting (g.cta c).laneState t₀ hnot] at hgrp; cases hgrp
      | pairEarly hgrp hpair =>
        rename_i t₀ ws sh'
        exfalso
        have hnot : ∀ w, (g.cta c).laneState t₀ ≠ .waiting w := by
          intro w hw; unfold SCTAConfig.laneState at hw; split at hw
          · rename_i hlt; dsimp only at hw; split at hw
            · cases hw
            · cases hcont : ((g.cta c).threads ⟨t₀, hlt⟩).cont with
              | nil => rw [hcont] at hw; cases hw
              | cons hd tl =>
                rw [hcont] at hw; cases hd with
                | skip | seq _ _ | ite _ _ _ | doWhile _ _ => cases hw
                | instr gi =>
                  dsimp only at hw; split at hw
                  · rename_i hcond
                    have hc := collective?_none_of_isNoCollAsync ((hσ c ⟨t₀, hlt⟩).2 (.instr gi) (by rw [hcont]; exact List.mem_cons_self))
                    simp [hc] at hcond
                  · cases hw
          · cases hw
        rw [group_of_not_waiting (g.cta c).laneState t₀ hnot] at hgrp; cases hgrp
    | @clc c _ _ _ _ _ _ hj _ _ =>
      have hinf : (g.ctas c).sh.inflight = [] := hloc c
      simp [hinf] at hj
  -- 3. Induct along `hrun : SGridStep* init g_f`
  have hinv_f' : Inv g_f := by
    clear hfin hpost
    induction hrun with
    | refl => exact hinv_init
    | tail _ hstep ih => exact hinv_step ih hstep
  obtain ⟨σ_f, hσ_f, _, hnc_f, _, _, hintW_f⟩ := hinv_f'
  intro n
  obtain ⟨v, hrd, hag⟩ := hpost n
  have hcx_lt : n.val / 128 < L.nctaid.size := by
    simp only [Dim3.size, hgx, hgy, hgz]; have := n.isLt; omega
  let c₀ : Fin L.nctaid.size := ⟨n.val / 128, hcx_lt⟩
  let i₀ : Fin 128 := ⟨n.val % 128, Nat.mod_lt _ (by decide)⟩
  have htid_eq : (L.nctaid.pos c₀.val).x * 128 + i₀.val = n.val := by
    rw [hpos_x c₀]; dsimp only [c₀, i₀]; omega
  let sw₀ : SymGlobalWrite := ⟨.const 1, .const (outBase + (n.val : ℤ) * 4), .w32,
    .const (TensorLean.Loop.binSearch cu (n.val : ℤ) 0 B : ℤ)⟩
  have hsw₀_mem : sw₀ ∈ fa4ThreadWrites L B N cu outBase c₀ i₀ := by
    dsimp only [fa4ThreadWrites]; rw [htid_eq]; simp [n.isLt, sw₀]
  have hrun₀ : sw₀.RunsAt (gridEnvV L 128 c₀ i₀) M₀ (outBase + (n.val : ℤ) * 4).toNat := by
    refine ⟨rfl, ?_, ?_⟩
    · simp only [sw₀, SymTerm.evalVal, Option.some.injEq, Val.int.injEq]
      exact (Int.toNat_of_nonneg (by omega)).symm
    · simp only [sw₀, Width.bytes]; omega
  have hex₀ : (sim c₀ i₀).execd (σ_f c₀ i₀) sw₀ :=
    (sim c₀ i₀).done_complete (σ_f c₀ i₀) ((g_f.cta c₀).threads i₀) (hσ_f c₀ i₀) (hfin c₀ i₀ (hnc_f c₀)) sw₀ hsw₀_mem _ hrun₀
  obtain ⟨z, hz⟩ := hintW_f c₀ i₀ sw₀ _ hsw₀_mem hex₀ hrun₀
  rw [hrd, Option.some.injEq, Cell.mk.injEq] at hz
  obtain ⟨_, hv_eq⟩ := hz
  rw [hv_eq] at hag hrd
  generalize hu_eq : (Val.int (TensorLean.Loop.binSearch cu (n.val : ℤ) 0 B : ℤ) : Val 𝕜) = u at hag
  generalize hw_eq : (Val.int z : Val 𝕜) = w at hag
  cases hag with
  | refl => rw [← hu_eq] at hw_eq; cases hw_eq; exact hu_eq ▸ hrd
  | intPair => cases hw_eq

end IntWriteSoundness

/-! ## 2. Legacy Manual-Layout Interface (`Correct`) -/

section LegacyAndMemSpec
variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-- Initial launch and memory representation of one official tensor input. -/
structure Layout (B N : Nat) (input : CuBlocksToBatchKernel_In B)
    (L : Launch 𝕜) (M : Mem 𝕜) (cuBase outBase : ℤ) : Prop where
  block : L.ntid = some ⟨128, 1, 1⟩
  cluster : L.cluster = ⟨1, 1, 1⟩
  gridX : L.nctaid.x = (N + 127) / 128
  gridY : L.nctaid.y = 1
  gridZ : L.nctaid.z = 1
  nFits : N < 2^31
  cuPtr : L.param.load 0 .w64 = some (.int cuBase)
  cuShape : L.param.load 8 .w32 = some (.int ((B+1 : Nat) : ℤ))
  outPtr : L.param.load 16 .w64 = some (.int outBase)
  outShape : L.param.load 24 .w32 = some (.int N)
  cuRange : 0 ≤ cuBase ∧ cuBase < 2^64
  outRange : 0 ≤ outBase ∧ outBase < 2^64
  cuEnd : ∀ b : Fin (B+1), cuBase + (b.val : ℤ)*4 + 4 ≤ 2^64
  outEnd : ∀ n : Fin N, outBase + (n.val : ℤ)*4 + 4 ≤ 2^64
  aligned : outBase % 4 = 0
  inputLoaded : ∀ b : Fin (B+1), M.load (cuBase + (b.val : ℤ)*4).toNat .w32 =
    some (.int (input.mCuTotalBlocks b))
  inputFits : ∀ b, input.mCuTotalBlocks b < 2^31
  disjointCells : MemRead.CellsDisjoint M
  cellWidth : M.CellsLe8
  separate : ∀ (b : Fin (B+1)) (n : Fin N), RangesCellDisjoint M
    (outBase + (n.val : ℤ)*4).toNat 4 (cuBase + (b.val : ℤ)*4).toNat 4

/-- Every finished run writes the official batch index for every output element. -/
def Correct (body : Stmt) : Prop :=
  ∀ {B N} (input : CuBlocksToBatchKernel_In B) (L : Launch 𝕜) (M : Mem 𝕜)
    (cuBase outBase : ℤ) (regs : Fin L.nctaid.size → Fin 128 → RegFile 𝕜)
    (g : SGridConfig 𝕜 L.nctaid.size 128),
    (CuBlocksToBatchKernel_spec B N).Pre () input →
    Layout B N input L M cuBase outBase →
    Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M) g → g.Finished →
    ∀ n : Fin N, ∃ v, g.global.rd (outBase + (n.val : ℤ)*4).toNat = some ⟨.w32, v⟩ ∧
      Val.Agree .w32 (.int (((CuBlocksToBatchKernel_spec B N).f_math () input).mBlocksToBatchIdx n)) v

omit [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜] in
private theorem fits_of_load {L : Launch 𝕜} {off : Nat} {w : Width} {z : ℤ}
    (h : L.param.load off w = some (.int z)) (hz : 0 ≤ z ∧ z < 2^w.bits) :
    ParamFits L off w ∧ 0 ≤ paramInt L off w ∧ paramInt L off w < 2^w.bits := by
  have hv : MemRead.intAt? L.param off w = some z := by
    change (match L.param.load off w with | some (.int v) => some v | _ => none) = some z
    rw [h]
  simpa [ParamFits, paramInt, hv] using hz

theorem correct_of_checked (body : Stmt) (hbody : checkFa4BinSearchBody parameters body = true)
    (hnc : stmtIsNoCollAsync body = true) : Correct (𝕜 := 𝕜) body := by
  intro B N input L M cuBase outBase regs g pre lay run fin n
  have hB := pre.2
  have hN := lay.nFits
  have hLaunch : summary.LaunchFits ⟨128,1,1⟩ L := by
    refine ⟨lay.block, rfl, by rw [lay.gridX]; omega, by rw [lay.gridY]; decide,
      by rw [lay.gridZ]; decide, ?_⟩
    intro p hp
    change p ∈ [(0,.w64),(8,.w32),(16,.w64),(24,.w32)] at hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl | rfl | rfl
    · exact Or.inl (fits_of_load lay.cuPtr lay.cuRange)
    · exact Or.inl (fits_of_load lay.cuShape (by change _ ∧ _ < 2^32; omega))
    · exact Or.inl (fits_of_load lay.outPtr lay.outRange)
    · exact Or.inl (fits_of_load lay.outShape (by change _ ∧ _ < 2^32; omega))
  let cu (i : Nat) : ℤ := input.mCuTotalBlocks ⟨min i B, by omega⟩
  have hload (b : Fin (B+1)) : M.load (cuBase + (b.val : ℤ)*4).toNat .w32 = some (.int (cu b)) ∧
      0 ≤ cu b ∧ cu b < 2^31 := by
    have he : cu b = (input.mCuTotalBlocks b : ℤ) := by
      simp [cu, Nat.min_eq_left (show b.val ≤ B by omega)]
    rw [he]
    exact ⟨lay.inputLoaded b, by positivity, by exact_mod_cast lay.inputFits b⟩
  have result := sgrid_fa4BinSearch_post_sound (paramSpecsValid_of_check (E := summary) (ps := parameters) rfl) hLaunch rfl
    lay.cluster hbody hnc lay.disjointCells lay.cellWidth lay.cuPtr lay.cuShape lay.outPtr lay.outShape
    hB (by omega) hN lay.gridX lay.gridY lay.gridZ lay.cuRange.1 lay.cuEnd hload
    lay.outRange.1 lay.outEnd lay.aligned lay.separate run fin n
  exact (show TensorLean.Loop.binSearch cu n.val 0 B =
      ((CuBlocksToBatchKernel_spec B N).f_math () input).mBlocksToBatchIdx n from
      TensorLean.Spec.ConcreteHelpers.binSearch_eq_fin_sum B input.mCuTotalBlocks pre.1 n.val) ▸ result

/-! ## 3. Official Lowered `MemSpec` Total End-to-End Correctness (SM90 & SM100) -/

/-- Exact parameter layout of official lowered `CuBlocksToBatchKernel` (SM90 & SM100). -/
def fa4Params (p0Name p1Name : String) : List Param :=
  [⟨p0Name, 0, 16⟩, ⟨p1Name, 16, 16⟩]

/-- Exact variable binding of official lowered `CuBlocksToBatchKernel` (SM90 & SM100). -/
def fa4Binding (p0Name p1Name : String) : Binding := fun srcName => List.lookup srcName [
  ("mBlocksToBatchIdx", .param p1Name 0 (.pointer (.int .w32 true))),
  ("mBlocksToBatchIdx.shape[0]", .param p1Name 8 (.int .w32 true)),
  ("mBlocksToBatchIdx.stride[0]", .compileTime 1),
  ("mCuTotalBlocks", .param p0Name 0 (.pointer (.int .w32 true))),
  ("mCuTotalBlocks.shape[0]", .param p0Name 8 (.int .w32 true)),
  ("mCuTotalBlocks.stride[0]", .compileTime 1),
  ("num_threads", .compileTime 128),
  ("gridDim.x", .sreg .nctaidX),
  ("gridDim.y", .sreg .nctaidY),
  ("gridDim.z", .sreg .nctaidZ),
  ("blockDim.x", .sreg .ntidX),
  ("blockDim.y", .sreg .ntidY),
  ("blockDim.z", .sreg .ntidZ),
  ("gridid", .sreg .gridid)]

/-- Exact ABI structure matching the official lowered `CuBlocksToBatchKernel` `params` & `binding`
(identical on SM90 and SM100). -/
structure Fa4MemSpecABI {Sizes' : Type} (szB szN : Sizes' → ℕ)
    (p0Name p1Name : String)
    (params : List Param) (binding : Binding) (ms : MemSpec 𝕜) : Prop where
  hms     : ms = MemSpec.of (fun sz : Sizes' => @CuBlocksToBatchKernel_spec (szB sz) (szN sz))
              params binding ⟨128, 1, 1⟩ [] { inputs := [], outputs := [] }
  hparams : params = fa4Params p0Name p1Name
  hbind   : binding = fa4Binding p0Name p1Name
  hnep    : p0Name ≠ p1Name

/-- **Total End-to-End Correctness directly bound to official `CuBlocksToBatchKernel_spec` `MemSpec`**:
Proves BOTH:
1. **Operational Multi-CTA Termination** directly over `SGridStep L` (zero abstract `SyncBridge`/`NoCircularWait`), AND
2. **Literal Official Postcondition** `ms.post L M₀ (CellFnMem.of g_f.global)` on EVERY finished `SGridStep*` state.

All 16 layout facts (`L.ntid`, `L.cluster`, `L.nctaid`, all 4 `.param` loads, `N < 2^31`, `B + 1 < 2^31`,
`input.mCuTotalBlocks b < 2^31`, `cuEnd`, `outEnd`, input/output address separation) are derived
automatically from `CudaLaunchFits ms L` and `ms.pre L M₀`. Only the 6 explicit memory-model /
natural-alignment preconditions below remain outside `ms.pre`. -/
def TotalCorrectOfMemSpec (ms : MemSpec 𝕜) (body : Stmt) : Prop :=
  ∀ {L : Launch 𝕜} {regs : Fin L.nctaid.size → Fin 128 → RegFile 𝕜} {M₀ : Mem 𝕜},
    CudaLaunchFits ms L →
    ms.pre L M₀ →
    MemRead.CellsDisjoint M₀ →
    M₀.CellsLe8 →
    (∀ a z, M₀.load a .w32 = some (.int z) → 0 ≤ z ∧ z < 2 ^ 32) →
    paramInt L 0 .w64 % 4 = 0 →
    paramInt L 16 .w64 % 4 = 0 →
    (∀ (y : Addr) (cell : Cell 𝕜), M₀.rd y = some cell →
      ∀ (a_w a_r : Nat), (a_w + 4 ≤ a_r ∨ a_r + 4 ≤ a_w) →
        ¬ (Mem.overlaps y cell.w a_w 4 = true ∧ Mem.overlaps y cell.w a_r 4 = true)) →
    (∃ g_f : SGridConfig 𝕜 L.nctaid.size 128,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished) ∧
    (∀ g_f : SGridConfig 𝕜 L.nctaid.size 128,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f →
      g_f.Finished →
      ms.post L M₀ (CellFnMem.of g_f.global))

private theorem eval_fa4_cu_addr {p0 p1 : String} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (h0 : MemRead.intAt? L.param 0 .w64 = some (paramInt L 0 .w64)) (b : ℕ) :
    Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
      (Spec.Layout.Expr.var "mCuTotalBlocks" + (b : Spec.Layout.Expr) * (Spec.Layout.Expr.var "mCuTotalBlocks.stride").get (Spec.Layout.Expr.lit 0)) =
      some (.pointer (paramInt L 0 .w64 + (b : ℤ) * 4) (.int .w32 true)) := by
  have hstr : ((Spec.Layout.Expr.var "mCuTotalBlocks.stride").get (Spec.Layout.Expr.lit 0)).toString = "mCuTotalBlocks.stride[0]" := rfl
  have hval : fa4Binding p0 p1 "mCuTotalBlocks.stride[0]" = some (.compileTime 1) := rfl
  have hfind : (fa4Params p0 p1).find? (fun p => p.name == p0) = some ⟨p0, 0, 16⟩ := by simp [fa4Params]
  have hbind0 : fa4Binding p0 p1 "mCuTotalBlocks" = some (.param p0 0 (.pointer (.int .w32 true))) := rfl
  simp only [Spec.Lowering.eval, Spec.Lowering.srcVar, hstr, hval, hbind0, hfind,
    Option.bind_eq_bind, Option.bind_some]
  unfold Spec.Lowering.read
  have hnn : ¬ ((0 : ℤ) < 0) := by omega
  have hload0 : MemRead.load L.param 0 .w64 = some (.int (paramInt L 0 .w64)) := by
    simp only [MemRead.intAt?] at h0
    cases hl : MemRead.load L.param 0 .w64 with
    | none => rw [hl] at h0; cases h0
    | some v =>
      rw [hl] at h0; cases v with
      | int z => simp only [Option.some.injEq] at h0; subst h0; rfl
      | _ => cases h0
  simp [hnn, SrcType.ptxWidth, hload0, SrcType.decode, SrcValue.mul, SrcValue.add, SrcType.bytes?, Width.bytes]

private theorem eval_fa4_out_addr {M : Type} [MemRead M 𝕜] {p0 p1 : String} (hnep : p0 ≠ p1)
    {L : Launch 𝕜} {M₀ : M}
    (h16 : MemRead.intAt? L.param 16 .w64 = some (paramInt L 16 .w64)) (n : ℕ) :
    Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
      (Spec.Layout.Expr.var "mBlocksToBatchIdx" + (n : Spec.Layout.Expr) * (Spec.Layout.Expr.var "mBlocksToBatchIdx.stride").get (Spec.Layout.Expr.lit 0)) =
      some (.pointer (paramInt L 16 .w64 + (n : ℤ) * 4) (.int .w32 true)) := by
  have hstr : ((Spec.Layout.Expr.var "mBlocksToBatchIdx.stride").get (Spec.Layout.Expr.lit 0)).toString = "mBlocksToBatchIdx.stride[0]" := rfl
  have hval : fa4Binding p0 p1 "mBlocksToBatchIdx.stride[0]" = some (.compileTime 1) := rfl
  have hfind : (fa4Params p0 p1).find? (fun p => p.name == p1) = some ⟨p1, 16, 16⟩ := by simp [fa4Params, hnep]
  have hbind1 : fa4Binding p0 p1 "mBlocksToBatchIdx" = some (.param p1 0 (.pointer (.int .w32 true))) := rfl
  simp only [Spec.Lowering.eval, Spec.Lowering.srcVar, hstr, hval, hbind1, hfind,
    Option.bind_eq_bind, Option.bind_some]
  unfold Spec.Lowering.read
  have hnn : ¬ ((16 : ℤ) < 0) := by omega
  have hload16 : MemRead.load L.param 16 .w64 = some (.int (paramInt L 16 .w64)) := by
    simp only [MemRead.intAt?] at h16
    cases hl : MemRead.load L.param 16 .w64 with
    | none => rw [hl] at h16; cases h16
    | some v =>
      rw [hl] at h16; cases v with
      | int z => simp only [Option.some.injEq] at h16; subst h16; rfl
      | _ => cases h16
  simp [hnn, SrcType.ptxWidth, hload16, SrcType.decode, SrcValue.mul, SrcValue.add, SrcType.bytes?, Width.bytes]

private structure Fa4PreFacts (B N : ℕ) (input : CuBlocksToBatchKernel_In B) (L : Launch 𝕜) (M₀ : Mem 𝕜) : Prop where
  hpre0   : Monotone input.mCuTotalBlocks ∧ 2 * B ≤ 2 ^ 31
  hload0  : L.param.load 0 .w64 = some (.int (paramInt L 0 .w64))
  hint0   : MemRead.intAt? L.param 0 .w64 = some (paramInt L 0 .w64)
  h0_0    : 0 ≤ paramInt L 0 .w64
  h0_lt   : paramInt L 0 .w64 < 2 ^ 64
  hload8  : L.param.load 8 .w32 = some (.int ((B + 1 : ℕ) : ℤ))
  hB1_lt  : B + 1 < 2 ^ 31
  hload16 : L.param.load 16 .w64 = some (.int (paramInt L 16 .w64))
  hint16  : MemRead.intAt? L.param 16 .w64 = some (paramInt L 16 .w64)
  h16_0   : 0 ≤ paramInt L 16 .w64
  h16_lt  : paramInt L 16 .w64 < 2 ^ 64
  hload24 : L.param.load 24 .w32 = some (.int (N : ℤ))
  hN_lt   : N < 2 ^ 31
  hgx     : L.nctaid.x = (N + 127) / 128
  hgy     : L.nctaid.y = 1
  hgz     : L.nctaid.z = 1
  hcu_ld  : ∀ b : Fin (B + 1),
    M₀.load (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat .w32 = some (.int (input.mCuTotalBlocks b)) ∧
    0 ≤ (input.mCuTotalBlocks b : ℤ) ∧ (input.mCuTotalBlocks b : ℤ) < 2 ^ 31

private theorem extract_fa4_pre {Sizes' : Type} {szB szN : Sizes' → ℕ}
    {p0 p1 : String} {params : List Param} {binding : Binding} {ms : MemSpec 𝕜}
    (hABI : Fa4MemSpecABI szB szN p0 p1 params binding ms)
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {sz : Sizes'}
    {s : Unit}
    {input : CuBlocksToBatchKernel_In (szB sz)}
    (hL : CudaLaunchFits ms L)
    (hpre : (LoweredSpec.of (CuBlocksToBatchKernel_spec (szB sz) (szN sz)) params binding L).pre s input M₀)
    (hwords : ∀ a z, M₀.load a .w32 = some (.int z) → 0 ≤ z ∧ z < 2 ^ 32) :
    Fa4PreFacts (szB sz) (szN sz) input L M₀ := by
  obtain ⟨hms, hparams, hbind, hnep⟩ := hABI
  subst hms; subst hparams; subst hbind
  have hp0 := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL "mCuTotalBlocks"
    ⟨p0, 0, 16⟩ 0 (.pointer (.int .w32 true)) .w64 rfl (by simp [MemSpec.of, fa4Params]) rfl (fun _ h => nomatch h)
  have hp8 := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL "mCuTotalBlocks.shape[0]"
    ⟨p0, 0, 16⟩ 8 (.int .w32 true) .w32 rfl (by simp [MemSpec.of, fa4Params]) rfl (fun _ h => nomatch h)
  have hp16 := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL "mBlocksToBatchIdx"
    ⟨p1, 16, 16⟩ 0 (.pointer (.int .w32 true)) .w64 rfl (by simp [MemSpec.of, fa4Params]) rfl (fun _ h => nomatch h)
  have hp24 := TensorLean.Spec.ConcreteHelpers.cuda_param_facts_gen hL "mBlocksToBatchIdx.shape[0]"
    ⟨p1, 16, 16⟩ 8 (.int .w32 true) .w32 rfl (by simp [MemSpec.of, fa4Params]) rfl (fun _ h => nomatch h)
  simp only [Nat.zero_add, show (16 : Nat) + 0 = 16 by rfl, show (16 : Nat) + 8 = 24 by rfl] at hp0 hp8 hp16 hp24
  have hpre_math : Monotone input.mCuTotalBlocks ∧ 2 * szB sz ≤ 2 ^ 31 := hpre.1
  have hLow := hpre.2
  dsimp only [LoweredSpec.of, CuBlocksToBatchKernel_spec, Spec.Lowering.lower] at hLow
  simp only [List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff, implies_true, and_true] at hLow
  rcases hLow with ⟨hCu_in, hB_in, hN_in, hG_in⟩
  have h8_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
      ((Spec.Layout.Expr.var "mCuTotalBlocks.shape").get (Spec.Layout.Expr.lit 0)) =
      some (.int (signedBits .w32 (paramInt L 8 .w32))) := by
    have hstr : ((Spec.Layout.Expr.var "mCuTotalBlocks.shape").get (Spec.Layout.Expr.lit 0)).toString = "mCuTotalBlocks.shape[0]" := rfl
    have hfind : (fa4Params p0 p1).find? (fun p => p.name == p0) = some ⟨p0, 0, 16⟩ := by simp [fa4Params]
    have hlu : fa4Binding p0 p1 "mCuTotalBlocks.shape[0]" = some (.param p0 8 (.int .w32 true)) := rfl
    rw [Spec.Lowering.eval]; rw [hstr, hlu]; dsimp only [Option.isSome]
    simp only [↓reduceIte, Spec.Lowering.srcVar, hlu, hfind, Option.bind_eq_bind, Option.bind_some]
    unfold Spec.Lowering.read
    have h08 : ¬ (((0 : ℕ) : ℤ) + ((8 : ℕ) : ℤ) < 0) := by omega
    have h08n : (((0 : ℕ) : ℤ) + ((8 : ℕ) : ℤ)).toNat = 8 := rfl
    simp only [h08, h08n, ↓reduceIte, SrcType.ptxWidth, Option.bind_some, hp8.1, SrcType.decode, signedBits, Width.bits]
  have h24_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
      ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0)) =
      some (.int (signedBits .w32 (paramInt L 24 .w32))) := by
    have hstr : ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0)).toString = "mBlocksToBatchIdx.shape[0]" := rfl
    have hfind : (fa4Params p0 p1).find? (fun p => p.name == p1) = some ⟨p1, 16, 16⟩ := by simp [fa4Params, hnep]
    have hlu : fa4Binding p0 p1 "mBlocksToBatchIdx.shape[0]" = some (.param p1 8 (.int .w32 true)) := rfl
    rw [Spec.Lowering.eval]; rw [hstr, hlu]; dsimp only [Option.isSome]
    simp only [↓reduceIte, Spec.Lowering.srcVar, hlu, hfind, Option.bind_eq_bind, Option.bind_some]
    unfold Spec.Lowering.read
    have h168 : ¬ (((16 : ℕ) : ℤ) + ((8 : ℕ) : ℤ) < 0) := by omega
    have h168n : (((16 : ℕ) : ℤ) + ((8 : ℕ) : ℤ)).toNat = 24 := rfl
    simp only [h168, h168n, ↓reduceIte, SrcType.ptxWidth, Option.bind_some, hp24.1, SrcType.decode, signedBits, Width.bits]
  have h8_signed : signedBits .w32 (paramInt L 8 .w32) = ((szB sz + 1 : ℕ) : ℤ) := by
    have h0 := hB_in ()
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (szB sz) = true then none
      else Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        (Spec.Layout.Expr.sub ((Spec.Layout.Expr.var "mCuTotalBlocks.shape").get (Spec.Layout.Expr.lit 0)) (Spec.Layout.Expr.lit 1)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (szB sz)) at h0
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte] at h0
    rw [Spec.Lowering.eval, h8_eval, Spec.Lowering.eval] at h0
    simp only [SrcValue.sub, Option.bind_eq_bind, Option.bind_some,
      Spec.Lowering.SrcValue.same_int, Option.some.injEq, SrcValue.int.injEq, reduceCtorEq,
      false_and, exists_false, or_false] at h0
    omega
  have h8_eq : paramInt L 8 .w32 = ((szB sz + 1 : ℕ) : ℤ) ∧ szB sz + 1 < 2 ^ 31 := by
    have hnn : 0 ≤ signedBits .w32 (paramInt L 8 .w32) := by omega
    have ⟨hlt, hs⟩ := (signedBits_nonneg_iff_of_fits hp8.2.2.1 hp8.2.2.2).mp hnn
    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩
  have h24_signed : signedBits .w32 (paramInt L 24 .w32) = (szN sz : ℤ) := by
    have h0 := hN_in ()
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (szN sz) = true then none
      else Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (szN sz)) at h0
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte,
      h24_eval, Spec.Lowering.SrcValue.same_int, Option.some.injEq, SrcValue.int.injEq, reduceCtorEq,
      false_and, exists_false, or_false] at h0
    exact h0
  have h24_eq : paramInt L 24 .w32 = (szN sz : ℤ) ∧ szN sz < 2 ^ 31 := by
    have hnn : 0 ≤ signedBits .w32 (paramInt L 24 .w32) := by omega
    have ⟨hlt, hs⟩ := (signedBits_nonneg_iff_of_fits hp24.2.2.1 hp24.2.2.2).mp hnn
    exact ⟨by omega, by simp [Width.bits] at hlt; omega⟩
  have hgrid : L.nctaid.x = (szN sz + 127) / 128 ∧ L.nctaid.y = 1 ∧ L.nctaid.z = 1 := by
    have hgx_in := hG_in ⟨0, ()⟩
    have hgy_in := hG_in ⟨1, ()⟩
    have hgz_in := hG_in ⟨2, ()⟩
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        ((Spec.Layout.Expr.var "gridDim.x").eq
          (Spec.Layout.Expr.div
            (Spec.Layout.Expr.sub
              (Spec.Layout.Expr.add ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0))
                (Spec.Layout.Expr.var "num_threads"))
              (Spec.Layout.Expr.lit 1))
            (Spec.Layout.Expr.var "num_threads"))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hgx_in
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        ((Spec.Layout.Expr.var "gridDim.y").eq (Spec.Layout.Expr.lit 1)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hgy_in
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        ((Spec.Layout.Expr.var "gridDim.z").eq (Spec.Layout.Expr.lit 1)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hgz_in
    have hnt_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀ (Spec.Layout.Expr.var "num_threads") = some (.int 128) := by
      have hlu : fa4Binding p0 p1 "num_threads" = some (.compileTime 128) := rfl
      rw [Spec.Lowering.eval]; simp only [Spec.Lowering.srcVar, hlu]
    have hgx_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀ (Spec.Layout.Expr.var "gridDim.x") = some (.int L.nctaid.x) := by
      have hlu : fa4Binding p0 p1 "gridDim.x" = some (.sreg .nctaidX) := rfl
      rw [Spec.Lowering.eval]; simp only [Spec.Lowering.srcVar, hlu, Launch.sreg, pure, Option.pure_def, Option.bind_eq_bind, Option.bind_some, Option.map_some]
    have hgy_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀ (Spec.Layout.Expr.var "gridDim.y") = some (.int L.nctaid.y) := by
      have hlu : fa4Binding p0 p1 "gridDim.y" = some (.sreg .nctaidY) := rfl
      rw [Spec.Lowering.eval]; simp only [Spec.Lowering.srcVar, hlu, Launch.sreg, pure, Option.pure_def, Option.bind_eq_bind, Option.bind_some, Option.map_some]
    have hgz_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀ (Spec.Layout.Expr.var "gridDim.z") = some (.int L.nctaid.z) := by
      have hlu : fa4Binding p0 p1 "gridDim.z" = some (.sreg .nctaidZ) := rfl
      rw [Spec.Lowering.eval]; simp only [Spec.Lowering.srcVar, hlu, Launch.sreg, pure, Option.pure_def, Option.bind_eq_bind, Option.bind_some, Option.map_some]
    have hadd_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        (Spec.Layout.Expr.add ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0))
          (Spec.Layout.Expr.var "num_threads")) =
        some (.int ((szN sz : ℤ) + 128)) := by
      rw [Spec.Lowering.eval, h24_eval, h24_signed, hnt_eval]
      simp only [SrcValue.add, Option.bind_eq_bind, Option.bind_some]
    have hsub_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        (Spec.Layout.Expr.sub
          (Spec.Layout.Expr.add ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0))
            (Spec.Layout.Expr.var "num_threads"))
          (Spec.Layout.Expr.lit 1)) =
        some (.int ((szN sz : ℤ) + 128 - 1)) := by
      rw [Spec.Lowering.eval, hadd_eval, Spec.Lowering.eval]
      simp only [SrcValue.sub, Option.bind_eq_bind, Option.bind_some]
    have hdiv_eval : Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        (Spec.Layout.Expr.div
          (Spec.Layout.Expr.sub
            (Spec.Layout.Expr.add ((Spec.Layout.Expr.var "mBlocksToBatchIdx.shape").get (Spec.Layout.Expr.lit 0))
              (Spec.Layout.Expr.var "num_threads"))
            (Spec.Layout.Expr.lit 1))
          (Spec.Layout.Expr.var "num_threads")) =
        some (.int (((szN sz : ℤ) + 128 - 1).tdiv 128)) := by
      rw [Spec.Lowering.eval, hsub_eval, hnt_eval]
      simp only [SrcValue.toInt, Spec.Lowering.intOp, pure, Option.pure_def,
        Option.bind_eq_bind, Option.bind_some, Option.some.injEq, show (128 : ℤ) ≠ 0 by decide, ↓reduceIte]
    simp only [Spec.Lowering.absent_bool, Spec.Lowering.srcValue_bool, Bool.false_eq_true, ↓reduceIte] at hgx_in hgy_in hgz_in
    rw [Spec.Lowering.eval, hgx_eval, hdiv_eval] at hgx_in
    rw [Spec.Lowering.eval, hgy_eval, Spec.Lowering.eval] at hgy_in
    rw [Spec.Lowering.eval, hgz_eval, Spec.Lowering.eval] at hgz_in
    simp only [SrcValue.toInt, Spec.Lowering.intOp, pure, Option.pure_def, Option.bind_eq_bind,
      Option.bind_some, Spec.Lowering.SrcValue.same_int, Option.some.injEq, SrcValue.int.injEq,
      reduceCtorEq, false_and, exists_false, or_false] at hgx_in hgy_in hgz_in
    have hx : (L.nctaid.x : ℤ) = (((szN sz : ℤ) + 128 - 1).tdiv 128) := by split_ifs at hgx_in <;> omega
    have hy : (L.nctaid.y : ℤ) = 1 := by split_ifs at hgy_in <;> omega
    have hz : (L.nctaid.z : ℤ) = 1 := by split_ifs at hgz_in <;> omega
    rw [Int.tdiv_eq_ediv_of_nonneg (by omega)] at hx
    exact ⟨by omega, by omega, by omega⟩
  have hcu_ld : ∀ b : Fin (szB sz + 1),
      M₀.load (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat .w32 = some (.int (input.mCuTotalBlocks b)) ∧
      0 ≤ (input.mCuTotalBlocks b : ℤ) ∧ (input.mCuTotalBlocks b : ℤ) < 2 ^ 31 := by
    intro b
    have hb := hCu_in ⟨b, ()⟩
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (input.mCuTotalBlocks b) = true then none
      else deref M₀ (Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L M₀
        (Spec.Layout.Expr.var "mCuTotalBlocks" + (b.val : Spec.Layout.Expr) * (Spec.Layout.Expr.var "mCuTotalBlocks.stride").get (Spec.Layout.Expr.lit 0))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (input.mCuTotalBlocks b)) at hb
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte] at hb
    rw [eval_fa4_cu_addr (p0 := p0) (p1 := p1) (M₀ := M₀) hp0.2.1 b.val] at hb
    dsimp only [deref] at hb
    obtain ⟨_, z, hz_ld, hz_dec⟩ := TensorLean.Spec.ValHelpers.load_int32_of_same hb
    obtain ⟨hz0, hz32⟩ := hwords _ z hz_ld
    have hz_lt31 : z < 2 ^ 31 := by split_ifs at hz_dec with h <;> omega
    have hz_eq : z = (input.mCuTotalBlocks b : ℤ) := by
      simp only [hz_lt31, ↓reduceIte] at hz_dec; exact hz_dec
    subst hz_eq
    exact ⟨hz_ld, by omega, hz_lt31⟩
  exact ⟨hpre_math, hp0.1, hp0.2.1, hp0.2.2.1, hp0.2.2.2,
    by rw [← h8_eq.1]; exact hp8.1, h8_eq.2,
    hp16.1, hp16.2.1, hp16.2.2.1, hp16.2.2.2,
    by rw [← h24_eq.1]; exact hp24.1, h24_eq.2,
    hgrid.1, hgrid.2.1, hgrid.2.2, hcu_ld⟩

/-- **Master Official-`MemSpec` Total End-to-End Correctness Theorem for FA4 `CuBlocksToBatchKernel`**
(SM90, SM100, and any register-renamed equivalent). Checked completely by `rfl`! -/
theorem totalCorrectOfMemSpec_of_checked {Sizes' : Type} {szB szN : Sizes' → ℕ}
    {p0 p1 : String} {params : List Param} {binding : Binding} {ms : MemSpec 𝕜}
    (hABI : Fa4MemSpecABI szB szN p0 p1 params binding ms)
    (body : Stmt)
    (hchk : checkFa4MemSpecTotal body = true)
    (hnc : stmtIsNoCollAsync body = true) :
    TotalCorrectOfMemSpec (𝕜 := 𝕜) ms body := by
  simp only [checkFa4MemSpecTotal, Bool.and_eq_true] at hchk
  obtain ⟨hchkTot, hnp_chk⟩ := hchk
  have hchkBody := checkFa4BinSearchBody_of_total hchkTot
  intro L regs M₀ hL hSp hdisj hM0_le8 hwords hAlignCu hAlignOut hNoStraddle
  have hABI' := hABI
  obtain ⟨hms, hparams, hbind, hnep⟩ := hABI
  have hSp' := hSp; rw [hms] at hSp'; dsimp only [MemSpec.of] at hSp'
  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'
  -- Helper: given any `(sz, s, input, hpre)` build all launch/bounds/separation facts!
  have mkFacts : ∀ (sz : Sizes') (s : Unit)
      (input : CuBlocksToBatchKernel_In (szB sz)),
      (LoweredSpec.of (CuBlocksToBatchKernel_spec (szB sz) (szN sz)) params binding L).pre s input M₀ →
      ∃ (F : Fa4PreFacts (szB sz) (szN sz) input L M₀),
        summary.LaunchFits ⟨128, 1, 1⟩ L ∧
        (∀ b : Fin (szB sz + 1), paramInt L 0 .w64 + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64) ∧
        (∀ n : Fin (szN sz), paramInt L 16 .w64 + (n.val : ℤ) * 4 + 4 ≤ 2 ^ 64) ∧
        (∀ (b : Fin (szB sz + 1)) (n : Fin (szN sz)),
          RangesCellDisjoint M₀ (paramInt L 16 .w64 + (n.val : ℤ) * 4).toNat 4
            (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat 4) := by
    intro sz s input hpre
    have F := extract_fa4_pre hABI' hL hpre hwords
    have hmem := hall sz s input hpre
    have hLaunch : summary.LaunchFits ⟨128, 1, 1⟩ L := by
      have hntid : L.ntid = some ⟨128, 1, 1⟩ := by rw [hms] at hL; exact hL.1
      refine ⟨hntid, rfl, by rw [F.hgx]; have := F.hN_lt; omega, by rw [F.hgy]; decide,
        by rw [F.hgz]; decide, ?_⟩
      intro p hp
      change p ∈ [(0, .w64), (8, .w32), (16, .w64), (24, .w32)] at hp
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl
      · exact Or.inl (fits_of_load F.hload0 ⟨F.h0_0, F.h0_lt⟩)
      · exact Or.inl (fits_of_load F.hload8 (by change _ ∧ _ < 2 ^ 32; have := F.hB1_lt; omega))
      · exact Or.inl (fits_of_load F.hload16 ⟨F.h16_0, F.h16_lt⟩)
      · exact Or.inl (fits_of_load F.hload24 (by change _ ∧ _ < 2 ^ 32; have := F.hN_lt; omega))
    have hcuEnd : ∀ b : Fin (szB sz + 1), paramInt L 0 .w64 + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64 := by
      intro b
      have hin := (hmem.1 _ rfl).1 _ (List.Mem.head _) _ rfl ⟨b, ()⟩ _ _ .w32
        (by rw [hparams, hbind]; exact eval_fa4_cu_addr (p0 := p0) (p1 := p1) (M₀ := M₀) F.hint0 b.val) rfl
      have := hin.2; simp only [Width.bytes] at this; exact this
    have houtEnd : ∀ n : Fin (szN sz), paramInt L 16 .w64 + (n.val : ℤ) * 4 + 4 ≤ 2 ^ 64 := by
      intro n
      have hin := (hmem.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨n, ()⟩ _ _ .w32
        (by rw [hparams, hbind]; exact eval_fa4_out_addr (p0 := p0) (p1 := p1) hnep (M₀ := M₀) F.hint16 n.val) rfl
      have := hin.2; simp only [Width.bytes] at this; exact this
    have hsep : ∀ (b : Fin (szB sz + 1)) (n : Fin (szN sz)),
        RangesCellDisjoint M₀ (paramInt L 16 .w64 + (n.val : ℤ) * 4).toNat 4
          (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat 4 := by
      intro b n
      have hapart := (hmem.2.1 _ rfl 0 _ rfl ⟨n, ()⟩ _ .w32
        ⟨_, rfl, _, by rw [hparams, hbind]; exact eval_fa4_out_addr (p0 := p0) (p1 := p1) hnep (M₀ := M₀) F.hint16 n.val, rfl⟩).1
      have hdisj_int := hapart 0 _ rfl (fun h => by cases h.1) ⟨b, ()⟩ _ .w32
        ⟨_, rfl, _, by rw [hparams, hbind]; exact eval_fa4_cu_addr (p0 := p0) (p1 := p1) (M₀ := M₀) F.hint0 b.val, rfl⟩
      simp only [Width.bytes] at hdisj_int
      have hsep_nat : (paramInt L 16 .w64 + (n.val : ℤ) * 4).toNat + 4 ≤ (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat ∨
          (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat + 4 ≤ (paramInt L 16 .w64 + (n.val : ℤ) * 4).toNat := by
        have := F.h0_0; have := F.h16_0; omega
      exact ⟨hsep_nat, fun y cell hy => hNoStraddle y cell hy _ _ hsep_nat⟩
    exact ⟨F, hLaunch, hcuEnd, houtEnd, hsep⟩
  constructor
  · -- Part 1: Operational Multi-CTA `SGridStep*` Termination!
    obtain ⟨F₀, hLaunch₀, hcuEnd₀, houtEnd₀, hsep₀⟩ := mkFacts sz₀ s₀ i₀ hpre₀
    let cu₀ (k : Nat) : ℤ := i₀.mCuTotalBlocks ⟨min k (szB sz₀), by omega⟩
    have hcu_ld₀ : ∀ b : Fin (szB sz₀ + 1),
        M₀.load (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu₀ b.val)) ∧
        0 ≤ cu₀ b.val ∧ cu₀ b.val < 2 ^ 31 := fun b => by
      have he : cu₀ b.val = (i₀.mCuTotalBlocks b : ℤ) := by
        simp [cu₀, Nat.min_eq_left (show b.val ≤ szB sz₀ by omega)]
      rw [he]; exact F₀.hcu_ld b
    exact sgrid_fa4BinSearch_terminates (paramSpecsValid_of_check (E := summary) (ps := parameters) rfl)
      hLaunch₀ rfl hcluster hchkTot hnc hdisj hM0_le8
      F₀.hload0 F₀.hload8 F₀.hload16 F₀.hload24
      F₀.hpre0.2 F₀.hB1_lt F₀.hN_lt F₀.hgx F₀.hgy F₀.hgz
      F₀.h0_0 hAlignCu hcuEnd₀ hcu_ld₀ F₀.h16_0 houtEnd₀ hAlignOut hsep₀
  · -- Part 2: Literal Official Postcondition `ms.post L M₀ (CellFnMem.of g_f.global)`!
    intro g_f hrun hfin
    rw [hms]; dsimp only [MemSpec.of, LoweredSpec.of, CuBlocksToBatchKernel_spec, Spec.Lowering.lower]
    intro sz s input hpre view hview
    simp only [List.mem_filter, List.mem_singleton] at hview
    obtain ⟨rfl, _⟩ := hview
    intro ⟨n, _⟩
    obtain ⟨F, hLaunch, hcuEnd, houtEnd, hsep⟩ := mkFacts sz s input hpre
    let cu (k : Nat) : ℤ := input.mCuTotalBlocks ⟨min k (szB sz), by omega⟩
    have hcu_ld : ∀ b : Fin (szB sz + 1),
        M₀.load (paramInt L 0 .w64 + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
        0 ≤ cu b.val ∧ cu b.val < 2 ^ 31 := fun b => by
      have he : cu b.val = (input.mCuTotalBlocks b : ℤ) := by
        simp [cu, Nat.min_eq_left (show b.val ≤ szB sz by omega)]
      rw [he]; exact F.hcu_ld b
    have hexact := sgrid_fa4_outputs_exact_int (paramSpecsValid_of_check (E := summary) (ps := parameters) rfl)
      hLaunch rfl hcluster hchkBody hnp_chk hnc hdisj hM0_le8
      F.hload0 F.hload8 F.hload16 F.hload24
      F.hpre0.2 F.hB1_lt F.hN_lt F.hgx F.hgy F.hgz
      F.h0_0 hcuEnd hcu_ld F.h16_0 houtEnd hAlignOut hsep hrun hfin n
    have hbin_eq : TensorLean.Loop.binSearch cu (n.val : ℤ) 0 (szB sz) =
        ∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, 1 :=
      TensorLean.Spec.ConcreteHelpers.binSearch_eq_fin_sum (szB sz) input.mCuTotalBlocks F.hpre0.1 n.val
    rw [hbin_eq] at hexact
    have hsum_le : (∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, (1 : ℕ)) ≤ szB sz := by
      calc ∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, (1 : ℕ)
          = (Finset.univ.filter fun b : Fin (szB sz) => input.mCuTotalBlocks[b.succ] ≤ n.val).card := by simp
        _ ≤ Finset.univ.card := Finset.card_le_card (Finset.filter_subset _ _)
        _ = szB sz := by simp
    have hsum_lt31 : ((∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, (1 : ℕ) : ℕ) : ℤ) < 2 ^ 31 := by
      have := F.hB1_lt; omega
    rw [hparams, hbind]
    change SrcValue.Same
      (if Spec.Lowering.absent (𝕜 := 𝕜) (∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, (1 : ℕ)) = true then none
      else deref (CellFnMem.of g_f.global)
        (Spec.Lowering.eval (fa4Binding p0 p1) (fa4Params p0 p1) L (CellFnMem.of g_f.global)
          (Spec.Layout.Expr.var "mBlocksToBatchIdx" + (n.val : Spec.Layout.Expr) * (Spec.Layout.Expr.var "mBlocksToBatchIdx.stride").get (Spec.Layout.Expr.lit 0))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (∑ b : Fin (szB sz) with input.mCuTotalBlocks[b.succ] ≤ n.val, (1 : ℕ)))
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte]
    rw [eval_fa4_out_addr (p0 := p0) (p1 := p1) hnep (M₀ := CellFnMem.of g_f.global) F.hint16 n.val]
    dsimp only [deref]
    have hnn : 0 ≤ paramInt L 16 .w64 + (n.val : ℤ) * 4 := by have := F.h16_0; omega
    rw [TensorLean.Spec.ValHelpers.read_cellFnMem_int32_of_rd hnn (by positivity) hsum_lt31 hexact]
    rfl

end LegacyAndMemSpec

end TensorLean.Spec.Fa4BatchIndex
