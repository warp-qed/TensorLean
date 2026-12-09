import Reconstruct.PureCert
import Reconstruct.FinalValue
import TensorLean.Loop.BinarySearch
import TensorLean.Spec.ValHelpers

/-!
# End-to-End Register-Allocation-Invariant Binary-Search Loop Soundness (`TensorLean.Spec.BinSearchVal`)

Certifies compiled PTX binary-search kernels (e.g., FlashAttention-4 `CuBlocksToBatchKernel`)
directly over `SGridStep*` execution of `body : Stmt` all the way to post-execution global memory
`g_f.global` holding `TensorLean.Loop.binSearch cu n 0 B` for every `n : Fin N`.

## Invariance Properties
- **Register-allocation invariant**: zero hardcoded register indices; live registers (`rCuShape`,
  `rdCu`, `rdOut`, `rTid`, `rHi`, `rLo`, `gOob`, `gEmpty`, `gLoop`) are inferred automatically
  and straight-line blocks (`sInnerPre`, `sLoopInit`, `sLoopBody`, `sEpilogue`) are evaluated via
  the kernel-reducible pure symbolic executor `pureExecBlock`, eliminating all scratch registers.
- **Instruction-scheduling & dead-code invariant**: independent instruction reorderings and dead
  scratch instructions vanish in the symbolic output terms.
- **Commutativity & idiom invariant**: supports commutative `add`/`and`/`or`/`mul.wide`, both
  comparison polarities (`gt`/`lt`/`le`/`ge`) with matching `selp`, NVVM's 10-instruction signed
  floor-div-2 idiom as well as `(hi + lo) >>> 1` and `lo + ((hi - lo) >>> 1)`, and both
  `(cuBase + mid * 4) + 4` and `cuBase + (mid + 1) * 4`.
- **Zero `sorryAx`, zero `native_decide`, zero SMT axioms** (`checkFa4BinSearchBody` reduces
  inside the Lean kernel via `by rfl`).
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

set_option maxHeartbeats 6000000
set_option maxRecDepth 65536

namespace TensorLean.Spec.BinSearchVal

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert PtxSem.Symbolic.Reconstruct.PureCert
open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.Summary
open TensorLean.Spec.ValHelpers

/-! ## 1. Constant-Register `ReadsVal` & Single-Instruction `SymStmt` Combinators -/

section CoreLemmas

variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-- If `v` agrees with `.int z` at width `w` (`0 ≤ z < 2^w`), then `ReadsVal` holds for `.const z`. -/
theorem readsVal_const_of_agree {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {w : Width} {z : ℤ} {v : Val 𝕜}
    (hw : w = .w32 ∨ w = .w64)
    (hz : 0 ≤ z ∧ z < 2 ^ w.bits)
    (hag : Val.Agree w (.int z) v) :
    ReadsVal envV M₀ (.bits w) (.const z) v := by
  cases hag with
  | refl => exact readsVal_const_int envV M₀ w z hz
  | @intPair w h hh lo hi a b hl hhi ha hb =>
    have hdir : ReadsValDirect envV M₀ (.bits w) (.const (a + b * 2 ^ h.bits)) (.pair lo hi) := by
      intro u hu
      simp only [SymTerm.evalVal, Option.some.injEq] at hu; subst hu
      exact ⟨.intPair w h hh hl hhi ha hb, hz⟩
    rcases hw with rfl | rfl
    · have hh16 : h = .w16 := by simp [Width.half?] at hh; exact hh.symm
      subst hh16
      have hpos16 : (0 : ℤ) < 2 ^ Width.w16.bits := by decide
      have hmod : (a + b * 2 ^ Width.w16.bits) % 2 ^ Width.w16.bits = a := by
        rw [Int.add_mul_emod_self_right, Int.emod_eq_of_lt ha.1 ha.2]
      have hdiv : (a + b * 2 ^ Width.w16.bits) / 2 ^ Width.w16.bits = b := by
        rw [Int.add_mul_ediv_right _ _ (ne_of_gt hpos16), Int.ediv_eq_zero_of_lt ha.1 ha.2, zero_add]
      refine ⟨hdir, ?_, ?_, ?_⟩
      · intro c hc
        simp only [Val.half, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hc; subst hc
        intro u hu
        simp only [SymTerm.mk1, Fn1.eval, PackTy.part, hmod, SymTerm.evalVal, Option.some.injEq] at hu
        subst hu; exact ⟨hl, ha⟩
      · intro c hc
        simp only [Val.half, ↓reduceIte, Option.some.injEq] at hc; subst hc
        intro u hu
        simp only [SymTerm.mk1, Fn1.eval, PackTy.part, hdiv, Int.emod_eq_of_lt hb.1 hb.2,
          SymTerm.evalVal, Option.some.injEq] at hu
        subst hu; exact ⟨hhi, hb⟩
      · intro c hc u hu
        simp only [SymTerm.mk1, Fn1.eval, Fn1.isData, Bool.true_or, ↓reduceIte, SymTerm.evalVal, Option.bind_some] at hu
        change Fn1.evalVal M₀ trunc16Fn (.int (a + b * 2 ^ Width.w16.bits)) = some u at hu
        let z := a + b * 2 ^ Width.w16.bits
        have hev1 : (Scratch.thread ([.int z] : List (Val 𝕜))).eval (Scratch.r 1 : Operand B32) = .int z := rfl
        have ht : Fn1.evalVal M₀ trunc16Fn (.int z) = some (.int (z % 2 ^ Width.w16.bits)) := by
          simp [Fn1.evalVal, Fn1.isData, Fn1.instr, Scratch.run, exec, hev1, Val.chop_self,
            withSome, Val.bits?, ITy.widen, CTy.ity, CTy.width, Thread.next, Thread.set,
            RegFile.get_set_self, Width.bits]
        change Fn1.evalVal M₀ trunc16Fn (.int z) = some u at hu
        rw [ht, Option.some.injEq] at hu
        subst u
        have hch := (Val.Agree.intPair .w32 .w16 hh hl hhi ha hb).chop_agree_of_le (sw := .w32) (st := .w16) (by decide) hz
        have h16 : Val.chop (𝕜 := 𝕜) .w32 .w16 (.int z) = some (.int (z % 2 ^ Width.w16.bits)) := by
          simp [Val.chop, Width.halves, Width.bits, Val.half]
        rw [hc, h16] at hch
        exact hch
    · have hh32 : h = .w32 := by simp [Width.half?] at hh; exact hh.symm
      subst hh32
      have hpos32 : (0 : ℤ) < 2 ^ Width.w32.bits := by decide
      have hmod : (a + b * 2 ^ Width.w32.bits) % 2 ^ Width.w32.bits = a := by
        rw [Int.add_mul_emod_self_right, Int.emod_eq_of_lt ha.1 ha.2]
      have hdiv : (a + b * 2 ^ Width.w32.bits) / 2 ^ Width.w32.bits = b := by
        rw [Int.add_mul_ediv_right _ _ (ne_of_gt hpos32), Int.ediv_eq_zero_of_lt ha.1 ha.2, zero_add]
      refine ⟨hdir, ?_, ?_⟩
      · intro c hc
        simp only [Val.half, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hc; subst hc
        simp only [SymTerm.mk1, Fn1.eval, PackTy.part, hmod]
        exact readsVal_const_of_agree (Or.inl rfl) ha hl
      · intro c hc
        simp only [Val.half, ↓reduceIte, Option.some.injEq] at hc; subst hc
        simp only [SymTerm.mk1, Fn1.eval, PackTy.part, hdiv, Int.emod_eq_of_lt hb.1 hb.2]
        exact readsVal_const_of_agree (Or.inl rfl) hb hhi

/-- Weaken a `ReadsVal` for `.bits w` from any term `x` evaluating to `some (.int z)` to `.const z`. -/
theorem readsVal_to_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {w : Width} {x : SymTerm} {z : ℤ} {v : Val 𝕜}
    (hw : w = .w32 ∨ w = .w64)
    (hx : x.evalVal envV M₀ = some (.int z))
    (hr : ReadsVal envV M₀ (.bits w) x v) :
    ReadsVal envV M₀ (.bits w) (.const z) v := by
  obtain ⟨hag, hfit⟩ := hr.direct (.int z) hx
  exact readsVal_const_of_agree hw hfit hag

/-- Weaken a `ReadsVal` for `.pred` from any term `x` evaluating to `some (.int (if b₀ then 1 else 0))`
to `.const (if b₀ then 1 else 0)`. -/
theorem readsVal_pred_to_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {x : SymTerm} {b₀ b : Bool}
    (hx : x.evalVal envV M₀ = some (.int (if b₀ then 1 else 0)))
    (hr : ReadsVal envV M₀ .pred x b) :
    ReadsVal envV M₀ .pred (.const (if b₀ then 1 else 0)) b := by
  intro u hu
  simp only [SymTerm.evalVal, Option.some.injEq] at hu; subst hu
  exact hr _ hx

/-- `ReadsVal` always holds for `.var (.initReg _ _)` when `envV` returns `none` on `initReg`. -/
theorem readsVal_initReg {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    (hinit : ∀ c i, envV (.initReg c i) = none)
    (τ : Ty) (c i : Nat) (v : τ.Holds 𝕜) :
    ReadsVal envV M₀ τ (.var (.initReg c i)) v := by
  cases τ with
  | pred =>
    intro u hu; simp [SymTerm.evalVal, hinit] at hu
  | bits w =>
    apply readsValBits_of_app1_eq
    · intro u hu; simp [SymTerm.evalVal, hinit] at hu
    · intro _; exact ⟨rfl, rfl, rfl⟩
    · intro _; exact ⟨rfl, rfl⟩
    · intro _; exact ⟨rfl, rfl⟩

/-- Helper: `SymStmt.instr_pure` for an unguarded instruction given a single-step `exec` theorem. -/
theorem symStmt_unguarded_pure {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r r' : SymRegs} {gi : GInstr}
    (hgd : gi.guard = none)
    (hnbra : ∀ tgt, gi.instr ≠ .bra tgt)
    (hnret : gi.instr ≠ .ret)
    (hng : gi.instr.mayWriteGlobal = false)
    (hbase_eq : r'.base = r.base)
    (hexec : ∀ (th th' : Thread 𝕜) (sh sh' : CTAShared 𝕜),
      r.DescribesVal envV M₀ th.regs →
      r.BaseReadsVal envV M₀ th →
      (∀ a_r w_r, R_env a_r w_r → sh.global.load a_r w_r = M₀.load a_r w_r) →
      exec L tid gi.instr th sh = .next th' sh' →
      r'.DescribesVal envV M₀ th'.regs) :
    SymStmt L tid envV M₀ R_env r (.instr gi) r' [] false := by
  refine .instr_pure hnbra hng hbase_eq fun th th' sh sh' hr hbase hstat hreads hge => ?_
  rcases execG_next_full hge with ⟨_, th'', he, hregs⟩ | ⟨hg, _, _⟩
  · refine ⟨hregs ▸ hexec th th'' sh sh' hr hbase hreads he, ?_⟩
    rw [execG_status_eq (fun _ _ he' => exec_status_eq_of_ne_ret hnret he') hge, hstat]
    decide
  · simp [hgd] at hg

/-- Drop a single destination register to `.var (.initReg _ d.idx)` for any pure instruction
whose `dests` is `[⟨τ, d.idx⟩]` (handles dead / uninitialized computations uniformly). -/
theorem symStmt_drop_dest {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    (hinit : ∀ c i, envV (.initReg c i) = none)
    {r : SymRegs} {gi : GInstr} {τ : Ty} {d : Reg τ}
    (hgd : gi.guard = none)
    (hnbra : ∀ tgt, gi.instr ≠ .bra tgt)
    (hnret : gi.instr ≠ .ret)
    (hng : gi.instr.mayWriteGlobal = false)
    (hdest : gi.instr.dsts = [(τ, d.idx)]) :
    SymStmt L tid envV M₀ R_env r (.instr gi)
      (r.set τ d.idx (.var (.initReg (tyCode τ) d.idx))) [] false := by
  refine symStmt_unguarded_pure hgd hnbra hnret hng (SymRegs.base_set _ _ _ _)
    fun th th' sh sh' hr _ _ hexec => ?_
  intro τ' k
  rw [SymRegs.get_set]
  split_ifs with h
  · rcases h with ⟨rfl, rfl⟩
    exact readsVal_initReg hinit τ (tyCode τ) d.idx (th'.regs.get ⟨d.idx⟩)
  · have hne : (τ', k) ≠ (τ, d.idx) := fun heq => by
      rcases Prod.mk.inj heq with ⟨rfl, rfl⟩; exact h ⟨rfl, rfl⟩
    have heq := exec_frame hexec (⟨k⟩ : Reg τ') (by rw [hdest]; simpa using hne)
    rw [heq]
    exact hr τ' k

private theorem defTotalInt_false (envV : Var → Option (Val 𝕜)) :
    DefTotalInt envV (fun _ => false) :=
  fun _ h => by cases h

private theorem symRegs_set_describesVal_of_const {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {r : SymRegs} {rf : RegFile 𝕜} {w : Width} {idx : Nat} {x : SymTerm} {z : ℤ}
    (hw : w = .w32 ∨ w = .w64)
    (hx : x.evalVal envV M₀ = some (.int z))
    (hr : (r.set (.bits w) idx x).DescribesVal envV M₀ rf) :
    (r.set (.bits w) idx (.const z)).DescribesVal envV M₀ rf := by
  intro τ k
  have hk := hr τ k
  rw [SymRegs.get_set] at hk ⊢
  split_ifs at hk ⊢ with h
  · rcases h with ⟨rfl, rfl⟩
    exact readsVal_to_const hw hx hk
  · exact hk

private theorem isTotalInt_opnd_const {r : SymRegs} {τ : Ty} {o : Operand τ} {z : ℤ}
    (h : r.opnd o = .const z) : isTotalInt (fun _ => false) (r.opnd o) = true := by
  rw [h]; rfl

theorem symStmt_ibin_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {op : IBin} {t : ITy} {d : Reg (.bits t.width)}
    {a b : Operand (.bits t.width)} {x y z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .ibin op t d a b)
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y)
    (hev : Fn2.eval (.ibin op t) x y = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width) d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.ibin op t) (r.opnd a) (r.opnd b) = .const z := by
    rw [ha, hb]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_ibin_int_val (defTotalInt_false envV) hr hbase
    (isTotalInt_opnd_const ha) (isTotalInt_opnd_const hb) (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_shr_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg (.bits t.width)}
    {a : Operand (.bits t.width)} {n : Operand B32} {x k z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .shr t d a n)
    (ha : r.opnd a = .const x) (hn : r.opnd n = .const k)
    (hev : Fn2.eval (.shr t) x k = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width) d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.shr t) (r.opnd a) (r.opnd n) = .const z := by
    rw [ha, hn]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_shr_int_val (defTotalInt_false envV) hr hbase
    (isTotalInt_opnd_const ha) (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_shl_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg (.bits t.width)}
    {a : Operand (.bits t.width)} {n : Operand B32} {x k z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .shl t d a n)
    (ha : r.opnd a = .const x) (hn : r.opnd n = .const k)
    (hev : Fn2.eval (.shl t) x k = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width) d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.shl t) (r.opnd a) (r.opnd n) = .const z := by
    rw [ha, hn]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_shl_int_val (defTotalInt_false envV) hr hbase
    (isTotalInt_opnd_const ha) (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_mulWide_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg (.bits t.width.dbl)}
    {a b : Operand (.bits t.width)} {x y z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .mulWide t d a b)
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y)
    (hev : Fn2.eval (.mulWide t) x y = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width.dbl) d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.mulWide t) (r.opnd a) (r.opnd b) = .const z := by
    rw [ha, hb]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_mulWide_int_val (defTotalInt_false envV).toDefIntSound hr hbase
    (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_madWide_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg (.bits t.width.dbl)}
    {a b : Operand (.bits t.width)} {c : Operand (.bits t.width.dbl)} {x y w z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .madWide t d a b c)
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y) (hc : r.opnd c = .const w)
    (hev : Fn3.eval (.madWide t) x y w = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width.dbl) d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk3 (.madWide t) (r.opnd a) (r.opnd b) (r.opnd c) = .const z := by
    rw [ha, hb, hc]; simp [SymTerm.mk3, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_madWide_int_val (defTotalInt_false envV).toDefIntSound hr hbase
    (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_setp_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {cmp : Cmp} {t : ITy} {d : Reg .pred}
    {a b : Operand (.bits t.width)} {x y z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .setp cmp t d a b)
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y)
    (hev : Fn2.eval (.setp cmp t) x y = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set .pred d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.setp cmp t) (r.opnd a) (r.opnd b) = .const z := by
    rw [ha, hb]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_setp_int_val (defTotalInt_false envV).toDefIntSound hr hbase
    (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_pbin_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {op : PBin} {d : Reg .pred}
    {a b : Operand .pred} {x y z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .pbin op d a b)
    (ha : r.opnd a = .const x) (hb : r.opnd b = .const y)
    (hev : Fn2.eval (.pbin op) x y = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set .pred d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk2 (.pbin op) (r.opnd a) (r.opnd b) = .const z := by
    rw [ha, hb]; simp [SymTerm.mk2, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_pbin_int_val (defTotalInt_false envV).toDefIntSound hr hbase
    (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

theorem symStmt_pnot_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {d : Reg .pred}
    {a : Operand .pred} {x z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .pnot d a)
    (ha : r.opnd a = .const x)
    (hev : Fn1.eval .pnot x = some z) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set .pred d.idx (.const z)) [] false := by
  have hmk : SymTerm.mk1 .pnot (r.opnd a) = .const z := by
    rw [ha]; simp [SymTerm.mk1, hev]
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_pnot_int_val (defTotalInt_false envV).toDefIntSound hr hbase
    (by rw [hmk]; rfl) hexec
  rwa [hmk] at hst

/-- Soundness of `selp` for ANY predicate integer `p`: evaluates only the selected branch. -/
theorem symStmt_selp_branch {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg (.bits t.width)}
    {a b : Operand (.bits t.width)} {c : Operand .pred} {p z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .selp t d a b c)
    (hw : t.width = .w32 ∨ t.width = .w64)
    (hc : r.opnd c = .const p)
    (hbranch : (p = 1 ∧ r.opnd a = .const z) ∨ (p ≠ 1 ∧ r.opnd b = .const z)) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set (.bits t.width) d.idx (.const z)) [] false := by
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_selp_simple_val hr hbase hexec
  have hev : (mkSelpSimple (r.opnd c) (r.opnd a) (r.opnd b)).evalVal envV M₀ = some (.int z) := by
    rw [hc]
    rcases hbranch with ⟨rfl, ha⟩ | ⟨hne, hb⟩
    · simp [mkSelpSimple, ha, SymTerm.evalVal]
    · by_cases h0 : p = 0
      · subst h0; simp [mkSelpSimple, hb, SymTerm.evalVal]
      · have hmk : mkSelpSimple (.const p) (r.opnd a) (r.opnd b) =
            if r.opnd a == r.opnd b then r.opnd a else .app3 .selp (.const p) (r.opnd a) (r.opnd b) := by
          unfold mkSelpSimple; split
          · rename_i heq; cases heq; contradiction
          · rename_i heq; cases heq; contradiction
          · rfl
        rw [hmk]
        split_ifs with heq
        · rw [beq_iff_eq.mp heq, hb]; rfl
        · simp [SymTerm.evalVal, hne, hb]
  exact symRegs_set_describesVal_of_const hw hev hst

theorem symStmt_mov_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {τ : Ty} {d : Reg τ} {s : Operand τ} {x : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .mov τ d s)
    (hs : r.opnd s = .const x) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set τ d.idx (.const x)) [] false := by
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase _ hexec => ?_
  rw [hgi] at hexec
  have hst := step_mov_val (site := 0) hr hbase hexec
  simpa [SymRegs.step, hs] using hst

theorem symStmt_noEffect {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {msg : String}
    (hgd : gi.guard = none) (hgi : gi.instr = .noEffect msg) :
    SymStmt L tid envV M₀ R_env r (.instr gi) r [] false := by
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) rfl fun th th' sh sh' hr _ _ hexec => ?_
  rw [hgi] at hexec
  exact step_noEffect_val hr hexec

theorem symStmt_ld_global_w32_int {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {d : Reg B32} {a : Address B64} {addr z : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .ld .global t .w32 d a)
    (htw : t.width = .w32)
    (haddr : r.addr a = .const addr)
    (haddr0 : 0 ≤ addr)
    (hR : R_env addr.toNat .w32)
    (hld : M₀.load addr.toNat .w32 = some (.int z))
    (hz : 0 ≤ z ∧ z < 2 ^ Width.w32.bits) :
    SymStmt L tid envV M₀ R_env r (.instr gi) (r.set B32 d.idx (.const z)) [] false := by
  refine symStmt_unguarded_pure hgd
    (by rw [hgi]; intro _ h; cases h) (by rw [hgi]; intro h; cases h)
    (by rw [hgi]; rfl) (SymRegs.base_set _ _ _ _) fun th th' sh sh' hr hbase hreads hexec => ?_
  rw [hgi] at hexec
  have haddr_eq : ∀ (p : Nat), th.addrIn? .global a = some p → (r.addr a).evalVal envV M₀ = some (.int p) := by
    intro p hp
    have hval := addr_evalVal_eq_of_intOnly (defTotalInt_false envV).toDefIntSound hr hbase
      (by rw [haddr]; rfl) hp (by rw [haddr]; rfl)
    rw [haddr, SymTerm.evalVal, hval]
  have hst := step_ld_global_initCell_val hr
    (fun p hp u hu => by rw [haddr_eq p hp, Option.some.injEq] at hu; exact hu.symm)
    (fun p hp _ => by
      have ha_ev := haddr_eq p hp
      rw [haddr, SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha_ev
      have hp_eq : p = addr.toNat := by omega
      subst hp_eq
      rw [htw]
      exact hreads _ _ hR)
    (fun p hp _ v hv => by
      have ha_ev := haddr_eq p hp
      rw [haddr, SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha_ev
      have hp_eq : p = addr.toNat := by omega
      subst hp_eq
      rw [htw, hld, Option.some.injEq] at hv; subst hv; simpa [htw, Val.IntFits] using hz)
    hexec
  have hev : (globalInitCellTerm t .w32 (r.addr a)).evalVal envV M₀ = some (.int z) := by
    rw [haddr]
    simpa [globalInitCellTerm, htw, SymTerm.mk1, Fn1.eval, SymTerm.evalVal, Fn1.evalVal, Fn1.isData,
      Int.toNat_of_nonneg haddr0, haddr0] using hld
  exact symRegs_set_describesVal_of_const (Or.inl rfl) hev hst

theorem symStmt_st_global_w32_const {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    {r : SymRegs} {gi : GInstr} {t : ITy} {a : Address B64} {v : Operand B32} {addr val : ℤ}
    (hgd : gi.guard = none) (hgi : gi.instr = .st .global t .w32 a v)
    (htw : t.width = .w32)
    (haddr : r.addr a = .const addr) (hval : r.opnd v = .const val) :
    SymStmt L tid envV M₀ R_env r (.instr gi) r [⟨.const 1, .const addr, .w32, .const val⟩] false := by
  have h1 := SymStmt.instr_st (L := L) (tid := tid) (envV := envV) (M₀ := M₀) (R_env := R_env)
    (r := r) (gi := gi) hgi (Or.inl rfl) htw.symm
    (fun _ _ => ⟨true, by simp [gInstrGuardTerm, hgd, SymTerm.evalVal]⟩)
    (fun th p hr hbase hp => by
      have hval := addr_evalVal_eq_of_intOnly (defTotalInt_false envV).toDefIntSound hr hbase
        (by rw [haddr]; rfl) hp (by rw [haddr]; rfl)
      rw [haddr, SymTerm.evalVal, hval])
  simpa [gInstrGuardTerm, hgd, haddr, hval, htw] using h1

end CoreLemmas

/-! ## 2. Kernel-Reducible Register-Invariant Straight-Line Symbolic Executor (`pureExecBlock`) -/

/-- Symbolic variables used inside `pureExecBlock` (distinct from `.initReg`). -/
def vCuBase  : SymTerm := .var (.iterStart 0 1 0)
def vOutBase : SymTerm := .var (.iterStart 0 1 1)
def vB1      : SymTerm := .var (.iterStart 0 0 0)
def vTid     : SymTerm := .var (.iterStart 0 0 1)
def vHi      : SymTerm := .var (.iterStart 0 0 2)
def vLo      : SymTerm := .var (.iterStart 0 0 3)
def vRes     : SymTerm := .var (.iterStart 0 0 4)
def vCuVal   : SymTerm := .var (.memRead 0 0)

/-- Symbolic state for a straight-line PTX block with at most one global load and one global store. -/
structure BlockState where
  regs   : PureRegs
  ldAddr : Option SymTerm := none
  st     : Option (SymTerm × SymTerm) := none
  deriving Repr

/-- Pure kernel-reducible straight-line symbolic executor for integer/predicate/selp/mov/ld/st blocks.
Eliminates all register allocation choices, instruction ordering, and dead scratch values. -/
def pureExecBlock (st : BlockState) : Stmt → Option BlockState
  | .skip => some st
  | .seq s₁ s₂ => (pureExecBlock st s₁).bind (pureExecBlock · s₂)
  | .instr { guard := none, instr := ins, .. } =>
    match ins with
    | .ibin op t d a b =>
      if t.width == .w32 || t.width == .w64 then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.ibin op t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .shr t d a n =>
      if t.width == .w32 || t.width == .w64 then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.shr t) (st.regs.opnd a) (st.regs.opnd n)) }
      else none
    | .shl t d a n =>
      if t.width == .w32 || t.width == .w64 then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app2 (.shl t) (st.regs.opnd a) (st.regs.opnd n)) }
      else none
    | .mulWide t d a b =>
      if t.width == .w32 then
        some { st with regs := st.regs.set (.bits t.width.dbl) d.idx (.app2 (.mulWide t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .madWide t d a b c =>
      if t.width == .w32 then
        some { st with regs := st.regs.set (.bits t.width.dbl) d.idx (.app3 (.madWide t) (st.regs.opnd a) (st.regs.opnd b) (st.regs.opnd c)) }
      else none
    | .setp cmp t d a b =>
      if t.width == .w32 || t.width == .w64 then
        some { st with regs := st.regs.set .pred d.idx (.app2 (.setp cmp t) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .pbin op d a b =>
      some { st with regs := st.regs.set .pred d.idx (.app2 (.pbin op) (st.regs.opnd a) (st.regs.opnd b)) }
    | .pnot d a =>
      some { st with regs := st.regs.set .pred d.idx (.app1 .pnot (st.regs.opnd a)) }
    | .selp t d a b c =>
      if t.width == .w32 || t.width == .w64 then
        some { st with regs := st.regs.set (.bits t.width) d.idx (.app3 .selp (st.regs.opnd c) (st.regs.opnd a) (st.regs.opnd b)) }
      else none
    | .mov (.bits w) d s =>
      if w == .w32 || w == .w64 then
        some { st with regs := st.regs.set (.bits w) d.idx (st.regs.opnd s) }
      else none
    | .mov .pred d s =>
      some { st with regs := st.regs.set .pred d.idx (st.regs.opnd s) }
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

/-- Concretize a `PureRegs` by evaluating each entry with pure integer `SymTerm.eval env`.
Entries evaluating to `some z` become `.const z`; entries evaluating to `none` become `.var (.initReg _ _)`. -/
def evalPureRegs (env : Var → Option ℤ) (pr : PureRegs) : SymRegs :=
  { map := pr.entries.foldr (fun kv m =>
      match kv.2.eval env with
      | some z => m.insert kv.1 (.const z)
      | none => m.insert kv.1 (.var (.initReg kv.1.1 kv.1.2))) {}
    base := pr.base }

private theorem evalPureRegs_base (env : Var → Option ℤ) (pr : PureRegs) :
    (evalPureRegs env pr).base = pr.base := rfl

private theorem foldr_eval_getElem? (env : Var → Option ℤ)
    (l : List (RegKey × SymTerm)) (k : RegKey) :
    (l.foldr (fun kv (m : Std.HashMap RegKey SymTerm) =>
      match kv.2.eval env with
      | some z => m.insert kv.1 (.const z)
      | none => m.insert kv.1 (.var (.initReg kv.1.1 kv.1.2))) {})[k]? =
    (l.lookup k).map fun t =>
      match t.eval env with
      | some z => .const z
      | none => .var (.initReg k.1 k.2) := by
  induction l with
  | nil => simp [List.lookup]
  | cons kv rest ih =>
    rcases kv with ⟨k0, v0⟩
    simp only [List.foldr_cons, List.lookup]
    by_cases h : k == k0
    · have hk : k = k0 := beq_iff_eq.mp h
      subst hk
      cases hv : v0.eval env
      · simp [Std.HashMap.getElem?_insert, hv]
      · simp [Std.HashMap.getElem?_insert, hv]
    · have h' : (k0 == k) = false := by
        rw [beq_eq_false_iff_ne]; intro heq; subst heq; simp at h
      cases hv : v0.eval env <;> simp [Std.HashMap.getElem?_insert, h, h', ih]

theorem evalPureRegs_get (env : Var → Option ℤ) (hinit : ∀ c i, env (.initReg c i) = none)
    (pr : PureRegs) (τ : Ty) (k : Nat) :
    (evalPureRegs env pr).get τ k =
      match (pr.get τ k).eval env with
      | some z => .const z
      | none => .var (.initReg (tyCode τ) k) := by
  simp only [SymRegs.get, evalPureRegs, Std.HashMap.getD_eq_getD_getElem?, foldr_eval_getElem?, PureRegs.get]
  cases hl : pr.entries.lookup (tyCode τ, k) with
  | none => simp [SymTerm.eval, hinit]
  | some t =>
    simp only [Option.map_some, Option.getD_some]

private theorem tyCode_inj_local {τ₁ τ₂ : Ty} (h : tyCode τ₁ = tyCode τ₂) : τ₁ = τ₂ := by
  cases τ₁ with
  | pred => cases τ₂ with | pred => rfl | bits w => cases w <;> simp [tyCode] at h
  | bits w₁ =>
    cases τ₂ with
    | pred => cases w₁ <;> simp [tyCode] at h
    | bits w₂ => cases w₁ <;> cases w₂ <;> simp [tyCode] at h ⊢

theorem evalPureRegs_set_get (env : Var → Option ℤ) (hinit : ∀ c i, env (.initReg c i) = none)
    (pr : PureRegs) (τ : Ty) (i : Nat) (v : SymTerm) (τ' : Ty) (j : Nat) :
    (evalPureRegs env (pr.set τ i v)).get τ' j =
      ((evalPureRegs env pr).set τ i
        (match v.eval env with | some z => .const z | none => .var (.initReg (tyCode τ) i))).get τ' j := by
  rw [evalPureRegs_get env hinit, SymRegs.get_set, evalPureRegs_get env hinit]
  simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
  by_cases h : (tyCode τ', j) = (tyCode τ, i)
  · have hbeq : ((tyCode τ', j) == (tyCode τ, i)) = true := beq_iff_eq.mpr h
    have h1 := Prod.mk.inj h
    have hτ : τ' = τ := tyCode_inj_local h1.1
    have hj : j = i := h1.2
    subst hτ; subst hj
    simp
  · have hbeq : ((tyCode τ', j) == (tyCode τ, i)) = false := beq_eq_false_iff_ne.mpr h
    simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
    split_ifs with heq
    · obtain ⟨rfl, rfl⟩ := heq; exact absurd rfl h
    · rfl

theorem evalPureRegs_opnd_eq_const (env : Var → Option ℤ) (hinit : ∀ c i, env (.initReg c i) = none)
    (pr : PureRegs) (hb : ∃ b, pr.base = .const b) {τ : Ty} (a : Operand τ) {z : ℤ}
    (hev : (pr.opnd a).eval env = some z) :
    (evalPureRegs env pr).opnd a = .const z := by
  cases a with
  | reg x =>
    simp only [SymRegs.opnd, evalPureRegs_get env hinit]
    simp only [PureRegs.opnd] at hev
    rw [hev]
  | imm v =>
    cases τ with
    | pred =>
      simp only [PureRegs.opnd, SymTerm.eval, Option.some.injEq] at hev
      simp [SymRegs.opnd, hev]
    | bits w =>
      simp only [PureRegs.opnd, SymTerm.eval, Option.some.injEq] at hev
      simp [SymRegs.opnd, hev]
  | shared off =>
    cases τ with
    | pred => simp [PureRegs.opnd, SymTerm.eval] at hev
    | bits w =>
      obtain ⟨b, hbase⟩ := hb
      simp only [PureRegs.opnd, PureRegs.sharedAddr, hbase, SymTerm.eval, Option.some.injEq] at hev
      simp [SymRegs.opnd, SymRegs.sharedAddr, evalPureRegs_base, hbase, hev]

theorem evalPureRegs_addr_reg_imm (env : Var → Option ℤ) (hinit : ∀ c i, env (.initReg c i) = none)
    (pr : PureRegs) {a : Address B64} (ha : (a matches .reg _ _) ∨ (a matches .imm _)) {z : ℤ}
    (hev : (pr.addr a).eval env = some z) :
    (evalPureRegs env pr).addr a = .const z := by
  cases a with
  | reg x off =>
    simp only [PureRegs.addr, pureMk2_eq] at hev
    simp only [SymRegs.addr]
    by_cases h0 : off = 0
    · subst h0
      simp only [beq_self_eq_true, ↓reduceIte] at hev ⊢
      rw [evalPureRegs_get env hinit, hev]
    · have hbf : (off == 0) = false := beq_false_of_ne h0
      simp only [hbf, Bool.false_eq_true, ↓reduceIte] at hev ⊢
      rw [evalPureRegs_get env hinit]
      -- Analyze `SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) (pr.get B64 x.idx) (.const off)` for `off ≠ 0`
      have hmk_eval : ∀ (t : SymTerm),
          (SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) t (.const off)).eval env = some z →
          ∃ b, t.eval env = some b ∧ Fn2.eval (.ibin .add ⟨.b, .w64⟩) b off = some z := by
        intro t ht
        cases t with
        | const b =>
          simp only [SymTerm.mk2, Fn2.isData, Bool.false_eq_true, ↓reduceIte] at ht
          cases hfn : Fn2.eval (.ibin .add ⟨.b, .w64⟩) b off with
          | none => rw [hfn] at ht; simp [SymTerm.eval] at ht
          | some r =>
            rw [hfn] at ht
            simp only [SymTerm.eval, Option.some.injEq] at ht; subst ht
            exact ⟨b, rfl, hfn⟩
        | unknown => simp [SymTerm.mk2, SymTerm.eval, h0] at ht
        | var v =>
          have hmk_app : SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) (.var v) (.const off) =
              .app2 (.ibin .add ⟨.b, .w64⟩) (.var v) (.const off) := by
            simp [SymTerm.mk2, h0]
          rw [hmk_app] at ht
          conv at ht => lhs; unfold SymTerm.eval
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ht
          obtain ⟨b, hb, c, hc, hfn⟩ := ht
          simp only [SymTerm.eval, Option.some.injEq] at hc; subst hc
          exact ⟨b, hb, hfn⟩
        | app1 f u =>
          have hmk_app : SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) (.app1 f u) (.const off) =
              .app2 (.ibin .add ⟨.b, .w64⟩) (.app1 f u) (.const off) := by
            simp [SymTerm.mk2, h0]
          rw [hmk_app] at ht
          conv at ht => lhs; unfold SymTerm.eval
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ht
          obtain ⟨b, hb, c, hc, hfn⟩ := ht
          simp only [SymTerm.eval, Option.some.injEq] at hc; subst hc
          exact ⟨b, hb, hfn⟩
        | app2 f u₁ u₂ =>
          have hmk_app : SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) (.app2 f u₁ u₂) (.const off) =
              .app2 (.ibin .add ⟨.b, .w64⟩) (.app2 f u₁ u₂) (.const off) := by
            simp [SymTerm.mk2, h0]
          rw [hmk_app] at ht
          conv at ht => lhs; unfold SymTerm.eval
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ht
          obtain ⟨b, hb, c, hc, hfn⟩ := ht
          simp only [SymTerm.eval, Option.some.injEq] at hc; subst hc
          exact ⟨b, hb, hfn⟩
        | app3 f u₁ u₂ u₃ =>
          have hmk_app : SymTerm.mk2 (.ibin .add ⟨.b, .w64⟩) (.app3 f u₁ u₂ u₃) (.const off) =
              .app2 (.ibin .add ⟨.b, .w64⟩) (.app3 f u₁ u₂ u₃) (.const off) := by
            simp [SymTerm.mk2, h0]
          rw [hmk_app] at ht
          conv at ht => lhs; unfold SymTerm.eval
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at ht
          obtain ⟨b, hb, c, hc, hfn⟩ := ht
          simp only [SymTerm.eval, Option.some.injEq] at hc; subst hc
          exact ⟨b, hb, hfn⟩
      obtain ⟨b, hb, hfn⟩ := hmk_eval (pr.get B64 x.idx) hev
      rw [hb]
      simp [SymTerm.mk2, hfn, h0]
  | imm addr =>
    simp only [PureRegs.addr, SymTerm.eval, Option.some.injEq] at hev
    simp [SymRegs.addr, hev]
  | wide _ _ => simp at ha
  | shared _ => simp at ha

/-- Monotonicity of `pureExecBlock` on `base`, `ldAddr`, and `st`. -/
theorem pureExecBlock_base {st₀ st₁ : BlockState} {s : Stmt}
    (h : pureExecBlock st₀ s = some st₁) : st₁.regs.base = st₀.regs.base := by
  induction s generalizing st₀ st₁ with
  | skip => simp [pureExecBlock] at h; cases h; rfl
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlock, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    rw [ih₂ h2, ih₁ h1]
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlock] at h
    | none =>
      unfold pureExecBlock at h
      split at h
      all_goals (try split_ifs at h)
      all_goals (try split at h)
      all_goals (try cases h)
      all_goals rfl
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlock] at h

theorem pureExecBlock_ld_mono {st₀ st₁ : BlockState} {s : Stmt} {a : SymTerm}
    (h : pureExecBlock st₀ s = some st₁) (hld : st₀.ldAddr = some a) : st₁.ldAddr = some a := by
  induction s generalizing st₀ st₁ with
  | skip => simp [pureExecBlock] at h; cases h; exact hld
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlock, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    exact ih₂ h2 (ih₁ h1 hld)
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlock] at h
    | none =>
      unfold pureExecBlock at h
      split at h
      all_goals (try simp only [hld, Option.isNone_some, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at h)
      all_goals (try split_ifs at h)
      all_goals (try split at h)
      all_goals (try cases h)
      all_goals first | rfl | exact hld
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlock] at h

theorem pureExecBlock_st_mono {st₀ st₁ : BlockState} {s : Stmt} {p : SymTerm × SymTerm}
    (h : pureExecBlock st₀ s = some st₁) (hst : st₀.st = some p) : st₁.st = some p := by
  induction s generalizing st₀ st₁ with
  | skip => simp [pureExecBlock] at h; cases h; exact hst
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlock, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    exact ih₂ h2 (ih₁ h1 hst)
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlock] at h
    | none =>
      unfold pureExecBlock at h
      split at h
      all_goals (try simp only [hst, Option.isNone_some, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at h)
      all_goals (try split_ifs at h)
      all_goals (try cases h)
      all_goals first | rfl | exact hst
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlock] at h

/-- Writes emitted by a block transition from `st₀` to `st₁` under integer valuation `env`. -/
def blockWrites (env : Var → Option ℤ) (st₀ st₁ : BlockState) : List SymGlobalWrite :=
  match st₀.st, st₁.st with
  | none, some (addrT, valT) =>
    match addrT.eval env, valT.eval env with
    | some a, some v => [⟨.const 1, .const a, .w32, .const v⟩]
    | _, _ => []
  | _, _ => []

section BlockSound

variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

private theorem blockWrites_regs (env : Var → Option ℤ) (st₀ : BlockState) (r : PureRegs) :
    blockWrites env st₀ { st₀ with regs := r } = [] := by
  unfold blockWrites; cases st₀.st <;> rfl

private theorem blockWrites_ld (env : Var → Option ℤ) (st₀ : BlockState) (r : PureRegs) (a : Option SymTerm) :
    blockWrites env st₀ { st₀ with regs := r, ldAddr := a } = [] := by
  unfold blockWrites; cases st₀.st <;> rfl

private theorem symStmt_weaken_evalPureRegs_set
    {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {R_env : Nat → Width → Prop}
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {pr : PureRegs} {s : Stmt} {τ : Ty} {d : Nat} {v : SymTerm}
    (h : SymStmt L tid envV M₀ R_env (evalPureRegs env pr) s
      ((evalPureRegs env pr).set τ d
        (match v.eval env with | some z => .const z | none => .var (.initReg (tyCode τ) d)))
      [] false) :
    SymStmt L tid envV M₀ R_env (evalPureRegs env pr) s
      (evalPureRegs env (pr.set τ d v)) [] false :=
  .weaken (by simp [evalPureRegs_base, PureRegs.set, SymRegs.base_set])
    (fun rf hrf => PureRegs.describesVal_congr
      (fun τ' j => (evalPureRegs_set_get env hinit pr τ d v τ' j).symm) hrf) h

/-- **Soundness of `pureExecBlock`**: ANY straight-line PTX block accepted by `pureExecBlock`
compiles directly to a `SymStmt` over `evalPureRegs env`, regardless of register allocation,
instruction order, or dead scratch instructions! -/
theorem pureExecBlock_sound {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop}
    (hinitV : ∀ c i, envV (.initReg c i) = none)
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {st₀ st₁ : BlockState} {s : Stmt}
    (h : pureExecBlock st₀ s = some st₁)
    (hb : ∃ b, st₀.regs.base = .const b)
    (hld_ok : ∀ addrT, st₀.ldAddr = none → st₁.ldAddr = some addrT →
      ∃ ldA cuV, addrT.eval env = some ldA ∧ 0 ≤ ldA ∧ R_env ldA.toNat .w32 ∧
        M₀.load ldA.toNat .w32 = some (.int cuV) ∧ 0 ≤ cuV ∧ cuV < 2 ^ Width.w32.bits ∧
        env (.memRead 0 0) = some cuV)
    (hst_ok : ∀ addrT valT, st₀.st = none → st₁.st = some (addrT, valT) →
      (addrT.eval env).isSome ∧ (valT.eval env).isSome) :
    SymStmt L tid envV M₀ R_env
      (evalPureRegs env st₀.regs) s (evalPureRegs env st₁.regs)
      (blockWrites env st₀ st₁) false := by
  induction s generalizing st₀ st₁ with
  | skip =>
    simp only [pureExecBlock, Option.some.injEq] at h; subst h
    have hbw : blockWrites env st₀ st₀ = [] := by
      unfold blockWrites; cases st₀.st <;> rfl
    rw [hbw]; exact .skip _
  | seq s₁ s₂ ih₁ ih₂ =>
    simp only [pureExecBlock, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    have hb_m : ∃ b, sm.regs.base = .const b := by rw [pureExecBlock_base h1]; exact hb
    have hld1 : ∀ addrT, st₀.ldAddr = none → sm.ldAddr = some addrT → _ := fun addrT h0 hm =>
      hld_ok addrT h0 (pureExecBlock_ld_mono h2 hm)
    have hld2 : ∀ addrT, sm.ldAddr = none → st₁.ldAddr = some addrT → _ := fun addrT hm h1' => by
      have h0 : st₀.ldAddr = none := by
        cases h0' : st₀.ldAddr with
        | none => rfl
        | some a => rw [pureExecBlock_ld_mono h1 h0'] at hm; cases hm
      exact hld_ok addrT h0 h1'
    have hst1 : ∀ addrT valT, st₀.st = none → sm.st = some (addrT, valT) → _ := fun addrT valT h0 hm =>
      hst_ok addrT valT h0 (pureExecBlock_st_mono h2 hm)
    have hst2 : ∀ addrT valT, sm.st = none → st₁.st = some (addrT, valT) → _ := fun addrT valT hm h1' => by
      have h0 : st₀.st = none := by
        cases h0' : st₀.st with
        | none => rfl
        | some p => rw [pureExecBlock_st_mono h1 h0'] at hm; cases hm
      exact hst_ok addrT valT h0 h1'
    have hs1 := ih₁ h1 hb hld1 hst1
    have hs2 := ih₂ h2 hb_m hld2 hst2
    have hbw : blockWrites env st₀ sm ++ blockWrites env sm st₁ = blockWrites env st₀ st₁ := by
      unfold blockWrites
      cases hst0 : st₀.st with
      | some p =>
        rw [pureExecBlock_st_mono h1 hst0, pureExecBlock_st_mono h2 (pureExecBlock_st_mono h1 hst0)]
        rfl
      | none =>
        cases hstm : sm.st with
        | some p =>
          rw [pureExecBlock_st_mono h2 hstm]
          simp
        | none =>
          simp
    rw [← hbw]
    exact .seq (fun hc => by cases hc) hs1 hs2
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlock] at h
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlock] at h
    | none =>
      cases ins with
      | ibin op t d a b =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.ibin op t) (st₀.regs.opnd a) (st₀.regs.opnd b)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, y, hy, hfn⟩ := hv
          exact symStmt_ibin_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hy) hfn
      | shr t d a n =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.shr t) (st₀.regs.opnd a) (st₀.regs.opnd n)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, k, hk, hfn⟩ := hv
          exact symStmt_shr_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb n hk) hfn
      | shl t d a n =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.shl t) (st₀.regs.opnd a) (st₀.regs.opnd n)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, k, hk, hfn⟩ := hv
          exact symStmt_shl_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb n hk) hfn
      | mulWide t d a b =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.mulWide t) (st₀.regs.opnd a) (st₀.regs.opnd b)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, y, hy, hfn⟩ := hv
          exact symStmt_mulWide_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hy) hfn
      | madWide t d a b c =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app3 (.madWide t) (st₀.regs.opnd a) (st₀.regs.opnd b) (st₀.regs.opnd c)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, y, hy, w, hw', hfn⟩ := hv
          exact symStmt_madWide_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hy)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb c hw') hfn
      | setp cmp t d a b =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.setp cmp t) (st₀.regs.opnd a) (st₀.regs.opnd b)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, y, hy, hfn⟩ := hv
          exact symStmt_setp_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hy) hfn
      | pbin op d a b =>
        simp only [pureExecBlock, Option.some.injEq] at h
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app2 (.pbin op) (st₀.regs.opnd a) (st₀.regs.opnd b)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, y, hy, hfn⟩ := hv
          exact symStmt_pbin_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx)
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hy) hfn
      | pnot d a =>
        simp only [pureExecBlock, Option.some.injEq] at h
        cases h
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app1 .pnot (st₀.regs.opnd a)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨x, hx, hfn⟩ := hv
          exact symStmt_pnot_const rfl rfl
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hx) hfn
      | selp t d a b c =>
        simp only [pureExecBlock] at h
        split_ifs at h with hw
        cases h
        have hw' : t.width = .w32 ∨ t.width = .w64 := by
          simpa [Bool.or_eq_true, beq_iff_eq] using hw
        rw [blockWrites_regs]
        refine symStmt_weaken_evalPureRegs_set hinit ?_
        cases hv : (SymTerm.app3 .selp (st₀.regs.opnd c) (st₀.regs.opnd a) (st₀.regs.opnd b)).eval env with
        | none =>
          exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
        | some z =>
          simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at hv
          obtain ⟨p, hp, hbr⟩ := hv
          have hbr' : (p = 1 ∧ (evalPureRegs env st₀.regs).opnd a = .const z) ∨
                      (p ≠ 1 ∧ (evalPureRegs env st₀.regs).opnd b = .const z) := by
            by_cases hp1 : p = 1
            · simp only [hp1, ↓reduceIte] at hbr
              exact Or.inl ⟨hp1, evalPureRegs_opnd_eq_const env hinit st₀.regs hb a hbr⟩
            · simp only [hp1, ↓reduceIte] at hbr
              exact Or.inr ⟨hp1, evalPureRegs_opnd_eq_const env hinit st₀.regs hb b hbr⟩
          exact symStmt_selp_branch rfl rfl hw'
            (evalPureRegs_opnd_eq_const env hinit st₀.regs hb c hp) hbr'
      | mov τ d s =>
        cases τ with
        | pred =>
          simp only [pureExecBlock, Option.some.injEq] at h
          cases h
          rw [blockWrites_regs]
          refine symStmt_weaken_evalPureRegs_set hinit ?_
          cases hv : (st₀.regs.opnd s).eval env with
          | none =>
            exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
          | some z =>
            exact symStmt_mov_const rfl rfl (evalPureRegs_opnd_eq_const env hinit st₀.regs hb s hv)
        | bits w =>
          simp only [pureExecBlock] at h
          split_ifs at h with hw
          cases h
          rw [blockWrites_regs]
          refine symStmt_weaken_evalPureRegs_set hinit ?_
          cases hv : (st₀.regs.opnd s).eval env with
          | none =>
            exact symStmt_drop_dest hinitV rfl (fun _ hc => by cases hc) (fun hc => by cases hc) rfl rfl
          | some z =>
            exact symStmt_mov_const rfl rfl (evalPureRegs_opnd_eq_const env hinit st₀.regs hb s hv)
      | ld sp t w d a =>
        cases sp with
        | global =>
          cases w with
          | w32 =>
            simp only [pureExecBlock] at h
            split_ifs at h with hcond
            simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hcond
            obtain ⟨⟨htw, hld0⟩, hst0⟩ := hcond
            cases a with
            | reg x off =>
              simp only [Option.some.injEq] at h; cases h
              rw [blockWrites_ld]
              obtain ⟨ldA, cuV, haddrEv, hld0', hR, hMld, hcu0, hcuHi, hmem⟩ :=
                hld_ok (st₀.regs.addr (.reg x off)) hld0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inl rfl) haddrEv
              refine symStmt_weaken_evalPureRegs_set hinit ?_
              have hvcu : vCuVal.eval env = some cuV := by simpa [vCuVal, SymTerm.eval] using hmem
              rw [hvcu]
              exact symStmt_ld_global_w32_int rfl rfl htw haddrC hld0' hR hMld ⟨hcu0, hcuHi⟩
            | imm addr =>
              simp only [Option.some.injEq] at h; cases h
              rw [blockWrites_ld]
              obtain ⟨ldA, cuV, haddrEv, hld0', hR, hMld, hcu0, hcuHi, hmem⟩ :=
                hld_ok (st₀.regs.addr (.imm addr)) hld0 rfl
              have haddrC := evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inr rfl) haddrEv
              refine symStmt_weaken_evalPureRegs_set hinit ?_
              have hvcu : vCuVal.eval env = some cuV := by simpa [vCuVal, SymTerm.eval] using hmem
              rw [hvcu]
              exact symStmt_ld_global_w32_int rfl rfl htw haddrC hld0' hR hMld ⟨hcu0, hcuHi⟩
            | wide _ _ | shared _ => simp at h
          | _ => simp [pureExecBlock] at h
        | _ => simp [pureExecBlock] at h
      | st sp t w a v =>
        cases sp with
        | global =>
          cases w with
          | w32 =>
            simp only [pureExecBlock] at h
            split_ifs at h with hcond
            simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hcond
            obtain ⟨htw, hst0⟩ := hcond
            cases a with
            | reg x off =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨haS, hvS⟩ := hst_ok (st₀.regs.addr (.reg x off)) (st₀.regs.opnd v) hst0 rfl
              obtain ⟨stA, haddrEv⟩ := Option.isSome_iff_exists.mp haS
              obtain ⟨stV, hvalEv⟩ := Option.isSome_iff_exists.mp hvS
              have hbw : blockWrites env st₀ { st₀ with st := some (st₀.regs.addr (.reg x off), st₀.regs.opnd v) } =
                  [⟨.const 1, .const stA, .w32, .const stV⟩] := by
                simp [blockWrites, hst0, haddrEv, hvalEv]
              rw [hbw]
              exact symStmt_st_global_w32_const rfl rfl htw
                (evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inl rfl) haddrEv)
                (evalPureRegs_opnd_eq_const env hinit st₀.regs hb v hvalEv)
            | imm addr =>
              simp only [Option.some.injEq] at h; cases h
              obtain ⟨haS, hvS⟩ := hst_ok (st₀.regs.addr (τ := B64) (.imm addr)) (st₀.regs.opnd v) hst0 rfl
              obtain ⟨stA, haddrEv⟩ := Option.isSome_iff_exists.mp haS
              obtain ⟨stV, hvalEv⟩ := Option.isSome_iff_exists.mp hvS
              have hbw : blockWrites env st₀ { st₀ with st := some (st₀.regs.addr (τ := B64) (.imm addr), st₀.regs.opnd v) } =
                  [⟨.const 1, .const stA, .w32, .const stV⟩] := by
                simp [blockWrites, hst0, haddrEv, hvalEv]
              rw [hbw]
              exact symStmt_st_global_w32_const rfl rfl htw
                (evalPureRegs_addr_reg_imm env hinit st₀.regs (Or.inr rfl) haddrEv)
                (evalPureRegs_opnd_eq_const env hinit st₀.regs hb v hvalEv)
            | wide _ _ | shared _ => simp at h
          | _ => simp [pureExecBlock] at h
        | _ => simp [pureExecBlock] at h
      | noEffect msg =>
        simp only [pureExecBlock, Option.some.injEq] at h; cases h
        have hbw : blockWrites env st₀ st₀ = [] := by
          unfold blockWrites; cases st₀.st <;> rfl
        rw [hbw]
        exact symStmt_noEffect rfl rfl
      | _ => simp [pureExecBlock] at h

end BlockSound

/-! ## 3. Semantic Recognizers & Automatic Register Inference (`by rfl`) -/

/-- Pure equality on `Guard`. -/
def guardEq (a b : Guard) : Bool :=
  a.pred.idx == b.pred.idx && a.neg == b.neg

theorem guardEq_iff (a b : Guard) : guardEq a b = true ↔ a = b := by
  rcases a with ⟨⟨ia⟩, na⟩; rcases b with ⟨⟨ib⟩, nb⟩
  simp [guardEq]

/-- Automatically inferred register assignment for FA4 `CuBlocksToBatchKernel`. -/
structure Fa4Regs where
  rCuShape : Nat
  rdCu     : Nat
  rdOut    : Nat
  rTid     : Nat
  rHi      : Nat
  rLo      : Nat
  gOob     : Guard
  gEmpty   : Guard
  gLoop    : Guard

/-- Expected linear thread index `(ctaid.x << 7) | tid.x` (canonical form). -/
def fa4TidxTerm : SymTerm :=
  SymTerm.app2 (.ibin .or ⟨.b, .w32⟩)
    (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const 7))
    (.var .tid)

/-- Commutative & idiom-invariant recognizer for `ctaid.x * 128 + tid.x`. -/
def isFa4TidxTerm : SymTerm → Bool
  | .app2 (.ibin .or ⟨.b, .w32⟩) a b
  | .app2 (.ibin .add ⟨.s, .w32⟩) a b
  | .app2 (.ibin .add ⟨.u, .w32⟩) a b =>
    let shl := SymTerm.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const 7)
    (symTermEq a shl && symTermEq b (.var .tid)) ||
    (symTermEq b shl && symTermEq a (.var .tid))
  | .app3 (.madLo ⟨.s, .w32⟩) a b c
  | .app3 (.madLo ⟨.u, .w32⟩) a b c =>
    symTermEq c (.var .tid) &&
    ((symTermEq a (.var (.sreg .ctaidX)) && symTermEq b (.const 128)) ||
     (symTermEq b (.var (.sreg .ctaidX)) && symTermEq a (.const 128)))
  | _ => false

/-- Check `a + b` or `b + a` at integer type `t`. -/
def isAddComm (t : ITy) (a b : SymTerm) : SymTerm → Bool
  | .app2 (.ibin .add t') x y =>
    t' == t && ((symTermEq x a && symTermEq y b) || (symTermEq x b && symTermEq y a))
  | _ => false

/-- Check `a + b` or `b + a` at any 64-bit integer type (`.s`/`.u`/`.b`). -/
def isAdd64Comm (a b : SymTerm) : SymTerm → Bool
  | .app2 (.ibin .add t') x y =>
    t'.width == .w64 && ((symTermEq x a && symTermEq y b) || (symTermEq x b && symTermEq y a))
  | _ => false

/-- Check `s32` out-of-bounds guard evaluating to `1` iff `N ≤ tidIdx`. -/
def isOobGuardTerm (nT tidT : SymTerm) : SymTerm → Bool
  | .app2 (.setp .le ⟨.s, .w32⟩) a b => symTermEq a nT && symTermEq b tidT
  | .app2 (.setp .ge ⟨.s, .w32⟩) a b => symTermEq a tidT && symTermEq b nT
  | .app1 .pnot (.app2 (.setp .lt ⟨.s, .w32⟩) a b) => symTermEq a tidT && symTermEq b nT
  | .app1 .pnot (.app2 (.setp .gt ⟨.s, .w32⟩) a b) => symTermEq a nT && symTermEq b tidT
  | _ => false

/-- Check empty-batch guard evaluating to `1` iff `B + 1 < 2` (i.e. `B = 0`). -/
def isEmptyGuardTerm (b1T : SymTerm) : SymTerm → Bool
  | .app2 (.setp .lt ⟨.s, .w32⟩) a (.const 2) => symTermEq a b1T
  | .app2 (.setp .gt ⟨.s, .w32⟩) (.const 2) a => symTermEq a b1T
  | .app2 (.setp .le ⟨.s, .w32⟩) a (.const 1) => symTermEq a b1T
  | .app2 (.setp .ge ⟨.s, .w32⟩) (.const 1) a => symTermEq a b1T
  | .app1 .pnot (.app2 (.setp .ge ⟨.s, .w32⟩) a (.const 2)) => symTermEq a b1T
  | .app1 .pnot (.app2 (.setp .le ⟨.s, .w32⟩) (.const 2) a) => symTermEq a b1T
  | .app1 .pnot (.app2 (.setp .gt ⟨.s, .w32⟩) a (.const 1)) => symTermEq a b1T
  | .app1 .pnot (.app2 (.setp .lt ⟨.s, .w32⟩) (.const 1) a) => symTermEq a b1T
  | _ => false

/-- Check `b1T - 1` (either `add.s32 b1 (-1)` or `sub.s32 b1 1`). -/
def isBMinusOneTerm (b1T : SymTerm) : SymTerm → Bool
  | .app2 (.ibin .add ⟨.s, .w32⟩) a b =>
    (symTermEq a b1T && symTermEq b (.const ((-1 : ℤ) % 2 ^ 32))) ||
    (symTermEq b b1T && symTermEq a (.const ((-1 : ℤ) % 2 ^ 32)))
  | .app2 (.ibin .sub ⟨.s, .w32⟩) a (.const 1) => symTermEq a b1T
  | _ => false

/-- Check `s < 0` predicate (`setp.lt.s32 s 0` or `setp.gt.s32 0 s`). -/
def isLtZeroTerm (s : SymTerm) : SymTerm → Bool
  | .app2 (.setp .lt ⟨.s, .w32⟩) a (.const 0) => symTermEq a s
  | .app2 (.setp .gt ⟨.s, .w32⟩) (.const 0) a => symTermEq a s
  | _ => false

/-- Check `s != (adj & -2)` predicate used in NVVM signed floor-div-2. -/
def isOddFixNeTerm (s adj : SymTerm) : SymTerm → Bool
  | .app2 (.setp .ne ⟨.b, .w32⟩) a b
  | .app2 (.setp .ne ⟨.s, .w32⟩) a b
  | .app2 (.setp .ne ⟨.u, .w32⟩) a b =>
    let m := (-2 : ℤ) % 2 ^ 32
    let isMask (x : SymTerm) : Bool :=
      match x with
      | .app2 (.ibin .and ⟨.b, .w32⟩) u v =>
        (symTermEq u adj && symTermEq v (.const m)) ||
        (symTermEq v adj && symTermEq u (.const m)) ||
        (symTermEq u s && symTermEq v (.const m)) ||
        (symTermEq v s && symTermEq u (.const m))
      | _ => false
    (symTermEq a s && isMask b) || (symTermEq b s && isMask a)
  | _ => false

/-- Check `lo + (hi - lo) / 2` in NVVM signed floor-div-2 form, `(hi + lo) >>> 1`,
or overflow-safe `lo + ((hi - lo) >>> 1)`. -/
def isMidpointTerm (hiT loT : SymTerm) : SymTerm → Bool
  -- Form A: NVVM signed floor-div-2 `quot + selp((s < 0) & (s != (adj & -2)), -1, 0)`
  | .app2 (.ibin .add ⟨.s, .w32⟩) x y =>
    let isNvvmPair (q c : SymTerm) : Bool :=
      match q, c with
      | .app2 (.shr ⟨.s, .w32⟩) adj (.const 1),
        .app3 .selp (.app2 (.pbin .and) p1 p2) (.const m1) (.const 0) =>
        m1 == (-1 : ℤ) % 2 ^ 32 &&
        match adj with
        | .app2 (.ibin .add ⟨.s, .w32⟩) u v =>
          let checkSumShr (s sh : SymTerm) : Bool :=
            isAddComm ⟨.s, .w32⟩ hiT loT s &&
            symTermEq sh (.app2 (.shr ⟨.u, .w32⟩) s (.const 31)) &&
            ((isLtZeroTerm s p1 && isOddFixNeTerm s adj p2) ||
             (isLtZeroTerm s p2 && isOddFixNeTerm s adj p1))
          checkSumShr u v || checkSumShr v u
        | _ => false
      | _, _ => false
    -- Form C: `lo + ((hi - lo) >>> 1)`
    let isLoPlusHalfDiff (l h : SymTerm) : Bool :=
      symTermEq l loT &&
      match h with
      | .app2 (.shr ⟨.s, .w32⟩) (.app2 (.ibin .sub ⟨.s, .w32⟩) a b) (.const 1)
      | .app2 (.shr ⟨.u, .w32⟩) (.app2 (.ibin .sub ⟨.s, .w32⟩) a b) (.const 1) =>
        symTermEq a hiT && symTermEq b loT
      | _ => false
    isNvvmPair x y || isNvvmPair y x || isLoPlusHalfDiff x y || isLoPlusHalfDiff y x
  -- Form B: Direct `(hi + lo) >>> 1`
  | .app2 (.shr ⟨.s, .w32⟩) s (.const 1)
  | .app2 (.shr ⟨.u, .w32⟩) s (.const 1) =>
    isAddComm ⟨.s, .w32⟩ hiT loT s || isAddComm ⟨.u, .w32⟩ hiT loT s
  | _ => false

/-- Check `mid + 1` (either `mid + 1` or `1 + mid`). -/
def isMidPlusOneTerm (hiT loT : SymTerm) : SymTerm → Bool
  | .app2 (.ibin .add ⟨.s, .w32⟩) a (.const 1) => isMidpointTerm hiT loT a
  | .app2 (.ibin .add ⟨.s, .w32⟩) (.const 1) a => isMidpointTerm hiT loT a
  | _ => false

/-- Check `mul.wide.{s,u}32 idx 4` (either operand order). -/
def isMul4Wide (idxCheck : SymTerm → Bool) : SymTerm → Bool
  | .app2 (.mulWide t) a b =>
    t.width == .w32 && (t.basic == .s || t.basic == .u) &&
    ((idxCheck a && symTermEq b (.const 4)) || (idxCheck b && symTermEq a (.const 4)))
  | _ => false

/-- Check `base + idx * 4` via `add.{s,u,b}64` or `mad.wide.{s,u}32`. -/
def isBasePlusMul4 (baseT : SymTerm) (idxCheck : SymTerm → Bool) : SymTerm → Bool
  | .app2 (.ibin .add t) a b =>
    t.width == .w64 &&
    ((symTermEq a baseT && isMul4Wide idxCheck b) ||
     (symTermEq b baseT && isMul4Wide idxCheck a))
  | .app3 (.madWide t) a b c =>
    t.width == .w32 && (t.basic == .s || t.basic == .u) && symTermEq c baseT &&
    ((idxCheck a && symTermEq b (.const 4)) || (idxCheck b && symTermEq a (.const 4)))
  | _ => false

/-- Check `cuBase + (mid + 1) * 4` (either `(cuBase + mid * 4) + 4` or `cuBase + (mid + 1) * 4`). -/
def isCuLoadAddrTerm (cuBaseT hiT loT : SymTerm) : SymTerm → Bool
  | t@(.app2 (.ibin .add t') a b) =>
    let isOff4 : Bool :=
      t'.width == .w64 &&
      ((isBasePlusMul4 cuBaseT (isMidpointTerm hiT loT) a && symTermEq b (.const 4)) ||
       (isBasePlusMul4 cuBaseT (isMidpointTerm hiT loT) b && symTermEq a (.const 4)))
    isOff4 || isBasePlusMul4 cuBaseT (isMidPlusOneTerm hiT loT) t
  | t => isBasePlusMul4 cuBaseT (isMidPlusOneTerm hiT loT) t

/-- Check predicate `cuVal > tidIdx` (or `tidIdx < cuVal`). -/
def isCuGtTidTerm (tidT cuValT : SymTerm) : SymTerm → Bool
  | .app2 (.setp .gt ⟨.s, .w32⟩) a b => symTermEq a cuValT && symTermEq b tidT
  | .app2 (.setp .lt ⟨.s, .w32⟩) a b => symTermEq a tidT && symTermEq b cuValT
  | _ => false

/-- Check predicate `cuVal ≤ tidIdx` (or `tidIdx ≥ cuVal`). -/
def isCuLeTidTerm (tidT cuValT : SymTerm) : SymTerm → Bool
  | .app2 (.setp .le ⟨.s, .w32⟩) a b => symTermEq a cuValT && symTermEq b tidT
  | .app2 (.setp .ge ⟨.s, .w32⟩) a b => symTermEq a tidT && symTermEq b cuValT
  | _ => false

/-- Check binary-search update `(hi', lo')` under either comparison polarity. -/
def isBinSearchUpdateTerm (hiT loT tidT cuValT hi'T lo'T : SymTerm) : Bool :=
  match hi'T, lo'T with
  | .app3 .selp c1 ht hf, .app3 .selp c2 lt lf =>
    symTermEq c1 c2 &&
    ((isCuGtTidTerm tidT cuValT c1 &&
      isMidpointTerm hiT loT ht && symTermEq hf hiT &&
      symTermEq lt loT && isMidPlusOneTerm hiT loT lf) ||
     (isCuLeTidTerm tidT cuValT c1 &&
      symTermEq ht hiT && isMidpointTerm hiT loT hf &&
      isMidPlusOneTerm hiT loT lt && symTermEq lf loT))
  | _, _ => false

/-- Check loop continuation guard evaluating to `1` iff `lo' < hi'`. -/
def isLoopCondTerm (hi'T lo'T : SymTerm) : SymTerm → Bool
  | .app2 (.setp .lt ⟨.s, .w32⟩) a b => symTermEq a lo'T && symTermEq b hi'T
  | .app2 (.setp .gt ⟨.s, .w32⟩) a b => symTermEq a hi'T && symTermEq b lo'T
  | .app1 .pnot (.app2 (.setp .ge ⟨.s, .w32⟩) a b) => symTermEq a lo'T && symTermEq b hi'T
  | .app1 .pnot (.app2 (.setp .le ⟨.s, .w32⟩) a b) => symTermEq a hi'T && symTermEq b lo'T
  | _ => false

/-- Check `sRet`: unguarded `ret`. -/
def isRetStmt : Stmt → Bool
  | .instr { guard := none, instr := .ret, .. } => true
  | _ => false

/-- Initial `PureRegs` seeded from a list of `(Ty, idx, SymTerm)` bindings (with `base = .const 0`). -/
def mkPureRegs (bs : List (Ty × Nat × SymTerm)) : PureRegs :=
  bs.foldl (fun pr (τ, k, t) => pr.set τ k t) initPureRegs0

/-- Find the first register index of class `τ` in `entries` matching predicate `p`. -/
def findReg (entries : List (RegKey × SymTerm)) (τ : Ty) (p : SymTerm → Bool) : Option Nat :=
  let code := tyCode τ
  entries.findSome? fun ((c, k), t) => if c == code && p t then some k else none

/-- Automatically infer all live register indices from `body : Stmt` (zero hardcoded register IDs). -/
def inferFa4Regs (ps : List ParamSpec) : Stmt → Option Fa4Regs
  | .seq sPrefix (.seq
      (.ite gOob .skip
        (.seq _ (.seq
          (.ite gEmpty .skip
            (.seq sLoopInit (.doWhile _ gLoop)))
          sEpilogue)))
      _) => do
    let res ← pureExecStmt ⟨128, 1, 1⟩ ps initPureRegs0 sPrefix
    let rCuShape ← findReg res.regs.entries B32 (symTermEq · (.var (.param 8 .w32)))
    let rdCu     ← findReg res.regs.entries B64 (symTermEq · (.var (.param 0 .w64)))
    let rdOut    ← findReg res.regs.entries B64 (symTermEq · (.var (.param 16 .w64)))
    let rTid     ← findReg res.regs.entries B32 isFa4TidxTerm
    let epiInit  := mkPureRegs [(B64, rdOut, vOutBase), (B32, rTid, vTid)]
    let epiOut   ← pureExecBlock { regs := epiInit } sEpilogue
    let (_, valT) ← epiOut.st
    let rLo ← match valT with
      | .var (.initReg c k) => if c == tyCode B32 then some k else none
      | _ => none
    let liInit   := mkPureRegs [(B32, rCuShape, vB1), (B64, rdCu, vCuBase),
                                (B64, rdOut, vOutBase), (B32, rTid, vTid), (B32, rLo, .const 0)]
    let liOut    ← pureExecBlock { regs := liInit } sLoopInit
    let rHi      ← findReg liOut.regs.entries B32 (isBMinusOneTerm vB1)
    pure { rCuShape, rdCu, rdOut, rTid, rHi, rLo, gOob, gEmpty, gLoop }
  | _ => none

/-- Register-parameterized kernel-reducible checker for FA4 `CuBlocksToBatchKernel`. -/
def checkFa4WithRegs (ps : List ParamSpec) (cfg : Fa4Regs) : Stmt → Bool
  | .seq sPrefix (.seq
      (.ite gOob .skip
        (.seq sInnerPre (.seq
          (.ite gEmpty .skip
            (.seq sLoopInit (.doWhile sLoopBody gLoop)))
          sEpilogue)))
      sRet) =>
    -- Structural guards & distinctness of live registers
    guardEq gOob cfg.gOob && guardEq gEmpty cfg.gEmpty && guardEq gLoop cfg.gLoop &&
    (cfg.rdCu != cfg.rdOut) &&
    (cfg.rHi != cfg.rLo) && (cfg.rHi != cfg.rTid) && (cfg.rLo != cfg.rTid) &&
    (cfg.rCuShape != cfg.rTid) && (cfg.rCuShape != cfg.rLo) &&
    isRetStmt sRet &&
    -- 1. Prefix check via `pureExecStmt`
    (match pureExecStmt ⟨128, 1, 1⟩ ps initPureRegs0 sPrefix with
     | some res =>
       res.writes.isEmpty && res.reads.isEmpty && res.stvBases.isEmpty && res.iteGuards.isEmpty &&
       !res.mayExit &&
       symTermEq (res.regs.get B32 cfg.rCuShape) (.var (.param 8 .w32)) &&
       symTermEq (res.regs.get B64 cfg.rdCu) (.var (.param 0 .w64)) &&
       symTermEq (res.regs.get B64 cfg.rdOut) (.var (.param 16 .w64)) &&
       isFa4TidxTerm (res.regs.get B32 cfg.rTid) &&
       isOobGuardTerm (.var (.param 24 .w32)) (res.regs.get B32 cfg.rTid) (res.regs.guard gOob)
     | none => false) &&
    -- 2. `sInnerPre` check via `pureExecBlock`
    (let ipInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                               (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid)]
     match pureExecBlock { regs := ipInit } sInnerPre with
     | some st =>
       st.ldAddr.isNone && st.st.isNone &&
       symTermEq (st.regs.get B32 cfg.rCuShape) vB1 &&
       symTermEq (st.regs.get B64 cfg.rdCu) vCuBase &&
       symTermEq (st.regs.get B64 cfg.rdOut) vOutBase &&
       symTermEq (st.regs.get B32 cfg.rTid) vTid &&
       symTermEq (st.regs.get B32 cfg.rLo) (.const 0) &&
       isEmptyGuardTerm vB1 (st.regs.guard gEmpty)
     | none => false) &&
    -- 3. `sLoopInit` check via `pureExecBlock`
    (let liInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                               (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, .const 0)]
     match pureExecBlock { regs := liInit } sLoopInit with
     | some st =>
       st.ldAddr.isNone && st.st.isNone &&
       symTermEq (st.regs.get B64 cfg.rdCu) vCuBase &&
       symTermEq (st.regs.get B64 cfg.rdOut) vOutBase &&
       symTermEq (st.regs.get B32 cfg.rTid) vTid &&
       isBMinusOneTerm vB1 (st.regs.get B32 cfg.rHi) &&
       symTermEq (st.regs.get B32 cfg.rLo) (.const 0)
     | none => false) &&
    -- 4. `sLoopBody` check via `pureExecBlock` (completely register- & scheduling-invariant!)
    (let lbInit := mkPureRegs [(B64, cfg.rdCu, vCuBase), (B64, cfg.rdOut, vOutBase),
                               (B32, cfg.rTid, vTid), (B32, cfg.rHi, vHi), (B32, cfg.rLo, vLo)]
     match pureExecBlock { regs := lbInit } sLoopBody with
     | some st =>
       st.st.isNone &&
       (match st.ldAddr with
        | some addrT => isCuLoadAddrTerm vCuBase vHi vLo addrT
        | none => false) &&
       symTermEq (st.regs.get B64 cfg.rdCu) vCuBase &&
       symTermEq (st.regs.get B64 cfg.rdOut) vOutBase &&
       symTermEq (st.regs.get B32 cfg.rTid) vTid &&
       isBinSearchUpdateTerm vHi vLo vTid vCuVal
         (st.regs.get B32 cfg.rHi) (st.regs.get B32 cfg.rLo) &&
       isLoopCondTerm (st.regs.get B32 cfg.rHi) (st.regs.get B32 cfg.rLo)
         (st.regs.guard gLoop)
     | none => false) &&
    -- 5. `sEpilogue` check via `pureExecBlock`
    (let epiInit := mkPureRegs [(B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, vRes)]
     match pureExecBlock { regs := epiInit } sEpilogue with
     | some st =>
       st.ldAddr.isNone &&
       (match st.st with
        | some (addrT, valT) =>
          isBasePlusMul4 vOutBase (symTermEq · vTid) addrT && symTermEq valT vRes
        | none => false)
     | none => false)
  | _ => false

/-- Full kernel-reducible (`by rfl`), register-allocation-invariant recognizer for FA4
`CuBlocksToBatchKernel` `body : Stmt`. -/
def checkFa4BinSearchBody (ps : List ParamSpec) (body : Stmt) : Bool :=
  match inferFa4Regs ps body with
  | some cfg => checkFa4WithRegs ps cfg body
  | none => false

/-! ## 4. Soundness of the Semantic Term Recognizers (`SymTerm.eval` & `SymTerm.evalVal`) -/

section TermEvalLemmas

private theorem toSigned_w32_of_lt {z : ℤ} (h0 : 0 ≤ z) (hlt : z < 2 ^ 31) :
    toSigned .w32 z = z := by
  unfold toSigned
  simp only [Width.bits]
  split_ifs <;> omega

private theorem ity_read_s32_of_lt {z : ℤ} (h0 : 0 ≤ z) (hlt : z < 2 ^ 31) :
    ({ basic := .s, width := .w32 } : ITy).read z = z := by
  simp only [ITy.read]
  exact toSigned_w32_of_lt h0 hlt

private theorem ity_read_u32_of_lt {z : ℤ} (h0 : 0 ≤ z) (hlt : z < 2 ^ 32) :
    ({ basic := .u, width := .w32 } : ITy).read z = z := by
  simp [ITy.read]

private theorem ity_read_b32_of_lt {z : ℤ} (h0 : 0 ≤ z) (hlt : z < 2 ^ 32) :
    ({ basic := .b, width := .w32 } : ITy).read z = z := by
  simp [ITy.read]

private theorem eval_add_s32_of_lt {env : Var → Option ℤ} {a b : SymTerm} {x y : ℤ}
    (ha : a.eval env = some x) (hb : b.eval env = some y)
    (hx0 : 0 ≤ x) (hx : x < 2 ^ 31) (hy0 : 0 ≤ y) (hy : y < 2 ^ 31) (hsum : x + y < 2 ^ 32) :
    (SymTerm.app2 (.ibin .add ⟨.s, .w32⟩) a b).eval env = some (x + y) := by
  simp only [SymTerm.eval, ha, hb, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
    ity_read_s32_of_lt hx0 hx, ity_read_s32_of_lt hy0 hy, Option.map_some, Width.bits, Option.some.injEq]
  exact Int.emod_eq_of_lt (by omega) hsum

private theorem eval_add_u32_of_lt {env : Var → Option ℤ} {a b : SymTerm} {x y : ℤ}
    (ha : a.eval env = some x) (hb : b.eval env = some y)
    (hx0 : 0 ≤ x) (hx : x < 2 ^ 32) (hy0 : 0 ≤ y) (hy : y < 2 ^ 32) (hsum : x + y < 2 ^ 32) :
    (SymTerm.app2 (.ibin .add ⟨.u, .w32⟩) a b).eval env = some (x + y) := by
  simp only [SymTerm.eval, ha, hb, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
    ity_read_u32_of_lt hx0 hx, ity_read_u32_of_lt hy0 hy, Option.map_some, Width.bits, Option.some.injEq]
  exact Int.emod_eq_of_lt (by omega) hsum

private theorem eval_isAddComm_s32 {env : Var → Option ℤ} {a b t : SymTerm} {x y : ℤ}
    (h : isAddComm ⟨.s, .w32⟩ a b t = true)
    (ha : a.eval env = some x) (hb : b.eval env = some y)
    (hx0 : 0 ≤ x) (hx : x < 2 ^ 31) (hy0 : 0 ≤ y) (hy : y < 2 ^ 31) (hsum : x + y < 2 ^ 32) :
    t.eval env = some (x + y) := by
  unfold isAddComm at h
  split at h
  · simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at h
    rcases h with ⟨rfl, ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩⟩
    · exact eval_add_s32_of_lt ha hb hx0 hx hy0 hy hsum
    · rw [add_comm]; exact eval_add_s32_of_lt hb ha hy0 hy hx0 hx (by omega)
  · cases h

private theorem eval_isAddComm_u32 {env : Var → Option ℤ} {a b t : SymTerm} {x y : ℤ}
    (h : isAddComm ⟨.u, .w32⟩ a b t = true)
    (ha : a.eval env = some x) (hb : b.eval env = some y)
    (hx0 : 0 ≤ x) (hx : x < 2 ^ 32) (hy0 : 0 ≤ y) (hy : y < 2 ^ 32) (hsum : x + y < 2 ^ 32) :
    t.eval env = some (x + y) := by
  unfold isAddComm at h
  split at h
  · simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at h
    rcases h with ⟨rfl, ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩⟩
    · exact eval_add_u32_of_lt ha hb hx0 hx hy0 hy hsum
    · rw [add_comm]; exact eval_add_u32_of_lt hb ha hy0 hy hx0 hx (by omega)
  · cases h

private theorem eval_isLtZeroTerm {env : Var → Option ℤ} {s t : SymTerm} {x : ℤ}
    (h : isLtZeroTerm s t = true) (hs : s.eval env = some x) (hx0 : 0 ≤ x) (hx : x < 2 ^ 31) :
    t.eval env = some 0 := by
  unfold isLtZeroTerm at h
  split at h
  · rw [symTermEq_iff] at h; subst h
    simp only [SymTerm.eval, hs, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
      toSigned_w32_of_lt hx0 hx, toSigned_w32_of_lt (le_refl 0) (by decide), Cmp.eval, Option.some.injEq]
    have : ¬(x < 0) := by omega
    simp [this]
  · rw [symTermEq_iff] at h; subst h
    simp only [SymTerm.eval, hs, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
      toSigned_w32_of_lt hx0 hx, toSigned_w32_of_lt (le_refl 0) (by decide), Cmp.eval, Option.some.injEq]
    have : ¬(0 > x) := by omega
    simp [this]
  · cases h

private theorem eval_isOddFixNeTerm_isSome {env : Var → Option ℤ} {s adj t : SymTerm} {x : ℤ}
    (h : isOddFixNeTerm s adj t = true) (hs : s.eval env = some x) (hadj : adj.eval env = some x) :
    ∃ z, t.eval env = some z := by
  have hmask : ∀ (m : SymTerm),
      (match m with
       | .app2 (.ibin .and ⟨.b, .w32⟩) u v =>
         (symTermEq u adj && symTermEq v (.const ((-2 : ℤ) % 2 ^ 32))) ||
         (symTermEq v adj && symTermEq u (.const ((-2 : ℤ) % 2 ^ 32))) ||
         (symTermEq u s && symTermEq v (.const ((-2 : ℤ) % 2 ^ 32))) ||
         (symTermEq v s && symTermEq u (.const ((-2 : ℤ) % 2 ^ 32)))
       | _ => false) = true → ∃ z, m.eval env = some z := by
    intro m hm
    split at hm
    · simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at hm
      rcases hm with (((⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩)
      · refine ⟨(bitsOf .w32 x &&& bitsOf .w32 ((-2 : ℤ) % 2 ^ 32) : ℕ) % 2 ^ 32, ?_⟩
        rw [SymTerm.eval, hadj]; simp [SymTerm.eval, Fn2.eval, IBin.eval, ITy.read, Width.bits]
      · refine ⟨(bitsOf .w32 ((-2 : ℤ) % 2 ^ 32) &&& bitsOf .w32 x : ℕ) % 2 ^ 32, ?_⟩
        rw [SymTerm.eval, hadj]; simp [SymTerm.eval, Fn2.eval, IBin.eval, ITy.read, Width.bits]
      · refine ⟨(bitsOf .w32 x &&& bitsOf .w32 ((-2 : ℤ) % 2 ^ 32) : ℕ) % 2 ^ 32, ?_⟩
        rw [SymTerm.eval, hs]; simp [SymTerm.eval, Fn2.eval, IBin.eval, ITy.read, Width.bits]
      · refine ⟨(bitsOf .w32 ((-2 : ℤ) % 2 ^ 32) &&& bitsOf .w32 x : ℕ) % 2 ^ 32, ?_⟩
        rw [SymTerm.eval, hs]; simp [SymTerm.eval, Fn2.eval, IBin.eval, ITy.read, Width.bits]
    · cases hm
  unfold isOddFixNeTerm at h
  split at h
  all_goals try cases h
  all_goals (
    rename_i a b
    simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at h
    rcases h with ⟨rfl, hm⟩ | ⟨rfl, hm⟩
    · obtain ⟨z, hz⟩ := hmask b hm
      rw [SymTerm.eval, hs, hz]
      simp only [Option.bind_eq_bind, Option.bind_some, Fn2.eval]
      exact ⟨_, rfl⟩
    · obtain ⟨z, hz⟩ := hmask a hm
      rw [SymTerm.eval, hz, hs]
      simp only [Option.bind_eq_bind, Option.bind_some, Fn2.eval]
      exact ⟨_, rfl⟩)

/-- Evaluate any term matched by `isMidpointTerm hiT loT` to `lo + (hi - lo) / 2`. -/
theorem eval_isMidpointTerm {env : Var → Option ℤ} {hiT loT t : SymTerm} {lo hi : ℕ}
    (h : isMidpointTerm hiT loT t = true)
    (hhi : hiT.eval env = some (hi : ℤ)) (hlo : loT.eval env = some (lo : ℤ))
    (hlt : lo < hi) (hsum : (hi : ℤ) + (lo : ℤ) < 2 ^ 31) :
    t.eval env = some ((lo + (hi - lo) / 2 : ℕ) : ℤ) := by
  set mid : ℕ := lo + (hi - lo) / 2
  have hmid_eq : ((hi : ℤ) + (lo : ℤ)) / 2 = (mid : ℤ) := by omega
  have hhi_lt31 : (hi : ℤ) < 2 ^ 31 := by omega
  have hlo_lt31 : (lo : ℤ) < 2 ^ 31 := by omega
  have hmid_lt31 : (mid : ℤ) < 2 ^ 31 := by omega
  unfold isMidpointTerm at h
  split at h
  · -- Form A (NVVM signed floor-div-2) or Form C (lo + ((hi - lo) >>> 1))
    rename_i x y
    simp only [Bool.or_eq_true] at h
    have hnvvm : ∀ (q c : SymTerm),
        (match q, c with
         | .app2 (.shr ⟨.s, .w32⟩) adj (.const 1),
           .app3 .selp (.app2 (.pbin .and) p1 p2) (.const m1) (.const 0) =>
           m1 == (-1 : ℤ) % 2 ^ 32 &&
           match adj with
           | .app2 (.ibin .add ⟨.s, .w32⟩) u v =>
             ((isAddComm ⟨.s, .w32⟩ hiT loT u && symTermEq v (.app2 (.shr ⟨.u, .w32⟩) u (.const 31)) &&
               ((isLtZeroTerm u p1 && isOddFixNeTerm u adj p2) || (isLtZeroTerm u p2 && isOddFixNeTerm u adj p1))) ||
              (isAddComm ⟨.s, .w32⟩ hiT loT v && symTermEq u (.app2 (.shr ⟨.u, .w32⟩) v (.const 31)) &&
               ((isLtZeroTerm v p1 && isOddFixNeTerm v adj p2) || (isLtZeroTerm v p2 && isOddFixNeTerm v adj p1))))
           | _ => false
         | _, _ => false) = true →
        q.eval env = some (mid : ℤ) ∧ c.eval env = some 0 := by
      intro q c hq
      split at hq
      · rename_i adj p1 p2 m1
        simp only [Bool.and_eq_true, beq_iff_eq] at hq
        obtain ⟨rfl, hadj⟩ := hq
        split at hadj
        · rename_i u v
          have hpair : ∀ (s sh : SymTerm),
              isAddComm ⟨.s, .w32⟩ hiT loT s = true →
              sh = .app2 (.shr ⟨.u, .w32⟩) s (.const 31) →
              ((isLtZeroTerm s p1 = true ∧ isOddFixNeTerm s (.app2 (.ibin .add ⟨.s, .w32⟩) u v) p2 = true) ∨
               (isLtZeroTerm s p2 = true ∧ isOddFixNeTerm s (.app2 (.ibin .add ⟨.s, .w32⟩) u v) p1 = true)) →
              (s = u ∧ sh = v) ∨ (s = v ∧ sh = u) →
              (SymTerm.app2 (.shr ⟨.s, .w32⟩) (.app2 (.ibin .add ⟨.s, .w32⟩) u v) (.const 1)).eval env = some (mid : ℤ) ∧
              (SymTerm.app3 .selp (.app2 (.pbin .and) p1 p2) (.const ((-1 : ℤ) % 2 ^ 32)) (.const 0)).eval env = some 0 := by
            intro s sh hs hsh hcond huv
            have hs_ev : s.eval env = some ((hi : ℤ) + (lo : ℤ)) :=
              eval_isAddComm_s32 hs hhi hlo (by omega) hhi_lt31 (by omega) hlo_lt31 (by omega)
            have hsh_ev : sh.eval env = some 0 := by
              rw [hsh]
              simp only [SymTerm.eval, hs_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
                ity_read_u32_of_lt (by omega) (by omega : (hi : ℤ) + lo < 2 ^ 32), Width.bits, Option.some.injEq]
              have hd : ((hi : ℤ) + (lo : ℤ)) / (2 ^ 31 : ℤ) = 0 := Int.ediv_eq_zero_of_lt (by omega) hsum
              change (((hi : ℤ) + lo) / 2 ^ 31) % 2 ^ 32 = 0
              rw [hd]; rfl
            have hadj_ev : (SymTerm.app2 (.ibin .add ⟨.s, .w32⟩) u v).eval env = some ((hi : ℤ) + (lo : ℤ)) := by
              rcases huv with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
              · simpa using eval_add_s32_of_lt hs_ev hsh_ev (by omega) hsum (by omega) (by decide) (by omega)
              · simpa using eval_add_s32_of_lt hsh_ev hs_ev (by omega) (by decide) (by omega) hsum (by omega)
            have hq_ev : (SymTerm.app2 (.shr ⟨.s, .w32⟩) (.app2 (.ibin .add ⟨.s, .w32⟩) u v) (.const 1)).eval env = some (mid : ℤ) := by
              rw [SymTerm.eval, hadj_ev]
              simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
                ity_read_s32_of_lt (by omega) hsum, Width.bits, Option.some.injEq]
              have hd : ((hi : ℤ) + (lo : ℤ)) / (2 ^ min (1 : ℤ).toNat 32 : ℤ) = (mid : ℤ) := by
                simpa using hmid_eq
              rw [hd]; exact Int.emod_eq_of_lt (by omega) (by omega)
            have hc_ev : (SymTerm.app3 .selp (.app2 (.pbin .and) p1 p2) (.const ((-1 : ℤ) % 2 ^ 32)) (.const 0)).eval env = some 0 := by
              rcases hcond with ⟨h1, h2⟩ | ⟨h2, h1⟩
              · have hp1 := eval_isLtZeroTerm h1 hs_ev (by omega) hsum
                obtain ⟨z2, hp2⟩ := eval_isOddFixNeTerm_isSome h2 hs_ev hadj_ev
                have hand : (SymTerm.app2 (.pbin .and) p1 p2).eval env = some 0 := by
                  rw [SymTerm.eval, hp1, hp2]; simp [Fn2.eval]
                rw [SymTerm.eval, hand]; rfl
              · have hp2 := eval_isLtZeroTerm h2 hs_ev (by omega) hsum
                obtain ⟨z1, hp1⟩ := eval_isOddFixNeTerm_isSome h1 hs_ev hadj_ev
                have hand : (SymTerm.app2 (.pbin .and) p1 p2).eval env = some 0 := by
                  rw [SymTerm.eval, hp1, hp2]; simp [Fn2.eval]
                rw [SymTerm.eval, hand]; rfl
            exact ⟨hq_ev, hc_ev⟩
          simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at hadj
          rcases hadj with ⟨⟨hs, hsh⟩, hc⟩ | ⟨⟨hs, hsh⟩, hc⟩
          · exact hpair u v hs hsh hc (Or.inl ⟨rfl, rfl⟩)
          · exact hpair v u hs hsh hc (Or.inr ⟨rfl, rfl⟩)
        · cases hadj
      · cases hq
    have hdiff : ∀ (l r : SymTerm),
        (symTermEq l loT &&
         match r with
         | .app2 (.shr ⟨.s, .w32⟩) (.app2 (.ibin .sub ⟨.s, .w32⟩) a b) (.const 1)
         | .app2 (.shr ⟨.u, .w32⟩) (.app2 (.ibin .sub ⟨.s, .w32⟩) a b) (.const 1) =>
           symTermEq a hiT && symTermEq b loT
         | _ => false) = true →
        l.eval env = some (lo : ℤ) ∧ r.eval env = some (((hi - lo) / 2 : ℕ) : ℤ) := by
      intro l r hr
      simp only [Bool.and_eq_true, symTermEq_iff] at hr
      obtain ⟨hl_eq, hr⟩ := hr
      subst hl_eq
      refine ⟨hlo, ?_⟩
      split at hr
      all_goals try cases hr
      all_goals (
        rename_i a b
        simp only [Bool.and_eq_true, symTermEq_iff] at hr
        obtain ⟨ha_eq, hb_eq⟩ := hr
        subst ha_eq; subst hb_eq
        have hsub : (SymTerm.app2 (.ibin .sub ⟨.s, .w32⟩) a b).eval env = some ((hi : ℤ) - lo) := by
          rw [SymTerm.eval, hhi, hlo]
          simp only [Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
            ity_read_s32_of_lt (by omega : (0 : ℤ) ≤ hi) hhi_lt31,
            ity_read_s32_of_lt (by omega : (0 : ℤ) ≤ lo) hlo_lt31,
            Option.map_some, Width.bits, Option.some.injEq]
          exact Int.emod_eq_of_lt (by omega) (by omega)
        rw [SymTerm.eval, hsub]
        simp only [SymTerm.eval, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
          ity_read_s32_of_lt (by omega : (0 : ℤ) ≤ (hi : ℤ) - lo) (by omega : (hi : ℤ) - lo < 2 ^ 31),
          ity_read_u32_of_lt (by omega : (0 : ℤ) ≤ (hi : ℤ) - lo) (by omega : (hi : ℤ) - lo < 2 ^ 32),
          Width.bits, Option.some.injEq]
        have hd : ((hi : ℤ) - lo) / (2 ^ min (1 : ℤ).toNat 32 : ℤ) = (((hi - lo) / 2 : ℕ) : ℤ) := by
          have : (2 ^ min (1 : ℤ).toNat 32 : ℤ) = 2 := by decide
          rw [this]; omega
        rw [hd]; exact Int.emod_eq_of_lt (by omega) (by omega))
    rcases h with ((h1 | h2) | h3) | h4
    · obtain ⟨hx, hy⟩ := hnvvm x y h1
      simpa using eval_add_s32_of_lt hx hy (by omega) hmid_lt31 (by omega) (by decide) (by omega)
    · obtain ⟨hy, hx⟩ := hnvvm y x h2
      simpa using eval_add_s32_of_lt hx hy (by omega) (by decide) (by omega) hmid_lt31 (by omega)
    · obtain ⟨hx, hy⟩ := hdiff x y h3
      simpa [mid] using eval_add_s32_of_lt hx hy (by omega) hlo_lt31 (by omega) (by omega) (by omega)
    · obtain ⟨hy, hx⟩ := hdiff y x h4
      have := eval_add_s32_of_lt hx hy (by omega) (by omega) (by omega) hlo_lt31 (by omega)
      simpa [mid, add_comm] using this
  · -- Form B1: `(hi + lo) >>> 1` (signed)
    rename_i s
    simp only [Bool.or_eq_true] at h
    have hs_ev : s.eval env = some ((hi : ℤ) + (lo : ℤ)) := by
      rcases h with hs | hu
      · exact eval_isAddComm_s32 hs hhi hlo (by omega) hhi_lt31 (by omega) hlo_lt31 (by omega)
      · exact eval_isAddComm_u32 hu hhi hlo (by omega) (by omega) (by omega) (by omega) (by omega)
    simp only [SymTerm.eval, hs_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
      ity_read_s32_of_lt (by omega) hsum, Width.bits, Option.some.injEq]
    have hd : ((hi : ℤ) + (lo : ℤ)) / (2 ^ min (1 : ℤ).toNat 32 : ℤ) = (mid : ℤ) := by
      simpa using hmid_eq
    rw [hd]; exact Int.emod_eq_of_lt (by omega) (by omega)
  · -- Form B2: `(hi + lo) >>> 1` (unsigned)
    rename_i s
    simp only [Bool.or_eq_true] at h
    have hs_ev : s.eval env = some ((hi : ℤ) + (lo : ℤ)) := by
      rcases h with hs | hu
      · exact eval_isAddComm_s32 hs hhi hlo (by omega) hhi_lt31 (by omega) hlo_lt31 (by omega)
      · exact eval_isAddComm_u32 hu hhi hlo (by omega) (by omega) (by omega) (by omega) (by omega)
    simp only [SymTerm.eval, hs_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
      ity_read_u32_of_lt (by omega) (by omega : (hi : ℤ) + lo < 2 ^ 32), Width.bits, Option.some.injEq]
    have hd : ((hi : ℤ) + (lo : ℤ)) / (2 ^ min (1 : ℤ).toNat 32 : ℤ) = (mid : ℤ) := by
      simpa using hmid_eq
    rw [hd]; exact Int.emod_eq_of_lt (by omega) (by omega)
  · cases h

/-- Evaluate any term matched by `isMidPlusOneTerm hiT loT` to `mid + 1`. -/
theorem eval_isMidPlusOneTerm {env : Var → Option ℤ} {hiT loT t : SymTerm} {lo hi : ℕ}
    (h : isMidPlusOneTerm hiT loT t = true)
    (hhi : hiT.eval env = some (hi : ℤ)) (hlo : loT.eval env = some (lo : ℤ))
    (hlt : lo < hi) (hsum : (hi : ℤ) + (lo : ℤ) < 2 ^ 31) :
    t.eval env = some (((lo + (hi - lo) / 2 + 1 : ℕ) : ℤ)) := by
  unfold isMidPlusOneTerm at h
  split at h
  · have hm := eval_isMidpointTerm h hhi hlo hlt hsum
    have := eval_add_s32_of_lt hm (a := _) (b := .const 1) rfl (by omega) (by omega) (by omega) (by decide) (by omega)
    simpa [Nat.cast_add] using this
  · have hm := eval_isMidpointTerm h hhi hlo hlt hsum
    have := eval_add_s32_of_lt (a := .const 1) rfl hm (by omega) (by decide) (by omega) (by omega) (by omega)
    simpa [Nat.cast_add, add_comm] using this
  · cases h

/-- Evaluate `isMul4Wide idxCheck t` to `idx * 4` when `idxCheck` forces evaluation to `idx < 2^31`. -/
theorem eval_isMul4Wide {env : Var → Option ℤ} {idxCheck : SymTerm → Bool} {t : SymTerm} {idx : ℕ}
    (h : isMul4Wide idxCheck t = true)
    (hidx : ∀ u, idxCheck u = true → u.eval env = some (idx : ℤ))
    (hidx_lt : (idx : ℤ) < 2 ^ 31) :
    t.eval env = some ((idx : ℤ) * 4) := by
  unfold isMul4Wide at h
  split at h
  · rename_i ty a b
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at h
    obtain ⟨⟨htw, htb⟩, ⟨ha, rfl⟩ | ⟨hb, rfl⟩⟩ := h
    · have ha_ev := hidx a ha
      rcases ty with ⟨tb, tw⟩; simp only at htw htb; subst htw
      rcases htb with rfl | rfl
      · simp only [SymTerm.eval, ha_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
          ity_read_s32_of_lt (by omega : (0 : ℤ) ≤ idx) hidx_lt,
          ity_read_s32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 31),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        exact Int.emod_eq_of_lt (by omega) (by omega)
      · simp only [SymTerm.eval, ha_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
          ity_read_u32_of_lt (by omega : (0 : ℤ) ≤ idx) (by omega : (idx : ℤ) < 2 ^ 32),
          ity_read_u32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 32),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        exact Int.emod_eq_of_lt (by omega) (by omega)
    · have hb_ev := hidx b hb
      rcases ty with ⟨tb, tw⟩; simp only at htw htb; subst htw
      rcases htb with rfl | rfl
      · simp only [SymTerm.eval, hb_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
          ity_read_s32_of_lt (by omega : (0 : ℤ) ≤ idx) hidx_lt,
          ity_read_s32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 31),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        rw [mul_comm]; exact Int.emod_eq_of_lt (by omega) (by omega)
      · simp only [SymTerm.eval, hb_ev, Option.bind_eq_bind, Option.bind_some, Fn2.eval,
          ity_read_u32_of_lt (by omega : (0 : ℤ) ≤ idx) (by omega : (idx : ℤ) < 2 ^ 32),
          ity_read_u32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 32),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        rw [mul_comm]; exact Int.emod_eq_of_lt (by omega) (by omega)
  · cases h

private theorem eval_add64_of_bounds {env : Var → Option ℤ} {t : ITy} {a b : SymTerm} {x y : ℤ}
    (htw : t.width = .w64)
    (ha : a.eval env = some x) (hb : b.eval env = some y)
    (hx0 : 0 ≤ x) (hy0 : 0 ≤ y) (hsum : x + y < 2 ^ 64) :
    (SymTerm.app2 (.ibin .add t) a b).eval env = some (x + y) := by
  rcases t with ⟨tb, tw⟩; simp only at htw; subst htw
  cases tb <;>
    (simp only [SymTerm.eval, ha, hb, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, toSigned,
       Width.bits, Option.map_some, Option.some.injEq]; try split_ifs) <;> omega

/-- Evaluate `isBasePlusMul4 baseT idxCheck t` to `base + idx * 4`. -/
theorem eval_isBasePlusMul4 {env : Var → Option ℤ} {baseT : SymTerm} {idxCheck : SymTerm → Bool}
    {t : SymTerm} {base : ℤ} {idx : ℕ}
    (h : isBasePlusMul4 baseT idxCheck t = true)
    (hbase : baseT.eval env = some base)
    (hidx : ∀ u, idxCheck u = true → u.eval env = some (idx : ℤ))
    (hidx_lt : (idx : ℤ) < 2 ^ 31)
    (hb0 : 0 ≤ base) (hbound : base + (idx : ℤ) * 4 < 2 ^ 64) :
    t.eval env = some (base + (idx : ℤ) * 4) := by
  unfold isBasePlusMul4 at h
  split at h
  · rename_i ty a b
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at h
    obtain ⟨htw, ⟨rfl, hm⟩ | ⟨rfl, hm⟩⟩ := h
    · exact eval_add64_of_bounds htw hbase (eval_isMul4Wide hm hidx hidx_lt) hb0 (by omega) hbound
    · rw [add_comm]
      exact eval_add64_of_bounds htw (eval_isMul4Wide hm hidx hidx_lt) hbase (by omega) hb0 (by omega)
  · rename_i ty a b c
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at h
    obtain ⟨⟨⟨htw, htb⟩, rfl⟩, ⟨ha, rfl⟩ | ⟨hb, rfl⟩⟩ := h
    · have ha_ev := hidx a ha
      rcases ty with ⟨tb, tw⟩; simp only at htw htb; subst htw
      rcases htb with rfl | rfl
      · simp only [SymTerm.eval, ha_ev, hbase, Option.bind_eq_bind, Option.bind_some, Fn3.eval,
          ITy.read, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ idx) hidx_lt,
          toSigned_w32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 31),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        omega
      · simp only [SymTerm.eval, ha_ev, hbase, Option.bind_eq_bind, Option.bind_some, Fn3.eval,
          ity_read_u32_of_lt (by omega : (0 : ℤ) ≤ idx) (by omega : (idx : ℤ) < 2 ^ 32),
          ity_read_u32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 32),
          ITy.read, Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        omega
    · have hb_ev := hidx b hb
      rcases ty with ⟨tb, tw⟩; simp only at htw htb; subst htw
      rcases htb with rfl | rfl
      · simp only [SymTerm.eval, hb_ev, hbase, Option.bind_eq_bind, Option.bind_some, Fn3.eval,
          ITy.read, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ idx) hidx_lt,
          toSigned_w32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 31),
          Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        omega
      · simp only [SymTerm.eval, hb_ev, hbase, Option.bind_eq_bind, Option.bind_some, Fn3.eval,
          ity_read_u32_of_lt (by omega : (0 : ℤ) ≤ idx) (by omega : (idx : ℤ) < 2 ^ 32),
          ity_read_u32_of_lt (by decide : (0 : ℤ) ≤ 4) (by decide : (4 : ℤ) < 2 ^ 32),
          ITy.read, Width.dbl, Width.bits, reduceCtorEq, ↓reduceIte, Option.some.injEq]
        omega
  · cases h

/-- Evaluate `isCuLoadAddrTerm cuBaseT hiT loT t` to `cuBase + (mid + 1) * 4`. -/
theorem eval_isCuLoadAddrTerm {env : Var → Option ℤ} {cuBaseT hiT loT t : SymTerm}
    {cuBase : ℤ} {lo hi : ℕ}
    (h : isCuLoadAddrTerm cuBaseT hiT loT t = true)
    (hcu : cuBaseT.eval env = some cuBase)
    (hhi : hiT.eval env = some (hi : ℤ)) (hlo : loT.eval env = some (lo : ℤ))
    (hlt : lo < hi) (hsum : (hi : ℤ) + (lo : ℤ) < 2 ^ 31)
    (hcu0 : 0 ≤ cuBase)
    (hbound : cuBase + ((lo + (hi - lo) / 2 + 1 : ℕ) : ℤ) * 4 < 2 ^ 64) :
    t.eval env = some (cuBase + ((lo + (hi - lo) / 2 + 1 : ℕ) : ℤ) * 4) := by
  set mid : ℕ := lo + (hi - lo) / 2
  have hmid_lt : (mid : ℤ) < 2 ^ 31 := by omega
  have hmid1_lt : ((mid + 1 : ℕ) : ℤ) < 2 ^ 31 := by omega
  unfold isCuLoadAddrTerm at h
  split at h
  · rename_i t' a b
    simp only [Bool.or_eq_true] at h
    rcases h with hoff | hdir
    · simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, symTermEq_iff] at hoff
      obtain ⟨htw, ⟨ha, rfl⟩ | ⟨hb, rfl⟩⟩ := hoff
      · have ha_ev := eval_isBasePlusMul4 ha hcu
          (fun u hu => eval_isMidpointTerm hu hhi hlo hlt hsum) hmid_lt hcu0 (by omega)
        have hsum_ev := eval_add64_of_bounds htw ha_ev (b := .const 4) rfl (by omega) (by decide) (by omega)
        have heq : cuBase + (mid : ℤ) * 4 + 4 = cuBase + ((mid + 1 : ℕ) : ℤ) * 4 := by
          push_cast; ring
        rwa [heq] at hsum_ev
      · have hb_ev := eval_isBasePlusMul4 hb hcu
          (fun u hu => eval_isMidpointTerm hu hhi hlo hlt hsum) hmid_lt hcu0 (by omega)
        have hsum_ev := eval_add64_of_bounds htw (a := .const 4) rfl hb_ev (by decide) (by omega) (by omega)
        have heq : 4 + (cuBase + (mid : ℤ) * 4) = cuBase + ((mid + 1 : ℕ) : ℤ) * 4 := by
          push_cast; ring
        rwa [heq] at hsum_ev
    · exact eval_isBasePlusMul4 hdir hcu
        (fun u hu => eval_isMidPlusOneTerm hu hhi hlo hlt hsum) hmid1_lt hcu0 hbound
  · exact eval_isBasePlusMul4 h hcu
      (fun u hu => eval_isMidPlusOneTerm hu hhi hlo hlt hsum) hmid1_lt hcu0 hbound

/-- Evaluate `isBinSearchUpdateTerm` to `(hi', lo')`. -/
theorem eval_isBinSearchUpdateTerm {env : Var → Option ℤ}
    {hiT loT tidT cuValT hi'T lo'T : SymTerm} {lo hi tidIdx : ℕ} {cuV : ℤ}
    (h : isBinSearchUpdateTerm hiT loT tidT cuValT hi'T lo'T = true)
    (hhi : hiT.eval env = some (hi : ℤ)) (hlo : loT.eval env = some (lo : ℤ))
    (htid : tidT.eval env = some (tidIdx : ℤ)) (hcu : cuValT.eval env = some cuV)
    (hlt : lo < hi) (hsum : (hi : ℤ) + (lo : ℤ) < 2 ^ 31)
    (htid31 : (tidIdx : ℤ) < 2 ^ 31) (hcu0 : 0 ≤ cuV) (hcu31 : cuV < 2 ^ 31) :
    let mid := lo + (hi - lo) / 2
    let lo' := if cuV ≤ (tidIdx : ℤ) then mid + 1 else lo
    let hi' := if cuV ≤ (tidIdx : ℤ) then hi else mid
    hi'T.eval env = some (hi' : ℤ) ∧ lo'T.eval env = some (lo' : ℤ) := by
  dsimp only
  set mid := lo + (hi - lo) / 2
  unfold isBinSearchUpdateTerm at h
  split at h
  · rename_i c1 ht hf c2 lt lf
    simp only [Bool.and_eq_true, Bool.or_eq_true, symTermEq_iff] at h
    obtain ⟨rfl, hpol1 | hpol2⟩ := h
    · obtain ⟨⟨⟨⟨hgt, hht⟩, rfl⟩, rfl⟩, hlf⟩ := hpol1
      have hc_ev : c1.eval env = some (if (tidIdx : ℤ) < cuV then 1 else 0) := by
        unfold isCuGtTidTerm at hgt
        split at hgt
        · simp only [Bool.and_eq_true, symTermEq_iff] at hgt; obtain ⟨rfl, rfl⟩ := hgt
          simp only [SymTerm.eval, hcu, htid, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
            toSigned_w32_of_lt hcu0 hcu31, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ tidIdx) htid31,
            Cmp.eval, Option.some.injEq]
          by_cases hc : (tidIdx : ℤ) < cuV <;> simp [hc, gt_iff_lt]
        · simp only [Bool.and_eq_true, symTermEq_iff] at hgt; obtain ⟨rfl, rfl⟩ := hgt
          simp only [SymTerm.eval, hcu, htid, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
            toSigned_w32_of_lt hcu0 hcu31, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ tidIdx) htid31,
            Cmp.eval, Option.some.injEq]
          by_cases hc : (tidIdx : ℤ) < cuV <;> simp [hc]
        · cases hgt
      have hmid_ev := eval_isMidpointTerm hht hhi hlo hlt hsum
      have hmid1_ev := eval_isMidPlusOneTerm hlf hhi hlo hlt hsum
      by_cases hc : cuV ≤ (tidIdx : ℤ)
      · have hnot : ¬((tidIdx : ℤ) < cuV) := by omega
        constructor
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hnot, hc, hhi]
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hnot, hc, hmid1_ev, mid]
      · have hlt' : (tidIdx : ℤ) < cuV := by omega
        constructor
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hlt', hc, hmid_ev, mid]
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hlt', hc, hlo]
    · obtain ⟨⟨⟨⟨hle, rfl⟩, hhf⟩, hlt'⟩, rfl⟩ := hpol2
      have hc_ev : c1.eval env = some (if cuV ≤ (tidIdx : ℤ) then 1 else 0) := by
        unfold isCuLeTidTerm at hle
        split at hle
        · simp only [Bool.and_eq_true, symTermEq_iff] at hle; obtain ⟨rfl, rfl⟩ := hle
          simp only [SymTerm.eval, hcu, htid, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
            toSigned_w32_of_lt hcu0 hcu31, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ tidIdx) htid31,
            Cmp.eval, Option.some.injEq]
          by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp [hc]
        · simp only [Bool.and_eq_true, symTermEq_iff] at hle; obtain ⟨rfl, rfl⟩ := hle
          simp only [SymTerm.eval, hcu, htid, Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
            toSigned_w32_of_lt hcu0 hcu31, toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ tidIdx) htid31,
            Cmp.eval, Option.some.injEq]
          by_cases hc : cuV ≤ (tidIdx : ℤ) <;> simp [hc, ge_iff_le]
        · cases hle
      have hmid_ev := eval_isMidpointTerm hhf hhi hlo hlt hsum
      have hmid1_ev := eval_isMidPlusOneTerm hlt' hhi hlo hlt hsum
      by_cases hc : cuV ≤ (tidIdx : ℤ)
      · constructor
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hc, hhi]
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hc, hmid1_ev, mid]
      · constructor
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hc, hmid_ev, mid]
        · rw [SymTerm.eval, hc_ev]; simp [Option.bind_eq_bind, hc, hlo]
  · cases h

/-- Evaluate `isLoopCondTerm hi'T lo'T g` to `1` iff `lo' < hi'`. -/
theorem eval_isLoopCondTerm {env : Var → Option ℤ} {hi'T lo'T g : SymTerm} {lo' hi' : ℕ}
    (h : isLoopCondTerm hi'T lo'T g = true)
    (hhi' : hi'T.eval env = some (hi' : ℤ)) (hlo' : lo'T.eval env = some (lo' : ℤ))
    (hhi31 : (hi' : ℤ) < 2 ^ 31) (hlo31 : (lo' : ℤ) < 2 ^ 31) :
    g.eval env = some (if lo' < hi' then 1 else 0) := by
  unfold isLoopCondTerm at h
  split at h
  · simp only [Bool.and_eq_true, symTermEq_iff] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [SymTerm.eval, hlo', hhi', Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ lo') hlo31,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ hi') hhi31, Cmp.eval, Option.some.injEq]
    by_cases hlt : lo' < hi' <;> simp [hlt]
  · simp only [Bool.and_eq_true, symTermEq_iff] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [SymTerm.eval, hlo', hhi', Option.bind_eq_bind, Option.bind_some, Fn2.eval, ↓reduceIte,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ lo') hlo31,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ hi') hhi31, Cmp.eval, Option.some.injEq]
    by_cases hlt : lo' < hi' <;> simp [hlt, gt_iff_lt]
  · simp only [Bool.and_eq_true, symTermEq_iff] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [SymTerm.eval, hlo', hhi', Option.bind_eq_bind, Option.bind_some, Fn2.eval, Fn1.evalIn, Fn1.eval, ↓reduceIte,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ lo') hlo31,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ hi') hhi31, Cmp.eval, Option.some.injEq]
    by_cases hlt : lo' < hi'
    · have : ¬((hi' : ℤ) ≤ lo') := by omega
      simp [hlt, ge_iff_le, this]
    · have : (hi' : ℤ) ≤ lo' := by omega
      simp [hlt, ge_iff_le, this]
  · simp only [Bool.and_eq_true, symTermEq_iff] at h; obtain ⟨rfl, rfl⟩ := h
    simp only [SymTerm.eval, hlo', hhi', Option.bind_eq_bind, Option.bind_some, Fn2.eval, Fn1.evalIn, Fn1.eval, ↓reduceIte,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ lo') hlo31,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ hi') hhi31, Cmp.eval, Option.some.injEq]
    by_cases hlt : lo' < hi'
    · have : ¬((hi' : ℤ) ≤ lo') := by omega
      simp [hlt, this]
    · have : (hi' : ℤ) ≤ lo' := by omega
      simp [hlt, this]
  · cases h

/-- Evaluate `isEmptyGuardTerm b1T g` to `1` iff `B = 0`. -/
theorem eval_isEmptyGuardTerm {env : Var → Option ℤ} {b1T g : SymTerm} {B : ℕ}
    (h : isEmptyGuardTerm b1T g = true) (hb1 : b1T.eval env = some ((B + 1 : ℕ) : ℤ))
    (hB1 : ((B + 1 : ℕ) : ℤ) < 2 ^ 31) :
    g.eval env = some (if B = 0 then 1 else 0) := by
  unfold isEmptyGuardTerm at h
  split at h
  all_goals try cases h
  all_goals (
    rw [symTermEq_iff] at h; subst h
    simp only [SymTerm.eval, hb1, Option.bind_eq_bind, Option.bind_some, Fn2.eval, Fn1.evalIn, Fn1.eval, ↓reduceIte,
      toSigned_w32_of_lt (by omega : (0 : ℤ) ≤ ((B + 1 : ℕ) : ℤ)) hB1,
      toSigned_w32_of_lt (by decide : (0 : ℤ) ≤ 2) (by decide : (2 : ℤ) < 2 ^ 31),
      toSigned_w32_of_lt (by decide : (0 : ℤ) ≤ 1) (by decide : (1 : ℤ) < 2 ^ 31),
      Cmp.eval, Option.some.injEq]
    by_cases hB : B = 0 <;> simp [hB, ge_iff_le, gt_iff_lt] <;> omega)

/-- Evaluate `isBMinusOneTerm b1T t` to `B` when `B ≥ 1`. -/
theorem eval_isBMinusOneTerm {env : Var → Option ℤ} {b1T t : SymTerm} {B : ℕ}
    (h : isBMinusOneTerm b1T t = true) (hb1 : b1T.eval env = some ((B + 1 : ℕ) : ℤ))
    (hB1 : ((B + 1 : ℕ) : ℤ) < 2 ^ 31) :
    t.eval env = some (B : ℤ) := by
  unfold isBMinusOneTerm at h
  split at h
  · simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at h
    have hneg1 : (-1 : ℤ) % 2 ^ 32 = 2 ^ 32 - 1 := by decide
    rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · simp only [SymTerm.eval, hb1, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
        ity_read_s32_of_lt (by omega) hB1, ITy.read, toSigned, Width.bits, Option.map_some, Option.some.injEq]
      rw [hneg1]; split_ifs <;> omega
    · simp only [SymTerm.eval, hb1, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
        ity_read_s32_of_lt (by omega) hB1, ITy.read, toSigned, Width.bits, Option.map_some, Option.some.injEq]
      rw [hneg1]; split_ifs <;> omega
  · rw [symTermEq_iff] at h; subst h
    simp only [SymTerm.eval, hb1, Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval,
      ity_read_s32_of_lt (by omega) hB1, ity_read_s32_of_lt (by omega) (by decide : (1 : ℤ) < 2 ^ 31),
      Option.map_some, Width.bits, Option.some.injEq]
    omega
  · cases h

end TermEvalLemmas

/-! ## 5. Verified Binary-Search Loop Body, `.doWhile` Induction & Full `SGridStep*` Soundness -/

section LoopProof

variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-- Read footprint predicate for `mCuTotalBlocks[0..B]`. -/
def cuReadSet (cuBase : ℤ) (B : ℕ) (a : Nat) (w : Width) : Prop :=
  w = .w32 ∧ ∃ b : Fin (B + 1), (a : ℤ) = cuBase + (b.val : ℤ) * 4

/-- Helper: evaluate any term matched by `isFa4TidxTerm` in `gridEnvV L 128 c i`. -/
theorem evalVal_isFa4TidxTerm {L : Launch 𝕜} {M₀ : Mem 𝕜} {t : SymTerm}
    (ht : isFa4TidxTerm t = true)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (c : Fin L.nctaid.size) (i : Fin 128)
    (hcx : (L.nctaid.pos c.val).x < 2 ^ 24) :
    t.evalVal (gridEnvV L 128 c i) M₀ =
      some (.int (((L.nctaid.pos c.val).x * 128 + i.val : ℕ) : ℤ)) := by
  have hcs : L.cluster.size = 1 := by simp [hcluster, Dim3.size]
  have htid : (gridEnvV L 128 c i) .tid = some (.int i.val) := rfl
  have hctaid : (gridEnvV L 128 c i) (.sreg .ctaidX) = some (.int (L.nctaid.pos c.val).x) := by
    simp [gridEnvV, threadEnv, Launch.sreg, Launch.cta, hcs, Launch.clustered, hcluster, Dim3.size]
  have hshl : (SymTerm.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const 7)).evalVal (gridEnvV L 128 c i) M₀ =
      some (.int (((L.nctaid.pos c.val).x : ℤ) * 128)) := by
    simp only [SymTerm.evalVal, hctaid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
      Option.bind_eq_bind, Option.bind_some, Fn2.eval, ITy.read, Width.bits, Option.map_some,
      Option.some.injEq, Val.int.injEq]
    have h27 : (2 ^ min (7 : ℤ).toNat 32 : ℤ) = 128 := by decide
    rw [h27]; exact Int.emod_eq_of_lt (by omega) (by omega)
  have hb1 : bitsOf .w32 (((L.nctaid.pos c.val).x : ℤ) * 128) = (L.nctaid.pos c.val).x * 128 := by
    simp only [bitsOf, Width.bits]; rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega
  have hb2 : bitsOf .w32 (i.val : ℤ) = i.val := by
    simp only [bitsOf, Width.bits]; rw [Int.emod_eq_of_lt (by omega) (by have := i.isLt; omega)]; omega
  have hor : (((L.nctaid.pos c.val).x * 128 : ℕ) ||| i.val) = (L.nctaid.pos c.val).x * 128 + i.val :=
    TensorLean.Spec.ConcreteHelpers.nat_shl7_or_eq (L.nctaid.pos c.val).x i.val i.isLt
  have hlt32 : (((L.nctaid.pos c.val).x * 128 + i.val : ℕ) : ℤ) < 2 ^ 32 := by have := i.isLt; omega
  have hi_lt : i.val < 128 := i.isLt
  unfold isFa4TidxTerm at ht
  split at ht
  · -- or.{b,w32}
    simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at ht
    rcases ht with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq, reduceCtorEq]
      rw [hb1, hb2, hor]; exact Int.emod_eq_of_lt (by omega) hlt32
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq, reduceCtorEq]
      rw [hb2, hb1, Nat.or_comm, hor]; exact Int.emod_eq_of_lt (by omega) hlt32
  · -- add.{s,w32}
    simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at ht
    rcases ht with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, toSigned, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq]
      split_ifs <;> omega
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, toSigned, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq]
      split_ifs <;> omega
  · -- add.{u,w32}
    simp only [Bool.or_eq_true, Bool.and_eq_true, symTermEq_iff] at ht
    rcases ht with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, reduceCtorEq, ↓reduceIte,
        Width.bits, Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
    · rw [SymTerm.evalVal, hshl]
      simp only [SymTerm.evalVal, htid, Fn2.evalVal, Fn2.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn2.eval, IBin.eval, ITy.read, reduceCtorEq, ↓reduceIte,
        Width.bits, Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
  · -- madLo.{s,w32}
    simp only [Bool.and_eq_true, Bool.or_eq_true, symTermEq_iff] at ht
    obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩⟩ := ht
    · simp only [SymTerm.evalVal, hctaid, htid, Fn3.evalVal, Fn3.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn3.eval, ITy.read, ↓reduceIte, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
    · simp only [SymTerm.evalVal, hctaid, htid, Fn3.evalVal, Fn3.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn3.eval, ITy.read, ↓reduceIte, Width.bits,
        Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
  · -- madLo.{u,w32}
    simp only [Bool.and_eq_true, Bool.or_eq_true, symTermEq_iff] at ht
    obtain ⟨rfl, ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩⟩ := ht
    · simp only [SymTerm.evalVal, hctaid, htid, Fn3.evalVal, Fn3.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn3.eval, ITy.read, reduceCtorEq, ↓reduceIte,
        Width.bits, Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
    · simp only [SymTerm.evalVal, hctaid, htid, Fn3.evalVal, Fn3.isData, Bool.false_eq_true,
        Option.bind_eq_bind, Option.bind_some, Fn3.eval, ITy.read, reduceCtorEq, ↓reduceIte,
        Width.bits, Option.map_some, Option.some.injEq, Val.int.injEq]
      omega
  · cases ht

/-- Evaluate any OOB guard matched by `isOobGuardTerm` in `gridEnvV L 128 c i`. -/
theorem evalVal_isOobGuardTerm {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {nT tidT g : SymTerm} {N tidIdx : ℕ}
    (h : isOobGuardTerm nT tidT g = true)
    (hn : nT.evalVal envV M₀ = some (.int N))
    (htid : tidT.evalVal envV M₀ = some (.int tidIdx))
    (hN : N < 2 ^ 31) (htid31 : tidIdx < 2 ^ 31) :
    g.evalVal envV M₀ = some (.int (if N ≤ tidIdx then 1 else 0)) := by
  unfold isOobGuardTerm at h
  split at h
  all_goals try cases h
  all_goals (
    simp only [Bool.and_eq_true, symTermEq_iff] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [SymTerm.evalVal, hn, htid, Fn2.evalVal, Fn2.isData, Fn1.evalVal, Fn1.isData,
      Bool.false_eq_true, ↓reduceIte, Option.bind_eq_bind, Option.bind_some, Fn2.eval, Fn1.eval,
      toSigned_w32_of_lt (by omega) (by omega : (N : ℤ) < 2 ^ 31),
      toSigned_w32_of_lt (by omega) (by omega : (tidIdx : ℤ) < 2 ^ 31),
      Cmp.eval, Option.map_some, Option.some.injEq, Val.int.injEq]
    by_cases hc : N ≤ tidIdx
    · have : ¬(tidIdx < N) := by omega
      simp [hc, this, ge_iff_le, gt_iff_lt]
    · have : tidIdx < N := by omega
      simp [hc, this, ge_iff_le, gt_iff_lt])

/-- Helper: integer valuation for `pureExecBlock` (maps our 8 loop/block variables, `none` on `initReg`). -/
def mkBlockEnv (cuBase outBase : ℤ) (B1 tidIdx hi lo res : ℕ) (cuV : ℤ) : Var → Option ℤ
  | .iterStart 0 1 0 => some cuBase
  | .iterStart 0 1 1 => some outBase
  | .iterStart 0 0 0 => some (B1 : ℤ)
  | .iterStart 0 0 1 => some (tidIdx : ℤ)
  | .iterStart 0 0 2 => some (hi : ℤ)
  | .iterStart 0 0 3 => some (lo : ℤ)
  | .iterStart 0 0 4 => some (res : ℤ)
  | .memRead 0 0     => some cuV
  | _                => none

private theorem mkBlockEnv_initReg (cuBase outBase : ℤ) (B1 tidIdx hi lo res : ℕ) (cuV : ℤ)
    (c i : Nat) : mkBlockEnv cuBase outBase B1 tidIdx hi lo res cuV (.initReg c i) = none := rfl

/-- Helper: `DescribesVal` of `evalPureRegs env (mkPureRegs bs)` from individual `ReadsVal` facts. -/
private theorem describesVal_evalPureRegs_mkPureRegs {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    (hinitV : ∀ c i, envV (.initReg c i) = none)
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {bs : List (Ty × Nat × SymTerm)} {rf : RegFile 𝕜}
    (h : ∀ τ k z, ((mkPureRegs bs).get τ k).eval env = some z →
      ReadsVal envV M₀ τ (.const z) (rf.get ⟨k⟩)) :
    (evalPureRegs env (mkPureRegs bs)).DescribesVal envV M₀ rf := by
  intro τ k
  rw [evalPureRegs_get env hinit]
  cases hv : ((mkPureRegs bs).get τ k).eval env with
  | none => exact readsVal_initReg hinitV τ (tyCode τ) k (rf.get ⟨k⟩)
  | some z => exact h τ k z hv

private theorem mkPureRegs_base (bs : List (Ty × Nat × SymTerm)) :
    (mkPureRegs bs).base = .const 0 := by
  unfold mkPureRegs
  have go : ∀ (l : List (Ty × Nat × SymTerm)) (pr : PureRegs), pr.base = .const 0 →
      (l.foldl (fun p (x : Ty × Nat × SymTerm) => p.set x.1 x.2.1 x.2.2) pr).base = .const 0 := by
    intro l
    induction l with
    | nil => intro pr hb; exact hb
    | cons x rest ih => intro pr hb; exact ih _ hb
  exact go bs initPureRegs0 rfl

private theorem pureRegs_get_set_eq (pr : PureRegs) (τ : Ty) (i : Nat) (v : SymTerm) :
    (pr.set τ i v).get τ i = v := by
  simp [PureRegs.get, PureRegs.set, lookup_assocSet]

private theorem pureRegs_get_set_ne (pr : PureRegs) {τ τ' : Ty} {i j : Nat} (v : SymTerm)
    (hne : tyCode τ' ≠ tyCode τ ∨ j ≠ i) :
    (pr.set τ i v).get τ' j = pr.get τ' j := by
  simp only [PureRegs.get, PureRegs.set, lookup_assocSet]
  have h : ((tyCode τ', j) == (tyCode τ, i)) = false := by
    rw [beq_eq_false_iff_ne]
    intro heq
    rcases Prod.mk.inj heq with ⟨h1, h2⟩
    rcases hne with hne | hne <;> contradiction
  simp [h]

private theorem symTerm_mk1_pnot_eq (x : SymTerm) :
    SymTerm.mk1 .pnot x =
      match x with
      | .const w => .const (1 - w)
      | .unknown => .unknown
      | _ => .app1 .pnot x := by
  cases x with
  | const w => simp [SymTerm.mk1, Fn1.eval]
  | unknown => rfl
  | var _ => rfl
  | app1 g _ => cases g <;> simp [SymTerm.mk1, SymTerm.laneHalf, SymTerm.truncOfZext]
  | app2 g _ _ =>
    cases g <;> try rfl
    · rename_i op _; cases op <;> rfl
    · simp [SymTerm.mk1, SymTerm.laneHalf]
  | app3 g _ _ _ =>
    cases g <;> try rfl
    · simp [SymTerm.mk1, SymTerm.laneHalf]

private theorem evalPureRegs_guard_eq {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {env : Var → Option ℤ} (hinit : ∀ c i, env (.initReg c i) = none)
    {pr : PureRegs} {g : Guard} {b : Bool}
    (hg : (pr.guard g).eval env = some (if b then 1 else 0)) :
    ((evalPureRegs env pr).guard g).evalVal envV M₀ = some (.int (if b then 1 else 0)) := by
  simp only [SymRegs.guard, evalPureRegs_get env hinit]
  simp only [PureRegs.guard] at hg
  cases hneg : g.neg with
  | false =>
    simp only [hneg, Bool.false_eq_true, ↓reduceIte] at hg ⊢
    rw [hg]; rfl
  | true =>
    simp only [hneg, ↓reduceIte, pureMk1_eq, symTerm_mk1_pnot_eq] at hg ⊢
    cases hp : pr.get .pred g.pred.idx with
    | const w =>
      rw [hp] at hg
      simp only [SymTerm.eval, Option.some.injEq] at hg
      simp [SymTerm.eval, SymTerm.evalVal, hg]
    | unknown =>
      rw [hp] at hg; simp [SymTerm.eval] at hg
    | var _ | app1 _ _ | app2 _ _ _ | app3 _ _ _ _ =>
      rw [hp] at hg
      conv at hg => lhs; unfold SymTerm.eval
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hg
      obtain ⟨z, hz, hfn⟩ := hg
      rw [hz]
      simp only [Fn1.evalIn, Fn1.eval, Option.some.injEq] at hfn
      simp [SymTerm.evalVal, hfn]

/-- A statement whose head instruction is pure (not `.ret`, no global store, not `.ite`), so
its `SymStmt` derivation admits unconditional pre-condition weakening (`symStmt_weakenPre`). -/
private def stmtHeadPure : Stmt → Prop
  | .skip => True
  | .instr gi => gi.instr ≠ .ret ∧ gi.instr.mayWriteGlobal = false
  | .seq s₁ _ => stmtHeadPure s₁
  | .doWhile b _ => stmtHeadPure b
  | .ite _ _ _ => False

private theorem stmtHeadPure_of_pureExecBlock {st₀ st₁ : BlockState} {s : Stmt}
    (h : pureExecBlock st₀ s = some st₁) (hst : st₁.st = none) : stmtHeadPure s := by
  induction s generalizing st₀ st₁ with
  | skip => trivial
  | seq s₁ s₂ ih₁ _ =>
    simp only [pureExecBlock, Option.bind_eq_some_iff] at h
    obtain ⟨sm, h1, h2⟩ := h
    have hsm_st : sm.st = none := by
      cases h' : sm.st with
      | none => rfl
      | some p => rw [pureExecBlock_st_mono h2 h'] at hst; cases hst
    exact ih₁ h1 hsm_st
  | ite _ _ _ | doWhile _ _ => simp [pureExecBlock] at h
  | instr gi =>
    rcases gi with ⟨gd, ins, site, ord, str, scp⟩
    cases gd with
    | some _ => simp [pureExecBlock] at h
    | none =>
      dsimp only [stmtHeadPure]
      cases ins <;>
        first
        | (simp [pureExecBlock] at h; done)
        | (exact ⟨by intro hc; simp at hc, rfl⟩)
        | (rename_i sp t w a v
           cases sp with
           | global =>
             cases w with
             | w32 =>
               simp only [pureExecBlock] at h
               split_ifs at h
               cases a <;> (try simp at h)
               all_goals (cases h; cases hst)
             | _ => simp [pureExecBlock] at h
           | _ => simp [pureExecBlock] at h)

private theorem symStmt_weakenPre {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} {R_env : Nat → Width → Prop} {r₀ r₁ r₂ : SymRegs} {s : Stmt}
    {ws : List SymGlobalWrite} {e : Bool}
    (hpure : stmtHeadPure s)
    (hbase : r₁.base = r₀.base)
    (hpre : ∀ rf, r₀.DescribesVal envV M₀ rf → r₁.DescribesVal envV M₀ rf)
    (hs : SymStmt L tid envV M₀ R_env r₁ s r₂ ws e) :
    SymStmt L tid envV M₀ R_env r₀ s r₂ ws e := by
  induction hs generalizing r₀ with
  | skip _ => exact .weaken hbase hpre (.skip r₀)
  | instr_pure hnbra hng hbase_eq hexec =>
    exact .instr_pure hnbra hng (hbase_eq.trans hbase) fun th th' sh sh' hr hbase' hstat hreads hge =>
      hexec th th' sh sh' (hpre _ hr) (by simpa [SymRegs.BaseReadsVal, hbase] using hbase') hstat hreads hge
  | instr_ret hret => exact absurd hret hpure.1
  | instr_st hgi hsp _ _ _ =>
    have hwg := hpure.2
    rw [hgi] at hwg
    rcases hsp with rfl | rfl <;> cases hwg
  | instr_stv hgi hsp _ _ _ =>
    have hwg := hpure.2
    rw [hgi] at hwg
    rcases hsp with rfl | rfl <;> cases hwg
  | seq hne _ h2 ih1 _ =>
    exact .seq hne (ih1 hpure hbase hpre) h2
  | ite_true _ _ _ => exact False.elim hpure
  | ite_false _ _ _ => exact False.elim hpure
  | ite_merge _ _ _ _ _ _ _ _ _ _ => exact False.elim hpure
  | doWhile_base hg _ ih1 =>
    exact .doWhile_base hg (ih1 hpure hbase hpre)
  | doWhile_step hg _ h2 ih1 _ =>
    exact .doWhile_step hg (ih1 hpure hbase hpre) h2
  | weaken hbase' hpost _ ih1 =>
    exact .weaken hbase' hpost (ih1 hpure hbase hpre)

private theorem evalPureRegs_congr {env₀ env₁ : Var → Option ℤ} {pr : PureRegs}
    (h : ∀ kv ∈ pr.entries, kv.2.eval env₀ = kv.2.eval env₁) :
    evalPureRegs env₀ pr = evalPureRegs env₁ pr := by
  unfold evalPureRegs
  congr 1
  generalize pr.entries = l at h ⊢
  induction l with
  | nil => rfl
  | cons kv rest ih =>
    simp only [List.foldr_cons]
    rw [h kv (by simp), ih (fun x hx => h x (by simp [hx]))]

/-- Canonical loop-state `PureRegs` (parameterized by `cfg : Fa4Regs`). -/
def loopPureRegs (cfg : Fa4Regs) : PureRegs :=
  mkPureRegs [(B64, cfg.rdCu, vCuBase), (B64, cfg.rdOut, vOutBase),
              (B32, cfg.rTid, vTid), (B32, cfg.rHi, vHi), (B32, cfg.rLo, vLo)]

/-- Canonical epilogue `PureRegs` (parameterized by `cfg : Fa4Regs`). -/
def epiPureRegs (cfg : Fa4Regs) : PureRegs :=
  mkPureRegs [(B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, vRes)]

/-- **One Iteration of ANY Register-Allocated, Reordered Binary-Search Loop Body** (via `pureExecBlock_sound`). -/
theorem symStmt_loopBody_step {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} (hinitV : ∀ c i, envV (.initReg c i) = none)
    {cfg : Fa4Regs} {cuBase outBase : ℤ} {B tidIdx lo hi : ℕ}
    {cu : ℕ → ℤ} {sLoopBody : Stmt} {stOut : BlockState} {addrT : SymTerm}
    (hrd_ne : cfg.rdCu ≠ cfg.rdOut)
    (hhi_lo : cfg.rHi ≠ cfg.rLo) (hhi_tid : cfg.rHi ≠ cfg.rTid) (hlo_tid : cfg.rLo ≠ cfg.rTid)
    (hpe : pureExecBlock { regs := loopPureRegs cfg } sLoopBody = some stOut)
    (hst : stOut.st = none)
    (hld : stOut.ldAddr = some addrT)
    (haddr : isCuLoadAddrTerm vCuBase vHi vLo addrT = true)
    (hcu_eq : stOut.regs.get B64 cfg.rdCu = vCuBase)
    (hout_eq : stOut.regs.get B64 cfg.rdOut = vOutBase)
    (htid_eq : stOut.regs.get B32 cfg.rTid = vTid)
    (hupd : isBinSearchUpdateTerm vHi vLo vTid vCuVal
      (stOut.regs.get B32 cfg.rHi) (stOut.regs.get B32 cfg.rLo) = true)
    (hcond : isLoopCondTerm (stOut.regs.get B32 cfg.rHi) (stOut.regs.get B32 cfg.rLo)
      (stOut.regs.guard cfg.gLoop) = true)
    (hlo : lo < hi) (hhi : hi ≤ B) (h2B : 2 * B ≤ 2 ^ 31)
    (htid : tidIdx < 2 ^ 31)
    (hcu0 : 0 ≤ cuBase) (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31) :
    let mid := lo + (hi - lo) / 2
    let lo' := if cu (mid + 1) ≤ (tidIdx : ℤ) then mid + 1 else lo
    let hi' := if cu (mid + 1) ≤ (tidIdx : ℤ) then hi else mid
    let env := mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 (cu (mid + 1))
    SymStmt L tid envV M₀ (cuReadSet cuBase B)
      (evalPureRegs env (loopPureRegs cfg)) sLoopBody (evalPureRegs env stOut.regs)
      [] false ∧
    ((evalPureRegs env stOut.regs).guard cfg.gLoop).evalVal envV M₀ =
      some (.int (if lo' < hi' then 1 else 0)) ∧
    ∀ rf, (evalPureRegs env stOut.regs).DescribesVal envV M₀ rf →
      (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx hi' lo' 0 0) (loopPureRegs cfg)).DescribesVal envV M₀ rf ∧
      (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 lo' 0) (epiPureRegs cfg)).DescribesVal envV M₀ rf := by
  dsimp only
  set mid : ℕ := lo + (hi - lo) / 2
  set lo' : ℕ := if cu (mid + 1) ≤ (tidIdx : ℤ) then mid + 1 else lo
  set hi' : ℕ := if cu (mid + 1) ≤ (tidIdx : ℤ) then hi else mid
  set env := mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 (cu (mid + 1))
  let bMid1 : Fin (B + 1) := ⟨mid + 1, by omega⟩
  obtain ⟨hld_mid, hcu_lo, hcu_hi⟩ := hcu_ld bMid1
  change 0 ≤ cu (mid + 1) at hcu_lo
  change cu (mid + 1) < 2 ^ 31 at hcu_hi
  have hcu_b := hcu_bound bMid1
  have hbound : cuBase + ((mid + 1 : ℕ) : ℤ) * 4 < 2 ^ 64 := by
    have : (bMid1.val : ℤ) = (mid + 1 : ℕ) := by simp [bMid1]
    omega
  have haddr_ev : addrT.eval env = some (cuBase + ((mid + 1 : ℕ) : ℤ) * 4) :=
    eval_isCuLoadAddrTerm haddr rfl rfl rfl hlo (by omega) hcu0 hbound
  have hsym := pureExecBlock_sound (L := L) (tid := tid) (envV := envV) (M₀ := M₀)
    (R_env := cuReadSet cuBase B) hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _)
    hpe ⟨0, mkPureRegs_base _⟩
    (fun aT _ haT => by
      rw [hld, Option.some.injEq] at haT; subst haT
      refine ⟨cuBase + ((mid + 1 : ℕ) : ℤ) * 4, cu (mid + 1), haddr_ev, by omega,
        ⟨rfl, bMid1, by simp [bMid1]; omega⟩,
        by simpa [bMid1] using hld_mid, hcu_lo, by simp [Width.bits]; omega, rfl⟩)
    (fun _ _ _ hst' => by rw [hst] at hst'; cases hst')
  have hbw : blockWrites env { regs := loopPureRegs cfg } stOut = [] := by
    simp [blockWrites, hst]
  rw [hbw] at hsym
  obtain ⟨hhi'_ev, hlo'_ev⟩ := eval_isBinSearchUpdateTerm (env := env) (lo := lo) (hi := hi) (tidIdx := tidIdx)
    (cuV := cu (mid + 1)) hupd rfl rfl rfl rfl hlo (by omega) (by omega) hcu_lo hcu_hi
  have hhi'_lt : (hi' : ℤ) < 2 ^ 31 := by dsimp only [hi']; split_ifs <;> omega
  have hlo'_lt : (lo' : ℤ) < 2 ^ 31 := by dsimp only [lo']; split_ifs <;> omega
  have hcond_ev : (stOut.regs.guard cfg.gLoop).eval env = some (if lo' < hi' then 1 else 0) :=
    eval_isLoopCondTerm hcond hhi'_ev hlo'_ev hhi'_lt hlo'_lt
  have hg_ev : ((evalPureRegs env stOut.regs).guard cfg.gLoop).evalVal envV M₀ =
      some (.int (if lo' < hi' then 1 else 0)) := by
    have h1 := evalPureRegs_guard_eq (envV := envV) (M₀ := M₀)
      (mkBlockEnv_initReg _ _ _ _ _ _ _ _) (b := decide (lo' < hi')) (by
        by_cases hlt' : lo' < hi' <;> simpa [hlt'] using hcond_ev)
    by_cases hlt' : lo' < hi' <;> simpa [hlt'] using h1
  refine ⟨hsym, by simpa using hg_ev, fun rf hrf => ⟨?_, ?_⟩⟩
  · refine describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => ?_
    -- Extract the 5 live registers from `hrf`
    have hget_cu : ReadsVal envV M₀ B64 (.const cuBase) (rf.get ⟨cfg.rdCu⟩) := by
      have h1 := hrf B64 cfg.rdCu
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hcu_eq] at h1
    have hget_out : ReadsVal envV M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
      have h1 := hrf B64 cfg.rdOut
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hout_eq] at h1
    have hget_tid : ReadsVal envV M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
      have h1 := hrf B32 cfg.rTid
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), htid_eq] at h1
    have hget_hi : ReadsVal envV M₀ B32 (.const (hi' : ℤ)) (rf.get ⟨cfg.rHi⟩) := by
      have h1 := hrf B32 cfg.rHi
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hhi'_ev] at h1
    have hget_lo : ReadsVal envV M₀ B32 (.const (lo' : ℤ)) (rf.get ⟨cfg.rLo⟩) := by
      have h1 := hrf B32 cfg.rLo
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hlo'_ev] at h1
    unfold loopPureRegs mkPureRegs at hz
    simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
    by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
    · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vLo, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
      subst hz; exact hget_lo
    · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
      by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rHi)
      · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vHi, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
        subst hz; exact hget_hi
      · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
        by_cases h3 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
        · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
          subst hz; exact hget_tid
        · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hz
          by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
          · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyCode_inj_local hτ
            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
            subst hz; exact hget_out
          · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hz
            by_cases h5 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
            · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyCode_inj_local hτ
              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
              subst hz; exact hget_cu
            · simp [h5, List.lookup, SymTerm.eval, mkBlockEnv] at hz
  · refine describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => ?_
    have hget_out : ReadsVal envV M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
      have h1 := hrf B64 cfg.rdOut
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hout_eq] at h1
    have hget_tid : ReadsVal envV M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
      have h1 := hrf B32 cfg.rTid
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), htid_eq] at h1
    have hget_lo : ReadsVal envV M₀ B32 (.const (lo' : ℤ)) (rf.get ⟨cfg.rLo⟩) := by
      have h1 := hrf B32 cfg.rLo
      rwa [evalPureRegs_get env (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hlo'_ev] at h1
    unfold epiPureRegs mkPureRegs at hz
    simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
    by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
    · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vRes, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
      subst hz; exact hget_lo
    · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
      by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
      · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
        subst hz; exact hget_tid
      · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
        by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
        · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, mkBlockEnv, Option.some.injEq] at hz
          subst hz; exact hget_out
        · simp [h3, List.lookup, SymTerm.eval, mkBlockEnv] at hz

/-- **Strong-Induction `.doWhile` Soundness** (completely register-invariant). -/
theorem symStmt_binSearch_doWhile {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)}
    {M₀ : Mem 𝕜} (hinitV : ∀ c i, envV (.initReg c i) = none)
    {cfg : Fa4Regs} {cuBase outBase : ℤ} {B tidIdx : ℕ}
    {cu : ℕ → ℤ} {sLoopBody : Stmt} {stOut : BlockState} {addrT : SymTerm}
    (hrd_ne : cfg.rdCu ≠ cfg.rdOut)
    (hhi_lo : cfg.rHi ≠ cfg.rLo) (hhi_tid : cfg.rHi ≠ cfg.rTid) (hlo_tid : cfg.rLo ≠ cfg.rTid)
    (hpe : pureExecBlock { regs := loopPureRegs cfg } sLoopBody = some stOut)
    (hst : stOut.st = none)
    (hld : stOut.ldAddr = some addrT)
    (haddr : isCuLoadAddrTerm vCuBase vHi vLo addrT = true)
    (hcu_eq : stOut.regs.get B64 cfg.rdCu = vCuBase)
    (hout_eq : stOut.regs.get B64 cfg.rdOut = vOutBase)
    (htid_eq : stOut.regs.get B32 cfg.rTid = vTid)
    (hupd : isBinSearchUpdateTerm vHi vLo vTid vCuVal
      (stOut.regs.get B32 cfg.rHi) (stOut.regs.get B32 cfg.rLo) = true)
    (hcond : isLoopCondTerm (stOut.regs.get B32 cfg.rHi) (stOut.regs.get B32 cfg.rLo)
      (stOut.regs.guard cfg.gLoop) = true)
    (h2B : 2 * B ≤ 2 ^ 31) (htid : tidIdx < 2 ^ 31)
    (hcu0 : 0 ≤ cuBase) (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31) :
    ∀ (lo hi : ℕ), lo < hi → hi ≤ B →
      SymStmt L tid envV M₀ (cuReadSet cuBase B)
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 0) (loopPureRegs cfg))
        (.doWhile sLoopBody cfg.gLoop)
        (evalPureRegs (mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0
          (TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo hi) 0) (epiPureRegs cfg))
        [] false := by
  intro lo hi hlo hhi
  induction hlen : hi - lo using Nat.strong_induction_on generalizing lo hi with
  | h k ih =>
    obtain ⟨hstep0, hguard, hweak⟩ := symStmt_loopBody_step (L := L) (tid := tid) (envV := envV)
      (M₀ := M₀) hinitV hrd_ne hhi_lo hhi_tid hlo_tid hpe hst hld haddr hcu_eq hout_eq htid_eq
      hupd hcond hlo hhi h2B htid hcu0 hcu_bound hcu_ld
    set mid := lo + (hi - lo) / 2
    set lo' := if cu (mid + 1) ≤ (tidIdx : ℤ) then mid + 1 else lo
    set hi' := if cu (mid + 1) ≤ (tidIdx : ℤ) then hi else mid
    set env0 := mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 0
    set env1 := mkBlockEnv cuBase outBase (B + 1) tidIdx hi lo 0 (cu (mid + 1))
    -- Note `loopPureRegs cfg` does not mention `.memRead 0 0`, so `evalPureRegs env0 = evalPureRegs env1`!
    have hpre_eq : evalPureRegs env0 (loopPureRegs cfg) = evalPureRegs env1 (loopPureRegs cfg) := by
      refine evalPureRegs_congr fun kv hkv => ?_
      have hmem : kv.2 ∈ [vCuBase, vOutBase, vTid, vHi, vLo] := by
        have hsub : ∀ (l : List (RegKey × SymTerm)) (k : RegKey) (v : SymTerm) (x : RegKey × SymTerm),
            x ∈ assocSet l k v → x.2 = v ∨ x ∈ l := by
          intro l k v x hx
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
        unfold loopPureRegs mkPureRegs at hkv
        simp only [List.foldl_cons, List.foldl_nil, PureRegs.set, initPureRegs0] at hkv
        rcases hsub _ _ _ _ hkv with h1 | h1
        · simp [h1]
        · rcases hsub _ _ _ _ h1 with h2 | h2
          · simp [h2]
          · rcases hsub _ _ _ _ h2 with h3 | h3
            · simp [h3]
            · rcases hsub _ _ _ _ h3 with h4 | h4
              · simp [h4]
              · rcases hsub _ _ _ _ h4 with h5 | h5
                · simp [h5]
                · cases h5
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with h | h | h | h | h <;> rw [h] <;> rfl
    rw [← hpre_eq] at hstep0
    have hbs_unfold : TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo hi =
        TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo' hi' := by
      conv_lhs => unfold TensorLean.Loop.binSearch
      simp only [hlo, ↓reduceDIte]
      by_cases hc : cu (mid + 1) ≤ (tidIdx : ℤ) <;> simp [hc, lo', hi', mid]
    rw [hbs_unfold]
    have hbase_st : (evalPureRegs env1 stOut.regs).base = .const 0 := by
      rw [evalPureRegs_base, pureExecBlock_base hpe]; exact mkPureRegs_base _
    by_cases hlt' : lo' < hi'
    · have hguard' : ((evalPureRegs env1 stOut.regs).guard cfg.gLoop).evalVal envV M₀ = some (.int 1) := by
        simpa [hlt'] using hguard
      have hdrop : hi' - lo' < k := by dsimp only [lo', hi', mid]; split_ifs <;> omega
      have hhi'B : hi' ≤ B := by dsimp only [hi', mid]; split_ifs <;> omega
      have hrest0 := ih (hi' - lo') hdrop lo' hi' hlt' hhi'B rfl
      have hpure_dw : stmtHeadPure (.doWhile sLoopBody cfg.gLoop) :=
        show stmtHeadPure sLoopBody from stmtHeadPure_of_pureExecBlock hpe hst
      have hrest := symStmt_weakenPre hpure_dw
        (by rw [evalPureRegs_base, hbase_st]; exact mkPureRegs_base _)
        (fun rf hrf => (hweak rf hrf).1) hrest0
      simpa using SymStmt.doWhile_step hguard' hstep0 hrest
    · have hguard' : ((evalPureRegs env1 stOut.regs).guard cfg.gLoop).evalVal envV M₀ = some (.int 0) := by
        simpa [hlt'] using hguard
      have hbs_base : TensorLean.Loop.binSearch cu (tidIdx : ℤ) lo' hi' = lo' := by
        unfold TensorLean.Loop.binSearch; simp [hlt']
      rw [hbs_base]
      have hdw := SymStmt.doWhile_base hguard' hstep0
      refine .weaken (by rw [evalPureRegs_base, hbase_st]; exact mkPureRegs_base _) ?_ hdw
      intro rf hrf
      exact (hweak rf hrf).2

/-- Per-thread symbolic write list for FA4 `CuBlocksToBatchKernel`. -/
def fa4ThreadWrites (L : Launch 𝕜) (B N : ℕ) (cu : ℕ → ℤ) (outBase : ℤ)
    (c : Fin L.nctaid.size) (i : Fin 128) : List SymGlobalWrite :=
  let tidIdx := (L.nctaid.pos c.val).x * 128 + i.val
  if tidIdx < N then
    [⟨.const 1, .const (outBase + (tidIdx : ℤ) * 4), .w32,
      .const (TensorLean.Loop.binSearch cu (tidIdx : ℤ) 0 B : ℤ)⟩]
  else []

/-- **Full-Body Register-Invariant `SymStmt` Soundness for FA4 `CuBlocksToBatchKernel`**. -/
theorem symStmt_fa4BinSearch_body {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt}
    {B N : ℕ} {cu : ℕ → ℤ} {cuBase outBase : ℤ}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits ⟨128, 1, 1⟩ L)
    (hntidE : E.ntid = 128)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hchk : checkFa4BinSearchBody ps body = true)
    (hp0  : L.param.load 0 .w64 = some (.int cuBase))
    (hp8  : L.param.load 8 .w32 = some (.int ((B + 1 : ℕ) : ℤ)))
    (hp16 : L.param.load 16 .w64 = some (.int outBase))
    (hp24 : L.param.load 24 .w32 = some (.int (N : ℤ)))
    (h2B  : 2 * B ≤ 2 ^ 31) (hB1_lt : B + 1 < 2 ^ 31)
    (hN_lt : N < 2 ^ 31) (hgx : L.nctaid.x = (N + 127) / 128)
    (hcu0 : 0 ≤ cuBase) (hcu_bound : ∀ b : Fin (B + 1), cuBase + (b.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (hcu_ld : ∀ b : Fin (B + 1),
      M₀.load (cuBase + (b.val : ℤ) * 4).toNat .w32 = some (.int (cu b.val)) ∧
      0 ≤ cu b.val ∧ cu b.val < 2 ^ 31)
    (hout0 : 0 ≤ outBase) (hout_bound : ∀ n : Fin N, outBase + (n.val : ℤ) * 4 + 4 ≤ 2 ^ 64)
    (c : Fin L.nctaid.size) (i : Fin 128) :
    ∃ rFin, SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
      initPureRegs0.toSymRegs body rFin (fa4ThreadWrites L B N cu outBase c i) true := by
  have hinitV : ∀ code idx, (gridEnvV L 128 c i) (.initReg code idx) = none := fun _ _ => rfl
  unfold checkFa4BinSearchBody at hchk
  cases hinf : inferFa4Regs ps body with
  | none => rw [hinf] at hchk; cases hchk
  | some cfg =>
    rw [hinf] at hchk
    clear hinf
    dsimp only [checkFa4WithRegs] at hchk
    split at hchk
    · rename_i sPrefix gOob sInnerPre gEmpty sLoopInit sLoopBody gLoop sEpilogue sRet
      simp only [Bool.and_eq_true, guardEq_iff, beq_iff_eq, bne_iff_ne] at hchk
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hrd_ne⟩, hhi_lo⟩, hhi_tid⟩, hlo_tid⟩,
        hcu_tid⟩, hcu_lo⟩, hRet⟩, hPref⟩, hIP⟩, hLI⟩, hLB⟩, hEpi⟩ := hchk
      -- 1. Unpack prefix `pureExecStmt`
      cases hpe : pureExecStmt ⟨128, 1, 1⟩ ps initPureRegs0 sPrefix with
      | none => rw [hpe] at hPref; cases hPref
      | some res =>
        rw [hpe] at hPref
        simp only [Bool.and_eq_true, List.isEmpty_iff, Bool.not_eq_true', symTermEq_iff] at hPref
        obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hw_nil, hr_nil⟩, hstv_nil⟩, hite_nil⟩, hex_f⟩,
          h_rCuS⟩, h_rdCu⟩, h_rdOut⟩, h_rTid⟩, h_gOob⟩ := hPref
        let iE : Fin E.ntid := ⟨i.val, by rw [hntidE]; exact i.isLt⟩
        have henv_eq : gridEnvV L E.ntid c iE = gridEnvV L 128 c i := by
          funext v; simp [gridEnvV, threadEnv, iE]
        have hsym_pre0 := pureExecStmt_sound (M₀ := M₀) hps hL hcluster (by decide) (by decide) (by decide) (by decide)
          c iE hpe
          (fun a w hr => by rw [hr_nil] at hr; obtain ⟨sr, hm, _⟩ := hr; cases hm)
          (fun b hb => by rw [hstv_nil] at hb; cases hb)
          (fun g hg => by rw [hite_nil] at hg; cases hg)
        rw [henv_eq, hw_nil, hex_f] at hsym_pre0
        have hsym_pre : SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
            initPureRegs0.toSymRegs sPrefix res.regs.toSymRegs [] false :=
          symStmt_mono_reads (fun _ _ hr => by rw [hr_nil] at hr; obtain ⟨sr, hm, _⟩ := hr; cases hm) hsym_pre0
        have hcx_lt_gx : (L.nctaid.pos c.val).x < L.nctaid.x := by
          have hpos : L.nctaid.x > 0 := by
            by_contra! h
            have hc := c.isLt
            simp [Dim3.size, Nat.eq_zero_of_le_zero h] at hc
          exact Nat.mod_lt _ hpos
        have hcx_lt24 : (L.nctaid.pos c.val).x < 2 ^ 24 := by omega
        set tidIdx : ℕ := (L.nctaid.pos c.val).x * 128 + i.val
        have htid_lt31 : tidIdx < 2 ^ 31 := by have := i.isLt; omega
        have htidx_ev := evalVal_isFa4TidxTerm (M₀ := M₀) h_rTid hcluster c i hcx_lt24
        have hp0_ev : (SymTerm.var (.param 0 .w64)).evalVal (gridEnvV L 128 c i) M₀ = some (.int cuBase) := by
          simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp0
        have hp8_ev : (SymTerm.var (.param 8 .w32)).evalVal (gridEnvV L 128 c i) M₀ = some (.int ((B + 1 : ℕ) : ℤ)) := by
          simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp8
        have hp16_ev : (SymTerm.var (.param 16 .w64)).evalVal (gridEnvV L 128 c i) M₀ = some (.int outBase) := by
          simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp16
        have hp24_ev : (SymTerm.var (.param 24 .w32)).evalVal (gridEnvV L 128 c i) M₀ = some (.int (N : ℤ)) := by
          simpa [SymTerm.evalVal, gridEnvV, threadEnv] using hp24
        have hgOob_ev : (res.regs.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ =
            some (.int (if N ≤ tidIdx then 1 else 0)) := by
          rw [PureRegs.toSymRegs_guard]
          exact evalVal_isOobGuardTerm h_gOob hp24_ev htidx_ev hN_lt htid_lt31
        unfold isRetStmt at hRet
        split at hRet
        swap
        · cases hRet
        · rename_i retSite retOrder retStrong retScope
          by_cases hltN : tidIdx < N
          · -- Active thread: `tidIdx < N`
            have hgOob_zero : (res.regs.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ = some (.int 0) := by
              simpa [Nat.not_le.mpr hltN] using hgOob_ev
            -- 2. Unpack `sInnerPre`
            let ipInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                                      (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid)]
            cases hpeIP : pureExecBlock { regs := ipInit } sInnerPre with
            | none => rw [hpeIP] at hIP; cases hIP
            | some stIP =>
              rw [hpeIP] at hIP
              simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hIP
              obtain ⟨⟨⟨⟨⟨⟨⟨hIP_ld, hIP_st⟩, hIP_cuS⟩, hIP_cu⟩, hIP_out⟩, hIP_tid⟩, hIP_lo⟩, hIP_g⟩ := hIP
              let envBase := mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 0 0
              have hbase_pre : res.regs.toSymRegs.base = .const 0 := by
                rw [PureRegs.toSymRegs_base, pureExecStmt_base hpe]; rfl
              have hsIP0 := pureExecBlock_sound (L := L.cta c.val) (tid := i.val)
                (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                (env := envBase)
                hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) hpeIP ⟨0, mkPureRegs_base _⟩
                (fun _ _ h => by rw [hIP_ld] at h; cases h)
                (fun _ _ _ h => by rw [hIP_st] at h; cases h)
              have hbwIP : blockWrites envBase { regs := ipInit } stIP = [] := by
                simp [blockWrites, hIP_st]
              rw [hbwIP] at hsIP0
              have hsIP : SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
                  res.regs.toSymRegs sInnerPre (evalPureRegs envBase stIP.regs) [] false := by
                refine symStmt_weakenPre (stmtHeadPure_of_pureExecBlock hpeIP hIP_st)
                  (by rw [evalPureRegs_base, mkPureRegs_base, hbase_pre]) ?_ hsIP0
                intro rf hrf
                refine describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => ?_
                have h_cuS := readsVal_to_const (Or.inl rfl) hp8_ev
                  (by simpa [PureRegs.toSymRegs_get, h_rCuS] using hrf B32 cfg.rCuShape)
                have h_cu := readsVal_to_const (Or.inr rfl) hp0_ev
                  (by simpa [PureRegs.toSymRegs_get, h_rdCu] using hrf B64 cfg.rdCu)
                have h_out := readsVal_to_const (Or.inr rfl) hp16_ev
                  (by simpa [PureRegs.toSymRegs_get, h_rdOut] using hrf B64 cfg.rdOut)
                have h_tid := readsVal_to_const (Or.inl rfl) htidx_ev
                  (by simpa [PureRegs.toSymRegs_get] using hrf B32 cfg.rTid)
                unfold ipInit mkPureRegs at hz
                simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
                by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
                  simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                  subst hz; exact h_tid
                · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
                  by_cases h2 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                  · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
                    simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                    subst hz; exact h_out
                  · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
                    by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                    · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
                      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                      subst hz; exact h_cu
                    · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hz
                      by_cases h4 : (tyCode τ, k) == (tyCode B32, cfg.rCuShape)
                      · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyCode_inj_local hτ
                        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vB1, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                        subst hz; exact h_cuS
                      · simp [h4, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hz
              have hbase_stIP : (evalPureRegs envBase stIP.regs).base = .const 0 := by
                rw [evalPureRegs_base, pureExecBlock_base hpeIP, mkPureRegs_base]
              have hgEmpty_ev : ((evalPureRegs envBase stIP.regs).guard cfg.gEmpty).evalVal (gridEnvV L 128 c i) M₀ =
                  some (.int (if B = 0 then 1 else 0)) := by
                have h1 := evalPureRegs_guard_eq (envV := gridEnvV L 128 c i) (M₀ := M₀)
                  (mkBlockEnv_initReg _ _ _ _ _ _ _ _) (b := decide (B = 0)) (by
                    have := eval_isEmptyGuardTerm hIP_g (env := envBase) rfl (by omega)
                    by_cases hB0 : B = 0 <;> simpa [hB0] using this)
                by_cases hB0 : B = 0 <;> simpa [hB0, envBase] using h1
              -- 3. Inner `.ite cfg.gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop))`
              let resVal := TensorLean.Loop.binSearch cu (tidIdx : ℤ) 0 B
              let envEpi := mkBlockEnv cuBase outBase (B + 1) tidIdx 0 0 resVal 0
              have hsym_innerIte : SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
                  (evalPureRegs envBase stIP.regs)
                  (.ite cfg.gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop)))
                  (evalPureRegs envEpi (epiPureRegs cfg)) [] false := by
                by_cases hB0 : B = 0
                · subst hB0
                  simp only [↓reduceIte] at hgEmpty_ev
                  have hres0 : resVal = 0 := by dsimp [resVal]; unfold TensorLean.Loop.binSearch; simp
                  refine .weaken (by rw [evalPureRegs_base, hbase_stIP]; exact mkPureRegs_base _) ?_
                    (.ite_true hgEmpty_ev (.skip _))
                  intro rf hrf
                  refine describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => ?_
                  have hget_out : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
                    have h1 := hrf B64 cfg.rdOut
                    rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_out] at h1
                  have hget_tid : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
                    have h1 := hrf B32 cfg.rTid
                    rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_tid] at h1
                  have hget_lo : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const 0) (rf.get ⟨cfg.rLo⟩) := by
                    have h1 := hrf B32 cfg.rLo
                    rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_lo] at h1
                  unfold epiPureRegs mkPureRegs at hz
                  simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
                  by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                  · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
                    simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vRes, SymTerm.eval, envEpi, mkBlockEnv, hres0, Option.some.injEq] at hz
                    subst hz; exact hget_lo
                  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
                    by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                    · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
                      simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envEpi, mkBlockEnv, Option.some.injEq] at hz
                      subst hz; exact hget_tid
                    · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
                      by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                      · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
                        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envEpi, mkBlockEnv, Option.some.injEq] at hz
                        subst hz; exact hget_out
                      · simp [h3, List.lookup, SymTerm.eval, envEpi, mkBlockEnv] at hz
                · have hBpos : 0 < B := by omega
                  simp only [hB0, ↓reduceIte] at hgEmpty_ev
                  -- Unpack `sLoopInit`
                  let liInit := mkPureRegs [(B32, cfg.rCuShape, vB1), (B64, cfg.rdCu, vCuBase),
                                            (B64, cfg.rdOut, vOutBase), (B32, cfg.rTid, vTid), (B32, cfg.rLo, .const 0)]
                  cases hpeLI : pureExecBlock { regs := liInit } sLoopInit with
                  | none => rw [hpeLI] at hLI; cases hLI
                  | some stLI =>
                    rw [hpeLI] at hLI
                    simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hLI
                    obtain ⟨⟨⟨⟨⟨⟨hLI_ld, hLI_st⟩, hLI_cu⟩, hLI_out⟩, hLI_tid⟩, hLI_hi⟩, hLI_lo⟩ := hLI
                    have hsLI0 := pureExecBlock_sound (L := L.cta c.val) (tid := i.val)
                      (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                      (env := envBase)
                      hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) hpeLI ⟨0, mkPureRegs_base _⟩
                      (fun _ _ h => by rw [hLI_ld] at h; cases h)
                      (fun _ _ _ h => by rw [hLI_st] at h; cases h)
                    have hbwLI : blockWrites envBase { regs := liInit } stLI = [] := by
                      simp [blockWrites, hLI_st]
                    rw [hbwLI] at hsLI0
                    have hsLI1 := symStmt_weakenPre (r₀ := evalPureRegs envBase stIP.regs)
                      (stmtHeadPure_of_pureExecBlock hpeLI hLI_st)
                      (by rw [evalPureRegs_base, mkPureRegs_base, hbase_stIP])
                      (fun rf hrf => describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => by
                        have h_cuS : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const ((B + 1 : ℕ) : ℤ)) (rf.get ⟨cfg.rCuShape⟩) := by
                          have h1 := hrf B32 cfg.rCuShape
                          rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_cuS] at h1
                        have h_cu : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const cuBase) (rf.get ⟨cfg.rdCu⟩) := by
                          have h1 := hrf B64 cfg.rdCu
                          rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_cu] at h1
                        have h_out : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
                          have h1 := hrf B64 cfg.rdOut
                          rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_out] at h1
                        have h_tid : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
                          have h1 := hrf B32 cfg.rTid
                          rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_tid] at h1
                        have h_lo : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const 0) (rf.get ⟨cfg.rLo⟩) := by
                          have h1 := hrf B32 cfg.rLo
                          rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hIP_lo] at h1
                        unfold mkPureRegs at hz
                        simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
                        by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                        · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, SymTerm.eval, Option.some.injEq] at hz
                          subst hz; exact h_lo
                        · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
                          by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                          · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                            subst hz; exact h_tid
                          · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
                            by_cases h3 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                            · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
                              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                              subst hz; exact h_out
                            · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hz
                              by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                              · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyCode_inj_local hτ
                                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                                subst hz; exact h_cu
                              · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hz
                                by_cases h5 : (tyCode τ, k) == (tyCode B32, cfg.rCuShape)
                                · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyCode_inj_local hτ
                                  simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vB1, SymTerm.eval, envBase, mkBlockEnv, Option.some.injEq] at hz
                                  subst hz; exact h_cuS
                                · simp [h5, List.lookup, SymTerm.eval, envBase, mkBlockEnv] at hz)
                      hsLI0
                    have hhi_ev : (stLI.regs.get B32 cfg.rHi).eval envBase = some (B : ℤ) :=
                      eval_isBMinusOneTerm hLI_hi rfl (by omega)
                    let envLoop0 := mkBlockEnv cuBase outBase (B + 1) tidIdx B 0 0 0
                    have hbase_stLI : (evalPureRegs envBase stLI.regs).base = .const 0 := by
                      rw [evalPureRegs_base, pureExecBlock_base hpeLI, mkPureRegs_base]
                    have hsLI : SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
                        (evalPureRegs envBase stIP.regs) sLoopInit
                        (evalPureRegs envLoop0 (loopPureRegs cfg)) [] false := by
                      refine .weaken (by rw [evalPureRegs_base, hbase_stLI]; exact mkPureRegs_base _) ?_ hsLI1
                      intro rf hrf
                      refine describesVal_evalPureRegs_mkPureRegs hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) fun τ k z hz => ?_
                      have h_cu : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const cuBase) (rf.get ⟨cfg.rdCu⟩) := by
                        have h1 := hrf B64 cfg.rdCu
                        rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hLI_cu] at h1
                      have h_out : ReadsVal (gridEnvV L 128 c i) M₀ B64 (.const outBase) (rf.get ⟨cfg.rdOut⟩) := by
                        have h1 := hrf B64 cfg.rdOut
                        rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hLI_out] at h1
                      have h_tid : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const (tidIdx : ℤ)) (rf.get ⟨cfg.rTid⟩) := by
                        have h1 := hrf B32 cfg.rTid
                        rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hLI_tid] at h1
                      have h_hi : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const (B : ℤ)) (rf.get ⟨cfg.rHi⟩) := by
                        have h1 := hrf B32 cfg.rHi
                        rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hhi_ev] at h1
                      have h_lo : ReadsVal (gridEnvV L 128 c i) M₀ B32 (.const 0) (rf.get ⟨cfg.rLo⟩) := by
                        have h1 := hrf B32 cfg.rLo
                        rwa [evalPureRegs_get envBase (mkBlockEnv_initReg _ _ _ _ _ _ _ _), hLI_lo] at h1
                      unfold loopPureRegs mkPureRegs at hz
                      simp only [List.foldl_cons, List.foldl_nil, PureRegs.get, PureRegs.set, initPureRegs0, lookup_assocSet] at hz
                      by_cases h1 : (tyCode τ, k) == (tyCode B32, cfg.rLo)
                      · rw [beq_iff_eq] at h1; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h1; cases tyCode_inj_local hτ
                        simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vLo, SymTerm.eval, envLoop0, mkBlockEnv, Option.some.injEq] at hz
                        subst hz; exact h_lo
                      · simp only [h1, Bool.false_eq_true, ↓reduceIte] at hz
                        by_cases h2 : (tyCode τ, k) == (tyCode B32, cfg.rHi)
                        · rw [beq_iff_eq] at h2; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h2; cases tyCode_inj_local hτ
                          simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vHi, SymTerm.eval, envLoop0, mkBlockEnv, Option.some.injEq] at hz
                          subst hz; exact h_hi
                        · simp only [h2, Bool.false_eq_true, ↓reduceIte] at hz
                          by_cases h3 : (tyCode τ, k) == (tyCode B32, cfg.rTid)
                          · rw [beq_iff_eq] at h3; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h3; cases tyCode_inj_local hτ
                            simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vTid, SymTerm.eval, envLoop0, mkBlockEnv, Option.some.injEq] at hz
                            subst hz; exact h_tid
                          · simp only [h3, Bool.false_eq_true, ↓reduceIte] at hz
                            by_cases h4 : (tyCode τ, k) == (tyCode B64, cfg.rdOut)
                            · rw [beq_iff_eq] at h4; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h4; cases tyCode_inj_local hτ
                              simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vOutBase, SymTerm.eval, envLoop0, mkBlockEnv, Option.some.injEq] at hz
                              subst hz; exact h_out
                            · simp only [h4, Bool.false_eq_true, ↓reduceIte] at hz
                              by_cases h5 : (tyCode τ, k) == (tyCode B64, cfg.rdCu)
                              · rw [beq_iff_eq] at h5; obtain ⟨hτ, rfl⟩ := Prod.mk.inj h5; cases tyCode_inj_local hτ
                                simp only [beq_self_eq_true, ↓reduceIte, Option.getD_some, vCuBase, SymTerm.eval, envLoop0, mkBlockEnv, Option.some.injEq] at hz
                                subst hz; exact h_cu
                              · simp [h5, List.lookup, SymTerm.eval, envLoop0, mkBlockEnv] at hz
                    -- Unpack `sLoopBody` and run `.doWhile` strong induction!
                    change (match pureExecBlock { regs := loopPureRegs cfg } sLoopBody with | some st => _ | none => false) = true at hLB
                    cases hpeLB : pureExecBlock { regs := loopPureRegs cfg } sLoopBody with
                    | none => rw [hpeLB] at hLB; cases hLB
                    | some stLB =>
                      rw [hpeLB] at hLB
                      simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, symTermEq_iff] at hLB
                      obtain ⟨⟨⟨⟨⟨⟨hLB_st, hLB_ld⟩, hLB_cu⟩, hLB_out⟩, hLB_tid⟩, hLB_upd⟩, hLB_cond⟩ := hLB
                      cases hld_opt : stLB.ldAddr with
                      | none => rw [hld_opt] at hLB_ld; cases hLB_ld
                      | some addrT =>
                        rw [hld_opt] at hLB_ld
                        dsimp only at hLB_ld
                        have hdw := symStmt_binSearch_doWhile (L := L.cta c.val) (tid := i.val)
                          (envV := gridEnvV L 128 c i) (M₀ := M₀) (outBase := outBase) hinitV
                          hrd_ne hhi_lo hhi_tid hlo_tid hpeLB hLB_st hld_opt hLB_ld
                          hLB_cu hLB_out hLB_tid hLB_upd hLB_cond
                          h2B htid_lt31 hcu0 hcu_bound hcu_ld 0 B hBpos (le_refl B)
                        exact .ite_false hgEmpty_ev (.seq (fun hc => by cases hc) hsLI hdw)
              -- 4. Unpack `sEpilogue`
              change (match pureExecBlock { regs := epiPureRegs cfg } sEpilogue with | some st => _ | none => false) = true at hEpi
              cases hpeEpi : pureExecBlock { regs := epiPureRegs cfg } sEpilogue with
              | none => rw [hpeEpi] at hEpi; cases hEpi
              | some stEpi =>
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
                  have hsEpi := pureExecBlock_sound (L := L.cta c.val) (tid := i.val)
                    (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                    (env := envEpi)
                    hinitV (mkBlockEnv_initReg _ _ _ _ _ _ _ _) hpeEpi ⟨0, mkPureRegs_base _⟩
                    (fun _ _ h => by rw [hEpi_ld] at h; cases h)
                    (fun aT vT _ hp => by
                      rw [hst_opt, Option.some.injEq, Prod.mk.injEq] at hp
                      obtain ⟨rfl, rfl⟩ := hp
                      exact ⟨by simp [hOutAddr_ev], rfl⟩)
                  have hbwEpi : blockWrites envEpi { regs := epiPureRegs cfg } stEpi =
                      [⟨.const 1, .const (outBase + (tidIdx : ℤ) * 4), .w32, .const (resVal : ℤ)⟩] := by
                    simp [blockWrites, hst_opt, hOutAddr_ev, vRes, SymTerm.eval, envEpi, mkBlockEnv]
                  rw [hbwEpi] at hsEpi
                  have hsym_inner := SymStmt.seq (fun hc => by cases hc) hsIP
                    (SymStmt.seq (fun hc => by cases hc) hsym_innerIte hsEpi)
                  have hsym_ite1 := SymStmt.ite_false (s₁ := .skip) hgOob_zero hsym_inner
                  have hsym_ret := SymStmt.instr_ret (L := L.cta c.val) (tid := i.val)
                    (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
                    (r := evalPureRegs envEpi stEpi.regs)
                    (gi := { instr := .ret, site := retSite, order := retOrder, strong := retStrong, strongScope := retScope }) rfl
                  have hsym_all := SymStmt.seq (fun hc => by cases hc) hsym_pre
                    (SymStmt.seq (fun hc => by cases hc) hsym_ite1 hsym_ret)
                  have hactive : (L.nctaid.pos c.val).x * 128 + i.val < N := hltN
                  simp only [fa4ThreadWrites, hactive, ↓reduceIte]
                  exact ⟨_, by simpa [resVal, tidIdx, Nat.cast_add, Nat.cast_mul] using hsym_all⟩
          · -- Inactive thread: `N ≤ tidIdx`
            have hgOob_one : (res.regs.toSymRegs.guard cfg.gOob).evalVal (gridEnvV L 128 c i) M₀ = some (.int 1) := by
              simpa [Nat.le_of_not_gt hltN] using hgOob_ev
            have hsym_ite1 : SymStmt (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
                res.regs.toSymRegs
                (.ite cfg.gOob .skip (.seq sInnerPre (.seq (.ite cfg.gEmpty .skip (.seq sLoopInit (.doWhile sLoopBody cfg.gLoop))) sEpilogue)))
                res.regs.toSymRegs [] false :=
              .ite_true hgOob_one (.skip res.regs.toSymRegs)
            have hsym_ret := SymStmt.instr_ret (L := L.cta c.val) (tid := i.val)
              (envV := gridEnvV L 128 c i) (M₀ := M₀) (R_env := cuReadSet cuBase B)
              (r := res.regs.toSymRegs)
              (gi := { instr := .ret, site := retSite, order := retOrder, strong := retStrong, strongScope := retScope }) rfl
            have hsym_all := SymStmt.seq (fun hc => by cases hc) hsym_pre
              (SymStmt.seq (fun hc => by cases hc) hsym_ite1 hsym_ret)
            have hinactive : ¬((L.nctaid.pos c.val).x * 128 + i.val < N) := hltN
            simp only [fa4ThreadWrites, hinactive, ↓reduceIte]
            exact ⟨_, hsym_all⟩
    · cases hchk

/-- **Master Multi-CTA `SGridStep*` Post-Memory Soundness for FA4 `CuBlocksToBatchKernel`**:
For EVERY finished multi-CTA execution `g_f` of ANY register-allocated / scheduled PTX `body`
passing `checkFa4BinSearchBody`, EVERY index `n : Fin N` in `g_f.global` holds
`Val.Agree .w32 (.int (binSearch cu n.val 0 B)) v` at `outBase + n * 4`! -/
theorem sgrid_fa4BinSearch_post_sound {E : KernelSummary} {ps : List ParamSpec}
    {L : Launch 𝕜} {M₀ : Mem 𝕜} {body : Stmt}
    {B N : ℕ} {cu : ℕ → ℤ} {cuBase outBase : ℤ}
    {regs : Fin L.nctaid.size → Fin 128 → RegFile 𝕜}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits ⟨128, 1, 1⟩ L)
    (hntidE : E.ntid = 128)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hchk : checkFa4BinSearchBody ps body = true)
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
    {g_f : SGridConfig 𝕜 L.nctaid.size 128}
    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)
    (hfin : g_f.Finished) :
    ∀ n : Fin N,
      ∃ v : Val 𝕜,
        g_f.global.rd (outBase + (n.val : ℤ) * 4).toNat = some ⟨.w32, v⟩ ∧
        Val.Agree .w32 (.int (TensorLean.Loop.binSearch cu (n.val : ℤ) 0 B : ℤ)) v := by
  let sim : ∀ (c : Fin L.nctaid.size) (i : Fin 128),
      ThreadSim (L.cta c.val) i.val (gridEnvV L 128 c i) M₀ (cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c i) body := fun c i =>
    withNoCollAsync hnc
      ((symStmt_fa4BinSearch_body hps hL hntidE hcluster hchk hp0 hp8 hp16 hp24
        h2B hB1_lt hN_lt hgx hcu0 hcu_bound hcu_ld hout0 hout_bound c i).choose_spec.toThreadSim
        (PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀))
  let aux : ∀ c : Fin L.nctaid.size,
      CTAAuxSound (L.cta c.val) (gridEnvV L 128 c) M₀ (fun _ => cuReadSet cuBase B)
        (fa4ThreadWrites L B N cu outBase c) body (sim c) := fun c =>
    ctaAuxSound_of_noCollAsync hnc fun i =>
      (symStmt_fa4BinSearch_body hps hL hntidE hcluster hchk hp0 hp8 hp16 hp24
        h2B hB1_lt hN_lt hgx hcu0 hcu_bound hcu_ld hout0 hout_bound c i).choose_spec.toThreadSim
        (PtxSem.Symbolic.Reconstruct.StmtCert.initSymRegs0_init_val hcluster c i M₀)
  have hnoClc : ∀ c loc, (aux c).localInv loc → ∀ op ∈ loc.inflight, (op matches .clcCancel ..) = false := by
    intro c loc hloc op hop
    rw [hloc] at hop; cases hop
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
  obtain ⟨_, hwrites, _⟩ := sgrid_finished_finalMem_sound_of_noClc
    sim aux hnoClc regs hdisj hM0_le8 hrsi hone hw8 hrun hfin
  intro n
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
  obtain ⟨c', i', sw', v, hsw'_mem, hsw'_w, hrun', hrd, hag⟩ :=
    hwrites c₀ i₀ sw₀ (outBase + (n.val : ℤ) * 4).toNat hsw₀_mem hrun₀
  simp only [fa4ThreadWrites] at hsw'_mem
  split at hsw'_mem <;> simp only [List.mem_singleton, List.not_mem_nil] at hsw'_mem
  · subst sw'
    have ha := hrun'.2.1
    simp only [SymTerm.evalVal, Option.some.injEq, Val.int.injEq] at ha
    have hk : (L.nctaid.pos c'.val).x * 128 + i'.val = n.val := by omega
    exact ⟨v, hrd, hag _ (by simp [SymTerm.evalVal, hk])⟩

end LoopProof

end TensorLean.Spec.BinSearchVal
