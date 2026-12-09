import TensorLean.Spec.ValHelpers
import TensorLean.Spec.ConcreteHelpers
import PtxSem.Symbolic.MetaTheory.GridSoundVal
import Spec.Lowering.MemSpec
import CUDA.deepgemm.src.deep_gemm.include.deep_gemm.impls.smxx_layout

/-!
# End-to-End Total Correctness of DeepGEMM `transpose_fp32` (`TensorLean.Spec.TransposeVal`)

Zero-`sorryAx`, zero-`native_decide`, zero-`rfl`-tautology total correctness bridge binding
concrete multi-CTA `SGridStep*` execution of `deep_gemm::transpose_fp32` (including `bar.sync 0`
synchronization and shared-memory transpose dataflow!) directly to the official lowered
`Spec.Lowering.MemSpec`:

1. **Operational Multi-CTA Termination across `bar.sync 0`**:
   `∃ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished`
   (constructed explicitly via `SCTAStep.thread` + 16 × `SCTAStep.warp` + `SCTAStep.barFire` +
   `SCTAStep.thread`, with zero abstract `SyncBridge`/`NoCircularWait`), AND
2. **Literal Official Postcondition under Arbitrary Interleavings**:
   `∀ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f → g_f.Finished → ms.post L M₀ (CellFnMem.of g_f.global)`.

Completely register-allocation-invariant: symbolic execution tracks values in `TVal` without
hardcoding any register numbers (`%r`, `%rd`, `%rs`, `%f`, `%p`).
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

namespace TensorLean.Spec.TransposeVal

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.StructuralCert
open _root_.Spec Spec.Lowering Frontend
open CUDA.deepgemm.src.deep_gemm.include.deep_gemm.impls.smxx_layout

/-! ## 1. Register-Allocation-Invariant Two-Phase Symbolic Evaluator (`TVal`) -/

/-- Symbolic value domain for two-phase loop-free shared-memory FP32 copy/transpose kernels. -/
inductive TVal where
  | unk
  | const (z : ℤ)
  | param (off : Nat) (w : Width)
  | sreg (r : SReg)
  | shBase (off : ℤ)
  | ibin (op : IBin) (t : ITy) (a b : TVal)
  | shl (w : Width) (a b : TVal)
  | shr (t : ITy) (a b : TVal)
  | madLo (t : ITy) (a b c : TVal)
  | mulWide (t : ITy) (a b : TVal)
  | cvtU (dw sw : Width) (a : TVal)
  | setp (cmp : Cmp) (t : ITy) (a b : TVal)
  | pnot (a : TVal)
  | pand (a b : TVal)
  | globLoad (addr : TVal)
  | shLoad (addr : TVal)
  deriving BEq, DecidableEq

/-- Commutative-tolerant structural equality on `TVal` (handles commutative `add`/`or`/`and`/`mulLo`/`mulWide`/`pand`). -/
def TVal.eqComm : TVal → TVal → Bool
  | .unk, .unk => true
  | .const a, .const b => a == b
  | .param o1 w1, .param o2 w2 => o1 == o2 && w1 == w2
  | .sreg r1, .sreg r2 => r1 == r2
  | .shBase o1, .shBase o2 => o1 == o2
  | .ibin op1 t1 a1 b1, .ibin op2 t2 a2 b2 =>
    op1 == op2 && t1 == t2 &&
    ((a1.eqComm a2 && b1.eqComm b2) ||
     ((op1 == .add || op1 == .or || op1 == .and || op1 == .mulLo || op1 == .min) &&
      a1.eqComm b2 && b1.eqComm a2))
  | .shl w1 a1 b1, .shl w2 a2 b2 => w1 == w2 && a1.eqComm a2 && b1.eqComm b2
  | .shr t1 a1 b1, .shr t2 a2 b2 => t1 == t2 && a1.eqComm a2 && b1.eqComm b2
  | .madLo t1 a1 b1 c1, .madLo t2 a2 b2 c2 =>
    t1 == t2 && c1.eqComm c2 &&
    ((a1.eqComm a2 && b1.eqComm b2) || (a1.eqComm b2 && b1.eqComm a2))
  | .mulWide t1 a1 b1, .mulWide t2 a2 b2 =>
    t1 == t2 && ((a1.eqComm a2 && b1.eqComm b2) || (a1.eqComm b2 && b1.eqComm a2))
  | .cvtU d1 s1 a1, .cvtU d2 s2 a2 => d1 == d2 && s1 == s2 && a1.eqComm a2
  | .setp c1 t1 a1 b1, .setp c2 t2 a2 b2 => c1 == c2 && t1 == t2 && a1.eqComm a2 && b1.eqComm b2
  | .pnot a1, .pnot a2 => a1.eqComm a2
  | .pand a1 b1, .pand a2 b2 => (a1.eqComm a2 && b1.eqComm b2) || (a1.eqComm b2 && b1.eqComm a2)
  | .globLoad a1, .globLoad a2 => a1.eqComm a2
  | .shLoad a1, .shLoad a2 => a1.eqComm a2
  | _, _ => false

/-- Type code for keying `TRegs`. -/
def tyKey : Ty → Nat
  | .pred => 0
  | .bits .w8 => 1
  | .bits .w16 => 2
  | .bits .w32 => 3
  | .bits .w64 => 4
  | .bits .w128 => 5

theorem tyKey_inj : ∀ {τ₁ τ₂ : Ty}, tyKey τ₁ = tyKey τ₂ → τ₁ = τ₂
  | .pred, .pred, _ => rfl
  | .bits w₁, .bits w₂, h => by cases w₁ <;> cases w₂ <;> simp [tyKey] at h ⊢
  | .pred, .bits w, h | .bits w, .pred, h => by cases w <;> simp [tyKey] at h

/-- Symbolic register file (association list `(tyKey τ, r.idx) ↦ TVal`). -/
abbrev TRegs := List ((Nat × Nat) × TVal)

def TRegs.get (tr : TRegs) (τ : Ty) (idx : Nat) : TVal :=
  match tr.lookup (tyKey τ, idx) with
  | some v => v
  | none => .unk

def TRegs.set (tr : TRegs) (τ : Ty) (idx : Nat) (v : TVal) : TRegs :=
  ((tyKey τ, idx), v) :: tr.filter (fun p => p.1 != (tyKey τ, idx))

def TRegs.merge (r1 r2 : TRegs) : TRegs :=
  r1.filter fun (k, v) => decide (r1.lookup k = some v) && decide (r2.lookup k = some v)

def TRegs.evalOpnd (tr : TRegs) : {τ : Ty} → Operand τ → TVal
  | τ, .reg r => tr.get τ r.idx
  | .pred, .imm b => .const (if b then 1 else 0)
  | .bits w, .imm z => .const (z % 2 ^ w.bits)
  | .bits .w32, .shared off => .shBase off
  | _, .shared _ => .unk

def TRegs.evalAddr (tr : TRegs) : {τ : Ty} → Address τ → TVal
  | .bits w, .reg r off =>
    if off == 0 then tr.get (.bits w) r.idx
    else .ibin .add ⟨.s, w⟩ (tr.get (.bits w) r.idx) (.const off)
  | .bits .w32, .wide r off =>
    if off == 0 then .cvtU .w32 .w64 (tr.get B64 r.idx)
    else .ibin .add ⟨.s, .w32⟩ (.cvtU .w32 .w64 (tr.get B64 r.idx)) (.const off)
  | _, .wide _ _ => .unk
  | .bits w, .imm a => .const (a % 2 ^ w.bits)
  | .bits .w32, .shared off => .shBase off
  | _, .shared _ => .unk
  | .pred, _ => .unk

def TRegs.evalGuard (tr : TRegs) (g : Guard) : TVal :=
  let v := tr.get .pred g.pred.idx
  if g.neg then .pnot v else v

/-- Split a `seq`-nested `Stmt` at its unique top-level unguarded `bar.sync 0`. -/
def splitBar : Stmt → Option (Stmt × GInstr × Stmt)
  | .instr gi =>
    match gi.guard, gi.instr with
    | none, .bar true (.imm 0) none => some (.skip, gi, .skip)
    | _, _ => none
  | .seq s₁ s₂ =>
    match splitBar s₁ with
    | some (a, bar, b) => some (a, bar, .seq b s₂)
    | none =>
      match splitBar s₂ with
      | some (a, bar, b) => some (.seq s₁ a, bar, b)
      | none => none
  | _ => none

private theorem splitBar_instr_bar0 {gi : GInstr} {s0 s1 : Stmt} {giBar : GInstr}
    (h : (match gi.guard, gi.instr with
          | none, .bar true (.imm 0) none => some (.skip, gi, .skip)
          | _, _ => none) = some (s0, giBar, s1)) :
    giBar.guard = none ∧ giBar.instr = .bar true (.imm 0) none := by
  rcases gi with ⟨grd, ins, f3, f4, f5, f6⟩
  dsimp only at h
  cases grd with
  | some _ => cases h
  | none =>
    cases ins with
    | bar sync op1 op2 =>
      cases sync with
      | false => cases h
      | true =>
        cases op1 with
        | imm n =>
          cases n with
          | ofNat m =>
            cases m with
            | zero =>
              cases op2 with
              | some _ => cases h
              | none =>
                injection h with h; obtain ⟨_, rfl, _⟩ := Prod.mk.inj h; exact ⟨rfl, rfl⟩
            | succ _ => cases h
          | negSucc _ => cases h
        | _ => cases h
    | _ => cases h

private theorem splitBar_is_bar0 {body : Stmt} :
    ∀ {s0 s1 : Stmt} {giBar : GInstr},
      splitBar body = some (s0, giBar, s1) →
      giBar.guard = none ∧ giBar.instr = .bar true (.imm 0) none := by
  induction body with
  | skip => intro _ _ _ h; cases h
  | doWhile _ _ _ => intro _ _ _ h; cases h
  | ite _ _ _ _ _ => intro _ _ _ h; cases h
  | instr gi => intro _ _ _ h; exact splitBar_instr_bar0 h
  | seq a b iha ihb =>
    intro s0 s1 giBar h
    unfold splitBar at h
    cases ha : splitBar a with
    | some v =>
      rcases v with ⟨a0, g0, a1⟩; rw [ha] at h; injection h with h
      obtain ⟨_, rfl, _⟩ := Prod.mk.inj h
      exact iha ha
    | none =>
      rw [ha] at h
      cases hb : splitBar b with
      | some v =>
        rcases v with ⟨b0, g0, b1⟩; rw [hb] at h; injection h with h
        obtain ⟨_, rfl, _⟩ := Prod.mk.inj h
        exact ihb hb
      | none => rw [hb] at h; cases h

/-- True iff `tv` is guaranteed to evaluate to an integer (`Val.int`), never `Val.num`/`Val.pair`/`unk`. -/
def TVal.isPureInt : TVal → Bool
  | .const _ | .param _ _ | .sreg _ | .shBase _ => true
  | .ibin _ _ a b | .shl _ a b | .shr _ a b | .mulWide _ a b | .setp _ _ a b | .pand a b =>
    a.isPureInt && b.isPureInt
  | .madLo _ a b c => a.isPureInt && b.isPureInt && c.isPureInt
  | .cvtU _ _ a | .pnot a => a.isPureInt
  | .unk | .globLoad _ | .shLoad _ => false

/-- Step a single pure/integer instruction shared by Phase 0 and Phase 1.
    Returns `(newRegs, divOps)` where `divOps` lists any divisor `TVal` used by unsigned `.div`. -/
def stepPureInstr (tr : TRegs) : Instr → Option (TRegs × List TVal)
  | .noEffect _ => some (tr, [])
  | .ld .param t w d (.imm off) =>
    if t.width == w && decide (0 ≤ off ∧ off < 2 ^ 64) && (off.toNat % w.bytes == 0) &&
       ((off == 0 && w == .w64) || (off == 8 && w == .w64) || (off == 16 && w == .w32)) then
      some (tr.set (.bits w) d.idx (.param off.toNat w), [])
    else none
  | .cvtaToGlobal d s =>
    let sv := tr.evalOpnd s
    if sv.isPureInt then some (tr.set B64 d.idx sv, []) else none
  | .movSReg d r =>
    if r == .ctaidX || r == .ctaidY || r == .tidX then
      some (tr.set B32 d.idx (.sreg r), [])
    else none
  | .mov (.bits .w32) d s =>
    let sv := tr.evalOpnd s
    if sv.isPureInt then some (tr.set B32 d.idx sv, []) else none
  | .ibin op t d a b =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b
    if av.isPureInt && bv.isPureInt &&
       (op == .add || op == .sub || op == .min || op == .and || op == .or ||
        (op == .div && t.basic == .u) || op == .mulLo) &&
       (t.width == .w16 || t.width == .w32 || t.width == .w64) then
      let divs := if op == .div then [bv] else []
      some (tr.set (.bits t.width) d.idx (.ibin op t av bv), divs)
    else none
  | .shl t d a b =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b
    if t.width == .w32 && av.isPureInt && bv.isPureInt then
      some (tr.set B32 d.idx (.shl .w32 av bv), [])
    else none
  | .shr t d a b =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b
    if t.width == .w32 && av.isPureInt && bv.isPureInt then
      some (tr.set B32 d.idx (.shr t av bv), [])
    else none
  | .madLo t d a b c =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b; let cv := tr.evalOpnd c
    if t.width == .w32 && av.isPureInt && bv.isPureInt && cv.isPureInt then
      some (tr.set B32 d.idx (.madLo t av bv cv), [])
    else none
  | .mulWide t d a b =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b
    if t.width == .w32 && av.isPureInt && bv.isPureInt then
      some (tr.set B64 d.idx (.mulWide t av bv), [])
    else none
  | .cvt _ m (.int false dw') (.int false sw') dw sw d s =>
    let sv := tr.evalOpnd s
    if !m.sat && dw' == dw && sw' == sw && sv.isPureInt &&
       (dw == .w16 || dw == .w32 || dw == .w64) &&
       (sw == .w16 || sw == .w32 || sw == .w64) then
      some (tr.set (.bits dw) d.idx (.cvtU dw sw sv), [])
    else none
  | .setp cmp t d a b =>
    let av := tr.evalOpnd a; let bv := tr.evalOpnd b
    if t.basic != .f && t.width == .w32 && av.isPureInt && bv.isPureInt then
      some (tr.set .pred d.idx (.setp cmp t av bv), [])
    else none
  | _ => none

/-- Output of Phase 0 symbolic execution (before `bar.sync 0`). -/
structure Phase0Res where
  regs         : TRegs
  globVecReads : List (TVal × TVal)          -- `(guard, baseAddr)` of 4×f32 vector loads
  shWrites     : List (TVal × TVal × TVal)   -- `(guard, shAddr, val)` of 4B shared stores

/-- Execute Phase 0 (before `bar.sync 0`): allows pure ops (no `.div`), `ld.global.v4.f32`, and `st.shared.f32`.
    Disallows global stores, barriers, loops, and `ret`. -/
def execPhase0 (gd : TVal) (tr : TRegs) : Stmt → Option Phase0Res
  | .skip => some ⟨tr, [], []⟩
  | .seq s₁ s₂ => do
    let r1 ← execPhase0 gd tr s₁
    let r2 ← execPhase0 gd r1.regs s₂
    some ⟨r2.regs, r1.globVecReads ++ r2.globVecReads, r1.shWrites ++ r2.shWrites⟩
  | .ite g s₁ s₂ => do
    let gv := tr.evalGuard g
    if !gv.isPureInt then none
    let r1 ← execPhase0 (.pand gd gv) tr s₁
    let r2 ← execPhase0 (.pand gd (.pnot gv)) tr s₂
    some ⟨TRegs.merge r1.regs r2.regs, r1.globVecReads ++ r2.globVecReads, r1.shWrites ++ r2.shWrites⟩
  | .instr { guard := none, instr := ins, .. } =>
    match ins with
    | .ldv .global t .w32 [d0, d1, d2, d3] a =>
      let base := tr.evalAddr a
      if t.width == .w32 && base.isPureInt then
        let tr1 := tr.set B32 d0.idx (.globLoad base)
        let tr2 := tr1.set B32 d1.idx (.globLoad (.ibin .add ⟨.s, .w64⟩ base (.const 4)))
        let tr3 := tr2.set B32 d2.idx (.globLoad (.ibin .add ⟨.s, .w64⟩ base (.const 8)))
        let tr4 := tr3.set B32 d3.idx (.globLoad (.ibin .add ⟨.s, .w64⟩ base (.const 12)))
        some ⟨tr4, [(gd, base)], []⟩
      else none
    | .st .shared t .w32 a v =>
      let shA := tr.evalAddr a
      if t.width == .w32 && shA.isPureInt then
        some ⟨tr, [], [(gd, shA, tr.evalOpnd v)]⟩
      else none
    | _ =>
      match stepPureInstr tr ins with
      | some (tr', []) => some ⟨tr', [], []⟩
      | _ => none
  | _ => none

/-- Output of Phase 1 symbolic execution (after `bar.sync 0`). -/
structure Phase1Res where
  regs       : TRegs
  divs       : List TVal                   -- unsigned `.div` divisors (must be non-zero)
  shReads    : List (TVal × TVal)          -- `(guard, shAddr)` of 4B shared loads
  globWrites : List (TVal × TVal × TVal)   -- `(guard, globAddr, val)` of 4B global stores
  exited     : Bool

/-- Execute Phase 1 (after `bar.sync 0`): allows pure ops, `ld.shared.f32`, `st.global.f32`, and `ret`.
    Disallows shared stores, barriers, and loops. -/
def execPhase1 (gd : TVal) (tr : TRegs) : Stmt → Option Phase1Res
  | .skip => some ⟨tr, [], [], [], false⟩
  | .seq s₁ s₂ => do
    let r1 ← execPhase1 gd tr s₁
    if r1.exited then none
    else
      let r2 ← execPhase1 gd r1.regs s₂
      some ⟨r2.regs, r1.divs ++ r2.divs, r1.shReads ++ r2.shReads, r1.globWrites ++ r2.globWrites, r2.exited⟩
  | .ite g s₁ s₂ => do
    let gv := tr.evalGuard g
    if !gv.isPureInt then none
    let r1 ← execPhase1 (.pand gd gv) tr s₁
    let r2 ← execPhase1 (.pand gd (.pnot gv)) tr s₂
    if r1.exited == r2.exited then
      some ⟨TRegs.merge r1.regs r2.regs, r1.divs ++ r2.divs, r1.shReads ++ r2.shReads, r1.globWrites ++ r2.globWrites, r1.exited⟩
    else none
  | .instr { guard := none, instr := ins, .. } =>
    match ins with
    | .ret => some ⟨tr, [], [], [], true⟩
    | .ld .shared t .w32 d a =>
      let shA := tr.evalAddr a
      if t.width == .w32 && shA.isPureInt then
        some ⟨tr.set B32 d.idx (.shLoad shA), [], [(gd, shA)], [], false⟩
      else none
    | .st .global t .w32 a v =>
      let gA := tr.evalAddr a
      if t.width == .w32 && gA.isPureInt then
        some ⟨tr, [], [], [(gd, gA, tr.evalOpnd v)], false⟩
      else none
    | _ => (stepPureInstr tr ins).map fun (tr', ds) => ⟨tr', ds, [], [], false⟩
  | _ => none

/-! ### Canonical Expected `TVal` Expressions for `deep_gemm::transpose_fp32<512, 64, 32, 128, 33>` -/

def tvMStart : TVal := .shl .w32 (.sreg .ctaidX) (.const 6)
def tvMTile  : TVal := .ibin .min ⟨.u, .w32⟩ (.ibin .sub ⟨.s, .w32⟩ (.param 16 .w32) tvMStart) (.const 64)
def tvMnPad  : TVal := .ibin .and ⟨.b, .w32⟩ (.ibin .add ⟨.s, .w32⟩ (.param 16 .w32) (.const 3)) (.const ((-4 : ℤ) % 2 ^ 32))
def tvG128   : TVal := .shl .w32 (.sreg .ctaidY) (.const 7)
def tvOutGrp : TVal := .ibin .add ⟨.s, .w64⟩ (.param 8 .w64) (.mulWide ⟨.u, .w32⟩ tvG128 tvMnPad)
def tvSfTile : TVal :=
  .ibin .add ⟨.s, .w64⟩ (.param 0 .w64)
    (.ibin .add ⟨.s, .w64⟩ (.mulWide ⟨.u, .w32⟩ tvG128 (.param 16 .w32))
      (.mulWide ⟨.u, .w32⟩ (.sreg .ctaidX) (.const 8192)))
def tvGuard0 : TVal := .pand (.const 1) (.pnot (.setp .ge ⟨.u, .w32⟩ (.sreg .tidX) (.shl .w32 tvMTile (.const 3))))
def tvSfAddr : TVal := .ibin .add ⟨.s, .w64⟩ tvSfTile (.mulWide ⟨.u, .w32⟩ (.sreg .tidX) (.const 16))
def tvSmemBase : TVal :=
  .ibin .add ⟨.s, .w32⟩ (.shBase 0)
    (.shl .w32 (.ibin .add ⟨.s, .w32⟩ (.shr ⟨.u, .w32⟩ (.sreg .tidX) (.const 3)) (.shl .w32 (.sreg .tidX) (.const 2))) (.const 2))

def tvSfAddrLane (j : Nat) : TVal :=
  if j == 0 then tvSfAddr else .ibin .add ⟨.s, .w64⟩ tvSfAddr (.const (j * 4))

def tvSmemAddrLane (j : Nat) : TVal :=
  if j == 0 then tvSmemBase else .ibin .add ⟨.s, .w32⟩ tvSmemBase (.const (j * 4))

def tvIdx (s : Nat) : TVal :=
  if s == 0 then .sreg .tidX else .ibin .or ⟨.b, .w32⟩ (.sreg .tidX) (.const (512 * s))

def tvStageCond (s : Nat) : TVal :=
  .pnot (.setp .ge ⟨.u, .w32⟩ (tvIdx s) (.shl .w32 tvMTile (.const 5)))

def tvStageGuard : Nat → TVal
  | 0 => .pand (.const 1) (tvStageCond 0)
  | s + 1 => .pand (tvStageGuard s) (tvStageCond (s + 1))

def tvK16 (s : Nat) : TVal :=
  .ibin .div ⟨.u, .w16⟩ (.cvtU .w16 .w32 (tvIdx s)) (.cvtU .w16 .w32 tvMTile)

def tvK (s : Nat) : TVal := .cvtU .w32 .w16 (tvK16 s)

def tvMLoc (s : Nat) : TVal :=
  .cvtU .w32 .w16 (.ibin .sub ⟨.s, .w16⟩ (.cvtU .w16 .w32 (tvIdx s)) (.ibin .mulLo ⟨.s, .w16⟩ (tvK16 s) (.cvtU .w16 .w32 tvMTile)))

def tvShRd (s : Nat) : TVal :=
  .cvtU .w32 .w64 (.cvtU .w64 .w32 (.ibin .add ⟨.s, .w32⟩ (.shBase 0) (.shl .w32 (.madLo ⟨.s, .w32⟩ (tvMLoc s) (.const 33) (tvK s)) (.const 2))))

def tvOutAddr (s : Nat) : TVal :=
  .ibin .add ⟨.s, .w64⟩ tvOutGrp
    (.mulWide ⟨.u, .w32⟩ (.madLo ⟨.s, .w32⟩ tvMnPad (tvK s) (.ibin .add ⟨.s, .w32⟩ tvMStart (tvMLoc s))) (.const 4))

/-- Kernel-reducible, register-allocation-invariant checker for `deep_gemm::transpose_fp32<512, 64, 32, 128, 33>`. -/
def checkTransposeFp32 (body : Stmt) : Bool :=
  match splitBar body with
  | none => false
  | some (s0, _, s1) =>
    match execPhase0 (.const 1) [] s0 with
    | none => false
    | some r0 =>
      match execPhase1 (.const 1) r0.regs s1 with
      | none => false
      | some r1 =>
        r1.exited &&
        r1.divs.all (fun d => d.eqComm (.cvtU .w16 .w32 tvMTile)) &&
        (match r0.globVecReads with
         | [(g, a)] => g.eqComm tvGuard0 && a.eqComm tvSfAddr
         | _ => false) &&
        (match r0.shWrites with
         | [(g0, a0, v0), (g1, a1, v1), (g2, a2, v2), (g3, a3, v3)] =>
           g0.eqComm tvGuard0 && a0.eqComm (tvSmemAddrLane 0) && v0.eqComm (.globLoad (tvSfAddrLane 0)) &&
           g1.eqComm tvGuard0 && a1.eqComm (tvSmemAddrLane 1) && v1.eqComm (.globLoad (tvSfAddrLane 1)) &&
           g2.eqComm tvGuard0 && a2.eqComm (tvSmemAddrLane 2) && v2.eqComm (.globLoad (tvSfAddrLane 2)) &&
           g3.eqComm tvGuard0 && a3.eqComm (tvSmemAddrLane 3) && v3.eqComm (.globLoad (tvSfAddrLane 3))
         | _ => false) &&
        (match r1.shReads with
         | [(g0, a0), (g1, a1), (g2, a2), (g3, a3)] =>
           g0.eqComm (tvStageGuard 0) && a0.eqComm (tvShRd 0) &&
           g1.eqComm (tvStageGuard 1) && a1.eqComm (tvShRd 1) &&
           g2.eqComm (tvStageGuard 2) && a2.eqComm (tvShRd 2) &&
           g3.eqComm (tvStageGuard 3) && a3.eqComm (tvShRd 3)
         | _ => false) &&
        (match r1.globWrites with
         | [(g0, a0, v0), (g1, a1, v1), (g2, a2, v2), (g3, a3, v3)] =>
           g0.eqComm (tvStageGuard 0) && a0.eqComm (tvOutAddr 0) && v0.eqComm (.shLoad (tvShRd 0)) &&
           g1.eqComm (tvStageGuard 1) && a1.eqComm (tvOutAddr 1) && v1.eqComm (.shLoad (tvShRd 1)) &&
           g2.eqComm (tvStageGuard 2) && a2.eqComm (tvOutAddr 2) && v2.eqComm (.shLoad (tvShRd 2)) &&
           g3.eqComm (tvStageGuard 3) && a3.eqComm (tvOutAddr 3) && v3.eqComm (.shLoad (tvShRd 3))
         | _ => false)

/-! ## 2. Concrete Evaluation of `TVal` & Arithmetic Equivalence Lemmas -/

section Semantics
variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-- Exact concrete semantics of `TVal` at CTA `cid`, thread `tid`, initial global memory `M₀`,
    and post-barrier shared memory `M_sh`. -/
def TVal.eval (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) : TVal → Option (Val 𝕜)
  | .unk => none
  | .const z => some (.int z)
  | .param off w => L.param.load off w
  | .sreg r => ((L.cta cid).sreg tid r).map fun (n : ℕ) => .int ((n : ℤ) % 2 ^ 32)
  | .shBase off => some (.int (((L.cta cid).sharedBase tid + off) % 2 ^ 32))
  | .ibin op t a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int xb) =>
      match op.eval t (t.read xa) (t.read xb) with
      | some r => some (.int (r % 2 ^ t.width.bits))
      | none => none
    | _, _ => none
  | .shl w a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int kb) => some (.int ((xa * 2 ^ min kb.toNat w.bits) % 2 ^ w.bits))
    | _, _ => none
  | .shr t a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int kb) => some (.int ((t.read xa / 2 ^ min kb.toNat t.width.bits) % 2 ^ t.width.bits))
    | _, _ => none
  | .madLo t a b c =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh, c.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int xb), some (.int xc) => some (.int ((xa * xb + xc) % 2 ^ t.width.bits))
    | _, _, _ => none
  | .mulWide t a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int xb) => some (.int ((t.read xa * t.read xb) % 2 ^ t.width.dbl.bits))
    | _, _ => none
  | .cvtU dw sw a =>
    match a.eval L cid tid M₀ M_sh with
    | some (.int xa) => some (.int ((xa % 2 ^ sw.bits) % 2 ^ dw.bits))
    | _ => none
  | .setp cmp t a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int xb) =>
      let (x, y) := if t.basic = .s then (toSigned t.width xa, toSigned t.width xb) else (xa, xb)
      some (.int (if cmp.eval x y then 1 else 0))
    | _, _ => none
  | .pnot a =>
    match a.eval L cid tid M₀ M_sh with
    | some (.int xa) => some (.int (if xa = 0 then 1 else 0))
    | _ => none
  | .pand a b =>
    match a.eval L cid tid M₀ M_sh, b.eval L cid tid M₀ M_sh with
    | some (.int xa), some (.int xb) => some (.int (if xa ≠ 0 ∧ xb ≠ 0 then 1 else 0))
    | _, _ => none
  | .globLoad a =>
    match a.eval L cid tid M₀ M_sh with
    | some (.int pa) => M₀.load pa.toNat .w32
    | _ => none
  | .shLoad a =>
    match a.eval L cid tid M₀ M_sh with
    | some (.int pa) => M_sh.load pa.toNat .w32
    | _ => none

/-- `TVal.eqComm` preserves exact `TVal.eval`! -/
theorem TVal.eval_eqComm {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜} :
    ∀ {u v : TVal}, u.eqComm v = true → u.eval L cid tid M₀ M_sh = v.eval L cid tid M₀ M_sh
  | .unk, .unk, _ => rfl
  | .const a, .const b, h => by simp [eqComm] at h; subst h; rfl
  | .param o1 w1, .param o2 w2, h => by simp [eqComm] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .sreg r1, .sreg r2, h => by simp [eqComm] at h; subst h; rfl
  | .shBase o1, .shBase o2, h => by simp [eqComm] at h; subst h; rfl
  | .ibin op1 t1 a1 b1, .ibin op2 t2 a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, rfl⟩, hlr⟩ := h
    rcases hlr with ⟨ha, hb⟩ | ⟨⟨hop, ha⟩, hb⟩
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
      cases ha' : a2.eval L cid tid M₀ M_sh with
      | none =>
        cases hb' : b2.eval L cid tid M₀ M_sh with
        | none => rfl
        | some vb => cases vb <;> rfl
      | some va =>
        cases va with
        | int xa =>
          cases hb' : b2.eval L cid tid M₀ M_sh with
          | none => rfl
          | some vb =>
            cases vb with
            | int xb =>
              rcases hop with ((((rfl | rfl) | rfl) | rfl) | rfl)
              · simp [IBin.eval, Int.add_comm]
              · simp [IBin.eval, Nat.or_comm]
              · simp [IBin.eval, Nat.and_comm]
              · simp [IBin.eval, Int.mul_comm]
              · simp [IBin.eval, min_comm]
            | num _ _ | pair _ _ => rfl
        | num _ _ | pair _ _ =>
          cases hb' : b2.eval L cid tid M₀ M_sh with
          | none => rfl
          | some vb => cases vb <;> rfl
  | .shl w1 a1 b1, .shl w2 a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, ha⟩, hb⟩ := h
    simp only [eval, eval_eqComm ha, eval_eqComm hb]
  | .shr t1 a1 b1, .shr t2 a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, ha⟩, hb⟩ := h
    simp only [eval, eval_eqComm ha, eval_eqComm hb]
  | .madLo t1 a1 b1 c1, .madLo t2 a2 b2 c2, h => by
    simp only [eqComm, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, hc⟩, hlr⟩ := h
    rcases hlr with ⟨ha, hb⟩ | ⟨ha, hb⟩
    · simp only [eval, eval_eqComm ha, eval_eqComm hb, eval_eqComm hc]
    · simp only [eval, eval_eqComm ha, eval_eqComm hb, eval_eqComm hc]
      cases ha' : a2.eval L cid tid M₀ M_sh <;> cases hb' : b2.eval L cid tid M₀ M_sh
      · rfl
      · rename_i vb; cases vb <;> rfl
      · rename_i va; cases va <;> rfl
      · rename_i va vb; cases va <;> cases vb <;> cases hc' : c2.eval L cid tid M₀ M_sh with
        | none => rfl
        | some vc => cases vc <;> simp [Int.mul_comm]
  | .mulWide t1 a1 b1, .mulWide t2 a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, hlr⟩ := h
    rcases hlr with ⟨ha, hb⟩ | ⟨ha, hb⟩
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
      cases ha' : a2.eval L cid tid M₀ M_sh <;> cases hb' : b2.eval L cid tid M₀ M_sh
      · rfl
      · rename_i vb; cases vb <;> rfl
      · rename_i va; cases va <;> rfl
      · rename_i va vb; cases va <;> cases vb <;> simp [Int.mul_comm]
  | .cvtU d1 s1 a1, .cvtU d2 s2 a2, h => by
    simp only [eqComm, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, rfl⟩, ha⟩ := h
    simp only [eval, eval_eqComm ha]
  | .setp c1 t1 a1 b1, .setp c2 t2 a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, ha⟩, hb⟩ := h
    simp only [eval, eval_eqComm ha, eval_eqComm hb]
  | .pnot a1, .pnot a2, h => by
    simp only [eqComm] at h; simp only [eval, eval_eqComm h]
  | .pand a1 b1, .pand a2 b2, h => by
    simp only [eqComm, Bool.and_eq_true, Bool.or_eq_true] at h
    rcases h with ⟨ha, hb⟩ | ⟨ha, hb⟩
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
    · simp only [eval, eval_eqComm ha, eval_eqComm hb]
      cases ha' : a2.eval L cid tid M₀ M_sh <;> cases hb' : b2.eval L cid tid M₀ M_sh
      · rfl
      · rename_i vb; cases vb <;> rfl
      · rename_i va; cases va <;> rfl
      · rename_i va vb; cases va <;> cases vb <;> simp [and_comm]
  | .globLoad a1, .globLoad a2, h => by
    simp only [eqComm] at h; simp only [eval, eval_eqComm h]
  | .shLoad a1, .shLoad a2, h => by
    simp only [eqComm] at h; simp only [eval, eval_eqComm h]
  | .unk, .const _, h | .unk, .param _ _, h | .unk, .sreg _, h | .unk, .shBase _, h
  | .unk, .ibin _ _ _ _, h | .unk, .shl _ _ _, h | .unk, .shr _ _ _, h | .unk, .madLo _ _ _ _, h
  | .unk, .mulWide _ _ _, h | .unk, .cvtU _ _ _, h | .unk, .setp _ _ _ _, h | .unk, .pnot _, h
  | .unk, .pand _ _, h | .unk, .globLoad _, h | .unk, .shLoad _, h
  | .const _, .unk, h | .const _, .param _ _, h | .const _, .sreg _, h | .const _, .shBase _, h
  | .const _, .ibin _ _ _ _, h | .const _, .shl _ _ _, h | .const _, .shr _ _ _, h | .const _, .madLo _ _ _ _, h
  | .const _, .mulWide _ _ _, h | .const _, .cvtU _ _ _, h | .const _, .setp _ _ _ _, h | .const _, .pnot _, h
  | .const _, .pand _ _, h | .const _, .globLoad _, h | .const _, .shLoad _, h
  | .param _ _, .unk, h | .param _ _, .const _, h | .param _ _, .sreg _, h | .param _ _, .shBase _, h
  | .param _ _, .ibin _ _ _ _, h | .param _ _, .shl _ _ _, h | .param _ _, .shr _ _ _, h | .param _ _, .madLo _ _ _ _, h
  | .param _ _, .mulWide _ _ _, h | .param _ _, .cvtU _ _ _, h | .param _ _, .setp _ _ _ _, h | .param _ _, .pnot _, h
  | .param _ _, .pand _ _, h | .param _ _, .globLoad _, h | .param _ _, .shLoad _, h
  | .sreg _, .unk, h | .sreg _, .const _, h | .sreg _, .param _ _, h | .sreg _, .shBase _, h
  | .sreg _, .ibin _ _ _ _, h | .sreg _, .shl _ _ _, h | .sreg _, .shr _ _ _, h | .sreg _, .madLo _ _ _ _, h
  | .sreg _, .mulWide _ _ _, h | .sreg _, .cvtU _ _ _, h | .sreg _, .setp _ _ _ _, h | .sreg _, .pnot _, h
  | .sreg _, .pand _ _, h | .sreg _, .globLoad _, h | .sreg _, .shLoad _, h
  | .shBase _, .unk, h | .shBase _, .const _, h | .shBase _, .param _ _, h | .shBase _, .sreg _, h
  | .shBase _, .ibin _ _ _ _, h | .shBase _, .shl _ _ _, h | .shBase _, .shr _ _ _, h | .shBase _, .madLo _ _ _ _, h
  | .shBase _, .mulWide _ _ _, h | .shBase _, .cvtU _ _ _, h | .shBase _, .setp _ _ _ _, h | .shBase _, .pnot _, h
  | .shBase _, .pand _ _, h | .shBase _, .globLoad _, h | .shBase _, .shLoad _, h
  | .ibin _ _ _ _, .unk, h | .ibin _ _ _ _, .const _, h | .ibin _ _ _ _, .param _ _, h | .ibin _ _ _ _, .sreg _, h
  | .ibin _ _ _ _, .shBase _, h | .ibin _ _ _ _, .shl _ _ _, h | .ibin _ _ _ _, .shr _ _ _, h | .ibin _ _ _ _, .madLo _ _ _ _, h
  | .ibin _ _ _ _, .mulWide _ _ _, h | .ibin _ _ _ _, .cvtU _ _ _, h | .ibin _ _ _ _, .setp _ _ _ _, h | .ibin _ _ _ _, .pnot _, h
  | .ibin _ _ _ _, .pand _ _, h | .ibin _ _ _ _, .globLoad _, h | .ibin _ _ _ _, .shLoad _, h
  | .shl _ _ _, .unk, h | .shl _ _ _, .const _, h | .shl _ _ _, .param _ _, h | .shl _ _ _, .sreg _, h
  | .shl _ _ _, .shBase _, h | .shl _ _ _, .ibin _ _ _ _, h | .shl _ _ _, .shr _ _ _, h | .shl _ _ _, .madLo _ _ _ _, h
  | .shl _ _ _, .mulWide _ _ _, h | .shl _ _ _, .cvtU _ _ _, h | .shl _ _ _, .setp _ _ _ _, h | .shl _ _ _, .pnot _, h
  | .shl _ _ _, .pand _ _, h | .shl _ _ _, .globLoad _, h | .shl _ _ _, .shLoad _, h
  | .shr _ _ _, .unk, h | .shr _ _ _, .const _, h | .shr _ _ _, .param _ _, h | .shr _ _ _, .sreg _, h
  | .shr _ _ _, .shBase _, h | .shr _ _ _, .ibin _ _ _ _, h | .shr _ _ _, .shl _ _ _, h | .shr _ _ _, .madLo _ _ _ _, h
  | .shr _ _ _, .mulWide _ _ _, h | .shr _ _ _, .cvtU _ _ _, h | .shr _ _ _, .setp _ _ _ _, h | .shr _ _ _, .pnot _, h
  | .shr _ _ _, .pand _ _, h | .shr _ _ _, .globLoad _, h | .shr _ _ _, .shLoad _, h
  | .madLo _ _ _ _, .unk, h | .madLo _ _ _ _, .const _, h | .madLo _ _ _ _, .param _ _, h | .madLo _ _ _ _, .sreg _, h
  | .madLo _ _ _ _, .shBase _, h | .madLo _ _ _ _, .ibin _ _ _ _, h | .madLo _ _ _ _, .shl _ _ _, h | .madLo _ _ _ _, .shr _ _ _, h
  | .madLo _ _ _ _, .mulWide _ _ _, h | .madLo _ _ _ _, .cvtU _ _ _, h | .madLo _ _ _ _, .setp _ _ _ _, h | .madLo _ _ _ _, .pnot _, h
  | .madLo _ _ _ _, .pand _ _, h | .madLo _ _ _ _, .globLoad _, h | .madLo _ _ _ _, .shLoad _, h
  | .mulWide _ _ _, .unk, h | .mulWide _ _ _, .const _, h | .mulWide _ _ _, .param _ _, h | .mulWide _ _ _, .sreg _, h
  | .mulWide _ _ _, .shBase _, h | .mulWide _ _ _, .ibin _ _ _ _, h | .mulWide _ _ _, .shl _ _ _, h | .mulWide _ _ _, .shr _ _ _, h
  | .mulWide _ _ _, .madLo _ _ _ _, h | .mulWide _ _ _, .cvtU _ _ _, h | .mulWide _ _ _, .setp _ _ _ _, h | .mulWide _ _ _, .pnot _, h
  | .mulWide _ _ _, .pand _ _, h | .mulWide _ _ _, .globLoad _, h | .mulWide _ _ _, .shLoad _, h
  | .cvtU _ _ _, .unk, h | .cvtU _ _ _, .const _, h | .cvtU _ _ _, .param _ _, h | .cvtU _ _ _, .sreg _, h
  | .cvtU _ _ _, .shBase _, h | .cvtU _ _ _, .ibin _ _ _ _, h | .cvtU _ _ _, .shl _ _ _, h | .cvtU _ _ _, .shr _ _ _, h
  | .cvtU _ _ _, .madLo _ _ _ _, h | .cvtU _ _ _, .mulWide _ _ _, h | .cvtU _ _ _, .setp _ _ _ _, h | .cvtU _ _ _, .pnot _, h
  | .cvtU _ _ _, .pand _ _, h | .cvtU _ _ _, .globLoad _, h | .cvtU _ _ _, .shLoad _, h
  | .setp _ _ _ _, .unk, h | .setp _ _ _ _, .const _, h | .setp _ _ _ _, .param _ _, h | .setp _ _ _ _, .sreg _, h
  | .setp _ _ _ _, .shBase _, h | .setp _ _ _ _, .ibin _ _ _ _, h | .setp _ _ _ _, .shl _ _ _, h | .setp _ _ _ _, .shr _ _ _, h
  | .setp _ _ _ _, .madLo _ _ _ _, h | .setp _ _ _ _, .mulWide _ _ _, h | .setp _ _ _ _, .cvtU _ _ _, h | .setp _ _ _ _, .pnot _, h
  | .setp _ _ _ _, .pand _ _, h | .setp _ _ _ _, .globLoad _, h | .setp _ _ _ _, .shLoad _, h
  | .pnot _, .unk, h | .pnot _, .const _, h | .pnot _, .param _ _, h | .pnot _, .sreg _, h
  | .pnot _, .shBase _, h | .pnot _, .ibin _ _ _ _, h | .pnot _, .shl _ _ _, h | .pnot _, .shr _ _ _, h
  | .pnot _, .madLo _ _ _ _, h | .pnot _, .mulWide _ _ _, h | .pnot _, .cvtU _ _ _, h | .pnot _, .setp _ _ _ _, h
  | .pnot _, .pand _ _, h | .pnot _, .globLoad _, h | .pnot _, .shLoad _, h
  | .pand _ _, .unk, h | .pand _ _, .const _, h | .pand _ _, .param _ _, h | .pand _ _, .sreg _, h
  | .pand _ _, .shBase _, h | .pand _ _, .ibin _ _ _ _, h | .pand _ _, .shl _ _ _, h | .pand _ _, .shr _ _ _, h
  | .pand _ _, .madLo _ _ _ _, h | .pand _ _, .mulWide _ _ _, h | .pand _ _, .cvtU _ _ _, h | .pand _ _, .setp _ _ _ _, h
  | .pand _ _, .pnot _, h | .pand _ _, .globLoad _, h | .pand _ _, .shLoad _, h
  | .globLoad _, .unk, h | .globLoad _, .const _, h | .globLoad _, .param _ _, h | .globLoad _, .sreg _, h
  | .globLoad _, .shBase _, h | .globLoad _, .ibin _ _ _ _, h | .globLoad _, .shl _ _ _, h | .globLoad _, .shr _ _ _, h
  | .globLoad _, .madLo _ _ _ _, h | .globLoad _, .mulWide _ _ _, h | .globLoad _, .cvtU _ _ _, h | .globLoad _, .setp _ _ _ _, h
  | .globLoad _, .pnot _, h | .globLoad _, .pand _ _, h | .globLoad _, .shLoad _, h
  | .shLoad _, .unk, h | .shLoad _, .const _, h | .shLoad _, .param _ _, h | .shLoad _, .sreg _, h
  | .shLoad _, .shBase _, h | .shLoad _, .ibin _ _ _ _, h | .shLoad _, .shl _ _ _, h | .shLoad _, .shr _ _ _, h
  | .shLoad _, .madLo _ _ _ _, h | .shLoad _, .mulWide _ _ _, h | .shLoad _, .cvtU _ _ _, h | .shLoad _, .setp _ _ _ _, h
  | .shLoad _, .pnot _, h | .shLoad _, .pand _ _, h | .shLoad _, .globLoad _, h => by simp [eqComm] at h

/-- When `TRegs` accurately describes concrete `RegFile`: every non-`.unk` entry whose `TVal.eval`
    succeeds matches the concrete register value (predicates as `0`/`1`, bits as `Val 𝕜`). -/
def TRegs.Matches (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) (tr : TRegs) (rf : RegFile 𝕜) : Prop :=
  (∀ (idx : Nat) (v : Val 𝕜), (tr.get .pred idx).eval L cid tid M₀ M_sh = some v →
    v = .int (if rf.get (τ := .pred) ⟨idx⟩ then 1 else 0)) ∧
  (∀ (w : Width) (idx : Nat) (v : Val 𝕜), (tr.get (.bits w) idx).eval L cid tid M₀ M_sh = some v →
    rf.get (τ := .bits w) ⟨idx⟩ = v)

private theorem TRegs.get_set_eq (tr : TRegs) (τ : Ty) (idx : Nat) (v : TVal) :
    (tr.set τ idx v).get τ idx = v := by
  simp [TRegs.get, TRegs.set]

private theorem TRegs.get_set_ne (tr : TRegs) {τ₁ τ₂ : Ty} {i₁ i₂ : Nat} (v : TVal)
    (hne : ¬ (τ₁ = τ₂ ∧ i₁ = i₂)) :
    (tr.set τ₁ i₁ v).get τ₂ i₂ = tr.get τ₂ i₂ := by
  have hk : (tyKey τ₂, i₂) ≠ (tyKey τ₁, i₁) := by
    intro h; obtain ⟨ht, hi⟩ := Prod.mk.inj h
    exact hne ⟨(tyKey_inj ht).symm, hi.symm⟩
  have hbeq : ((tyKey τ₂, i₂) == (tyKey τ₁, i₁)) = false := beq_false_of_ne hk
  simp only [TRegs.get, TRegs.set, List.lookup_cons, hbeq]
  have hfilt : ∀ (l : TRegs), (l.filter fun p => p.1 != (tyKey τ₁, i₁)).lookup (tyKey τ₂, i₂) = l.lookup (tyKey τ₂, i₂) := by
    intro l; induction l with
    | nil => rfl
    | cons hd tl ih =>
      rcases hd with ⟨k0, v0⟩
      simp only [List.filter_cons]
      by_cases h1 : (k0 != (tyKey τ₁, i₁)) = true
      · simp only [h1, ↓reduceIte, List.lookup_cons]
        cases ((tyKey τ₂, i₂) == k0)
        · exact ih
        · rfl
      · simp only [h1, Bool.false_eq_true, ↓reduceIte]
        have hhd : k0 = (tyKey τ₁, i₁) := by simpa [bne_iff_ne] using h1
        rw [List.lookup_cons, hhd, hbeq]; exact ih
  rw [hfilt tr]

private theorem TRegs.matches_empty (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) (rf : RegFile 𝕜) :
    TRegs.Matches L cid tid M₀ M_sh [] rf :=
  ⟨fun _ _ h => by simp [TRegs.get, TVal.eval] at h,
   fun _ _ _ h => by simp [TRegs.get, TVal.eval] at h⟩

private theorem TRegs.matches_set_bits {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {rf : RegFile 𝕜} {w : Width} {d : Reg (.bits w)} {tv : TVal} {v : Val 𝕜}
    (hm : tr.Matches L cid tid M₀ M_sh rf)
    (hv : tv.eval L cid tid M₀ M_sh = some v) :
    (tr.set (.bits w) d.idx tv).Matches L cid tid M₀ M_sh (rf.set d v) := by
  constructor
  · intro idx u hu
    rw [TRegs.get_set_ne tr tv (fun h => by cases h.1)] at hu
    have hr : (rf.set d v).get (τ := .pred) ⟨idx⟩ = rf.get (τ := .pred) ⟨idx⟩ := by
      cases w <;> rfl
    rw [hr]; exact hm.1 idx u hu
  · intro w' idx u hu
    by_cases heq : w = w' ∧ d.idx = idx
    · obtain ⟨rfl, rfl⟩ := heq
      rw [TRegs.get_set_eq, hv, Option.some.injEq] at hu; subst hu
      cases w <;> simp [RegFile.set, RegFile.get, upd]
    · rw [TRegs.get_set_ne tr tv (fun h => heq ⟨by cases h.1; rfl, h.2⟩)] at hu
      have hr : (rf.set d v).get (τ := .bits w') ⟨idx⟩ = rf.get (τ := .bits w') ⟨idx⟩ := by
        cases w <;> cases w' <;> simp [RegFile.set, RegFile.get, upd]
        all_goals (intro hidx; exact absurd ⟨rfl, hidx.symm⟩ heq)
      rw [hr]; exact hm.2 w' idx u hu

private theorem TRegs.matches_set_pred {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {rf : RegFile 𝕜} {d : Reg .pred} {tv : TVal} {b : Bool}
    (hm : tr.Matches L cid tid M₀ M_sh rf)
    (hv : tv.eval L cid tid M₀ M_sh = some (.int (if b then 1 else 0))) :
    (tr.set .pred d.idx tv).Matches L cid tid M₀ M_sh (rf.set d b) := by
  constructor
  · intro idx u hu
    by_cases hidx : d.idx = idx
    · subst hidx; rw [TRegs.get_set_eq, hv, Option.some.injEq] at hu; subst hu
      simp [RegFile.set, RegFile.get, upd]
    · rw [TRegs.get_set_ne tr tv (fun h => hidx h.2)] at hu
      have hr : (rf.set d b).get (τ := .pred) ⟨idx⟩ = rf.get (τ := .pred) ⟨idx⟩ := by
        simp [RegFile.set, RegFile.get, upd, Ne.symm hidx]
      rw [hr]; exact hm.1 idx u hu
  · intro w idx u hu
    rw [TRegs.get_set_ne tr tv (fun h => by cases h.1)] at hu
    have hr : (rf.set d b).get (τ := .bits w) ⟨idx⟩ = rf.get (τ := .bits w) ⟨idx⟩ := by
      cases w <;> rfl
    rw [hr]; exact hm.2 w idx u hu

private theorem lookup_filter_mem {α β : Type} [BEq α] [LawfulBEq α] {p : α × β → Bool} :
    ∀ {l : List (α × β)} {k : α} {v : β}, (l.filter p).lookup k = some v → p (k, v) = true
  | [], _, _, h => by simp at h
  | (k0, v0) :: tl, k, v, h => by
    simp only [List.filter_cons] at h
    by_cases hp : p (k0, v0) = true
    · simp only [hp, ↓reduceIte, List.lookup_cons] at h
      by_cases hk : (k == k0) = true
      · rw [hk] at h; simp only [Option.some.injEq] at h; subst h
        rw [beq_iff_eq] at hk; subst hk; exact hp
      · simp only [hk, Bool.false_eq_true, ↓reduceIte] at h
        exact lookup_filter_mem h
    · simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
      exact lookup_filter_mem h

private theorem TRegs.lookup_merge_eq {r1 r2 : TRegs} {k : Nat × Nat} {v : TVal}
    (h : (TRegs.merge r1 r2).lookup k = some v) :
    r1.lookup k = some v ∧ r2.lookup k = some v := by
  have hp := lookup_filter_mem h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
  exact hp

private theorem TRegs.matches_merge_left {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} {rf : RegFile 𝕜} (hm : r1.Matches L cid tid M₀ M_sh rf) :
    (TRegs.merge r1 r2).Matches L cid tid M₀ M_sh rf := by
  constructor
  · intro idx v hv
    simp only [TRegs.get] at hv
    cases hl : (TRegs.merge r1 r2).lookup (tyKey .pred, idx) with
    | none => rw [hl] at hv; simp [TVal.eval] at hv
    | some tv =>
      rw [hl] at hv; have h1 := (TRegs.lookup_merge_eq hl).1
      exact hm.1 idx v (by simp [TRegs.get, h1, hv])
  · intro w idx v hv
    simp only [TRegs.get] at hv
    cases hl : (TRegs.merge r1 r2).lookup (tyKey (.bits w), idx) with
    | none => rw [hl] at hv; simp [TVal.eval] at hv
    | some tv =>
      rw [hl] at hv; have h1 := (TRegs.lookup_merge_eq hl).1
      exact hm.2 w idx v (by simp [TRegs.get, h1, hv])

private theorem TRegs.matches_merge_right {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} {rf : RegFile 𝕜} (hm : r2.Matches L cid tid M₀ M_sh rf) :
    (TRegs.merge r1 r2).Matches L cid tid M₀ M_sh rf := by
  constructor
  · intro idx v hv
    simp only [TRegs.get] at hv
    cases hl : (TRegs.merge r1 r2).lookup (tyKey .pred, idx) with
    | none => rw [hl] at hv; simp [TVal.eval] at hv
    | some tv =>
      rw [hl] at hv; have h2 := (TRegs.lookup_merge_eq hl).2
      exact hm.1 idx v (by simp [TRegs.get, h2, hv])
  · intro w idx v hv
    simp only [TRegs.get] at hv
    cases hl : (TRegs.merge r1 r2).lookup (tyKey (.bits w), idx) with
    | none => rw [hl] at hv; simp [TVal.eval] at hv
    | some tv =>
      rw [hl] at hv; have h2 := (TRegs.lookup_merge_eq hl).2
      exact hm.2 w idx v (by simp [TRegs.get, h2, hv])

/-! ## 3. Bitwise & Tile Arithmetic + Exact Evaluation of `transpose_fp32` `TVal`s -/

private theorem nat_and_neg4_32 {n : Nat} (hn : n < 2 ^ 32) :
    n &&& (2 ^ 32 - 4) = n / 4 * 4 := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_and]
  have hmask : (2 ^ 32 - 4 : Nat).testBit k = decide (2 ≤ k ∧ k < 32) := by
    have h4 : (2 ^ 32 - 4 : Nat) = 4 * (2 ^ 30 - 1) := by decide
    rw [h4, show (4 : Nat) = 2 ^ 2 by rfl, Nat.testBit_two_pow_mul]
    by_cases hk2 : k < 2
    · simp [show ¬ (2 ≤ k) by omega]
    · have hk2' : 2 ≤ k := by omega
      simp only [hk2', decide_true, true_and, Nat.testBit_two_pow_sub_one]
      by_cases hk32 : k < 32
      · simp [show k - 2 < 30 by omega, hk32]
      · simp [show ¬ (k - 2 < 30) by omega, hk32]
  rw [hmask]
  have hrhs : (n / 4 * 4).testBit k = (decide (2 ≤ k) && n.testBit k) := by
    rw [Nat.mul_comm, show (4 : Nat) = 2 ^ 2 by rfl, Nat.testBit_two_pow_mul, Nat.testBit_div_two_pow]
    by_cases hk2 : 2 ≤ k
    · simp [hk2, show 2 + (k - 2) = k by omega]
    · simp [hk2]
  rw [hrhs]
  by_cases hk32 : k < 32
  · by_cases hk2 : 2 ≤ k <;> simp [hk2, hk32]
  · have hlt : n.testBit k = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hn (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [hlt, hk32]

private theorem nat_or_512_mul {i s : Nat} (hi : i < 512) :
    i ||| (512 * s) = i + 512 * s := by
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_or]
  have h512 : 512 * s = 2 ^ 9 * s := rfl
  rw [h512, Nat.testBit_two_pow_mul]
  by_cases hk : k < 9
  · have hlt9 : ¬ (9 ≤ k) := by omega
    simp only [hlt9, decide_false, Bool.false_and, Bool.or_false]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ 9 = 2 ^ k * 2 ^ (9 - k) := by rw [← Nat.pow_add]; congr 1; omega
    have hd : (i + 2 ^ 9 * s) / 2 ^ k = i / 2 ^ k + 2 ^ (9 - k) * s := by
      rw [hpow, Nat.mul_assoc, Nat.add_mul_div_left _ _ (Nat.two_pow_pos k)]
    have heven : (2 ^ (9 - k) * s) % 2 = 0 := by
      have : 2 ^ (9 - k) = 2 * 2 ^ (8 - k) := by
        rw [← Nat.pow_succ']; congr 1; omega
      rw [this, Nat.mul_assoc, Nat.mul_mod_right]
    rw [hd, Nat.add_mod, heven, Nat.add_zero, Nat.mod_mod]
  · have hge9 : 9 ≤ k := by omega
    have h1 : i.testBit k = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le hi (Nat.pow_le_pow_right (by decide : 0 < 2) hge9))
    simp only [h1, hge9, decide_true, Bool.true_and, Bool.false_or]
    rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
    have hpow : 2 ^ k = 2 ^ 9 * 2 ^ (k - 9) := by rw [← Nat.pow_add]; congr 1; omega
    have hd : (i + 2 ^ 9 * s) / 2 ^ k = s / 2 ^ (k - 9) := by
      have hd0 : (i + 2 ^ 9 * s) / 2 ^ 9 = s := by omega
      rw [hpow, ← Nat.div_div_eq_div_mul, hd0]
    rw [hd]

/-- Concrete launch & memory context for `deep_gemm::transpose_fp32<512, 64, 32, 128, 33>`. -/
structure TransposeCtx (G MN : ℕ) (sfBase outBase : ℤ)
    (sf : Fin G → Fin MN → Fin 32 → 𝕜) (L : Launch 𝕜) (M₀ : Mem 𝕜) : Prop where
  ntid       : L.ntid = some ⟨512, 1, 1⟩
  cluster    : L.cluster = ⟨1, 1, 1⟩
  gx         : L.nctaid.x = (MN + 63) / 64
  gy         : L.nctaid.y = G
  gz         : L.nctaid.z = 1
  mn_lt      : MN < 2 ^ 31
  safe490    : ((MN + 3) / 4 * 4 : ℤ) * 32 ≤ 2 ^ 32
  g_bound    : G * 128 ≤ 2 ^ 32
  pSf        : L.param.load 0 .w64 = some (.int sfBase)
  sf0        : 0 ≤ sfBase
  sf_lt      : sfBase < 2 ^ 64
  sf_align   : sfBase % 16 = 0
  pOut       : L.param.load 8 .w64 = some (.int outBase)
  out0       : 0 ≤ outBase
  out_lt     : outBase < 2 ^ 64
  out_align  : outBase % 4 = 0
  pMn        : L.param.load 16 .w32 = some (.int MN)
  sf_loaded  : ∀ (g : Fin G) (m : Fin MN) (k : Fin 32),
    sfBase + (((g.val * MN + m.val) * 32 + k.val : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64 ∧
    M₀.load (sfBase + (((g.val * MN + m.val) * 32 + k.val : ℕ) : ℤ) * 4).toNat .w32 =
      some (.num .fp32 (sf g m k : ExtReal 𝕜))
  out_bound  : ∀ (g : Fin G) (m : Fin MN) (k : Fin 32),
    outBase + (((g.val * 32 + k.val) * ((MN + 3) / 4 * 4) + m.val : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64
  disj_out_sf : ∀ (g1 : Fin G) (m1 : Fin MN) (k1 : Fin 32) (g2 : Fin G) (m2 : Fin MN) (k2 : Fin 32),
    RangesCellDisjoint M₀
      (outBase + (((g1.val * 32 + k1.val) * ((MN + 3) / 4 * 4) + m1.val : ℕ) : ℤ) * 4).toNat 4
      (sfBase + (((g2.val * MN + m2.val) * 32 + k2.val : ℕ) : ℤ) * 4).toNat 4
  cellsDisj  : MemRead.CellsDisjoint M₀
  cellsLe8   : M₀.CellsLe8

/-- Canonical shared-memory tile state for CTA `c` after `bar.sync 0`. -/
def SharedTileReady {G MN : ℕ} {sf : Fin G → Fin MN → Fin 32 → 𝕜} {L : Launch 𝕜}
    (c : Fin L.nctaid.size) (hgy : (L.nctaid.pos c.val).y < G)
    (hbx : (L.nctaid.pos c.val).x * 64 < MN) (M_sh : Mem 𝕜) : Prop :=
  let bx := (L.nctaid.pos c.val).x
  let gy := (L.nctaid.pos c.val).y
  let mStart := bx * 64
  let mTile := min (MN - mStart) 64
  ∀ (mLoc : Nat) (hm : mLoc < mTile) (k : Nat) (hk : k < 32),
    M_sh.rd ((mLoc * 33 + k) * 4) =
      some ⟨.w32, .num .fp32 (sf ⟨gy, hgy⟩ ⟨mStart + mLoc, by omega⟩ ⟨k, hk⟩ : ExtReal 𝕜)⟩

private theorem mem_load_of_rd_w32 {M : Mem 𝕜} {a : Addr} {v : Val 𝕜}
    (h : M.rd a = some ⟨.w32, v⟩) : M.load a .w32 = some v := by
  have hc : MemRead.cellAt? M a .w32 = some v := by
    simp [MemRead.cellAt?, Mem.memRead_rd, h]
  simp [MemRead.load, hc]

private theorem add_s64_mod_eq (x y : ℤ) :
    (toSigned .w64 x + toSigned .w64 y) % 2 ^ 64 = (x + y) % 2 ^ 64 := by
  simp only [toSigned, Width.bits]; split_ifs <;> omega

section CtxEval
variable {G MN : ℕ} {sfBase outBase : ℤ} {sf : Fin G → Fin MN → Fin 32 → 𝕜}
  {L : Launch 𝕜} {M₀ M_sh : Mem 𝕜} (C : TransposeCtx G MN sfBase outBase sf L M₀)
include C

private theorem ctx_cta_not_clustered (cid : Nat) : (L.cta cid).clustered = false := by
  simp [Launch.cta, Launch.clustered, C.cluster, Dim3.size]

private theorem ctx_sharedBase_zero (cid tid : Nat) : (L.cta cid).sharedBase tid = 0 := by
  simp [Launch.sharedBase, ctx_cta_not_clustered C]

private theorem ctx_bx_lt (c : Fin L.nctaid.size) : (L.nctaid.pos c.val).x < (MN + 63) / 64 := by
  have h := (dim3_pos_lt c.isLt).1; rwa [C.gx] at h

private theorem ctx_gy_lt (c : Fin L.nctaid.size) : (L.nctaid.pos c.val).y < G := by
  have h := (dim3_pos_lt c.isLt).2.1; rwa [C.gy] at h

private theorem ctx_mStart_lt (c : Fin L.nctaid.size) : (L.nctaid.pos c.val).x * 64 < MN := by
  have := ctx_bx_lt C c; omega

private theorem ctx_sreg_ctaidX (c : Fin L.nctaid.size) (i : Fin 512) :
    (L.cta c.val).sreg i.val .ctaidX = some (L.nctaid.pos c.val).x := by
  simp [Launch.sreg, Launch.cta, Launch.rankOf, Launch.clustered, Dim3.pos, Dim3.size, C.cluster]

private theorem ctx_sreg_ctaidY (c : Fin L.nctaid.size) (i : Fin 512) :
    (L.cta c.val).sreg i.val .ctaidY = some (L.nctaid.pos c.val).y := by
  simp [Launch.sreg, Launch.cta, Launch.rankOf, Launch.clustered, Dim3.pos, Dim3.size, C.cluster]

private theorem ctx_sreg_tidX (c : Fin L.nctaid.size) (i : Fin 512) :
    (L.cta c.val).sreg i.val .tidX = some i.val := by
  simp [Launch.sreg, Launch.cta, Launch.localTid, Launch.clustered, Dim3.size, C.cluster, C.ntid, Nat.mod_eq_of_lt i.isLt]

private theorem eval_tvMStart (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvMStart.eval L c.val i.val M₀ M_sh = some (.int (((L.nctaid.pos c.val).x * 64 : ℕ) : ℤ)) := by
  have hbx := ctx_bx_lt C c; have hmn := C.mn_lt
  simp only [tvMStart, TVal.eval, ctx_sreg_ctaidX C c i, Option.map_some, Width.bits]
  have hmin : min (6 : ℤ).toNat 32 = 6 := by decide
  rw [hmin, show ((L.nctaid.pos c.val).x : ℤ) % 2 ^ 32 = (L.nctaid.pos c.val).x from Int.emod_eq_of_lt (by omega) (by omega),
      Int.emod_eq_of_lt (by omega) (by omega)]
  push_cast; ring_nf

private theorem eval_tvMTile (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvMTile.eval L c.val i.val M₀ M_sh =
      some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := by
  have hms := ctx_mStart_lt C c; have hmn := C.mn_lt
  simp only [tvMTile, TVal.eval, C.pMn, eval_tvMStart C M_sh c i, ITy.read, toSigned, Width.bits]
  have h1 : ¬ ((2 : ℤ) ^ (32 - 1) ≤ (MN : ℤ)) := by omega
  have h2 : ¬ ((2 : ℤ) ^ (32 - 1) ≤ (((L.nctaid.pos c.val).x * 64 : ℕ) : ℤ)) := by omega
  simp only [h1, h2, ↓reduceIte, IBin.eval]
  rw [show ((MN : ℤ) - (((L.nctaid.pos c.val).x * 64 : ℕ) : ℤ)) % 2 ^ 32 =
        (MN : ℤ) - (((L.nctaid.pos c.val).x * 64 : ℕ) : ℤ) from Int.emod_eq_of_lt (by omega) (by omega)]
  rw [Int.emod_eq_of_lt (by omega) (by omega)]
  congr 2; omega

private theorem eval_tvMnPad (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvMnPad.eval L c.val i.val M₀ M_sh = some (.int (((MN + 3) / 4 * 4 : ℕ) : ℤ)) := by
  have hmn := C.mn_lt
  simp only [tvMnPad, TVal.eval, C.pMn, ITy.read, toSigned, Width.bits]
  have h1 : ¬ ((2 : ℤ) ^ (32 - 1) ≤ (MN : ℤ)) := by omega
  have h2 : ¬ ((2 : ℤ) ^ (32 - 1) ≤ (3 : ℤ)) := by omega
  simp only [h1, h2, ↓reduceIte, IBin.eval]
  rw [show ((MN : ℤ) + 3) % 2 ^ 32 = (MN : ℤ) + 3 from Int.emod_eq_of_lt (by omega) (by omega)]
  have hb1 : bitsOf .w32 ((MN : ℤ) + 3) = MN + 3 := by
    simp only [bitsOf, Width.bits]
    rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega
  have hb2 : bitsOf .w32 ((-4 : ℤ) % 2 ^ 32) = 2 ^ 32 - 4 := by decide
  change some (Val.int (((bitsOf .w32 ((MN : ℤ) + 3) &&& bitsOf .w32 ((-4 : ℤ) % 2 ^ 32) : ℕ) : ℤ) % 2 ^ 32)) = _
  rw [hb1, hb2, nat_and_neg4_32 (by omega), Int.emod_eq_of_lt (by omega) (by omega)]

private theorem eval_tvG128 (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvG128.eval L c.val i.val M₀ M_sh = some (.int (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ)) := by
  have hgy := ctx_gy_lt C c; have hgb := C.g_bound
  simp only [tvG128, TVal.eval, ctx_sreg_ctaidY C c i, Option.map_some, Width.bits]
  have hmin : min (7 : ℤ).toNat 32 = 7 := by decide
  rw [hmin, show ((L.nctaid.pos c.val).y : ℤ) % 2 ^ 32 = (L.nctaid.pos c.val).y from Int.emod_eq_of_lt (by omega) (by omega),
      Int.emod_eq_of_lt (by omega) (by omega)]
  push_cast; ring_nf

private theorem eval_tvOutGrp (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvOutGrp.eval L c.val i.val M₀ M_sh =
      some (.int (outBase + (((L.nctaid.pos c.val).y * 128 * ((MN + 3) / 4 * 4) : ℕ) : ℤ))) := by
  have hgy := ctx_gy_lt C c; have hms := ctx_mStart_lt C c; have hmn := C.mn_lt; have hgb := C.g_bound
  have hob := C.out_bound ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨(L.nctaid.pos c.val).x * 64, hms⟩ ⟨0, by decide⟩
  dsimp only at hob
  have ho0 := C.out0; have holt := C.out_lt
  simp only [tvOutGrp, TVal.eval, C.pOut, eval_tvG128 C M_sh c i, eval_tvMnPad C M_sh c i,
    ITy.read, Width.dbl, Width.bits, IBin.eval]
  have hmw : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (((MN + 3) / 4 * 4 : ℕ) : ℤ) < 2 ^ 64 := by
    have h1 : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) < 2 ^ 32 := by omega
    have h2 : (((MN + 3) / 4 * 4 : ℕ) : ℤ) ≤ 2 ^ 31 := by omega
    have h1_0 : (0 : ℤ) ≤ (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) := by positivity
    have h2_0 : (0 : ℤ) ≤ (((MN + 3) / 4 * 4 : ℕ) : ℤ) := by positivity
    nlinarith
  have hsum_lt : outBase + (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (((MN + 3) / 4 * 4 : ℕ) : ℤ) < 2 ^ 64 := by
    have : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (((MN + 3) / 4 * 4 : ℕ) : ℤ) ≤
        ((((L.nctaid.pos c.val).y * 32 + 0) * ((MN + 3) / 4 * 4) + (L.nctaid.pos c.val).x * 64 : ℕ) : ℤ) * 4 := by
      push_cast; nlinarith
    omega
  change some (Val.int (𝕜 := 𝕜) ((toSigned .w64 outBase + toSigned .w64 ((((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (((MN + 3) / 4 * 4 : ℕ) : ℤ) % 2 ^ 64)) % 2 ^ 64)) = _
  rw [Int.emod_eq_of_lt (by positivity) hmw, add_s64_mod_eq, Int.emod_eq_of_lt (by positivity) hsum_lt]
  congr 2

private theorem eval_tvSfTile (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvSfTile.eval L c.val i.val M₀ M_sh =
      some (.int (sfBase + ((((L.nctaid.pos c.val).y * MN + (L.nctaid.pos c.val).x * 64) * 32 : ℕ) : ℤ) * 4)) := by
  have hgy := ctx_gy_lt C c; have hbx := ctx_bx_lt C c; have hms := ctx_mStart_lt C c
  have hmn := C.mn_lt; have hgb := C.g_bound; have hs0 := C.sf0
  have hsfb := (C.sf_loaded ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨(L.nctaid.pos c.val).x * 64, hms⟩ ⟨0, by decide⟩).1
  dsimp only at hsfb
  simp only [tvSfTile, TVal.eval, C.pSf, C.pMn, eval_tvG128 C M_sh c i, ctx_sreg_ctaidX C c i,
    Option.map_some, ITy.read, Width.dbl, Width.bits, IBin.eval]
  have hm1 : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (MN : ℤ) < 2 ^ 64 := by
    have h1 : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) < 2 ^ 32 := by omega
    have h1_0 : (0 : ℤ) ≤ (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) := by positivity
    nlinarith
  have hm2 : (((L.nctaid.pos c.val).x : ℕ) : ℤ) * 8192 < 2 ^ 64 := by omega
  change some (Val.int (𝕜 := 𝕜) ((toSigned .w64 sfBase + toSigned .w64 ((toSigned .w64 ((((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (MN : ℤ) % 2 ^ 64) +
    toSigned .w64 (((L.nctaid.pos c.val).x : ℤ) % 2 ^ 32 * 8192 % 2 ^ 64)) % 2 ^ 64)) % 2 ^ 64)) = _
  rw [show ((L.nctaid.pos c.val).x : ℤ) % 2 ^ 32 = (L.nctaid.pos c.val).x from Int.emod_eq_of_lt (by omega) (by omega),
      Int.emod_eq_of_lt (by positivity) hm1, Int.emod_eq_of_lt (by positivity) hm2, add_s64_mod_eq, add_s64_mod_eq]
  have hsum_inner : (((L.nctaid.pos c.val).y * 128 : ℕ) : ℤ) * (MN : ℤ) + (((L.nctaid.pos c.val).x : ℕ) : ℤ) * 8192 =
      ((((L.nctaid.pos c.val).y * MN + (L.nctaid.pos c.val).x * 64) * 32 : ℕ) : ℤ) * 4 := by
    push_cast; ring
  rw [hsum_inner, Int.emod_eq_of_lt (by omega) (by omega),
      Int.emod_eq_of_lt (by omega) (by omega)]

private theorem eval_tvGuard0 (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    tvGuard0.eval L c.val i.val M₀ M_sh =
      some (.int (if i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8 then 1 else 0)) := by
  have hi := i.isLt
  simp only [tvGuard0, TVal.eval, ctx_sreg_tidX C c i, eval_tvMTile C M_sh c i, Option.map_some, Width.bits]
  have hmin : min (3 : ℤ).toNat 32 = 3 := by decide
  rw [hmin, show (i.val : ℤ) % 2 ^ 32 = i.val from Int.emod_eq_of_lt (by omega) (by omega),
      show (((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 3) % 2 ^ 32 =
        ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 3 from Int.emod_eq_of_lt (by omega) (by omega)]
  simp only [reduceCtorEq, ↓reduceIte, Cmp.eval, decide_eq_true_eq]
  by_cases hlt : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8
  · have hge : ¬ (((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 3 ≤ (i.val : ℤ)) := by omega
    simp only [hlt, hge, ↓reduceIte]; rfl
  · have hge : ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 3 ≤ (i.val : ℤ) := by omega
    simp only [hlt, hge, ↓reduceIte]; rfl

private theorem eval_tvSfAddrLane (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512)
    (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4) :
    (tvSfAddrLane j.val).eval L c.val i.val M₀ M_sh =
      some (.int (sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
        ((i.val % 8) * 4 + j.val) : ℕ) : ℤ) * 4)) := by
  have hgy := ctx_gy_lt C c; have hms := ctx_mStart_lt C c; have hs0 := C.sf0
  have hm_lt : (L.nctaid.pos c.val).x * 64 + i.val / 8 < MN := by omega
  have hk_lt : (i.val % 8) * 4 + j.val < 32 := by omega
  have hsfb := (C.sf_loaded ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨_, hm_lt⟩ ⟨_, hk_lt⟩).1
  dsimp only at hsfb
  have hbase_eq : tvSfAddr.eval L c.val i.val M₀ M_sh =
      some (.int (sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
        (i.val % 8) * 4 : ℕ) : ℤ) * 4)) := by
    simp only [tvSfAddr, TVal.eval, eval_tvSfTile C M_sh c i, ctx_sreg_tidX C c i,
      Option.map_some, ITy.read, Width.dbl, Width.bits, IBin.eval]
    have hi := i.isLt
    change some (Val.int (𝕜 := 𝕜) ((toSigned .w64 (sfBase + ((((L.nctaid.pos c.val).y * MN + (L.nctaid.pos c.val).x * 64) * 32 : ℕ) : ℤ) * 4) +
      toSigned .w64 ((i.val : ℤ) % 2 ^ 32 * 16 % 2 ^ 64)) % 2 ^ 64)) = _
    rw [show (i.val : ℤ) % 2 ^ 32 = i.val from Int.emod_eq_of_lt (by omega) (by omega),
        show ((i.val : ℤ) * 16) % 2 ^ 64 = (i.val : ℤ) * 16 from Int.emod_eq_of_lt (by omega) (by omega),
        add_s64_mod_eq]
    have harith : sfBase + ((((L.nctaid.pos c.val).y * MN + (L.nctaid.pos c.val).x * 64) * 32 : ℕ) : ℤ) * 4 +
        (i.val : ℤ) * 16 =
        sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
          (i.val % 8) * 4 : ℕ) : ℤ) * 4 := by
      have hdiv : i.val = 8 * (i.val / 8) + i.val % 8 := (Nat.div_add_mod i.val 8).symm
      push_cast; linarith [show (i.val : ℤ) = 8 * (i.val / 8 : ℕ) + (i.val % 8 : ℕ) by exact_mod_cast hdiv]
    rw [harith, Int.emod_eq_of_lt (by positivity) (by omega)]
  rcases j with ⟨jv, hjv⟩
  cases jv with
  | zero => simpa [tvSfAddrLane] using hbase_eq
  | succ j' =>
    have hsfb' : sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
        ((i.val % 8) * 4 + (j' + 1)) : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64 := hsfb
    simp only [tvSfAddrLane, beq_iff_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte,
      TVal.eval, hbase_eq, ITy.read, IBin.eval, Width.bits]
    change some (Val.int (𝕜 := 𝕜) ((toSigned .w64 _ + toSigned .w64 _) % 2 ^ 64)) = _
    rw [add_s64_mod_eq]
    have harith : sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
        (i.val % 8) * 4 : ℕ) : ℤ) * 4 + ((j' + 1 : ℕ) : ℤ) * 4 =
        sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
        ((i.val % 8) * 4 + (j' + 1)) : ℕ) : ℤ) * 4 := by push_cast; ring
    rw [harith, Int.emod_eq_of_lt (by positivity) (by omega)]

private theorem eval_tvSmemAddrLane (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (j : Fin 4) :
    (tvSmemAddrLane j.val).eval L c.val i.val M₀ M_sh =
      some (.int ((((i.val / 8) * 33 + (i.val % 8) * 4 + j.val) * 4 : ℕ) : ℤ)) := by
  have hi := i.isLt
  have hbase : tvSmemBase.eval L c.val i.val M₀ M_sh =
      some (.int ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ)) := by
    simp only [tvSmemBase, TVal.eval, ctx_sharedBase_zero C c.val i.val, ctx_sreg_tidX C c i,
      Option.map_some, ITy.read, Width.bits, IBin.eval, reduceCtorEq, ↓reduceIte]
    have hmin3 : min (3 : ℤ).toNat 32 = 3 := by decide
    have hmin2 : min (2 : ℤ).toNat 32 = 2 := by decide
    rw [hmin3, hmin2, show (i.val : ℤ) % 2 ^ 32 = i.val from Int.emod_eq_of_lt (by omega) (by omega)]
    have hdiv8 : (i.val : ℤ) / 2 ^ 3 = ((i.val / 8 : ℕ) : ℤ) := by omega
    have hshl2 : (i.val : ℤ) * 2 ^ 2 = ((i.val * 4 : ℕ) : ℤ) := by push_cast; ring
    rw [hdiv8, hshl2,
        show ((i.val / 8 : ℕ) : ℤ) % 2 ^ 32 = (i.val / 8 : ℕ) from Int.emod_eq_of_lt (by omega) (by omega),
        show ((i.val * 4 : ℕ) : ℤ) % 2 ^ 32 = (i.val * 4 : ℕ) from Int.emod_eq_of_lt (by omega) (by omega)]
    have h1 : toSigned .w32 ((i.val / 8 : ℕ) : ℤ) = (i.val / 8 : ℕ) := by
      simp only [toSigned, Width.bits]; split_ifs <;> omega
    have h2 : toSigned .w32 ((i.val * 4 : ℕ) : ℤ) = (i.val * 4 : ℕ) := by
      simp only [toSigned, Width.bits]; split_ifs <;> omega
    rw [h1, h2]
    have hsum : ((i.val / 8 : ℕ) : ℤ) + ((i.val * 4 : ℕ) : ℤ) = (((i.val / 8) * 33 + (i.val % 8) * 4 : ℕ) : ℤ) := by
      have hdiv : i.val = 8 * (i.val / 8) + i.val % 8 := (Nat.div_add_mod i.val 8).symm
      omega
    rw [hsum, show ((((i.val / 8) * 33 + (i.val % 8) * 4 : ℕ) : ℤ)) % 2 ^ 32 =
          (((i.val / 8) * 33 + (i.val % 8) * 4 : ℕ) : ℤ) from Int.emod_eq_of_lt (by omega) (by omega)]
    have hmul4 : ((((i.val / 8) * 33 + (i.val % 8) * 4 : ℕ) : ℤ)) * 2 ^ 2 =
        ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ) := by push_cast; ring
    rw [hmul4, show (((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ)) % 2 ^ 32 =
          ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ) from Int.emod_eq_of_lt (by omega) (by omega),
        show (((0 : ℕ) + 0 : ℤ) % 2 ^ 32) = 0 by decide]
    have h3 : toSigned .w32 (0 : ℤ) = 0 := by decide
    have h4 : toSigned .w32 (((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ)) =
        ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ) := by
      simp only [toSigned, Width.bits]; split_ifs <;> omega
    rw [h3, h4, Int.zero_add, Int.emod_eq_of_lt (by omega) (by omega)]
  rcases j with ⟨jv, hjv⟩
  cases jv with
  | zero => simpa [tvSmemAddrLane] using hbase
  | succ j' =>
    simp only [tvSmemAddrLane, beq_iff_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte,
      TVal.eval, hbase, ITy.read, Width.bits, IBin.eval]
    have h1 : toSigned .w32 ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ) =
        ((((i.val / 8) * 33 + (i.val % 8) * 4) * 4 : ℕ) : ℤ) := by
      simp only [toSigned, Width.bits]; split_ifs <;> omega
    have h2 : toSigned .w32 ((((j' + 1 : ℕ) : ℤ) * 4)) = (((j' + 1 : ℕ) : ℤ) * 4) := by
      simp only [toSigned, Width.bits]; split_ifs <;> omega
    rw [h1, h2, Int.emod_eq_of_lt (by omega) (by omega)]
    congr 2; push_cast; ring

private theorem eval_tvIdx (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4) :
    (tvIdx s.val).eval L c.val i.val M₀ M_sh = some (.int ((i.val + 512 * s.val : ℕ) : ℤ)) := by
  have hi := i.isLt
  rcases s with ⟨sv, hsv⟩
  cases sv with
  | zero =>
    simp only [tvIdx, beq_self_eq_true, ↓reduceIte, TVal.eval, ctx_sreg_tidX C c i, Option.map_some, Width.bits]
    rw [Int.emod_eq_of_lt (by omega) (by omega)]; simp
  | succ s' =>
    simp only [tvIdx, beq_iff_eq, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte,
      TVal.eval, ctx_sreg_tidX C c i, Option.map_some, ITy.read, IBin.eval, Width.bits, reduceCtorEq]
    have h1 : bitsOf .w32 ((i.val : ℤ) % 2 ^ 32) = i.val := by
      simp only [bitsOf, Width.bits]
      rw [Int.emod_eq_of_lt (by omega) (by omega), Int.emod_eq_of_lt (by omega) (by omega)]; rfl
    have h2 : bitsOf .w32 (512 * ((s' + 1 : ℕ) : ℤ)) = 512 * (s' + 1) := by
      simp only [bitsOf, Width.bits]
      rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega
    rw [h1, h2, nat_or_512_mul hi, Int.emod_eq_of_lt (by omega) (by omega)]

private theorem eval_tvStageGuard (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4) :
    (tvStageGuard s.val).eval L c.val i.val M₀ M_sh =
      some (.int (if i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 then 1 else 0)) := by
  have hcond : ∀ t : Fin 4, (tvStageCond t.val).eval L c.val i.val M₀ M_sh =
      some (.int (if i.val + 512 * t.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 then 1 else 0)) := by
    intro t
    simp only [tvStageCond, TVal.eval, eval_tvIdx C M_sh c i t, eval_tvMTile C M_sh c i, Width.bits]
    have hmin : min (5 : ℤ).toNat 32 = 5 := by decide
    rw [hmin, show (((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 5) % 2 ^ 32 =
          ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 5 from Int.emod_eq_of_lt (by omega) (by omega)]
    simp only [reduceCtorEq, ↓reduceIte, Cmp.eval, decide_eq_true_eq]
    by_cases hlt : i.val + 512 * t.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32
    · have hge : ¬ (((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 5 ≤ ((i.val + 512 * t.val : ℕ) : ℤ)) := by omega
      simp only [hlt, hge, ↓reduceIte]
    · have hge : ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) * 2 ^ 5 ≤ ((i.val + 512 * t.val : ℕ) : ℤ) := by omega
      simp only [hlt, hge, ↓reduceIte]; rfl
  rcases s with ⟨sv, hsv⟩
  cases sv with
  | zero =>
    simp only [tvStageGuard, TVal.eval, hcond ⟨0, by decide⟩]
    by_cases h0 : i.val + 512 * 0 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
      simp only [h0, ↓reduceIte] <;> rfl
  | succ s1 =>
    cases s1 with
    | zero =>
      simp only [tvStageGuard, TVal.eval, hcond ⟨0, by decide⟩, hcond ⟨1, by decide⟩]
      by_cases h0 : i.val + 512 * 0 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
      by_cases h1 : i.val + 512 * 1 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
      first | (simp only [h0, h1, ↓reduceIte]; rfl) | omega
    | succ s2 =>
      cases s2 with
      | zero =>
        simp only [tvStageGuard, TVal.eval, hcond ⟨0, by decide⟩, hcond ⟨1, by decide⟩, hcond ⟨2, by decide⟩]
        by_cases h0 : i.val + 512 * 0 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
        by_cases h1 : i.val + 512 * 1 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
        by_cases h2 : i.val + 512 * 2 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
        first | (simp only [h0, h1, h2, ↓reduceIte]; rfl) | omega
      | succ s3 =>
        cases s3 with
        | zero =>
          simp only [tvStageGuard, TVal.eval, hcond ⟨0, by decide⟩, hcond ⟨1, by decide⟩,
            hcond ⟨2, by decide⟩, hcond ⟨3, by decide⟩]
          by_cases h0 : i.val + 512 * 0 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
          by_cases h1 : i.val + 512 * 1 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
          by_cases h2 : i.val + 512 * 2 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
          by_cases h3 : i.val + 512 * 3 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 <;>
          first | (simp only [h0, h1, h2, h3, ↓reduceIte]; rfl) | omega
        | succ _ => omega

private theorem eval_tvMTile16 (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) :
    (TVal.cvtU .w16 .w32 tvMTile).eval L c.val i.val M₀ M_sh =
      some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := by
  simp only [TVal.eval, eval_tvMTile C M_sh c i, Width.bits]
  rw [show ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) % 2 ^ 32 =
        (min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) from Int.emod_eq_of_lt (by omega) (by omega),
      Int.emod_eq_of_lt (by omega) (by omega)]

private theorem eval_tvK_and_tvMLoc (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4) :
    let mTile := min (MN - (L.nctaid.pos c.val).x * 64) 64
    let idx := i.val + 512 * s.val
    (tvK s.val).eval L c.val i.val M₀ M_sh = some (.int ((idx / mTile : ℕ) : ℤ)) ∧
    (tvMLoc s.val).eval L c.val i.val M₀ M_sh = some (.int ((idx % mTile : ℕ) : ℤ)) := by
  intro mTile idx
  have hms := ctx_mStart_lt C c
  have hmt_pos : 0 < mTile := by simp only [mTile]; omega
  have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
  have hidx_lt : idx < 2048 := by have := i.isLt; have := s.isLt; omega
  have hidx_mod32 : (idx : ℤ) % 2 ^ 32 = idx := Int.emod_eq_of_lt (by omega) (by omega)
  have hidx_mod16 : (idx : ℤ) % 2 ^ 16 = idx := Int.emod_eq_of_lt (by omega) (by omega)
  have hmt_mod32 : (mTile : ℤ) % 2 ^ 32 = mTile := Int.emod_eq_of_lt (by omega) (by omega)
  have hmt_mod16 : (mTile : ℤ) % 2 ^ 16 = mTile := Int.emod_eq_of_lt (by omega) (by omega)
  have hle : idx / mTile ≤ idx := Nat.div_le_self _ _
  have hk16 : (tvK16 s.val).eval L c.val i.val M₀ M_sh = some (.int ((idx / mTile : ℕ) : ℤ)) := by
    simp only [tvK16, TVal.eval, eval_tvIdx C M_sh c i s, eval_tvMTile C M_sh c i, Width.bits, ITy.read]
    change (match IBin.eval IBin.div ⟨Basic.u, Width.w16⟩ ((idx : ℤ) % 2 ^ 32 % 2 ^ 16) ((mTile : ℤ) % 2 ^ 32 % 2 ^ 16) with
      | some r => some (Val.int (𝕜 := 𝕜) (r % 2 ^ 16)) | none => none) = _
    rw [hidx_mod32, hidx_mod16, hmt_mod32, hmt_mod16]
    simp only [IBin.eval, show ((mTile : ℕ) : ℤ) ≠ 0 by omega, reduceCtorEq, false_and, or_self, ↓reduceIte]
    have hdiv_eq : (idx : ℤ).tdiv (mTile : ℤ) = ((idx / mTile : ℕ) : ℤ) := by
      rw [Int.tdiv_eq_ediv_of_nonneg (Nat.cast_nonneg _), ← Int.natCast_ediv]
    rw [hdiv_eq, Int.emod_eq_of_lt (Nat.cast_nonneg _) (by omega)]
  constructor
  · simp only [tvK, TVal.eval, hk16, Width.bits]
    have hdiv_lt16 : ((idx / mTile : ℕ) : ℤ) < 2 ^ 16 := by omega
    rw [show ((idx / mTile : ℕ) : ℤ) % 2 ^ 16 = (idx / mTile : ℕ) from Int.emod_eq_of_lt (Nat.cast_nonneg _) hdiv_lt16,
        Int.emod_eq_of_lt (Nat.cast_nonneg _) (by omega)]
  · simp only [tvMLoc, TVal.eval, eval_tvIdx C M_sh c i s, eval_tvMTile C M_sh c i, hk16, Width.bits, ITy.read]
    have hmul_le : (idx / mTile) * mTile ≤ idx := Nat.div_mul_le_self idx mTile
    have hmul_lt15 : ((idx / mTile : ℕ) : ℤ) * (mTile : ℤ) < 2 ^ 15 := by
      have : (idx / mTile) * mTile < 2048 := by omega
      have hcast : (((idx / mTile) * mTile : ℕ) : ℤ) < 2 ^ 15 := by omega
      simpa [Nat.cast_mul] using hcast
    have h1 : ¬ ((2 : ℤ) ^ (16 - 1) ≤ ((idx / mTile : ℕ) : ℤ)) := by omega
    have h2 : ¬ ((2 : ℤ) ^ (16 - 1) ≤ (mTile : ℤ)) := by omega
    have h3 : ¬ ((2 : ℤ) ^ (16 - 1) ≤ (idx : ℤ)) := by omega
    have h4 : ¬ ((2 : ℤ) ^ (16 - 1) ≤ (((idx / mTile : ℕ) : ℤ) * (mTile : ℤ))) := by omega
    change some (Val.int (𝕜 := 𝕜) ((toSigned .w16 ((idx : ℤ) % 2 ^ 32 % 2 ^ 16) -
      toSigned .w16 ((toSigned .w16 ((idx / mTile : ℕ) : ℤ) * toSigned .w16 ((mTile : ℤ) % 2 ^ 32 % 2 ^ 16)) % 2 ^ 16)) % 2 ^ 16 % 2 ^ 16 % 2 ^ 32)) = _
    rw [hidx_mod32, hidx_mod16, hmt_mod32, hmt_mod16]
    simp only [toSigned, Width.bits, h1, h2, h3, ↓reduceIte]
    rw [show (((idx / mTile : ℕ) : ℤ) * (mTile : ℤ)) % 2 ^ 16 = ((idx / mTile : ℕ) : ℤ) * (mTile : ℤ) from
          Int.emod_eq_of_lt (by positivity) (by omega)]
    simp only [h4, ↓reduceIte]
    have hsub : (idx : ℤ) - ((idx / mTile : ℕ) : ℤ) * (mTile : ℤ) = ((idx % mTile : ℕ) : ℤ) := by
      have hdm : mTile * (idx / mTile) + idx % mTile = idx := Nat.div_add_mod idx mTile
      rw [Nat.mul_comm] at hdm
      have hcast : (((idx / mTile) * mTile + idx % mTile : ℕ) : ℤ) = (idx : ℤ) := by exact_mod_cast hdm
      simp only [Nat.cast_add, Nat.cast_mul] at hcast; linarith
    rw [hsub]
    have hmod_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
    rw [show ((idx % mTile : ℕ) : ℤ) % 2 ^ 16 = (idx % mTile : ℕ) from Int.emod_eq_of_lt (by omega) (by omega),
        show ((idx % mTile : ℕ) : ℤ) % 2 ^ 16 = (idx % mTile : ℕ) from Int.emod_eq_of_lt (by omega) (by omega),
        Int.emod_eq_of_lt (by omega) (by omega)]

private theorem eval_tvShRd (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4)
    (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32) :
    let mTile := min (MN - (L.nctaid.pos c.val).x * 64) 64
    let idx := i.val + 512 * s.val
    (tvShRd s.val).eval L c.val i.val M₀ M_sh =
      some (.int ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ)) := by
  intro mTile idx
  obtain ⟨hk, hm⟩ := eval_tvK_and_tvMLoc C M_sh c i s
  have hms := ctx_mStart_lt C c
  have hmt_pos : 0 < mTile := by simp only [mTile]; omega
  have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
  have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
  have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
  simp only [tvShRd, TVal.eval, ctx_sharedBase_zero C c.val i.val, hk, hm, ITy.read, Width.bits, IBin.eval,
    reduceCtorEq, ↓reduceIte]
  have hmin2 : min (2 : ℤ).toNat 32 = 2 := by decide
  rw [hmin2]
  have hmad_lt : ((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ) < 2 ^ 32 := by omega
  rw [show (((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ)) % 2 ^ 32 =
        ((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ) from Int.emod_eq_of_lt (by positivity) hmad_lt,
      show ((((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ)) * 2 ^ 2) % 2 ^ 32 =
        (((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ)) * 2 ^ 2 from Int.emod_eq_of_lt (by positivity) (by omega),
      show (((0 : ℕ) + 0 : ℤ) % 2 ^ 32) = 0 by decide]
  have heq : ((((idx % mTile : ℕ) : ℤ) * 33 + ((idx / mTile : ℕ) : ℤ)) * 2 ^ 2) =
      ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ) := by push_cast; ring
  have h0 : toSigned .w32 (0 : ℤ) = 0 := by decide
  have h1 : toSigned .w32 ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ) =
      ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ) := by
    simp only [toSigned, Width.bits]; split_ifs <;> omega
  have hmod32 : (((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ)) % 2 ^ 32 =
      ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ) := Int.emod_eq_of_lt (by omega) (by omega)
  have hmod64 : (((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ)) % 2 ^ 64 =
      ((((idx % mTile) * 33 + (idx / mTile)) * 4 : ℕ) : ℤ) := Int.emod_eq_of_lt (by omega) (by omega)
  rw [heq, h0, h1, Int.zero_add, hmod32, hmod32, hmod64, hmod64, hmod32]

private theorem eval_tvOutAddr (M_sh : Mem 𝕜) (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4)
    (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32) :
    let mStart := (L.nctaid.pos c.val).x * 64
    let mTile := min (MN - mStart) 64
    let idx := i.val + 512 * s.val
    (tvOutAddr s.val).eval L c.val i.val M₀ M_sh =
      some (.int (outBase + ((((L.nctaid.pos c.val).y * 32 + idx / mTile) * ((MN + 3) / 4 * 4) +
        (mStart + idx % mTile) : ℕ) : ℤ) * 4)) := by
  intro mStart mTile idx
  obtain ⟨hk, hm⟩ := eval_tvK_and_tvMLoc C M_sh c i s
  have hgy := ctx_gy_lt C c; have hms := ctx_mStart_lt C c
  have hmn := C.mn_lt; have h490 := C.safe490; have ho0 := C.out0
  have hmt_pos : 0 < mTile := by simp only [mTile]; omega
  have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
  have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
  have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
  have hm_full : mStart + idx % mTile < MN := by
    have hmt_le_sub : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
  have hob := C.out_bound ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨mStart + idx % mTile, hm_full⟩ ⟨idx / mTile, hk_lt⟩
  dsimp only at hob
  simp only [tvOutAddr, TVal.eval, eval_tvOutGrp C M_sh c i, eval_tvMnPad C M_sh c i, eval_tvMStart C M_sh c i,
    hk, hm, ITy.read, Width.dbl, Width.bits, IBin.eval]
  change some (Val.int (𝕜 := 𝕜) ((toSigned .w64 (outBase + (((L.nctaid.pos c.val).y * 128 * ((MN + 3) / 4 * 4) : ℕ) : ℤ)) +
    toSigned .w64 (((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) +
      (toSigned .w32 (mStart : ℤ) + toSigned .w32 ((idx % mTile : ℕ) : ℤ)) % 2 ^ 32) % 2 ^ 32 * 4 % 2 ^ 64)) % 2 ^ 64)) = _
  have h1 : toSigned .w32 (mStart : ℤ) = (mStart : ℤ) := by simp only [toSigned, Width.bits]; split_ifs <;> omega
  have h2 : toSigned .w32 ((idx % mTile : ℕ) : ℤ) = ((idx % mTile : ℕ) : ℤ) := by simp only [toSigned, Width.bits]; split_ifs <;> omega
  rw [h1, h2, show ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ)) % 2 ^ 32 = (mStart : ℤ) + ((idx % mTile : ℕ) : ℤ) from
        Int.emod_eq_of_lt (by positivity) (by omega)]
  have hmad_lt : (((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ)) < 2 ^ 32 := by
    have h490' : (((MN + 3) / 4 * 4 : ℕ) : ℤ) * 32 ≤ 2 ^ 32 := by omega
    have hle_pad : (mStart : ℤ) + ((idx % mTile : ℕ) : ℤ) < (((MN + 3) / 4 * 4 : ℕ) : ℤ) := by omega
    have hk_le31 : ((idx / mTile : ℕ) : ℤ) ≤ 31 := by omega
    have hpad_nn : (0 : ℤ) ≤ (((MN + 3) / 4 * 4 : ℕ) : ℤ) := by omega
    nlinarith
  rw [show ((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ))) % 2 ^ 32 =
        (((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ)) from
        Int.emod_eq_of_lt (by positivity) hmad_lt]
  have hmw_lt : ((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ))) * 4 < 2 ^ 64 := by
    omega
  rw [show (((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ))) * 4) % 2 ^ 64 =
        ((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ))) * 4 from
        Int.emod_eq_of_lt (by positivity) hmw_lt]
  rw [add_s64_mod_eq]
  have harith : outBase + (((L.nctaid.pos c.val).y * 128 * ((MN + 3) / 4 * 4) : ℕ) : ℤ) +
      ((((MN + 3) / 4 * 4 : ℕ) : ℤ) * ((idx / mTile : ℕ) : ℤ) + ((mStart : ℤ) + ((idx % mTile : ℕ) : ℤ))) * 4 =
      outBase + ((((L.nctaid.pos c.val).y * 32 + idx / mTile) * ((MN + 3) / 4 * 4) +
        (mStart + idx % mTile) : ℕ) : ℤ) * 4 := by
    push_cast; ring
  rw [harith, Int.emod_eq_of_lt (by positivity) (by omega)]

end CtxEval

/-! ## 4. Deterministic Single-Step Semantics of `stepPureInstr`, `execPhase0`, `execPhase1` -/

/-- All unsigned `.div` subterms in `tv` have non-zero divisor in `(L, cid, tid, M₀, M_sh)`. -/
def TVal.DivOk (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) : TVal → Prop
  | .unk | .const _ | .param _ _ | .sreg _ | .shBase _ => True
  | .ibin op t a b =>
    a.DivOk L cid tid M₀ M_sh ∧ b.DivOk L cid tid M₀ M_sh ∧
    (op = .div → t.basic = .u ∧ ∀ z, b.eval L cid tid M₀ M_sh = some (.int z) → z ≠ 0) ∧
    (op ≠ .rem)
  | .shl _ a b | .shr _ a b | .mulWide _ a b | .setp _ _ a b | .pand a b =>
    a.DivOk L cid tid M₀ M_sh ∧ b.DivOk L cid tid M₀ M_sh
  | .madLo _ a b c => a.DivOk L cid tid M₀ M_sh ∧ b.DivOk L cid tid M₀ M_sh ∧ c.DivOk L cid tid M₀ M_sh
  | .cvtU _ _ a | .pnot a | .globLoad a | .shLoad a => a.DivOk L cid tid M₀ M_sh

/-- All `.param` / `.sreg` subterms in `tv` are valid in `TransposeCtx`. -/
def TVal.EnvOk : TVal → Prop
  | .unk => False
  | .const _ | .shBase _ => True
  | .param off w => (off = 0 ∧ w = .w64) ∨ (off = 8 ∧ w = .w64) ∨ (off = 16 ∧ w = .w32)
  | .sreg r => r = .ctaidX ∨ r = .ctaidY ∨ r = .tidX
  | .ibin _ _ a b | .shl _ a b | .shr _ a b | .mulWide _ a b | .setp _ _ a b | .pand a b =>
    a.EnvOk ∧ b.EnvOk
  | .madLo _ a b c => a.EnvOk ∧ b.EnvOk ∧ c.EnvOk
  | .cvtU _ _ a | .pnot a | .globLoad a | .shLoad a => a.EnvOk

private theorem eval_isPureInt {G MN : ℕ} {sfBase outBase : ℤ} {sf : Fin G → Fin MN → Fin 32 → 𝕜}
    {L : Launch 𝕜} {M₀ M_sh : Mem 𝕜} (C : TransposeCtx G MN sfBase outBase sf L M₀)
    (c : Fin L.nctaid.size) (i : Fin 512)
    {tv : TVal} (hp : tv.isPureInt = true) (he : tv.EnvOk) (hd : tv.DivOk L c.val i.val M₀ M_sh) :
    ∃ z : ℤ, tv.eval L c.val i.val M₀ M_sh = some (.int z) := by
  induction tv with
  | unk => simp [TVal.isPureInt] at hp
  | globLoad _ => simp [TVal.isPureInt] at hp
  | shLoad _ => simp [TVal.isPureInt] at hp
  | const z => exact ⟨z, rfl⟩
  | shBase off => exact ⟨((L.cta c.val).sharedBase i.val + off) % 2 ^ 32, rfl⟩
  | param off w =>
    rcases he with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · exact ⟨sfBase, C.pSf⟩
    · exact ⟨outBase, C.pOut⟩
    · exact ⟨MN, C.pMn⟩
  | sreg r =>
    rcases he with rfl | rfl | rfl
    · exact ⟨_, by simp [TVal.eval, ctx_sreg_ctaidX C c i]; rfl⟩
    · exact ⟨_, by simp [TVal.eval, ctx_sreg_ctaidY C c i]; rfl⟩
    · exact ⟨_, by simp [TVal.eval, ctx_sreg_tidX C c i]; rfl⟩
  | ibin op t a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2.1
    cases op with
    | add | sub | mulLo | mulHi | min | max | maxRelu | and | or | xor =>
      exact ⟨_, by simp [TVal.eval, hza, hzb, IBin.eval]; rfl⟩
    | rem => exact absurd rfl hd.2.2.2
    | div =>
      obtain ⟨hbu, hnz⟩ := hd.2.2.1 rfl
      have hzb_nz : t.read zb ≠ 0 := by
        simp only [ITy.read, hbu, reduceCtorEq, ↓reduceIte]; exact hnz zb hzb
      exact ⟨_, by simp [TVal.eval, hza, hzb, IBin.eval, hbu, hzb_nz]; rfl⟩
  | shl w a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2
    exact ⟨_, by simp [TVal.eval, hza, hzb]; rfl⟩
  | shr t a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2
    exact ⟨_, by simp [TVal.eval, hza, hzb]; rfl⟩
  | madLo t a b c' iha ihb ihc =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.1.2 he.2.1 hd.2.1
    obtain ⟨zc, hzc⟩ := ihc hp.2 he.2.2 hd.2.2
    exact ⟨_, by simp [TVal.eval, hza, hzb, hzc]; rfl⟩
  | mulWide t a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2
    exact ⟨_, by simp [TVal.eval, hza, hzb]; rfl⟩
  | cvtU dw sw a iha =>
    obtain ⟨za, hza⟩ := iha hp he hd
    exact ⟨_, by simp [TVal.eval, hza]; rfl⟩
  | setp cmp t a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2
    exact ⟨_, by simp [TVal.eval, hza, hzb]; rfl⟩
  | pnot a iha =>
    obtain ⟨za, hza⟩ := iha hp he hd
    exact ⟨_, by simp [TVal.eval, hza]; rfl⟩
  | pand a b iha ihb =>
    simp only [TVal.isPureInt, Bool.and_eq_true] at hp
    obtain ⟨za, hza⟩ := iha hp.1 he.1 hd.1
    obtain ⟨zb, hzb⟩ := ihb hp.2 he.2 hd.2
    exact ⟨_, by simp [TVal.eval, hza, hzb]; rfl⟩

/-- Every entry in `tr` satisfies `EnvOk ∧ DivOk`. -/
def TRegs.WellFormed (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) (tr : TRegs) : Prop :=
  ∀ τ idx, tr.get τ idx ≠ .unk →
    (tr.get τ idx).EnvOk ∧ (tr.get τ idx).DivOk L cid tid M₀ M_sh

private theorem TRegs.wf_empty (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) :
    TRegs.WellFormed L cid tid M₀ M_sh [] :=
  fun _ _ h => absurd rfl h

private theorem TRegs.wf_set {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {τ : Ty} {idx : Nat} {tv : TVal}
    (hwf : tr.WellFormed L cid tid M₀ M_sh)
    (he : tv.EnvOk) (hd : tv.DivOk L cid tid M₀ M_sh) :
    (tr.set τ idx tv).WellFormed L cid tid M₀ M_sh := by
  intro τ' idx' hne
  by_cases heq : τ = τ' ∧ idx = idx'
  · obtain ⟨rfl, rfl⟩ := heq; rw [TRegs.get_set_eq]; exact ⟨he, hd⟩
  · rw [TRegs.get_set_ne tr tv heq] at hne ⊢; exact hwf τ' idx' hne

private theorem TRegs.wf_merge {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} (hwf1 : r1.WellFormed L cid tid M₀ M_sh) :
    (TRegs.merge r1 r2).WellFormed L cid tid M₀ M_sh := by
  intro τ idx hne
  simp only [TRegs.get] at hne ⊢
  cases hl : (TRegs.merge r1 r2).lookup (tyKey τ, idx) with
  | none => rw [hl] at hne; exact absurd rfl hne
  | some tv =>
    rw [hl] at hne
    have h1 := (TRegs.lookup_merge_eq hl).1
    have hget : r1.get τ idx = tv := by simp [TRegs.get, h1]
    have hne' : r1.get τ idx ≠ .unk := by rwa [hget]
    simpa [hget] using hwf1 τ idx hne'

private theorem evalOpnd_bits_eq {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {th : Thread 𝕜} {w : Width} {o : Operand (.bits w)} {v : Val 𝕜}
    (hm : tr.Matches L cid tid M₀ M_sh th.regs)
    (hsb : th.sharedBase = (L.cta cid).sharedBase tid)
    (hv : (tr.evalOpnd o).eval L cid tid M₀ M_sh = some v) :
    th.eval o = v := by
  cases o with
  | reg r => exact hm.2 w r.idx v hv
  | imm z =>
    simp only [TRegs.evalOpnd, TVal.eval, Option.some.injEq] at hv
    rw [← hv]; rfl
  | shared off =>
    cases w with
    | w32 =>
      simp only [TRegs.evalOpnd, TVal.eval, Option.some.injEq] at hv
      rw [← hv, Thread.eval, hsb]; rfl
    | w8 | w16 | w64 | w128 => simp [TRegs.evalOpnd, TVal.eval] at hv

private theorem evalOpnd_int_wf {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {w : Width} {o : Operand (.bits w)}
    (hwf : tr.WellFormed L cid tid M₀ M_sh)
    (hp : (tr.evalOpnd o).isPureInt = true) :
    (tr.evalOpnd o).EnvOk ∧ (tr.evalOpnd o).DivOk L cid tid M₀ M_sh := by
  cases o with
  | reg r =>
    have hne : tr.get (.bits w) r.idx ≠ .unk := fun h => by simp [TRegs.evalOpnd, h, TVal.isPureInt] at hp
    exact hwf (.bits w) r.idx hne
  | imm _ => exact ⟨trivial, trivial⟩
  | shared _ =>
    cases w with
    | w32 => exact ⟨trivial, trivial⟩
    | w8 | w16 | w64 | w128 => simp [TRegs.evalOpnd, TVal.isPureInt] at hp

private theorem evalAddr_eq {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {th : Thread 𝕜} {w : Width} {a : Address (.bits w)} {z : ℤ}
    (hm : tr.Matches L cid tid M₀ M_sh th.regs)
    (hsb : th.sharedBase = (L.cta cid).sharedBase tid)
    (h0 : 0 ≤ z) (hlt : z < 2 ^ w.bits)
    (hz : (tr.evalAddr a).eval L cid tid M₀ M_sh = some (.int z)) :
    th.addr? a = some z.toNat := by
  cases a with
  | reg r off =>
    simp only [TRegs.evalAddr] at hz
    by_cases ho : (off == 0) = true
    · rw [beq_iff_eq] at ho; subst ho
      simp only [beq_self_eq_true, ↓reduceIte] at hz
      have hr := hm.2 w r.idx (.int z) hz
      simp only [Thread.addr?, Thread.int?, Thread.eval, hr, Option.map_some, Int.add_zero]
      rw [Int.emod_eq_of_lt h0 hlt]
    · simp only [ho, Bool.false_eq_true, ↓reduceIte, TVal.eval] at hz
      cases hg : (tr.get (.bits w) r.idx).eval L cid tid M₀ M_sh with
      | none => rw [hg] at hz; cases hz
      | some vr =>
        cases vr with
        | int zr =>
          rw [hg] at hz; simp only [Option.bind_some, IBin.eval, Option.some.injEq, Val.int.injEq] at hz
          have hr := hm.2 w r.idx (.int zr) hg
          simp only [Thread.addr?, Thread.int?, Thread.eval, hr, Option.map_some]
          have hmod : (ITy.read ⟨.s, w⟩ zr + ITy.read ⟨.s, w⟩ off) % 2 ^ w.bits = (zr + off) % 2 ^ w.bits := by
            cases w <;> simp only [ITy.read, toSigned, Width.bits] <;> split_ifs <;> omega
          rw [hmod] at hz; rw [hz]
        | num _ _ | pair _ _ => rw [hg] at hz; cases hz
  | wide r off =>
    cases w with
    | w32 =>
      simp only [TRegs.evalAddr] at hz
      by_cases ho : (off == 0) = true
      · rw [beq_iff_eq] at ho; subst ho
        simp only [beq_self_eq_true, ↓reduceIte, TVal.eval] at hz
        cases hg : (tr.get B64 r.idx).eval L cid tid M₀ M_sh with
        | none => rw [hg] at hz; cases hz
        | some vr =>
          cases vr with
          | int zr =>
            rw [hg] at hz; simp only [Option.bind_some, Option.some.injEq, Val.int.injEq, Width.bits] at hz
            have hr := hm.2 .w64 r.idx (.int zr) hg
            simp only [Thread.addr?, Thread.int?, Thread.eval, hr, Option.map_some, Int.add_zero, Width.bits]
            have hmod : (zr % 2 ^ 64) % 2 ^ 32 = zr % 2 ^ 32 := by omega
            rw [hmod] at hz; rw [hz]
          | num _ _ | pair _ _ => rw [hg] at hz; cases hz
      · simp only [ho, Bool.false_eq_true, ↓reduceIte, TVal.eval] at hz
        cases hg : (tr.get B64 r.idx).eval L cid tid M₀ M_sh with
        | none => rw [hg] at hz; cases hz
        | some vr =>
          cases vr with
          | int zr =>
            rw [hg] at hz; simp only [Option.bind_some, IBin.eval, Option.some.injEq, Val.int.injEq, Width.bits] at hz
            have hr := hm.2 .w64 r.idx (.int zr) hg
            simp only [Thread.addr?, Thread.int?, Thread.eval, hr, Option.map_some, Width.bits]
            have hmod : (ITy.read ⟨.s, .w32⟩ ((zr % 2 ^ 64) % 2 ^ 32) + ITy.read ⟨.s, .w32⟩ off) % 2 ^ 32 =
                (zr + off) % 2 ^ 32 := by
              simp only [ITy.read, toSigned, Width.bits]; split_ifs <;> omega
            rw [hmod] at hz; rw [hz]
          | num _ _ | pair _ _ => rw [hg] at hz; cases hz
    | w8 | w16 | w64 | w128 => simp [TRegs.evalAddr, TVal.eval] at hz
  | imm a =>
    simp only [TRegs.evalAddr, TVal.eval, Option.some.injEq, Val.int.injEq] at hz
    simp [Thread.addr?, hz]
  | shared off =>
    cases w with
    | w32 =>
      simp only [TRegs.evalAddr, TVal.eval, Option.some.injEq, Val.int.injEq] at hz
      simp only [Thread.addr?, hsb, Width.bits, hz]
    | w8 | w16 | w64 | w128 => simp [TRegs.evalAddr, TVal.eval] at hz

/-! ## 4. Deterministic Small-Step Semantics of Phase 0, `bar.sync 0`, and Phase 1 -/

/-- Register range invariant: every integer value stored in a `w`-bit register of `tr` lies in `[0, 2^w.bits)`,
    and every predicate register evaluates to `0` or `1`. -/
def TRegs.InRange (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) (tr : TRegs) : Prop :=
  (∀ (idx : Nat) (z : ℤ),
    (tr.get .pred idx).eval L cid tid M₀ M_sh = some (.int z) → z = 0 ∨ z = 1) ∧
  (∀ (w : Width) (idx : Nat) (z : ℤ),
    (tr.get (.bits w) idx).eval L cid tid M₀ M_sh = some (.int z) → 0 ≤ z ∧ z < 2 ^ w.bits)

private theorem TRegs.inRange_empty (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) :
    TRegs.InRange L cid tid M₀ M_sh [] :=
  ⟨fun _ _ h => by simp [TRegs.get, TVal.eval] at h,
   fun _ _ _ h => by simp [TRegs.get, TVal.eval] at h⟩

private theorem TRegs.inRange_set_bits {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {w0 : Width} {idx0 : Nat} {tv : TVal}
    (hr : tr.InRange L cid tid M₀ M_sh)
    (htv : ∀ z, tv.eval L cid tid M₀ M_sh = some (.int z) → 0 ≤ z ∧ z < 2 ^ w0.bits) :
    (tr.set (.bits w0) idx0 tv).InRange L cid tid M₀ M_sh := by
  refine ⟨fun idx z h => ?_, fun w idx z h => ?_⟩
  · rw [TRegs.get_set_ne tr tv (by simp)] at h; exact hr.1 idx z h
  · by_cases heq : (.bits w0 : Ty) = .bits w ∧ idx0 = idx
    · obtain ⟨hw, rfl⟩ := heq; injection hw with hw; subst hw
      rw [TRegs.get_set_eq] at h; exact htv z h
    · rw [TRegs.get_set_ne tr tv heq] at h; exact hr.2 w idx z h

private theorem TRegs.inRange_set_pred {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {idx0 : Nat} {tv : TVal}
    (hr : tr.InRange L cid tid M₀ M_sh)
    (htv : ∀ z, tv.eval L cid tid M₀ M_sh = some (.int z) → z = 0 ∨ z = 1) :
    (tr.set .pred idx0 tv).InRange L cid tid M₀ M_sh := by
  refine ⟨fun idx z h => ?_, fun w idx z h => ?_⟩
  · by_cases heq : (.pred : Ty) = .pred ∧ idx0 = idx
    · obtain ⟨_, rfl⟩ := heq; rw [TRegs.get_set_eq] at h; exact htv z h
    · rw [TRegs.get_set_ne tr tv heq] at h; exact hr.1 idx z h
  · rw [TRegs.get_set_ne tr tv (by simp)] at h; exact hr.2 w idx z h

private theorem TRegs.inRange_evalOpnd {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {tr : TRegs} {w : Width} {o : Operand (.bits w)} {z : ℤ}
    (hr : tr.InRange L cid tid M₀ M_sh)
    (hz : (tr.evalOpnd o).eval L cid tid M₀ M_sh = some (.int z)) :
    0 ≤ z ∧ z < 2 ^ w.bits := by
  cases o with
  | reg r => exact hr.2 w r.idx z hz
  | imm a =>
    simp only [TRegs.evalOpnd, TVal.eval, Option.some.injEq, Val.int.injEq] at hz
    subst hz
    exact ⟨Int.emod_nonneg a (by positivity), Int.emod_lt_of_pos a (by positivity)⟩
  | shared off =>
    cases w with
    | w32 =>
      simp only [TRegs.evalOpnd, TVal.eval, Option.some.injEq, Val.int.injEq, Width.bits] at hz
      subst hz
      exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩
    | w8 | w16 | w64 | w128 => simp [TRegs.evalOpnd, TVal.eval] at hz

/-- Submap ordering on symbolic register files: `r1` extends `r2` if every non-`.unk` binding in `r2`
    is identical in `r1`. -/
def TRegs.Extends (r1 r2 : TRegs) : Prop :=
  ∀ τ idx, r2.get τ idx ≠ .unk → r1.get τ idx = r2.get τ idx

private theorem TRegs.extends_refl (r : TRegs) : r.Extends r := fun _ _ _ => rfl

private theorem TRegs.extends_trans {r1 r2 r3 : TRegs}
    (h12 : r1.Extends r2) (h23 : r2.Extends r3) : r1.Extends r3 := by
  intro τ idx h3
  have h2 := h23 τ idx h3
  have h2ne : r2.get τ idx ≠ .unk := by rwa [h2]
  rw [h12 τ idx h2ne, h2]

private theorem TRegs.extends_merge_left (r1 r2 : TRegs) : r1.Extends (TRegs.merge r1 r2) := by
  intro τ idx hne
  simp only [TRegs.get] at hne ⊢
  cases hl : (TRegs.merge r1 r2).lookup (tyKey τ, idx) with
  | none => rw [hl] at hne; exact absurd rfl hne
  | some tv => simp [(TRegs.lookup_merge_eq hl).1]

private theorem TRegs.extends_merge_right (r1 r2 : TRegs) : r2.Extends (TRegs.merge r1 r2) := by
  intro τ idx hne
  simp only [TRegs.get] at hne ⊢
  cases hl : (TRegs.merge r1 r2).lookup (tyKey τ, idx) with
  | none => rw [hl] at hne; exact absurd rfl hne
  | some tv => simp [(TRegs.lookup_merge_eq hl).2]

private theorem TRegs.matches_of_extends {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} {rf : RegFile 𝕜}
    (hext : r1.Extends r2) (hm : r1.Matches L cid tid M₀ M_sh rf) :
    r2.Matches L cid tid M₀ M_sh rf := by
  constructor
  · intro idx v hv
    have hne : r2.get .pred idx ≠ .unk := fun h => by simp [h, TVal.eval] at hv
    exact hm.1 idx v (by rwa [hext .pred idx hne])
  · intro w idx v hv
    have hne : r2.get (.bits w) idx ≠ .unk := fun h => by simp [h, TVal.eval] at hv
    exact hm.2 w idx v (by rwa [hext (.bits w) idx hne])

private theorem TRegs.wf_of_extends {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} (hext : r1.Extends r2) (hwf : r1.WellFormed L cid tid M₀ M_sh) :
    r2.WellFormed L cid tid M₀ M_sh := by
  intro τ idx hne
  have heq := hext τ idx hne
  rw [← heq]; exact hwf τ idx (by rwa [heq])

private theorem TRegs.inRange_of_extends {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh : Mem 𝕜}
    {r1 r2 : TRegs} (hext : r1.Extends r2) (hr : r1.InRange L cid tid M₀ M_sh) :
    r2.InRange L cid tid M₀ M_sh := by
  refine ⟨fun idx z hz => ?_, fun w idx z hz => ?_⟩
  · have hne : r2.get .pred idx ≠ .unk := fun h => by simp [h, TVal.eval] at hz
    exact hr.1 idx z (by rwa [hext .pred idx hne])
  · have hne : r2.get (.bits w) idx ≠ .unk := fun h => by simp [h, TVal.eval] at hz
    exact hr.2 w idx z (by rwa [hext (.bits w) idx hne])

/-- Empty `WgState` and `TcState` lemmas for clean `execAccess` unfolding. -/
private theorem wg_empty_clash (ins : Instr) : ({} : WgState).clash ins = false := by
  cases ins <;> simp [WgState.clash]

private theorem wg_empty_note (ins : Instr) : ({} : WgState).note ins = {} := by
  simp [WgState.note]

private theorem tc_empty_hazard (ins : Instr) : ({} : TcState).hazard ins = false := by
  simp [TcState.hazard]

private theorem tc_empty_awaits (tid : Nat) (ins : Instr) (inf : List AsyncOp) :
    ({} : TcState).awaits tid ins inf = false := by
  simp [TcState.awaits]

private theorem execAccess_empty_wg_tc {L : Launch 𝕜} {tid : Nat} {ins : Instr}
    {th : Thread 𝕜} {sh : CTAShared 𝕜}
    (hwg : th.wg = {}) (htc : th.tc = {})
    {th' : Thread 𝕜} {sh' : CTAShared 𝕜}
    (he : exec L tid ins th sh = .next th' sh') (hwg' : th'.wg = {}) :
    execAccess L tid ins th sh = .next th' sh' := by
  simp only [execAccess, hwg, htc, wg_empty_clash, tc_empty_hazard, tc_empty_awaits,
    Bool.false_eq_true, ↓reduceIte, he, hwg', wg_empty_note]
  congr 1; cases th'; simp at hwg'; subst hwg'; rfl

/-- Canonical byte addresses for `sf`, `out`, and shared-memory cells. -/
def sfCellAddr (sfBase : ℤ) (MN g m k : Nat) : Addr :=
  (sfBase + (((g * MN + m) * 32 + k : ℕ) : ℤ) * 4).toNat

def outCellAddr (outBase : ℤ) (MN g m k : Nat) : Addr :=
  (outBase + (((g * 32 + k) * ((MN + 3) / 4 * 4) + m : ℕ) : ℤ) * 4).toNat

def shCellAddr (mLoc k : Nat) : Addr :=
  (mLoc * 33 + k) * 4

private theorem shCellAddr_disjoint {m1 m2 k1 k2 : Nat}
    (hk1 : k1 < 32) (hk2 : k2 < 32) (hne : m1 ≠ m2 ∨ k1 ≠ k2) :
    shCellAddr m1 k1 + 4 ≤ shCellAddr m2 k2 ∨ shCellAddr m2 k2 + 4 ≤ shCellAddr m1 k1 := by
  change (m1 * 33 + k1) * 4 + 4 ≤ (m2 * 33 + k2) * 4 ∨ (m2 * 33 + k2) * 4 + 4 ≤ (m1 * 33 + k1) * 4
  by_cases hm : m1 = m2
  · subst hm
    have hk : k1 ≠ k2 := hne.resolve_left (not_not.mpr rfl)
    rcases Nat.lt_or_gt_of_ne hk with hlt | hgt
    · left; omega
    · right; omega
  · rcases Nat.lt_or_gt_of_ne hm with hlt | hgt
    · left; omega
    · right; omega

private theorem outCellAddr_disjoint {outBase : ℤ} {MN g1 g2 m1 m2 k1 k2 : Nat}
    (ho0 : 0 ≤ outBase) (hm1 : m1 < MN) (hm2 : m2 < MN) (hk1 : k1 < 32) (hk2 : k2 < 32)
    (hne : g1 ≠ g2 ∨ m1 ≠ m2 ∨ k1 ≠ k2) :
    outCellAddr outBase MN g1 m1 k1 + 4 ≤ outCellAddr outBase MN g2 m2 k2 ∨
    outCellAddr outBase MN g2 m2 k2 + 4 ≤ outCellAddr outBase MN g1 m1 k1 := by
  set pad := (MN + 3) / 4 * 4
  have hpad1 : m1 < pad := by omega
  have hpad2 : m2 < pad := by omega
  have hne_lin : (g1 * 32 + k1) * pad + m1 ≠ (g2 * 32 + k2) * pad + m2 := by
    intro heq
    have hgk : g1 * 32 + k1 = g2 * 32 + k2 := by
      have h1 : ((g1 * 32 + k1) * pad + m1) / pad = g1 * 32 + k1 := by
        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hpad1, Nat.add_zero]
      have h2 : ((g2 * 32 + k2) * pad + m2) / pad = g2 * 32 + k2 := by
        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hpad2, Nat.add_zero]
      rw [← h1, heq, h2]
    have hm_eq : m1 = m2 := by
      rw [hgk] at heq; omega
    have hg_eq : g1 = g2 := by omega
    have hk_eq : k1 = k2 := by omega
    rcases hne with h | h | h
    · exact h hg_eq
    · exact h hm_eq
    · exact h hk_eq
  unfold outCellAddr
  change (outBase + (((g1 * 32 + k1) * pad + m1 : ℕ) : ℤ) * 4).toNat + 4 ≤
         (outBase + (((g2 * 32 + k2) * pad + m2 : ℕ) : ℤ) * 4).toNat ∨
         (outBase + (((g2 * 32 + k2) * pad + m2 : ℕ) : ℤ) * 4).toNat + 4 ≤
         (outBase + (((g1 * 32 + k1) * pad + m1 : ℕ) : ℤ) * 4).toNat
  omega

private theorem toNat_mod_16 {b : ℤ} {x r : ℕ} (hb0 : 0 ≤ b) (hb16 : b % 16 = 0) :
    (b + (((x * 32 + r * 4 : ℕ) : ℤ) * 4)).toNat % 16 = 0 := by omega

private theorem toNat_add_mul4 {b : ℤ} {x k j : ℕ} (hb0 : 0 ≤ b) :
    (b + (((x * 32 + k : ℕ) : ℤ) * 4)).toNat + j * 4 =
    (b + (((x * 32 + (k + j) : ℕ) : ℤ) * 4)).toNat := by omega

private theorem toNat_mod_4 {b : ℤ} {y : ℕ} (hb0 : 0 ≤ b) (hb4 : b % 4 = 0) :
    (b + (y : ℤ) * 4).toNat % 4 = 0 := by omega

/-- Pure-thread invariant at CTA `c`, thread `i`, post-barrier shared memory `M_sh`. -/
structure PureThreadInv (L : Launch 𝕜) (c : Fin L.nctaid.size) (i : Fin 512)
    (M₀ M_sh : Mem 𝕜) (tr : TRegs) (th : Thread 𝕜) : Prop where
  running  : th.status = .running
  shBase   : th.sharedBase = 0
  wg       : th.wg = {}
  tc       : th.tc = {}
  regMatch : tr.Matches L c.val i.val M₀ M_sh th.regs
  wf       : tr.WellFormed L c.val i.val M₀ M_sh
  inRange  : tr.InRange L c.val i.val M₀ M_sh

private theorem PureThreadInv.next {L : Launch 𝕜} {c : Fin L.nctaid.size} {i : Fin 512}
    {M₀ M_sh : Mem 𝕜} {tr : TRegs} {th : Thread 𝕜}
    (hp : PureThreadInv L c i M₀ M_sh tr th) :
    PureThreadInv L c i M₀ M_sh tr th.next :=
  ⟨hp.running, hp.shBase, hp.wg, hp.tc, hp.regMatch, hp.wf, hp.inRange⟩

private theorem PureThreadInv.of_extends {L : Launch 𝕜} {c : Fin L.nctaid.size} {i : Fin 512}
    {M₀ M_sh : Mem 𝕜} {r1 r2 : TRegs} {th : Thread 𝕜}
    (hext : r1.Extends r2) (hp : PureThreadInv L c i M₀ M_sh r1 th) :
    PureThreadInv L c i M₀ M_sh r2 th :=
  ⟨hp.running, hp.shBase, hp.wg, hp.tc,
   TRegs.matches_of_extends hext hp.regMatch,
   TRegs.wf_of_extends hext hp.wf,
   TRegs.inRange_of_extends hext hp.inRange⟩

/-- `TVal.eval` of a `.shLoad`-free expression is independent of `M_sh`. -/
def TVal.noShLoad : TVal → Bool
  | .unk | .const _ | .param _ _ | .sreg _ | .shBase _ => true
  | .ibin _ _ a b | .shl _ a b | .shr _ a b | .mulWide _ a b | .setp _ _ a b | .pand a b =>
    a.noShLoad && b.noShLoad
  | .madLo _ a b c => a.noShLoad && b.noShLoad && c.noShLoad
  | .cvtU _ _ a | .pnot a | .globLoad a => a.noShLoad
  | .shLoad _ => false

private theorem TVal.noShLoad_of_isPureInt {tv : TVal} (h : tv.isPureInt = true) : tv.noShLoad = true := by
  induction tv with
  | unk | globLoad _ | shLoad _ => simp [isPureInt] at h
  | const _ | param _ _ | sreg _ | shBase _ => rfl
  | ibin _ _ a b iha ihb | shl _ a b iha ihb | shr _ a b iha ihb
  | mulWide _ a b iha ihb | setp _ _ a b iha ihb | pand a b iha ihb =>
    simp only [isPureInt, noShLoad, Bool.and_eq_true] at h ⊢
    exact ⟨iha h.1, ihb h.2⟩
  | madLo _ a b c iha ihb ihc =>
    simp only [isPureInt, noShLoad, Bool.and_eq_true] at h ⊢
    exact ⟨⟨iha h.1.1, ihb h.1.2⟩, ihc h.2⟩
  | cvtU _ _ a iha | pnot a iha => exact iha h

private theorem TVal.eval_indep_sh {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh1 M_sh2 : Mem 𝕜}
    {tv : TVal} (h : tv.noShLoad = true) :
    tv.eval L cid tid M₀ M_sh1 = tv.eval L cid tid M₀ M_sh2 := by
  induction tv with
  | unk | const _ | param _ _ | sreg _ | shBase _ => rfl
  | ibin _ _ a b iha ihb | shl _ a b iha ihb | shr _ a b iha ihb
  | mulWide _ a b iha ihb | setp _ _ a b iha ihb | pand a b iha ihb =>
    simp only [noShLoad, Bool.and_eq_true] at h
    simp only [eval, iha h.1, ihb h.2]
  | madLo _ a b c iha ihb ihc =>
    simp only [noShLoad, Bool.and_eq_true] at h
    simp only [eval, iha h.1.1, ihb h.1.2, ihc h.2]
  | cvtU _ _ a iha | pnot a iha | globLoad a iha =>
    simp only [noShLoad] at h
    simp only [eval, iha h]
  | shLoad _ => simp [noShLoad] at h

private theorem TVal.divOk_indep_sh {L : Launch 𝕜} {cid tid : Nat} {M₀ M_sh1 M_sh2 : Mem 𝕜}
    {tv : TVal} (hns : tv.noShLoad = true) (h : tv.DivOk L cid tid M₀ M_sh1) :
    tv.DivOk L cid tid M₀ M_sh2 := by
  induction tv with
  | unk | const _ | param _ _ | sreg _ | shBase _ => exact h
  | ibin op t a b iha ihb =>
    simp only [noShLoad, Bool.and_eq_true] at hns
    simp only [DivOk] at h ⊢
    refine ⟨iha hns.1 h.1, ihb hns.2 h.2.1, fun hop => ?_, h.2.2.2⟩
    refine ⟨(h.2.2.1 hop).1, fun z hz => ?_⟩
    rw [eval_indep_sh (M_sh1 := M_sh2) (M_sh2 := M_sh1) hns.2] at hz
    exact (h.2.2.1 hop).2 z hz
  | shl _ a b iha ihb | shr _ a b iha ihb | mulWide _ a b iha ihb
  | setp _ _ a b iha ihb | pand a b iha ihb =>
    simp only [noShLoad, Bool.and_eq_true] at hns
    exact ⟨iha hns.1 h.1, ihb hns.2 h.2⟩
  | madLo _ a b c iha ihb ihc =>
    simp only [noShLoad, Bool.and_eq_true] at hns
    exact ⟨iha hns.1.1 h.1, ihb hns.1.2 h.2.1, ihc hns.2 h.2.2⟩
  | cvtU _ _ a iha | pnot a iha | globLoad a iha => exact iha hns h
  | shLoad _ => simp [noShLoad] at hns

def TRegs.NoShLoad (tr : TRegs) : Prop :=
  ∀ τ idx, (tr.get τ idx).noShLoad = true

private theorem TRegs.noShLoad_empty : TRegs.NoShLoad [] := fun _ _ => rfl

private theorem TRegs.noShLoad_set {tr : TRegs} {τ0 : Ty} {idx0 : Nat} {tv : TVal}
    (h : tr.NoShLoad) (htv : tv.noShLoad = true) : (tr.set τ0 idx0 tv).NoShLoad := by
  intro τ idx
  by_cases heq : τ0 = τ ∧ idx0 = idx
  · obtain ⟨rfl, rfl⟩ := heq; rw [TRegs.get_set_eq]; exact htv
  · rw [TRegs.get_set_ne tr tv heq]; exact h τ idx

private theorem TRegs.noShLoad_of_extends {r1 r2 : TRegs} (hext : r1.Extends r2) (h : r1.NoShLoad) :
    r2.NoShLoad := by
  intro τ idx
  by_cases hne : r2.get τ idx = .unk
  · rw [hne]; rfl
  · rw [← hext τ idx hne]; exact h τ idx

private theorem PureThreadInv.change_sh {L : Launch 𝕜} {c : Fin L.nctaid.size} {i : Fin 512}
    {M₀ M_sh1 M_sh2 : Mem 𝕜} {tr : TRegs} {th : Thread 𝕜}
    (hns : tr.NoShLoad) (hp : PureThreadInv L c i M₀ M_sh1 tr th) :
    PureThreadInv L c i M₀ M_sh2 tr th := by
  refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, ?_, ?_⟩
  · constructor
    · intro idx v hv; rw [TVal.eval_indep_sh (M_sh1 := M_sh2) (M_sh2 := M_sh1) (hns .pred idx)] at hv
      exact hp.regMatch.1 idx v hv
    · intro w idx v hv; rw [TVal.eval_indep_sh (M_sh1 := M_sh2) (M_sh2 := M_sh1) (hns (.bits w) idx)] at hv
      exact hp.regMatch.2 w idx v hv
  · intro τ idx hne
    obtain ⟨he, hd⟩ := hp.wf τ idx hne
    exact ⟨he, TVal.divOk_indep_sh (hns τ idx) hd⟩
  · constructor
    · intro idx z hz; rw [TVal.eval_indep_sh (M_sh1 := M_sh2) (M_sh2 := M_sh1) (hns .pred idx)] at hz
      exact hp.inRange.1 idx z hz
    · intro w idx z hz; rw [TVal.eval_indep_sh (M_sh1 := M_sh2) (M_sh2 := M_sh1) (hns (.bits w) idx)] at hz
      exact hp.inRange.2 w idx z hz

section ExecLemmas
variable {G MN : ℕ} {sfBase outBase : ℤ} {sf : Fin G → Fin MN → Fin 32 → 𝕜}
  {L : Launch 𝕜} {M₀ : Mem 𝕜} (C : TransposeCtx G MN sfBase outBase sf L M₀)
include C

private theorem ctx_evalGuard_eq {M_sh : Mem 𝕜} {c : Fin L.nctaid.size} {i : Fin 512}
    {tr : TRegs} {th : Thread 𝕜} {g : Guard}
    (hp : PureThreadInv L c i M₀ M_sh tr th)
    (hpi : (tr.evalGuard g).isPureInt = true) :
    (tr.evalGuard g).eval L c.val i.val M₀ M_sh = some (.int (if g.holds th.regs then 1 else 0)) := by
  have hne : tr.get .pred g.pred.idx ≠ .unk := by
    intro h; cases hneg : g.neg <;> simp [TRegs.evalGuard, hneg, h, TVal.isPureInt] at hpi
  have hpi_p : (tr.get .pred g.pred.idx).isPureInt = true := by
    cases hneg : g.neg <;> simp [TRegs.evalGuard, hneg, TVal.isPureInt] at hpi <;> exact hpi
  obtain ⟨he, hd⟩ := hp.wf .pred g.pred.idx hne
  obtain ⟨z, hz⟩ := eval_isPureInt C c i hpi_p he hd
  have hpr := hp.regMatch.1 g.pred.idx (.int z) hz
  cases hpr_val : th.regs.get g.pred <;> simp only [hpr_val, ↓reduceIte, Val.int.injEq] at hpr
  · subst hpr; cases hneg : g.neg <;> simp [TRegs.evalGuard, hneg, TVal.eval, hz, Guard.holds, hpr_val]
  · subst hpr; cases hneg : g.neg <;> simp [TRegs.evalGuard, hneg, TVal.eval, hz, Guard.holds, hpr_val]

/-- Deterministic small-step soundness for every pure instruction handled by `stepPureInstr`. -/
private theorem exec_stepPureInstr {M_sh : Mem 𝕜} {c : Fin L.nctaid.size} {i : Fin 512}
    {tr tr' : TRegs} {divs : List TVal} {ins : Instr} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    (hstep : stepPureInstr tr ins = some (tr', divs))
    (hp : PureThreadInv L c i M₀ M_sh tr th)
    (hdivs : ∀ d ∈ divs, d.eval L c.val i.val M₀ M_sh =
      some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ))) :
    ins.collective? = none ∧
    ∃ th', execAccess (L.cta c.val) i.val ins th sh = .next th' sh ∧
      PureThreadInv L c i M₀ M_sh tr' th' ∧ (tr.NoShLoad → tr'.NoShLoad) := by
  have hsb : th.sharedBase = (L.cta c.val).sharedBase i.val := by
    rw [hp.shBase, ctx_sharedBase_zero C]
  cases ins with
  | noEffect _ =>
    simp only [stepPureInstr, Option.some.injEq, Prod.mk.injEq] at hstep
    obtain ⟨rfl, _⟩ := hstep
    refine ⟨rfl, th.next, execAccess_empty_wg_tc hp.wg hp.tc rfl hp.wg,
      ⟨hp.running, hp.shBase, hp.wg, hp.tc, hp.regMatch, hp.wf, hp.inRange⟩, id⟩
  | ld sp t w dst a =>
    cases sp with
    | param =>
      cases a with
      | imm off =>
        simp only [stepPureInstr, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hstep
        split at hstep
        · rename_i hcond
          simp only [Option.some.injEq, Prod.mk.injEq] at hstep
          obtain ⟨rfl, _⟩ := hstep
          obtain ⟨⟨⟨htw, hoff0, hoff64⟩, hal⟩, hcase⟩ := hcond
          have haddr : th.addrIn? .param (.imm off) = some off.toNat := by
            simp only [Thread.addrIn?, Thread.addr?, Width.bits]
            rw [Int.emod_eq_of_lt hoff0 hoff64]
          have hpl : (L.cta c.val).placeOf i.val .param off.toNat w.bytes = some off.toNat :=
            Launch.placeOf_ne_shared (by decide) _ _
          have hload_inRange : ∃ z, L.param.load off.toNat w = some (.int z) ∧ 0 ≤ z ∧ z < 2 ^ w.bits := by
            rcases hcase with (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩
            · exact ⟨sfBase, C.pSf, C.sf0, C.sf_lt⟩
            · exact ⟨outBase, C.pOut, C.out0, C.out_lt⟩
            · exact ⟨MN, C.pMn, by omega, by simp only [Width.bits]; have := C.mn_lt; omega⟩
          obtain ⟨z, hzload, hz0, hzlt⟩ := hload_inRange
          have he : exec (L.cta c.val) i.val (.ld .param t w dst (.imm off)) th sh =
              .next (th.set dst (.int z)).next sh := by
            have hcp : (L.cta c.val).param = L.param := by simp [Launch.cta, C.cluster, Dim3.size]
            simp only [exec, haddr, htw, hpl, withSome, hal, ne_eq, not_true_eq_false, ↓reduceIte,
              reduceCtorEq, false_and, Launch.spaceAt, Launch.read, hcp, hzload,
              ITy.widen]
          refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_, fun hns => TRegs.noShLoad_set hns rfl⟩
          refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, ?_, ?_⟩
          · exact TRegs.matches_set_bits hp.regMatch (tv := .param off.toNat w) hzload
          · refine TRegs.wf_set hp.wf ?_ trivial
            rcases hcase with (⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩ <;> simp [TVal.EnvOk]
          · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
              simp only [TVal.eval, hzload, Option.some.injEq, Val.int.injEq] at hz'
              subst hz'; exact ⟨hz0, hzlt⟩)
        · cases hstep
      | reg _ _ | wide _ _ | shared _ => simp [stepPureInstr] at hstep
    | global | shared | generic => simp [stepPureInstr] at hstep
  | cvtaToGlobal d s =>
    simp only [stepPureInstr] at hstep
    split at hstep
    · rename_i hpi
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨he_s, hd_s⟩ := evalOpnd_int_wf hp.wf hpi
      obtain ⟨z, hz⟩ := eval_isPureInt C c i hpi he_s hd_s
      have hzr := TRegs.inRange_evalOpnd hp.inRange hz
      have hth := evalOpnd_bits_eq hp.regMatch hsb hz
      have he : exec (L.cta c.val) i.val (.cvtaToGlobal d s) th sh =
          .next (th.setInt d z).next sh := by
        simp only [exec, withInt, Thread.int?, hth, Val.bits?]
      have hmod : z % 2 ^ 64 = z := Int.emod_eq_of_lt hzr.1 hzr.2
      refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
        fun hns => TRegs.noShLoad_set hns (TVal.noShLoad_of_isPureInt hpi)⟩
      refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf he_s hd_s, ?_⟩
      · simp only [Thread.setInt, Thread.set, Thread.next, Width.bits, hmod]
        exact TRegs.matches_set_bits hp.regMatch hz
      · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by rw [hz] at hz'; cases hz'; exact hzr)
    · cases hstep
  | movSReg d r =>
    simp only [stepPureInstr, Bool.or_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hr
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      have hsreg : ∃ n : Nat, (L.cta c.val).sreg i.val r = some n := by
        rcases hr with (rfl | rfl) | rfl
        · exact ⟨_, ctx_sreg_ctaidX C c i⟩
        · exact ⟨_, ctx_sreg_ctaidY C c i⟩
        · exact ⟨_, ctx_sreg_tidX C c i⟩
      obtain ⟨n, hn⟩ := hsreg
      have he : exec (L.cta c.val) i.val (.movSReg d r) th sh =
          .next (th.setInt d (n : ℤ)).next sh := by
        have hrw : r.width = .w32 := by rcases hr with (rfl | rfl) | rfl <;> rfl
        simp [exec, withSome, hn, Thread.setInt, hrw]
      have htv : (TVal.sreg r).eval L c.val i.val M₀ M_sh = some (.int ((n : ℤ) % 2 ^ 32)) := by
        simp [TVal.eval, hn]
      refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_, fun hns => TRegs.noShLoad_set hns rfl⟩
      refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, ?_, ?_⟩
      · simpa [Thread.setInt, Thread.set, Thread.next, Width.bits] using TRegs.matches_set_bits hp.regMatch htv
      · refine TRegs.wf_set hp.wf ?_ trivial
        rcases hr with (rfl | rfl) | rfl <;> simp [TVal.EnvOk]
      · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
          rw [htv] at hz'; cases hz'
          exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | mov τ d s =>
    cases τ with
    | pred => simp [stepPureInstr] at hstep
    | bits w =>
      cases w with
      | w32 =>
        simp only [stepPureInstr] at hstep
        split at hstep
        · rename_i hpi
          simp only [Option.some.injEq, Prod.mk.injEq] at hstep
          obtain ⟨rfl, _⟩ := hstep
          obtain ⟨he_s, hd_s⟩ := evalOpnd_int_wf hp.wf hpi
          obtain ⟨z, hz⟩ := eval_isPureInt C c i hpi he_s hd_s
          have hzr := TRegs.inRange_evalOpnd hp.inRange hz
          have hth := evalOpnd_bits_eq hp.regMatch hsb hz
          have he : exec (L.cta c.val) i.val (.mov (.bits .w32) d s) th sh =
              .next (th.set d (.int z)).next sh := by
            simp only [exec, hth]
          refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
            fun hns => TRegs.noShLoad_set hns (TVal.noShLoad_of_isPureInt hpi)⟩
          refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, TRegs.matches_set_bits hp.regMatch hz, TRegs.wf_set hp.wf he_s hd_s, ?_⟩
          exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by rw [hz] at hz'; cases hz'; exact hzr)
        · cases hstep
      | w8 | w16 | w64 | w128 => simp [stepPureInstr] at hstep
  | ibin op t d a b =>
    simp only [stepPureInstr, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, rfl⟩ := hstep
      obtain ⟨⟨⟨hpia, hpib⟩, hop⟩, htw⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      have hop_some : ∃ r, op.eval t (t.read za) (t.read zb) = some r := by
        rcases hop with (((((rfl | rfl) | rfl) | rfl) | rfl) | ⟨rfl, hbu⟩) | rfl
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · exact ⟨_, rfl⟩
        · have hdiv := hdivs (tr.evalOpnd b) (by simp)
          rw [hzb] at hdiv; cases hdiv
          have hms := ctx_mStart_lt C c
          have hmt_pos : 0 < min (MN - (L.nctaid.pos c.val).x * 64) 64 := by omega
          have hread : t.read ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) =
              ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) := by
            simp [ITy.read, hbu]
          refine ⟨(t.read za).tdiv ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ), ?_⟩
          simp only [IBin.eval, hread, hbu, reduceCtorEq, false_and, or_false,
            show ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ) ≠ 0 by omega, ↓reduceIte]
        · exact ⟨_, rfl⟩
      obtain ⟨r, hr⟩ := hop_some
      have he : exec (L.cta c.val) i.val (.ibin op t d a b) th sh =
          .next (th.setInt d r).next sh := by
        simp only [exec, htha, hthb, withIntOr, Val.bits?, withSome, hr]
      have htv : (TVal.ibin op t (tr.evalOpnd a) (tr.evalOpnd b)).eval L c.val i.val M₀ M_sh =
          some (.int (r % 2 ^ t.width.bits)) := by
        simp only [TVal.eval, hza, hzb, hr]
      refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
        fun hns => TRegs.noShLoad_set hns (by
          simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia, TVal.noShLoad_of_isPureInt hpib])⟩
      refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb⟩ ⟨hda, hdb, ?_, ?_⟩, ?_⟩
      · simpa [Thread.setInt, Thread.set, Thread.next] using TRegs.matches_set_bits hp.regMatch htv
      · intro hop_div
        subst hop_div
        have hbu : t.basic = .u := by
          rcases hop with (((((h | h) | h) | h) | h) | ⟨_, hbu⟩) | h <;> first | exact hbu | cases h
        refine ⟨hbu, fun z' hz' => ?_⟩
        have hdiv := hdivs (tr.evalOpnd b) (by simp)
        rw [hdiv] at hz'; cases hz'
        have hms := ctx_mStart_lt C c
        omega
      · intro hop_rem
        rcases hop with (((((h | h) | h) | h) | h) | ⟨h, _⟩) | h <;> rw [hop_rem] at h <;> cases h
      · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
          rw [htv] at hz'; cases hz'
          exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | shl t d a b =>
    simp only [stepPureInstr, Bool.and_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨⟨htw, hpia⟩, hpib⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      have he : exec (L.cta c.val) i.val (.shl t d a b) th sh =
          .next (th.setInt d (za * 2 ^ min zb.toNat t.width.bits)).next sh := by
        simp only [exec, withInt, Thread.int?, htha, hthb, withIntOr, Val.bits?]
      have htv : (TVal.shl .w32 (tr.evalOpnd a) (tr.evalOpnd b)).eval L c.val i.val M₀ M_sh =
          some (.int ((za * 2 ^ min zb.toNat 32) % 2 ^ 32)) := by
        simp only [TVal.eval, hza, hzb, Width.bits]
      cases t with
      | mk bas tw =>
        dsimp only at htw; subst htw
        refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
          fun hns => TRegs.noShLoad_set hns (by
            simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia, TVal.noShLoad_of_isPureInt hpib])⟩
        refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb⟩ ⟨hda, hdb⟩, ?_⟩
        · simpa [Thread.setInt, Thread.set, Thread.next, Width.bits] using TRegs.matches_set_bits hp.regMatch htv
        · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
            rw [htv] at hz'; cases hz'
            exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | shr t d a b =>
    simp only [stepPureInstr, Bool.and_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨⟨htw, hpia⟩, hpib⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      have he : exec (L.cta c.val) i.val (.shr t d a b) th sh =
          .next (th.setInt d (t.read za / 2 ^ min zb.toNat t.width.bits)).next sh := by
        simp only [exec, withIntOr, withInt, Thread.int?, htha, hthb, Val.bits?]
      have htv : (TVal.shr t (tr.evalOpnd a) (tr.evalOpnd b)).eval L c.val i.val M₀ M_sh =
          some (.int ((t.read za / 2 ^ min zb.toNat t.width.bits) % 2 ^ t.width.bits)) := by
        simp only [TVal.eval, hza, hzb]
      cases t with
      | mk bas tw =>
        dsimp only at htw; subst htw
        refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
          fun hns => TRegs.noShLoad_set hns (by
            simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia, TVal.noShLoad_of_isPureInt hpib])⟩
        refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb⟩ ⟨hda, hdb⟩, ?_⟩
        · simpa [Thread.setInt, Thread.set, Thread.next] using TRegs.matches_set_bits hp.regMatch htv
        · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
            rw [htv] at hz'; cases hz'
            exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | madLo t d a b c' =>
    simp only [stepPureInstr, Bool.and_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨⟨⟨htw, hpia⟩, hpib⟩, hpic⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨hec, hdc⟩ := evalOpnd_int_wf hp.wf hpic
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      obtain ⟨zc, hzc⟩ := eval_isPureInt C c i hpic hec hdc
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      have hthc := evalOpnd_bits_eq hp.regMatch hsb hzc
      have he : exec (L.cta c.val) i.val (.madLo t d a b c') th sh =
          .next (th.setInt d (za * zb + zc)).next sh := by
        simp only [exec, withInt, Thread.int?, htha, hthb, hthc, Val.bits?]
      have htv : (TVal.madLo t (tr.evalOpnd a) (tr.evalOpnd b) (tr.evalOpnd c')).eval L c.val i.val M₀ M_sh =
          some (.int ((za * zb + zc) % 2 ^ t.width.bits)) := by
        simp only [TVal.eval, hza, hzb, hzc]
      cases t with
      | mk bas tw =>
        dsimp only at htw; subst htw
        refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
          fun hns => TRegs.noShLoad_set hns (by
            simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia,
              TVal.noShLoad_of_isPureInt hpib, TVal.noShLoad_of_isPureInt hpic])⟩
        refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb, hec⟩ ⟨hda, hdb, hdc⟩, ?_⟩
        · simpa [Thread.setInt, Thread.set, Thread.next] using TRegs.matches_set_bits hp.regMatch htv
        · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
            rw [htv] at hz'; cases hz'
            exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | mulWide t d a b =>
    simp only [stepPureInstr, Bool.and_eq_true, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨⟨htw, hpia⟩, hpib⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      cases t with
      | mk bas tw =>
        dsimp only at htw; subst htw
        have he : exec (L.cta c.val) i.val (.mulWide ⟨bas, .w32⟩ d a b) th sh =
            .next (th.setInt d (ITy.read ⟨bas, .w32⟩ za * ITy.read ⟨bas, .w32⟩ zb)).next sh := by
          simp only [exec, reduceCtorEq, ↓reduceIte, withInt, Thread.int?, htha, hthb, Val.bits?]
        have htv : (TVal.mulWide ⟨bas, .w32⟩ (tr.evalOpnd a) (tr.evalOpnd b)).eval L c.val i.val M₀ M_sh =
            some (.int ((ITy.read ⟨bas, .w32⟩ za * ITy.read ⟨bas, .w32⟩ zb) % 2 ^ 64)) := by
          simp only [TVal.eval, hza, hzb, Width.dbl, Width.bits]
        refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
          fun hns => TRegs.noShLoad_set hns (by
            simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia, TVal.noShLoad_of_isPureInt hpib])⟩
        refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb⟩ ⟨hda, hdb⟩, ?_⟩
        · simpa [Thread.setInt, Thread.set, Thread.next, Width.dbl, Width.bits] using TRegs.matches_set_bits hp.regMatch htv
        · exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
            rw [htv] at hz'; cases hz'
            exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
    · cases hstep
  | cvt irnd m dt st dw sw d s =>
    cases dt with
    | flt _ => simp [stepPureInstr] at hstep
    | int ds dw' =>
      cases ds with
      | true => simp [stepPureInstr] at hstep
      | false =>
        cases st with
        | flt _ => simp [stepPureInstr] at hstep
        | int ss sw' =>
          cases ss with
          | true => simp [stepPureInstr] at hstep
          | false =>
            simp only [stepPureInstr, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hstep
            split at hstep
            · rename_i hcond
              simp only [Option.some.injEq, Prod.mk.injEq] at hstep
              obtain ⟨rfl, _⟩ := hstep
              obtain ⟨⟨⟨⟨⟨hmsat, hdw⟩, hsw⟩, hpi⟩, _⟩, _⟩ := hcond
              rcases hdw with rfl; rcases hsw with rfl
              obtain ⟨hes, hds⟩ := evalOpnd_int_wf hp.wf hpi
              obtain ⟨z, hz⟩ := eval_isPureInt C c i hpi hes hds
              have hth := evalOpnd_bits_eq hp.regMatch hsb hz
              have hchop : Val.chop sw' sw' (Val.int (𝕜 := 𝕜) z) = some (.int (z % 2 ^ sw'.bits)) := by
                have hzr := TRegs.inRange_evalOpnd hp.inRange hz
                rw [Int.emod_eq_of_lt hzr.1 hzr.2]
                cases sw' <;> simp [Val.chop, Width.halves, Width.bits]
              have he : exec (L.cta c.val) i.val (.cvt irnd m (.int false dw') (.int false sw') dw' sw' d s) th sh =
                  .next (th.set d (.int ((z % 2 ^ sw'.bits) % 2 ^ dw'.bits))).next sh := by
                simp only [exec, hth, hchop, withSome, hmsat, Bool.false_eq_true, ↓reduceIte,
                  Val.bits?, CTy.ity, CTy.width, ITy.widen]
              have htv : (TVal.cvtU dw' sw' (tr.evalOpnd s)).eval L c.val i.val M₀ M_sh =
                  some (.int ((z % 2 ^ sw'.bits) % 2 ^ dw'.bits)) := by
                simp only [TVal.eval, hz]
              refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
                fun hns => TRegs.noShLoad_set hns (TVal.noShLoad_of_isPureInt hpi)⟩
              refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, TRegs.matches_set_bits hp.regMatch htv, TRegs.wf_set hp.wf hes hds, ?_⟩
              exact TRegs.inRange_set_bits hp.inRange (fun z' hz' => by
                rw [htv] at hz'; cases hz'
                exact ⟨Int.emod_nonneg _ (by positivity), Int.emod_lt_of_pos _ (by positivity)⟩)
            · cases hstep
  | setp cmp t d a b =>
    simp only [stepPureInstr, Bool.and_eq_true, bne_iff_ne, beq_iff_eq] at hstep
    split at hstep
    · rename_i hcond
      simp only [Option.some.injEq, Prod.mk.injEq] at hstep
      obtain ⟨rfl, _⟩ := hstep
      obtain ⟨⟨⟨hbf, htw⟩, hpia⟩, hpib⟩ := hcond
      obtain ⟨hea, hda⟩ := evalOpnd_int_wf hp.wf hpia
      obtain ⟨heb, hdb⟩ := evalOpnd_int_wf hp.wf hpib
      obtain ⟨za, hza⟩ := eval_isPureInt C c i hpia hea hda
      obtain ⟨zb, hzb⟩ := eval_isPureInt C c i hpib heb hdb
      have htha := evalOpnd_bits_eq hp.regMatch hsb hza
      have hthb := evalOpnd_bits_eq hp.regMatch hsb hzb
      set x := if t.basic = .s then toSigned t.width za else za
      set y := if t.basic = .s then toSigned t.width zb else zb
      have he : exec (L.cta c.val) i.val (.setp cmp t d a b) th sh =
          .next (th.set d (cmp.eval x y)).next sh := by
        simp only [exec, hbf, ↓reduceIte, withIntOr, htha, hthb, Val.bits?, x, y]
        split_ifs <;> rfl
      have htv : (TVal.setp cmp t (tr.evalOpnd a) (tr.evalOpnd b)).eval L c.val i.val M₀ M_sh =
          some (.int (if cmp.eval x y then 1 else 0)) := by
        simp only [TVal.eval, hza, hzb, x, y]
        split_ifs <;> rfl
      refine ⟨rfl, _, execAccess_empty_wg_tc hp.wg hp.tc he hp.wg, ?_,
        fun hns => TRegs.noShLoad_set hns (by
          simp [TVal.noShLoad, TVal.noShLoad_of_isPureInt hpia, TVal.noShLoad_of_isPureInt hpib])⟩
      refine ⟨hp.running, hp.shBase, hp.wg, hp.tc, ?_, TRegs.wf_set hp.wf ⟨hea, heb⟩ ⟨hda, hdb⟩, ?_⟩
      · simpa [Thread.set, Thread.next] using TRegs.matches_set_pred hp.regMatch htv
      · exact TRegs.inRange_set_pred hp.inRange (fun z' hz' => by
          rw [htv] at hz'; cases hz'; cases cmp.eval x y <;> simp)
    · cases hstep
  | _ => simp [stepPureInstr] at hstep

omit C in
/-- Helper: if `gd` evaluates to `none` or `some (.int 0)`, then `pand gd x` does too. -/
private theorem eval_pand_dead {M_sh : Mem 𝕜} {cid tid : Nat} {gd x : TVal}
    (h : gd.eval L cid tid M₀ M_sh = none ∨ gd.eval L cid tid M₀ M_sh = some (.int 0)) :
    (TVal.pand gd x).eval L cid tid M₀ M_sh = none ∨
    (TVal.pand gd x).eval L cid tid M₀ M_sh = some (.int 0) := by
  rcases h with h | h
  · left; simp [TVal.eval, h]
  · simp only [TVal.eval, h]
    cases hx : x.eval L cid tid M₀ M_sh with
    | none => left; rfl
    | some vx => cases vx with
      | int zx => right; simp
      | num _ _ | pair _ _ => left; rfl

omit C in
/-- Dead-branch guard preservation for `execPhase0`. -/
private theorem execPhase0_guard_dead {M_sh : Mem 𝕜} {cid tid : Nat} :
    ∀ {gd : TVal} {tr : TRegs} {s : Stmt} {r : Phase0Res},
      execPhase0 gd tr s = some r →
      (gd.eval L cid tid M₀ M_sh = none ∨ gd.eval L cid tid M₀ M_sh = some (.int 0)) →
      (∀ p ∈ r.globVecReads, p.1.eval L cid tid M₀ M_sh ≠ some (.int 1)) ∧
      (∀ p ∈ r.shWrites, p.1.eval L cid tid M₀ M_sh ≠ some (.int 1))
  | _, _, .skip, _, h, _ => by
    simp only [execPhase0, Option.some.injEq] at h; subst h; exact ⟨by simp, by simp⟩
  | gd, tr, .seq s₁ s₂, r, h, hz => by
    simp only [execPhase0, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨r1, hr1, r2, hr2, rfl⟩ := h
    obtain ⟨h1a, h1b⟩ := execPhase0_guard_dead hr1 hz
    obtain ⟨h2a, h2b⟩ := execPhase0_guard_dead hr2 hz
    exact ⟨fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1a p hp; exact h2a p hp,
           fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1b p hp; exact h2b p hp⟩
  | gd, tr, .ite g s₁ s₂, r, h, hz => by
    simp only [execPhase0] at h
    split at h
    · cases h
    · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨r1, hr1, r2, hr2, rfl⟩ := h
      obtain ⟨h1a, h1b⟩ := execPhase0_guard_dead hr1 (eval_pand_dead hz)
      obtain ⟨h2a, h2b⟩ := execPhase0_guard_dead hr2 (eval_pand_dead hz)
      exact ⟨fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1a p hp; exact h2a p hp,
             fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1b p hp; exact h2b p hp⟩
  | gd, tr, .instr gi, r, h, hz => by
    have hne1 : gd.eval L cid tid M₀ M_sh ≠ some (.int 1) := by
      rcases hz with hz | hz <;> simp [hz]
    cases hgrd : gi.guard with
    | some _ => rcases gi with ⟨grd, _, _, _, _, _⟩; dsimp only at hgrd; subst hgrd; simp [execPhase0] at h
    | none =>
      rcases gi with ⟨grd, ins, _, _, _, _⟩
      dsimp only at hgrd; subst hgrd
      unfold execPhase0 at h; dsimp only at h
      split at h
      · split at h
        · injection h with h; subst h
          exact ⟨fun p hp => by simp only [List.mem_singleton] at hp; subst hp; exact hne1, by simp⟩
        · cases h
      · split at h
        · injection h with h; subst h
          exact ⟨by simp, fun p hp => by simp only [List.mem_singleton] at hp; subst hp; exact hne1⟩
        · cases h
      · split at h
        · injection h with h; subst h; exact ⟨by simp, by simp⟩
        · cases h
  | _, _, .doWhile _ _, _, h, _ => by simp [execPhase0] at h

omit C in
/-- Dead-branch guard preservation for `execPhase1`. -/
private theorem execPhase1_guard_dead {M_sh : Mem 𝕜} {cid tid : Nat} :
    ∀ {gd : TVal} {tr : TRegs} {s : Stmt} {r : Phase1Res},
      execPhase1 gd tr s = some r →
      (gd.eval L cid tid M₀ M_sh = none ∨ gd.eval L cid tid M₀ M_sh = some (.int 0)) →
      (∀ p ∈ r.shReads, p.1.eval L cid tid M₀ M_sh ≠ some (.int 1)) ∧
      (∀ p ∈ r.globWrites, p.1.eval L cid tid M₀ M_sh ≠ some (.int 1))
  | _, _, .skip, _, h, _ => by
    simp only [execPhase1, Option.some.injEq] at h; subst h; exact ⟨by simp, by simp⟩
  | gd, tr, .seq s₁ s₂, r, h, hz => by
    simp only [execPhase1, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨r1, hr1, h2⟩ := h
    split at h2
    · cases h2
    · simp only [Option.bind_eq_some_iff, Option.some.injEq] at h2
      obtain ⟨r2, hr2, rfl⟩ := h2
      obtain ⟨h1a, h1b⟩ := execPhase1_guard_dead hr1 hz
      obtain ⟨h2a, h2b⟩ := execPhase1_guard_dead hr2 hz
      exact ⟨fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1a p hp; exact h2a p hp,
             fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1b p hp; exact h2b p hp⟩
  | gd, tr, .ite g s₁ s₂, r, h, hz => by
    simp only [execPhase1] at h
    split at h
    · cases h
    · simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
      obtain ⟨r1, hr1, r2, hr2, h3⟩ := h
      split at h3
      · simp only [Option.some.injEq] at h3; subst h3
        obtain ⟨h1a, h1b⟩ := execPhase1_guard_dead hr1 (eval_pand_dead hz)
        obtain ⟨h2a, h2b⟩ := execPhase1_guard_dead hr2 (eval_pand_dead hz)
        exact ⟨fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1a p hp; exact h2a p hp,
               fun p hp => by rcases List.mem_append.mp hp with hp | hp; exact h1b p hp; exact h2b p hp⟩
      · cases h3
  | gd, tr, .instr gi, r, h, hz => by
    have hne1 : gd.eval L cid tid M₀ M_sh ≠ some (.int 1) := by
      rcases hz with hz | hz <;> simp [hz]
    cases hgrd : gi.guard with
    | some _ => rcases gi with ⟨grd, _, _, _, _, _⟩; dsimp only at hgrd; subst hgrd; simp [execPhase1] at h
    | none =>
      rcases gi with ⟨grd, ins, _, _, _, _⟩
      dsimp only at hgrd; subst hgrd
      unfold execPhase1 at h; dsimp only at h
      split at h
      · injection h with h; subst h; exact ⟨by simp, by simp⟩
      · split at h
        · injection h with h; subst h
          exact ⟨fun p hp => by simp only [List.mem_singleton] at hp; subst hp; exact hne1, by simp⟩
        · cases h
      · split at h
        · injection h with h; subst h
          exact ⟨by simp, fun p hp => by simp only [List.mem_singleton] at hp; subst hp; exact hne1⟩
        · cases h
      · cases hsp : stepPureInstr tr ins with
        | none => rw [hsp] at h; cases h
        | some pr => rw [hsp] at h; simp only [Option.map_some, Option.some.injEq] at h; subst h; exact ⟨by simp, by simp⟩
  | _, _, .doWhile _ _, _, h, _ => by simp [execPhase1] at h

/-- Phase 0 continuation invariant: remaining statements `k0` before `bar.sync 0`, starting from `tr`,
    ending at a register file extending `trEnd`, with remaining recorded vector reads `rr` and
    shared writes `rw`. -/
inductive Phase0Cont (L : Launch 𝕜) (cid tid : Nat) (M₀ : Mem 𝕜) :
    TRegs → TRegs → List (TVal × TVal) → List (TVal × TVal × TVal) → List Stmt → Prop where
  | nil {tr trEnd : TRegs} :
      tr.Extends trEnd → Phase0Cont L cid tid M₀ tr trEnd [] [] []
  | cons {gd : TVal} {tr tr' trEnd : TRegs} {s : Stmt} {r : Phase0Res}
      {rr' : List (TVal × TVal)} {rw' : List (TVal × TVal × TVal)} {k' : List Stmt} :
      execPhase0 gd tr s = some r →
      gd.eval L cid tid M₀ Mem.empty = some (.int 1) →
      r.regs.Extends tr' →
      Phase0Cont L cid tid M₀ tr' trEnd rr' rw' k' →
      Phase0Cont L cid tid M₀ tr trEnd (r.globVecReads ++ rr') (r.shWrites ++ rw') (s :: k')

/-- Phase 1 continuation invariant: remaining statements `k1` after `bar.sync 0`, starting from `tr`,
    ending in `ret` (`exited = true`), with remaining divisors `rd`, shared reads `rr`, and
    global writes `rw`. -/
inductive Phase1Cont (L : Launch 𝕜) (cid tid : Nat) (M₀ M_sh : Mem 𝕜) :
    TRegs → List TVal → List (TVal × TVal) → List (TVal × TVal × TVal) → List Stmt → Prop where
  | consExit {gd : TVal} {tr : TRegs} {s : Stmt} {r : Phase1Res} :
      execPhase1 gd tr s = some r →
      gd.eval L cid tid M₀ M_sh = some (.int 1) →
      r.exited = true →
      Phase1Cont L cid tid M₀ M_sh tr r.divs r.shReads r.globWrites [s]
  | consCont {gd : TVal} {tr tr' : TRegs} {s : Stmt} {r : Phase1Res}
      {rd' : List TVal} {rr' : List (TVal × TVal)} {rw' : List (TVal × TVal × TVal)} {k' : List Stmt} :
      execPhase1 gd tr s = some r →
      gd.eval L cid tid M₀ M_sh = some (.int 1) →
      r.exited = false →
      r.regs.Extends tr' →
      Phase1Cont L cid tid M₀ M_sh tr' rd' rr' rw' k' →
      Phase1Cont L cid tid M₀ M_sh tr (r.divs ++ rd') (r.shReads ++ rr') (r.globWrites ++ rw') (s :: k')

/-- Structural fuel measure for terminating induction over `List Stmt` (no loops in Phase 0 / Phase 1). -/
def stmtFuel : Stmt → Nat
  | .skip => 1
  | .instr _ => 1
  | .seq s₁ s₂ => 1 + stmtFuel s₁ + stmtFuel s₂
  | .ite _ s₁ s₂ => 1 + max (stmtFuel s₁) (stmtFuel s₂)
  | .doWhile b _ => 1 + stmtFuel b

def contFuel : List Stmt → Nat
  | [] => 0
  | s :: k => stmtFuel s + contFuel k

/-- Pre-barrier continuation invariant: covers arbitrary `seq`-nested continuations up to `.instr giBar`,
    tracking exact remaining Phase 0 `globVecReads` and `shWrites`, and handing off to `Phase1Cont`
    after `giBar`. -/
inductive PreBarCont (L : Launch 𝕜) (cid tid : Nat) (M₀ : Mem 𝕜)
    (giBar : GInstr) (rd1 : List TVal) (rr1 : List (TVal × TVal)) (rw1 : List (TVal × TVal × TVal)) :
    TRegs → List (TVal × TVal) → List (TVal × TVal × TVal) → List Stmt → Prop where
  | atBar {tr tr1 : TRegs} {k1 : List Stmt} :
      tr.Extends tr1 →
      (∀ M_sh, Phase1Cont L cid tid M₀ M_sh tr1 rd1 rr1 rw1 k1) →
      PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr [] [] (.instr giBar :: k1)
  | cons0 {gd : TVal} {tr tr' : TRegs} {s : Stmt} {r : Phase0Res}
      {rr' : List (TVal × TVal)} {rw' : List (TVal × TVal × TVal)} {k' : List Stmt} :
      execPhase0 gd tr s = some r →
      gd.eval L cid tid M₀ Mem.empty = some (.int 1) →
      r.regs.Extends tr' →
      PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr' rr' rw' k' →
      PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr (r.globVecReads ++ rr') (r.shWrites ++ rw') (s :: k')
  | seqSplit {s₁ s₂ : Stmt} {k : List Stmt} {tr : TRegs}
      {rr : List (TVal × TVal)} {rw : List (TVal × TVal × TVal)} :
      PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr rr rw (s₁ :: s₂ :: k) →
      PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr rr rw (.seq s₁ s₂ :: k)

omit C in
private theorem splitBar_to_preBarCont_aux {cid tid : Nat} :
    ∀ {body s0 s1 : Stmt} {giBar : GInstr} {gd : TVal} {tr : TRegs} {r0 : Phase0Res}
      {r_s1 : Phase1Res} {rd_t : List TVal} {rr_t : List (TVal × TVal)}
      {rw_t : List (TVal × TVal × TVal)} {k1_tail : List Stmt},
      splitBar body = some (s0, giBar, s1) →
      execPhase0 gd tr s0 = some r0 →
      gd.eval L cid tid M₀ Mem.empty = some (.int 1) →
      execPhase1 (.const 1) r0.regs s1 = some r_s1 →
      ((r_s1.exited = true ∧ k1_tail = [] ∧ rd_t = [] ∧ rr_t = [] ∧ rw_t = []) ∨
       (r_s1.exited = false ∧ ∀ M_sh, Phase1Cont L cid tid M₀ M_sh r_s1.regs rd_t rr_t rw_t k1_tail)) →
      PreBarCont L cid tid M₀ giBar (r_s1.divs ++ rd_t) (r_s1.shReads ++ rr_t) (r_s1.globWrites ++ rw_t)
        tr r0.globVecReads r0.shWrites (body :: k1_tail)
  | .skip, _, _, _, _, _, _, _, _, _, _, _, hsb, _, _, _, _ => by simp [splitBar] at hsb
  | .ite _ _ _, _, _, _, _, _, _, _, _, _, _, _, hsb, _, _, _, _ => by simp [splitBar] at hsb
  | .doWhile _ _, _, _, _, _, _, _, _, _, _, _, _, hsb, _, _, _, _ => by simp [splitBar] at hsb
  | .instr gi', s0, s1, giBar, gd, tr, r0, r_s1, rd_t, rr_t, rw_t, k1_tail, hsb, hp0, _, hp1, htail => by
    simp only [splitBar] at hsb
    rcases gi' with ⟨grd, ins, f3, f4, f5, f6⟩
    cases grd with
    | some _ => cases hsb
    | none =>
      cases ins with
      | bar sync a b =>
        cases sync with
        | false => cases hsb
        | true =>
          cases a with
          | imm z =>
            by_cases hz : z = 0
            · subst hz; cases b with
              | none =>
                simp only [Option.some.injEq, Prod.mk.injEq] at hsb
                obtain ⟨rfl, rfl, rfl⟩ := hsb
                simp only [execPhase0, Option.some.injEq] at hp0; subst hp0
                simp only [execPhase1, Option.some.injEq] at hp1; subst hp1
                rcases htail with ⟨hex, _⟩ | ⟨_, hk⟩
                · simp at hex
                · simpa using PreBarCont.atBar (TRegs.extends_refl tr) hk
              | some _ => cases hsb
            · simp [hz] at hsb
          | reg _ | shared _ => cases hsb
      | _ => cases hsb
  | .seq a b, s0, s1, giBar, gd, tr, r0, r_s1, rd_t, rr_t, rw_t, k1_tail, hsb, hp0, hgd, hp1, htail => by
    simp only [splitBar] at hsb
    cases ha : splitBar a with
    | some va =>
      rcases va with ⟨a0, bar', a1⟩
      rw [ha] at hsb
      simp only [Option.some.injEq, Prod.mk.injEq] at hsb
      obtain ⟨rfl, rfl, rfl⟩ := hsb
      simp only [execPhase1, Option.bind_eq_bind, Option.bind_eq_some_iff] at hp1
      obtain ⟨ra1, hra1, hb1⟩ := hp1
      split at hb1
      · cases hb1
      · rename_i hra1_ne
        have hra1_ex : ra1.exited = false := by cases h : ra1.exited <;> simp_all
        simp only [Option.bind_eq_some_iff, Option.some.injEq] at hb1
        obtain ⟨rb, hrb, rfl⟩ := hb1
        have hbtail : ∀ M_sh, Phase1Cont L cid tid M₀ M_sh ra1.regs
            (rb.divs ++ rd_t) (rb.shReads ++ rr_t) (rb.globWrites ++ rw_t) (b :: k1_tail) := by
          intro M_sh
          rcases htail with ⟨hex, rfl, rfl, rfl, rfl⟩ | ⟨hex, hk⟩
          · simpa using Phase1Cont.consExit hrb rfl hex
          · exact Phase1Cont.consCont hrb rfl hex (TRegs.extends_refl _) (hk M_sh)
        have hrec := splitBar_to_preBarCont_aux ha hp0 hgd hra1 (Or.inr ⟨hra1_ex, hbtail⟩)
        simpa [List.append_assoc] using PreBarCont.seqSplit hrec
    | none =>
      rw [ha] at hsb
      cases hb : splitBar b with
      | none => rw [hb] at hsb; cases hsb
      | some vb =>
        rcases vb with ⟨b0, bar', b1⟩
        rw [hb] at hsb
        simp only [Option.some.injEq, Prod.mk.injEq] at hsb
        obtain ⟨rfl, rfl, rfl⟩ := hsb
        simp only [execPhase0, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hp0
        obtain ⟨ra, hra, rb0, hrb0, rfl⟩ := hp0
        have hrec := splitBar_to_preBarCont_aux hb hrb0 hgd hp1 htail
        exact PreBarCont.seqSplit (PreBarCont.cons0 hra hgd (TRegs.extends_refl _) hrec)

omit C in
private theorem splitBar_to_preBarCont {cid tid : Nat} {body s0 s1 : Stmt} {giBar : GInstr}
    {r0 : Phase0Res} {r1 : Phase1Res}
    (hsb : splitBar body = some (s0, giBar, s1))
    (hp0 : execPhase0 (.const 1) [] s0 = some r0)
    (hp1 : execPhase1 (.const 1) r0.regs s1 = some r1)
    (hex : r1.exited = true) :
    PreBarCont L cid tid M₀ giBar r1.divs r1.shReads r1.globWrites [] r0.globVecReads r0.shWrites [body] := by
  simpa using splitBar_to_preBarCont_aux (rd_t := []) (rr_t := []) (rw_t := []) (k1_tail := [])
    hsb hp0 rfl hp1 (Or.inl ⟨hex, rfl, rfl, rfl, rfl⟩)

/-- Shared memory write predicate for thread `i` lane `j` in CTA `c`. -/
def shWrittenLane {G MN : ℕ} (sf : Fin G → Fin MN → Fin 32 → 𝕜) {L : Launch 𝕜}
    (c : Fin L.nctaid.size) (hgy : (L.nctaid.pos c.val).y < G)
    (i : Fin 512) (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8)
    (j : Fin 4) (M_sh : Mem 𝕜) : Prop :=
  have hm : (L.nctaid.pos c.val).x * 64 + i.val / 8 < MN := by omega
  have hk : (i.val % 8) * 4 + j.val < 32 := by omega
  M_sh.rd (shCellAddr (i.val / 8) ((i.val % 8) * 4 + j.val)) =
    some ⟨.w32, .num .fp32 (sf ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨_, hm⟩ ⟨_, hk⟩ : ExtReal 𝕜)⟩

/-- Output global memory write predicate for thread `i` stage `s` in CTA `c`. -/
def outWrittenStage {G MN : ℕ} (outBase : ℤ) (sf : Fin G → Fin MN → Fin 32 → 𝕜) {L : Launch 𝕜}
    (c : Fin L.nctaid.size) (hgy : (L.nctaid.pos c.val).y < G)
    (hbx : (L.nctaid.pos c.val).x * 64 < MN)
    (i : Fin 512) (s : Fin 4)
    (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32)
    (M_gl : Mem 𝕜) : Prop :=
  let mStart := (L.nctaid.pos c.val).x * 64
  let mTile := min (MN - mStart) 64
  let idx := i.val + 512 * s.val
  have hmt_pos : 0 < mTile := by omega
  have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
  have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
  have hm_full : mStart + idx % mTile < MN := by
    have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
  M_gl.rd (outCellAddr outBase MN (L.nctaid.pos c.val).y (mStart + idx % mTile) (idx / mTile)) =
    some ⟨.w32, .num .fp32 (sf ⟨(L.nctaid.pos c.val).y, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)⟩

/-- `SharedTileReady` follows once every active thread `i` has written all 4 lanes `j : Fin 4`. -/
private theorem sharedTileReady_of_lanes {c : Fin L.nctaid.size} {M_sh : Mem 𝕜}
    (hgy : (L.nctaid.pos c.val).y < G) (hbx : (L.nctaid.pos c.val).x * 64 < MN)
    (h : ∀ (i : Fin 512) (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4),
      shWrittenLane sf c hgy i hact j M_sh) :
    SharedTileReady (sf := sf) c hgy hbx M_sh := by
  intro mLoc hm k hk
  have hi_lt : mLoc * 8 + k / 4 < 512 := by omega
  have hact : mLoc * 8 + k / 4 < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8 := by omega
  have hlane := h ⟨mLoc * 8 + k / 4, hi_lt⟩ hact ⟨k % 4, Nat.mod_lt _ (by decide)⟩
  unfold shWrittenLane shCellAddr at hlane
  have hdiv : (mLoc * 8 + k / 4) / 8 = mLoc := by omega
  have hmod : (mLoc * 8 + k / 4) % 8 = k / 4 := by omega
  have hk_eq : (k / 4) * 4 + k % 4 = k := by omega
  simpa only [hdiv, hmod, hk_eq] using hlane

/-- Every `(g, m, k)` output cell is written by some `(c, i, s)`! -/
private theorem out_surjective {M_gl : Mem 𝕜}
    (h : ∀ (c : Fin L.nctaid.size) (i : Fin 512) (s : Fin 4)
      (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32),
      outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact M_gl) :
    ∀ (g : Fin G) (m : Fin MN) (k : Fin 32),
      M_gl.rd (outCellAddr outBase MN g.val m.val k.val) =
        some ⟨.w32, .num .fp32 (sf g m k : ExtReal 𝕜)⟩ := by
  intro g m k
  have hbx_lt : m.val / 64 < L.nctaid.x := by rw [C.gx]; omega
  have hgy_lt : g.val < L.nctaid.y := by rw [C.gy]; exact g.isLt
  have hcid_lt : m.val / 64 + L.nctaid.x * g.val < L.nctaid.size := by
    simp only [Dim3.size, C.gz, Nat.mul_one]
    have h1 : m.val / 64 + L.nctaid.x * g.val < L.nctaid.x + L.nctaid.x * g.val := by omega
    have h2 : L.nctaid.x + L.nctaid.x * g.val = L.nctaid.x * (g.val + 1) := by ring
    have h3 : L.nctaid.x * (g.val + 1) ≤ L.nctaid.x * L.nctaid.y := Nat.mul_le_mul_left _ hgy_lt
    omega
  let c : Fin L.nctaid.size := ⟨m.val / 64 + L.nctaid.x * g.val, hcid_lt⟩
  have hpos_x : (L.nctaid.pos c.val).x = m.val / 64 := by
    simp only [Dim3.pos, c]
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hbx_lt]
  have hpos_y : (L.nctaid.pos c.val).y = g.val := by
    simp only [Dim3.pos, c]
    have hdiv : (m.val / 64 + L.nctaid.x * g.val) / L.nctaid.x = g.val := by
      rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hbx_lt, Nat.zero_add]
    rw [hdiv, Nat.mod_eq_of_lt hgy_lt]
  set mStart := (L.nctaid.pos c.val).x * 64
  set mTile := min (MN - mStart) 64
  have hmStart_eq : mStart = (m.val / 64) * 64 := by simp [mStart, hpos_x]
  have hmLoc_lt : m.val % 64 < mTile := by simp only [mTile, hmStart_eq]; omega
  have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
  set idx := k.val * mTile + m.val % 64
  have hidx_act : idx < mTile * 32 := by
    have hk32 : k.val < 32 := k.isLt
    have h1 : k.val * mTile + m.val % 64 < (k.val + 1) * mTile := by
      rw [Nat.add_mul, Nat.one_mul]; omega
    have h2 : (k.val + 1) * mTile ≤ 32 * mTile := Nat.mul_le_mul_right mTile hk32
    rw [Nat.mul_comm 32 mTile] at h2; omega
  have hidx_lt2048 : idx < 2048 := by omega
  let i : Fin 512 := ⟨idx % 512, Nat.mod_lt _ (by decide)⟩
  let s : Fin 4 := ⟨idx / 512, by omega⟩
  have his_eq : i.val + 512 * s.val = idx := by simp only [i, s]; omega
  have hact' : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 := by
    rw [his_eq]; exact hidx_act
  have hwr := h c i s hact'
  unfold outWrittenStage at hwr
  have hk_eq : (i.val + 512 * s.val) / mTile = k.val := by
    rw [his_eq]; simp only [idx]
    rw [Nat.mul_comm k.val mTile, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hmLoc_lt, Nat.add_zero]
  have hm_eq : mStart + (i.val + 512 * s.val) % mTile = m.val := by
    rw [his_eq]; simp only [idx]
    rw [Nat.mul_comm k.val mTile, Nat.mul_add_mod, Nat.mod_eq_of_lt hmLoc_lt, hmStart_eq]; omega
  have hfg : (⟨(L.nctaid.pos c.val).y, ctx_gy_lt C c⟩ : Fin G) = g := Fin.ext hpos_y
  have hfm : (⟨mStart + (i.val + 512 * s.val) % mTile, by
      have hmt_pos : 0 < mTile := by omega
      have : (i.val + 512 * s.val) % mTile < mTile := Nat.mod_lt _ hmt_pos
      have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega⟩ : Fin MN) = m := Fin.ext hm_eq
  have hfk : (⟨(i.val + 512 * s.val) / mTile, Nat.div_lt_of_lt_mul (show i.val + 512 * s.val < mTile * 32 from hact')⟩ : Fin 32) = k :=
    Fin.ext hk_eq
  dsimp only at hwr
  rw [← hpos_y, ← hm_eq, ← hk_eq, hwr, hfg, hfm, hfk]

/-- Single-step theorem for `PreBarCont`: every non-`atBar` continuation takes a deterministic
    `sexec` step (leaving `sh.global`, `sh.bars`, `sh.inflight`, `sh.mbar` unchanged, and only
    possibly storing one valid lane into `sh.shared`), decreasing `contFuel`! -/
private def headNotCollective : List Stmt → Prop
  | .instr g :: _ => g.instr.collective? = none
  | _ => True

private theorem preBarCont_step {c : Fin L.nctaid.size} {i : Fin 512}
    {giBar : GInstr} {rd1 : List TVal} {rr1 : List (TVal × TVal)} {rw1 : List (TVal × TVal × TVal)}
    {tr : TRegs} {rr : List (TVal × TVal)} {rw : List (TVal × TVal × TVal)}
    {k : List Stmt} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    (hpre : PreBarCont L c.val i.val M₀ giBar rd1 rr1 rw1 tr rr rw k)
    (hp : PureThreadInv L c i M₀ Mem.empty tr th)
    (hns : tr.NoShLoad)
    (hreads : ∀ p ∈ rr,
      p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
      p.2.eval L c.val i.val M₀ Mem.empty = tvSfAddr.eval L c.val i.val M₀ Mem.empty)
    (hwrites : ∀ p ∈ rw,
      p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
      ∃ j : Fin 4,
        p.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty ∧
        p.2.2.eval L c.val i.val M₀ Mem.empty = (TVal.globLoad (tvSfAddrLane j.val)).eval L c.val i.val M₀ Mem.empty)
    (hgl_sf : ∀ (g : Fin G) (m : Fin MN) (k' : Fin 32),
      sh.global.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32 =
        M₀.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32)
    (hmbar : ∀ p, sh.mbar p = none)
    (hsh_disj : MemRead.CellsDisjoint sh.shared) (hsh_le8 : sh.shared.CellsLe8)
    (hnotBar : ¬ (∃ k1, k = .instr giBar :: k1)) :
    headNotCollective k ∧
    ∃ th' sh' tr' rr' rw' k',
      sexec (L.cta c.val) i.val ⟨th, k⟩ sh = some (.next ⟨th', k'⟩ sh') ∧
      contFuel k' < contFuel k ∧
      PureThreadInv L c i M₀ Mem.empty tr' th' ∧
      tr'.NoShLoad ∧
      PreBarCont L c.val i.val M₀ giBar rd1 rr1 rw1 tr' rr' rw' k' ∧
      (∀ p ∈ rr', p ∈ rr) ∧
      (∀ p ∈ rw', p ∈ rw) ∧
      sh'.global = sh.global ∧ sh'.bars = sh.bars ∧ sh'.inflight = sh.inflight ∧
      sh'.mbar = sh.mbar ∧ sh'.clusterWarps = sh.clusterWarps ∧
      MemRead.CellsDisjoint sh'.shared ∧ sh'.shared.CellsLe8 ∧
      ((sh'.shared = sh.shared ∧
        ∀ p ∈ rw, p.1.eval L c.val i.val M₀ Mem.empty = some (.int 1) → p ∈ rw') ∨
       (∃ (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4) (p0 : TVal × TVal × TVal),
         rw = p0 :: rw' ∧
         p0.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty ∧
         shWrittenLane sf c (ctx_gy_lt C c) i hact j sh'.shared ∧
         (∀ (m' k' : Nat) (v' : Val 𝕜), k' < 32 →
           (m' ≠ i.val / 8 ∨ k' ≠ (i.val % 8) * 4 + j.val) →
           sh.shared.rd (shCellAddr m' k') = some ⟨.w32, v'⟩ →
           sh'.shared.rd (shCellAddr m' k') = some ⟨.w32, v'⟩))) := by
  have hsb : th.sharedBase = (L.cta c.val).sharedBase i.val := by
    rw [hp.shBase, ctx_sharedBase_zero C]
  cases hpre with
  | atBar _ _ => exact absurd ⟨_, rfl⟩ hnotBar
  | seqSplit hsub =>
    refine ⟨trivial, th, sh, tr, rr, rw, _, ?_, ?_, hp, hns, hsub,
      fun _ h => h, fun _ h => h, rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
      Or.inl ⟨rfl, fun _ h _ => h⟩⟩
    · simp [sexec]
    · simp only [contFuel, stmtFuel]; omega
  | @cons0 gd _ tr_next s r rr_tail rw_tail k' hs hgd hext hcont =>
    cases s with
    | skip =>
      simp only [execPhase0, Option.some.injEq] at hs; subst hs
      refine ⟨trivial, th, sh, tr_next, rr_tail, rw_tail, k', ?_, ?_,
        hp.of_extends hext, TRegs.noShLoad_of_extends hext hns, hcont,
        fun _ h => h, fun _ h => h, rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
        Or.inl ⟨rfl, fun _ h _ => h⟩⟩
      · simp [sexec]
      · simp only [contFuel, stmtFuel]; omega
    | seq s₁ s₂ =>
      simp only [execPhase0, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hs
      obtain ⟨r1, hr1, r2, hr2, rfl⟩ := hs
      have hcont' : PreBarCont L c.val i.val M₀ giBar rd1 rr1 rw1 tr
          (r1.globVecReads ++ (r2.globVecReads ++ rr_tail))
          (r1.shWrites ++ (r2.shWrites ++ rw_tail)) (s₁ :: s₂ :: k') :=
        PreBarCont.cons0 hr1 hgd (TRegs.extends_refl _) (PreBarCont.cons0 hr2 hgd hext hcont)
      refine ⟨trivial, th, sh, tr,
        r1.globVecReads ++ (r2.globVecReads ++ rr_tail),
        r1.shWrites ++ (r2.shWrites ++ rw_tail),
        s₁ :: s₂ :: k', ?_, ?_, hp, hns, hcont',
        fun _ h => by simpa [List.append_assoc] using h,
        fun _ h => by simpa [List.append_assoc] using h,
        rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
        Or.inl ⟨rfl, fun _ h _ => by simpa [List.append_assoc] using h⟩⟩
      · simp [sexec]
      · simp only [contFuel, stmtFuel]; omega
    | ite g s₁ s₂ =>
      simp only [execPhase0] at hs
      split at hs
      · cases hs
      · rename_i hnotpi
        have hpi : (tr.evalGuard g).isPureInt = true := by
          cases h : (tr.evalGuard g).isPureInt <;> simp_all
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hs
        obtain ⟨r1, hr1, r2, hr2, rfl⟩ := hs
        have hgev := ctx_evalGuard_eq C hp hpi
        by_cases hhold : g.holds th.regs = true
        · have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ Mem.empty = some (.int 1) := by
            simp [TVal.eval, hgd, hgev, hhold]
          have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ Mem.empty = some (.int 0) := by
            simp [TVal.eval, hgd, hgev, hhold]
          have hdead2 := (execPhase0_guard_dead hr2 (Or.inr hgd2)).2
          have hext1 : r1.regs.Extends tr_next := TRegs.extends_trans (TRegs.extends_merge_left r1.regs r2.regs) hext
          have hcont' := PreBarCont.cons0 hr1 hgd1 hext1 hcont
          refine ⟨trivial, th, sh, tr, r1.globVecReads ++ rr_tail, r1.shWrites ++ rw_tail,
            s₁ :: k', ?_, ?_, hp, hns, hcont',
            fun p hp' => by rcases List.mem_append.mp hp' with h1 | h2; exact List.mem_append_left _ (List.mem_append_left _ h1); exact List.mem_append_right _ h2,
            fun p hp' => by rcases List.mem_append.mp hp' with h1 | h2; exact List.mem_append_left _ (List.mem_append_left _ h1); exact List.mem_append_right _ h2,
            rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
            Or.inl ⟨rfl, fun p hp' h1 => ?_⟩⟩
          · simp [sexec, hhold]
          · simp only [contFuel, stmtFuel]; omega
          · rcases List.mem_append.mp hp' with h12 | ht
            · rcases List.mem_append.mp h12 with h1' | h2'
              · exact List.mem_append_left _ h1'
              · exact absurd h1 (hdead2 p h2')
            · exact List.mem_append_right _ ht
        · have hholdf : g.holds th.regs = false := Bool.eq_false_iff.mpr hhold
          have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ Mem.empty = some (.int 0) := by
            simp [TVal.eval, hgd, hgev, hholdf]
          have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ Mem.empty = some (.int 1) := by
            simp [TVal.eval, hgd, hgev, hholdf]
          have hdead1 := (execPhase0_guard_dead hr1 (Or.inr hgd1)).2
          have hext2 : r2.regs.Extends tr_next := TRegs.extends_trans (TRegs.extends_merge_right r1.regs r2.regs) hext
          have hcont' := PreBarCont.cons0 hr2 hgd2 hext2 hcont
          refine ⟨trivial, th, sh, tr, r2.globVecReads ++ rr_tail, r2.shWrites ++ rw_tail,
            s₂ :: k', ?_, ?_, hp, hns, hcont',
            fun p hp' => by rcases List.mem_append.mp hp' with h1 | h2; exact List.mem_append_left _ (List.mem_append_right _ h1); exact List.mem_append_right _ h2,
            fun p hp' => by rcases List.mem_append.mp hp' with h1 | h2; exact List.mem_append_left _ (List.mem_append_right _ h1); exact List.mem_append_right _ h2,
            rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
            Or.inl ⟨rfl, fun p hp' h1 => ?_⟩⟩
          · simp [sexec, hholdf]
          · simp only [contFuel, stmtFuel]; omega
          · rcases List.mem_append.mp hp' with h12 | ht
            · rcases List.mem_append.mp h12 with h1' | h2'
              · exact absurd h1 (hdead1 p h1')
              · exact List.mem_append_left _ h2'
            · exact List.mem_append_right _ ht
    | doWhile _ _ => simp [execPhase0] at hs
    | instr gi =>
      rcases gi with ⟨grd, ins, f3, f4, f5, f6⟩
      cases grd with
      | some _ => simp [execPhase0] at hs
      | none =>
        have hstep_pure : ∀ (tr_p : TRegs), stepPureInstr tr ins = some (tr_p, []) →
            r = ⟨tr_p, [], []⟩ →
            ins.collective? = none ∧
            ∃ th' sh' tr' rr' rw' k_next,
              sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, ins, f3, f4, f5, f6⟩ :: k'⟩ sh = some (.next ⟨th', k_next⟩ sh') ∧
              contFuel k_next < contFuel (.instr ⟨none, ins, f3, f4, f5, f6⟩ :: k') ∧
              PureThreadInv L c i M₀ Mem.empty tr' th' ∧ tr'.NoShLoad ∧
              PreBarCont L c.val i.val M₀ giBar rd1 rr1 rw1 tr' rr' rw' k_next ∧
              (∀ p ∈ rr', p ∈ r.globVecReads ++ rr_tail) ∧
              (∀ p ∈ rw', p ∈ r.shWrites ++ rw_tail) ∧
              sh'.global = sh.global ∧ sh'.bars = sh.bars ∧ sh'.inflight = sh.inflight ∧
              sh'.mbar = sh.mbar ∧ sh'.clusterWarps = sh.clusterWarps ∧
              MemRead.CellsDisjoint sh'.shared ∧ sh'.shared.CellsLe8 ∧
              ((sh'.shared = sh.shared ∧
                ∀ p ∈ r.shWrites ++ rw_tail, p.1.eval L c.val i.val M₀ Mem.empty = some (.int 1) → p ∈ rw') ∨
               (∃ (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4) (p0 : TVal × TVal × TVal),
                 r.shWrites ++ rw_tail = p0 :: rw' ∧
                 p0.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty ∧
                 shWrittenLane sf c (ctx_gy_lt C c) i hact j sh'.shared ∧
                 (∀ (m' k' : Nat) (v' : Val 𝕜), k' < 32 →
                   (m' ≠ i.val / 8 ∨ k' ≠ (i.val % 8) * 4 + j.val) →
                   sh.shared.rd (shCellAddr m' k') = some ⟨.w32, v'⟩ →
                   sh'.shared.rd (shCellAddr m' k') = some ⟨.w32, v'⟩))) := by
          intro tr_p hsp hr_eq
          subst hr_eq
          obtain ⟨hcoll, th', heacc, hp', hns'⟩ := exec_stepPureInstr C (sh := sh) hsp hp (by simp)
          have hnot_bra : ∀ lbl, ins ≠ .bra lbl := by rintro lbl rfl; simp [stepPureInstr] at hsp
          have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, ins, f3, f4, f5, f6⟩ :: k'⟩ sh =
              some (.next ⟨th', k'⟩ sh) := by
            cases ins with
            | bra _ => exact absurd rfl (hnot_bra _)
            | _ => simp [sexec, execG, heacc]
          refine ⟨hcoll, th', sh, tr_next, rr_tail, rw_tail, k', hsexec, ?_,
            hp'.of_extends hext, TRegs.noShLoad_of_extends hext (hns' hns), hcont,
            fun _ h => h, fun _ h => h, rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
            Or.inl ⟨rfl, fun _ h _ => h⟩⟩
          simp only [contFuel, stmtFuel]; omega
        unfold execPhase0 at hs; dsimp only at hs
        split at hs
        · rename_i t d0 d1 d2 d3 a
          split at hs
          · rename_i hcond
            simp only [Bool.and_eq_true, beq_iff_eq] at hcond
            injection hs with hs; subst hs
            obtain ⟨htw, hpi_a⟩ := hcond
            obtain ⟨hgd_eq, haddr_eq⟩ := hreads (gd, tr.evalAddr a) (by simp)
            have hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8 := by
              rw [hgd, eval_tvGuard0 C Mem.empty c i] at hgd_eq
              by_contra hnot; simp [hnot] at hgd_eq
            have hgy := ctx_gy_lt C c
            have hm_lt : (L.nctaid.pos c.val).x * 64 + i.val / 8 < MN := by omega
            have haddr_val : (tr.evalAddr a).eval L c.val i.val M₀ Mem.empty =
                some (.int (sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                  (i.val % 8) * 4 : ℕ) : ℤ) * 4)) := by
              rw [haddr_eq]
              simpa [tvSfAddrLane] using eval_tvSfAddrLane C Mem.empty c i hact ⟨0, by decide⟩
            have hs0 := C.sf0
            have hsfb0 := (C.sf_loaded ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4, by omega⟩).1
            dsimp only at hsfb0
            have haddr_th : th.addrIn? .global a =
                some (sfCellAddr sfBase MN (L.nctaid.pos c.val).y ((L.nctaid.pos c.val).x * 64 + i.val / 8) ((i.val % 8) * 4)) := by
              have h := evalAddr_eq hp.regMatch hsb (by omega) (by simp only [Width.bits]; omega) haddr_val
              simpa [Thread.addrIn?, sfCellAddr] using h
            set p := sfCellAddr sfBase MN (L.nctaid.pos c.val).y ((L.nctaid.pos c.val).x * 64 + i.val / 8) ((i.val % 8) * 4)
            have hal16 : p % 16 = 0 :=
              toNat_mod_16 C.sf0 C.sf_align
            have hlane_load : ∀ (j : Fin 4),
                sh.global.load (p + j.val * 4) .w32 =
                  some (.num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4 + j.val, by omega⟩ : ExtReal 𝕜)) ∧
                M₀.load (p + j.val * 4) .w32 =
                  some (.num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4 + j.val, by omega⟩ : ExtReal 𝕜)) := by
              intro j
              have hpj : p + j.val * 4 =
                  sfCellAddr sfBase MN (L.nctaid.pos c.val).y ((L.nctaid.pos c.val).x * 64 + i.val / 8) ((i.val % 8) * 4 + j.val) :=
                toNat_add_mul4 C.sf0
              rw [hpj, hgl_sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4 + j.val, by omega⟩]
              exact ⟨(C.sf_loaded ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨_, by omega⟩).2,
                     (C.sf_loaded ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨_, by omega⟩).2⟩
            let v (j : Fin 4) : Val 𝕜 := .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4 + j.val, by omega⟩ : ExtReal 𝕜)
            have hpl : (L.cta c.val).placeOf i.val .global p (4 * 4) = some p :=
              Launch.placeOf_ne_shared (by decide) _ _
            have hmap : (List.range 4).mapM (fun j => sh.global.load (p + j * 4) .w32) =
                some [v ⟨0, by decide⟩, v ⟨1, by decide⟩, v ⟨2, by decide⟩, v ⟨3, by decide⟩] := by
              simp only [List.range_succ, List.range_zero, List.nil_append, List.cons_append,
                List.mapM_cons, List.mapM_nil, pure, Option.pure_def, Option.bind_eq_bind,
                (hlane_load ⟨0, by decide⟩).1, (hlane_load ⟨1, by decide⟩).1,
                (hlane_load ⟨2, by decide⟩).1, (hlane_load ⟨3, by decide⟩).1, Option.bind_some]
              rfl
            have he : exec (L.cta c.val) i.val (.ldv .global t .w32 [d0, d1, d2, d3] a) th sh =
                .next ((((th.set d0 (v ⟨0, by decide⟩)).set d1 (v ⟨1, by decide⟩)).set d2 (v ⟨2, by decide⟩)).set d3 (v ⟨3, by decide⟩)).next sh := by
              simp only [exec, List.length_cons, List.length_nil, htw, Width.bytes, haddr_th,
                hpl, withSome, show p % (4 * 4) = 0 from hal16, ne_eq, not_true_eq_false,
                ↓reduceIte, reduceCtorEq, false_and, Launch.spaceAt, Launch.read, hmap,
                ITy.widen, List.mapM_cons, List.mapM_nil, pure, Option.pure_def,
                Option.bind_eq_bind, Option.bind_some, List.zip_cons_cons, List.zip_nil_right,
                List.foldl_cons, List.foldl_nil]
            have heacc := execAccess_empty_wg_tc hp.wg hp.tc he hp.wg
            have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, .ldv .global t .w32 [d0, d1, d2, d3] a, f3, f4, f5, f6⟩ :: k'⟩ sh =
                some (.next ⟨((((th.set d0 (v ⟨0, by decide⟩)).set d1 (v ⟨1, by decide⟩)).set d2 (v ⟨2, by decide⟩)).set d3 (v ⟨3, by decide⟩)).next, k'⟩ sh) := by
              simp [sexec, execG, heacc]
            have htv_gl : ∀ (j : Fin 4),
                (TVal.globLoad (if j.val = 0 then tr.evalAddr a else .ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const (j.val * 4)))).eval
                  L c.val i.val M₀ Mem.empty = some (v j) := by
              intro j
              rcases j with ⟨jv, hjv⟩
              cases jv with
              | zero =>
                simp only [↓reduceIte, TVal.eval, haddr_val]
                have h0 := (hlane_load ⟨0, by decide⟩).2
                simp only [Nat.zero_mul, Nat.add_zero] at h0
                simpa [p, sfCellAddr, v] using h0
              | succ j' =>
                have hsfbj := (C.sf_loaded ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨(i.val % 8) * 4 + (j' + 1), by omega⟩).1
                dsimp only at hsfbj
                simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte,
                  TVal.eval, haddr_val, ITy.read, IBin.eval, Width.bits]
                have hmod : (toSigned .w64 (sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                    (i.val % 8) * 4 : ℕ) : ℤ) * 4) + toSigned .w64 (((j' + 1 : ℕ) : ℤ) * 4)) % 2 ^ 64 =
                    sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                    ((i.val % 8) * 4 + (j' + 1)) : ℕ) : ℤ) * 4 := by
                  rw [add_s64_mod_eq]
                  have harith : sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                      (i.val % 8) * 4 : ℕ) : ℤ) * 4 + ((j' + 1 : ℕ) : ℤ) * 4 =
                      sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                      ((i.val % 8) * 4 + (j' + 1)) : ℕ) : ℤ) * 4 := by push_cast; ring
                  rw [harith, Int.emod_eq_of_lt (by omega) (by omega)]
                have hmod_nat : (sfBase + ((((L.nctaid.pos c.val).y * MN + ((L.nctaid.pos c.val).x * 64 + i.val / 8)) * 32 +
                    ((i.val % 8) * 4 + (j' + 1)) : ℕ) : ℤ) * 4).toNat = p + (j' + 1) * 4 :=
                  (toNat_add_mul4 C.sf0).symm
                change M₀.load (((toSigned .w64 _ + toSigned .w64 _) % 2 ^ 64).toNat) .w32 = _
                rw [hmod, hmod_nat]
                exact (hlane_load ⟨j' + 1, hjv⟩).2
            have haddr_wf : (tr.evalAddr a).EnvOk ∧ (tr.evalAddr a).DivOk L c.val i.val M₀ Mem.empty := by
              cases a with
              | reg r off =>
                simp only [TRegs.evalAddr] at hpi_a ⊢
                split at hpi_a <;> split
                · have hne : tr.get B64 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  exact hp.wf B64 r.idx hne
                · contradiction
                · contradiction
                · simp only [TVal.isPureInt, Bool.and_eq_true] at hpi_a
                  have hne : tr.get B64 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  obtain ⟨he', hd'⟩ := hp.wf B64 r.idx hne
                  exact ⟨⟨he', trivial⟩, ⟨hd', trivial, ⟨(fun h => by cases h), by decide⟩⟩⟩
              | imm _ => exact ⟨trivial, trivial⟩
              | wide _ _ | shared _ => simp [TRegs.evalAddr, TVal.isPureInt] at hpi_a
            have hm0 := TRegs.matches_set_bits (d := d0) hp.regMatch (by simpa using htv_gl ⟨0, by decide⟩)
            have hm1 := TRegs.matches_set_bits (d := d1) hm0 (by simpa using htv_gl ⟨1, by decide⟩)
            have hm2 := TRegs.matches_set_bits (d := d2) hm1 (by simpa using htv_gl ⟨2, by decide⟩)
            have hm3 := TRegs.matches_set_bits (d := d3) hm2 (by simpa using htv_gl ⟨3, by decide⟩)
            have hwf_off : ∀ (off : ℤ), (TVal.globLoad (.ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const off))).EnvOk ∧
                (TVal.globLoad (.ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const off))).DivOk L c.val i.val M₀ Mem.empty :=
              fun _ => ⟨⟨haddr_wf.1, trivial⟩, ⟨haddr_wf.2, trivial, ⟨(fun h => by cases h), by decide⟩⟩⟩
            have hwf0 := TRegs.wf_set (τ := B32) (idx := d0.idx) (tv := .globLoad (tr.evalAddr a)) hp.wf haddr_wf.1 haddr_wf.2
            have hwf1 := TRegs.wf_set (τ := B32) (idx := d1.idx) hwf0 (hwf_off 4).1 (hwf_off 4).2
            have hwf2 := TRegs.wf_set (τ := B32) (idx := d2.idx) hwf1 (hwf_off 8).1 (hwf_off 8).2
            have hwf3 := TRegs.wf_set (τ := B32) (idx := d3.idx) hwf2 (hwf_off 12).1 (hwf_off 12).2
            have hir_num : ∀ (j : Fin 4) (tv : TVal),
                tv.eval L c.val i.val M₀ Mem.empty = some (v j) →
                ∀ z, tv.eval L c.val i.val M₀ Mem.empty = some (.int z) → 0 ≤ z ∧ z < 2 ^ Width.w32.bits :=
              fun _ _ hv _ hz => by rw [hv] at hz; cases hz
            have hir0 := TRegs.inRange_set_bits (w0 := .w32) (idx0 := d0.idx) hp.inRange (hir_num ⟨0, by decide⟩ _ (by simpa using htv_gl ⟨0, by decide⟩))
            have hir1 := TRegs.inRange_set_bits (w0 := .w32) (idx0 := d1.idx) hir0 (hir_num ⟨1, by decide⟩ _ (by simpa using htv_gl ⟨1, by decide⟩))
            have hir2 := TRegs.inRange_set_bits (w0 := .w32) (idx0 := d2.idx) hir1 (hir_num ⟨2, by decide⟩ _ (by simpa using htv_gl ⟨2, by decide⟩))
            have hir3 := TRegs.inRange_set_bits (w0 := .w32) (idx0 := d3.idx) hir2 (hir_num ⟨3, by decide⟩ _ (by simpa using htv_gl ⟨3, by decide⟩))
            have hns_a : (tr.evalAddr a).noShLoad = true := TVal.noShLoad_of_isPureInt hpi_a
            have hns0 := TRegs.noShLoad_set (τ0 := B32) (idx0 := d0.idx) (tv := .globLoad (tr.evalAddr a)) hns hns_a
            have hns1 := TRegs.noShLoad_set (τ0 := B32) (idx0 := d1.idx) (tv := .globLoad (.ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const 4))) hns0 (by simp [TVal.noShLoad, hns_a])
            have hns2 := TRegs.noShLoad_set (τ0 := B32) (idx0 := d2.idx) (tv := .globLoad (.ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const 8))) hns1 (by simp [TVal.noShLoad, hns_a])
            have hns3 := TRegs.noShLoad_set (τ0 := B32) (idx0 := d3.idx) (tv := .globLoad (.ibin .add ⟨.s, .w64⟩ (tr.evalAddr a) (.const 12))) hns2 (by simp [TVal.noShLoad, hns_a])
            have hp3 : PureThreadInv L c i M₀ Mem.empty _
                ((((th.set d0 (v ⟨0, by decide⟩)).set d1 (v ⟨1, by decide⟩)).set d2 (v ⟨2, by decide⟩)).set d3 (v ⟨3, by decide⟩)).next :=
              ⟨hp.running, hp.shBase, hp.wg, hp.tc, by simpa [Thread.set, Thread.next] using hm3, hwf3, hir3⟩
            refine ⟨rfl, _, sh, tr_next, rr_tail, rw_tail, k', hsexec, ?_,
              hp3.of_extends hext, TRegs.noShLoad_of_extends hext hns3, hcont,
              fun _ h => List.mem_cons_of_mem _ h, fun _ h => h,
              rfl, rfl, rfl, rfl, rfl, hsh_disj, hsh_le8,
              Or.inl ⟨rfl, fun _ h _ => h⟩⟩
            simp only [contFuel, stmtFuel]; omega
          · cases hs
        · rename_i t a v
          split at hs
          · rename_i hcond
            simp only [Bool.and_eq_true, beq_iff_eq] at hcond
            injection hs with hs; subst hs
            obtain ⟨htw, hpi_a⟩ := hcond
            obtain ⟨hgd_eq, j, haddr_eq, hval_eq⟩ := hwrites (gd, tr.evalAddr a, tr.evalOpnd v) (by simp)
            have hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8 := by
              rw [hgd, eval_tvGuard0 C Mem.empty c i] at hgd_eq
              by_contra hnot; simp [hnot] at hgd_eq
            have hgy := ctx_gy_lt C c
            have hm_lt : (L.nctaid.pos c.val).x * 64 + i.val / 8 < MN := by omega
            have hk_lt : (i.val % 8) * 4 + j.val < 32 := by omega
            have hi_lt := i.isLt
            have hsh_eval : (tr.evalAddr a).eval L c.val i.val M₀ Mem.empty =
                some (.int ((shCellAddr (i.val / 8) ((i.val % 8) * 4 + j.val) : ℕ) : ℤ)) := by
              rw [haddr_eq, eval_tvSmemAddrLane C Mem.empty c i j]
              unfold shCellAddr; congr 3; omega
            have haddr_th : th.addrIn? .shared a = some (shCellAddr (i.val / 8) ((i.val % 8) * 4 + j.val)) := by
              have h := evalAddr_eq hp.regMatch hsb (Nat.cast_nonneg _)
                (by unfold shCellAddr; simp only [Width.bits]; omega) hsh_eval
              simpa [Thread.addrIn?] using h
            have hval_eval : (tr.evalOpnd v).eval L c.val i.val M₀ Mem.empty =
                some (.num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)) := by
              rw [hval_eq]
              simp only [TVal.eval, eval_tvSfAddrLane C Mem.empty c i hact j]
              exact (C.sf_loaded ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨_, hk_lt⟩).2
            let vf : Val 𝕜 := .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_lt⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)
            have hv_th : th.eval v = vf :=
              evalOpnd_bits_eq hp.regMatch hsb hval_eval
            set q := shCellAddr (i.val / 8) ((i.val % 8) * 4 + j.val)
            have hal4 : q % 4 = 0 := by simp [q, shCellAddr]
            have hpl : (L.cta c.val).placeOf i.val .shared q 4 = some q :=
              Launch.placeOf_of_single (by simp [Launch.cta, C.cluster, Dim3.size]) _ _ _ _
            have hmbar_q : (sh.mbarAt q).isSome = false := by simp [CTAShared.mbarAt, hmbar]
            have hchop_v : Val.chop .w32 .w32 vf = some vf := by
              simp [Val.chop, Width.halves, Width.bits]
            let sh' : CTAShared 𝕜 := { sh with shared := sh.shared.store q .w32 vf }
            have he : exec (L.cta c.val) i.val (.st .shared t .w32 a v) th sh =
                .next th.next sh' := by
              simp only [exec, htw, Width.bytes, haddr_th, hpl, withSome, hal4, ne_eq,
                not_true_eq_false, ↓reduceIte, reduceCtorEq, false_and, hmbar_q, and_false,
                hv_th, hchop_v, Launch.spaceAt, CTAShared.write, CTAShared.store, sh']
            have heacc := execAccess_empty_wg_tc hp.wg hp.tc he hp.wg
            have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, .st .shared t .w32 a v, f3, f4, f5, f6⟩ :: k'⟩ sh =
                some (.next ⟨th.next, k'⟩ sh') := by
              simp [sexec, execG, heacc]
            refine ⟨rfl, th.next, sh',
              tr_next, rr_tail, rw_tail, k', hsexec, by simp [contFuel, stmtFuel],
              hp.next.of_extends hext, TRegs.noShLoad_of_extends hext hns, hcont,
              fun _ h => h, fun _ h => List.mem_cons_of_mem _ h,
              rfl, rfl, rfl, rfl, rfl,
              Mem.store_cellsDisjoint hsh_disj hsh_le8 q .w32 vf,
              Mem.store_cellsLe8 hsh_le8 q (by decide) vf,
              Or.inr ⟨hact, j, (gd, tr.evalAddr a, tr.evalOpnd v), rfl, haddr_eq, ?_, ?_⟩⟩
            · dsimp only [shWrittenLane, sh', q, vf]
              exact Mem.rd_store_self _ _ _ _
            · intro m' k'' v' hk'' hne hcell
              have hdisj := shCellAddr_disjoint hk_lt hk''
                (by rcases hne with h | h; exact Or.inl (Ne.symm h); exact Or.inr (Ne.symm h))
              exact Mem.rd_store_disjoint_cell hsh_disj hsh_le8 hal4 hcell hdisj
          · cases hs
        · split at hs
          · rename_i tr_p hsp
            injection hs with hs
            exact hstep_pure tr_p hsp hs.symm
          · cases hs

set_option maxHeartbeats 1600000 in
/-- Single-step theorem for `Phase1Cont`: every Phase 1 continuation takes a deterministic `sexec` step
    (never touching `sh.shared`, `sh.bars`, `sh.inflight`, `sh.mbar`, `sh.clusterWarps`), either exiting
    via `ret` (when `k = [.instr .ret]` and no active global writes remain), or stepping to a smaller
    `Phase1Cont` (possibly performing one aligned `.w32` global store to `outCellAddr`). -/
private theorem phase1Cont_step {c : Fin L.nctaid.size} {i : Fin 512}
    {tr : TRegs} {rd : List TVal} {rr : List (TVal × TVal)} {rw : List (TVal × TVal × TVal)}
    {k : List Stmt} {th : Thread 𝕜} {sh : CTAShared 𝕜}
    (hp1 : Phase1Cont L c.val i.val M₀ sh.shared tr rd rr rw k)
    (hp : PureThreadInv L c i M₀ sh.shared tr th)
    (hsh_ready : SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) sh.shared)
    (hdivs : ∀ d ∈ rd, d.eval L c.val i.val M₀ sh.shared =
      some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)))
    (hreads : ∀ p ∈ rr, ∃ s : Fin 4,
      p.1.eval L c.val i.val M₀ sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ sh.shared ∧
      p.2.eval L c.val i.val M₀ sh.shared = (tvShRd s.val).eval L c.val i.val M₀ sh.shared)
    (hwrites : ∀ p ∈ rw, ∃ s : Fin 4,
      p.1.eval L c.val i.val M₀ sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ sh.shared ∧
      p.2.1.eval L c.val i.val M₀ sh.shared = (tvOutAddr s.val).eval L c.val i.val M₀ sh.shared ∧
      p.2.2.eval L c.val i.val M₀ sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val i.val M₀ sh.shared)
    (hmbar : ∀ p, sh.mbar p = none)
    (hgl_disj : MemRead.CellsDisjoint sh.global) (hgl_le8 : sh.global.CellsLe8)
    (hgl_sf_disj : ∀ (g1 : Fin G) (m1 : Fin MN) (k1 : Fin 32) (g2 : Fin G) (m2 : Fin MN) (k2 : Fin 32),
      RangesCellDisjoint sh.global
        (outCellAddr outBase MN g1.val m1.val k1.val) 4
        (sfCellAddr sfBase MN g2.val m2.val k2.val) 4)
    (hgl_sf : ∀ (g : Fin G) (m : Fin MN) (k' : Fin 32),
      sh.global.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32 =
        M₀.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32) :
    headNotCollective k ∧
    ∃ th' sh' k',
      sexec (L.cta c.val) i.val ⟨th, k⟩ sh = some (.next ⟨th', k'⟩ sh') ∧
      contFuel k' < contFuel k ∧
      sh'.shared = sh.shared ∧ sh'.bars = sh.bars ∧ sh'.inflight = sh.inflight ∧
      sh'.mbar = sh.mbar ∧ sh'.clusterWarps = sh.clusterWarps ∧
      MemRead.CellsDisjoint sh'.global ∧ sh'.global.CellsLe8 ∧
      (∀ (g1 : Fin G) (m1 : Fin MN) (k1 : Fin 32) (g2 : Fin G) (m2 : Fin MN) (k2 : Fin 32),
        RangesCellDisjoint sh'.global
          (outCellAddr outBase MN g1.val m1.val k1.val) 4
          (sfCellAddr sfBase MN g2.val m2.val k2.val) 4) ∧
      (∀ (g : Fin G) (m : Fin MN) (k' : Fin 32),
        sh'.global.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32 =
          M₀.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32) ∧
      ((th'.status = .exited ∧ sh'.global = sh.global ∧
        ∀ p ∈ rw, p.1.eval L c.val i.val M₀ sh.shared ≠ some (.int 1)) ∨
       (∃ tr' rd' rr' rw',
         PureThreadInv L c i M₀ sh.shared tr' th' ∧
         Phase1Cont L c.val i.val M₀ sh.shared tr' rd' rr' rw' k' ∧
         (∀ d ∈ rd', d ∈ rd) ∧ (∀ p ∈ rr', p ∈ rr) ∧ (∀ p ∈ rw', p ∈ rw) ∧
         ((sh'.global = sh.global ∧
           ∀ p ∈ rw, p.1.eval L c.val i.val M₀ sh.shared = some (.int 1) → p ∈ rw') ∨
          (∃ (s : Fin 4) (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32)
             (p0 : TVal × TVal × TVal),
            rw = p0 :: rw' ∧
            p0.2.1.eval L c.val i.val M₀ sh.shared = (tvOutAddr s.val).eval L c.val i.val M₀ sh.shared ∧
            outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact sh'.global ∧
            (∀ (g' : Fin G) (m' : Fin MN) (k' : Fin 32) (v' : Val 𝕜),
              let mStart := (L.nctaid.pos c.val).x * 64
              let mTile := min (MN - mStart) 64
              let idx := i.val + 512 * s.val
              (g'.val ≠ (L.nctaid.pos c.val).y ∨ m'.val ≠ mStart + idx % mTile ∨ k'.val ≠ idx / mTile) →
              sh.global.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩ →
              sh'.global.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩))))) := by
  have hsb : th.sharedBase = (L.cta c.val).sharedBase i.val := by
    rw [hp.shBase, ctx_sharedBase_zero C]
  have hgy := ctx_gy_lt C c
  have hbx := ctx_mStart_lt C c
  -- Unify `consExit` and `consCont` by matching on `hp1`!
  cases hp1 with
  | @consExit gd _ s r hs hgd hex =>
    cases s with
    | skip => simp [execPhase1] at hs; subst hs; simp at hex
    | doWhile _ _ => simp [execPhase1] at hs
    | seq s₁ s₂ =>
      simp only [execPhase1, Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
      obtain ⟨r1, hr1, h2⟩ := hs
      split at h2
      · cases h2
      · rename_i hne
        have hr1_ex : r1.exited = false := by cases h : r1.exited <;> simp_all
        simp only [Option.bind_eq_some_iff, Option.some.injEq] at h2
        obtain ⟨r2, hr2, rfl⟩ := h2
        refine ⟨trivial, th, sh, [s₁, s₂], by simp [sexec], by simp [contFuel, stmtFuel],
          rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
          Or.inr ⟨tr, r1.divs ++ r2.divs, r1.shReads ++ r2.shReads, r1.globWrites ++ r2.globWrites,
            hp, Phase1Cont.consCont hr1 hgd hr1_ex (TRegs.extends_refl _) (Phase1Cont.consExit hr2 hgd hex),
            fun _ h => h, fun _ h => h, fun _ h => h, Or.inl ⟨rfl, fun _ h _ => h⟩⟩⟩
    | ite g s₁ s₂ =>
      simp only [execPhase1] at hs
      split at hs
      · cases hs
      · rename_i hnotpi
        have hpi : (tr.evalGuard g).isPureInt = true := by
          cases h : (tr.evalGuard g).isPureInt <;> simp_all
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
        obtain ⟨r1, hr1, r2, hr2, h3⟩ := hs
        split at h3
        · rename_i heq_ex
          simp only [Option.some.injEq] at h3; subst h3
          rw [beq_iff_eq] at heq_ex
          have hr1_ex : r1.exited = true := hex
          have hr2_ex : r2.exited = true := by rw [← heq_ex]; exact hex
          have hgev := ctx_evalGuard_eq C hp hpi
          by_cases hhold : g.holds th.regs = true
          · have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ sh.shared = some (.int 1) := by
              simp [TVal.eval, hgd, hgev, hhold]
            have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ sh.shared = some (.int 0) := by
              simp [TVal.eval, hgd, hgev, hhold]
            have hdead2 := (execPhase1_guard_dead hr2 (Or.inr hgd2)).2
            refine ⟨trivial, th, sh, [s₁], by simp [sexec, hhold], by simp [contFuel, stmtFuel]; omega,
              rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
              Or.inr ⟨tr, r1.divs, r1.shReads, r1.globWrites, hp,
                Phase1Cont.consExit hr1 hgd1 hr1_ex,
                fun _ h => List.mem_append_left _ h,
                fun _ h => List.mem_append_left _ h,
                fun _ h => List.mem_append_left _ h,
                Or.inl ⟨rfl, fun p hp' h1 => by
                  rcases List.mem_append.mp hp' with h1' | h2'
                  · exact h1'
                  · exact absurd h1 (hdead2 p h2')⟩⟩⟩
          · have hholdf : g.holds th.regs = false := Bool.eq_false_iff.mpr hhold
            have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ sh.shared = some (.int 0) := by
              simp [TVal.eval, hgd, hgev, hholdf]
            have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ sh.shared = some (.int 1) := by
              simp [TVal.eval, hgd, hgev, hholdf]
            have hdead1 := (execPhase1_guard_dead hr1 (Or.inr hgd1)).2
            refine ⟨trivial, th, sh, [s₂], by simp [sexec, hholdf], by simp [contFuel, stmtFuel]; omega,
              rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
              Or.inr ⟨tr, r2.divs, r2.shReads, r2.globWrites, hp,
                Phase1Cont.consExit hr2 hgd2 hr2_ex,
                fun _ h => List.mem_append_right _ h,
                fun _ h => List.mem_append_right _ h,
                fun _ h => List.mem_append_right _ h,
                Or.inl ⟨rfl, fun p hp' h1 => by
                  rcases List.mem_append.mp hp' with h1' | h2'
                  · exact absurd h1 (hdead1 p h1')
                  · exact h2'⟩⟩⟩
        · cases h3
    | instr gi =>
      rcases gi with ⟨grd, ins, f3, f4, f5, f6⟩
      cases grd with
      | some _ => simp [execPhase1] at hs
      | none =>
        unfold execPhase1 at hs; dsimp only at hs
        split at hs
        · injection hs with hs; subst hs
          have he : exec (L.cta c.val) i.val .ret th sh = .next { th with status := .exited } sh := rfl
          have heacc := execAccess_empty_wg_tc hp.wg hp.tc he hp.wg
          refine ⟨rfl, { th with status := .exited }, sh, [], by simp [sexec, execG, heacc],
            by simp [contFuel, stmtFuel], rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
            Or.inl ⟨rfl, rfl, by simp⟩⟩
        · split at hs
          · injection hs with hs; subst hs; simp at hex
          · cases hs
        · split at hs
          · injection hs with hs; subst hs; simp at hex
          · cases hs
        · cases hsp : stepPureInstr tr ins with
          | none => rw [hsp] at hs; cases hs
          | some pr => rw [hsp] at hs; simp only [Option.map_some, Option.some.injEq] at hs; subst hs; simp at hex
  | @consCont gd _ tr_next s r rd_tail rr_tail rw_tail k' hs hgd hex hext hcont =>
    cases s with
    | skip =>
      simp only [execPhase1, Option.some.injEq] at hs; subst hs
      refine ⟨trivial, th, sh, k', by simp [sexec], by simp [contFuel, stmtFuel],
        rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
        Or.inr ⟨tr_next, rd_tail, rr_tail, rw_tail, hp.of_extends hext, hcont,
          fun _ h => h, fun _ h => h, fun _ h => h, Or.inl ⟨rfl, fun _ h _ => h⟩⟩⟩
    | doWhile _ _ => simp [execPhase1] at hs
    | seq s₁ s₂ =>
      simp only [execPhase1, Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
      obtain ⟨r1, hr1, h2⟩ := hs
      split at h2
      · cases h2
      · rename_i hne
        have hr1_ex : r1.exited = false := by cases h : r1.exited <;> simp_all
        simp only [Option.bind_eq_some_iff, Option.some.injEq] at h2
        obtain ⟨r2, hr2, rfl⟩ := h2
        have hcont' := Phase1Cont.consCont hr1 hgd hr1_ex (TRegs.extends_refl _)
          (Phase1Cont.consCont hr2 hgd hex hext hcont)
        refine ⟨trivial, th, sh, s₁ :: s₂ :: k', by simp [sexec], by simp [contFuel, stmtFuel]; omega,
          rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
          Or.inr ⟨tr, r1.divs ++ (r2.divs ++ rd_tail), r1.shReads ++ (r2.shReads ++ rr_tail),
            r1.globWrites ++ (r2.globWrites ++ rw_tail), hp, hcont',
            fun _ h => by simpa [List.append_assoc] using h,
            fun _ h => by simpa [List.append_assoc] using h,
            fun _ h => by simpa [List.append_assoc] using h,
            Or.inl ⟨rfl, fun _ h _ => by simpa [List.append_assoc] using h⟩⟩⟩
    | ite g s₁ s₂ =>
      simp only [execPhase1] at hs
      split at hs
      · cases hs
      · rename_i hnotpi
        have hpi : (tr.evalGuard g).isPureInt = true := by
          cases h : (tr.evalGuard g).isPureInt <;> simp_all
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at hs
        obtain ⟨r1, hr1, r2, hr2, h3⟩ := hs
        split at h3
        · rename_i heq_ex
          simp only [Option.some.injEq] at h3; subst h3
          rw [beq_iff_eq] at heq_ex
          have hr1_ex : r1.exited = false := hex
          have hr2_ex : r2.exited = false := by rw [← heq_ex]; exact hex
          have hgev := ctx_evalGuard_eq C hp hpi
          by_cases hhold : g.holds th.regs = true
          · have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ sh.shared = some (.int 1) := by
              simp [TVal.eval, hgd, hgev, hhold]
            have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ sh.shared = some (.int 0) := by
              simp [TVal.eval, hgd, hgev, hhold]
            have hdead2 := (execPhase1_guard_dead hr2 (Or.inr hgd2)).2
            have hext1 : r1.regs.Extends tr_next := TRegs.extends_trans (TRegs.extends_merge_left r1.regs r2.regs) hext
            refine ⟨trivial, th, sh, s₁ :: k', by simp [sexec, hhold], by simp [contFuel, stmtFuel]; omega,
              rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
              Or.inr ⟨tr, r1.divs ++ rd_tail, r1.shReads ++ rr_tail, r1.globWrites ++ rw_tail, hp,
                Phase1Cont.consCont hr1 hgd1 hr1_ex hext1 hcont,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_left _ h1); exact List.mem_append_right _ h2,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_left _ h1); exact List.mem_append_right _ h2,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_left _ h1); exact List.mem_append_right _ h2,
                Or.inl ⟨rfl, fun p hp' h1 => by
                  rcases List.mem_append.mp hp' with h12 | ht
                  · rcases List.mem_append.mp h12 with h1' | h2'
                    · exact List.mem_append_left _ h1'
                    · exact absurd h1 (hdead2 p h2')
                  · exact List.mem_append_right _ ht⟩⟩⟩
          · have hholdf : g.holds th.regs = false := Bool.eq_false_iff.mpr hhold
            have hgd1 : (TVal.pand gd (tr.evalGuard g)).eval L c.val i.val M₀ sh.shared = some (.int 0) := by
              simp [TVal.eval, hgd, hgev, hholdf]
            have hgd2 : (TVal.pand gd (.pnot (tr.evalGuard g))).eval L c.val i.val M₀ sh.shared = some (.int 1) := by
              simp [TVal.eval, hgd, hgev, hholdf]
            have hdead1 := (execPhase1_guard_dead hr1 (Or.inr hgd1)).2
            have hext2 : r2.regs.Extends tr_next := TRegs.extends_trans (TRegs.extends_merge_right r1.regs r2.regs) hext
            refine ⟨trivial, th, sh, s₂ :: k', by simp [sexec, hholdf], by simp [contFuel, stmtFuel]; omega,
              rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
              Or.inr ⟨tr, r2.divs ++ rd_tail, r2.shReads ++ rr_tail, r2.globWrites ++ rw_tail, hp,
                Phase1Cont.consCont hr2 hgd2 hr2_ex hext2 hcont,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_right _ h1); exact List.mem_append_right _ h2,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_right _ h1); exact List.mem_append_right _ h2,
                fun _ h => by rcases List.mem_append.mp h with h1 | h2; exact List.mem_append_left _ (List.mem_append_right _ h1); exact List.mem_append_right _ h2,
                Or.inl ⟨rfl, fun p hp' h1 => by
                  rcases List.mem_append.mp hp' with h12 | ht
                  · rcases List.mem_append.mp h12 with h1' | h2'
                    · exact absurd h1 (hdead1 p h1')
                    · exact List.mem_append_left _ h2'
                  · exact List.mem_append_right _ ht⟩⟩⟩
        · cases h3
    | instr gi =>
      rcases gi with ⟨grd, ins, f3, f4, f5, f6⟩
      cases grd with
      | some _ => simp [execPhase1] at hs
      | none =>
        have hstep_pure : ∀ (tr_p : TRegs) (ds : List TVal),
            stepPureInstr tr ins = some (tr_p, ds) →
            r = ⟨tr_p, ds, [], [], false⟩ →
            ins.collective? = none ∧
            ∃ th' sh' k_next,
              sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, ins, f3, f4, f5, f6⟩ :: k'⟩ sh = some (.next ⟨th', k_next⟩ sh') ∧
              contFuel k_next < contFuel (.instr ⟨none, ins, f3, f4, f5, f6⟩ :: k') ∧
              sh'.shared = sh.shared ∧ sh'.bars = sh.bars ∧ sh'.inflight = sh.inflight ∧
              sh'.mbar = sh.mbar ∧ sh'.clusterWarps = sh.clusterWarps ∧
              MemRead.CellsDisjoint sh'.global ∧ sh'.global.CellsLe8 ∧
              (∀ (g1 : Fin G) (m1 : Fin MN) (k1 : Fin 32) (g2 : Fin G) (m2 : Fin MN) (k2 : Fin 32),
                RangesCellDisjoint sh'.global
                  (outCellAddr outBase MN g1.val m1.val k1.val) 4
                  (sfCellAddr sfBase MN g2.val m2.val k2.val) 4) ∧
              (∀ (g : Fin G) (m : Fin MN) (k' : Fin 32),
                sh'.global.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32 =
                  M₀.load (sfCellAddr sfBase MN g.val m.val k'.val) .w32) ∧
              ((th'.status = .exited ∧ sh'.global = sh.global ∧
                ∀ p ∈ r.globWrites ++ rw_tail, p.1.eval L c.val i.val M₀ sh.shared ≠ some (.int 1)) ∨
               (∃ tr' rd' rr' rw',
                 PureThreadInv L c i M₀ sh.shared tr' th' ∧
                 Phase1Cont L c.val i.val M₀ sh.shared tr' rd' rr' rw' k_next ∧
                 (∀ d ∈ rd', d ∈ r.divs ++ rd_tail) ∧ (∀ p ∈ rr', p ∈ r.shReads ++ rr_tail) ∧
                 (∀ p ∈ rw', p ∈ r.globWrites ++ rw_tail) ∧
                 ((sh'.global = sh.global ∧
                   ∀ p ∈ r.globWrites ++ rw_tail, p.1.eval L c.val i.val M₀ sh.shared = some (.int 1) → p ∈ rw') ∨
                  (∃ (s : Fin 4) (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32)
                     (p0 : TVal × TVal × TVal),
                    r.globWrites ++ rw_tail = p0 :: rw' ∧
                    p0.2.1.eval L c.val i.val M₀ sh.shared = (tvOutAddr s.val).eval L c.val i.val M₀ sh.shared ∧
                    outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact sh'.global ∧
                    (∀ (g' : Fin G) (m' : Fin MN) (k' : Fin 32) (v' : Val 𝕜),
                      let mStart := (L.nctaid.pos c.val).x * 64
                      let mTile := min (MN - mStart) 64
                      let idx := i.val + 512 * s.val
                      (g'.val ≠ (L.nctaid.pos c.val).y ∨ m'.val ≠ mStart + idx % mTile ∨ k'.val ≠ idx / mTile) →
                      sh.global.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩ →
                      sh'.global.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩))))) := by
          intro tr_p ds hsp hr_eq
          subst hr_eq
          obtain ⟨hcoll, th', heacc, hp', _⟩ :=
            exec_stepPureInstr C (sh := sh) hsp hp (fun d hd => hdivs d (List.mem_append_left _ hd))
          have hnot_bra : ∀ lbl, ins ≠ .bra lbl := by rintro lbl rfl; simp [stepPureInstr] at hsp
          have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, ins, f3, f4, f5, f6⟩ :: k'⟩ sh =
              some (.next ⟨th', k'⟩ sh) := by
            cases ins with
            | bra _ => exact absurd rfl (hnot_bra _)
            | _ => simp [sexec, execG, heacc]
          refine ⟨hcoll, th', sh, k', hsexec, by simp [contFuel, stmtFuel],
            rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
            Or.inr ⟨tr_next, rd_tail, rr_tail, rw_tail, hp'.of_extends hext, hcont,
              fun _ h => List.mem_append_right _ h, fun _ h => h, fun _ h => h,
              Or.inl ⟨rfl, fun _ h _ => h⟩⟩⟩
        unfold execPhase1 at hs; dsimp only at hs
        split at hs
        · injection hs with hs; subst hs; simp at hex
        · rename_i t d a
          split at hs
          · rename_i hcond
            simp only [Bool.and_eq_true, beq_iff_eq] at hcond
            injection hs with hs; subst hs
            obtain ⟨htw, hpi_a⟩ := hcond
            obtain ⟨s, hgd_eq, haddr_eq⟩ := hreads (gd, tr.evalAddr a) (by simp)
            have hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 := by
              rw [hgd, eval_tvStageGuard C sh.shared c i s] at hgd_eq
              by_contra hnot; simp [hnot] at hgd_eq
            set mStart := (L.nctaid.pos c.val).x * 64
            set mTile := min (MN - mStart) 64
            set idx := i.val + 512 * s.val
            have hmt_pos : 0 < mTile := by simp only [mTile]; omega
            have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
            have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
            have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
            have hm_full : mStart + idx % mTile < MN := by
              have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
            have hsh_eval : (tr.evalAddr a).eval L c.val i.val M₀ sh.shared =
                some (.int ((shCellAddr (idx % mTile) (idx / mTile) : ℕ) : ℤ)) := by
              rw [haddr_eq, eval_tvShRd C sh.shared c i s hact]; rfl
            set q := shCellAddr (idx % mTile) (idx / mTile)
            have haddr_th : th.addrIn? .shared a = some q := by
              have h := evalAddr_eq hp.regMatch hsb (Nat.cast_nonneg _)
                (by unfold q shCellAddr; simp only [Width.bits]; omega) hsh_eval
              simpa [Thread.addrIn?] using h
            have hal4 : q % 4 = 0 := by simp [q, shCellAddr]
            have hpl : (L.cta c.val).placeOf i.val .shared q 4 = some q :=
              Launch.placeOf_of_single (by simp [Launch.cta, C.cluster, Dim3.size]) _ _ _ _
            have hmbar_q : (sh.mbarAt q).isSome = false := by simp [CTAShared.mbarAt, hmbar]
            have hsh_rd : sh.shared.rd q =
                some ⟨.w32, .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)⟩ :=
              hsh_ready (idx % mTile) hm_lt (idx / mTile) hk_lt
            have hsh_load : sh.shared.load q .w32 =
                some (.num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)) :=
              mem_load_of_rd_w32 hsh_rd
            let vf : Val 𝕜 := .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)
            have he : exec (L.cta c.val) i.val (.ld .shared t .w32 d a) th sh =
                .next (th.set d vf).next sh := by
              simp only [exec, htw, Width.bytes, haddr_th, hpl, withSome, hal4, ne_eq,
                not_true_eq_false, ↓reduceIte, reduceCtorEq, false_and, hmbar_q, and_false,
                Launch.spaceAt, Launch.read, hsh_load, ITy.widen, vf]
            have heacc := execAccess_empty_wg_tc hp.wg hp.tc he hp.wg
            have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, .ld .shared t .w32 d a, f3, f4, f5, f6⟩ :: k'⟩ sh =
                some (.next ⟨(th.set d vf).next, k'⟩ sh) := by
              simp [sexec, execG, heacc]
            have htv_sh : (TVal.shLoad (tr.evalAddr a)).eval L c.val i.val M₀ sh.shared = some vf := by
              simp only [TVal.eval, hsh_eval]; simpa [q] using hsh_load
            have haddr_wf : (tr.evalAddr a).EnvOk ∧ (tr.evalAddr a).DivOk L c.val i.val M₀ sh.shared := by
              cases a with
              | reg r off =>
                simp only [TRegs.evalAddr] at hpi_a ⊢
                split at hpi_a <;> split
                · have hne : tr.get B32 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  exact hp.wf B32 r.idx hne
                · contradiction
                · contradiction
                · simp only [TVal.isPureInt, Bool.and_eq_true] at hpi_a
                  have hne : tr.get B32 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  obtain ⟨he', hd'⟩ := hp.wf B32 r.idx hne
                  exact ⟨⟨he', trivial⟩, ⟨hd', trivial, ⟨(fun h => by cases h), by decide⟩⟩⟩
              | wide r off =>
                simp only [TRegs.evalAddr] at hpi_a ⊢
                split at hpi_a <;> split
                · simp only [TVal.isPureInt] at hpi_a
                  have hne : tr.get B64 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  exact hp.wf B64 r.idx hne
                · contradiction
                · contradiction
                · simp only [TVal.isPureInt, Bool.and_eq_true] at hpi_a
                  have hne : tr.get B64 r.idx ≠ .unk := fun h => by simp [h, TVal.isPureInt] at hpi_a
                  obtain ⟨he', hd'⟩ := hp.wf B64 r.idx hne
                  exact ⟨⟨he', trivial⟩, ⟨hd', trivial, ⟨(fun h => by cases h), by decide⟩⟩⟩
              | imm _ | shared _ => exact ⟨trivial, trivial⟩
            have hp' : PureThreadInv L c i M₀ sh.shared (tr.set B32 d.idx (.shLoad (tr.evalAddr a))) (th.set d vf).next :=
              ⟨hp.running, hp.shBase, hp.wg, hp.tc,
               by simpa [Thread.set, Thread.next] using TRegs.matches_set_bits hp.regMatch htv_sh,
               TRegs.wf_set hp.wf haddr_wf.1 haddr_wf.2,
               TRegs.inRange_set_bits hp.inRange (fun z hz => by rw [htv_sh] at hz; simp only [vf] at hz; cases hz)⟩
            refine ⟨rfl, (th.set d vf).next, sh, k', hsexec, by simp [contFuel, stmtFuel],
              rfl, rfl, rfl, rfl, rfl, hgl_disj, hgl_le8, hgl_sf_disj, hgl_sf,
              Or.inr ⟨tr_next, rd_tail, rr_tail, rw_tail, hp'.of_extends hext, hcont,
                fun _ h => h, fun _ h => List.mem_cons_of_mem _ h, fun _ h => h,
                Or.inl ⟨rfl, fun _ h _ => h⟩⟩⟩
          · cases hs
        · rename_i t a v
          split at hs
          · rename_i hcond
            simp only [Bool.and_eq_true, beq_iff_eq] at hcond
            injection hs with hs; subst hs
            obtain ⟨htw, hpi_a⟩ := hcond
            obtain ⟨s, hgd_eq, haddr_eq, hval_eq⟩ := hwrites (gd, tr.evalAddr a, tr.evalOpnd v) (by simp)
            have hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32 := by
              rw [hgd, eval_tvStageGuard C sh.shared c i s] at hgd_eq
              by_contra hnot; simp [hnot] at hgd_eq
            set mStart := (L.nctaid.pos c.val).x * 64
            set mTile := min (MN - mStart) 64
            set idx := i.val + 512 * s.val
            have hmt_pos : 0 < mTile := by simp only [mTile]; omega
            have hmt_le : mTile ≤ 64 := Nat.min_le_right _ _
            have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
            have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
            have hm_full : mStart + idx % mTile < MN := by
              have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
            have hob := C.out_bound ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩
            dsimp only at hob
            have ho0 := C.out0; have hoal := C.out_align
            have hout_eval : (tr.evalAddr a).eval L c.val i.val M₀ sh.shared =
                some (.int (outBase + ((((L.nctaid.pos c.val).y * 32 + idx / mTile) * ((MN + 3) / 4 * 4) +
                  (mStart + idx % mTile) : ℕ) : ℤ) * 4)) := by
              rw [haddr_eq]; exact eval_tvOutAddr C sh.shared c i s hact
            set q := outCellAddr outBase MN (L.nctaid.pos c.val).y (mStart + idx % mTile) (idx / mTile)
            have haddr_th : th.addrIn? .global a = some q := by
              have h := evalAddr_eq hp.regMatch hsb (by omega) (by simp only [Width.bits]; omega) hout_eval
              simpa [Thread.addrIn?, q, outCellAddr] using h
            have hal4 : q % 4 = 0 :=
              toNat_mod_4 C.out0 C.out_align
            have hpl : (L.cta c.val).placeOf i.val .global q 4 = some q :=
              Launch.placeOf_ne_shared (by decide) _ _
            have hsh_rd : sh.shared.rd (shCellAddr (idx % mTile) (idx / mTile)) =
                some ⟨.w32, .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)⟩ :=
              hsh_ready (idx % mTile) hm_lt (idx / mTile) hk_lt
            have hval_eval : (tr.evalOpnd v).eval L c.val i.val M₀ sh.shared =
                some (.num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)) := by
              rw [hval_eq]
              simp only [TVal.eval, eval_tvShRd C sh.shared c i s hact]
              have hsh_rd' : sh.shared.rd (((idx % mTile) * 33 + idx / mTile) * 4) =
                  some ⟨.w32, .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)⟩ := hsh_rd
              exact mem_load_of_rd_w32 hsh_rd'
            let vf : Val 𝕜 := .num .fp32 (sf ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ : ExtReal 𝕜)
            have hv_th : th.eval v = vf := evalOpnd_bits_eq hp.regMatch hsb hval_eval
            let sh' : CTAShared 𝕜 := { sh with global := sh.global.store q .w32 vf }
            have hchop_v : Val.chop .w32 .w32 vf = some vf := by simp [Val.chop, Width.halves, Width.bits]
            have he : exec (L.cta c.val) i.val (.st .global t .w32 a v) th sh =
                .next th.next sh' := by
              simp only [exec, htw, Width.bytes, haddr_th, hpl, withSome, hal4, ne_eq,
                not_true_eq_false, ↓reduceIte, reduceCtorEq, false_and, hv_th, hchop_v,
                Launch.spaceAt, CTAShared.write, sh']
            have heacc := execAccess_empty_wg_tc hp.wg hp.tc he hp.wg
            have hsexec : sexec (L.cta c.val) i.val ⟨th, .instr ⟨none, .st .global t .w32 a v, f3, f4, f5, f6⟩ :: k'⟩ sh =
                some (.next ⟨th.next, k'⟩ sh') := by
              simp [sexec, execG, heacc]
            refine ⟨rfl, th.next, sh', k', hsexec, by simp [contFuel, stmtFuel],
              rfl, rfl, rfl, rfl, rfl,
              Mem.store_cellsDisjoint hgl_disj hgl_le8 q .w32 vf,
              Mem.store_cellsLe8 hgl_le8 q (by decide) vf,
              fun g1 m1 k1 g2 m2 k2 =>
                Mem.store_rangesCellDisjoint hgl_le8 hal4
                  (hgl_sf_disj ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ g2 m2 k2)
                  (hgl_sf_disj g1 m1 k1 g2 m2 k2),
              fun g m k'' => by
                change (sh.global.store q .w32 vf).load _ .w32 = _
                rw [Mem.load_store_disjoint hgl_disj hgl_le8 hal4
                  (hgl_sf_disj ⟨_, hgy⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ g m k'')]
                exact hgl_sf g m k'',
              Or.inr ⟨tr_next, rd_tail, rr_tail, rw_tail, hp.next.of_extends hext, hcont,
                fun _ h => h, fun _ h => h, fun _ h => List.mem_cons_of_mem _ h,
                Or.inr ⟨s, hact, (gd, tr.evalAddr a, tr.evalOpnd v), rfl, haddr_eq, ?_, ?_⟩⟩⟩
            · dsimp only [outWrittenStage, sh', q, vf]
              exact Mem.rd_store_self _ _ _ _
            · dsimp only; intro g' m' k'' v' hne hcell
              have hdisj := outCellAddr_disjoint ho0 hm_full m'.isLt hk_lt k''.isLt
                (by rcases hne with h1 | h2 | h3
                    · exact Or.inl (Ne.symm h1)
                    · exact Or.inr (Or.inl (Ne.symm h2))
                    · exact Or.inr (Or.inr (Ne.symm h3)))
              exact Mem.rd_store_disjoint_cell hgl_disj hgl_le8 hal4 hcell hdisj
          · cases hs
        · cases hsp : stepPureInstr tr ins with
          | none => rw [hsp] at hs; cases hs
          | some pr =>
            rcases pr with ⟨tr_p, ds⟩
            rw [hsp] at hs; simp only [Option.map_some, Option.some.injEq] at hs
            exact hstep_pure tr_p ds hsp hs.symm

end ExecLemmas

/-! ## 5. Multi-CTA `bar.sync 0` Operational Termination & Arbitrary-Interleaving Soundness -/

section MultiCTA

private theorem upd_eq {α : Type} [DecidableEq α] {β : Type} (f : α → β) (k : α) (v : β) :
    upd f k v k = v := by simp [upd]

private theorem upd_ne {α : Type} [DecidableEq α] {β : Type} (f : α → β) (k : α) (v : β) {k' : α}
    (h : k' ≠ k) : upd f k v k' = f k' := by simp [upd, h]

private theorem laneState_not_absent {s : SCTAConfig 𝕜 512} {t : Nat} (ht : t < 512) :
    ¬ (s.laneState t matches .absent) := by
  unfold SCTAConfig.laneState
  simp only [ht, ↓reduceDIte]
  by_cases h1 : (s.threads ⟨t, ht⟩).th.status = .exited ∨ (s.threads ⟨t, ht⟩).cont.isEmpty = true
  · simp only [h1, ↓reduceIte]; intro hc; cases hc
  · simp only [h1, ↓reduceIte]
    cases (s.threads ⟨t, ht⟩).cont with
    | nil => simp
    | cons st _ =>
      cases st with
      | instr g =>
        by_cases h2 : (s.threads ⟨t, ht⟩).th.status = .running ∧ g.instr.collective?.isSome = true ∧
            g.guard.all (·.holds (s.threads ⟨t, ht⟩).th.regs) = true
        · simp [h2]
        · simp [h2]
      | _ => simp

private theorem laneState_not_exited {s : SCTAConfig 𝕜 512} {t : Nat} (ht : t < 512)
    (h : ¬ ((s.threads ⟨t, ht⟩).th.status = .exited ∨ (s.threads ⟨t, ht⟩).cont.isEmpty = true)) :
    ¬ (s.laneState t matches .exited) := by
  unfold SCTAConfig.laneState
  simp only [ht, ↓reduceDIte]
  by_cases h1 : (s.threads ⟨t, ht⟩).th.status = .exited ∨ (s.threads ⟨t, ht⟩).cont.isEmpty = true
  · exact absurd h1 h
  · simp only [h1, ↓reduceIte]
    cases (s.threads ⟨t, ht⟩).cont with
    | nil => simp
    | cons st _ =>
      cases st with
      | instr g =>
        by_cases h2 : (s.threads ⟨t, ht⟩).th.status = .running ∧ g.instr.collective?.isSome = true ∧
            g.guard.all (·.holds (s.threads ⟨t, ht⟩).th.regs) = true
        · simp [h2]
        · simp [h2]
      | _ => simp

private theorem group_bar_eq {ls : Nat → LaneState 𝕜} {t₀ : Nat} {w₀ : Waiting 𝕜}
    {ws : List (Nat × Waiting 𝕜)}
    (hls : ls t₀ = .waiting w₀) (hbar : w₀.instr = .bar true (.imm 0) none)
    (hgrp : group ls t₀ = .ok (some ws)) :
    ((((List.range 32).map (t₀ / 32 * 32 + ·)).filter (fun t => !(ls t matches .absent))).filter
      (fun t => !(ls t matches .exited))).mapM (fun t => match ls t with
        | .waiting w => if w.inst = w₀.inst then some (t, w) else none
        | _ => none) = some ws := by
  have hcoll0 : w₀.instr.collective? = some true := by rw [hbar]; rfl
  unfold group at hgrp
  rw [hls] at hgrp; dsimp only at hgrp; rw [hcoll0] at hgrp
  simp only [bind, Except.bind, pure, Except.pure, ↓reduceIte] at hgrp
  rw [hbar] at hgrp; dsimp only at hgrp
  simp only [↓reduceIte] at hgrp
  split_ifs at hgrp with hdiv
  exact Except.ok.inj hgrp

private theorem group_bar_mk {ls : Nat → LaneState 𝕜} {t₀ : Nat} {w₀ : Waiting 𝕜}
    {ws : List (Nat × Waiting 𝕜)}
    (hls : ls t₀ = .waiting w₀) (hbar : w₀.instr = .bar true (.imm 0) none)
    (hno_abs : ∀ t ∈ (List.range 32).map (t₀ / 32 * 32 + ·), ¬ (ls t matches .absent))
    (hno_ex : ∀ t ∈ (List.range 32).map (t₀ / 32 * 32 + ·), ¬ (ls t matches .exited))
    (hno_div : (((List.range 32).map (t₀ / 32 * 32 + ·)).any fun t => match ls t with
        | .waiting w => decide (w.inst ≠ w₀.inst ∧ w.instr.collective? = some true)
        | _ => false) = false)
    (hmap : ((List.range 32).map (t₀ / 32 * 32 + ·)).mapM (fun t => match ls t with
        | .waiting w => if w.inst = w₀.inst then some (t, w) else none
        | _ => none) = some ws) :
    group ls t₀ = .ok (some ws) := by
  have hcoll0 : w₀.instr.collective? = some true := by rw [hbar]; rfl
  unfold group
  rw [hls]; dsimp only; rw [hcoll0]
  simp only [bind, Except.bind, pure, Except.pure, ↓reduceIte]
  rw [hbar]; dsimp only; simp only [↓reduceIte]
  rw [List.filter_eq_self.mpr (fun t ht => by
    have h := hno_ex t (List.mem_filter.mp ht).1
    cases hlt : ls t <;> simp [hlt] at h ⊢)]
  rw [List.filter_eq_self.mpr (fun t ht => by
    have h := hno_abs t ht
    cases hlt : ls t <;> simp [hlt] at h ⊢)]
  split_ifs with hdiv
  · exfalso
    rw [List.any_eq_true] at hdiv
    rw [List.any_eq_false] at hno_div
    obtain ⟨t, ht, hbad⟩ := hdiv
    have hok := hno_div t ht
    cases hlt : ls t <;> simp [hlt] at hbad hok
    exact hok hbad.1 hbad.2
  · exact congrArg Except.ok hmap

private theorem mapM_except_ok {α β ε : Type} (f : α → Except ε β) (g : α → β) :
    ∀ (l : List α), (∀ x ∈ l, f x = .ok (g x)) → l.mapM f = .ok (l.map g)
  | [], _ => rfl
  | x :: xs, h => by
    simp only [List.mapM_cons, List.map_cons, h x List.mem_cons_self,
      mapM_except_ok f g xs (fun y hy => h y (List.mem_cons_of_mem _ hy)),
      bind, Except.bind, pure, Except.pure]

private theorem execWarp_bar0 {L_cta : Launch 𝕜} {sh : CTAShared 𝕜}
    {t₀ : Nat} {w₀ : Waiting 𝕜} {tail : List (Nat × Waiting 𝕜)}
    (hrank : L_cta.rankOf t₀ = 0)
    (hcnt : (sh.bars (0, ⟨0, by decide⟩)).count = none)
    (hall_bar : ∀ x ∈ ((t₀, w₀) :: tail), x.2.instr = .bar true (.imm 0) none)
    (hall_wg : ∀ x ∈ ((t₀, w₀) :: tail), x.2.th.wg = {})
    (hall_tc : ∀ x ∈ ((t₀, w₀) :: tail), x.2.th.tc = {}) :
    execWarp L_cta ((t₀, w₀) :: tail) sh =
      .ok ((((t₀, w₀) :: tail).map fun (t, w) => (t, { w.th with status := .atBar ⟨0, by decide⟩ })),
           { sh with
               bars := upd sh.bars (0, ⟨0, by decide⟩)
                 ({ warps := (sh.bars (0, ⟨0, by decide⟩)).warps ++ [t₀ / 32], count := none } : BarRound) }) := by
  set ws := (t₀, w₀) :: tail
  have hw0_bar : w₀.instr = .bar true (.imm 0) none := hall_bar (t₀, w₀) List.mem_cons_self
  have hno_clash : (ws.any fun (_, w) => w.th.wg.clash w.instr) = false := by
    rw [List.any_eq_false]; intro x hx; simp [hall_wg x hx, wg_empty_clash]
  have hno_haz : (ws.any fun (_, w) => w.th.tc.hazard w.instr) = false := by
    rw [List.any_eq_false]; intro x hx; simp [hall_tc x hx, tc_empty_hazard]
  have hops : ws.mapM (fun (_, w) => (do
      let .bar _ a b := w.instr | throw "mixed warp collective"
      let some x := w.th.int? a | throw "integer operand holds a non-integer value"
      let y ← b.mapM fun b => do
        let some y := w.th.int? b | throw "integer operand holds a non-integer value"
        pure y.toNat
      pure (x.toNat, y) : Except String (Nat × Option Nat))) = .ok (ws.map fun _ => ((0 : Nat), (none : Option Nat))) := by
    apply mapM_except_ok; intro x hx
    simp [hall_bar x hx, Thread.int?, Thread.eval, Val.bits?, bind, Except.bind, pure, Except.pure]
  have hhead_ops : (ws.map fun _ => ((0 : Nat), (none : Option Nat))).headD (0, none) = (0, none) := rfl
  have hany_ops : ((ws.map fun _ => ((0 : Nat), (none : Option Nat))).any (· != (0, none))) = false := by
    rw [List.any_eq_false]; intro p hp; rcases List.mem_map.mp hp with ⟨_, _, rfl⟩; decide
  have hbarId : w₀.barId? = some ⟨0, by decide⟩ := by
    simp [Waiting.barId?, hw0_bar, Thread.int?, Thread.eval, Val.bits?]
  have hpc : performCollective L_cta ws sh =
      .ok ((ws.map fun (t, w) => (t, { w.th with status := .atBar ⟨0, by decide⟩ })),
           { sh with
               bars := upd sh.bars (0, ⟨0, by decide⟩)
                 ({ warps := (sh.bars (0, ⟨0, by decide⟩)).warps ++ [t₀ / 32], count := none } : BarRound) }) := by
    unfold performCollective
    have hwh : ws.head? = some (t₀, w₀) := rfl
    rw [hwh]; dsimp only
    rw [hw0_bar]; dsimp only
    change (do let ops ← ws.mapM (fun ((_, w) : Nat × Waiting 𝕜) => (do
      let .bar _ a b := w.instr | throw "mixed warp collective"
      let some x := w.th.int? a | throw "integer operand holds a non-integer value"
      let y ← b.mapM fun b => do
        let some y := w.th.int? b | throw "integer operand holds a non-integer value"
        pure y.toNat
      pure (x.toNat, y) : Except String (Nat × Option Nat))); _) = _
    rw [hops]
    simp only [bind, Except.bind, pure, Except.pure, hhead_ops, hany_ops, hbarId, hrank, hcnt,
      Option.any_none, bne_self_eq_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
  unfold execWarp
  have hwh : ws.head? = some (t₀, w₀) := rfl
  rw [hwh]; dsimp only
  rw [hw0_bar]; dsimp only
  simp only [hno_clash, hno_haz, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, pure, Except.pure,
    hpc, Except.ok.injEq, Prod.mk.injEq, and_true, List.map_map]
  apply List.map_congr_left
  intro x hx
  simp [Function.comp, hall_wg x hx, wg_empty_note]

/-- Unpacked structure of a checked `transpose_fp32` kernel body. -/
private structure CheckedTranspose (body : Stmt) where
  s0    : Stmt
  giBar : GInstr
  s1    : Stmt
  r0    : Phase0Res
  r1    : Phase1Res
  hsb   : splitBar body = some (s0, giBar, s1)
  hbarG : giBar.guard = none
  hbarI : giBar.instr = .bar true (.imm 0) none
  hp0   : execPhase0 (.const 1) [] s0 = some r0
  hp1   : execPhase1 (.const 1) r0.regs s1 = some r1
  hex   : r1.exited = true
  hdivs : ∀ d ∈ r1.divs, d.eqComm (.cvtU .w16 .w32 tvMTile) = true
  hr0   : ∀ p ∈ r0.globVecReads, p.1.eqComm tvGuard0 = true ∧ p.2.eqComm tvSfAddr = true
  hw0   : ∀ p ∈ r0.shWrites, p.1.eqComm tvGuard0 = true ∧
            ∃ j : Fin 4, p.2.1.eqComm (tvSmemAddrLane j.val) = true ∧
              p.2.2.eqComm (.globLoad (tvSfAddrLane j.val)) = true
  hw0_ex : ∀ j : Fin 4, ∃ p ∈ r0.shWrites,
            p.1.eqComm tvGuard0 = true ∧ p.2.1.eqComm (tvSmemAddrLane j.val) = true
  hr1   : ∀ p ∈ r1.shReads, ∃ s : Fin 4,
            p.1.eqComm (tvStageGuard s.val) = true ∧ p.2.eqComm (tvShRd s.val) = true
  hw1   : ∀ p ∈ r1.globWrites, ∃ s : Fin 4,
            p.1.eqComm (tvStageGuard s.val) = true ∧
            p.2.1.eqComm (tvOutAddr s.val) = true ∧
            p.2.2.eqComm (.shLoad (tvShRd s.val)) = true
  hw1_ex : ∀ s : Fin 4, ∃ p ∈ r1.globWrites,
            p.1.eqComm (tvStageGuard s.val) = true ∧ p.2.1.eqComm (tvOutAddr s.val) = true

private theorem checkTransposeFp32_unpack {body : Stmt} (h : checkTransposeFp32 body = true) :
    Nonempty (CheckedTranspose body) := by
  unfold checkTransposeFp32 at h
  cases hsb : splitBar body with
  | none => rw [hsb] at h; cases h
  | some v =>
    rcases v with ⟨s0, giBar, s1⟩; rw [hsb] at h; dsimp only at h
    cases hp0 : execPhase0 (.const 1) [] s0 with
    | none => rw [hp0] at h; cases h
    | some r0 =>
      rw [hp0] at h; dsimp only at h
      cases hp1 : execPhase1 (.const 1) r0.regs s1 with
      | none => rw [hp1] at h; cases h
      | some r1 =>
        rw [hp1] at h; dsimp only at h
        simp only [Bool.and_eq_true, List.all_eq_true] at h
        obtain ⟨⟨⟨⟨⟨hex, hdivs⟩, hgr⟩, hsw⟩, hsr⟩, hgw⟩ := h
        obtain ⟨hbarG, hbarI⟩ := splitBar_is_bar0 hsb
        have hr0 : ∀ p ∈ r0.globVecReads, p.1.eqComm tvGuard0 = true ∧ p.2.eqComm tvSfAddr = true := by
          cases hlist : r0.globVecReads with
          | nil => rw [hlist] at hgr; cases hgr
          | cons a tl =>
            cases tl with
            | cons _ _ => rw [hlist] at hgr; cases hgr
            | nil =>
              rw [hlist] at hgr; simp only [Bool.and_eq_true] at hgr
              intro p hp; simp only [List.mem_singleton] at hp; subst hp; exact hgr
        have hw0_pair : (∀ p ∈ r0.shWrites, p.1.eqComm tvGuard0 = true ∧
              ∃ j : Fin 4, p.2.1.eqComm (tvSmemAddrLane j.val) = true ∧
                p.2.2.eqComm (.globLoad (tvSfAddrLane j.val)) = true) ∧
            (∀ j : Fin 4, ∃ p ∈ r0.shWrites,
              p.1.eqComm tvGuard0 = true ∧ p.2.1.eqComm (tvSmemAddrLane j.val) = true) := by
          cases hlist : r0.shWrites with
          | nil => rw [hlist] at hsw; cases hsw
          | cons p0 tl0 =>
            cases tl0 with
            | nil => rw [hlist] at hsw; cases hsw
            | cons p1 tl1 =>
              cases tl1 with
              | nil => rw [hlist] at hsw; cases hsw
              | cons p2 tl2 =>
                cases tl2 with
                | nil => rw [hlist] at hsw; cases hsw
                | cons p3 tl3 =>
                  cases tl3 with
                  | cons _ _ => rw [hlist] at hsw; cases hsw
                  | nil =>
                    rw [hlist] at hsw
                    rcases p0 with ⟨g0, a0, v0⟩; rcases p1 with ⟨g1, a1, v1⟩
                    rcases p2 with ⟨g2, a2, v2⟩; rcases p3 with ⟨g3, a3, v3⟩
                    simp only [Bool.and_eq_true] at hsw
                    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hg0, ha0⟩, hv0⟩, hg1⟩, ha1⟩, hv1⟩, hg2⟩, ha2⟩, hv2⟩, hg3⟩, ha3⟩, hv3⟩ := hsw
                    refine ⟨fun p hp => ?_, fun j => ?_⟩
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
                      rcases hp with rfl | rfl | rfl | rfl
                      · exact ⟨hg0, ⟨0, by decide⟩, ha0, hv0⟩
                      · exact ⟨hg1, ⟨1, by decide⟩, ha1, hv1⟩
                      · exact ⟨hg2, ⟨2, by decide⟩, ha2, hv2⟩
                      · exact ⟨hg3, ⟨3, by decide⟩, ha3, hv3⟩
                    · rcases j with ⟨jv, hjv⟩
                      rcases (by omega : jv = 0 ∨ jv = 1 ∨ jv = 2 ∨ jv = 3) with rfl | rfl | rfl | rfl
                      · exact ⟨(g0, a0, v0), by simp, hg0, ha0⟩
                      · exact ⟨(g1, a1, v1), by simp, hg1, ha1⟩
                      · exact ⟨(g2, a2, v2), by simp, hg2, ha2⟩
                      · exact ⟨(g3, a3, v3), by simp, hg3, ha3⟩
        have hr1 : ∀ p ∈ r1.shReads, ∃ s : Fin 4,
            p.1.eqComm (tvStageGuard s.val) = true ∧ p.2.eqComm (tvShRd s.val) = true := by
          cases hlist : r1.shReads with
          | nil => rw [hlist] at hsr; cases hsr
          | cons p0 tl0 =>
            cases tl0 with
            | nil => rw [hlist] at hsr; cases hsr
            | cons p1 tl1 =>
              cases tl1 with
              | nil => rw [hlist] at hsr; cases hsr
              | cons p2 tl2 =>
                cases tl2 with
                | nil => rw [hlist] at hsr; cases hsr
                | cons p3 tl3 =>
                  cases tl3 with
                  | cons _ _ => rw [hlist] at hsr; cases hsr
                  | nil =>
                    rw [hlist] at hsr
                    rcases p0 with ⟨g0, a0⟩; rcases p1 with ⟨g1, a1⟩
                    rcases p2 with ⟨g2, a2⟩; rcases p3 with ⟨g3, a3⟩
                    simp only [Bool.and_eq_true] at hsr
                    obtain ⟨⟨⟨⟨⟨⟨⟨hg0, ha0⟩, hg1⟩, ha1⟩, hg2⟩, ha2⟩, hg3⟩, ha3⟩ := hsr
                    intro p hp
                    simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
                    rcases hp with rfl | rfl | rfl | rfl
                    · exact ⟨⟨0, by decide⟩, hg0, ha0⟩
                    · exact ⟨⟨1, by decide⟩, hg1, ha1⟩
                    · exact ⟨⟨2, by decide⟩, hg2, ha2⟩
                    · exact ⟨⟨3, by decide⟩, hg3, ha3⟩
        have hw1_pair : (∀ p ∈ r1.globWrites, ∃ s : Fin 4,
              p.1.eqComm (tvStageGuard s.val) = true ∧
              p.2.1.eqComm (tvOutAddr s.val) = true ∧
              p.2.2.eqComm (.shLoad (tvShRd s.val)) = true) ∧
            (∀ s : Fin 4, ∃ p ∈ r1.globWrites,
              p.1.eqComm (tvStageGuard s.val) = true ∧ p.2.1.eqComm (tvOutAddr s.val) = true) := by
          cases hlist : r1.globWrites with
          | nil => rw [hlist] at hgw; cases hgw
          | cons p0 tl0 =>
            cases tl0 with
            | nil => rw [hlist] at hgw; cases hgw
            | cons p1 tl1 =>
              cases tl1 with
              | nil => rw [hlist] at hgw; cases hgw
              | cons p2 tl2 =>
                cases tl2 with
                | nil => rw [hlist] at hgw; cases hgw
                | cons p3 tl3 =>
                  cases tl3 with
                  | cons _ _ => rw [hlist] at hgw; cases hgw
                  | nil =>
                    rw [hlist] at hgw
                    rcases p0 with ⟨g0, a0, v0⟩; rcases p1 with ⟨g1, a1, v1⟩
                    rcases p2 with ⟨g2, a2, v2⟩; rcases p3 with ⟨g3, a3, v3⟩
                    simp only [Bool.and_eq_true] at hgw
                    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hg0, ha0⟩, hv0⟩, hg1⟩, ha1⟩, hv1⟩, hg2⟩, ha2⟩, hv2⟩, hg3⟩, ha3⟩, hv3⟩ := hgw
                    refine ⟨fun p hp => ?_, fun s => ?_⟩
                    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
                      rcases hp with rfl | rfl | rfl | rfl
                      · exact ⟨⟨0, by decide⟩, hg0, ha0, hv0⟩
                      · exact ⟨⟨1, by decide⟩, hg1, ha1, hv1⟩
                      · exact ⟨⟨2, by decide⟩, hg2, ha2, hv2⟩
                      · exact ⟨⟨3, by decide⟩, hg3, ha3, hv3⟩
                    · rcases s with ⟨sv, hsv⟩
                      rcases (by omega : sv = 0 ∨ sv = 1 ∨ sv = 2 ∨ sv = 3) with rfl | rfl | rfl | rfl
                      · exact ⟨(g0, a0, v0), by simp, hg0, ha0⟩
                      · exact ⟨(g1, a1, v1), by simp, hg1, ha1⟩
                      · exact ⟨(g2, a2, v2), by simp, hg2, ha2⟩
                      · exact ⟨(g3, a3, v3), by simp, hg3, ha3⟩
        exact ⟨⟨s0, giBar, s1, r0, r1, hsb, hbarG, hbarI, hp0, hp1, hex, hdivs, hr0,
          hw0_pair.1, hw0_pair.2, hr1, hw1_pair.1, hw1_pair.2⟩⟩

/-- Every `PreBarCont` and `Phase1Cont` continuation is non-empty. -/
private theorem preBarCont_ne_nil {L : Launch 𝕜} {M₀ : Mem 𝕜} {cid tid : Nat} {giBar : GInstr} {rd1 : List TVal}
    {rr1 : List (TVal × TVal)} {rw1 : List (TVal × TVal × TVal)} {tr : TRegs}
    {rr : List (TVal × TVal)} {rw : List (TVal × TVal × TVal)} {k : List Stmt}
    (h : PreBarCont L cid tid M₀ giBar rd1 rr1 rw1 tr rr rw k) : k ≠ [] := by
  cases h <;> simp

private theorem phase1Cont_ne_nil {L : Launch 𝕜} {M₀ : Mem 𝕜} {cid tid : Nat} {M_sh : Mem 𝕜} {tr : TRegs}
    {rd : List TVal} {rr : List (TVal × TVal)} {rw : List (TVal × TVal × TVal)} {k : List Stmt}
    (h : Phase1Cont L cid tid M₀ M_sh tr rd rr rw k) : k ≠ [] := by
  cases h <;> simp

/-- Key `List.lookup` helper on `(List.range 32).map (fun l => (base + l, f l))`. -/
private theorem lookup_map_range {α : Type} (base n : Nat) (f : Nat → α) (x : Nat) :
    ((List.range n).map fun l => (base + l, f l)).lookup x =
      if base ≤ x ∧ x < base + n then some (f (x - base)) else none := by
  induction n generalizing base f with
  | zero => simp
  | succ m ih =>
    rw [List.range_succ_eq_map, List.map_cons, List.map_map]
    simp only [List.lookup_cons, Nat.add_zero]
    by_cases hxb : x = base
    · subst hxb; simp
    · have hbeq : (x == base) = false := beq_false_of_ne hxb
      simp only [hbeq, Bool.false_eq_true, ↓reduceIte]
      have hmap : (List.map ((fun l => (base + l, f l)) ∘ Nat.succ) (List.range m)) =
          (List.range m).map (fun l => ((base + 1) + l, f (l + 1))) := by
        apply List.map_congr_left; intro l _
        simp [Function.comp, Nat.add_assoc, Nat.add_comm 1 l]
      rw [hmap, ih (base + 1) (fun l => f (l + 1))]
      by_cases hcond : base + 1 ≤ x ∧ x < base + 1 + m
      · have hcond' : base ≤ x ∧ x < base + (m + 1) := by omega
        simp only [hcond, hcond', ↓reduceIte, Option.some.injEq]
        have harg : x - (base + 1) + 1 = x - base := by omega
        rw [harg]
      · have hcond' : ¬ (base ≤ x ∧ x < base + (m + 1)) := by omega
        simp only [hcond, hcond', ↓reduceIte]

/-- MapM over `List.range n` when every element succeeds. -/
private theorem mapM_range_some {α : Type} {n : Nat} {f : Nat → Option α} {g : Nat → α}
    (h : ∀ l < n, f l = some (g l)) :
    (List.range n).mapM f = some ((List.range n).map g) := by
  induction n generalizing f g with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ_eq_map, List.mapM_cons, List.map_cons, List.map_map, h 0 (Nat.zero_lt_succ _)]
    simp only [Option.bind_eq_bind, Option.bind_some]
    have hrec := ih (f := fun l => f (l + 1)) (g := fun l => g (l + 1))
      (fun l hl => h (l + 1) (Nat.succ_lt_succ hl))
    have hmapM : (List.map Nat.succ (List.range m)).mapM f = (List.range m).mapM (fun l => f (l + 1)) := by
      clear hrec ih h
      induction List.range m with
      | nil => rfl
      | cons a tl ihtl => simp [List.mapM_cons, ihtl]
    rw [hmapM, hrec]
    rfl

variable {G MN : ℕ} {sfBase outBase : ℤ} {sf : Fin G → Fin MN → Fin 32 → 𝕜}
  {L : Launch 𝕜} {M₀ : Mem 𝕜} (C : TransposeCtx G MN sfBase outBase sf L M₀)
include C

/-- Per-thread pre-barrier invariant in CTA `c`. -/
private def ThreadPreBarInv {body : Stmt} (K : CheckedTranspose body)
    (c : Fin L.nctaid.size) (i : Fin 512) (M_sh : Mem 𝕜) (st : SThread 𝕜) : Prop :=
  (∃ tr rr rw,
    PureThreadInv L c i M₀ Mem.empty tr st.th ∧
    tr.NoShLoad ∧
    PreBarCont L c.val i.val M₀ K.giBar K.r1.divs K.r1.shReads K.r1.globWrites tr rr rw st.cont ∧
    (∀ p ∈ rr, p ∈ K.r0.globVecReads) ∧
    (∀ p ∈ rw, p ∈ K.r0.shWrites) ∧
    (∀ (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4),
      (∃ p ∈ rw, p.1.eval L c.val i.val M₀ Mem.empty = some (.int 1) ∧
        p.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty) ∨
      shWrittenLane sf c (ctx_gy_lt C c) i hact j M_sh)) ∨
  (st.th.status = .atBar ⟨0, by decide⟩ ∧
    ∃ tr1,
      PureThreadInv L c i M₀ Mem.empty tr1 { st.th with status := .running } ∧
      tr1.NoShLoad ∧
      (∀ M_sh', Phase1Cont L c.val i.val M₀ M_sh' tr1 K.r1.divs K.r1.shReads K.r1.globWrites st.cont) ∧
      (∀ (hact : i.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4),
        shWrittenLane sf c (ctx_gy_lt C c) i hact j M_sh))

/-- Per-thread post-barrier invariant in CTA `c`. -/
private def ThreadPostBarInv {body : Stmt} (K : CheckedTranspose body)
    (c : Fin L.nctaid.size) (i : Fin 512) (M_sh M_gl : Mem 𝕜) (st : SThread 𝕜) : Prop :=
  (∃ tr rd rr rw,
    PureThreadInv L c i M₀ M_sh tr st.th ∧
    Phase1Cont L c.val i.val M₀ M_sh tr rd rr rw st.cont ∧
    (∀ d ∈ rd, d ∈ K.r1.divs) ∧
    (∀ p ∈ rr, p ∈ K.r1.shReads) ∧
    (∀ p ∈ rw, p ∈ K.r1.globWrites) ∧
    (∀ (s : Fin 4) (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32),
      (∃ p ∈ rw, p.1.eval L c.val i.val M₀ M_sh = some (.int 1) ∧
        p.2.1.eval L c.val i.val M₀ M_sh = (tvOutAddr s.val).eval L c.val i.val M₀ M_sh) ∨
      outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact M_gl)) ∨
  (st.th.status = .exited ∧
    ∀ (s : Fin 4) (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32),
      outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact M_gl)

/-- Per-CTA invariant for `transpose_fp32` across `bar.sync 0`. -/
private structure CTATransposeInv {body : Stmt} (K : CheckedTranspose body)
    (c : Fin L.nctaid.size) (cta : SGridCTA 𝕜 512) (M_gl : Mem 𝕜) : Prop where
  phase_ne     : cta.phase ≠ .canceled
  inflight     : cta.sh.inflight = []
  mbar         : ∀ p, cta.sh.mbar p = none
  clusterWarps : cta.sh.clusterWarps = []
  sh_disj      : MemRead.CellsDisjoint cta.sh.shared
  sh_le8       : cta.sh.shared.CellsLe8
  bars_other   : ∀ key, key ≠ (0, ⟨0, by decide⟩) → cta.sh.bars key = {}
  mode         :
    ((cta.sh.bars (0, ⟨0, by decide⟩)).count = none ∧
     (∀ w ∈ (cta.sh.bars (0, ⟨0, by decide⟩)).warps,
       ∀ i : Fin 512, i.val / 32 = w → (cta.threads i).th.status = .atBar ⟨0, by decide⟩) ∧
     (∀ i : Fin 512, ThreadPreBarInv C K c i cta.sh.shared (cta.threads i))) ∨
    (cta.sh.bars (0, ⟨0, by decide⟩) = {} ∧
     SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) cta.sh.shared ∧
     (∀ i : Fin 512, ThreadPostBarInv C K c i cta.sh.shared M_gl (cta.threads i)))

/-- Global grid-level invariant preserved by EVERY `SGridStep L` step under arbitrary interleavings. -/
private structure GridTransposeInv {body : Stmt} (K : CheckedTranspose body)
    (g : SGridConfig 𝕜 L.nctaid.size 512) : Prop where
  gl_disj    : MemRead.CellsDisjoint g.global
  gl_le8     : g.global.CellsLe8
  gl_sf_disj : ∀ (g1 : Fin G) (m1 : Fin MN) (k1 : Fin 32) (g2 : Fin G) (m2 : Fin MN) (k2 : Fin 32),
    RangesCellDisjoint g.global
      (outCellAddr outBase MN g1.val m1.val k1.val) 4
      (sfCellAddr sfBase MN g2.val m2.val k2.val) 4
  gl_sf      : ∀ (g' : Fin G) (m' : Fin MN) (k' : Fin 32),
    g.global.load (sfCellAddr sfBase MN g'.val m'.val k'.val) .w32 =
      M₀.load (sfCellAddr sfBase MN g'.val m'.val k'.val) .w32
  ctas       : ∀ c : Fin L.nctaid.size, CTATransposeInv C K c (g.ctas c) g.global

/-- Injectivity of `(c, i, s) ↦ (gy, mStart + idx % mTile, idx / mTile)` across the entire grid. -/
private theorem grid_out_coord_injective {c1 c2 : Fin L.nctaid.size} {i1 i2 : Fin 512} {s1 s2 : Fin 4}
    (hact1 : i1.val + 512 * s1.val < min (MN - (L.nctaid.pos c1.val).x * 64) 64 * 32)
    (hact2 : i2.val + 512 * s2.val < min (MN - (L.nctaid.pos c2.val).x * 64) 64 * 32)
    (hne : c1 ≠ c2 ∨ i1 ≠ i2 ∨ s1 ≠ s2) :
    let mStart1 := (L.nctaid.pos c1.val).x * 64
    let mTile1 := min (MN - mStart1) 64
    let idx1 := i1.val + 512 * s1.val
    let mStart2 := (L.nctaid.pos c2.val).x * 64
    let mTile2 := min (MN - mStart2) 64
    let idx2 := i2.val + 512 * s2.val
    (L.nctaid.pos c1.val).y ≠ (L.nctaid.pos c2.val).y ∨
    mStart1 + idx1 % mTile1 ≠ mStart2 + idx2 % mTile2 ∨
    idx1 / mTile1 ≠ idx2 / mTile2 := by
  intro mStart1 mTile1 idx1 mStart2 mTile2 idx2
  by_contra h
  push Not at h
  obtain ⟨hy, hm, hk⟩ := h
  have hbx1 := ctx_mStart_lt C c1; have hbx2 := ctx_mStart_lt C c2
  have hmt1_pos : 0 < mTile1 := by simp only [mTile1, mStart1]; omega
  have hmt2_pos : 0 < mTile2 := by simp only [mTile2, mStart2]; omega
  have hm1_lt : idx1 % mTile1 < 64 := lt_of_lt_of_le (Nat.mod_lt _ hmt1_pos) (Nat.min_le_right _ _)
  have hm2_lt : idx2 % mTile2 < 64 := lt_of_lt_of_le (Nat.mod_lt _ hmt2_pos) (Nat.min_le_right _ _)
  have hx : (L.nctaid.pos c1.val).x = (L.nctaid.pos c2.val).x := by
    simp only [mStart1, mStart2] at hm; omega
  have hz1 : (L.nctaid.pos c1.val).z = 0 := by have := (dim3_pos_lt c1.isLt).2.2; rw [C.gz] at this; omega
  have hz2 : (L.nctaid.pos c2.val).z = 0 := by have := (dim3_pos_lt c2.isLt).2.2; rw [C.gz] at this; omega
  have hc_eq : c1 = c2 := by
    apply Fin.ext
    have hpos : L.nctaid.pos c1.val = L.nctaid.pos c2.val := by
      cases hp1 : L.nctaid.pos c1.val; cases hp2 : L.nctaid.pos c2.val
      simp only [hp1, hp2] at hx hy hz1 hz2; congr 1; exact hz1.trans hz2.symm
    have h1 : c1.val = (L.nctaid.pos c1.val).x + L.nctaid.x * ((L.nctaid.pos c1.val).y + L.nctaid.y * (L.nctaid.pos c1.val).z) := by
      have hdiv := Nat.div_add_mod c1.val L.nctaid.x
      have hdiv2 := Nat.div_add_mod (c1.val / L.nctaid.x) L.nctaid.y
      simp only [Dim3.pos]; rw [← Nat.div_div_eq_div_mul]; nlinarith
    have h2 : c2.val = (L.nctaid.pos c2.val).x + L.nctaid.x * ((L.nctaid.pos c2.val).y + L.nctaid.y * (L.nctaid.pos c2.val).z) := by
      have hdiv := Nat.div_add_mod c2.val L.nctaid.x
      have hdiv2 := Nat.div_add_mod (c2.val / L.nctaid.x) L.nctaid.y
      simp only [Dim3.pos]; rw [← Nat.div_div_eq_div_mul]; nlinarith
    rw [h1, h2, hpos]
  subst hc_eq
  have hmod_eq : idx1 % mTile1 = idx2 % mTile1 := by
    simp only [mStart1, mStart2, mTile1, mTile2] at hm ⊢; omega
  have hdiv_eq : idx1 / mTile1 = idx2 / mTile1 := hk
  have hidx_eq : idx1 = idx2 := by
    have d1 := Nat.div_add_mod idx1 mTile1
    have d2 := Nat.div_add_mod idx2 mTile1
    rw [← d1, ← d2, hdiv_eq, hmod_eq]
  have hi1 := i1.isLt; have hi2 := i2.isLt
  have hi_eq : i1 = i2 := Fin.ext (by simp only [idx1, idx2] at hidx_eq; omega)
  have hs_eq : s1 = s2 := Fin.ext (by simp only [idx1, idx2] at hidx_eq; omega)
  rcases hne with hne | hne | hne
  · exact hne rfl
  · exact hne hi_eq
  · exact hne hs_eq

/-- Initial grid configuration satisfies `GridTransposeInv`. -/
private theorem gridTransposeInv_init {body : Stmt} (K : CheckedTranspose body)
    (regs : Fin L.nctaid.size → Fin 512 → RegFile 𝕜) :
    GridTransposeInv C K (SGridConfig.init body L regs M₀) := by
  refine ⟨C.cellsDisj, C.cellsLe8, C.disj_out_sf, fun _ _ _ => rfl, fun c => ?_⟩
  refine ⟨by simp [SGridConfig.init], rfl, fun _ => rfl, rfl,
    (fun _ _ _ _ h => by simp [SGridConfig.init, SCTAConfig.init, CTAConfig.init, Mem.empty, Mem.rd] at h),
    (fun _ _ h => by simp [SGridConfig.init, SCTAConfig.init, CTAConfig.init, Mem.empty, Mem.rd] at h),
    fun _ _ => rfl, Or.inl ⟨rfl, fun w hw => by simp [SGridConfig.init, SCTAConfig.init, CTAConfig.init] at hw, fun i => ?_⟩⟩
  left
  have hsh0 : L.sharedBase i.val = 0 := by simp [Launch.sharedBase, Launch.clustered_of_single C.cluster]
  refine ⟨[], K.r0.globVecReads, K.r0.shWrites,
    ⟨rfl, hsh0, rfl, rfl, TRegs.matches_empty _ _ _ _ _ _, TRegs.wf_empty _ _ _ _ _, TRegs.inRange_empty _ _ _ _ _⟩,
    TRegs.noShLoad_empty,
    splitBar_to_preBarCont K.hsb K.hp0 K.hp1 K.hex,
    fun _ h => h, fun _ h => h, fun hact j => Or.inl ?_⟩
  obtain ⟨p, hp, hpg, hpa⟩ := K.hw0_ex j
  refine ⟨p, hp, ?_, TVal.eval_eqComm hpa⟩
  rw [TVal.eval_eqComm hpg, eval_tvGuard0 C Mem.empty c i]; split_ifs; rfl

/-- Helper: preserve `ThreadPostBarInv` across a global store at a DIFFERENT `(c0, i0, s0)`. -/
private theorem threadPostBarInv_of_other_store {body : Stmt} {K : CheckedTranspose body}
    {c0 c : Fin L.nctaid.size} {i0 i : Fin 512} {s0 : Fin 4}
    {M_sh M_gl M_gl' : Mem 𝕜} {st : SThread 𝕜}
    (hact0 : i0.val + 512 * s0.val < min (MN - (L.nctaid.pos c0.val).x * 64) 64 * 32)
    (hne_ci : c ≠ c0 ∨ i ≠ i0)
    (hpres : ∀ (g' : Fin G) (m' : Fin MN) (k' : Fin 32) (v' : Val 𝕜),
      let mStart := (L.nctaid.pos c0.val).x * 64
      let mTile := min (MN - mStart) 64
      let idx := i0.val + 512 * s0.val
      (g'.val ≠ (L.nctaid.pos c0.val).y ∨ m'.val ≠ mStart + idx % mTile ∨ k'.val ≠ idx / mTile) →
      M_gl.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩ →
      M_gl'.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩)
    (hinv : ThreadPostBarInv C K c i M_sh M_gl st) :
    ThreadPostBarInv C K c i M_sh M_gl' st := by
  have hkeep : ∀ (s : Fin 4) (hact : i.val + 512 * s.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 32),
      outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact M_gl →
      outWrittenStage outBase sf c (ctx_gy_lt C c) (ctx_mStart_lt C c) i s hact M_gl' := by
    intro s hact hwr
    unfold outWrittenStage at hwr ⊢
    set mStart := (L.nctaid.pos c.val).x * 64
    set mTile := min (MN - mStart) 64
    set idx := i.val + 512 * s.val
    have hbx := ctx_mStart_lt C c
    have hmt_pos : 0 < mTile := by simp only [mTile, mStart]; omega
    have hm_lt : idx % mTile < mTile := Nat.mod_lt _ hmt_pos
    have hk_lt : idx / mTile < 32 := Nat.div_lt_of_lt_mul (show idx < mTile * 32 from hact)
    have hm_full : mStart + idx % mTile < MN := by
      have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
    have hdiff := grid_out_coord_injective C hact hact0
      (by rcases hne_ci with h | h; exact Or.inl h; exact Or.inr (Or.inl h))
    exact hpres ⟨_, ctx_gy_lt C c⟩ ⟨_, hm_full⟩ ⟨_, hk_lt⟩ _ hdiff hwr
  rcases hinv with ⟨tr, rd, rr, rw, hp, hcont, hrd, hrr, hrw, hst⟩ | ⟨hex, hst⟩
  · left; refine ⟨tr, rd, rr, rw, hp, hcont, hrd, hrr, hrw, fun s hact => ?_⟩
    rcases hst s hact with hp' | hwr
    · exact Or.inl hp'
    · exact Or.inr (hkeep s hact hwr)
  · right; exact ⟨hex, fun s hact => hkeep s hact (hst s hact)⟩

/-- Helper: preserve `CTATransposeInv` for a DIFFERENT CTA `c' ≠ c0` across a global store at `(c0, i0, s0)`. -/
private theorem ctaTransposeInv_of_other_store {body : Stmt} {K : CheckedTranspose body}
    {c0 c' : Fin L.nctaid.size} {i0 : Fin 512} {s0 : Fin 4}
    {cta : SGridCTA 𝕜 512} {M_gl M_gl' : Mem 𝕜}
    (hact0 : i0.val + 512 * s0.val < min (MN - (L.nctaid.pos c0.val).x * 64) 64 * 32)
    (hne : c' ≠ c0)
    (hpres : ∀ (g' : Fin G) (m' : Fin MN) (k' : Fin 32) (v' : Val 𝕜),
      let mStart := (L.nctaid.pos c0.val).x * 64
      let mTile := min (MN - mStart) 64
      let idx := i0.val + 512 * s0.val
      (g'.val ≠ (L.nctaid.pos c0.val).y ∨ m'.val ≠ mStart + idx % mTile ∨ k'.val ≠ idx / mTile) →
      M_gl.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩ →
      M_gl'.rd (outCellAddr outBase MN g'.val m'.val k'.val) = some ⟨.w32, v'⟩)
    (hinv : CTATransposeInv C K c' cta M_gl) :
    CTATransposeInv C K c' cta M_gl' := by
  refine ⟨hinv.phase_ne, hinv.inflight, hinv.mbar, hinv.clusterWarps, hinv.sh_disj, hinv.sh_le8, hinv.bars_other, ?_⟩
  rcases hinv.mode with hpre | ⟨hb, hsh, hth⟩
  · exact Or.inl hpre
  · exact Or.inr ⟨hb, hsh, fun i => threadPostBarInv_of_other_store C hact0 (Or.inl hne) hpres (hth i)⟩

/-- `GridTransposeInv` is preserved by EVERY `SGridStep L` step under arbitrary interleavings! -/
private theorem gridTransposeInv_step {body : Stmt} {K : CheckedTranspose body}
    {g g' : SGridConfig 𝕜 L.nctaid.size 512}
    (hinv : GridTransposeInv C K g) (hstep : SGridStep L g g') :
    GridTransposeInv C K g' := by
  cases hstep with
  | @clc c j _ _ _ _ _ hinf _ _ =>
    have := (hinv.ctas c).inflight
    rw [this] at hinf; simp at hinf
  | @cta c s _ hctastep =>
    have hc := hinv.ctas c
    have hrank0 : ∀ t : Nat, (L.cta c.val).rankOf t = 0 := fun t =>
      Launch.rankOf_of_single (by simp [Launch.cta, C.cluster, Dim3.size]) t
    cases hctastep with
    | @asyncComplete j op _ _ hinf _ _ =>
      have := hc.inflight; dsimp only [SGridConfig.cta] at hinf; rw [this] at hinf; simp at hinf
    | clusterFire hcd =>
      unfold SCTAConfig.clusterDone at hcd
      dsimp only [SGridConfig.cta] at hcd
      rw [hc.clusterWarps] at hcd; simp at hcd
    | @pairEarly t₀ ws sh' hgrp hpe =>
      -- No thread ever waits at `tcAlloc`/`tcDealloc`/`tcRelinquish`, so `pairEarly` is always `none`.
      have hno_pe : ∀ (t' : Nat) (w : Waiting 𝕜), (g.cta c).laneState t' = .waiting w → w.instr = K.giBar.instr := by
        intro t' w hls
        unfold SCTAConfig.laneState at hls
        split at hls
        · rename_i htlt; dsimp only at hls
          split at hls
          · cases hls
          · cases hcont : ((g.cta c).threads ⟨t', htlt⟩).cont with
            | nil => rw [hcont] at hls; cases hls
            | cons st0 rest =>
              cases st0 with
              | skip | seq _ _ | ite _ _ _ | doWhile _ _ => rw [hcont] at hls; cases hls
              | instr gi =>
                rw [hcont] at hls; dsimp only at hls; split at hls
                · rename_i hcond; injection hls with hw; subst hw
                  obtain ⟨hrun, hcoll, _⟩ := hcond
                  rcases hc.mode with ⟨_, _, hth⟩ | ⟨_, hsh_ready, hth⟩
                  · rcases hth ⟨t', htlt⟩ with ⟨tr, rr, rw, hp, hns, hpre, hrr, hrw, _⟩ | ⟨hat, _⟩
                    · by_cases hbar : ∃ k1, ((g.cta c).threads ⟨t', htlt⟩).cont = .instr K.giBar :: k1
                      · obtain ⟨k1, hk1⟩ := hbar; rw [hcont] at hk1; cases hk1; rfl
                      · have hreads' : ∀ p ∈ rr,
                            p.1.eval L c.val t' M₀ Mem.empty = tvGuard0.eval L c.val t' M₀ Mem.empty ∧
                            p.2.eval L c.val t' M₀ Mem.empty = tvSfAddr.eval L c.val t' M₀ Mem.empty := fun p hp' =>
                          ⟨TVal.eval_eqComm (K.hr0 p (hrr p hp')).1, TVal.eval_eqComm (K.hr0 p (hrr p hp')).2⟩
                        have hwrites' : ∀ p ∈ rw,
                            p.1.eval L c.val t' M₀ Mem.empty = tvGuard0.eval L c.val t' M₀ Mem.empty ∧
                            ∃ j : Fin 4,
                              p.2.1.eval L c.val t' M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val t' M₀ Mem.empty ∧
                              p.2.2.eval L c.val t' M₀ Mem.empty = (TVal.globLoad (tvSfAddrLane j.val)).eval L c.val t' M₀ Mem.empty := fun p hp' => by
                          obtain ⟨h1, j, h2, h3⟩ := K.hw0 p (hrw p hp')
                          exact ⟨TVal.eval_eqComm h1, j, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
                        have hstep := (preBarCont_step C (sh := (g.cta c).sh) hpre hp hns hreads' hwrites'
                          hinv.gl_sf hc.mbar hc.sh_disj hc.sh_le8 hbar).1
                        dsimp only [SGridConfig.cta] at hcont
                        rw [hcont] at hstep; dsimp only [headNotCollective] at hstep; rw [hstep] at hcoll; simp at hcoll
                    · dsimp only [SGridConfig.cta] at hrun; rw [hat] at hrun; cases hrun
                  · rcases hth ⟨t', htlt⟩ with ⟨tr, rd, rr, rw, hp, hp1, hrd, hrr, hrw, _⟩ | ⟨hex, _⟩
                    · have hdivs' : ∀ d ∈ rd, d.eval L c.val t' M₀ (g.cta c).sh.shared =
                          some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := fun d hd => by
                        rw [TVal.eval_eqComm (K.hdivs d (hrd d hd)), eval_tvMTile16 C _ c ⟨t', htlt⟩]
                      have hreads' : ∀ p ∈ rr, ∃ s : Fin 4,
                          p.1.eval L c.val t' M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t' M₀ (g.cta c).sh.shared ∧
                          p.2.eval L c.val t' M₀ (g.cta c).sh.shared = (tvShRd s.val).eval L c.val t' M₀ (g.cta c).sh.shared := fun p hp' => by
                        obtain ⟨s, h1, h2⟩ := K.hr1 p (hrr p hp')
                        exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2⟩
                      have hwrites' : ∀ p ∈ rw, ∃ s : Fin 4,
                          p.1.eval L c.val t' M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t' M₀ (g.cta c).sh.shared ∧
                          p.2.1.eval L c.val t' M₀ (g.cta c).sh.shared = (tvOutAddr s.val).eval L c.val t' M₀ (g.cta c).sh.shared ∧
                          p.2.2.eval L c.val t' M₀ (g.cta c).sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val t' M₀ (g.cta c).sh.shared := fun p hp' => by
                        obtain ⟨s, h1, h2, h3⟩ := K.hw1 p (hrw p hp')
                        exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
                      have hstep := (phase1Cont_step C (sh := (g.cta c).sh) hp1 hp hsh_ready hdivs' hreads' hwrites'
                        hc.mbar hinv.gl_disj hinv.gl_le8 hinv.gl_sf_disj hinv.gl_sf).1
                      dsimp only [SGridConfig.cta] at hcont
                      rw [hcont] at hstep; dsimp only [headNotCollective] at hstep; rw [hstep] at hcoll; simp at hcoll
                    · dsimp only [SGridConfig.cta] at hrun; rw [hex] at hrun; cases hrun
                · cases hls
        · cases hls
      cases hls0 : (g.cta c).laneState t₀ with
      | absent | exited | busy =>
        have := group_of_not_waiting (g.cta c).laneState t₀ (by simp [hls0])
        rw [this] at hgrp; cases hgrp
      | waiting w₀ =>
        have hbar := hno_pe t₀ w₀ hls0
        rw [K.hbarI] at hbar
        have hmap := group_bar_eq hls0 hbar hgrp
        unfold PtxSem.Semantics.pairEarly at hpe
        cases hwh : ws.head? with
        | none => rw [hwh] at hpe; cases hpe
        | some pr =>
          have hmem_head : pr ∈ ws := List.mem_of_head? hwh
          have hmem_map : ∀ {ls : List Nat} {res : List (Nat × Waiting 𝕜)},
              ls.mapM (fun t => match (g.cta c).laneState t with
                | .waiting w => if w.inst = w₀.inst then some (t, w) else none
                | _ => none) = some res →
              ∀ x ∈ res, (g.cta c).laneState x.1 = .waiting x.2 := by
            intro ls
            induction ls with
            | nil => intro res hm; simp at hm; subst hm; simp
            | cons a tl ihtl =>
              intro res hm
              simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff] at hm
              obtain ⟨y, hy, rs, hrs, hres⟩ := hm
              simp only [pure, Option.pure_def, Option.some.injEq] at hres; subst hres
              intro x hx
              rcases List.mem_cons.mp hx with rfl | hxtl
              · cases hla : (g.cta c).laneState a with
                | absent | exited | busy => rw [hla] at hy; cases hy
                | waiting wa =>
                  rw [hla] at hy; dsimp only at hy; split_ifs at hy
                  injection hy with hy; subst hy; exact hla
              · exact ihtl hrs x hxtl
          have hbar_pr : pr.2.instr = .bar true (.imm 0) none :=
            (hno_pe pr.1 pr.2 (hmem_map hmap pr hmem_head)).trans K.hbarI
          rw [hwh] at hpe; simp [pairAt, hwh, hbar_pr] at hpe
    | @thread i st_next sh_next hstep? =>
      unfold SCTAConfig.step? at hstep?
      split at hstep?
      · rename_i hrun
        rcases hc.mode with ⟨hbar_cnt, hbar_w, hth⟩ | ⟨hbar_emp, hsh_ready, hth⟩
        · -- Phase 0 thread step!
          rcases hth i with ⟨tr, rr, rw, hp, hns, hpre, hrr, hrw, hlanes⟩ | ⟨hat, _⟩
          · by_cases hbar : ∃ k1, ((g.cta c).threads i).cont = .instr K.giBar :: k1
            · obtain ⟨k1, hk1⟩ := hbar
              dsimp only [SGridConfig.cta] at hk1 hstep?
              change sexec (L.cta c.val) i.val ⟨((g.ctas c).threads i).th, ((g.ctas c).threads i).cont⟩ (g.cta c).sh = _ at hstep?
              rw [hk1] at hstep?
              have hbar_block : sexec (L.cta c.val) i.val ⟨((g.ctas c).threads i).th, .instr K.giBar :: k1⟩ (g.cta c).sh = none := by
                have hg := K.hbarG; have hi := K.hbarI
                cases hgi : K.giBar with
                | mk grd ins f3 f4 f5 f6 =>
                  simp only [hgi] at hg hi; subst hg; subst hi
                  simp [sexec, execG, execAccess, hp.wg, hp.tc, wg_empty_clash, tc_empty_hazard, tc_empty_awaits, exec]
              rw [hbar_block] at hstep?; cases hstep?
            · have hreads' : ∀ p ∈ rr,
                  p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
                  p.2.eval L c.val i.val M₀ Mem.empty = tvSfAddr.eval L c.val i.val M₀ Mem.empty := fun p hp' =>
                ⟨TVal.eval_eqComm (K.hr0 p (hrr p hp')).1, TVal.eval_eqComm (K.hr0 p (hrr p hp')).2⟩
              have hwrites' : ∀ p ∈ rw,
                  p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
                  ∃ j : Fin 4,
                    p.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty ∧
                    p.2.2.eval L c.val i.val M₀ Mem.empty = (TVal.globLoad (tvSfAddrLane j.val)).eval L c.val i.val M₀ Mem.empty := fun p hp' => by
                obtain ⟨h1, j, h2, h3⟩ := K.hw0 p (hrw p hp')
                exact ⟨TVal.eval_eqComm h1, j, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
              obtain ⟨_, th', sh', tr', rr', rw', k', hsex, _, hp', hns', hpre', hrr', hrw',
                hgl_eq, hbars_eq, hinf_eq, hmbar_eq, hcw_eq, hsh_disj', hsh_le8', hsh_case⟩ :=
                preBarCont_step C (sh := (g.cta c).sh) hpre hp hns hreads' hwrites'
                  hinv.gl_sf hc.mbar hc.sh_disj hc.sh_le8 hbar
              dsimp only [SGridConfig.cta] at hstep? hsex
              rw [hsex] at hstep?; injection hstep? with hs_eq; injection hs_eq with hst_eq hsh_eq
              subst hst_eq; subst hsh_eq
              have hgl_eq' : sh'.global = g.global := hgl_eq
              refine ⟨by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_eq'] using hinv.gl_disj,
                      by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_eq'] using hinv.gl_le8,
                      by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_eq'] using hinv.gl_sf_disj,
                      by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_eq'] using hinv.gl_sf,
                      fun c' => ?_⟩
              by_cases hcc : c' = c
              · subst c'
                simp only [SGridConfig.setPhase, SGridConfig.set, upd_eq, hgl_eq']
                refine ⟨by simp, hinf_eq.trans hc.inflight, fun p => by rw [hmbar_eq]; exact hc.mbar p,
                  hcw_eq.trans hc.clusterWarps, hsh_disj', hsh_le8',
                  fun key hkey => by rw [hbars_eq]; exact hc.bars_other key hkey,
                  Or.inl ⟨by rw [hbars_eq]; exact hbar_cnt, fun w hw i' hi' => ?_, fun i' => ?_⟩⟩
                · rw [hbars_eq] at hw
                  by_cases hii : i' = i
                  · subst i'; have := hbar_w w hw i hi'; rw [hp.running] at this; cases this
                  · simp only [SGridConfig.cta, upd_ne _ _ _ hii]; exact hbar_w w hw i' hi'
                · by_cases hii : i' = i
                  · subst i'; simp only [upd_eq]; left
                    refine ⟨tr', rr', rw', hp', hns', hpre', fun p hp1 => hrr p (hrr' p hp1),
                      fun p hp1 => hrw p (hrw' p hp1), fun hact j => ?_⟩
                    rcases hsh_case with ⟨hsh_same, hkeep_rw⟩ | ⟨hact', j0, p0, hrw_eq, hp0_addr, hwr_j0, hpres_sh⟩
                    · rw [hsh_same]
                      rcases hlanes hact j with ⟨p, hpmem, hp1, hpa⟩ | hwr
                      · exact Or.inl ⟨p, hkeep_rw p hpmem hp1, hp1, hpa⟩
                      · exact Or.inr hwr
                    · by_cases hjj : j = j0
                      · subst hjj; exact Or.inr hwr_j0
                      · rcases hlanes hact j with ⟨p, hpmem, hp1, hpa⟩ | hwr
                        · rw [hrw_eq] at hpmem
                          rcases List.mem_cons.mp hpmem with rfl | hptl
                          · rw [hp0_addr, eval_tvSmemAddrLane C Mem.empty c i j0,
                                eval_tvSmemAddrLane C Mem.empty c i j] at hpa
                            simp only [Option.some.injEq, Val.int.injEq, Nat.cast_inj] at hpa
                            exact absurd (Fin.ext (by omega)) hjj
                          · exact Or.inl ⟨p, hptl, hp1, hpa⟩
                        · exact Or.inr (hpres_sh _ _ _ (by omega) (Or.inr (by intro heq; exact hjj (Fin.ext (by omega)))) hwr)
                  · simp only [SGridConfig.cta, upd_ne _ _ _ hii]
                    have hpres_lane : ∀ (hact' : i'.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j' : Fin 4),
                        shWrittenLane sf c (ctx_gy_lt C c) i' hact' j' (g.ctas c).sh.shared →
                        shWrittenLane sf c (ctx_gy_lt C c) i' hact' j' sh'.shared := by
                      intro hact' j' hwr
                      rcases hsh_case with ⟨hsh_same, _⟩ | ⟨_, j0, _, _, _, _, hpres_sh⟩
                      · rw [hsh_same]; exact hwr
                      · apply hpres_sh _ _ _ (by omega) _ hwr
                        by_contra heq; push Not at heq
                        have : i'.val = i.val := by omega
                        exact hii (Fin.ext this)
                    rcases hth i' with ⟨tr2, rr2, rw2, hp2, hns2, hpre2, hrr2, hrw2, hlanes2⟩ | ⟨hat2, tr1, hp2, hns2, hp1_2, hlanes2⟩
                    · left; refine ⟨tr2, rr2, rw2, hp2, hns2, hpre2, hrr2, hrw2, fun hact' j' => ?_⟩
                      rcases hlanes2 hact' j' with h1 | h2
                      · exact Or.inl h1
                      · exact Or.inr (hpres_lane hact' j' h2)
                    · right; exact ⟨hat2, tr1, hp2, hns2, hp1_2, fun hact' j' => hpres_lane hact' j' (hlanes2 hact' j')⟩
              · simp only [SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc, hgl_eq']
                exact hinv.ctas c'
          · dsimp only [SGridConfig.cta] at hrun; rw [hat] at hrun; cases hrun
        · -- Phase 1 thread step!
          rcases hth i with ⟨tr, rd, rr, rw, hp, hp1, hrd, hrr, hrw, houts⟩ | ⟨hex, _⟩
          · have hdivs' : ∀ d ∈ rd, d.eval L c.val i.val M₀ (g.cta c).sh.shared =
                some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := fun d hd => by
              rw [TVal.eval_eqComm (K.hdivs d (hrd d hd)), eval_tvMTile16 C _ c i]
            have hreads' : ∀ p ∈ rr, ∃ s : Fin 4,
                p.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
                p.2.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvShRd s.val).eval L c.val i.val M₀ (g.cta c).sh.shared := fun p hp' => by
              obtain ⟨s, h1, h2⟩ := K.hr1 p (hrr p hp')
              exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2⟩
            have hwrites' : ∀ p ∈ rw, ∃ s : Fin 4,
                p.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
                p.2.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvOutAddr s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
                p.2.2.eval L c.val i.val M₀ (g.cta c).sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val i.val M₀ (g.cta c).sh.shared := fun p hp' => by
              obtain ⟨s, h1, h2, h3⟩ := K.hw1 p (hrw p hp')
              exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
            obtain ⟨_, th', sh', k', hsex, _, hsh_eq, hbars_eq, hinf_eq, hmbar_eq, hcw_eq,
              hgl_disj', hgl_le8', hgl_sf_disj', hgl_sf', hres⟩ :=
              phase1Cont_step C (sh := (g.cta c).sh) hp1 hp hsh_ready hdivs' hreads' hwrites'
                hc.mbar hinv.gl_disj hinv.gl_le8 hinv.gl_sf_disj hinv.gl_sf
            dsimp only [SGridConfig.cta] at hstep? hsex
            rw [hsex] at hstep?; injection hstep? with hs_eq; injection hs_eq with hst_eq hsh_eq'
            subst hst_eq; subst hsh_eq'
            refine ⟨hgl_disj', hgl_le8', hgl_sf_disj', hgl_sf', fun c' => ?_⟩
            by_cases hcc : c' = c
            · subst c'
              simp only [SGridConfig.setPhase, SGridConfig.set, upd_eq]
              refine ⟨by simp, hinf_eq.trans hc.inflight, fun p => by rw [hmbar_eq]; exact hc.mbar p,
                hcw_eq.trans hc.clusterWarps, by rw [hsh_eq]; exact hc.sh_disj,
                by rw [hsh_eq]; exact hc.sh_le8,
                fun key hkey => by rw [hbars_eq]; exact hc.bars_other key hkey,
                Or.inr ⟨by rw [hbars_eq]; exact hbar_emp, by rw [hsh_eq]; exact hsh_ready, fun i' => ?_⟩⟩
              rw [hsh_eq]
              by_cases hii : i' = i
              · subst i'; simp only [upd_eq]
                rcases hres with ⟨hex', hgl_same, hno_act⟩ | ⟨tr', rd', rr', rw', hp', hp1', hrd', hrr', hrw', hgl_case⟩
                · right; refine ⟨hex', fun s hact => ?_⟩
                  rw [hgl_same]
                  rcases houts s hact with ⟨p, hpmem, hp1_eval, _⟩ | hwr
                  · exact absurd hp1_eval (hno_act p hpmem)
                  · exact hwr
                · left; refine ⟨tr', rd', rr', rw', hp', hp1',
                    fun d hd => hrd d (hrd' d hd), fun p hp2 => hrr p (hrr' p hp2),
                    fun p hp2 => hrw p (hrw' p hp2), fun s hact => ?_⟩
                  rcases hgl_case with ⟨hgl_same, hkeep_rw⟩ | ⟨s0, hact0, p0, hrw_eq, hp0_addr, hwr_s0, hpres_gl⟩
                  · rw [hgl_same]
                    rcases houts s hact with ⟨p, hpmem, hp1_eval, hpa⟩ | hwr
                    · exact Or.inl ⟨p, hkeep_rw p hpmem hp1_eval, hp1_eval, hpa⟩
                    · exact Or.inr hwr
                  · by_cases hss : s = s0
                    · subst hss; exact Or.inr hwr_s0
                    · rcases houts s hact with ⟨p, hpmem, hp1_eval, hpa⟩ | hwr
                      · rw [hrw_eq] at hpmem
                        rcases List.mem_cons.mp hpmem with rfl | hptl
                        · dsimp only [SGridConfig.cta] at hp0_addr
                          rw [hp0_addr, eval_tvOutAddr C _ c i s0 hact0, eval_tvOutAddr C _ c i s hact] at hpa
                          simp only [Option.some.injEq, Val.int.injEq] at hpa
                          have hdiff := grid_out_coord_injective C hact hact0 (Or.inr (Or.inr hss))
                          have hbx := ctx_mStart_lt C c
                          set mStart := (L.nctaid.pos c.val).x * 64
                          set mTile := min (MN - mStart) 64
                          have hmt_pos : 0 < mTile := by simp only [mTile, mStart]; omega
                          have hm1 : mStart + (i.val + 512 * s.val) % mTile < MN := by
                            have := Nat.mod_lt (i.val + 512 * s.val) hmt_pos
                            have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                          have hm2 : mStart + (i.val + 512 * s0.val) % mTile < MN := by
                            have := Nat.mod_lt (i.val + 512 * s0.val) hmt_pos
                            have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                          have hk1 : (i.val + 512 * s.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact)
                          have hk2 : (i.val + 512 * s0.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact0)
                          have hdisj := outCellAddr_disjoint C.out0 hm1 hm2 hk1 hk2 hdiff
                          have heq_toNat : outCellAddr outBase MN (L.nctaid.pos c.val).y
                              (mStart + (i.val + 512 * s0.val) % mTile) ((i.val + 512 * s0.val) / mTile) =
                              outCellAddr outBase MN (L.nctaid.pos c.val).y
                              (mStart + (i.val + 512 * s.val) % mTile) ((i.val + 512 * s.val) / mTile) :=
                            congrArg Int.toNat hpa
                          rcases hdisj with h | h <;> (rw [heq_toNat] at h; exact absurd h (Nat.not_le_of_lt (Nat.lt_add_of_pos_right (by decide))))
                        · exact Or.inl ⟨p, hptl, hp1_eval, hpa⟩
                      · refine Or.inr ?_
                        unfold outWrittenStage at hwr ⊢
                        set mStart := (L.nctaid.pos c.val).x * 64
                        set mTile := min (MN - mStart) 64
                        have hbx := ctx_mStart_lt C c
                        have hmt_pos : 0 < mTile := by simp only [mTile, mStart]; omega
                        have hm1 : mStart + (i.val + 512 * s.val) % mTile < MN := by
                          have := Nat.mod_lt (i.val + 512 * s.val) hmt_pos
                          have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                        have hk1 : (i.val + 512 * s.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact)
                        have hdiff := grid_out_coord_injective C hact hact0 (Or.inr (Or.inr hss))
                        exact hpres_gl ⟨_, ctx_gy_lt C c⟩ ⟨_, hm1⟩ ⟨_, hk1⟩ _ hdiff hwr
              · simp only [SGridConfig.cta, upd_ne _ _ _ hii]
                rcases hres with ⟨_, hgl_same, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hgl_case⟩
                · rw [hgl_same]; exact hth i'
                · rcases hgl_case with ⟨hgl_same, _⟩ | ⟨s0, hact0, _, _, _, _, hpres_gl⟩
                  · rw [hgl_same]; exact hth i'
                  · exact threadPostBarInv_of_other_store C hact0 (Or.inr hii) hpres_gl (hth i')
            · simp only [SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc]
              rcases hres with ⟨_, hgl_same, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hgl_case⟩
              · rw [hgl_same]; exact hinv.ctas c'
              · rcases hgl_case with ⟨hgl_same, _⟩ | ⟨s0, hact0, _, _, _, _, hpres_gl⟩
                · rw [hgl_same]; exact hinv.ctas c'
                · exact ctaTransposeInv_of_other_store C hact0 hcc hpres_gl (hinv.ctas c')
          · dsimp only [SGridConfig.cta] at hrun; rw [hex] at hrun; cases hrun
      · cases hstep?
    | @barFire key hbd =>
      unfold SCTAConfig.barDone at hbd
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hbd
      obtain ⟨hne_w, hrest⟩ := hbd
      rcases hc.mode with ⟨hbar_cnt, hbar_w, hth⟩ | ⟨hbar_emp, _, _⟩
      · have hkey_eq : key = (0, ⟨0, by decide⟩) := by
          by_contra hne
          have hemp := hc.bars_other key hne
          dsimp only [SGridConfig.cta] at hne_w
          rw [hemp] at hne_w; simp at hne_w
        subst hkey_eq
        dsimp only [SGridConfig.cta] at hrest
        rw [hbar_cnt] at hrest
        simp only [List.all_eq_true, Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq] at hrest
        have hall_atBar : ∀ i : Fin 512, ((g.ctas c).threads i).th.status = .atBar ⟨0, by decide⟩ := by
          intro i
          have hi := hrest i (List.mem_finRange i)
          rcases hi with (hrank | hex) | hcont_w
          · exact absurd (hrank0 i.val) hrank
          · have hex' : (g.cta c).exited i := of_decide_eq_true hex
            rcases hth i with ⟨_, _, _, hp, _, hpre, _, _, _⟩ | ⟨hat, _, _, _, hp1, _⟩
            · rcases hex' with h1 | h2
              · dsimp only [SGridConfig.cta] at h1; rw [hp.running] at h1; cases h1
              · exact absurd h2 (preBarCont_ne_nil hpre)
            · rcases hex' with h1 | h2
              · dsimp only [SGridConfig.cta] at h1; rw [hat] at h1; cases h1
              · exact absurd h2 (phase1Cont_ne_nil (hp1 Mem.empty))
          · exact hbar_w (i.val / 32) (List.elem_iff.mp hcont_w) i rfl
        have hsh_ready : SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g.ctas c).sh.shared := by
          apply sharedTileReady_of_lanes C (ctx_gy_lt C c) (ctx_mStart_lt C c)
          intro i hact j
          rcases hth i with ⟨_, _, _, hp, _, _, _, _, _⟩ | ⟨_, _, _, _, _, hlanes⟩
          · have := hall_atBar i; rw [hp.running] at this; cases this
          · exact hlanes hact j
        refine ⟨hinv.gl_disj, hinv.gl_le8, hinv.gl_sf_disj, hinv.gl_sf, fun c' => ?_⟩
        by_cases hcc : c' = c
        · subst c'
          simp only [SGridConfig.setPhase, SGridConfig.set, SCTAConfig.releaseBar, upd_eq]
          refine ⟨by simp, hc.inflight, hc.mbar, hc.clusterWarps, hc.sh_disj, hc.sh_le8,
            fun key hkey => by simp only [SGridConfig.cta, CTAShared.toCTALocal, upd_ne _ _ _ hkey]; exact hc.bars_other key hkey,
            Or.inr ⟨by simp only [SGridConfig.cta, CTAShared.toCTALocal, upd_eq], hsh_ready, fun i => ?_⟩⟩
          have hat := hall_atBar i
          have hcond : ((g.cta c).threads i).th.status = .atBar ⟨0, by decide⟩ ∧ (L.cta c.val).rankOf i.val = 0 :=
            ⟨hat, hrank0 i.val⟩
          simp only [hcond, and_self, ↓reduceIte, SCTAConfig.setStatus]
          rcases hth i with ⟨_, _, _, hp, _, _, _, _, _⟩ | ⟨_, tr1, hp1, hns1, hcont1, _⟩
          · rw [hp.running] at hat; cases hat
          · left; refine ⟨tr1, K.r1.divs, K.r1.shReads, K.r1.globWrites,
              hp1.change_sh hns1, hcont1 (g.ctas c).sh.shared,
              fun _ h => h, fun _ h => h, fun _ h => h, fun s hact => Or.inl ?_⟩
            obtain ⟨p, hp, hpg, hpa⟩ := K.hw1_ex s
            refine ⟨p, hp, ?_, TVal.eval_eqComm hpa⟩
            rw [TVal.eval_eqComm hpg, eval_tvStageGuard C _ c i s]; split_ifs; rfl
        · simp only [SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc]
          exact hinv.ctas c'
      · by_cases hkey : key = (0, ⟨0, by decide⟩)
        · subst hkey; dsimp only [SGridConfig.cta] at hne_w; rw [hbar_emp] at hne_w; simp at hne_w
        · dsimp only [SGridConfig.cta] at hne_w; rw [hc.bars_other key hkey] at hne_w; simp at hne_w
    | @warp t₀ ws ths sh' hgrp hearly hexw =>
      -- Only possible in `CTAPreBar`, when all 32 lanes of warp `w = t₀ / 32` are at `PreBarCont.atBar`!
      have hwait_atBar : ∀ (t : Nat) (w : Waiting 𝕜), (g.cta c).laneState t = .waiting w →
          ∃ (ht : t < 512) (tr1 : TRegs) (k1 : List Stmt),
            ((g.ctas c).threads ⟨t, ht⟩).th.status = .running ∧
            ((g.ctas c).threads ⟨t, ht⟩).cont = .instr K.giBar :: k1 ∧
            w = ⟨((g.ctas c).threads ⟨t, ht⟩).th, K.giBar.instr, K.giBar.site⟩ ∧
            PureThreadInv L c ⟨t, ht⟩ M₀ Mem.empty tr1 ((g.ctas c).threads ⟨t, ht⟩).th ∧
            tr1.NoShLoad ∧
            (∀ M_sh', Phase1Cont L c.val t M₀ M_sh' tr1 K.r1.divs K.r1.shReads K.r1.globWrites k1) ∧
            (∀ (hact : t < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (j : Fin 4),
              shWrittenLane sf c (ctx_gy_lt C c) ⟨t, ht⟩ hact j (g.ctas c).sh.shared) := by
        intro t w hls
        unfold SCTAConfig.laneState at hls
        split at hls
        · rename_i ht; dsimp only at hls
          split at hls
          · cases hls
          · cases hcont : ((g.cta c).threads ⟨t, ht⟩).cont with
            | nil => rw [hcont] at hls; cases hls
            | cons st0 rest =>
              cases st0 with
              | skip | seq _ _ | ite _ _ _ | doWhile _ _ => rw [hcont] at hls; cases hls
              | instr gi =>
                rw [hcont] at hls; dsimp only at hls; split at hls
                · rename_i hcond; injection hls with hw; subst hw
                  obtain ⟨hrun, hcoll, _⟩ := hcond
                  rcases hc.mode with ⟨_, _, hth⟩ | ⟨_, hsh_ready, hth⟩
                  · rcases hth ⟨t, ht⟩ with ⟨tr, rr, rw, hp, hns, hpre, hrr, hrw, hlanes⟩ | ⟨hat, _⟩
                    · by_cases hbar : ∃ k1, ((g.cta c).threads ⟨t, ht⟩).cont = .instr K.giBar :: k1
                      · obtain ⟨k1, hk1⟩ := hbar
                        rw [hcont] at hk1; injection hk1 with hgi_eq hk1_eq; injection hgi_eq with hgi_eq
                        subst hgi_eq; subst hk1_eq
                        dsimp only [SGridConfig.cta] at hcont; rw [hcont] at hpre
                        cases hpre with
                        | @atBar _ tr1 _ hext hp1 =>
                          refine ⟨ht, tr1, rest, hrun, hcont, rfl, hp.of_extends hext,
                            TRegs.noShLoad_of_extends hext hns, hp1, fun hact j => ?_⟩
                          rcases hlanes hact j with ⟨_, hmem, _⟩ | hwr
                          · cases hmem
                          · exact hwr
                        | cons0 hs _ _ _ =>
                          -- `execPhase0` returns `none` for `.bar`!
                          have hbar_none : ∀ gd, execPhase0 gd tr (.instr K.giBar) = none := by
                            intro gd
                            have hg := K.hbarG; have hi := K.hbarI
                            cases hgi : K.giBar with
                            | mk grd ins f3 f4 f5 f6 =>
                              simp only [hgi] at hg hi; subst hg; subst hi
                              simp [execPhase0, stepPureInstr]
                          rw [hbar_none] at hs; cases hs
                      · have hreads' : ∀ p ∈ rr,
                            p.1.eval L c.val t M₀ Mem.empty = tvGuard0.eval L c.val t M₀ Mem.empty ∧
                            p.2.eval L c.val t M₀ Mem.empty = tvSfAddr.eval L c.val t M₀ Mem.empty := fun p hp' =>
                          ⟨TVal.eval_eqComm (K.hr0 p (hrr p hp')).1, TVal.eval_eqComm (K.hr0 p (hrr p hp')).2⟩
                        have hwrites' : ∀ p ∈ rw,
                            p.1.eval L c.val t M₀ Mem.empty = tvGuard0.eval L c.val t M₀ Mem.empty ∧
                            ∃ j : Fin 4,
                              p.2.1.eval L c.val t M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val t M₀ Mem.empty ∧
                              p.2.2.eval L c.val t M₀ Mem.empty = (TVal.globLoad (tvSfAddrLane j.val)).eval L c.val t M₀ Mem.empty := fun p hp' => by
                          obtain ⟨h1, j, h2, h3⟩ := K.hw0 p (hrw p hp')
                          exact ⟨TVal.eval_eqComm h1, j, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
                        have hstep := (preBarCont_step C (sh := (g.cta c).sh) hpre hp hns hreads' hwrites'
                          hinv.gl_sf hc.mbar hc.sh_disj hc.sh_le8 hbar).1
                        dsimp only [SGridConfig.cta] at hcont
                        rw [hcont] at hstep; dsimp only [headNotCollective] at hstep; rw [hstep] at hcoll; simp at hcoll
                    · dsimp only [SGridConfig.cta] at hrun; rw [hat] at hrun; cases hrun
                  · rcases hth ⟨t, ht⟩ with ⟨tr, rd, rr, rw, hp, hp1, hrd, hrr, hrw, _⟩ | ⟨hex, _⟩
                    · have hdivs' : ∀ d ∈ rd, d.eval L c.val t M₀ (g.cta c).sh.shared =
                          some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := fun d hd => by
                        rw [TVal.eval_eqComm (K.hdivs d (hrd d hd)), eval_tvMTile16 C _ c ⟨t, ht⟩]
                      have hreads' : ∀ p ∈ rr, ∃ s : Fin 4,
                          p.1.eval L c.val t M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t M₀ (g.cta c).sh.shared ∧
                          p.2.eval L c.val t M₀ (g.cta c).sh.shared = (tvShRd s.val).eval L c.val t M₀ (g.cta c).sh.shared := fun p hp' => by
                        obtain ⟨s, h1, h2⟩ := K.hr1 p (hrr p hp')
                        exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2⟩
                      have hwrites' : ∀ p ∈ rw, ∃ s : Fin 4,
                          p.1.eval L c.val t M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t M₀ (g.cta c).sh.shared ∧
                          p.2.1.eval L c.val t M₀ (g.cta c).sh.shared = (tvOutAddr s.val).eval L c.val t M₀ (g.cta c).sh.shared ∧
                          p.2.2.eval L c.val t M₀ (g.cta c).sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val t M₀ (g.cta c).sh.shared := fun p hp' => by
                        obtain ⟨s, h1, h2, h3⟩ := K.hw1 p (hrw p hp')
                        exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
                      have hstep := (phase1Cont_step C (sh := (g.cta c).sh) hp1 hp hsh_ready hdivs' hreads' hwrites'
                        hc.mbar hinv.gl_disj hinv.gl_le8 hinv.gl_sf_disj hinv.gl_sf).1
                      dsimp only [SGridConfig.cta] at hcont
                      rw [hcont] at hstep; dsimp only [headNotCollective] at hstep; rw [hstep] at hcoll; simp at hcoll
                    · dsimp only [SGridConfig.cta] at hrun; rw [hex] at hrun; cases hrun
                · cases hls
        · cases hls
      cases hls0 : (g.cta c).laneState t₀ with
      | absent | exited | busy =>
        have := group_of_not_waiting (g.cta c).laneState t₀ (by simp [hls0])
        rw [this] at hgrp; cases hgrp
      | waiting w₀ =>
        obtain ⟨ht0, _, _, _, _, hw0_eq, _, _, _, _⟩ := hwait_atBar t₀ w₀ hls0
        -- Must be in `CTAPreBar` (in `CTAPostBar`, `hwait_atBar` already ruled out waiting!)
        rcases hc.mode with ⟨hbar_cnt, hbar_w, hth⟩ | ⟨_, hsh_ready, hth⟩
        · -- Unpack `group` on `w₀` (`.bar true (.imm 0) none`): all 32 lanes of warp `base = t₀ / 32 * 32`!
          set base := t₀ / 32 * 32
          have hbase_lt : base + 32 ≤ 512 := by omega
          have hno_abs : ∀ t ∈ (List.range 32).map (base + ·), ¬ ((g.cta c).laneState t matches .absent) := by
            intro t ht; rcases List.mem_map.mp ht with ⟨l, hl, rfl⟩
            have hl32 := List.mem_range.mp hl
            exact laneState_not_absent (by omega)
          have hno_ex : ∀ t ∈ (List.range 32).map (base + ·), ¬ ((g.cta c).laneState t matches .exited) := by
            intro t ht; rcases List.mem_map.mp ht with ⟨l, hl, rfl⟩
            have hl32 := List.mem_range.mp hl
            have hlt : base + l < 512 := by omega
            apply laneState_not_exited hlt
            rcases hth ⟨base + l, hlt⟩ with ⟨_, _, _, hp, _, hpre, _, _, _⟩ | ⟨hat, _, _, _, hp1, _⟩
            · have hne := preBarCont_ne_nil hpre
              simp [SGridConfig.cta, hp.running, List.isEmpty_iff, hne]
            · have hne := phase1Cont_ne_nil (hp1 Mem.empty)
              simp [SGridConfig.cta, hat, List.isEmpty_iff, hne]
          have hfilt1 : ((List.range 32).map (t₀ / 32 * 32 + ·)).filter (fun t => !((g.cta c).laneState t matches .absent)) =
              (List.range 32).map (t₀ / 32 * 32 + ·) :=
            List.filter_eq_self.mpr (fun t ht => by simp [hno_abs t ht])
          have hfilt2 : ((List.range 32).map (t₀ / 32 * 32 + ·)).filter (fun t => !((g.cta c).laneState t matches .exited)) =
              (List.range 32).map (t₀ / 32 * 32 + ·) :=
            List.filter_eq_self.mpr (fun t ht => by simp [hno_ex t ht])
          have hws_map : ((List.range 32).map (base + ·)).mapM (fun t => match (g.cta c).laneState t with
              | .waiting w => if w.inst = K.giBar.site then some (t, w) else none
              | _ => none) = some ws := by
            have h1 := group_bar_eq hls0 (by rw [hw0_eq]; exact K.hbarI) hgrp
            rw [hfilt1, hfilt2, hw0_eq] at h1
            exact h1
          · have hall_lane_wait : ∀ l < 32,
                ∃ (w_l : Waiting 𝕜), (g.cta c).laneState (base + l) = .waiting w_l ∧
                  w_l.inst = K.giBar.site ∧ (base + l, w_l) ∈ ws := by
              have hgen : ∀ {ls : List Nat} {res : List (Nat × Waiting 𝕜)},
                  ls.mapM (fun t => match (g.cta c).laneState t with
                    | .waiting w => if w.inst = K.giBar.site then some (t, w) else none
                    | _ => none) = some res →
                  ∀ t ∈ ls, ∃ w, (g.cta c).laneState t = .waiting w ∧ w.inst = K.giBar.site ∧ (t, w) ∈ res := by
                intro ls
                induction ls with
                | nil => intro _ _ _ ht; cases ht
                | cons a tl ihtl =>
                  intro res hm t ht
                  simp only [List.mapM_cons, bind, Option.bind_eq_bind, Option.bind_eq_some_iff] at hm
                  obtain ⟨y, hy, rs, hrs, hres⟩ := hm
                  simp only [pure, Option.pure_def, Option.some.injEq] at hres; subst hres
                  rcases List.mem_cons.mp ht with rfl | htl
                  · cases hla : (g.cta c).laneState t with
                    | absent | exited | busy => rw [hla] at hy; cases hy
                    | waiting wa =>
                      rw [hla] at hy; dsimp only at hy; split_ifs at hy with hinst
                      injection hy with hy; subst hy
                      exact ⟨wa, rfl, hinst, List.mem_cons_self⟩
                  · obtain ⟨w, hw1, hw2, hw3⟩ := ihtl hrs t htl
                    exact ⟨w, hw1, hw2, List.mem_cons_of_mem _ hw3⟩
              intro l hl
              exact hgen hws_map (base + l) (List.mem_map.mpr ⟨l, List.mem_range.mpr hl, rfl⟩)
            have hws_eq : ws = (List.range 32).map (fun l =>
                (base + l, ⟨((g.ctas c).threads ⟨base + l % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)) := by
              have hmap_aux : ((List.range 32).map (base + ·)).mapM (fun t => match (g.cta c).laneState t with
                  | .waiting w => if w.inst = K.giBar.site then some (t, w) else none
                  | _ => none) =
                  some ((List.range 32).map fun l =>
                    (base + l, ⟨((g.ctas c).threads ⟨base + l % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)) := by
                rw [List.mapM_map]
                apply mapM_range_some
                intro l hl
                have hmod : l % 32 = l := Nat.mod_eq_of_lt hl
                obtain ⟨w_l, hls_l, _, _⟩ := hall_lane_wait l hl
                obtain ⟨_, _, _, _, _, hw_eq, _, _, _, _⟩ := hwait_atBar (base + l) w_l hls_l
                simp [Function.comp, hls_l, hw_eq, hmod]
              rw [hmap_aux] at hws_map; injection hws_map with h; exact h.symm
            -- Now evaluate `execWarp (L.cta c) ws (g.cta c).sh = .ok (ths, sh')`!
            have hexw_exact : ths = (List.range 32).map (fun l =>
                (base + l, { ((g.ctas c).threads ⟨base + l % 32, by omega⟩).th with status := .atBar ⟨0, by decide⟩ })) ∧
                sh' = { (g.cta c).sh with
                  bars := upd (g.cta c).sh.bars (0, ⟨0, by decide⟩)
                    ({ warps := ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps ++ [t₀ / 32], count := none } : BarRound) } := by
              have hws_cons : ws = (base + 0, ⟨((g.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩) ::
                  ((List.range 31).map fun l => (base + (l + 1), ⟨((g.ctas c).threads ⟨base + (l + 1) % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)) := by
                have hr32 : List.range 32 = 0 :: (List.range 31).map Nat.succ := rfl
                rw [hws_eq, hr32, List.map_cons, List.map_map]; rfl
              have heval := execWarp_bar0 (L_cta := L.cta c.val) (sh := (g.cta c).sh)
                (t₀ := base + 0)
                (w₀ := ⟨((g.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)
                (tail := (List.range 31).map fun l => (base + (l + 1), ⟨((g.ctas c).threads ⟨base + (l + 1) % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩))
                (hrank0 (base + 0)) hbar_cnt
                (fun x hx => by rw [← hws_cons, hws_eq] at hx; rcases List.mem_map.mp hx with ⟨_, _, rfl⟩; exact K.hbarI)
                (fun x hx => by
                  rw [← hws_cons, hws_eq] at hx; rcases List.mem_map.mp hx with ⟨l, hl, rfl⟩
                  have hl32 := List.mem_range.mp hl
                  obtain ⟨w_l, hls_l, _, _⟩ := hall_lane_wait l hl32
                  obtain ⟨_, _, _, _, _, _, hp_l, _, _, _⟩ := hwait_atBar (base + l) w_l hls_l
                  simpa [Nat.mod_eq_of_lt hl32] using hp_l.wg)
                (fun x hx => by
                  rw [← hws_cons, hws_eq] at hx; rcases List.mem_map.mp hx with ⟨l, hl, rfl⟩
                  have hl32 := List.mem_range.mp hl
                  obtain ⟨w_l, hls_l, _, _⟩ := hall_lane_wait l hl32
                  obtain ⟨_, _, _, _, _, _, hp_l, _, _, _⟩ := hwait_atBar (base + l) w_l hls_l
                  simpa [Nat.mod_eq_of_lt hl32] using hp_l.tc)
              rw [← hws_cons] at heval
              rw [heval] at hexw
              injection hexw with hpair; obtain ⟨hths_eq, hsh'_eq⟩ := Prod.mk.inj hpair
              have hdiv_base : (base + 0) / 32 = t₀ / 32 := by simp only [base]; omega
              refine ⟨?_, ?_⟩
              · rw [← hths_eq, hws_eq, List.map_map]; rfl
              · rw [← hsh'_eq, hdiv_base]; rfl
            obtain ⟨hths_eq, hsh'_eq⟩ := hexw_exact
            have hgl_same : sh'.global = g.global := by rw [hsh'_eq]; rfl
            refine ⟨by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_same] using hinv.gl_disj,
                    by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_same] using hinv.gl_le8,
                    by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_same] using hinv.gl_sf_disj,
                    by simpa [SGridConfig.setPhase, SGridConfig.set, hgl_same] using hinv.gl_sf,
                    fun c' => ?_⟩
            by_cases hcc : c' = c
            · subst c'
              simp only [SGridConfig.setPhase, SGridConfig.set, upd_eq, hgl_same]
              refine ⟨by simp, by rw [hsh'_eq]; exact hc.inflight,
                fun p => by rw [hsh'_eq]; exact hc.mbar p,
                by rw [hsh'_eq]; exact hc.clusterWarps,
                by rw [hsh'_eq]; exact hc.sh_disj,
                by rw [hsh'_eq]; exact hc.sh_le8,
                fun key hkey => by rw [hsh'_eq]; dsimp only [SGridConfig.cta, CTAShared.toCTALocal]; rw [upd_ne _ _ _ hkey]; exact hc.bars_other key hkey,
                Or.inl ⟨by rw [hsh'_eq]; simp [SGridConfig.cta, CTAShared.toCTALocal, upd_eq], fun w hw i' hi' => ?_, fun i' => ?_⟩⟩
              · rw [hsh'_eq] at hw; simp only [SGridConfig.cta, CTAShared.toCTALocal, upd_eq, List.mem_append, List.mem_singleton] at hw
                simp only [hths_eq, lookup_map_range]
                rcases hw with hw_old | rfl
                · by_cases hin : base ≤ i'.val ∧ i'.val < base + 32
                  · simp [hin]
                  · simp only [hin, ↓reduceIte]; exact hbar_w w hw_old i' hi'
                · have hin : base ≤ i'.val ∧ i'.val < base + 32 := by simp only [base]; omega
                  simp [hin]
              · simp only [hths_eq, lookup_map_range]
                by_cases hin : base ≤ i'.val ∧ i'.val < base + 32
                · simp only [hin, and_self, ↓reduceIte]
                  obtain ⟨w_l, hls_l, _, _⟩ := hall_lane_wait (i'.val - base) (by omega)
                  have hi_eq : base + (i'.val - base) = i'.val := by omega
                  rw [hi_eq] at hls_l
                  obtain ⟨_, tr1, k1, hrun_i, hcont_i, _, hp_i, hns_i, hp1_i, hlanes_i⟩ := hwait_atBar i'.val w_l hls_l
                  have hmod_i : (i'.val - base) % 32 = i'.val - base := Nat.mod_eq_of_lt (by omega)
                  have hfin_eq : (⟨base + (i'.val - base) % 32, by omega⟩ : Fin 512) = i' := Fin.ext (by dsimp only; rw [hmod_i]; omega)
                  right
                  refine ⟨rfl, tr1, ?_, hns_i, ?_, fun hact j => ?_⟩
                  · simp only [hfin_eq]
                    have hth_eq : { { ((g.ctas c).threads i').th with status := Status.atBar ⟨0, by decide⟩ } with status := .running } =
                        ((g.ctas c).threads i').th := by
                      cases hth_c : ((g.ctas c).threads i').th
                      simp only [hth_c] at hrun_i; subst hrun_i; rfl
                    rw [hth_eq]; exact hp_i
                  · intro M_sh'
                    change Phase1Cont L c.val i'.val M₀ M_sh' tr1 K.r1.divs K.r1.shReads K.r1.globWrites ((g.cta c).threads i').cont.tail
                    dsimp only [SGridConfig.cta]; rw [hcont_i]; exact hp1_i M_sh'
                  · rw [hsh'_eq]; exact hlanes_i hact j
                · simp only [hin, ↓reduceIte]
                  rw [hsh'_eq]; exact hth i'
            · simp only [SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc, hgl_same]
              exact hinv.ctas c'
        · -- Impossible in `CTAPostBar`!
          rcases hth ⟨t₀, ht0⟩ with ⟨tr, rd, rr, rw, hp, hp1, hrd, hrr, hrw, _⟩ | ⟨hex, _⟩
          · obtain ⟨_, _, _, hrun, hcont, _, _, _, _, _⟩ := hwait_atBar t₀ w₀ hls0
            have hdivs' : ∀ d ∈ rd, d.eval L c.val t₀ M₀ (g.cta c).sh.shared =
                some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := fun d hd => by
              rw [TVal.eval_eqComm (K.hdivs d (hrd d hd)), eval_tvMTile16 C _ c ⟨t₀, ht0⟩]
            have hreads' : ∀ p ∈ rr, ∃ s : Fin 4,
                p.1.eval L c.val t₀ M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t₀ M₀ (g.cta c).sh.shared ∧
                p.2.eval L c.val t₀ M₀ (g.cta c).sh.shared = (tvShRd s.val).eval L c.val t₀ M₀ (g.cta c).sh.shared := fun p hp' => by
              obtain ⟨s, h1, h2⟩ := K.hr1 p (hrr p hp')
              exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2⟩
            have hwrites' : ∀ p ∈ rw, ∃ s : Fin 4,
                p.1.eval L c.val t₀ M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val t₀ M₀ (g.cta c).sh.shared ∧
                p.2.1.eval L c.val t₀ M₀ (g.cta c).sh.shared = (tvOutAddr s.val).eval L c.val t₀ M₀ (g.cta c).sh.shared ∧
                p.2.2.eval L c.val t₀ M₀ (g.cta c).sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val t₀ M₀ (g.cta c).sh.shared := fun p hp' => by
              obtain ⟨s, h1, h2, h3⟩ := K.hw1 p (hrw p hp')
              exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
            have hstep := (phase1Cont_step C (sh := (g.cta c).sh) hp1 hp hsh_ready hdivs' hreads' hwrites'
              hc.mbar hinv.gl_disj hinv.gl_le8 hinv.gl_sf_disj hinv.gl_sf).1
            rw [hcont] at hstep; dsimp only [headNotCollective] at hstep; rw [K.hbarI] at hstep; simp [Instr.collective?] at hstep
          · obtain ⟨_, _, _, hrun, _, _, _, _, _, _⟩ := hwait_atBar t₀ w₀ hls0
            rw [hex] at hrun; cases hrun

/-- **Arbitrary-Interleaving Multi-CTA Soundness**: for EVERY reachable finished grid state `g_f`,
    every output cell `(g, m, k)` holds `sf g m k` as `.w32`/`.fp32`! -/
private theorem sgrid_transpose_post_sound {body : Stmt} (hchk : checkTransposeFp32 body = true)
    (regs : Fin L.nctaid.size → Fin 512 → RegFile 𝕜)
    {g_f : SGridConfig 𝕜 L.nctaid.size 512}
    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)
    (hfin : g_f.Finished) :
    ∀ (g : Fin G) (m : Fin MN) (k : Fin 32),
      g_f.global.rd (outCellAddr outBase MN g.val m.val k.val) =
        some ⟨.w32, .num .fp32 (sf g m k : ExtReal 𝕜)⟩ := by
  obtain ⟨K⟩ := checkTransposeFp32_unpack hchk
  have hinv_f : GridTransposeInv C K g_f := by
    have h0 := gridTransposeInv_init C K regs
    clear hfin
    induction hrun with
    | refl => exact h0
    | tail _ hstep ih => exact gridTransposeInv_step C ih hstep
  apply out_surjective C
  intro c i s hact
  have hc := hinv_f.ctas c
  have hex_i := hfin c i hc.phase_ne
  rcases hc.mode with ⟨_, _, hth⟩ | ⟨_, _, hth⟩
  · rcases hth i with ⟨_, _, _, hp, _, hpre, _, _, _⟩ | ⟨hat, _, _, _, hp1, _⟩
    · rcases hex_i with h1 | h2
      · dsimp only [SGridConfig.cta] at h1; rw [hp.running] at h1; cases h1
      · exact absurd h2 (preBarCont_ne_nil hpre)
    · rcases hex_i with h1 | h2
      · dsimp only [SGridConfig.cta] at h1; rw [hat] at h1; cases h1
      · exact absurd h2 (phase1Cont_ne_nil (hp1 Mem.empty))
  · rcases hth i with ⟨_, _, _, _, hp, hp1, _, _, _, _⟩ | ⟨_, houts⟩
    · rcases hex_i with h1 | h2
      · dsimp only [SGridConfig.cta] at h1; rw [hp.running] at h1; cases h1
      · exact absurd h2 (phase1Cont_ne_nil hp1)
    · exact houts s hact

/-- **Operational Multi-CTA Termination across `bar.sync 0`**:
    Explicitly constructs a finite `SGridStep*` trace (`SCTAStep.thread` for Phase 0 →
    16 × `SCTAStep.warp` + `SCTAStep.barFire (0, 0)` → `SCTAStep.thread` for Phase 1)
    from `SGridConfig.init body L regs M₀` to a finished grid state `g_f`! -/
private theorem sgrid_transpose_terminates {body : Stmt} (hchk : checkTransposeFp32 body = true)
    (regs : Fin L.nctaid.size → Fin 512 → RegFile 𝕜) :
    ∃ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished := by
  obtain ⟨K⟩ := checkTransposeFp32_unpack hchk
  have hrank0 : ∀ (c : Fin L.nctaid.size) (t : Nat), (L.cta c.val).rankOf t = 0 := fun c t =>
    Launch.rankOf_of_single (by simp [Launch.cta, C.cluster, Dim3.size]) t
  -- Helper 1: advance a single thread `(c, i)` in Phase 0 until it reaches `.instr K.giBar :: _`,
  -- leaving all other CTAs and all other threads of CTA `c` untouched!
  have run_thread_phase0 : ∀ (fuel : Nat) (c : Fin L.nctaid.size) (i : Fin 512)
      (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      contFuel ((g.ctas c).threads i).cont ≤ fuel →
      ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] →
      (∀ j : Fin 512, ThreadPreBarInv C K c j (g.ctas c).sh.shared ((g.ctas c).threads j)) →
      ((g.ctas c).threads i).th.status = .running →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        (∀ j ≠ i, (g'.ctas c).threads j = (g.ctas c).threads j) ∧
        ((g'.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] ∧
        (∀ j : Fin 512, ThreadPreBarInv C K c j (g'.ctas c).sh.shared ((g'.ctas c).threads j)) ∧
        ((g'.ctas c).threads i).th.status = .running ∧
        ∃ k1, ((g'.ctas c).threads i).cont = .instr K.giBar :: k1 := by
    intro fuel
    induction fuel with
    | zero =>
      intro c i g _ hfuel _ hpreAll hrun_i
      rcases hpreAll i with ⟨_, _, _, _, _, hpre, _, _, _⟩ | ⟨hat, _⟩
      · have hpos : 0 < contFuel ((g.ctas c).threads i).cont := by
          cases hcont : ((g.ctas c).threads i).cont with
          | nil => exact absurd hcont (preBarCont_ne_nil hpre)
          | cons s _ => cases s <;> simp [contFuel, stmtFuel]
        omega
      · rw [hrun_i] at hat; cases hat
    | succ m ih =>
      intro c i g hinv hfuel hbar0 hpreAll hrun_i
      by_cases hbar : ∃ k1, ((g.ctas c).threads i).cont = .instr K.giBar :: k1
      · exact ⟨g, .refl, hinv, fun _ _ => rfl, fun _ _ => rfl, hbar0, hpreAll, hrun_i, hbar⟩
      · have hc := hinv.ctas c
        rcases hpreAll i with ⟨tr, rr, rw, hp, hns, hpre, hrr, hrw, hlanes⟩ | ⟨hat, _⟩
        · have hreads' : ∀ p ∈ rr,
              p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
              p.2.eval L c.val i.val M₀ Mem.empty = tvSfAddr.eval L c.val i.val M₀ Mem.empty := fun p hp' =>
            ⟨TVal.eval_eqComm (K.hr0 p (hrr p hp')).1, TVal.eval_eqComm (K.hr0 p (hrr p hp')).2⟩
          have hwrites' : ∀ p ∈ rw,
              p.1.eval L c.val i.val M₀ Mem.empty = tvGuard0.eval L c.val i.val M₀ Mem.empty ∧
              ∃ j : Fin 4,
                p.2.1.eval L c.val i.val M₀ Mem.empty = (tvSmemAddrLane j.val).eval L c.val i.val M₀ Mem.empty ∧
                p.2.2.eval L c.val i.val M₀ Mem.empty = (TVal.globLoad (tvSfAddrLane j.val)).eval L c.val i.val M₀ Mem.empty := fun p hp' => by
            obtain ⟨h1, j, h2, h3⟩ := K.hw0 p (hrw p hp')
            exact ⟨TVal.eval_eqComm h1, j, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
          obtain ⟨_, th', sh', tr', rr', rw', k', hsex, hlt_fuel, hp', hns', hpre', hrr', hrw',
            _, hbars_eq, _, _, _, _, _, hsh_case⟩ :=
            preBarCont_step C (sh := (g.cta c).sh) hpre hp hns hreads' hwrites'
              hinv.gl_sf hc.mbar hc.sh_disj hc.sh_le8 hbar
          have hstep1 : SGridStep L g
              ((g.set c { threads := upd (g.cta c).threads i ⟨th', k'⟩, sh := sh' }).setPhase c .running) := by
            refine SGridStep.cta hc.phase_ne (SCTAStep.thread (i := i) ?_)
            simp only [SCTAConfig.step?, SGridConfig.cta, hp.running, ↓reduceIte]; exact hsex
          set g1 := (g.set c { threads := upd (g.cta c).threads i ⟨th', k'⟩, sh := sh' }).setPhase c .running
          have hinv1 := gridTransposeInv_step C hinv hstep1
          have hbar1 : ((g1.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] := by
            simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; rw [hbars_eq]; exact hbar0
          have hpreAll1 : ∀ j : Fin 512, ThreadPreBarInv C K c j (g1.ctas c).sh.shared ((g1.ctas c).threads j) := by
            intro j
            simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]
            by_cases hji : j = i
            · subst hji; rw [upd_eq]; left
              refine ⟨tr', rr', rw', hp', hns', hpre', fun p hp1 => hrr p (hrr' p hp1),
                fun p hp1 => hrw p (hrw' p hp1), fun hact l => ?_⟩
              rcases hsh_case with ⟨hsh_same, hkeep_rw⟩ | ⟨hact', l0, p0, hrw_eq, hp0_addr, hwr_l0, hpres_sh⟩
              · rw [hsh_same]
                rcases hlanes hact l with ⟨p, hpmem, hp1, hpa⟩ | hwr
                · exact Or.inl ⟨p, hkeep_rw p hpmem hp1, hp1, hpa⟩
                · exact Or.inr hwr
              · by_cases hll : l = l0
                · subst hll; exact Or.inr hwr_l0
                · rcases hlanes hact l with ⟨p, hpmem, hp1, hpa⟩ | hwr
                  · rw [hrw_eq] at hpmem
                    rcases List.mem_cons.mp hpmem with rfl | hptl
                    · rw [hp0_addr, eval_tvSmemAddrLane C Mem.empty c j l0,
                          eval_tvSmemAddrLane C Mem.empty c j l] at hpa
                      simp only [Option.some.injEq, Val.int.injEq, Nat.cast_inj] at hpa
                      exact absurd (Fin.ext (by omega)) hll
                    · exact Or.inl ⟨p, hptl, hp1, hpa⟩
                  · exact Or.inr (hpres_sh _ _ _ (by omega) (Or.inr (by intro heq; exact hll (Fin.ext (by omega)))) hwr)
            · rw [upd_ne _ _ _ hji]
              have hpres_lane : ∀ (hact' : j.val < min (MN - (L.nctaid.pos c.val).x * 64) 64 * 8) (l' : Fin 4),
                  shWrittenLane sf c (ctx_gy_lt C c) j hact' l' (g.ctas c).sh.shared →
                  shWrittenLane sf c (ctx_gy_lt C c) j hact' l' sh'.shared := by
                intro hact' l' hwr
                rcases hsh_case with ⟨hsh_same, _⟩ | ⟨_, l0, _, _, _, _, hpres_sh⟩
                · rw [hsh_same]; exact hwr
                · apply hpres_sh _ _ _ (by omega) _ hwr
                  by_contra heq; push Not at heq
                  exact hji (Fin.ext (by omega))
              rcases hpreAll j with ⟨tr2, rr2, rw2, hp2, hns2, hpre2, hrr2, hrw2, hlanes2⟩ | ⟨hat2, tr1, hp2, hns2, hp1_2, hlanes2⟩
              · left; refine ⟨tr2, rr2, rw2, hp2, hns2, hpre2, hrr2, hrw2, fun hact' l' => ?_⟩
                rcases hlanes2 hact' l' with h1 | h2
                · exact Or.inl h1
                · exact Or.inr (hpres_lane hact' l' h2)
              · right; exact ⟨hat2, tr1, hp2, hns2, hp1_2, fun hact' l' => hpres_lane hact' l' (hlanes2 hact' l')⟩
          have hrun1 : ((g1.ctas c).threads i).th.status = .running := by
            simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; exact hp'.running
          have hfuel1 : contFuel ((g1.ctas c).threads i).cont ≤ m := by
            simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; omega
          obtain ⟨g', hrun', hinv', hctas', hthrs', hbar', hpreAll', hrun_i', hk1'⟩ :=
            ih c i g1 hinv1 hfuel1 hbar1 hpreAll1 hrun1
          refine ⟨g', Relation.ReflTransGen.head hstep1 hrun', hinv',
            fun c' hcc => (hctas' c' hcc).trans (by simp [g1, SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc]),
            fun j hji => (hthrs' j hji).trans (by simp [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq, upd_ne _ _ _ hji, SGridConfig.cta]),
            hbar', hpreAll', hrun_i', hk1'⟩
        · rw [hrun_i] at hat; cases hat
  -- Helper 2: advance threads `0..n-1` of CTA `c` to `.instr K.giBar :: _`
  have run_prefix_phase0 : ∀ (n : Nat) (hn : n ≤ 512) (c : Fin L.nctaid.size)
      (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] →
      (∀ j : Fin 512, ThreadPreBarInv C K c j (g.ctas c).sh.shared ((g.ctas c).threads j)) →
      (∀ j : Fin 512, ((g.ctas c).threads j).th.status = .running) →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        ((g'.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] ∧
        (∀ j : Fin 512, ThreadPreBarInv C K c j (g'.ctas c).sh.shared ((g'.ctas c).threads j)) ∧
        (∀ j : Fin 512, ((g'.ctas c).threads j).th.status = .running) ∧
        (∀ j : Fin 512, j.val < n → ∃ k1, ((g'.ctas c).threads j).cont = .instr K.giBar :: k1) := by
    intro n
    induction n with
    | zero =>
      intro _ c g hinv hbar0 hpreAll hrunAll
      exact ⟨g, .refl, hinv, fun _ _ => rfl, hbar0, hpreAll, hrunAll, fun _ hj => by omega⟩
    | succ k ih =>
      intro hk c g hinv hbar0 hpreAll hrunAll
      obtain ⟨g1, hrun1, hinv1, hctas1, hbar1, hpreAll1, hrunAll1, hpref1⟩ :=
        ih (by omega) c g hinv hbar0 hpreAll hrunAll
      let i : Fin 512 := ⟨k, by omega⟩
      obtain ⟨g2, hrun2, hinv2, hctas2, hthrs2, hbar2, hpreAll2, hrun_i2, hbar_i2⟩ :=
        run_thread_phase0 (contFuel ((g1.ctas c).threads i).cont) c i g1 hinv1 (le_refl _) hbar1 hpreAll1 (hrunAll1 i)
      refine ⟨g2, hrun1.trans hrun2, hinv2,
        fun c' hcc => (hctas2 c' hcc).trans (hctas1 c' hcc),
        hbar2, hpreAll2, fun j => ?_, fun j hj => ?_⟩
      · by_cases hji : j = i
        · subst hji; exact hrun_i2
        · rw [hthrs2 j hji]; exact hrunAll1 j
      · by_cases hji : j = i
        · subst hji; exact hbar_i2
        · rw [hthrs2 j hji]; exact hpref1 j (by have : j.val ≠ k := fun heq => hji (Fin.ext heq); omega)
  -- Helper 3: arrive warps `0..w-1` of CTA `c` at `bar.sync 0` via `SCTAStep.warp`
  have run_warps_bar0 : ∀ (w : Nat) (hw : w ≤ 16) (c : Fin L.nctaid.size)
      (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] →
      (∀ j : Fin 512, ThreadPreBarInv C K c j (g.ctas c).sh.shared ((g.ctas c).threads j)) →
      (∀ j : Fin 512, ((g.ctas c).threads j).th.status = .running) →
      (∀ j : Fin 512, ∃ k1, ((g.ctas c).threads j).cont = .instr K.giBar :: k1) →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        ((g'.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = List.range w ∧
        ((g'.ctas c).sh.bars (0, ⟨0, by decide⟩)).count = none ∧
        (∀ j : Fin 512, j.val / 32 < w → ((g'.ctas c).threads j).th.status = .atBar ⟨0, by decide⟩) ∧
        (∀ j : Fin 512, w ≤ j.val / 32 →
          ((g'.ctas c).threads j).th.status = .running ∧
          ∃ k1, ((g'.ctas c).threads j).cont = .instr K.giBar :: k1) := by
    intro w
    induction w with
    | zero =>
      intro _ c g hinv hbar0 _ hrunAll hbarAll
      have hc := hinv.ctas c
      have hcnt : ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).count = none := by
        rcases hc.mode with ⟨hcnt', _, _⟩ | ⟨hemp, _, _⟩
        · exact hcnt'
        · rw [hemp]
      exact ⟨g, .refl, hinv, fun _ _ => rfl, hbar0, hcnt, fun _ hj => by omega,
        fun j _ => ⟨hrunAll j, hbarAll j⟩⟩
    | succ w ih =>
      intro hw c g hinv hbar0 hpreAll hrunAll hbarAll
      obtain ⟨g1, hrun1, hinv1, hctas1, hwarps1, hcnt1, hatBar1, hwait1⟩ :=
        ih (by omega) c g hinv hbar0 hpreAll hrunAll hbarAll
      have hc1 := hinv1.ctas c
      set base := w * 32
      have hbase_lt : base + 32 ≤ 512 := by simp only [base]; omega
      have hls_lane : ∀ (l : Nat) (hl : l < 32),
          (g1.cta c).laneState (base + l) =
            .waiting ⟨((g1.ctas c).threads ⟨base + l % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩ := by
        intro l hl
        have hlt : base + l < 512 := by omega
        have hmod : l % 32 = l := Nat.mod_eq_of_lt hl
        obtain ⟨hrun_l, k1, hcont_l⟩ := hwait1 ⟨base + l, hlt⟩ (by simp only [base]; omega)
        unfold SCTAConfig.laneState
        simp only [hlt, ↓reduceDIte, SGridConfig.cta, hrun_l, hcont_l, reduceCtorEq, List.isEmpty_cons,
          or_self, ↓reduceIte, K.hbarI, K.hbarG, Instr.collective?, Option.isSome_some, Option.all_none,
          and_self, hmod]
      have hno_abs : ∀ t ∈ (List.range 32).map (base + ·), ¬ ((g1.cta c).laneState t matches .absent) := by
        intro t ht; rcases List.mem_map.mp ht with ⟨l, hl, rfl⟩
        rw [hls_lane l (List.mem_range.mp hl)]; intro h; cases h
      have hno_ex : ∀ t ∈ (List.range 32).map (base + ·), ¬ ((g1.cta c).laneState t matches .exited) := by
        intro t ht; rcases List.mem_map.mp ht with ⟨l, hl, rfl⟩
        rw [hls_lane l (List.mem_range.mp hl)]; intro h; cases h
      let ws : List (Nat × Waiting 𝕜) := (List.range 32).map fun l =>
        (base + l, ⟨((g1.ctas c).threads ⟨base + l % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)
      have hgrp : group (g1.cta c).laneState base = .ok (some ws) := by
        have hbase_div : base / 32 * 32 = base := by simp only [base]; omega
        apply group_bar_mk
          (w₀ := ⟨((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)
          (by simpa using hls_lane 0 (by decide)) K.hbarI
        · rw [hbase_div]; exact hno_abs
        · rw [hbase_div]; exact hno_ex
        · rw [hbase_div]; rw [List.any_eq_false]; intro t ht; rcases List.mem_map.mp ht with ⟨l, hl, rfl⟩
          rw [hls_lane l (List.mem_range.mp hl)]; simp
        · rw [hbase_div, List.mapM_map]
          apply mapM_range_some
          intro l hl; simp [Function.comp, hls_lane l hl]
      have hearly : (g1.cta c).early (L.cta c.val) ws = false := by
        unfold SCTAConfig.early
        have hws_cons : ws = (base + 0, ⟨((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩) ::
            ((List.range 31).map fun l => (base + (l + 1), ⟨((g1.ctas c).threads ⟨base + (l + 1) % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)) := by
          have hr32 : List.range 32 = 0 :: (List.range 31).map Nat.succ := rfl
          simp only [ws]; rw [hr32, List.map_cons, List.map_map]; rfl
        have hhead : ws.head? = some (base + 0, ⟨((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩) := by
          rw [hws_cons]; rfl
        have hbarId : (Waiting.mk ((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th K.giBar.instr K.giBar.site).barId? =
            some ⟨0, by decide⟩ := by
          simp [Waiting.barId?, K.hbarI, Thread.int?, Thread.eval, Val.bits?]
        rw [hhead, Option.bind_some]; dsimp only; rw [hbarId]; dsimp only; rw [hrank0 c (base + 0)]
        unfold SCTAConfig.barDone; dsimp only
        have hwarps1' : ((g1.cta c).sh.bars (0, ⟨0, by decide⟩)).warps = List.range w := hwarps1
        have hcnt1' : ((g1.cta c).sh.bars (0, ⟨0, by decide⟩)).count = none := hcnt1
        rw [hwarps1', hcnt1']
        have hall_false : ((List.finRange 512).all fun j =>
            (L.cta c.val).rankOf j.val ≠ 0 || decide ((g1.cta c).exited j) || (List.range w).contains (j.val / 32)) = false := by
          rw [List.all_eq_false]
          refine ⟨⟨base, by omega⟩, List.mem_finRange _, ?_⟩
          obtain ⟨hrun_b, k1, hcont_b⟩ := hwait1 ⟨base, by omega⟩ (by change w ≤ base / 32; simp only [base]; omega)
          have hnot_ex : ¬ (g1.cta c).exited ⟨base, by omega⟩ := by
            rintro (h1 | h2)
            · dsimp only [SGridConfig.cta] at h1; rw [hrun_b] at h1; cases h1
            · dsimp only [SGridConfig.cta] at h2; rw [hcont_b] at h2; cases h2
          have hnot_in : ((List.range w).contains (base / 32)) = false := by
            rw [Bool.eq_false_iff]; intro hm
            have := List.mem_range.mp (List.elem_iff.mp hm)
            simp only [base] at this; omega
          simp [hrank0 c base, hnot_ex, hnot_in]; simp only [base]; omega
        dsimp only; rw [hall_false, Bool.and_false]
      let ths : List (Nat × Thread 𝕜) := (List.range 32).map fun l =>
        (base + l, { ((g1.ctas c).threads ⟨base + l % 32, by omega⟩).th with status := .atBar ⟨0, by decide⟩ })
      let sh' : CTAShared 𝕜 := { (g1.cta c).sh with
        bars := upd (g1.cta c).sh.bars (0, ⟨0, by decide⟩)
          ({ warps := List.range (w + 1), count := none } : BarRound) }
      have hwg_tc : ∀ (l : Nat) (hl : l < 32),
          ((g1.ctas c).threads ⟨base + l % 32, by omega⟩).th.wg = {} ∧
          ((g1.ctas c).threads ⟨base + l % 32, by omega⟩).th.tc = {} := by
        intro l hl
        have hlt : base + l % 32 < 512 := by omega
        obtain ⟨hrun_l, _, _⟩ := hwait1 ⟨base + l % 32, hlt⟩ (by simp only [base, Nat.mod_eq_of_lt hl]; omega)
        rcases hc1.mode with ⟨_, _, hth1⟩ | ⟨_, _, hth1⟩
        · rcases hth1 ⟨base + l % 32, hlt⟩ with ⟨_, _, _, hp_l, _, _, _, _, _⟩ | ⟨hat_l, _⟩
          · exact ⟨hp_l.wg, hp_l.tc⟩
          · rw [hrun_l] at hat_l; cases hat_l
        · rcases hth1 ⟨base + l % 32, hlt⟩ with ⟨_, _, _, _, hp_l, _, _, _, _, _⟩ | ⟨hex_l, _⟩
          · exact ⟨hp_l.wg, hp_l.tc⟩
          · rw [hrun_l] at hex_l; cases hex_l
      have hexw : execWarp (L.cta c.val) ws (g1.cta c).sh = .ok (ths, sh') := by
        have hws_cons : ws = (base + 0, ⟨((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩) ::
            ((List.range 31).map fun l => (base + (l + 1), ⟨((g1.ctas c).threads ⟨base + (l + 1) % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)) := by
          have hr32 : List.range 32 = 0 :: (List.range 31).map Nat.succ := rfl
          simp only [ws]; rw [hr32, List.map_cons, List.map_map]; rfl
        have heval := execWarp_bar0 (L_cta := L.cta c.val) (sh := (g1.cta c).sh)
          (t₀ := base + 0)
          (w₀ := ⟨((g1.ctas c).threads ⟨base + 0 % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩)
          (tail := (List.range 31).map fun l => (base + (l + 1), ⟨((g1.ctas c).threads ⟨base + (l + 1) % 32, by omega⟩).th, K.giBar.instr, K.giBar.site⟩))
          (hrank0 c (base + 0)) hcnt1
          (fun x hx => by rw [← hws_cons] at hx; rcases List.mem_map.mp hx with ⟨_, _, rfl⟩; exact K.hbarI)
          (fun x hx => by rw [← hws_cons] at hx; rcases List.mem_map.mp hx with ⟨l, hl, rfl⟩; exact (hwg_tc l (List.mem_range.mp hl)).1)
          (fun x hx => by rw [← hws_cons] at hx; rcases List.mem_map.mp hx with ⟨l, hl, rfl⟩; exact (hwg_tc l (List.mem_range.mp hl)).2)
        rw [← hws_cons] at heval
        rw [heval]
        have hdiv_base : (base + 0) / 32 = w := by simp only [base]; omega
        congr 1; ext1
        · simp only [ws, ths, List.map_map]; rfl
        · simp only [sh', SGridConfig.cta, hwarps1, hdiv_base, List.range_succ]
      have hstep_w : SGridStep L g1
          ((g1.set c { threads := fun i => match ths.lookup i.val with
                         | some th => { th := th, cont := ((g1.cta c).threads i).cont.tail }
                         | none => (g1.cta c).threads i
                       sh := sh' }).setPhase c .running) :=
        SGridStep.cta hc1.phase_ne (SCTAStep.warp hgrp hearly hexw)
      set g2 := (g1.set c { threads := fun i => match ths.lookup i.val with
                              | some th => { th := th, cont := ((g1.cta c).threads i).cont.tail }
                              | none => (g1.cta c).threads i
                            sh := sh' }).setPhase c .running
      have hinv2 := gridTransposeInv_step C hinv1 hstep_w
      refine ⟨g2, hrun1.trans (Relation.ReflTransGen.single hstep_w), hinv2,
        fun c' hcc => by simp only [g2, SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc]; exact hctas1 c' hcc,
        by simp [g2, SGridConfig.setPhase, SGridConfig.set, upd_eq, sh'],
        by simp [g2, SGridConfig.setPhase, SGridConfig.set, upd_eq, sh'],
        fun j hj => ?_, fun j hj => ?_⟩
      · simp only [g2, SGridConfig.setPhase, SGridConfig.set, upd_eq, ths, lookup_map_range]
        by_cases hin : base ≤ j.val ∧ j.val < base + 32
        · simp [hin]
        · simp only [hin, ↓reduceIte]
          exact hatBar1 j (by simp only [base] at hin; omega)
      · simp only [g2, SGridConfig.setPhase, SGridConfig.set, upd_eq, ths, lookup_map_range]
        have hout : ¬ (base ≤ j.val ∧ j.val < base + 32) := by simp only [base]; omega
        simp only [hout, ↓reduceIte]
        exact hwait1 j (by omega)
  -- Helper 4: advance a single thread `(c, i)` in Phase 1 until it exits!
  have run_thread_phase1 : ∀ (fuel : Nat) (c : Fin L.nctaid.size) (i : Fin 512)
      (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      contFuel ((g.ctas c).threads i).cont ≤ fuel →
      (SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g.ctas c).sh.shared ∧
       ∀ j : Fin 512, ThreadPostBarInv C K c j (g.ctas c).sh.shared g.global ((g.ctas c).threads j)) →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        (∀ j ≠ i, (g'.ctas c).threads j = (g.ctas c).threads j) ∧
        (SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g'.ctas c).sh.shared ∧
         ∀ j : Fin 512, ThreadPostBarInv C K c j (g'.ctas c).sh.shared g'.global ((g'.ctas c).threads j)) ∧
        ((g'.ctas c).threads i).th.status = .exited := by
    intro fuel
    induction fuel with
    | zero =>
      intro c i g hinv hfuel hpost
      rcases hpost.2 i with ⟨_, _, _, _, _, hp1, _, _, _, _⟩ | ⟨hex, _⟩
      · have hpos : 0 < contFuel ((g.ctas c).threads i).cont := by
          cases hcont : ((g.ctas c).threads i).cont with
          | nil => exact absurd hcont (phase1Cont_ne_nil hp1)
          | cons s _ => cases s <;> simp [contFuel, stmtFuel]
        omega
      · exact ⟨g, .refl, hinv, fun _ _ => rfl, fun _ _ => rfl, hpost, hex⟩
    | succ m ih =>
      intro c i g hinv hfuel hpost
      have hc := hinv.ctas c
      rcases hpost.2 i with ⟨tr, rd, rr, rw, hp, hp1, hrd, hrr, hrw, houts⟩ | ⟨hex, _⟩
      · have hdivs' : ∀ d ∈ rd, d.eval L c.val i.val M₀ (g.cta c).sh.shared =
            some (.int ((min (MN - (L.nctaid.pos c.val).x * 64) 64 : ℕ) : ℤ)) := fun d hd => by
          rw [TVal.eval_eqComm (K.hdivs d (hrd d hd)), eval_tvMTile16 C _ c i]
        have hreads' : ∀ p ∈ rr, ∃ s : Fin 4,
            p.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
            p.2.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvShRd s.val).eval L c.val i.val M₀ (g.cta c).sh.shared := fun p hp' => by
          obtain ⟨s, h1, h2⟩ := K.hr1 p (hrr p hp')
          exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2⟩
        have hwrites' : ∀ p ∈ rw, ∃ s : Fin 4,
            p.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvStageGuard s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
            p.2.1.eval L c.val i.val M₀ (g.cta c).sh.shared = (tvOutAddr s.val).eval L c.val i.val M₀ (g.cta c).sh.shared ∧
            p.2.2.eval L c.val i.val M₀ (g.cta c).sh.shared = (TVal.shLoad (tvShRd s.val)).eval L c.val i.val M₀ (g.cta c).sh.shared := fun p hp' => by
          obtain ⟨s, h1, h2, h3⟩ := K.hw1 p (hrw p hp')
          exact ⟨s, TVal.eval_eqComm h1, TVal.eval_eqComm h2, TVal.eval_eqComm h3⟩
        obtain ⟨_, th', sh', k', hsex, hlt_fuel, hsh_eq, _, _, _, _, _, _, _, _, hres⟩ :=
          phase1Cont_step C (sh := (g.cta c).sh) hp1 hp hpost.1 hdivs' hreads' hwrites'
            hc.mbar hinv.gl_disj hinv.gl_le8 hinv.gl_sf_disj hinv.gl_sf
        have hstep1 : SGridStep L g
            ((g.set c { threads := upd (g.cta c).threads i ⟨th', k'⟩, sh := sh' }).setPhase c .running) := by
          refine SGridStep.cta hc.phase_ne (SCTAStep.thread (i := i) ?_)
          simp only [SCTAConfig.step?, SGridConfig.cta, hp.running, ↓reduceIte]; exact hsex
        set g1 := (g.set c { threads := upd (g.cta c).threads i ⟨th', k'⟩, sh := sh' }).setPhase c .running
        have hinv1 := gridTransposeInv_step C hinv hstep1
        have hpost1 : SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g1.ctas c).sh.shared ∧
            ∀ j : Fin 512, ThreadPostBarInv C K c j (g1.ctas c).sh.shared g1.global ((g1.ctas c).threads j) := by
          have hc1 := hinv1.ctas c
          rcases hc1.mode with ⟨_, _, hpre1⟩ | ⟨_, hsh1, hth1⟩
          · -- Cannot revert to `CTAPreBar` from `CTAPostBar` because `CTAStep.thread` doesn't change mode;
            -- even simpler: `hstep1` kept `sh'.shared = sh.shared` and `CTAPostBar` is already proven in `hinv1`?
            -- Wait: let's just check `hpost1` directly from `hres`!
            refine ⟨by simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; rw [hsh_eq]; exact hpost.1, fun j => ?_⟩
            simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; rw [hsh_eq]
            by_cases hji : j = i
            · subst hji; rw [upd_eq]
              rcases hres with ⟨hex', hgl_same, hno_act⟩ | ⟨tr', rd', rr', rw', hp', hp1', hrd', hrr', hrw', hgl_case⟩
              · right; refine ⟨hex', fun s hact => ?_⟩
                rw [hgl_same]
                rcases houts s hact with ⟨p, hpmem, hp1_eval, _⟩ | hwr
                · exact absurd hp1_eval (hno_act p hpmem)
                · exact hwr
              · left; refine ⟨tr', rd', rr', rw', hp', hp1',
                  fun d hd => hrd d (hrd' d hd), fun p hp2 => hrr p (hrr' p hp2),
                  fun p hp2 => hrw p (hrw' p hp2), fun s hact => ?_⟩
                rcases hgl_case with ⟨hgl_same, hkeep_rw⟩ | ⟨s0, hact0, p0, hrw_eq, hp0_addr, hwr_s0, hpres_gl⟩
                · rw [hgl_same]
                  rcases houts s hact with ⟨p, hpmem, hp1_eval, hpa⟩ | hwr
                  · exact Or.inl ⟨p, hkeep_rw p hpmem hp1_eval, hp1_eval, hpa⟩
                  · exact Or.inr hwr
                · by_cases hss : s = s0
                  · subst hss; exact Or.inr hwr_s0
                  · rcases houts s hact with ⟨p, hpmem, hp1_eval, hpa⟩ | hwr
                    · rw [hrw_eq] at hpmem
                      rcases List.mem_cons.mp hpmem with rfl | hptl
                      · dsimp only [SGridConfig.cta] at hp0_addr
                        rw [hp0_addr, eval_tvOutAddr C _ c j s0 hact0, eval_tvOutAddr C _ c j s hact] at hpa
                        simp only [Option.some.injEq, Val.int.injEq] at hpa
                        have hdiff := grid_out_coord_injective C hact hact0 (Or.inr (Or.inr hss))
                        have hbx := ctx_mStart_lt C c
                        set mStart := (L.nctaid.pos c.val).x * 64
                        set mTile := min (MN - mStart) 64
                        have hmt_pos : 0 < mTile := by simp only [mTile, mStart]; omega
                        have hm1 : mStart + (j.val + 512 * s.val) % mTile < MN := by
                          have := Nat.mod_lt (j.val + 512 * s.val) hmt_pos
                          have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                        have hm2 : mStart + (j.val + 512 * s0.val) % mTile < MN := by
                          have := Nat.mod_lt (j.val + 512 * s0.val) hmt_pos
                          have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                        have hk1 : (j.val + 512 * s.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact)
                        have hk2 : (j.val + 512 * s0.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact0)
                        have hdisj := outCellAddr_disjoint C.out0 hm1 hm2 hk1 hk2 hdiff
                        have heq_toNat : outCellAddr outBase MN (L.nctaid.pos c.val).y
                            (mStart + (j.val + 512 * s0.val) % mTile) ((j.val + 512 * s0.val) / mTile) =
                            outCellAddr outBase MN (L.nctaid.pos c.val).y
                            (mStart + (j.val + 512 * s.val) % mTile) ((j.val + 512 * s.val) / mTile) :=
                          congrArg Int.toNat hpa
                        rcases hdisj with h | h <;> (rw [heq_toNat] at h; exact absurd h (Nat.not_le_of_lt (Nat.lt_add_of_pos_right (by decide))))
                      · exact Or.inl ⟨p, hptl, hp1_eval, hpa⟩
                    · refine Or.inr ?_
                      unfold outWrittenStage at hwr ⊢
                      set mStart := (L.nctaid.pos c.val).x * 64
                      set mTile := min (MN - mStart) 64
                      have hbx := ctx_mStart_lt C c
                      have hmt_pos : 0 < mTile := by simp only [mTile, mStart]; omega
                      have hm1 : mStart + (j.val + 512 * s.val) % mTile < MN := by
                        have := Nat.mod_lt (j.val + 512 * s.val) hmt_pos
                        have : mTile ≤ MN - mStart := Nat.min_le_left _ _; omega
                      have hk1 : (j.val + 512 * s.val) / mTile < 32 := Nat.div_lt_of_lt_mul (show _ < mTile * 32 from hact)
                      have hdiff := grid_out_coord_injective C hact hact0 (Or.inr (Or.inr hss))
                      exact hpres_gl ⟨_, ctx_gy_lt C c⟩ ⟨_, hm1⟩ ⟨_, hk1⟩ _ hdiff hwr
            · rw [upd_ne _ _ _ hji]
              rcases hres with ⟨_, hgl_same, _⟩ | ⟨_, _, _, _, _, _, _, _, _, hgl_case⟩
              · rw [hgl_same]; exact hpost.2 j
              · rcases hgl_case with ⟨hgl_same, _⟩ | ⟨s0, hact0, _, _, _, _, hpres_gl⟩
                · rw [hgl_same]; exact hpost.2 j
                · exact threadPostBarInv_of_other_store C hact0 (Or.inr hji) hpres_gl (hpost.2 j)
          · exact ⟨hsh1, hth1⟩
        have hfuel1 : contFuel ((g1.ctas c).threads i).cont ≤ m := by
          simp only [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq]; omega
        obtain ⟨g', hrun', hinv', hctas', hthrs', hpost', hex'⟩ := ih c i g1 hinv1 hfuel1 hpost1
        refine ⟨g', Relation.ReflTransGen.head hstep1 hrun', hinv',
          fun c' hcc => (hctas' c' hcc).trans (by simp [g1, SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc]),
          fun j hji => (hthrs' j hji).trans (by simp [g1, SGridConfig.setPhase, SGridConfig.set, upd_eq, upd_ne _ _ _ hji, SGridConfig.cta]),
          hpost', hex'⟩
      · exact ⟨g, .refl, hinv, fun _ _ => rfl, fun _ _ => rfl, hpost, hex⟩
  -- Helper 5: advance threads `0..n-1` of CTA `c` in Phase 1 to `.exited`
  have run_prefix_phase1 : ∀ (n : Nat) (hn : n ≤ 512) (c : Fin L.nctaid.size)
      (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      (SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g.ctas c).sh.shared ∧
       ∀ j : Fin 512, ThreadPostBarInv C K c j (g.ctas c).sh.shared g.global ((g.ctas c).threads j)) →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        (SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g'.ctas c).sh.shared ∧
         ∀ j : Fin 512, ThreadPostBarInv C K c j (g'.ctas c).sh.shared g'.global ((g'.ctas c).threads j)) ∧
        (∀ j : Fin 512, j.val < n → ((g'.ctas c).threads j).th.status = .exited) := by
    intro n
    induction n with
    | zero =>
      intro _ c g hinv hpost
      exact ⟨g, .refl, hinv, fun _ _ => rfl, hpost, fun _ hj => by omega⟩
    | succ k ih =>
      intro hk c g hinv hpost
      obtain ⟨g1, hrun1, hinv1, hctas1, hpost1, hex1⟩ := ih (by omega) c g hinv hpost
      let i : Fin 512 := ⟨k, by omega⟩
      obtain ⟨g2, hrun2, hinv2, hctas2, hthrs2, hpost2, hex2⟩ :=
        run_thread_phase1 (contFuel ((g1.ctas c).threads i).cont) c i g1 hinv1 (le_refl _) hpost1
      refine ⟨g2, hrun1.trans hrun2, hinv2,
        fun c' hcc => (hctas2 c' hcc).trans (hctas1 c' hcc), hpost2, fun j hj => ?_⟩
      by_cases hjk : j.val < k
      · have hji : j ≠ i := fun heq => by have := congrArg Fin.val heq; simp only [i] at this; omega
        rw [hthrs2 j hji]; exact hex1 j hjk
      · have hjeq : j = i := Fin.ext (by simp only [i]; omega)
        subst hjeq; exact hex2
  -- Helper 6: finish a single CTA `c` from its initial PreBar state (`Phase 0 → 16 warps → barFire → Phase 1`)
  have run_cta_finish : ∀ (c : Fin L.nctaid.size) (g : SGridConfig 𝕜 L.nctaid.size 512),
      GridTransposeInv C K g →
      ((g.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] →
      (∀ j : Fin 512, ThreadPreBarInv C K c j (g.ctas c).sh.shared ((g.ctas c).threads j)) →
      (∀ j : Fin 512, ((g.ctas c).threads j).th.status = .running) →
      ∃ g', Relation.ReflTransGen (SGridStep L) g g' ∧ GridTransposeInv C K g' ∧
        (∀ c' ≠ c, g'.ctas c' = g.ctas c') ∧
        (∀ j : Fin 512, ((g'.ctas c).threads j).th.status = .exited) := by
    intro c g hinv hbar0 hpreAll hrunAll
    obtain ⟨g1, hrun1, hinv1, hctas1, hbar1, hpreAll1, hrunAll1, hbarAll1⟩ :=
      run_prefix_phase0 512 (le_refl _) c g hinv hbar0 hpreAll hrunAll
    obtain ⟨g2, hrun2, hinv2, hctas2, hwarps2, hcnt2, hatBar2, _⟩ :=
      run_warps_bar0 16 (le_refl _) c g1 hinv1 hbar1 hpreAll1 hrunAll1 (fun j => hbarAll1 j j.isLt)
    -- Fire `bar.sync 0` (`SCTAStep.barFire`)!
    have hc2 := hinv2.ctas c
    have hbd2 : (g2.cta c).barDone (L.cta c.val) (0, ⟨0, by decide⟩) = true := by
      unfold SCTAConfig.barDone
      dsimp only [SGridConfig.cta]
      rw [hwarps2, hcnt2]
      simp only [List.all_eq_true, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq]
      refine ⟨by decide, fun j _ => Or.inr ?_⟩
      exact List.elem_iff.mpr (List.mem_range.mpr (by have := j.isLt; omega))
    have hstep_bar : SGridStep L g2
        ((g2.set c ((g2.cta c).releaseBar (L.cta c.val) (0, ⟨0, by decide⟩))).setPhase c .running) :=
      SGridStep.cta hc2.phase_ne (SCTAStep.barFire hbd2)
    set g3 := (g2.set c ((g2.cta c).releaseBar (L.cta c.val) (0, ⟨0, by decide⟩))).setPhase c .running
    have hinv3 := gridTransposeInv_step C hinv2 hstep_bar
    have hpost3 : SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g3.ctas c).sh.shared ∧
        ∀ j : Fin 512, ThreadPostBarInv C K c j (g3.ctas c).sh.shared g3.global ((g3.ctas c).threads j) := by
      have hc3 := hinv3.ctas c
      rcases hc3.mode with ⟨_, _, hpre3⟩ | ⟨_, hsh3, hth3⟩
      · -- Wait: `releaseBar` ALREADY transitioned CTA `c` into `CTAPostBar`! Let's show `hpre3` is impossible?
        -- Even simpler: prove `hpost3` directly from `hc2.mode` + `hatBar2` (8 lines, zero case split)!
        rcases hc2.mode with ⟨_, _, hth2⟩ | ⟨hemp2, _, _⟩
        · have hsh_ready : SharedTileReady (sf := sf) c (ctx_gy_lt C c) (ctx_mStart_lt C c) (g2.ctas c).sh.shared := by
            apply sharedTileReady_of_lanes C (ctx_gy_lt C c) (ctx_mStart_lt C c)
            intro i hact j
            rcases hth2 i with ⟨_, _, _, hp, _, _, _, _, _⟩ | ⟨_, _, _, _, _, hlanes⟩
            · have := hatBar2 i (by have := i.isLt; omega); rw [hp.running] at this; cases this
            · exact hlanes hact j
          refine ⟨by simpa [g3, SGridConfig.setPhase, SGridConfig.set, SCTAConfig.releaseBar, SGridConfig.cta, CTAShared.toCTALocal, upd_eq] using hsh_ready, fun i => ?_⟩
          simp only [g3, SGridConfig.setPhase, SGridConfig.set, SCTAConfig.releaseBar, upd_eq]
          have hat := hatBar2 i (by have := i.isLt; omega)
          have hcond : ((g2.cta c).threads i).th.status = .atBar ⟨0, by decide⟩ ∧ (L.cta c.val).rankOf i.val = 0 :=
            ⟨hat, hrank0 c i.val⟩
          simp only [hcond, and_self, ↓reduceIte, SCTAConfig.setStatus]
          rcases hth2 i with ⟨_, _, _, hp, _, _, _, _, _⟩ | ⟨_, tr1, hp1, hns1, hcont1, _⟩
          · rw [hp.running] at hat; cases hat
          · left; refine ⟨tr1, K.r1.divs, K.r1.shReads, K.r1.globWrites,
              hp1.change_sh hns1, hcont1 (g2.ctas c).sh.shared,
              fun _ h => h, fun _ h => h, fun _ h => h, fun s hact => Or.inl ?_⟩
            obtain ⟨p, hp, hpg, hpa⟩ := K.hw1_ex s
            refine ⟨p, hp, ?_, TVal.eval_eqComm hpa⟩
            rw [TVal.eval_eqComm hpg, eval_tvStageGuard C _ c i s]; split_ifs; rfl
        · rw [hemp2] at hwarps2; simp at hwarps2
      · exact ⟨hsh3, hth3⟩
    obtain ⟨g4, hrun4, hinv4, hctas4, _, hex4⟩ := run_prefix_phase1 512 (le_refl _) c g3 hinv3 hpost3
    refine ⟨g4, ((hrun1.trans hrun2).trans (Relation.ReflTransGen.single hstep_bar)).trans hrun4, hinv4,
      fun c' hcc => ((hctas4 c' hcc).trans (by simp [g3, SGridConfig.setPhase, SGridConfig.set, upd_ne _ _ _ hcc])).trans
        ((hctas2 c' hcc).trans (hctas1 c' hcc)),
      fun j => hex4 j j.isLt⟩
  -- Helper 7: finish CTAs `0..m-1` one by one!
  have run_ctas : ∀ (m : Nat) (hm : m ≤ L.nctaid.size),
      ∃ g', Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g' ∧
        GridTransposeInv C K g' ∧
        (∀ c : Fin L.nctaid.size, c.val < m → ∀ j : Fin 512, ((g'.ctas c).threads j).th.status = .exited) ∧
        (∀ c : Fin L.nctaid.size, m ≤ c.val → g'.ctas c = (SGridConfig.init body L regs M₀).ctas c) := by
    intro m
    induction m with
    | zero =>
      intro _
      exact ⟨SGridConfig.init body L regs M₀, .refl, gridTransposeInv_init C K regs,
        fun _ hc => by omega, fun _ _ => rfl⟩
    | succ k ih =>
      intro hk
      obtain ⟨g1, hrun1, hinv1, hdone1, hinit1⟩ := ih (by omega)
      let c : Fin L.nctaid.size := ⟨k, by omega⟩
      have hc_eq : g1.ctas c = (SGridConfig.init body L regs M₀).ctas c := hinit1 c (le_refl _)
      have hbar0 : ((g1.ctas c).sh.bars (0, ⟨0, by decide⟩)).warps = [] := by
        rw [hc_eq]; rfl
      have hpreAll : ∀ j : Fin 512, ThreadPreBarInv C K c j (g1.ctas c).sh.shared ((g1.ctas c).threads j) := by
        rw [hc_eq]
        have h0 := (gridTransposeInv_init C K regs).ctas c
        rcases h0.mode with ⟨_, _, hth0⟩ | ⟨_, _, hth0⟩
        · exact hth0
        · -- `init` is in `PreBar`, proved directly in `gridTransposeInv_init`
          intro j; left
          have hsh0 : L.sharedBase j.val = 0 := by simp [Launch.sharedBase, Launch.clustered_of_single C.cluster]
          refine ⟨[], K.r0.globVecReads, K.r0.shWrites,
            ⟨rfl, hsh0, rfl, rfl, TRegs.matches_empty _ _ _ _ _ _, TRegs.wf_empty _ _ _ _ _, TRegs.inRange_empty _ _ _ _ _⟩,
            TRegs.noShLoad_empty,
            splitBar_to_preBarCont K.hsb K.hp0 K.hp1 K.hex,
            fun _ h => h, fun _ h => h, fun hact l => Or.inl ?_⟩
          obtain ⟨p, hp, hpg, hpa⟩ := K.hw0_ex l
          refine ⟨p, hp, ?_, TVal.eval_eqComm hpa⟩
          rw [TVal.eval_eqComm hpg, eval_tvGuard0 C Mem.empty c j]; split_ifs; rfl
      have hrunAll : ∀ j : Fin 512, ((g1.ctas c).threads j).th.status = .running := by
        intro j; rw [hc_eq]; rfl
      obtain ⟨g2, hrun2, hinv2, hctas2, hex2⟩ := run_cta_finish c g1 hinv1 hbar0 hpreAll hrunAll
      refine ⟨g2, hrun1.trans hrun2, hinv2, fun c' hc' j => ?_, fun c' hc' => ?_⟩
      · by_cases hlt : c'.val < k
        · have hne : c' ≠ c := fun heq => by have := congrArg Fin.val heq; simp only [c] at this; omega
          rw [hctas2 c' hne]; exact hdone1 c' hlt j
        · have heq : c' = c := Fin.ext (by simp only [c]; omega)
          subst heq; exact hex2 j
      · have hne : c' ≠ c := fun heq => by have := congrArg Fin.val heq; simp only [c] at this; omega
        rw [hctas2 c' hne]; exact hinit1 c' (by omega)
  obtain ⟨g_f, hrun, _, hdone, _⟩ := run_ctas L.nctaid.size (le_refl _)
  exact ⟨g_f, hrun, fun c i _ => Or.inl (hdone c c.isLt i)⟩

end MultiCTA

/-! ## 6. Official `Spec.Lowering.MemSpec` Bridge (`deep_gemm::transpose_fp32`) -/

section MemSpecBridge
open Spec.Lowering CUDA.deepgemm.src.deep_gemm.include.deep_gemm.impls.smxx_layout

/-- Official parameter ABI for `deep_gemm::transpose_fp32<512, 64, 32, 128, 33>`. -/
def transposeParams (pSf pOut pMn : String) : List Frontend.Param :=
  [⟨pSf, 0, 8⟩, ⟨pOut, 8, 8⟩, ⟨pMn, 16, 4⟩]

/-- Official lowering binding for `deep_gemm::transpose_fp32<512, 64, 32, 128, 33>`. -/
def transposeBinding (pSf pOut pMn : String) : Binding := fun srcName => List.lookup srcName [
  ("BLOCK_MN", .compileTime 64),
  ("BLOCK_SF_K", .compileTime 128),
  ("PADDED_SF_K", .compileTime 33),
  ("SF_K", .compileTime 32),
  ("kNumThreads", .compileTime 512),
  ("mn", .param pMn 0 (.int .w32 false)),
  ("out", .param pOut 0 (.pointer (.float .fp32))),
  ("sf", .param pSf 0 (.pointer (.float .fp32))),
  ("out.dtype", .compileTimeString "fp32"),
  ("sf.dtype", .compileTimeString "fp32"),
  ("gridDim.x", .sreg .nctaidX),
  ("gridDim.y", .sreg .nctaidY),
  ("gridDim.z", .sreg .nctaidZ),
  ("blockDim.x", .sreg .ntidX),
  ("blockDim.y", .sreg .ntidY),
  ("blockDim.z", .sreg .ntidZ)]

/-- ABI witness tying any official lowered `MemSpec` (e.g., SM100) to `transpose_fp32_spec`
    with `BLOCK_MN=64, BLOCK_SF_K=128, PADDED_SF_K=33, SF_K=32, kNumThreads=512`. -/
structure TransposeMemSpecABI {Sizes' : Type} (szG szMN szSFK : Sizes' → ℕ)
    (pSf pOut pMn : String) (params : List Frontend.Param) (binding : Binding)
    (ms : MemSpec 𝕜) : Prop where
  ms_eq      : ms = MemSpec.of (fun sz : Sizes' =>
    @transpose_fp32_spec 𝕜 _ (szG sz) (szMN sz) (szSFK sz) _)
    params binding ⟨512, 1, 1⟩ [] { inputs := [], outputs := [] }
  params_eq  : params = transposeParams pSf pOut pMn
  binding_eq : binding = transposeBinding pSf pOut pMn
  ne_out_sf  : pOut ≠ pSf
  ne_mn_sf   : pMn ≠ pSf
  ne_mn_out  : pMn ≠ pOut

/-- **Total End-to-End Official-`MemSpec` Correctness** for `deep_gemm::transpose_fp32`:
    Under the official `CudaLaunchFits ms L` + `ms.pre L M₀` and the explicit non-`memSpec.pre`
    preconditions (well-formed `M₀` cells, non-straddling cells, DeepGEMM Issue #490 guard
    `((mn + 3) / 4 * 4) * 32 ≤ 2^32`, `gridDim.y * 128 ≤ 2^32`, 16-byte `sf` alignment for
    `ld.global.v4.f32`, and 4-byte `out` alignment for `st.global.f32`):
    1. **Operational Multi-CTA Termination across `bar.sync 0`** (`∃ g_f, SGridStep* init g_f ∧ g_f.Finished`), AND
    2. **Literal Official Postcondition under Arbitrary Interleavings**
       (`∀ g_f, SGridStep* init g_f → g_f.Finished → ms.post L M₀ (CellFnMem.of g_f.global)`). -/
def TotalCorrectOfMemSpec (ms : MemSpec 𝕜) (body : Stmt) : Prop :=
  ∀ (L : Launch 𝕜) (regs : Fin L.nctaid.size → Fin 512 → RegFile 𝕜) (M₀ : Mem 𝕜),
    CudaLaunchFits ms L →
    ms.pre L M₀ →
    MemRead.CellsDisjoint M₀ →
    M₀.CellsLe8 →
    (∀ y cell, M₀.rd y = some cell → ∀ a b, (a + 4 ≤ b ∨ b + 4 ≤ a) →
      ¬ (Mem.overlaps y cell.w a 4 = true ∧ Mem.overlaps y cell.w b 4 = true)) →
    (∀ mn : ℤ, L.param.load 16 .w32 = some (.int mn) → ((mn + 3) / 4 * 4) * 32 ≤ 2 ^ 32) →
    L.nctaid.y * 128 ≤ 2 ^ 32 →
    (∀ sf : ℤ, L.param.load 0 .w64 = some (.int sf) → sf % 16 = 0) →
    (∀ out : ℤ, L.param.load 8 .w64 = some (.int out) → out % 4 = 0) →
    (∃ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f ∧ g_f.Finished) ∧
    (∀ g_f, Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f →
      g_f.Finished → ms.post L M₀ (CellFnMem.of g_f.global))

private theorem eval_transpose_sf_addr {M : Type} [MemRead M 𝕜] {pSf pOut pMn : String}
    {L : Launch 𝕜} {M₀ : M} {sfBase mnVal : ℤ}
    (hne_ms : pMn ≠ pSf) (hne_mo : pMn ≠ pOut)
    (hsf : L.param.load 0 .w64 = some (.int sfBase))
    (hmn : L.param.load 16 .w32 = some (.int mnVal))
    (g m k : ℕ) :
    Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
      (Spec.Layout.Expr.var "sf" +
        (((g : Spec.Layout.Expr) * Spec.Layout.Expr.var "mn" + (m : Spec.Layout.Expr)) *
          Spec.Layout.Expr.var "SF_K" + (k : Spec.Layout.Expr))) =
      some (.pointer (sfBase + (((g : ℤ) * mnVal + (m : ℤ)) * 32 + (k : ℤ)) * 4) (.float .fp32)) := by
  have hb_sf : transposeBinding pSf pOut pMn "sf" = some (.param pSf 0 (.pointer (.float .fp32))) := rfl
  have hb_mn : transposeBinding pSf pOut pMn "mn" = some (.param pMn 0 (.int .w32 false)) := rfl
  have hb_sfk : transposeBinding pSf pOut pMn "SF_K" = some (.compileTime 32) := rfl
  have hfind_sf : (transposeParams pSf pOut pMn).find? (fun p => p.name == pSf) = some ⟨pSf, 0, 8⟩ := by
    simp [transposeParams]
  have hfind_mn : (transposeParams pSf pOut pMn).find? (fun p => p.name == pMn) = some ⟨pMn, 16, 4⟩ := by
    simp [transposeParams, hne_ms.symm, hne_mo.symm]
  simp only [Spec.Lowering.eval, Spec.Lowering.srcVar, hb_sf, hb_mn, hb_sfk,
    hfind_sf, hfind_mn, Spec.Lowering.read, SrcType.ptxWidth, Spec.Numerics.FloatFormat.regWidth?,
    Nat.cast_zero, Int.add_zero, Int.toNat_natCast, Int.not_lt.mpr (Int.natCast_nonneg _),
    hsf, hmn, SrcType.decode, SrcValue.mul, SrcValue.add, SrcType.bytes?, Width.bytes,
    ↓reduceIte, Option.bind_eq_bind, Option.bind_some]
  rfl

private theorem eval_expr_sub {M : Type} [MemRead M 𝕜]
    (b : Binding) (p : List Frontend.Param) (L : Launch 𝕜) (M₀ : M) (x y : Spec.Layout.Expr) :
    Spec.Lowering.eval b p L M₀ (x - y) =
      (Spec.Lowering.eval b p L M₀ x).bind fun vx =>
        (Spec.Lowering.eval b p L M₀ y).bind fun vy => vx.sub vy := rfl

private theorem eval_expr_div {M : Type} [MemRead M 𝕜]
    (b : Binding) (p : List Frontend.Param) (L : Launch 𝕜) (M₀ : M) (x y : Spec.Layout.Expr) :
    Spec.Lowering.eval b p L M₀ (x / y) =
      if (Spec.Lowering.eval b p L M₀ y).bind (·.toInt) = some 0 then none
      else Spec.Lowering.intOp Int.tdiv (Spec.Lowering.eval b p L M₀ x) (Spec.Lowering.eval b p L M₀ y) := rfl

private theorem eval_transpose_out_addr {M : Type} [MemRead M 𝕜] {pSf pOut pMn : String}
    {L : Launch 𝕜} {M₀ : M} {outBase mnVal : ℤ}
    (hne_os : pOut ≠ pSf) (hne_ms : pMn ≠ pSf) (hne_mo : pMn ≠ pOut)
    (hout : L.param.load 8 .w64 = some (.int outBase))
    (hmn : L.param.load 16 .w32 = some (.int mnVal))
    (g m k : ℕ) :
    Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
      (Spec.Layout.Expr.var "out" +
        (((g : Spec.Layout.Expr) * Spec.Layout.Expr.var "SF_K" + (k : Spec.Layout.Expr)) *
          ((Spec.Layout.Expr.var "mn" + Spec.Layout.Expr.lit 3) / Spec.Layout.Expr.lit 4 * Spec.Layout.Expr.lit 4) +
          (m : Spec.Layout.Expr))) =
      some (.pointer (outBase + (((g : ℤ) * 32 + (k : ℤ)) * ((mnVal + 3).tdiv 4 * 4) + (m : ℤ)) * 4) (.float .fp32)) := by
  have hb_out : transposeBinding pSf pOut pMn "out" = some (.param pOut 0 (.pointer (.float .fp32))) := rfl
  have hb_mn : transposeBinding pSf pOut pMn "mn" = some (.param pMn 0 (.int .w32 false)) := rfl
  have hb_sfk : transposeBinding pSf pOut pMn "SF_K" = some (.compileTime 32) := rfl
  have hfind_out : (transposeParams pSf pOut pMn).find? (fun p => p.name == pOut) = some ⟨pOut, 8, 8⟩ := by
    simp [transposeParams, hne_os.symm]
  have hfind_mn : (transposeParams pSf pOut pMn).find? (fun p => p.name == pMn) = some ⟨pMn, 16, 4⟩ := by
    simp [transposeParams, hne_ms.symm, hne_mo.symm]
  simp only [eval_expr_div, Spec.Lowering.eval, Spec.Lowering.srcVar, hb_out, hb_mn, hb_sfk,
    hfind_out, hfind_mn, Spec.Lowering.read, SrcType.ptxWidth, Spec.Numerics.FloatFormat.regWidth?,
    Nat.cast_zero, Int.add_zero, Int.toNat_natCast, Int.not_lt.mpr (Int.natCast_nonneg _),
    hout, hmn, SrcType.decode, SrcValue.mul, SrcValue.add, Spec.Lowering.intOp, SrcValue.toInt,
    SrcType.bytes?, Width.bytes, Option.some.injEq, show (4 : ℤ) ≠ 0 by decide, ↓reduceIte,
    pure, Option.pure_def, Option.bind_eq_bind, Option.bind_some]
  rfl

private theorem extract_transpose_ctx {Sizes' : Type} {szG szMN szSFK : Sizes' → ℕ}
    {pSf pOut pMn : String} {params : List Frontend.Param} {binding : Binding} {ms : MemSpec 𝕜}
    (hABI : TransposeMemSpecABI szG szMN szSFK pSf pOut pMn params binding ms)
    {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hL : CudaLaunchFits ms L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hdisj : MemRead.CellsDisjoint M₀) (hM0_le8 : M₀.CellsLe8)
    (hNoStraddle : ∀ y cell, M₀.rd y = some cell → ∀ a b, (a + 4 ≤ b ∨ b + 4 ≤ a) →
      ¬ (Mem.overlaps y cell.w a 4 = true ∧ Mem.overlaps y cell.w b 4 = true))
    (hSafe490 : ∀ mn : ℤ, L.param.load 16 .w32 = some (.int mn) → ((mn + 3) / 4 * 4) * 32 ≤ 2 ^ 32)
    (hGbound : L.nctaid.y * 128 ≤ 2 ^ 32)
    (hAlignSf : ∀ sf : ℤ, L.param.load 0 .w64 = some (.int sf) → sf % 16 = 0)
    (hAlignOut : ∀ out : ℤ, L.param.load 8 .w64 = some (.int out) → out % 4 = 0)
    (sz : Sizes') (s : Unit) (input : transpose_fp32_In 𝕜 (szG sz) (szMN sz) (szSFK sz))
    (hpre : (LoweredSpec.of (@transpose_fp32_spec 𝕜 _ (szG sz) (szMN sz) (szSFK sz) _) params binding L).pre s input M₀)
    (hmem : ViewsInMemory (@transpose_fp32_spec 𝕜 _ (szG sz) (szMN sz) (szSFK sz) _) params binding L M₀ ∧
      OutputsApart (@transpose_fp32_spec 𝕜 _ (szG sz) (szMN sz) (szSFK sz) _) params binding
        { inputs := [], outputs := [] } L M₀) :
    ∃ (hsfk : szSFK sz = 32) (sfBase outBase : ℤ) (sf32 : Fin (szG sz) → Fin (szMN sz) → Fin 32 → 𝕜),
      (∀ (g : Fin (szG sz)) (m : Fin (szMN sz)) (k : Fin 32),
        sf32 g m k = input.sf g m ⟨k.val, by omega⟩) ∧
      L.param.load 0 .w64 = some (.int sfBase) ∧
      L.param.load 8 .w64 = some (.int outBase) ∧
      L.param.load 16 .w32 = some (.int (szMN sz : ℤ)) ∧
      TransposeCtx (szG sz) (szMN sz) sfBase outBase sf32 L M₀ := by
  obtain ⟨hms, hparams, hbind, hne_os, hne_ms, hne_mo⟩ := hABI
  have hntid : L.ntid = some ⟨512, 1, 1⟩ := by rw [hms] at hL; exact hL.1
  -- Extract param loads at offsets 0, 8, 16 from `CudaLaunchFits`!
  have hp_fit := hL.2.2.2.2
  rw [hms, hparams, hbind] at hp_fit
  obtain ⟨sfBase, hc0, hsf0, hsf_lt⟩ :=
    hp_fit "sf" pSf 0 (.pointer (.float .fp32)) rfl ⟨pSf, 0, 8⟩ (by dsimp only [MemSpec.of]; simp [transposeParams]) rfl .w64 rfl
  obtain ⟨outBase, hc8, hout0, hout_lt⟩ :=
    hp_fit "out" pOut 0 (.pointer (.float .fp32)) rfl ⟨pOut, 8, 8⟩ (by dsimp only [MemSpec.of]; simp [transposeParams]) rfl .w64 rfl
  obtain ⟨mnVal, hc16, hmn0, hmn_lt32⟩ :=
    hp_fit "mn" pMn 0 (.int .w32 false) rfl ⟨pMn, 16, 4⟩ (by dsimp only [MemSpec.of]; simp [transposeParams]) rfl .w32 rfl
  have hload0 : L.param.load 0 .w64 = some (.int sfBase) := by simp [MemRead.load, hc0]
  have hload8 : L.param.load 8 .w64 = some (.int outBase) := by simp [MemRead.load, hc8]
  have hload16 : L.param.load 16 .w32 = some (.int mnVal) := by simp [MemRead.load, hc16]
  -- Unpack `hpre` (`LoweredSpec.of`): sf view, MN scalar, SFK scalar, mn < 2^31, grid, block!
  dsimp only [LoweredSpec.of, transpose_fp32_spec, Spec.Lowering.lower] at hpre
  rw [hparams, hbind] at hpre
  obtain ⟨_, hin_views⟩ := hpre
  have hSf_in := hin_views _ (List.Mem.head _)
  have hMN_in := hin_views _ (List.Mem.tail _ (List.Mem.head _))
  have hSFK_in := hin_views _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))
  have hMnLt_in := hin_views _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _))))
  have hGrid_in := hin_views _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.tail _ (List.Mem.head _)))))
  have hb_mn : transposeBinding pSf pOut pMn "mn" = some (.param pMn 0 (.int .w32 false)) := rfl
  have hb_sfk : transposeBinding pSf pOut pMn "SF_K" = some (.compileTime 32) := rfl
  have hb_bmn : transposeBinding pSf pOut pMn "BLOCK_MN" = some (.compileTime 64) := rfl
  have hb_bsfk : transposeBinding pSf pOut pMn "BLOCK_SF_K" = some (.compileTime 128) := rfl
  have hb_gx : transposeBinding pSf pOut pMn "gridDim.x" = some (.sreg .nctaidX) := rfl
  have hb_gy : transposeBinding pSf pOut pMn "gridDim.y" = some (.sreg .nctaidY) := rfl
  have hb_gz : transposeBinding pSf pOut pMn "gridDim.z" = some (.sreg .nctaidZ) := rfl
  have hfind_mn : (transposeParams pSf pOut pMn).find? (fun p => p.name == pMn) = some ⟨pMn, 16, 4⟩ := by
    simp [transposeParams, hne_ms.symm, hne_mo.symm]
  -- `mnVal = szMN sz`
  have hmn_eq : mnVal = (szMN sz : ℤ) := by
    have h1 := hMN_in ()
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (szMN sz) = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀ (Spec.Layout.Expr.var "mn"))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (szMN sz)) at h1
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.eval, Spec.Lowering.srcVar, hb_mn, hfind_mn,
      Spec.Lowering.read, SrcType.ptxWidth, Nat.cast_zero, Int.add_zero, Int.toNat_natCast,
      Int.not_lt.mpr (Int.natCast_nonneg _), hload16, SrcType.decode,
      ↓reduceIte, Option.bind_eq_bind, Option.bind_some,
      Spec.Lowering.SrcValue.same_int, Option.some.injEq, SrcValue.int.injEq,
      reduceCtorEq, false_and, exists_false, or_false] at h1
    exact h1
  subst hmn_eq
  -- `szSFK sz = 32`
  have hsfk_eq : szSFK sz = 32 := by
    have h1 := hSFK_in ()
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (szSFK sz) = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀ (Spec.Layout.Expr.var "SF_K"))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (szSFK sz)) at h1
    simp only [Spec.Lowering.absent_nat, Spec.Lowering.srcValue_nat, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.eval, Spec.Lowering.srcVar, hb_sfk,
      Spec.Lowering.SrcValue.same_int, Option.some.injEq, SrcValue.int.injEq,
      reduceCtorEq, false_and, exists_false, or_false] at h1
    omega
  -- `szMN sz < 2 ^ 31`
  have hmn_lt : szMN sz < 2 ^ 31 := by
    have h1 := hMnLt_in ()
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
        ((Spec.Layout.Expr.var "mn").lt (Spec.Layout.Expr.lit 2147483648)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at h1
    simp only [Spec.Lowering.absent_bool, Spec.Lowering.srcValue_bool, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.eval, Spec.Lowering.srcVar, hb_mn, hfind_mn,
      Spec.Lowering.read, SrcType.ptxWidth, Nat.cast_zero, Int.add_zero, Int.toNat_natCast,
      Int.not_lt.mpr (Int.natCast_nonneg _), hload16, SrcType.decode, Spec.Lowering.cmpOp,
      Spec.Lowering.intOp, SrcValue.toInt,
      ↓reduceIte, Spec.Lowering.SrcValue.same_int, pure, Option.pure_def,
      Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      SrcValue.int.injEq, reduceCtorEq, false_and, exists_false, or_false] at h1
    split_ifs at h1 with hlt <;> omega
  -- `L.nctaid = ((MN + 63) / 64, G, 1)`
  have hgrid : L.nctaid.x = (szMN sz + 63) / 64 ∧ L.nctaid.y = szG sz ∧ L.nctaid.z = 1 := by
    have hx := hGrid_in ⟨⟨0, by decide⟩, ()⟩
    have hy := hGrid_in ⟨⟨1, by decide⟩, ()⟩
    have hz := hGrid_in ⟨⟨2, by decide⟩, ()⟩
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
        ((Spec.Layout.Expr.var "gridDim.x").eq
          (((Spec.Layout.Expr.var "mn" + Spec.Layout.Expr.var "BLOCK_MN" - Spec.Layout.Expr.lit 1) /
            Spec.Layout.Expr.var "BLOCK_MN") *
           ((Spec.Layout.Expr.var "SF_K" + Spec.Layout.Expr.var "BLOCK_SF_K" - Spec.Layout.Expr.lit 1) /
            Spec.Layout.Expr.var "BLOCK_SF_K"))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hx
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
        ((Spec.Layout.Expr.var "gridDim.y").eq (szG sz : Spec.Layout.Expr)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hy
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) true = true then none
      else Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
        ((Spec.Layout.Expr.var "gridDim.z").eq (Spec.Layout.Expr.lit 1)))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) true) at hz
    simp only [eval_expr_div, eval_expr_sub, Spec.Lowering.absent_bool, Spec.Lowering.srcValue_bool, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.eval, Spec.Lowering.srcVar, hb_mn, hb_sfk, hb_bmn, hb_bsfk, hb_gx, hb_gy, hb_gz,
      hfind_mn, Spec.Lowering.read, SrcType.ptxWidth, Nat.cast_zero, Int.add_zero, Int.toNat_natCast,
      Int.not_lt.mpr (Int.natCast_nonneg _), hload16, SrcType.decode, Launch.sreg,
      Spec.Lowering.intOp, SrcValue.toInt, SrcValue.add, SrcValue.sub, SrcValue.mul,
      Spec.Lowering.SrcValue.same_int, pure, Option.pure_def, Option.map_some,
      Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      SrcValue.int.injEq, reduceCtorEq, false_and, exists_false, or_false,
      show (64 : ℤ) ≠ 0 by decide, show (128 : ℤ) ≠ 0 by decide, ↓reduceIte] at hx hy hz
    have hx' : (L.nctaid.x : ℤ) = ((szMN sz : ℤ) + 64 - 1).tdiv 64 * ((32 : ℤ) + 128 - 1).tdiv 128 := by
      split_ifs at hx <;> omega
    have hy' : (L.nctaid.y : ℤ) = (szG sz : ℤ) := by split_ifs at hy <;> omega
    have hz' : (L.nctaid.z : ℤ) = 1 := by split_ifs at hz <;> omega
    have hdiv1 : ((32 : ℤ) + 128 - 1).tdiv 128 = 1 := by decide
    rw [hdiv1, Int.mul_one, Int.tdiv_eq_ediv_of_nonneg (by omega)] at hx'
    exact ⟨by omega, by omega, by omega⟩
  -- `sf` bounds & loads
  have hsf_loaded : ∀ (g : Fin (szG sz)) (m : Fin (szMN sz)) (k : Fin 32),
      sfBase + (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64 ∧
      M₀.load (sfBase + (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) * 4).toNat .w32 =
        some (.num .fp32 (input.sf g m ⟨k.val, by omega⟩ : ExtReal 𝕜)) := by
    intro g m k
    have haddr := eval_transpose_sf_addr (pSf := pSf) (pOut := pOut) (pMn := pMn) (M₀ := M₀)
      hne_ms hne_mo hload0 hload16 g.val m.val k.val
    have hinb := (hmem.1 _ rfl).1 _ (List.Mem.head _) _ rfl ⟨g, m, ⟨k.val, by omega⟩, ()⟩ _ _ .w32
      (by rw [hparams, hbind]; exact haddr) rfl
    have hval := hSf_in ⟨g, m, ⟨k.val, by omega⟩, ()⟩
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (input.sf g m ⟨k.val, by omega⟩) = true then none
      else Spec.Lowering.deref M₀ (Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L M₀
        (Spec.Layout.Expr.var "sf" +
          (((g.val : Spec.Layout.Expr) * Spec.Layout.Expr.var "mn" + (m.val : Spec.Layout.Expr)) *
            Spec.Layout.Expr.var "SF_K" + (k.val : Spec.Layout.Expr)))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (input.sf g m ⟨k.val, by omega⟩)) at hval
    rw [haddr] at hval
    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.deref] at hval
    have hread : M₀.load (sfBase + (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) * 4).toNat .w32 =
        some (.num .fp32 (input.sf g m ⟨k.val, by omega⟩ : ExtReal 𝕜)) := by
      have harith : ((g.val : ℤ) * (szMN sz : ℤ) + (m.val : ℤ)) * 32 + (k.val : ℤ) =
          (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) := by push_cast; ring
      rw [harith] at hval
      unfold Spec.Lowering.read at hval
      have hfp32w : (SrcType.float .fp32).ptxWidth = some .w32 := rfl
      simp only [hfp32w, Option.bind_some] at hval
      split_ifs at hval with hneg
      · omega
      · cases hld : MemRead.load M₀ (sfBase + (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) * 4).toNat .w32 with
        | none => rw [hld] at hval; cases hval
        | some v =>
          rw [hld] at hval
          cases v with
          | num fmt x =>
            simp [SrcType.decode, Spec.Lowering.SrcValue.same_real] at hval
            obtain ⟨hfmt, hx⟩ := hval
            rw [hfmt, hx] at hld; exact hld
          | int _ | pair _ _ => simp [SrcType.decode] at hval; cases hval
    have hbound : sfBase + (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64 := by
      have h2 := hinb.2; simp only [Width.bytes] at h2
      have harith : ((g.val : ℤ) * (szMN sz : ℤ) + (m.val : ℤ)) * 32 + (k.val : ℤ) =
          (((g.val * szMN sz + m.val) * 32 + k.val : ℕ) : ℤ) := by push_cast; ring
      rw [harith] at h2; exact h2
    exact ⟨hbound, hread⟩
  -- `out` bounds
  have hout_bound : ∀ (g : Fin (szG sz)) (m : Fin (szMN sz)) (k : Fin 32),
      outBase + (((g.val * 32 + k.val) * ((szMN sz + 3) / 4 * 4) + m.val : ℕ) : ℤ) * 4 + 4 ≤ 2 ^ 64 := by
    intro g m k
    have haddr := eval_transpose_out_addr (pSf := pSf) (pOut := pOut) (pMn := pMn) (M₀ := M₀)
      hne_os hne_ms hne_mo hload8 hload16 g.val m.val k.val
    have hinb := (hmem.1 _ rfl).2 _ (List.Mem.head _) _ rfl ⟨g, m, ⟨k.val, by omega⟩, ()⟩ _ _ .w32
      (by rw [hparams, hbind]; exact haddr) rfl
    have h2 := hinb.2; simp only [Width.bytes] at h2
    have htdiv : ((szMN sz : ℤ) + 3).tdiv 4 * 4 = (((szMN sz + 3) / 4 * 4 : ℕ) : ℤ) := by
      rw [Int.tdiv_eq_ediv_of_nonneg (by omega)]; push_cast; omega
    have harith : ((g.val : ℤ) * 32 + (k.val : ℤ)) * (((szMN sz : ℤ) + 3).tdiv 4 * 4) + (m.val : ℤ) =
        (((g.val * 32 + k.val) * ((szMN sz + 3) / 4 * 4) + m.val : ℕ) : ℤ) := by
      rw [htdiv]; push_cast; ring
    rw [harith] at h2; exact h2
  -- `out` and `sf` cell-disjoint
  have hdisj_out_sf : ∀ (g1 : Fin (szG sz)) (m1 : Fin (szMN sz)) (k1 : Fin 32)
      (g2 : Fin (szG sz)) (m2 : Fin (szMN sz)) (k2 : Fin 32),
      RangesCellDisjoint M₀
        (outCellAddr outBase (szMN sz) g1.val m1.val k1.val) 4
        (sfCellAddr sfBase (szMN sz) g2.val m2.val k2.val) 4 := by
    intro g1 m1 k1 g2 m2 k2
    have haddr_out := eval_transpose_out_addr (pSf := pSf) (pOut := pOut) (pMn := pMn) (M₀ := M₀)
      hne_os hne_ms hne_mo hload8 hload16 g1.val m1.val k1.val
    have haddr_sf := eval_transpose_sf_addr (pSf := pSf) (pOut := pOut) (pMn := pMn) (M₀ := M₀)
      hne_ms hne_mo hload0 hload16 g2.val m2.val k2.val
    have hapart := (hmem.2 _ rfl 0 _ rfl ⟨g1, m1, ⟨k1.val, by omega⟩, ()⟩ _ .w32
      ⟨_, rfl, _, by rw [hparams, hbind]; exact haddr_out, rfl⟩).1
    have hdisj_int := hapart 0 _ rfl (fun h => by cases h.1) ⟨g2, m2, ⟨k2.val, by omega⟩, ()⟩ _ .w32
      ⟨_, rfl, _, by rw [hparams, hbind]; exact haddr_sf, rfl⟩
    simp only [Width.bytes] at hdisj_int
    have htdiv : ((szMN sz : ℤ) + 3).tdiv 4 * 4 = (((szMN sz + 3) / 4 * 4 : ℕ) : ℤ) := by
      rw [Int.tdiv_eq_ediv_of_nonneg (by omega)]; push_cast; omega
    have ha1 : ((g1.val : ℤ) * 32 + (k1.val : ℤ)) * (((szMN sz : ℤ) + 3).tdiv 4 * 4) + (m1.val : ℤ) =
        (((g1.val * 32 + k1.val) * ((szMN sz + 3) / 4 * 4) + m1.val : ℕ) : ℤ) := by
      rw [htdiv]; push_cast; ring
    have ha2 : ((g2.val : ℤ) * (szMN sz : ℤ) + (m2.val : ℤ)) * 32 + (k2.val : ℤ) =
        (((g2.val * szMN sz + m2.val) * 32 + k2.val : ℕ) : ℤ) := by push_cast; ring
    rw [ha1, ha2] at hdisj_int
    have hsep_nat : outCellAddr outBase (szMN sz) g1.val m1.val k1.val + 4 ≤
        sfCellAddr sfBase (szMN sz) g2.val m2.val k2.val ∨
        sfCellAddr sfBase (szMN sz) g2.val m2.val k2.val + 4 ≤
        outCellAddr outBase (szMN sz) g1.val m1.val k1.val := by
      have h1_eq : (outCellAddr outBase (szMN sz) g1.val m1.val k1.val : ℤ) =
          outBase + (((g1.val * 32 + k1.val) * ((szMN sz + 3) / 4 * 4) + m1.val : ℕ) : ℤ) * 4 := by
        unfold outCellAddr; exact Int.toNat_of_nonneg (by omega)
      have h2_eq : (sfCellAddr sfBase (szMN sz) g2.val m2.val k2.val : ℤ) =
          sfBase + (((g2.val * szMN sz + m2.val) * 32 + k2.val : ℕ) : ℤ) * 4 := by
        unfold sfCellAddr; exact Int.toNat_of_nonneg (by omega)
      rw [← h1_eq, ← h2_eq] at hdisj_int
      rcases hdisj_int with h | h
      · exact Or.inl (by change (_ : ℕ) ≤ _; omega)
      · exact Or.inr (by change (_ : ℕ) ≤ _; omega)
    exact ⟨hsep_nat, fun y cell hy => hNoStraddle y cell hy _ _ hsep_nat⟩
  let sf32 : Fin (szG sz) → Fin (szMN sz) → Fin 32 → 𝕜 :=
    fun g m k => input.sf g m ⟨k.val, by omega⟩
  refine ⟨hsfk_eq, sfBase, outBase, sf32, fun _ _ _ => rfl, hload0, hload8, hload16, ?_⟩
  exact ⟨hntid, hcluster, hgrid.1, hgrid.2.1, hgrid.2.2, hmn_lt,
    hSafe490 _ hload16, by rw [← hgrid.2.1]; exact hGbound,
    hload0, hsf0, hsf_lt, hAlignSf _ hload0,
    hload8, hout0, hout_lt, hAlignOut _ hload8,
    hload16, hsf_loaded, hout_bound, hdisj_out_sf, hdisj, hM0_le8⟩

/-- **Master Official-`MemSpec` Total End-to-End Correctness Theorem for DeepGEMM `transpose_fp32`**
    (SM100 and any register-allocation-equivalent PTX). Checked completely by `rfl`! -/
theorem totalCorrectOfMemSpec_of_checked {Sizes' : Type} {szG szMN szSFK : Sizes' → ℕ}
    {pSf pOut pMn : String} {params : List Frontend.Param} {binding : Binding} {ms : MemSpec 𝕜}
    (hABI : TransposeMemSpecABI szG szMN szSFK pSf pOut pMn params binding ms)
    (body : Stmt)
    (hchk : checkTransposeFp32 body = true) :
    TotalCorrectOfMemSpec (𝕜 := 𝕜) ms body := by
  intro L regs M₀ hL hSp hdisj hM0_le8 hNoStraddle hSafe490 hGbound hAlignSf hAlignOut
  have hABI' := hABI
  obtain ⟨hms, hparams, hbind, hne_os, hne_ms, hne_mo⟩ := hABI
  have hSp' := hSp; rw [hms] at hSp'; dsimp only [MemSpec.of] at hSp'
  obtain ⟨_, hcluster, _, _, ⟨sz₀, s₀, i₀, hpre₀⟩, hall⟩ := hSp'
  constructor
  · -- Part 1: Operational Multi-CTA `SGridStep*` Termination across `bar.sync 0`!
    obtain ⟨_, sfBase, outBase, sf32, _, _, _, _, C₀⟩ :=
      extract_transpose_ctx hABI' hL hcluster hdisj hM0_le8 hNoStraddle hSafe490 hGbound hAlignSf hAlignOut
        sz₀ s₀ i₀ hpre₀ ⟨(hall sz₀ s₀ i₀ hpre₀).1, (hall sz₀ s₀ i₀ hpre₀).2.1⟩
    exact sgrid_transpose_terminates C₀ hchk regs
  · -- Part 2: Literal Official Postcondition `ms.post L M₀ (CellFnMem.of g_f.global)`!
    intro g_f hrun hfin
    rw [hms]; dsimp only [MemSpec.of, LoweredSpec.of, transpose_fp32_spec, Spec.Lowering.lower]
    intro sz s input hpre view hview
    simp only [List.mem_filter, List.mem_singleton] at hview
    obtain ⟨rfl, _⟩ := hview
    intro ⟨g, m, k, _⟩
    obtain ⟨hsfk_eq, sfBase, outBase, sf32, hsf32, hload0, hload8, hload16, C⟩ :=
      extract_transpose_ctx hABI' hL hcluster hdisj hM0_le8 hNoStraddle hSafe490 hGbound hAlignSf hAlignOut
        sz s input hpre ⟨(hall sz s input hpre).1, (hall sz s input hpre).2.1⟩
    have hpost := sgrid_transpose_post_sound C hchk regs hrun hfin g m ⟨k.val, by omega⟩
    rw [hsf32] at hpost
    have hk_fin : (⟨k.val, by omega⟩ : Fin (szSFK sz)) = k := Fin.ext rfl
    rw [hk_fin] at hpost
    rw [hparams, hbind]
    have haddr := eval_transpose_out_addr (pSf := pSf) (pOut := pOut) (pMn := pMn)
      (M₀ := CellFnMem.of g_f.global) hne_os hne_ms hne_mo hload8 hload16 g.val m.val k.val
    change SrcValue.Same (if Spec.Lowering.absent (𝕜 := 𝕜) (input.sf g m k) = true then none
      else Spec.Lowering.deref (CellFnMem.of g_f.global)
        (Spec.Lowering.eval (transposeBinding pSf pOut pMn) (transposeParams pSf pOut pMn) L (CellFnMem.of g_f.global)
          (Spec.Layout.Expr.var "out" +
            (((g.val : Spec.Layout.Expr) * Spec.Layout.Expr.var "SF_K" + (k.val : Spec.Layout.Expr)) *
              ((Spec.Layout.Expr.var "mn" + Spec.Layout.Expr.lit 3) / Spec.Layout.Expr.lit 4 * Spec.Layout.Expr.lit 4) +
              (m.val : Spec.Layout.Expr)))))
      (Spec.Lowering.srcValue (𝕜 := 𝕜) (input.sf g m k))
    rw [haddr]
    simp only [Spec.Lowering.absent_real, Spec.Lowering.srcValue_real, Bool.false_eq_true, ↓reduceIte,
      Spec.Lowering.deref]
    have htdiv : ((szMN sz : ℤ) + 3).tdiv 4 * 4 = (((szMN sz + 3) / 4 * 4 : ℕ) : ℤ) := by
      rw [Int.tdiv_eq_ediv_of_nonneg (by omega)]; push_cast; omega
    have harith : ((g.val : ℤ) * 32 + (k.val : ℤ)) * (((szMN sz : ℤ) + 3).tdiv 4 * 4) + (m.val : ℤ) =
        (((g.val * 32 + k.val) * ((szMN sz + 3) / 4 * 4) + m.val : ℕ) : ℤ) := by
      rw [htdiv]; push_cast; ring
    rw [harith]
    have hnn : 0 ≤ outBase + (((g.val * 32 + k.val) * ((szMN sz + 3) / 4 * 4) + m.val : ℕ) : ℤ) * 4 := by
      have := C.out0; omega
    rw [TensorLean.Spec.ValHelpers.read_cellFnMem_fp32_of_rd hnn hpost]
    rfl

end MemSpecBridge

end Semantics
end TensorLean.Spec.TransposeVal

