import Reconstruct.PureCert
import Reconstruct.FinalValue
import TensorLean.Spec.ConcreteHelpers

/-!
# General Value-Level End-to-End Helpers (`TensorLean.Spec.ValHelpers`)

Zero-`sorryAx`, zero-`native_decide` reusable lemmas bridging:
1. `CudaLaunchFits` → `KernelSummary.LaunchFits` (both integer/pointer and float `.param`s);
2. `SymTerm.evalVal` evaluation of `initCell`, `fbin` (`add`/`sub`/`mul`), `ffma`, and integer
   address/guard terms in `gridEnvV`;
3. `g_f.global.rd` → `Spec.Lowering.read (CellFnMem.of g_f.global)` → `LoweredSpec.post` / `MemSpec.post`;
4. Single-CTA, single-thread in-place execution soundness (`sgrid_single_thread_inplace_sound`) for
   in-place scalar kernels (`block = ⟨1, 1, 1⟩`, `grid = ⟨1, 1, 1⟩`) where a thread reads `M₀[a]`
   and subsequently writes back to the same address `a`.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false

namespace TensorLean.Spec.ValHelpers

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.GridSoundVal
open PtxSem.Symbolic.Reconstruct.StepVal PtxSem.Symbolic.Reconstruct.StmtCert PtxSem.Symbolic.Reconstruct.PureCert
open PtxSem.Symbolic.Reconstruct.GridBridge PtxSem.Symbolic.Reconstruct.Summary
open PtxSem.Symbolic.Reconstruct.StructuralCert PtxSem.Symbolic.Reconstruct.Bridge
open PtxSem.Symbolic.Reconstruct.FinalValue
open _root_.Spec Spec.Lowering Spec.Numerics Frontend

section Helpers
variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

/-! ## 1. `CudaLaunchFits` → `ParamFits` & Float `.param` Extraction -/

theorem cuda_param_fits_gen {ms : MemSpec 𝕜} {L : Launch 𝕜}
    (hC : CudaLaunchFits ms L)
    (nm : String) (p : Param) (off : Nat) (ty : SrcType) (w : Width)
    (hbind : ms.binding nm = some (.param p.name off ty))
    (hpmem : p ∈ ms.params)
    (hpw : ty.ptxWidth = some w) (hnotf : ∀ fmt, ty ≠ .float fmt) :
    ParamFits L (p.offset + off) w ∧
    0 ≤ paramInt L (p.offset + off) w ∧ paramInt L (p.offset + off) w < 2 ^ w.bits := by
  have h := hC.2.2.2.2 nm p.name off ty hbind p hpmem rfl
  cases ty with
  | float fmt => exact absurd rfl (hnotf fmt)
  | int _ _ | bool | pointer _ =>
    obtain ⟨z, hc, h0, hlt⟩ := h w hpw
    have hload : MemRead.load L.param (p.offset + off) w = some (.int z) := by
      unfold MemRead.load; rw [hc]; rfl
    have hint : MemRead.intAt? L.param (p.offset + off) w = some z := by
      simp [MemRead.intAt?, hload]
    have hp : paramInt L (p.offset + off) w = z := by
      simp [paramInt, Mem.intAt?, hint]
    refine ⟨by simp [ParamFits, hint], by rw [hp]; exact h0, by rw [hp]; exact hlt⟩

theorem cuda_param_float_gen {ms : MemSpec 𝕜} {L : Launch 𝕜}
    (hC : CudaLaunchFits ms L)
    (nm : String) (p : Param) (off : Nat) (fmt : FloatFormat) (w : Width)
    (hbind : ms.binding nm = some (.param p.name off (.float fmt)))
    (hpmem : p ∈ ms.params)
    (hpw : (SrcType.float fmt).ptxWidth = some w) :
    ∃ x : ExtReal 𝕜, MemRead.load L.param (p.offset + off) w = some (.num fmt x) := by
  have h := hC.2.2.2.2 nm p.name off (.float fmt) hbind p hpmem rfl
  obtain ⟨x, hc⟩ := h w hpw
  exact ⟨x, hc⟩

/-! ## 2. `SymTerm.evalVal` Rules for `initCell`, `fbin` (FP32), `ffma` (FP32), and Pure Ints -/

theorem evalVal_of_eval_intOf {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {t : SymTerm} {z : ℤ}
    (h : t.eval (envIntOf envV) = some z) :
    t.evalVal envV M₀ = some (.int z) :=
  SymTerm.evalVal_of_eval M₀ (fun _ _ hv => envIntOf_some hv)
    (fun _ _ _ hv => by simp [envIntOf] at hv) t h

theorem eval_madLo32_linear_tid {env : Var → Option ℤ} {B cx tx : ℕ} {bTy : Basic}
    (hcx_env : env (.sreg .ctaidX) = some (cx : ℤ))
    (htx_env : env .tid = some (tx : ℤ))
    (hcx : cx < 2 ^ 31) (hB : B < 2 ^ 31) (htx : tx < 2 ^ 31)
    (hsum : cx * B + tx < 2 ^ 32) :
    (SymTerm.app3 (.madLo ⟨bTy, .w32⟩) (.var (.sreg .ctaidX)) (.const (B : ℤ)) (.var .tid)).eval env =
      some ((cx * B + tx : ℕ) : ℤ) := by
  have h1 : ((cx : ℤ) * (B : ℤ) + (tx : ℤ)) % (2 ^ 32 : ℤ) = ((cx * B + tx : ℕ) : ℤ) := by
    push_cast; exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hsum)
  have scx : toSigned .w32 (cx : ℤ) = (cx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have sB : toSigned .w32 (B : ℤ) = (B : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have stx : toSigned .w32 (tx : ℤ) = (tx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  simp only [SymTerm.eval, hcx_env, htx_env, Option.bind_eq_bind, Option.bind_some,
    Fn3.eval, ITy.read, Width.bits, scx, sB, stx, ite_self, Option.some.injEq]
  exact h1

theorem envIntOf_gridEnvV_ctaidX {L : Launch 𝕜} {n : Nat} (c : Fin L.nctaid.size) (i : Fin n) :
    envIntOf (gridEnvV L n c i) (.sreg .ctaidX) = some ((L.nctaid.pos c.val).x : ℤ) := by
  simp [envIntOf, gridEnvV, threadEnv, Launch.sreg]

theorem envIntOf_gridEnvV_tid {L : Launch 𝕜} {n : Nat} (c : Fin L.nctaid.size) (i : Fin n) :
    envIntOf (gridEnvV L n c i) .tid = some (i.val : ℤ) := by
  simp [envIntOf, gridEnvV, threadEnv]

theorem envIntOf_gridEnvV_param {L : Launch 𝕜} {n off : Nat} {w : Width} {z : ℤ}
    (c : Fin L.nctaid.size) (i : Fin n)
    (hload : MemRead.load L.param off w = some (.int z)) :
    envIntOf (gridEnvV L n c i) (.param off w) = some z := by
  simp [envIntOf, gridEnvV, threadEnv, hload]

theorem gridEnvV_param_float {L : Launch 𝕜} {n off : Nat} {w : Width}
    {fmt : FloatFormat} {x : ExtReal 𝕜}
    (c : Fin L.nctaid.size) (i : Fin n)
    (hload : MemRead.load L.param off w = some (.num fmt x)) :
    gridEnvV L n c i (.param off w) = some (.num fmt x) := by
  simp [gridEnvV, threadEnv, hload]

theorem evalVal_initCell_of_load {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {addr : SymTerm} {w : Width} {a : Nat} {v : Val 𝕜}
    (ha : addr.evalVal envV M₀ = some (.int a))
    (hl : M₀.load a w = some v) :
    (SymTerm.app1 (.initCell w) addr).evalVal envV M₀ = some v := by
  simp only [SymTerm.evalVal, ha, Option.bind_eq_bind, Option.bind_some, Fn1.evalVal,
    Nat.cast_nonneg, ↓reduceIte, Int.toNat_natCast, hl]

theorem evalVal_fbin_add_f32 {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {m : FMods}
    {a b : SymTerm} {xa xb : 𝕜}
    (hsat : m.sat = false)
    (ha : a.evalVal envV M₀ = some (.num .fp32 (xa : ExtReal 𝕜)))
    (hb : b.evalVal envV M₀ = some (.num .fp32 (xb : ExtReal 𝕜))) :
    (SymTerm.app2 (.fbin .add m .f32) a b).evalVal envV M₀ =
      some (.num .fp32 ((xa + xb : 𝕜) : ExtReal 𝕜)) := by
  simp only [SymTerm.evalVal, Option.bind_eq_bind, ha, hb, Option.bind_some,
    Fn2.evalVal_fbin_nosat envV M₀ .add m hsat .f32 rfl, FP.scalar, FTy.packed, FTy.fmt,
    Bool.false_eq_true, ↓reduceIte, FP.ofVal, FP.bin_add_coe, Option.map_some]

theorem evalVal_fbin_sub_f32 {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {m : FMods}
    {a b : SymTerm} {xa xb : 𝕜}
    (hsat : m.sat = false)
    (ha : a.evalVal envV M₀ = some (.num .fp32 (xa : ExtReal 𝕜)))
    (hb : b.evalVal envV M₀ = some (.num .fp32 (xb : ExtReal 𝕜))) :
    (SymTerm.app2 (.fbin .sub m .f32) a b).evalVal envV M₀ =
      some (.num .fp32 ((xa - xb : 𝕜) : ExtReal 𝕜)) := by
  simp only [SymTerm.evalVal, Option.bind_eq_bind, ha, hb, Option.bind_some,
    Fn2.evalVal_fbin_nosat envV M₀ .sub m hsat .f32 rfl, FP.scalar, FTy.packed, FTy.fmt,
    Bool.false_eq_true, ↓reduceIte, FP.ofVal, FP.bin_sub_coe, Option.map_some]

theorem evalVal_fbin_mul_f32 {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {m : FMods}
    {a b : SymTerm} {xa xb : 𝕜}
    (hsat : m.sat = false)
    (ha : a.evalVal envV M₀ = some (.num .fp32 (xa : ExtReal 𝕜)))
    (hb : b.evalVal envV M₀ = some (.num .fp32 (xb : ExtReal 𝕜))) :
    (SymTerm.app2 (.fbin .mul m .f32) a b).evalVal envV M₀ =
      some (.num .fp32 ((xa * xb : 𝕜) : ExtReal 𝕜)) := by
  simp only [SymTerm.evalVal, Option.bind_eq_bind, ha, hb, Option.bind_some,
    Fn2.evalVal_fbin_nosat envV M₀ .mul m hsat .f32 rfl, FP.scalar, FTy.packed, FTy.fmt,
    Bool.false_eq_true, ↓reduceIte, FP.ofVal, FP.bin_mul_coe, Option.map_some]

theorem evalVal_ffma_f32 {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {m : FMods}
    {a b c : SymTerm} {xa xb xc : 𝕜}
    (hsat : m.sat = false)
    (ha : a.evalVal envV M₀ = some (.num .fp32 (xa : ExtReal 𝕜)))
    (hb : b.evalVal envV M₀ = some (.num .fp32 (xb : ExtReal 𝕜)))
    (hc : c.evalVal envV M₀ = some (.num .fp32 (xc : ExtReal 𝕜))) :
    (SymTerm.app3 (.ffma m .f32) a b c).evalVal envV M₀ =
      some (.num .fp32 ((xa * xb + xc : 𝕜) : ExtReal 𝕜)) := by
  simp only [SymTerm.evalVal, Option.bind_eq_bind, ha, hb, hc, Option.bind_some,
    Fn3.evalVal_ffma m hsat .f32 rfl, FP.scalar, FTy.packed, FTy.fmt,
    Bool.false_eq_true, ↓reduceIte, FP.ofVal, FP.fma_coe, Option.map_some]

/-! ## 3. Post-Execution `g_f.global.rd` → `Spec.Lowering.read` & `Tolerance.ElemHolds` -/

theorem load_cellFnMem_of_rd {m : Mem 𝕜} {a : Addr} {w : Width} {v : Val 𝕜}
    (hrd : m.rd a = some ⟨w, v⟩) :
    MemRead.load (CellFnMem.of m) a w = some v := by
  have hc : MemRead.cellAt? (CellFnMem.of m) a w = some v := by
    simp [MemRead.cellAt?, CellFnMem.of, MemRead.rd, hrd]
  unfold MemRead.load
  rw [hc]
  rfl

theorem read_cellFnMem_fp32_of_rd {m : Mem 𝕜} {p : ℤ} {x : ExtReal 𝕜}
    (hp : 0 ≤ p) (hrd : m.rd p.toNat = some ⟨.w32, .num .fp32 x⟩) :
    Spec.Lowering.read (CellFnMem.of m) p (.float .fp32) = some (.real x) := by
  have hnp : ¬ (p < 0) := by omega
  have hpw : (SrcType.float .fp32).ptxWidth = some .w32 := rfl
  unfold Spec.Lowering.read
  simp only [hnp, ↓reduceIte, hpw, Option.bind_some, load_cellFnMem_of_rd hrd, SrcType.decode]

theorem read_cellFnMem_int32_of_rd {m : Mem 𝕜} {p z : ℤ}
    (hp : 0 ≤ p) (hz0 : 0 ≤ z) (hz31 : z < 2 ^ 31)
    (hrd : m.rd p.toNat = some ⟨.w32, .int z⟩) :
    Spec.Lowering.read (CellFnMem.of m) p (.int .w32 true) = some (.int z) := by
  have hnp : ¬ (p < 0) := by omega
  have hlt : z < 2 ^ (Width.w32.bits - 1) := by simp [Width.bits]; omega
  unfold Spec.Lowering.read
  simp only [hnp, ↓reduceIte, SrcType.ptxWidth, Option.bind_some,
    load_cellFnMem_of_rd hrd, SrcType.decode, hlt]

theorem elemHolds_none_of_eq {v : SrcValue 𝕜} :
    Tolerance.ElemHolds none (some v) (some v) := by
  simp [Tolerance.ElemHolds, SrcValue.Same]

/-! ## 4. `M₀` Load & `IntFits` Helpers -/

theorem intFits_of_num (w : Width) (fmt : FloatFormat) (x : ExtReal 𝕜) :
    (Val.num fmt x).IntFits w := trivial

theorem load_fp32_intFits {M₀ : Mem 𝕜} {a : Nat} {x : ExtReal 𝕜}
    (hld : M₀.load a .w32 = some (.num .fp32 x)) :
    ∀ v, M₀.load a .w32 = some v → v.IntFits .w32 := by
  intro v hv
  rw [hld] at hv; injection hv with hv; subst hv
  trivial

theorem load_int32_of_same {M₀ : Mem 𝕜} {p : ℤ} {x : ℤ}
    (h : SrcValue.Same (Spec.Lowering.read M₀ p (.int .w32 true)) (some (.int x))) :
    0 ≤ p ∧ ∃ z : ℤ, M₀.load p.toNat .w32 = some (.int z) ∧
      (if z < 2 ^ 31 then z else z - 2 ^ 32) = x := by
  unfold Spec.Lowering.read at h
  split_ifs at h with hp
  · simp [SrcValue.Same] at h
  · simp only [SrcType.ptxWidth, Option.bind_eq_bind, Option.bind_some] at h
    cases hld : MemRead.load M₀ p.toNat .w32 with
    | none => rw [hld] at h; simp [SrcValue.Same] at h
    | some v =>
      rw [hld] at h
      cases v with
      | int z =>
        simp only [SrcType.decode, Width.bits, Option.bind_some, SrcValue.Same,
          Option.some.injEq, SrcValue.int.injEq] at h
        exact ⟨by omega, z, hld, h⟩
      | num _ _ | pair _ _ => simp [SrcType.decode, SrcValue.Same] at h

/-- Evaluate `Spec.Lowering.eval` on a scalar float `.param` variable directly from `MemRead.load`. -/
theorem eval_var_float_param {binding : Binding} {params : List Param} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (nm : String) (p : Param) (subOff : Nat) (fmt : FloatFormat) (w : Width) (x : ExtReal 𝕜)
    (hbind : binding nm = some (.param p.name subOff (.float fmt)))
    (hfind : params.find? (fun q => q.name == p.name) = some p)
    (hw : (SrcType.float fmt).ptxWidth = some w)
    (hload : MemRead.load L.param (p.offset + subOff) w = some (.num fmt x)) :
    Spec.Lowering.eval binding params L M₀ (.var nm) = some (.real x) := by
  have hcast : ((p.offset : ℤ) + (subOff : ℤ)) = ((p.offset + subOff : Nat) : ℤ) := by push_cast; rfl
  simp only [Spec.Lowering.eval, Spec.Lowering.srcVar, hbind, hfind, Option.bind_eq_bind, Option.bind_some]
  unfold Spec.Lowering.read
  rw [hcast]
  have hnotlt : ¬ (((p.offset + subOff : Nat) : ℤ) < 0) := by omega
  simp only [hnotlt, ↓reduceIte, Int.toNat_natCast, hw, Option.bind_some, hload, SrcType.decode]

/-! ## 5. Single-CTA, Single-Thread In-Place Execution Soundness (e.g. `scalar_axpy`) -/

/-- For a single-CTA (`m = 1`), single-thread (`n = 1`) collective-free, async-free kernel with
a single global store `sw` whose preceding instructions only read `M₀` (so `g.global = M₀` holds
until the store executes, and after the store executes no further global writes occur), any
finished execution `g_f` reachable via `SGridStep*` satisfies `g_f.global.rd a = some ⟨sw.width, v⟩`
with `Val.Agree sw.width u v` — even when the store overwrites an address previously read in-place! -/
theorem sgrid_single_thread_inplace_sound {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {envV : Var → Option (Val 𝕜)} {R_env : Nat → Width → Prop}
    {sw : SymGlobalWrite} {body : Stmt}
    (sim : ∀ i : Fin 1, ThreadSim (L.cta 0) i.val envV M₀ R_env [sw] body)
    (aux : CTAAuxSound (L.cta 0) (fun _ : Fin 1 => envV) M₀ (fun _ : Fin 1 => R_env)
      (fun _ : Fin 1 => [sw]) body sim)
    (hnoClc : ∀ loc, aux.localInv loc → ∀ op ∈ loc.inflight, (op matches .clcCancel ..) = false)
    (hnoReadAfter : ∀ σ st, (sim 0).inv σ st → (sim 0).execd σ sw →
      ∀ sh st' sh', sexec (L.cta 0) 0 st sh = some (.next st' sh') →
      sh'.global = sh.global ∧
      ∃ σ', (sim 0).inv σ' st' ∧ (sim 0).execd σ' sw)
    (regs : Fin 1 → Fin 1 → RegFile 𝕜)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    {a : Nat} (hrun_sw : sw.RunsAt envV M₀ a)
    {g_f : SGridConfig 𝕜 1 1}
    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)
    (hfin : g_f.Finished) :
    ∃ v : Val 𝕜,
      g_f.global.rd a = some ⟨sw.width, v⟩ ∧
      ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v := by
  let P (g : SGridConfig 𝕜 1 1) : Prop :=
    ∃ σ : (sim 0).State,
      (g.ctas 0).phase ≠ .canceled ∧
      aux.localInv (g.cta 0).sh.toCTALocal ∧
      (sim 0).inv σ ((g.cta 0).threads 0) ∧
      ((¬ (sim 0).execd σ sw ∧ g.global = M₀) ∨
       ((sim 0).execd σ sw ∧ ∃ v : Val 𝕜,
          g.global.rd a = some ⟨sw.width, v⟩ ∧
          ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v))
  have hinit : P (SGridConfig.init body L regs M₀) := by
    refine ⟨(sim 0).init (regs 0 0), by simp [SGridConfig.init], aux.init_local, ?_, Or.inl ⟨?_, rfl⟩⟩
    · have hsb : (L.cta 0).sharedBase 0 = L.sharedBase 0 := by
        simp [Launch.sharedBase, Launch.clustered, Launch.cta, hcluster, Dim3.size]
      simpa [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init, hsb] using (sim 0).init_inv (regs 0 0)
    · exact fun h => (sim 0).init_execd (regs 0 0) sw h
  have hstep : ∀ {g g' : SGridConfig 𝕜 1 1}, P g → SGridStep L g g' → P g' := by
    intro g g' hP hst
    obtain ⟨σ, hnc, hloc, hinv, hmem⟩ := hP
    cases hst with
    | @clc c j rank targets multicast victim sh' hin _ _ =>
      have hc0 : c = 0 := Fin.eq_zero c
      subst hc0
      have hne := hnoClc _ hloc _ (List.mem_of_getElem? hin)
      simp at hne
    | @cta c s hnc' hs =>
      have hc0 : c = 0 := Fin.eq_zero c
      subst hc0
      cases hs with
      | thread hst_step =>
        rename_i i st' sh'
        have hi0 : i = 0 := Fin.eq_zero i
        subst hi0
        have hloc' := aux.thread_local (g.cta 0) 0 σ st' sh' hinv hloc hst_step
        simp only [SCTAConfig.step?] at hst_step
        split at hst_step
        · rename_i hrun_th
          rcases hmem with ⟨hnex, hglobM0⟩ | ⟨hex, v, hvrd, hvag⟩
          · have hreads_eq : ∀ a_r w_r, R_env a_r w_r → (g.cta 0).sh.global.load a_r w_r = M₀.load a_r w_r := by
              intro a_r w_r _; change g.global.load a_r w_r = M₀.load a_r w_r; rw [hglobM0]
            obtain ⟨σ', ops, hinv', hglob', hops_m, hex_iff⟩ :=
              (sim 0).step_sound σ ((g.cta 0).threads 0) st' (g.cta 0).sh sh' hinv hrun_th hreads_eq hst_step
            refine ⟨σ', by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
            · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
            · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv'
            · cases ops with
              | nil =>
                have hnex' : ¬ (sim 0).execd σ' sw := by
                  intro h; rw [hex_iff] at h
                  rcases h with h | ⟨_, _, _, hm⟩
                  · exact hnex h
                  · cases hm
                left
                refine ⟨hnex', ?_⟩
                change sh'.global = M₀
                rw [hglob', List.foldl_nil]; exact hglobM0
              | cons op rest =>
                rcases op with ⟨sw0, a0, w0, v0⟩
                have hmem0 : sw0 = sw := List.mem_singleton.mp (hops_m _ List.mem_cons_self).1
                have hmatch0 := (hops_m _ List.mem_cons_self).2
                subst hmem0
                have ha0_eq : a0 = a := by
                  have h1 := hmatch0.2.1.2.1; have h2 := hrun_sw.2.1
                  rw [h1] at h2; injection h2 with h2; injection h2 with h2; exact_mod_cast h2
                have hw0_eq : w0 = sw0.width := hmatch0.1.symm
                subst ha0_eq; subst hw0_eq
                have hex' : (sim 0).execd σ' sw0 := (hex_iff sw0).mpr (Or.inr ⟨a0, sw0.width, v0, List.mem_cons_self⟩)
                have hfold : ∀ (ls : List (SymGlobalWrite × Nat × Width × Val 𝕜)) (m0 : Mem 𝕜) (v_cur : Val 𝕜),
                    (∀ x ∈ ls, x.1 = sw0 ∧ WriteMatches envV M₀ sw0 x.2.1 x.2.2.1 x.2.2.2) →
                    m0.rd a0 = some ⟨sw0.width, v_cur⟩ →
                    (∀ u, sw0.val.evalVal envV M₀ = some u → Val.Agree sw0.width u v_cur) →
                    ∃ vf : Val 𝕜, (ls.foldl (fun m op => m.store op.2.1 op.2.2.1 op.2.2.2) m0).rd a0 = some ⟨sw0.width, vf⟩ ∧
                      ∀ u, sw0.val.evalVal envV M₀ = some u → Val.Agree sw0.width u vf := by
                  intro ls
                  induction ls with
                  | nil => intro m0 vc _ hrd hag; exact ⟨vc, hrd, hag⟩
                  | cons hd tl ih =>
                    intro m0 vc hall _ _
                    obtain ⟨h1_eq, hmd⟩ := hall hd List.mem_cons_self
                    have ha_hd : hd.2.1 = a0 := by
                      have h1 := hmd.2.1.2.1; have h2 := hrun_sw.2.1
                      rw [h1] at h2; injection h2 with h2; injection h2 with h2; exact_mod_cast h2
                    have hw_hd : hd.2.2.1 = sw0.width := hmd.1.symm
                    rw [List.foldl_cons]
                    apply ih (m0.store hd.2.1 hd.2.2.1 hd.2.2.2) hd.2.2.2
                      (fun x hx => hall x (List.mem_cons_of_mem _ hx))
                    · rw [ha_hd, hw_hd]; exact Mem.rd_store_self _ _ _ _
                    · rw [← hw_hd]; exact hmd.2.2
                have hbase_rd : (M₀.store a0 sw0.width v0).rd a0 = some ⟨sw0.width, v0⟩ :=
                  Mem.rd_store_self _ _ _ _
                have hall_rest : ∀ x ∈ rest, x.1 = sw0 ∧ WriteMatches envV M₀ sw0 x.2.1 x.2.2.1 x.2.2.2 := by
                  intro x hx
                  have hm := hops_m x (List.mem_cons_of_mem _ hx)
                  have hx1 : x.1 = sw0 := List.mem_singleton.mp hm.1
                  exact ⟨hx1, hx1 ▸ hm.2⟩
                obtain ⟨vf, hvf_rd, hvf_ag⟩ := hfold rest (M₀.store a0 sw0.width v0) v0 hall_rest hbase_rd hmatch0.2.2
                right
                refine ⟨hex', vf, ?_, hvf_ag⟩
                change sh'.global.rd a0 = some ⟨sw0.width, vf⟩
                rw [hglob', List.foldl_cons]
                have hgm0 : (g.cta 0).sh.global = M₀ := hglobM0
                rw [hgm0]; exact hvf_rd
          · obtain ⟨hgl_eq, σ', hinv', hex'⟩ := hnoReadAfter σ ((g.cta 0).threads 0) hinv hex (g.cta 0).sh st' sh' hst_step
            refine ⟨σ', by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, Or.inr ⟨hex', v, ?_, hvag⟩⟩
            · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
            · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv'
            · change sh'.global.rd a = some ⟨sw.width, v⟩
              rw [hgl_eq]; exact hvrd
        · cases hst_step
      | barFire hbar =>
        rename_i key
        have hloc' := aux.bar_local (g.cta 0) key hloc hbar
        refine ⟨σ, by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
        · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
          by_cases hcond : ((g.ctas 0).threads 0).th.status = .atBar key.2 ∧ (L.cta (0 : Fin 1).val).rankOf (0 : Fin 1).val = key.1
          · simp only [hcond, ↓reduceIte]
            exact (sim 0).bar_resume σ ((g.cta 0).threads 0) key.2 hinv hcond.1
          · simp only [hcond, ↓reduceIte]; exact hinv
        · exact hmem
      | clusterFire hcl =>
        have hloc' := aux.cluster_local (g.cta 0) hloc hcl
        refine ⟨σ, by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hinv
        · exact hmem
      | asyncComplete hin hready hperf =>
        rename_i j op rs sh'
        obtain ⟨hgl, hloc', σ'', hinv'', hex''⟩ := aux.async_sound (g.cta 0) (fun k => (Fin.eq_zero k) ▸ σ) j op rs sh'
          hloc (fun k => by cases Fin.eq_zero k; exact hinv) hin hready hperf
        refine ⟨σ'' 0, by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
        · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte]
          exact hinv'' 0
        · change (¬ (sim 0).execd (σ'' 0) sw ∧ sh'.global = M₀) ∨
            ((sim 0).execd (σ'' 0) sw ∧ ∃ v, sh'.global.rd a = some ⟨sw.width, v⟩ ∧
              ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v)
          rw [hex'' 0 sw, hgl]; exact hmem
      | warp hgrp hearly hwarp =>
        rename_i t₀ ws ths sh'
        obtain ⟨hgl, hloc', σ'', hinv'', hex''⟩ := aux.warp_sound (g.cta 0) (fun k => (Fin.eq_zero k) ▸ σ) t₀ ws ths sh'
          hloc (fun k => by cases Fin.eq_zero k; exact hinv) hgrp hearly hwarp
        refine ⟨σ'' 0, by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
        · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte]
          exact hinv'' 0
        · change (¬ (sim 0).execd (σ'' 0) sw ∧ sh'.global = M₀) ∨
            ((sim 0).execd (σ'' 0) sw ∧ ∃ v, sh'.global.rd a = some ⟨sw.width, v⟩ ∧
              ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v)
          rw [hex'' 0 sw, hgl]; exact hmem
      | pairEarly hgrp hpair =>
        rename_i t₀ ws sh'
        have hgl : sh'.global = (g.cta 0).sh.global := pairEarly_global_eq hpair
        obtain ⟨hloc', σ'', hinv'', hex''⟩ := aux.pair_sound (g.cta 0) (fun k => (Fin.eq_zero k) ▸ σ) t₀ ws sh'
          hloc (fun k => by cases Fin.eq_zero k; exact hinv) hgrp hpair
        refine ⟨σ'' 0, by simp [SGridConfig.setPhase, SGridConfig.set, upd], ?_, ?_, ?_⟩
        · simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc'
        · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte]
          exact hinv'' 0
        · change (¬ (sim 0).execd (σ'' 0) sw ∧ sh'.global = M₀) ∨
            ((sim 0).execd (σ'' 0) sw ∧ ∃ v, sh'.global.rd a = some ⟨sw.width, v⟩ ∧
              ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v)
          rw [hex'' 0 sw, hgl]; exact hmem
  have hP_all : ∀ g : SGridConfig 𝕜 1 1,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g → P g := by
    intro g hg
    induction hg with
    | refl => exact hinit
    | tail _ hst ih => exact hstep ih hst
  obtain ⟨σ, hnc, _, hinv, hmem⟩ := hP_all g_f hrun
  have hex : (sim 0).execd σ sw :=
    (sim 0).done_complete σ ((g_f.cta 0).threads 0) hinv (hfin 0 0 hnc) sw List.mem_cons_self a hrun_sw
  rcases hmem with ⟨hnex, _⟩ | ⟨_, v, hrd, hag⟩
  · exact False.elim (hnex hex)
  · exact ⟨v, hrd, hag⟩

/-! ## 5. General Branching `Stmt` Symbolic Executor (`symExecStmtFull`)

Extends `Reconstruct.StmtCert.symExecStmt` to support `.ite c s₁ s₂` containing global writes
whenever `r.guard c` is a total integer predicate (`isTotalPred (defIntVar E) gc = true`),
via guarded writes (`guardWrites`) and `retagThreadSim`. -/

/-- Conjoin a path guard `g` onto a list of symbolic global writes. -/
def guardWrites (g : SymTerm) (ws : List SymGlobalWrite) : List SymGlobalWrite :=
  ws.map fun sw => { sw with guard := mkAndSimple g sw.guard }

theorem evalVal_mk1_pnot_eq {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {gt : SymTerm} :
    (SymTerm.mk1 .pnot gt).evalVal envV M₀ = (SymTerm.app1 .pnot gt).evalVal envV M₀ := by
  cases gt with
  | const z => simp [SymTerm.mk1, SymTerm.evalVal, Fn1.evalVal, Fn1.isData, Fn1.eval]
  | unknown => simp [SymTerm.mk1, SymTerm.evalVal]
  | var _ => rfl
  | app1 f _ => cases f <;> simp [SymTerm.mk1, SymTerm.laneHalf, SymTerm.truncOfZext]
  | app2 f _ _ =>
    cases f with
    | ibin op _ => cases op <;> simp [SymTerm.mk1, SymTerm.halfOfOr]
    | _ => simp [SymTerm.mk1, SymTerm.halfOfPack, SymTerm.laneHalf]
  | app3 f _ _ _ => cases f <;> simp [SymTerm.mk1, SymTerm.laneHalf]

theorem evalVal_mk1_pnot_one {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {gt : SymTerm}
    (h0 : gt.evalVal envV M₀ = some (.int 0)) :
    (SymTerm.mk1 .pnot gt).evalVal envV M₀ = some (.int 1) := by
  rw [evalVal_mk1_pnot_eq]
  simp [SymTerm.evalVal, h0, Fn1.evalVal, Fn1.isData, Fn1.eval]

theorem evalVal_mk1_pnot_zero {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {gt : SymTerm}
    (h1 : gt.evalVal envV M₀ = some (.int 1)) :
    (SymTerm.mk1 .pnot gt).evalVal envV M₀ = some (.int 0) := by
  rw [evalVal_mk1_pnot_eq]
  simp [SymTerm.evalVal, h1, Fn1.evalVal, Fn1.isData, Fn1.eval]

theorem evalVal_mkAndSimple_one_iff {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {a b : SymTerm}
    (ha : a.evalVal envV M₀ = some (.int 1))
    (hb_bool : ∃ bv : Bool, b.evalVal envV M₀ = some (.int (if bv then 1 else 0))) :
    (mkAndSimple a b).evalVal envV M₀ = some (.int 1) ↔ b.evalVal envV M₀ = some (.int 1) := by
  constructor
  · intro h
    obtain ⟨bv, hbv⟩ := hb_bool
    cases bv with
    | true => exact hbv
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte] at hbv
      unfold mkAndSimple at h
      split_ifs at h with h1 h2
      · rw [hbv] at h; cases h
      · have hb1 : b = .const 1 := beq_iff_eq.mp h2
        subst hb1; simp [SymTerm.evalVal] at hbv
      · simp [SymTerm.evalVal, ha, hbv, Fn2.evalVal, Fn2.isData, Fn2.eval] at h
  · exact evalVal_mkAndSimple_one ha

theorem evalVal_mkAndSimple_zero_left {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {a b : SymTerm}
    (ha : a.evalVal envV M₀ = some (.int 0))
    (hb_bool : ∃ bv : Bool, b.evalVal envV M₀ = some (.int (if bv then 1 else 0))) :
    (mkAndSimple a b).evalVal envV M₀ ≠ some (.int 1) := by
  intro h
  obtain ⟨bv, hbv⟩ := hb_bool
  unfold mkAndSimple at h
  split_ifs at h with h1 h2
  · have ha1 : a = .const 1 := beq_iff_eq.mp h1
    subst ha1; simp [SymTerm.evalVal] at ha
  · rw [ha] at h; cases h
  · simp [SymTerm.evalVal, ha, hbv, Fn2.evalVal, Fn2.isData, Fn2.eval] at h

/-- Retag the static write-list of a `ThreadSim` via a guard-preserving write map `f`. -/
def retagThreadSim {L : Launch 𝕜} {tid : Nat} {envV : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜}
    {R_env : Nat → Width → Prop} {ws₁ ws₂ : List SymGlobalWrite} {body : Stmt}
    (ts : ThreadSim L tid envV M₀ R_env ws₁ body)
    (f : SymGlobalWrite → SymGlobalWrite)
    (hmem : ∀ sw ∈ ws₁, f sw ∈ ws₂)
    (hruns : ∀ sw ∈ ws₁, ∀ a, (f sw).RunsAt envV M₀ a ↔ sw.RunsAt envV M₀ a)
    (hmatch : ∀ sw ∈ ws₁, ∀ a w v, WriteMatches envV M₀ sw a w v → WriteMatches envV M₀ (f sw) a w v)
    (hcov : ∀ sw₂ ∈ ws₂, ∀ a, sw₂.RunsAt envV M₀ a → ∃ sw₁ ∈ ws₁, f sw₁ = sw₂) :
    ThreadSim L tid envV M₀ R_env ws₂ body where
  State := ts.State
  init := ts.init
  inv := ts.inv
  execd σ sw₂ := ∃ sw₁ ∈ ws₁, f sw₁ = sw₂ ∧ ts.execd σ sw₁
  init_inv := ts.init_inv
  init_execd rf sw₂ := by
    rintro ⟨sw₁, _, _, hex⟩
    exact ts.init_execd rf sw₁ hex
  step_sound σ st st' sh sh' hinv hrun hreads hstep := by
    obtain ⟨σ', ops, hinv', hglob', hops, hex_iff⟩ := ts.step_sound σ st st' sh sh' hinv hrun hreads hstep
    let ops' : List (SymGlobalWrite × Nat × Width × Val 𝕜) :=
      ops.map fun (sw, a, w, v) => (f sw, a, w, v)
    have hfold : ops'.foldl (fun g (_, a, w, v) => g.store a w v) sh.global =
        ops.foldl (fun g (_, a, w, v) => g.store a w v) sh.global := by
      simp only [ops', List.foldl_map]
    refine ⟨σ', ops', hinv', hglob'.trans hfold.symm, ?_, ?_⟩
    · intro e he
      simp only [ops', List.mem_map] at he
      obtain ⟨⟨sw, a, w, v⟩, hm, rfl⟩ := he
      obtain ⟨hsw_in, hwm⟩ := hops (sw, a, w, v) hm
      exact ⟨hmem sw hsw_in, hmatch sw hsw_in a w v hwm⟩
    · intro sw₂
      constructor
      · rintro ⟨sw₁, hsw₁, rfl, hex'⟩
        rcases (hex_iff sw₁).mp hex' with hex | ⟨a, w, v, hm⟩
        · exact Or.inl ⟨sw₁, hsw₁, rfl, hex⟩
        · right
          refine ⟨a, w, v, ?_⟩
          simp only [ops', List.mem_map]
          exact ⟨(sw₁, a, w, v), hm, rfl⟩
      · rintro (⟨sw₁, hsw₁, rfl, hex⟩ | ⟨a, w, v, hm⟩)
        · exact ⟨sw₁, hsw₁, rfl, (hex_iff sw₁).mpr (Or.inl hex)⟩
        · simp only [ops', List.mem_map] at hm
          obtain ⟨⟨sw₁, a', w', v'⟩, hm0, heq⟩ := hm
          injection heq with hfeq hrest
          injection hrest with haeq hrest2
          injection hrest2 with hweq hveq
          subst haeq; subst hweq; subst hveq
          have hsw₁ : sw₁ ∈ ws₁ := (hops (sw₁, a', w', v') hm0).1
          exact ⟨sw₁, hsw₁, hfeq, (hex_iff sw₁).mpr (Or.inr ⟨a', w', v', hm0⟩)⟩
  bar_resume := ts.bar_resume
  done_complete σ st hinv hdone sw₂ hsw₂ a hrun₂ := by
    obtain ⟨sw₁, hsw₁, rfl⟩ := hcov sw₂ hsw₂ a hrun₂
    exact ⟨sw₁, hsw₁, rfl, ts.done_complete σ st hinv hdone sw₁ hsw₁ a ((hruns sw₁ hsw₁ a).mp hrun₂)⟩

/-- Purely computable branching symbolic executor extending `symExecStmt` to `.ite` with writes
    whenever the branch condition is a total integer predicate (`isTotalPred (defIntVar E) gc`). -/
def symExecStmtFull (block : Dim3) (E : KernelSummary) (r : SymRegs) : Stmt → Option SymExecResult
  | .skip => some ⟨r, [], [], [], [], false⟩
  | .instr gi => symExecStmt block E r (.instr gi)
  | .seq s₁ s₂ => do
    let o₁ ← symExecStmtFull block E r s₁
    let o₂ ← symExecStmtFull block E o₁.regs s₂
    if o₁.mayExit && !o₂.writes.isEmpty then none
    else if !o₁.writes.isEmpty && !o₂.writes.isEmpty then none
    else some ⟨o₂.regs, o₁.writes ++ o₂.writes, o₁.reads ++ o₂.reads,
               o₁.stvBases ++ o₂.stvBases, o₁.iteGuards ++ o₂.iteGuards,
               o₁.mayExit || o₂.mayExit⟩
  | .ite c s₁ s₂ => do
    let defV := defIntVar E
    let gc := r.guard c
    let o₁ ← symExecStmtFull block E r s₁
    let o₂ ← symExecStmtFull block E r s₂
    if o₁.mayExit == o₂.mayExit && isTotalPred defV gc then
      some ⟨mergeSimple gc o₁.regs o₂.regs,
            guardWrites gc o₁.writes ++ guardWrites (SymTerm.mk1 .pnot gc) o₂.writes,
            guardReads gc o₁.reads ++ guardReads (SymTerm.mk1 .pnot gc) o₂.reads,
            o₁.stvBases ++ o₂.stvBases,
            o₁.iteGuards ++ o₂.iteGuards,
            o₁.mayExit⟩
    else if o₁.writes.isEmpty && o₂.writes.isEmpty && o₁.mayExit == o₂.mayExit then
      some ⟨mergeSimple gc o₁.regs o₂.regs, [],
            guardReads gc o₁.reads ++ guardReads (SymTerm.mk1 .pnot gc) o₂.reads,
            o₁.stvBases ++ o₂.stvBases,
            gc :: (o₁.iteGuards ++ o₂.iteGuards),
            o₁.mayExit⟩
    else none
  | .doWhile _ _ => none

theorem symExecStmtFull_base {block : Dim3} {E : KernelSummary} :
    ∀ {s : Stmt} {r : SymRegs} {res : SymExecResult},
      symExecStmtFull block E r s = some res → res.regs.base = r.base
  | .skip, _, _, h => by simp [symExecStmtFull] at h; subst h; rfl
  | .instr _, _, _, h => symExecStmt_base h
  | .seq s₁ s₂, _, _, h => by
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin; cases hfin
    exact (symExecStmtFull_base h2).trans (symExecStmtFull_base h1)
  | .ite _ s₁ s₂, _, _, h => by
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin <;> (cases hfin; exact (base_mergeSimple _ o₁.regs o₂.regs).trans (symExecStmtFull_base h1))
  | .doWhile _ _, _, _, h => by simp [symExecStmtFull] at h

/-- Helper: every write produced by `symExecStmtFull` has a boolean-valued guard (`0` or `1`). -/
theorem symExecStmtFull_guards_bool
    {block : Dim3} {E : KernelSummary} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hL : E.LaunchFits block L) (c : Fin L.nctaid.size) (i_th : Fin E.ntid) :
    ∀ {s : Stmt} {r : SymRegs} {res : SymExecResult},
      symExecStmtFull block E r s = some res →
      ∀ sw ∈ res.writes,
        ∃ b : Bool, sw.guard.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int (if b then 1 else 0))
  | .skip, _, _, h => by simp [symExecStmtFull] at h; subst h; intro _ hm; cases hm
  | .instr gi, r, res, h => by
    have hvar := defTotalInt_of_launchFits hL c i_th
    simp only [symExecStmtFull, symExecStmt] at h
    cases hi : gi.instr with
    | ret =>
      rw [hi] at h; cases h; intro _ hm; cases hm
    | st sp t w a v =>
      rw [hi] at h
      cases sp with
      | global =>
        dsimp only at h
        split_ifs at h with hc
        cases h
        simp only [Bool.and_eq_true] at hc
        intro sw hm
        rw [List.mem_singleton.mp hm]
        exact evalVal_isBool_of_totalPred M₀ hvar hc.1.2
      | shared | param | generic => simp [stepInstrVal] at h
    | stv sp t w a vs =>
      rw [hi] at h
      cases sp with
      | global =>
        dsimp only at h
        split_ifs at h with hc
        cases h
        simp only [Bool.and_eq_true] at hc
        intro sw hm
        simp only [List.mem_map] at hm
        obtain ⟨_, _, rfl⟩ := hm
        exact evalVal_isBool_of_totalPred M₀ hvar hc.1.2
      | shared | param | generic => simp [stepInstrVal] at h
    | _ =>
      rw [hi] at h; dsimp only at h
      cases hs : stepInstrVal block E r _ with
      | none => rw [hs] at h; simp at h
      | some p =>
        rw [hs] at h; dsimp only at h
        split_ifs at h; cases h
        intro _ hm; cases hm
  | .seq s₁ s₂, r, res, h => by
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin; cases hfin
    intro sw hm
    rcases List.mem_append.mp hm with hm1 | hm2
    · exact symExecStmtFull_guards_bool hL c i_th h1 sw hm1
    · exact symExecStmtFull_guards_bool hL c i_th h2 sw hm2
  | .ite c_g s₁ s₂, r, res, h => by
    have hvar := defTotalInt_of_launchFits hL c i_th
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin with hc1 hc2
    · cases hfin
      simp only [Bool.and_eq_true] at hc1
      obtain ⟨bg, hbg⟩ := evalVal_isBool_of_totalPred M₀ hvar hc1.2
      intro sw hm
      rcases List.mem_append.mp hm with hm1 | hm2
      · simp only [guardWrites, List.mem_map] at hm1
        obtain ⟨sw0, hsw0, rfl⟩ := hm1
        obtain ⟨bw, hbw⟩ := symExecStmtFull_guards_bool hL c i_th h1 sw0 hsw0
        refine ⟨bg && bw, ?_⟩
        cases bg <;> cases bw
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_self] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · exact hbg
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · have : r.guard c_g = .const 1 := beq_iff_eq.mp h1'
            rw [this] at hbg; simp [SymTerm.evalVal] at hbg
          · exact hbg
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.true_and] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · have : sw0.guard = .const 1 := beq_iff_eq.mp h2'
            rw [this] at hbw; simp [SymTerm.evalVal] at hbw
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [↓reduceIte, Bool.and_self] at hbg hbw ⊢
          exact evalVal_mkAndSimple_one hbg hbw
      · simp only [guardWrites, List.mem_map] at hm2
        obtain ⟨sw0, hsw0, rfl⟩ := hm2
        obtain ⟨bw, hbw⟩ := symExecStmtFull_guards_bool hL c i_th h2 sw0 hsw0
        have hnotg : (SymTerm.mk1 .pnot (r.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ =
            some (.int (if !bg then 1 else 0)) := by
          cases bg
          · simpa using evalVal_mk1_pnot_one (by simpa using hbg)
          · simpa using evalVal_mk1_pnot_zero (by simpa using hbg)
        refine ⟨(!bg) && bw, ?_⟩
        cases bg <;> cases bw
        · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, Bool.true_and] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · have : sw0.guard = .const 1 := beq_iff_eq.mp h2'
            rw [this] at hbw; simp [SymTerm.evalVal] at hbw
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.not_false, ↓reduceIte, Bool.and_self] at hnotg hbw ⊢
          exact evalVal_mkAndSimple_one hnotg hbw
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · exact hnotg
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.false_and] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · have : SymTerm.mk1 .pnot (r.guard c_g) = .const 1 := beq_iff_eq.mp h1'
            rw [this] at hnotg; simp [SymTerm.evalVal] at hnotg
          · exact hnotg
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
    · cases hfin; intro _ hm; cases hm
  | .doWhile _ _, _, _, h => by simp [symExecStmtFull] at h

/-- **Soundness of `symExecStmtFull`**: for ANY structured statement `s` (including `.ite` with
    writes!), produces a `SymStmt` derivation together with a guard-preserving write map `f`
    into `res.writes`. -/
theorem symExecStmtFull_sound
    {block : Dim3} {E : KernelSummary} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (c : Fin L.nctaid.size) (i_th : Fin E.ntid) :
    ∀ {s : Stmt} {r : SymRegs} {res : SymExecResult},
      symExecStmtFull block E r s = some res →
      (∀ a_r w_r, readsFootprint (gridEnvV L E.ntid c i_th) M₀ res.reads a_r w_r →
        ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r) →
      (∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64) →
      (∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int (if b then 1 else 0))) →
      ∃ (ws_act : List SymGlobalWrite) (f : SymGlobalWrite → SymGlobalWrite),
        SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
          (readsFootprint (gridEnvV L E.ntid c i_th) M₀ res.reads)
          r s res.regs ws_act res.mayExit ∧
        (∀ sw ∈ ws_act, f sw ∈ res.writes) ∧
        (∀ sw ∈ ws_act, ∀ a, (f sw).RunsAt (gridEnvV L E.ntid c i_th) M₀ a ↔
          sw.RunsAt (gridEnvV L E.ntid c i_th) M₀ a) ∧
        (∀ sw ∈ ws_act, ∀ a w v, WriteMatches (gridEnvV L E.ntid c i_th) M₀ sw a w v →
          WriteMatches (gridEnvV L E.ntid c i_th) M₀ (f sw) a w v) ∧
        (∀ sw₂ ∈ res.writes, ∀ a, sw₂.RunsAt (gridEnvV L E.ntid c i_th) M₀ a →
          ∃ sw₁ ∈ ws_act, f sw₁ = sw₂)
  | .skip, r, res, h, _, _, _ => by
    simp only [symExecStmtFull, Option.some.injEq] at h; subst h
    exact ⟨[], id, .skip r, fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h,
      fun _ hm => by cases hm⟩
  | .instr gi, r, res, h, hfitM0, hstv, hite => by
    have hs := symExecStmt_sound hL hcluster hbx hby hbz hbsize c i_th h hfitM0 hstv hite
    exact ⟨res.writes, id, hs, fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h,
      fun sw₂ hm _ _ => ⟨sw₂, hm, rfl⟩⟩
  | .seq s₁ s₂, r, res, h, hfitM0, hstv, hite => by
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    by_cases hbad1 : (o₁.mayExit && !o₂.writes.isEmpty) = true
    · simp only [hbad1, ↓reduceIte, reduceCtorEq] at hfin
    simp only [hbad1, Bool.false_eq_true, ↓reduceIte] at hfin
    by_cases hbad2 : (!o₁.writes.isEmpty && !o₂.writes.isEmpty) = true
    · simp only [hbad2, ↓reduceIte, reduceCtorEq] at hfin
    simp only [hbad2, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hfin
    subst hfin
    obtain ⟨ws₁, f₁, hs₁, hmem₁, hruns₁, hmatch₁, hcov₁⟩ :=
      symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h1
        (fun a w hr v hv => hfitM0 a w (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) hr) v hv)
        (fun b hb => hstv b (List.mem_append_left _ hb))
        (fun g hg => hite g (List.mem_append_left _ hg))
    obtain ⟨ws₂, f₂, hs₂, hmem₂, hruns₂, hmatch₂, hcov₂⟩ :=
      symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h2
        (fun a w hr v hv => hfitM0 a w (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) hr) v hv)
        (fun b hb => hstv b (List.mem_append_right _ hb))
        (fun g hg => hite g (List.mem_append_right _ hg))
    have hseq : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
        (readsFootprint (gridEnvV L E.ntid c i_th) M₀ (o₁.reads ++ o₂.reads))
        r (.seq s₁ s₂) o₂.regs (ws₁ ++ ws₂) (o₁.mayExit || o₂.mayExit) := by
      refine .seq (fun he1 sw hmem a hrun => ?_)
        (symStmt_mono_reads (fun _ _ hr => readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) hr) hs₁)
        (symStmt_mono_reads (fun _ _ hr => readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) hr) hs₂)
      have hemp : o₂.writes = [] := by
        rw [he1, Bool.true_and, Bool.not_eq_true'] at hbad1
        exact List.isEmpty_iff.mp (Bool.eq_true_of_not_eq_false hbad1)
      have hf2 := hmem₂ sw hmem
      rw [hemp] at hf2; cases hf2
    have hempty_disj : o₁.writes = [] ∨ o₂.writes = [] := by
      by_cases he1 : o₁.writes.isEmpty = true
      · exact Or.inl (List.isEmpty_iff.mp he1)
      · by_cases he2 : o₂.writes.isEmpty = true
        · exact Or.inr (List.isEmpty_iff.mp he2)
        · exfalso
          have h1' : o₁.writes.isEmpty = false := Bool.eq_false_iff.mpr he1
          have h2' : o₂.writes.isEmpty = false := Bool.eq_false_iff.mpr he2
          simp [h1', h2'] at hbad2
    rcases hempty_disj with ho1 | ho2
    · have hws1_nil : ws₁ = [] := by
        cases ws₁ with
        | nil => rfl
        | cons sw _ =>
          have := hmem₁ sw List.mem_cons_self
          rw [ho1] at this; cases this
      subst hws1_nil
      refine ⟨ws₂, f₂, by simpa using hseq, fun sw h => by simp [ho1, hmem₂ sw h], hruns₂, hmatch₂, ?_⟩
      intro sw₂ hsw₂ a hrun₂
      simp only [ho1, List.nil_append] at hsw₂
      exact hcov₂ sw₂ hsw₂ a hrun₂
    · have hws2_nil : ws₂ = [] := by
        cases ws₂ with
        | nil => rfl
        | cons sw _ =>
          have := hmem₂ sw List.mem_cons_self
          rw [ho2] at this; cases this
      subst hws2_nil
      refine ⟨ws₁, f₁, by simpa using hseq, fun sw h => by simp [ho2, hmem₁ sw h], hruns₁, hmatch₁, ?_⟩
      intro sw₂ hsw₂ a hrun₂
      simp only [ho2, List.append_nil] at hsw₂
      exact hcov₁ sw₂ hsw₂ a hrun₂
  | .ite c_g s₁ s₂, r, res, h, hfitM0, hstv, hite => by
    have hvar : DefTotalInt (gridEnvV L E.ntid c i_th) (defIntVar E) :=
      defTotalInt_of_launchFits hL c i_th
    simp only [symExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    by_cases hc1 : (o₁.mayExit == o₂.mayExit && isTotalPred (defIntVar E) (r.guard c_g)) = true
    · simp only [hc1, ↓reduceIte, Option.some.injEq] at hfin
      subst hfin
      simp only [Bool.and_eq_true, beq_iff_eq] at hc1
      obtain ⟨hexit_eq, hgtot⟩ := hc1
      obtain ⟨b, hb⟩ := evalVal_isBool_of_totalPred M₀ hvar hgtot
      cases b with
      | true =>
        simp only [↓reduceIte] at hb
        obtain ⟨ws₁, f₁, hs₁, hmem₁, hruns₁, hmatch₁, hcov₁⟩ :=
          symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h1
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) (readsFootprint_guardReads hb hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_left _ hb'))
            (fun g hg => hite g (List.mem_append_left _ hg))
        have hpost : ∀ rf : RegFile 𝕜, o₁.regs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimple (r.guard c_g) o₁.regs o₂.regs).DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimple (p := true)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun _ => hrf) (fun h' => by cases h')
        have hs1' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReads (r.guard c_g) o₁.reads ++ guardReads (SymTerm.mk1 .pnot (r.guard c_g)) o₂.reads))
            r s₁ o₁.regs ws₁ o₁.mayExit :=
          symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) (readsFootprint_guardReads hb hr)) hs₁
        let f : SymGlobalWrite → SymGlobalWrite := fun sw =>
          { f₁ sw with guard := mkAndSimple (r.guard c_g) (f₁ sw).guard }
        refine ⟨ws₁, f, .weaken (base_mergeSimple _ _ _) hpost (.ite_true hb hs1'), ?_, ?_, ?_, ?_⟩
        · intro sw hsw
          exact List.mem_append_left _ (List.mem_map.mpr ⟨f₁ sw, hmem₁ sw hsw, rfl⟩)
        · intro sw hsw a
          have hbool := symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h1 (f₁ sw) (hmem₁ sw hsw)
          rw [← hruns₁ sw hsw a]
          simp only [f, SymGlobalWrite.RunsAt]
          exact and_congr (evalVal_mkAndSimple_one_iff hb hbool) Iff.rfl
        · intro sw hsw a w v hwm
          have hwm1 := hmatch₁ sw hsw a w v hwm
          refine ⟨hwm1.1, ?_, hwm1.2.2⟩
          exact ⟨evalVal_mkAndSimple_one hb hwm1.2.1.1, hwm1.2.1.2⟩
        · intro sw₂ hsw₂ a hrun₂
          rcases List.mem_append.mp hsw₂ with hm1 | hm2
          · simp only [guardWrites, List.mem_map] at hm1
            obtain ⟨sw0, hsw0, rfl⟩ := hm1
            have hbool := symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h1 sw0 hsw0
            have hrun0 : sw0.RunsAt (gridEnvV L E.ntid c i_th) M₀ a :=
              ⟨(evalVal_mkAndSimple_one_iff hb hbool).mp hrun₂.1, hrun₂.2⟩
            obtain ⟨sw₁, hsw₁, hf1eq⟩ := hcov₁ sw0 hsw0 a hrun0
            exact ⟨sw₁, hsw₁, by simp [f, hf1eq]⟩
          · exfalso
            simp only [guardWrites, List.mem_map] at hm2
            obtain ⟨sw0, hsw0, rfl⟩ := hm2
            exact evalVal_mkAndSimple_zero_left (evalVal_mk1_pnot_zero hb)
              (symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h2 sw0 hsw0) hrun₂.1
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hb
        have hnot : (SymTerm.mk1 .pnot (r.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) :=
          evalVal_mk1_pnot_one hb
        obtain ⟨ws₂, f₂, hs₂, hmem₂, hruns₂, hmatch₂, hcov₂⟩ :=
          symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h2
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) (readsFootprint_guardReads hnot hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_right _ hb'))
            (fun g hg => hite g (List.mem_append_right _ hg))
        have hpost : ∀ rf : RegFile 𝕜, o₂.regs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimple (r.guard c_g) o₁.regs o₂.regs).DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimple (p := false)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun h' => by cases h') (fun _ => hrf)
        have hbase2 : (mergeSimple (r.guard c_g) o₁.regs o₂.regs).base = o₂.regs.base := by
          rw [base_mergeSimple, symExecStmtFull_base h1, ← symExecStmtFull_base h2]
        have hs2' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReads (r.guard c_g) o₁.reads ++ guardReads (SymTerm.mk1 .pnot (r.guard c_g)) o₂.reads))
            r s₂ o₂.regs ws₂ o₁.mayExit := by
          rw [hexit_eq]
          exact symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) (readsFootprint_guardReads hnot hr)) hs₂
        let f : SymGlobalWrite → SymGlobalWrite := fun sw =>
          { f₂ sw with guard := mkAndSimple (SymTerm.mk1 .pnot (r.guard c_g)) (f₂ sw).guard }
        refine ⟨ws₂, f, .weaken hbase2 hpost (.ite_false hb hs2'), ?_, ?_, ?_, ?_⟩
        · intro sw hsw
          exact List.mem_append_right _ (List.mem_map.mpr ⟨f₂ sw, hmem₂ sw hsw, rfl⟩)
        · intro sw hsw a
          have hbool := symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h2 (f₂ sw) (hmem₂ sw hsw)
          rw [← hruns₂ sw hsw a]
          simp only [f, SymGlobalWrite.RunsAt]
          exact and_congr (evalVal_mkAndSimple_one_iff hnot hbool) Iff.rfl
        · intro sw hsw a w v hwm
          have hwm2 := hmatch₂ sw hsw a w v hwm
          refine ⟨hwm2.1, ?_, hwm2.2.2⟩
          exact ⟨evalVal_mkAndSimple_one hnot hwm2.2.1.1, hwm2.2.1.2⟩
        · intro sw₂ hsw₂ a hrun₂
          rcases List.mem_append.mp hsw₂ with hm1 | hm2
          · exfalso
            simp only [guardWrites, List.mem_map] at hm1
            obtain ⟨sw0, hsw0, rfl⟩ := hm1
            exact evalVal_mkAndSimple_zero_left hb
              (symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h1 sw0 hsw0) hrun₂.1
          · simp only [guardWrites, List.mem_map] at hm2
            obtain ⟨sw0, hsw0, rfl⟩ := hm2
            have hbool := symExecStmtFull_guards_bool (M₀ := M₀) hL c i_th h2 sw0 hsw0
            have hrun0 : sw0.RunsAt (gridEnvV L E.ntid c i_th) M₀ a :=
              ⟨(evalVal_mkAndSimple_one_iff hnot hbool).mp hrun₂.1, hrun₂.2⟩
            obtain ⟨sw₁, hsw₁, hf2eq⟩ := hcov₂ sw0 hsw0 a hrun0
            exact ⟨sw₁, hsw₁, by simp [f, hf2eq]⟩
    · simp only [hc1, Bool.false_eq_true, ↓reduceIte] at hfin
      by_cases hc2 : (o₁.writes.isEmpty && o₂.writes.isEmpty && o₁.mayExit == o₂.mayExit) = true
      swap
      · simp only [hc2, Bool.false_eq_true, ↓reduceIte, reduceCtorEq] at hfin
      simp only [hc2, ↓reduceIte, Option.some.injEq] at hfin
      subst hfin
      simp only [Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at hc2
      obtain ⟨⟨hw1, hw2⟩, hexit_eq⟩ := hc2
      obtain ⟨b, hb⟩ := hite (r.guard c_g) List.mem_cons_self
      cases b with
      | true =>
        simp only [↓reduceIte] at hb
        obtain ⟨ws₁, f₁, hs₁, hmem₁, _, _, _⟩ :=
          symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h1
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) (readsFootprint_guardReads hb hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_left _ hb'))
            (fun g hg => hite g (List.mem_cons_of_mem _ (List.mem_append_left _ hg)))
        have hws1_nil : ws₁ = [] := by
          cases ws₁ with
          | nil => rfl
          | cons sw _ => have := hmem₁ sw List.mem_cons_self; rw [hw1] at this; cases this
        subst hws1_nil
        have hpost : ∀ rf : RegFile 𝕜, o₁.regs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimple (r.guard c_g) o₁.regs o₂.regs).DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimple (p := true)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun _ => hrf) (fun h' => by cases h')
        have hs1' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReads (r.guard c_g) o₁.reads ++ guardReads (SymTerm.mk1 .pnot (r.guard c_g)) o₂.reads))
            r s₁ o₁.regs [] o₁.mayExit :=
          symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) (readsFootprint_guardReads hb hr)) hs₁
        exact ⟨[], id, .weaken (base_mergeSimple _ _ _) hpost (.ite_true hb hs1'),
          fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h, fun _ hm => by cases hm⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hb
        have hnot : (SymTerm.mk1 .pnot (r.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) :=
          evalVal_mk1_pnot_one hb
        obtain ⟨ws₂, f₂, hs₂, hmem₂, _, _, _⟩ :=
          symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i_th h2
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) (readsFootprint_guardReads hnot hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_right _ hb'))
            (fun g hg => hite g (List.mem_cons_of_mem _ (List.mem_append_right _ hg)))
        have hws2_nil : ws₂ = [] := by
          cases ws₂ with
          | nil => rfl
          | cons sw _ => have := hmem₂ sw List.mem_cons_self; rw [hw2] at this; cases this
        subst hws2_nil
        have hpost : ∀ rf : RegFile 𝕜, o₂.regs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimple (r.guard c_g) o₁.regs o₂.regs).DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimple (p := false)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun h' => by cases h') (fun _ => hrf)
        have hbase2 : (mergeSimple (r.guard c_g) o₁.regs o₂.regs).base = o₂.regs.base := by
          rw [base_mergeSimple, symExecStmtFull_base h1, ← symExecStmtFull_base h2]
        have hs2' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReads (r.guard c_g) o₁.reads ++ guardReads (SymTerm.mk1 .pnot (r.guard c_g)) o₂.reads))
            r s₂ o₂.regs [] o₁.mayExit := by
          rw [hexit_eq]
          exact symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) (readsFootprint_guardReads hnot hr)) hs₂
        exact ⟨[], id, .weaken hbase2 hpost (.ite_false hb hs2'),
          fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h, fun _ hm => by cases hm⟩
  | .doWhile _ _, _, _, h, _, _, _ => by simp [symExecStmtFull] at h

/-- Noncomputable raw `ThreadSim` builder from `symExecStmtFull` (before `withNoCollAsync`). -/
noncomputable def rawSimOfSymExecFull
    {block : Dim3} {E : KernelSummary} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : SymExecResult}
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hcert : symExecStmtFull block E Reconstruct.StmtCert.initSymRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) (i : Fin E.ntid) :
    ThreadSim (L.cta c.val) i.val (gridEnvV L E.ntid c i) M₀
      (readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads) res.writes body :=
  let h := symExecStmtFull_sound hL hcluster hbx hby hbz hbsize c i hcert (hfitM0 c i) (hstv c i) (hite c i)
  let h1 := Classical.choose_spec h
  let f := Classical.choose h1
  let h2 := Classical.choose_spec h1
  retagThreadSim (h2.1.toThreadSim (initSymRegs0_init_val hcluster c i M₀))
    f h2.2.1 h2.2.2.1 h2.2.2.2.1 h2.2.2.2.2

/-- One-shot `ThreadSim` builder from `symExecStmtFull` with `withNoCollAsync`. -/
noncomputable def simOfSymExecFull
    {block : Dim3} {E : KernelSummary} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : SymExecResult}
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hbody_nc : stmtIsNoCollAsync body = true)
    (hcert : symExecStmtFull block E Reconstruct.StmtCert.initSymRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) (i : Fin E.ntid) :
    ThreadSim (L.cta c.val) i.val (gridEnvV L E.ntid c i) M₀
      (readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads) res.writes body :=
  withNoCollAsync hbody_nc
    (rawSimOfSymExecFull hL hcluster hbx hby hbz hbsize hcert hfitM0 hstv hite c i)

/-- Matching `CTAAuxSound` for `simOfSymExecFull`. -/
noncomputable def auxOfSymExecFull
    {block : Dim3} {E : KernelSummary} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : SymExecResult}
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hbody_nc : stmtIsNoCollAsync body = true)
    (hcert : symExecStmtFull block E Reconstruct.StmtCert.initSymRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) :
    CTAAuxSound (L.cta c.val) (gridEnvV L E.ntid c) M₀
      (fun i => readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads)
      (fun _ => res.writes) body
      (simOfSymExecFull hL hcluster hbx hby hbz hbsize hbody_nc hcert hfitM0 hstv hite c) :=
  ctaAuxSound_of_noCollAsync hbody_nc fun i =>
    rawSimOfSymExecFull hL hcluster hbx hby hbz hbsize hcert hfitM0 hstv hite c i

/-! ## 6. 100% Kernel-Reducible Branching Symbolic Executor (`pureExecStmtFull`)

Uses `Reconstruct.PureCert` (`PureRegs`, `ParamSpec`, `pureMk1`, `mkAndPure`, `guardReadsPure`,
`mergeSimplePure`) with ZERO `Std.HashMap` and ZERO `withPtrEqDecEq`, so
`checkSymExec (pureExecStmtFull block ps initPureRegs0 body) = true` reduces directly in Lean's
kernel by `rfl`! -/

/-- Pure kernel-reducible `guardWrites` using `mkAndPure`. -/
def guardWritesPure (g : SymTerm) (ws : List SymGlobalWrite) : List SymGlobalWrite :=
  ws.map fun sw => { sw with guard := mkAndPure g sw.guard }

theorem guardWritesPure_eq (g : SymTerm) (ws : List SymGlobalWrite) :
    guardWritesPure g ws = guardWrites g ws := by
  simp only [guardWritesPure, guardWrites, mkAndPure_eq]

/-- 100% kernel-reducible branching symbolic executor extending `pureExecStmt` to `.ite` with writes. -/
def pureExecStmtFull (block : Dim3) (ps : List ParamSpec) (pr : PureRegs) : Stmt → Option PureExecResult
  | .skip => some ⟨pr, [], [], [], [], false⟩
  | .instr gi => pureExecStmt block ps pr (.instr gi)
  | .seq s₁ s₂ => do
    let o₁ ← pureExecStmtFull block ps pr s₁
    let o₂ ← pureExecStmtFull block ps o₁.regs s₂
    if o₁.mayExit && !o₂.writes.isEmpty then none
    else if !o₁.writes.isEmpty && !o₂.writes.isEmpty then none
    else some ⟨o₂.regs, o₁.writes ++ o₂.writes, o₁.reads ++ o₂.reads,
               o₁.stvBases ++ o₂.stvBases, o₁.iteGuards ++ o₂.iteGuards,
               o₁.mayExit || o₂.mayExit⟩
  | .ite c s₁ s₂ => do
    let defV := paramSpecIntVar ps
    let gc := pr.guard c
    let o₁ ← pureExecStmtFull block ps pr s₁
    let o₂ ← pureExecStmtFull block ps pr s₂
    if o₁.mayExit == o₂.mayExit && isTotalPred defV gc then
      some ⟨mergeSimplePure gc o₁.regs o₂.regs,
            guardWritesPure gc o₁.writes ++ guardWritesPure (pureMk1 .pnot gc) o₂.writes,
            guardReadsPure gc o₁.reads ++ guardReadsPure (pureMk1 .pnot gc) o₂.reads,
            o₁.stvBases ++ o₂.stvBases,
            o₁.iteGuards ++ o₂.iteGuards,
            o₁.mayExit⟩
    else if o₁.writes.isEmpty && o₂.writes.isEmpty && o₁.mayExit == o₂.mayExit then
      some ⟨mergeSimplePure gc o₁.regs o₂.regs, [],
            guardReadsPure gc o₁.reads ++ guardReadsPure (pureMk1 .pnot gc) o₂.reads,
            o₁.stvBases ++ o₂.stvBases,
            gc :: (o₁.iteGuards ++ o₂.iteGuards),
            o₁.mayExit⟩
    else none
  | .doWhile _ _ => none

theorem pureExecStmtFull_base {block : Dim3} {ps : List ParamSpec} :
    ∀ {s : Stmt} {pr : PureRegs} {res : PureExecResult},
      pureExecStmtFull block ps pr s = some res → res.regs.base = pr.base
  | .skip, _, _, h => by simp [pureExecStmtFull] at h; subst h; rfl
  | .instr _, _, _, h => pureExecStmt_base h
  | .seq s₁ s₂, _, _, h => by
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin; cases hfin
    exact (pureExecStmtFull_base h2).trans (pureExecStmtFull_base h1)
  | .ite _ s₁ s₂, _, _, h => by
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin <;> (cases hfin; exact (mergeSimplePure_base ..).trans (pureExecStmtFull_base h1))
  | .doWhile _ _, _, _, h => by simp [pureExecStmtFull] at h

/-- `DefTotalInt` directly on `paramSpecIntVar ps` from `ParamSpecsValid E ps` + `E.LaunchFits`. -/
theorem defTotalInt_paramSpec {E : KernelSummary} {ps : List ParamSpec} {block : Dim3} {L : Launch 𝕜}
    (hps : ParamSpecsValid E ps) (hL : E.LaunchFits block L) (c : Fin L.nctaid.size) (i : Fin E.ntid) :
    DefTotalInt (gridEnvV L E.ntid c i) (paramSpecIntVar ps) :=
  fun v hv => defTotalInt_of_launchFits hL c i v (paramSpecIntVar_le_defIntVar hps v hv)

theorem pureExecStmtFull_guards_bool
    {block : Dim3} {E : KernelSummary} {ps : List ParamSpec} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits block L) (c : Fin L.nctaid.size) (i_th : Fin E.ntid) :
    ∀ {s : Stmt} {pr : PureRegs} {res : PureExecResult},
      pureExecStmtFull block ps pr s = some res →
      ∀ sw ∈ res.writes,
        ∃ b : Bool, sw.guard.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int (if b then 1 else 0))
  | .skip, _, _, h => by simp [pureExecStmtFull] at h; subst h; intro _ hm; cases hm
  | .instr gi, pr, res, h => by
    have hvar := defTotalInt_paramSpec hps hL c i_th
    simp only [pureExecStmtFull, pureExecStmt] at h
    cases hi : gi.instr with
    | ret =>
      rw [hi] at h; cases h; intro _ hm; cases hm
    | st sp t w a v =>
      rw [hi] at h
      cases sp with
      | global =>
        dsimp only at h
        split_ifs at h with hc
        cases h
        simp only [Bool.and_eq_true] at hc
        intro sw hm
        rw [List.mem_singleton.mp hm]
        exact evalVal_isBool_of_totalPred M₀ hvar hc.1.2
      | shared | param | generic => simp [pureStepInstr] at h
    | stv sp t w a vs =>
      rw [hi] at h
      cases sp with
      | global =>
        dsimp only at h
        split_ifs at h with hc
        cases h
        simp only [Bool.and_eq_true] at hc
        intro sw hm
        simp only [List.mem_map] at hm
        obtain ⟨_, _, rfl⟩ := hm
        exact evalVal_isBool_of_totalPred M₀ hvar hc.1.2
      | shared | param | generic => simp [pureStepInstr] at h
    | _ =>
      rw [hi] at h; dsimp only at h
      cases hs : pureStepInstr block ps pr _ with
      | none => rw [hs] at h; simp at h
      | some p =>
        rw [hs] at h; dsimp only at h
        split_ifs at h; cases h
        intro _ hm; cases hm
  | .seq s₁ s₂, pr, res, h => by
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin; cases hfin
    intro sw hm
    rcases List.mem_append.mp hm with hm1 | hm2
    · exact pureExecStmtFull_guards_bool hps hL c i_th h1 sw hm1
    · exact pureExecStmtFull_guards_bool hps hL c i_th h2 sw hm2
  | .ite c_g s₁ s₂, pr, res, h => by
    have hvar := defTotalInt_paramSpec hps hL c i_th
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    split_ifs at hfin with hc1 hc2
    · cases hfin
      simp only [Bool.and_eq_true] at hc1
      obtain ⟨bg, hbg⟩ := evalVal_isBool_of_totalPred M₀ hvar hc1.2
      intro sw hm
      rw [guardWritesPure_eq, guardWritesPure_eq] at hm
      rcases List.mem_append.mp hm with hm1 | hm2
      · simp only [guardWrites, List.mem_map] at hm1
        obtain ⟨sw0, hsw0, rfl⟩ := hm1
        obtain ⟨bw, hbw⟩ := pureExecStmtFull_guards_bool hps hL c i_th h1 sw0 hsw0
        refine ⟨bg && bw, ?_⟩
        cases bg <;> cases bw
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_self] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · exact hbg
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · have : pr.guard c_g = .const 1 := beq_iff_eq.mp h1'
            rw [this] at hbg; simp [SymTerm.evalVal] at hbg
          · exact hbg
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.false_eq_true, ↓reduceIte, Bool.true_and] at hbg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · have : sw0.guard = .const 1 := beq_iff_eq.mp h2'
            rw [this] at hbw; simp [SymTerm.evalVal] at hbw
          · simp [SymTerm.evalVal, hbg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [↓reduceIte, Bool.and_self] at hbg hbw ⊢
          exact evalVal_mkAndSimple_one hbg hbw
      · simp only [guardWrites, List.mem_map] at hm2
        obtain ⟨sw0, hsw0, rfl⟩ := hm2
        obtain ⟨bw, hbw⟩ := pureExecStmtFull_guards_bool hps hL c i_th h2 sw0 hsw0
        have hnotg : (pureMk1 .pnot (pr.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ =
            some (.int (if !bg then 1 else 0)) := by
          rw [pureMk1_eq]
          cases bg
          · simpa using evalVal_mk1_pnot_one (by simpa using hbg)
          · simpa using evalVal_mk1_pnot_zero (by simpa using hbg)
        refine ⟨(!bg) && bw, ?_⟩
        cases bg <;> cases bw
        · simp only [Bool.not_false, Bool.false_eq_true, ↓reduceIte, Bool.true_and] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · have : sw0.guard = .const 1 := beq_iff_eq.mp h2'
            rw [this] at hbw; simp [SymTerm.evalVal] at hbw
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.not_false, ↓reduceIte, Bool.and_self] at hnotg hbw ⊢
          exact evalVal_mkAndSimple_one hnotg hbw
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.and_self] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · exact hbw
          · exact hnotg
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
        · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, Bool.false_and] at hnotg hbw ⊢
          unfold mkAndSimple
          split_ifs with h1' h2'
          · have : pureMk1 .pnot (pr.guard c_g) = .const 1 := beq_iff_eq.mp h1'
            rw [this] at hnotg; simp [SymTerm.evalVal] at hnotg
          · exact hnotg
          · simp [SymTerm.evalVal, hnotg, hbw, Fn2.evalVal, Fn2.isData, Fn2.eval]
    · cases hfin; intro _ hm; cases hm
  | .doWhile _ _, _, _, h => by simp [pureExecStmtFull] at h

/-- **Soundness of `pureExecStmtFull`** (100% kernel-reducible, zero `sorryAx`). -/
theorem pureExecStmtFull_sound
    {block : Dim3} {E : KernelSummary} {ps : List ParamSpec} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (c : Fin L.nctaid.size) (i_th : Fin E.ntid) :
    ∀ {s : Stmt} {pr : PureRegs} {res : PureExecResult},
      pureExecStmtFull block ps pr s = some res →
      (∀ a_r w_r, readsFootprint (gridEnvV L E.ntid c i_th) M₀ res.reads a_r w_r →
        ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r) →
      (∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64) →
      (∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int (if b then 1 else 0))) →
      ∃ (ws_act : List SymGlobalWrite) (f : SymGlobalWrite → SymGlobalWrite),
        SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
          (readsFootprint (gridEnvV L E.ntid c i_th) M₀ res.reads)
          pr.toSymRegs s res.regs.toSymRegs ws_act res.mayExit ∧
        (∀ sw ∈ ws_act, f sw ∈ res.writes) ∧
        (∀ sw ∈ ws_act, ∀ a, (f sw).RunsAt (gridEnvV L E.ntid c i_th) M₀ a ↔
          sw.RunsAt (gridEnvV L E.ntid c i_th) M₀ a) ∧
        (∀ sw ∈ ws_act, ∀ a w v, WriteMatches (gridEnvV L E.ntid c i_th) M₀ sw a w v →
          WriteMatches (gridEnvV L E.ntid c i_th) M₀ (f sw) a w v) ∧
        (∀ sw₂ ∈ res.writes, ∀ a, sw₂.RunsAt (gridEnvV L E.ntid c i_th) M₀ a →
          ∃ sw₁ ∈ ws_act, f sw₁ = sw₂)
  | .skip, pr, res, h, _, _, _ => by
    simp only [pureExecStmtFull, Option.some.injEq] at h; subst h
    exact ⟨[], id, .skip pr.toSymRegs, fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h,
      fun _ hm => by cases hm⟩
  | .instr gi, pr, res, h, hfitM0, hstv, hite => by
    have hs := pureExecStmt_sound hps hL hcluster hbx hby hbz hbsize c i_th h hfitM0 hstv hite
    exact ⟨res.writes, id, hs, fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h,
      fun sw₂ hm _ _ => ⟨sw₂, hm, rfl⟩⟩
  | .seq s₁ s₂, pr, res, h, hfitM0, hstv, hite => by
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    by_cases hbad1 : (o₁.mayExit && !o₂.writes.isEmpty) = true
    · simp only [hbad1, ↓reduceIte, reduceCtorEq] at hfin
    simp only [hbad1, Bool.false_eq_true, ↓reduceIte] at hfin
    by_cases hbad2 : (!o₁.writes.isEmpty && !o₂.writes.isEmpty) = true
    · simp only [hbad2, ↓reduceIte, reduceCtorEq] at hfin
    simp only [hbad2, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hfin
    subst hfin
    obtain ⟨ws₁, f₁, hs₁, hmem₁, hruns₁, hmatch₁, hcov₁⟩ :=
      pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h1
        (fun a w hr v hv => hfitM0 a w (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) hr) v hv)
        (fun b hb => hstv b (List.mem_append_left _ hb))
        (fun g hg => hite g (List.mem_append_left _ hg))
    obtain ⟨ws₂, f₂, hs₂, hmem₂, hruns₂, hmatch₂, hcov₂⟩ :=
      pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h2
        (fun a w hr v hv => hfitM0 a w (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) hr) v hv)
        (fun b hb => hstv b (List.mem_append_right _ hb))
        (fun g hg => hite g (List.mem_append_right _ hg))
    have hseq : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
        (readsFootprint (gridEnvV L E.ntid c i_th) M₀ (o₁.reads ++ o₂.reads))
        pr.toSymRegs (.seq s₁ s₂) o₂.regs.toSymRegs (ws₁ ++ ws₂) (o₁.mayExit || o₂.mayExit) := by
      refine .seq (fun he1 sw hmem a hrun => ?_)
        (symStmt_mono_reads (fun _ _ hr => readsFootprint_subset (fun _ hm => List.mem_append_left _ hm) hr) hs₁)
        (symStmt_mono_reads (fun _ _ hr => readsFootprint_subset (fun _ hm => List.mem_append_right _ hm) hr) hs₂)
      have hemp : o₂.writes = [] := by
        rw [he1, Bool.true_and, Bool.not_eq_true'] at hbad1
        exact List.isEmpty_iff.mp (Bool.eq_true_of_not_eq_false hbad1)
      have hf2 := hmem₂ sw hmem
      rw [hemp] at hf2; cases hf2
    have hempty_disj : o₁.writes = [] ∨ o₂.writes = [] := by
      by_cases he1 : o₁.writes.isEmpty = true
      · exact Or.inl (List.isEmpty_iff.mp he1)
      · by_cases he2 : o₂.writes.isEmpty = true
        · exact Or.inr (List.isEmpty_iff.mp he2)
        · exfalso
          have h1' : o₁.writes.isEmpty = false := Bool.eq_false_iff.mpr he1
          have h2' : o₂.writes.isEmpty = false := Bool.eq_false_iff.mpr he2
          simp [h1', h2'] at hbad2
    rcases hempty_disj with ho1 | ho2
    · have hws1_nil : ws₁ = [] := by
        cases ws₁ with
        | nil => rfl
        | cons sw _ =>
          have := hmem₁ sw List.mem_cons_self
          rw [ho1] at this; cases this
      subst hws1_nil
      refine ⟨ws₂, f₂, by simpa using hseq, fun sw h => by simp [ho1, hmem₂ sw h], hruns₂, hmatch₂, ?_⟩
      intro sw₂ hsw₂ a hrun₂
      simp only [ho1, List.nil_append] at hsw₂
      exact hcov₂ sw₂ hsw₂ a hrun₂
    · have hws2_nil : ws₂ = [] := by
        cases ws₂ with
        | nil => rfl
        | cons sw _ =>
          have := hmem₂ sw List.mem_cons_self
          rw [ho2] at this; cases this
      subst hws2_nil
      refine ⟨ws₁, f₁, by simpa using hseq, fun sw h => by simp [ho2, hmem₁ sw h], hruns₁, hmatch₁, ?_⟩
      intro sw₂ hsw₂ a hrun₂
      simp only [ho2, List.append_nil] at hsw₂
      exact hcov₁ sw₂ hsw₂ a hrun₂
  | .ite c_g s₁ s₂, pr, res, h, hfitM0, hstv, hite => by
    have hvar : DefTotalInt (gridEnvV L E.ntid c i_th) (paramSpecIntVar ps) :=
      defTotalInt_paramSpec hps hL c i_th
    have hguard_eq : pr.toSymRegs.guard c_g = pr.guard c_g := pr.toSymRegs_guard c_g
    simp only [pureExecStmtFull, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨o₁, h1, o₂, h2, hfin⟩ := h
    by_cases hc1 : (o₁.mayExit == o₂.mayExit && isTotalPred (paramSpecIntVar ps) (pr.guard c_g)) = true
    · simp only [hc1, ↓reduceIte, Option.some.injEq] at hfin
      subst hfin
      simp only [Bool.and_eq_true, beq_iff_eq] at hc1
      obtain ⟨hexit_eq, hgtot⟩ := hc1
      obtain ⟨b, hb⟩ := evalVal_isBool_of_totalPred M₀ hvar hgtot
      cases b with
      | true =>
        simp only [↓reduceIte] at hb
        obtain ⟨ws₁, f₁, hs₁, hmem₁, hruns₁, hmatch₁, hcov₁⟩ :=
          pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h1
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm)
                (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hb hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_left _ hb'))
            (fun g hg => hite g (List.mem_append_left _ hg))
        have hpost : ∀ rf : RegFile 𝕜, o₁.regs.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimplePure (p := true)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun _ => hrf) (fun h' => by cases h')
        have hs1' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReadsPure (pr.guard c_g) o₁.reads ++ guardReadsPure (pureMk1 .pnot (pr.guard c_g)) o₂.reads))
            pr.toSymRegs s₁ o₁.regs.toSymRegs ws₁ o₁.mayExit :=
          symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_left _ hm)
              (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hb hr)) hs₁
        let f : SymGlobalWrite → SymGlobalWrite := fun sw =>
          { f₁ sw with guard := mkAndPure (pr.guard c_g) (f₁ sw).guard }
        refine ⟨ws₁, f,
          .weaken (by rw [PureRegs.toSymRegs_base, mergeSimplePure_base, PureRegs.toSymRegs_base])
            hpost (.ite_true (by rwa [hguard_eq]) hs1'), ?_, ?_, ?_, ?_⟩
        · intro sw hsw
          exact List.mem_append_left _ (List.mem_map.mpr ⟨f₁ sw, hmem₁ sw hsw, rfl⟩)
        · intro sw hsw a
          have hbool := pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h1 (f₁ sw) (hmem₁ sw hsw)
          rw [← hruns₁ sw hsw a]
          simp only [f, mkAndPure_eq, SymGlobalWrite.RunsAt]
          exact and_congr (evalVal_mkAndSimple_one_iff hb hbool) Iff.rfl
        · intro sw hsw a w v hwm
          have hwm1 := hmatch₁ sw hsw a w v hwm
          refine ⟨hwm1.1, ?_, hwm1.2.2⟩
          simp only [f, mkAndPure_eq]
          exact ⟨evalVal_mkAndSimple_one hb hwm1.2.1.1, hwm1.2.1.2⟩
        · intro sw₂ hsw₂ a hrun₂
          rcases List.mem_append.mp hsw₂ with hm1 | hm2
          · simp only [guardWritesPure, List.mem_map] at hm1
            obtain ⟨sw0, hsw0, rfl⟩ := hm1
            have hbool := pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h1 sw0 hsw0
            have hrun2' : (mkAndSimple (pr.guard c_g) sw0.guard).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
              simpa [mkAndPure_eq] using hrun₂.1
            have hrun0 : sw0.RunsAt (gridEnvV L E.ntid c i_th) M₀ a :=
              ⟨(evalVal_mkAndSimple_one_iff hb hbool).mp hrun2', hrun₂.2⟩
            obtain ⟨sw₁, hsw₁, hf1eq⟩ := hcov₁ sw0 hsw0 a hrun0
            exact ⟨sw₁, hsw₁, by simp [f, hf1eq]⟩
          · exfalso
            simp only [guardWritesPure, List.mem_map] at hm2
            obtain ⟨sw0, hsw0, rfl⟩ := hm2
            have hnot0 : (pureMk1 .pnot (pr.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 0) := by
              rw [pureMk1_eq]; exact evalVal_mk1_pnot_zero hb
            have hrun2' : (mkAndSimple (pureMk1 .pnot (pr.guard c_g)) sw0.guard).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
              simpa [mkAndPure_eq] using hrun₂.1
            exact evalVal_mkAndSimple_zero_left hnot0
              (pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h2 sw0 hsw0) hrun2'
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hb
        have hnot : (pureMk1 .pnot (pr.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
          rw [pureMk1_eq]; exact evalVal_mk1_pnot_one hb
        obtain ⟨ws₂, f₂, hs₂, hmem₂, hruns₂, hmatch₂, hcov₂⟩ :=
          pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h2
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm)
                (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hnot hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_right _ hb'))
            (fun g hg => hite g (List.mem_append_right _ hg))
        have hpost : ∀ rf : RegFile 𝕜, o₂.regs.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimplePure (p := false)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun h' => by cases h') (fun _ => hrf)
        have hbase2 : (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.base = o₂.regs.toSymRegs.base := by
          rw [PureRegs.toSymRegs_base, mergeSimplePure_base, PureRegs.toSymRegs_base,
              pureExecStmtFull_base h1, ← pureExecStmtFull_base h2]
        have hs2' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReadsPure (pr.guard c_g) o₁.reads ++ guardReadsPure (pureMk1 .pnot (pr.guard c_g)) o₂.reads))
            pr.toSymRegs s₂ o₂.regs.toSymRegs ws₂ o₁.mayExit := by
          rw [hexit_eq]
          exact symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_right _ hm)
              (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hnot hr)) hs₂
        let f : SymGlobalWrite → SymGlobalWrite := fun sw =>
          { f₂ sw with guard := mkAndPure (pureMk1 .pnot (pr.guard c_g)) (f₂ sw).guard }
        refine ⟨ws₂, f, .weaken hbase2 hpost (.ite_false (by rwa [hguard_eq]) hs2'), ?_, ?_, ?_, ?_⟩
        · intro sw hsw
          exact List.mem_append_right _ (List.mem_map.mpr ⟨f₂ sw, hmem₂ sw hsw, rfl⟩)
        · intro sw hsw a
          have hbool := pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h2 (f₂ sw) (hmem₂ sw hsw)
          rw [← hruns₂ sw hsw a]
          simp only [f, mkAndPure_eq, SymGlobalWrite.RunsAt]
          exact and_congr (evalVal_mkAndSimple_one_iff hnot hbool) Iff.rfl
        · intro sw hsw a w v hwm
          have hwm2 := hmatch₂ sw hsw a w v hwm
          refine ⟨hwm2.1, ?_, hwm2.2.2⟩
          simp only [f, mkAndPure_eq]
          exact ⟨evalVal_mkAndSimple_one hnot hwm2.2.1.1, hwm2.2.1.2⟩
        · intro sw₂ hsw₂ a hrun₂
          rcases List.mem_append.mp hsw₂ with hm1 | hm2
          · exfalso
            simp only [guardWritesPure, List.mem_map] at hm1
            obtain ⟨sw0, hsw0, rfl⟩ := hm1
            have hrun2' : (mkAndSimple (pr.guard c_g) sw0.guard).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
              simpa [mkAndPure_eq] using hrun₂.1
            exact evalVal_mkAndSimple_zero_left hb
              (pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h1 sw0 hsw0) hrun2'
          · simp only [guardWritesPure, List.mem_map] at hm2
            obtain ⟨sw0, hsw0, rfl⟩ := hm2
            have hbool := pureExecStmtFull_guards_bool (M₀ := M₀) hps hL c i_th h2 sw0 hsw0
            have hrun2' : (mkAndSimple (pureMk1 .pnot (pr.guard c_g)) sw0.guard).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
              simpa [mkAndPure_eq] using hrun₂.1
            have hrun0 : sw0.RunsAt (gridEnvV L E.ntid c i_th) M₀ a :=
              ⟨(evalVal_mkAndSimple_one_iff hnot hbool).mp hrun2', hrun₂.2⟩
            obtain ⟨sw₁, hsw₁, hf2eq⟩ := hcov₂ sw0 hsw0 a hrun0
            exact ⟨sw₁, hsw₁, by simp [f, hf2eq]⟩
    · simp only [hc1, Bool.false_eq_true, ↓reduceIte] at hfin
      by_cases hc2 : (o₁.writes.isEmpty && o₂.writes.isEmpty && o₁.mayExit == o₂.mayExit) = true
      swap
      · simp only [hc2, Bool.false_eq_true, ↓reduceIte, reduceCtorEq] at hfin
      simp only [hc2, ↓reduceIte, Option.some.injEq] at hfin
      subst hfin
      simp only [Bool.and_eq_true, List.isEmpty_iff, beq_iff_eq] at hc2
      obtain ⟨⟨hw1, hw2⟩, hexit_eq⟩ := hc2
      obtain ⟨b, hb⟩ := hite (pr.guard c_g) List.mem_cons_self
      cases b with
      | true =>
        simp only [↓reduceIte] at hb
        obtain ⟨ws₁, _, hs₁, hmem₁, _, _, _⟩ :=
          pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h1
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_left _ hm)
                (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hb hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_left _ hb'))
            (fun g hg => hite g (List.mem_cons_of_mem _ (List.mem_append_left _ hg)))
        have hws1_nil : ws₁ = [] := by
          cases ws₁ with
          | nil => rfl
          | cons sw _ => have := hmem₁ sw List.mem_cons_self; rw [hw1] at this; cases this
        subst hws1_nil
        have hpost : ∀ rf : RegFile 𝕜, o₁.regs.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimplePure (p := true)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun _ => hrf) (fun h' => by cases h')
        have hs1' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReadsPure (pr.guard c_g) o₁.reads ++ guardReadsPure (pureMk1 .pnot (pr.guard c_g)) o₂.reads))
            pr.toSymRegs s₁ o₁.regs.toSymRegs [] o₁.mayExit :=
          symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_left _ hm)
              (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hb hr)) hs₁
        exact ⟨[], id,
          .weaken (by rw [PureRegs.toSymRegs_base, mergeSimplePure_base, PureRegs.toSymRegs_base])
            hpost (.ite_true (by rwa [hguard_eq]) hs1'),
          fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h, fun _ hm => by cases hm⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hb
        have hnot : (pureMk1 .pnot (pr.guard c_g)).evalVal (gridEnvV L E.ntid c i_th) M₀ = some (.int 1) := by
          rw [pureMk1_eq]; exact evalVal_mk1_pnot_one hb
        obtain ⟨ws₂, _, hs₂, hmem₂, _, _, _⟩ :=
          pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i_th h2
            (fun a w hr v hv => hfitM0 a w
              (readsFootprint_subset (fun _ hm => List.mem_append_right _ hm)
                (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hnot hr)) v hv)
            (fun b' hb' => hstv b' (List.mem_append_right _ hb'))
            (fun g hg => hite g (List.mem_cons_of_mem _ (List.mem_append_right _ hg)))
        have hws2_nil : ws₂ = [] := by
          cases ws₂ with
          | nil => rfl
          | cons sw _ => have := hmem₂ sw List.mem_cons_self; rw [hw2] at this; cases this
        subst hws2_nil
        have hpost : ∀ rf : RegFile 𝕜, o₂.regs.toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf →
            (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.DescribesVal (gridEnvV L E.ntid c i_th) M₀ rf :=
          fun rf hrf => describesVal_mergeSimplePure (p := false)
            (fun u hu => by rw [hb, Option.some.injEq] at hu; exact hu.symm)
            (fun h' => by cases h') (fun _ => hrf)
        have hbase2 : (mergeSimplePure (pr.guard c_g) o₁.regs o₂.regs).toSymRegs.base = o₂.regs.toSymRegs.base := by
          rw [PureRegs.toSymRegs_base, mergeSimplePure_base, PureRegs.toSymRegs_base,
              pureExecStmtFull_base h1, ← pureExecStmtFull_base h2]
        have hs2' : SymStmt (L.cta c.val) i_th.val (gridEnvV L E.ntid c i_th) M₀
            (readsFootprint (gridEnvV L E.ntid c i_th) M₀
              (guardReadsPure (pr.guard c_g) o₁.reads ++ guardReadsPure (pureMk1 .pnot (pr.guard c_g)) o₂.reads))
            pr.toSymRegs s₂ o₂.regs.toSymRegs [] o₁.mayExit := by
          rw [hexit_eq]
          exact symStmt_mono_reads (fun _ _ hr =>
            readsFootprint_subset (fun _ hm => List.mem_append_right _ hm)
              (by rw [guardReadsPure_eq]; exact readsFootprint_guardReads hnot hr)) hs₂
        exact ⟨[], id, .weaken hbase2 hpost (.ite_false (by rwa [hguard_eq]) hs2'),
          fun _ hm => hm, fun _ _ _ => Iff.rfl, fun _ _ _ _ _ h => h, fun _ hm => by cases hm⟩
  | .doWhile _ _, _, _, h, _, _, _ => by simp [pureExecStmtFull] at h

/-- Noncomputable raw `ThreadSim` builder from `pureExecStmtFull`. -/
noncomputable def rawSimOfPureExecFull
    {block : Dim3} {E : KernelSummary} {ps : List ParamSpec} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : PureExecResult}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hcert : pureExecStmtFull block ps initPureRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) (i : Fin E.ntid) :
    ThreadSim (L.cta c.val) i.val (gridEnvV L E.ntid c i) M₀
      (readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads) res.writes body :=
  let h := pureExecStmtFull_sound hps hL hcluster hbx hby hbz hbsize c i hcert (hfitM0 c i) (hstv c i) (hite c i)
  let h1 := Classical.choose_spec h
  let f := Classical.choose h1
  let h2 := Classical.choose_spec h1
  retagThreadSim (h2.1.toThreadSim (initSymRegs0_init_val hcluster c i M₀))
    f h2.2.1 h2.2.2.1 h2.2.2.2.1 h2.2.2.2.2

/-- One-shot `ThreadSim` builder from kernel-checked `pureExecStmtFull`. -/
noncomputable def simOfPureExecFull
    {block : Dim3} {E : KernelSummary} {ps : List ParamSpec} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : PureExecResult}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hbody_nc : stmtIsNoCollAsync body = true)
    (hcert : pureExecStmtFull block ps initPureRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) (i : Fin E.ntid) :
    ThreadSim (L.cta c.val) i.val (gridEnvV L E.ntid c i) M₀
      (readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads) res.writes body :=
  withNoCollAsync hbody_nc
    (rawSimOfPureExecFull hps hL hcluster hbx hby hbz hbsize hcert hfitM0 hstv hite c i)

/-- Matching `CTAAuxSound` for `simOfPureExecFull`. -/
noncomputable def auxOfPureExecFull
    {block : Dim3} {E : KernelSummary} {ps : List ParamSpec} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {body : Stmt} {res : PureExecResult}
    (hps : ParamSpecsValid E ps)
    (hL : E.LaunchFits block L)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hbx : block.x < 2 ^ 32) (hby : block.y < 2 ^ 32) (hbz : block.z < 2 ^ 32)
    (hbsize : block.size < 2 ^ 32)
    (hbody_nc : stmtIsNoCollAsync body = true)
    (hcert : pureExecStmtFull block ps initPureRegs0 body = some res)
    (hfitM0 : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid) a_r w_r,
      readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads a_r w_r →
      ∀ v, M₀.load a_r w_r = some v → v.IntFits w_r)
    (hstv : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ b ∈ res.stvBases, ∀ p : Nat,
        b.addr.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int p) →
        p < 2 ^ 64 → ∀ j < b.len, p + j * b.width.bytes < 2 ^ 64)
    (hite : ∀ (c : Fin L.nctaid.size) (i : Fin E.ntid),
      ∀ g ∈ res.iteGuards,
        ∃ b : Bool, g.evalVal (gridEnvV L E.ntid c i) M₀ = some (.int (if b then 1 else 0)))
    (c : Fin L.nctaid.size) :
    CTAAuxSound (L.cta c.val) (gridEnvV L E.ntid c) M₀
      (fun i => readsFootprint (gridEnvV L E.ntid c i) M₀ res.reads)
      (fun _ => res.writes) body
      (simOfPureExecFull hps hL hcluster hbx hby hbz hbsize hbody_nc hcert hfitM0 hstv hite c) :=
  ctaAuxSound_of_noCollAsync hbody_nc fun i =>
    rawSimOfPureExecFull hps hL hcluster hbx hby hbz hbsize hcert hfitM0 hstv hite c i

/-! ## 7. Single-Thread In-Place Soundness via `stmtHasAtMostOneStore` (Zero `hnoReadAfter` Boilerplate) -/

/-- Statement with zero global writes and zero collectives/async. -/
def stmtNoGlobalWrite : Stmt → Bool
  | .skip => true
  | .instr gi => !gi.instr.mayWriteGlobal && stmtIsNoCollAsync (.instr gi)
  | .seq s₁ s₂ => stmtNoGlobalWrite s₁ && stmtNoGlobalWrite s₂
  | .ite _ s₁ s₂ => stmtNoGlobalWrite s₁ && stmtNoGlobalWrite s₂
  | .doWhile b _ => stmtNoGlobalWrite b

/-- Straight-line statement containing at most one global write, with only `stmtNoGlobalWrite` after it. -/
def stmtHasAtMostOneStore : Stmt → Bool × Bool
  | .skip => (false, true)
  | .instr gi =>
    if gi.instr.mayWriteGlobal then (true, stmtIsNoCollAsync (.instr gi))
    else (false, stmtIsNoCollAsync (.instr gi))
  | .seq s₁ s₂ =>
    let p₁ := stmtHasAtMostOneStore s₁
    let p₂ := stmtHasAtMostOneStore s₂
    if p₁.1 then (true, p₁.2 && stmtNoGlobalWrite s₂)
    else (p₂.1, p₁.2 && p₂.2)
  | .ite _ s₁ s₂ => (false, stmtNoGlobalWrite s₁ && stmtNoGlobalWrite s₂)
  | .doWhile b _ => (false, stmtNoGlobalWrite b)

/-- Continuation stack containing at most one global write, with only `stmtNoGlobalWrite` after it. -/
def contHasAtMostOneStore : List Stmt → Bool
  | [] => true
  | s :: rest =>
    let p := stmtHasAtMostOneStore s
    p.2 && (if p.1 then rest.all stmtNoGlobalWrite else contHasAtMostOneStore rest)

theorem stmtHasAtMostOneStore_of_noGlobalWrite : ∀ {s : Stmt},
    stmtNoGlobalWrite s = true → stmtHasAtMostOneStore s = (false, true)
  | .skip, _ => rfl
  | .instr gi, h => by
    simp only [stmtNoGlobalWrite, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp [stmtHasAtMostOneStore, h.1, h.2]
  | .seq s₁ s₂, h => by
    simp only [stmtNoGlobalWrite, Bool.and_eq_true] at h
    rw [stmtHasAtMostOneStore, stmtHasAtMostOneStore_of_noGlobalWrite h.1,
        stmtHasAtMostOneStore_of_noGlobalWrite h.2]
    rfl
  | .ite _ s₁ s₂, h => by
    simp only [stmtNoGlobalWrite] at h
    simp [stmtHasAtMostOneStore, h]
  | .doWhile b _, h => by
    simp only [stmtNoGlobalWrite] at h
    simp [stmtHasAtMostOneStore, h]

theorem contHasAtMostOneStore_of_all_noGlobalWrite : ∀ {k : List Stmt},
    k.all stmtNoGlobalWrite = true → contHasAtMostOneStore k = true
  | [], _ => rfl
  | s :: rest, h => by
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp only [contHasAtMostOneStore, stmtHasAtMostOneStore_of_noGlobalWrite h.1, Bool.true_and,
      Bool.false_eq_true, ↓reduceIte]
    exact contHasAtMostOneStore_of_all_noGlobalWrite h.2

theorem stmtIsNoCollAsync_of_noGlobalWrite : ∀ {s : Stmt},
    stmtNoGlobalWrite s = true → stmtIsNoCollAsync s = true
  | .skip, _ => rfl
  | .instr gi, h => by
    simp only [stmtNoGlobalWrite, Bool.and_eq_true] at h
    exact h.2
  | .seq s₁ s₂, h => by
    simp only [stmtNoGlobalWrite, Bool.and_eq_true] at h
    simp [stmtIsNoCollAsync, stmtIsNoCollAsync_of_noGlobalWrite h.1, stmtIsNoCollAsync_of_noGlobalWrite h.2]
  | .ite _ s₁ s₂, h => by
    simp only [stmtNoGlobalWrite, Bool.and_eq_true] at h
    simp [stmtIsNoCollAsync, stmtIsNoCollAsync_of_noGlobalWrite h.1, stmtIsNoCollAsync_of_noGlobalWrite h.2]
  | .doWhile b _, h => by
    simp only [stmtNoGlobalWrite] at h
    simp [stmtIsNoCollAsync, stmtIsNoCollAsync_of_noGlobalWrite h]

theorem execG_global_frame {L : Launch 𝕜} {tid : Nat} {gi : GInstr} {th th' : Thread 𝕜}
    {sh sh' : CTAShared 𝕜} (hng : gi.instr.mayWriteGlobal = false)
    (h : execG L tid gi th sh = .next th' sh') : sh'.global = sh.global := by
  rcases execG_next_full h with ⟨_, _, he, _⟩ | ⟨_, _, rfl⟩
  · exact exec_global_frame hng he
  · rfl

theorem sexec_noGlobalWrite {L : Launch 𝕜} {tid : Nat} {st st' : SThread 𝕜} {sh sh' : CTAShared 𝕜}
    (hng : st.cont.all stmtNoGlobalWrite = true)
    (hstep : sexec L tid st sh = some (.next st' sh')) :
    sh'.global = sh.global ∧ st'.cont.all stmtNoGlobalWrite = true := by
  rcases st with ⟨th, cont⟩
  cases cont with
  | nil => simp [sexec] at hstep
  | cons s rest =>
    simp only [List.all_cons, Bool.and_eq_true] at hng
    cases s with
    | skip =>
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep
      obtain ⟨rfl, rfl⟩ := hstep
      exact ⟨rfl, hng.2⟩
    | seq s₁ s₂ =>
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep
      obtain ⟨rfl, rfl⟩ := hstep
      simp only [stmtNoGlobalWrite, Bool.and_eq_true] at hng
      exact ⟨rfl, by simp [List.all_cons, hng.1.1, hng.1.2, hng.2]⟩
    | ite c s₁ s₂ =>
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep
      obtain ⟨rfl, rfl⟩ := hstep
      simp only [stmtNoGlobalWrite, Bool.and_eq_true] at hng
      split_ifs <;> exact ⟨rfl, by simp [List.all_cons, hng.1.1, hng.1.2, hng.2]⟩
    | doWhile b c =>
      simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hstep
      obtain ⟨rfl, rfl⟩ := hstep
      simp only [stmtNoGlobalWrite] at hng
      exact ⟨rfl, by simp [List.all_cons, stmtNoGlobalWrite, hng.1, hng.2]⟩
    | instr gi =>
      simp only [stmtNoGlobalWrite, Bool.and_eq_true, Bool.not_eq_true'] at hng
      simp only [sexec] at hstep
      split at hstep
      · cases hstep
      · cases hge : execG L tid gi th sh with
        | next th1 sh1 =>
          rw [hge] at hstep
          simp only [Option.some.injEq, SOutcome.next.injEq] at hstep
          obtain ⟨rfl, rfl⟩ := hstep
          exact ⟨execG_global_frame hng.1.1 hge, hng.2⟩
        | block | wrong _ => rw [hge] at hstep; cases hstep

/-- Complete single-CTA, single-thread in-place soundness theorem driven purely by
`stmtHasAtMostOneStore body = (true, true)` + `pureExecStmt` (ZERO `hnoReadAfter` needed!). -/
theorem sgrid_single_thread_inplace_of_oneStore {m : Nat} (hm : m = 1) {L : Launch 𝕜} {M₀ : Mem 𝕜}
    {envV : Var → Option (Val 𝕜)} {R_env : Nat → Width → Prop}
    {sw : SymGlobalWrite} {body : Stmt}
    (hbody_nc : stmtIsNoCollAsync body = true)
    (honeStore : (stmtHasAtMostOneStore body).2 = true)
    (sim0 : ThreadSim (L.cta 0) 0 envV M₀ R_env [sw] body)
    (regs : Fin m → Fin 1 → RegFile 𝕜)
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    {a : Nat} (hrun_sw : sw.RunsAt envV M₀ a)
    {g_f : SGridConfig 𝕜 m 1}
    (hrun : Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g_f)
    (hfin : g_f.Finished) :
    ∃ v : Val 𝕜,
      g_f.global.rd a = some ⟨sw.width, v⟩ ∧
      ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v := by
  subst hm
  let simRaw : ∀ i : Fin 1, ThreadSim (L.cta 0) i.val envV M₀ R_env [sw] body := fun i =>
    (congrArg (fun k : Fin 1 => ThreadSim (L.cta 0) k.val envV M₀ R_env [sw] body) (Fin.eq_zero i).symm).mp sim0
  let sim : ∀ i : Fin 1, ThreadSim (L.cta 0) i.val envV M₀ R_env [sw] body := fun i =>
    withNoCollAsync hbody_nc (simRaw i)
  let aux : CTAAuxSound (L.cta 0) (fun _ : Fin 1 => envV) M₀ (fun _ : Fin 1 => R_env)
      (fun _ : Fin 1 => [sw]) body sim :=
    ctaAuxSound_of_noCollAsync hbody_nc simRaw
  let ValOk (m : Mem 𝕜) : Prop :=
    ∃ v : Val 𝕜, m.rd a = some ⟨sw.width, v⟩ ∧
      ∀ u, sw.val.evalVal envV M₀ = some u → Val.Agree sw.width u v
  let P (g : SGridConfig 𝕜 1 1) : Prop :=
    (g.ctas 0).phase ≠ .canceled ∧
    (g.cta 0).sh.inflight = [] ∧
    ((∃ σ : (sim 0).State,
        (sim 0).inv σ ((g.cta 0).threads 0) ∧
        contHasAtMostOneStore ((g.cta 0).threads 0).cont = true ∧
        g.global = M₀ ∧
        (¬ (sim 0).execd σ sw ∨ ValOk g.global)) ∨
     (((g.cta 0).threads 0).cont.all stmtNoGlobalWrite = true ∧ ValOk g.global))
  have hinit : P (SGridConfig.init body L regs M₀) := by
    refine ⟨by simp [SGridConfig.init], by simp [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init], Or.inl ?_⟩
    refine ⟨(sim 0).init (regs 0 0), ?_, ?_, rfl, Or.inl fun h => (sim 0).init_execd (regs 0 0) sw h⟩
    · have hsb : (L.cta 0).sharedBase 0 = L.sharedBase 0 := by
        simp [Launch.sharedBase, Launch.clustered, Launch.cta, hcluster, Dim3.size]
      simpa [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, CTAConfig.init, hsb] using (sim 0).init_inv (regs 0 0)
    · simp only [SGridConfig.init, SGridConfig.cta, SCTAConfig.init, contHasAtMostOneStore, honeStore, Bool.true_and]
      split_ifs <;> rfl
  have hfold_ops : ∀ (ls : List (SymGlobalWrite × Nat × Width × Val 𝕜)) (m0 : Mem 𝕜),
      (∀ x ∈ ls, x.1 = sw ∧ WriteMatches envV M₀ sw x.2.1 x.2.2.1 x.2.2.2) →
      (ls ≠ [] ∨ ValOk m0) →
      ValOk (ls.foldl (fun m op => m.store op.2.1 op.2.2.1 op.2.2.2) m0) := by
    intro ls
    induction ls with
    | nil =>
      intro m0 _ hne
      rcases hne with h | hv
      · exact absurd rfl h
      · exact hv
    | cons hd tl ih =>
      intro m0 hall _
      obtain ⟨h1_eq, hmd⟩ := hall hd List.mem_cons_self
      have ha_hd : hd.2.1 = a := by
        have h1 := hmd.2.1.2.1; have h2 := hrun_sw.2.1
        rw [h1] at h2; injection h2 with h2; injection h2 with h2; exact_mod_cast h2
      have hw_hd : hd.2.2.1 = sw.width := hmd.1.symm
      rw [List.foldl_cons]
      apply ih (m0.store hd.2.1 hd.2.2.1 hd.2.2.2) (fun x hx => hall x (List.mem_cons_of_mem _ hx))
      right
      refine ⟨hd.2.2.2, ?_, ?_⟩
      · rw [ha_hd, hw_hd]; exact Mem.rd_store_self _ _ _ _
      · rw [← hw_hd]; exact hmd.2.2
  have hstep : ∀ {g g' : SGridConfig 𝕜 1 1}, P g → SGridStep L g g' → P g' := by
    intro g g' hP hst
    obtain ⟨hnc, hinf, hph⟩ := hP
    cases hst with
    | @clc c j _ _ _ _ _ hin _ _ =>
      have hc0 : c = 0 := Fin.eq_zero c; subst hc0
      have hinf' : (g.cta 0).sh.inflight = [] := hinf
      change (g.cta 0).sh.inflight[j]? = some _ at hin
      rw [hinf'] at hin; simp at hin
    | @cta c s _ hs =>
      have hc0 : c = 0 := Fin.eq_zero c; subst hc0
      cases hs with
      | thread hst_step =>
        rename_i i st' sh'
        have hi0 : i = 0 := Fin.eq_zero i; subst hi0
        simp only [SCTAConfig.step?] at hst_step
        split at hst_step
        · rename_i hrun_th
          rcases hph with ⟨σ, hinv, hcont_ok, hglobM0, hval_or⟩ | ⟨hall_ng, hval_ok⟩
          · have hloc' : sh'.inflight = [] :=
              (sexec_preserves_isNoCollAsync hinv.2 hst_step).2.trans hinf
            have hreads_eq : ∀ a_r w_r, R_env a_r w_r → (g.cta 0).sh.global.load a_r w_r = M₀.load a_r w_r := by
              intro _ _ _; change g.global.load _ _ = _; rw [hglobM0]
            obtain ⟨σ', ops, hinv', hglob', hops_m, hex_iff⟩ :=
              (sim 0).step_sound σ ((g.cta 0).threads 0) st' (g.cta 0).sh sh' hinv hrun_th hreads_eq hst_step
            have hall_ops : ∀ x ∈ ops, x.1 = sw ∧ WriteMatches envV M₀ sw x.2.1 x.2.2.1 x.2.2.2 := by
              intro x hx
              have hm := hops_m x hx
              have hx1 : x.1 = sw := List.mem_singleton.mp hm.1
              exact ⟨hx1, hx1 ▸ hm.2⟩
            have hval_or' : ¬ (sim 0).execd σ' sw ∨ ValOk sh'.global := by
              cases ops with
              | nil =>
                have hgl_eq : sh'.global = g.global := by simpa [SGridConfig.cta] using hglob'
                rcases hval_or with hnex | hv
                · left; intro h; rw [hex_iff] at h
                  rcases h with h | ⟨_, _, _, hm⟩
                  · exact hnex h
                  · cases hm
                · right; rwa [hgl_eq]
              | cons op rest =>
                right
                rw [hglob']
                exact hfold_ops (op :: rest) (g.cta 0).sh.global hall_ops (Or.inl (List.cons_ne_nil _ _))
            refine ⟨by simp [SGridConfig.setPhase, SGridConfig.set, upd],
                    by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hloc', ?_⟩
            -- Analyze `((g.cta 0).threads 0).cont`
            cases hck : ((g.cta 0).threads 0).cont with
            | nil =>
              rcases hth : (g.cta 0).threads 0 with ⟨th0, k0⟩
              rw [hth] at hck hst_step; dsimp only at hck; subst hck
              simp [sexec] at hst_step
            | cons s0 rest0 =>
              rw [hck] at hcont_ok
              rcases hth : (g.cta 0).threads 0 with ⟨th0, k0⟩
              rw [hth] at hck hst_step; dsimp only at hck; subst hck
              cases s0 with
              | skip =>
                simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hst_step
                obtain ⟨rfl, rfl⟩ := hst_step
                left
                refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                        ?_, hglobM0, hval_or'⟩
                simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd,
                       contHasAtMostOneStore, stmtHasAtMostOneStore] using hcont_ok
              | seq s₁ s₂ =>
                simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hst_step
                obtain ⟨rfl, rfl⟩ := hst_step
                have hcont_next : contHasAtMostOneStore (s₁ :: s₂ :: rest0) = true := by
                  simp only [contHasAtMostOneStore, stmtHasAtMostOneStore] at hcont_ok ⊢
                  cases hp1 : (stmtHasAtMostOneStore s₁).1 with
                  | true =>
                    simp only [hp1, ↓reduceIte, Bool.and_eq_true, List.all_cons] at hcont_ok ⊢
                    exact ⟨hcont_ok.1.1, hcont_ok.1.2, hcont_ok.2⟩
                  | false =>
                    simp only [hp1, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hcont_ok ⊢
                    exact ⟨hcont_ok.1.1, hcont_ok.1.2, hcont_ok.2⟩
                left
                refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                        by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hcont_next,
                        hglobM0, hval_or'⟩
              | ite c_g s₁ s₂ =>
                simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hst_step
                obtain ⟨rfl, rfl⟩ := hst_step
                simp only [contHasAtMostOneStore, stmtHasAtMostOneStore, Bool.and_eq_true, Bool.false_eq_true, ↓reduceIte] at hcont_ok
                have hcont_next : contHasAtMostOneStore ((if c_g.holds th0.regs then s₁ else s₂) :: rest0) = true := by
                  split_ifs
                  · simp [contHasAtMostOneStore, stmtHasAtMostOneStore_of_noGlobalWrite hcont_ok.1.1, hcont_ok.2]
                  · simp [contHasAtMostOneStore, stmtHasAtMostOneStore_of_noGlobalWrite hcont_ok.1.2, hcont_ok.2]
                left
                refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                        by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hcont_next,
                        hglobM0, hval_or'⟩
              | doWhile b_l c_g =>
                simp only [sexec, Option.some.injEq, SOutcome.next.injEq] at hst_step
                obtain ⟨rfl, rfl⟩ := hst_step
                simp only [contHasAtMostOneStore, stmtHasAtMostOneStore, Bool.and_eq_true, Bool.false_eq_true, ↓reduceIte] at hcont_ok
                have hcont_next : contHasAtMostOneStore (b_l :: .ite c_g (.doWhile b_l c_g) .skip :: rest0) = true := by
                  simp [contHasAtMostOneStore, stmtHasAtMostOneStore_of_noGlobalWrite hcont_ok.1,
                        stmtHasAtMostOneStore, stmtNoGlobalWrite, hcont_ok.1, hcont_ok.2]
                left
                refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                        by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hcont_next,
                        hglobM0, hval_or'⟩
              | instr gi =>
                simp only [sexec] at hst_step
                split at hst_step
                · cases hst_step
                · cases hge : execG (L.cta (0 : Fin 1).val) (0 : Fin 1).val gi th0 (g.cta 0).sh with
                  | block | wrong _ => rw [hge] at hst_step; cases hst_step
                  | next th1 sh1 =>
                    rw [hge] at hst_step
                    simp only [Option.some.injEq, SOutcome.next.injEq] at hst_step
                    obtain ⟨rfl, rfl⟩ := hst_step
                    cases hmw : gi.instr.mayWriteGlobal with
                    | false =>
                      have hgl_eq : sh1.global = M₀ := (execG_global_frame hmw hge).trans hglobM0
                      simp only [contHasAtMostOneStore, stmtHasAtMostOneStore, hmw, Bool.false_eq_true,
                        ↓reduceIte, Bool.and_eq_true] at hcont_ok
                      left
                      refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                              by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hcont_ok.2,
                              by simpa [SGridConfig.setPhase, SGridConfig.set, upd] using hgl_eq,
                              by simpa [SGridConfig.setPhase, SGridConfig.set, upd] using hval_or'⟩
                    | true =>
                      simp only [contHasAtMostOneStore, stmtHasAtMostOneStore, hmw, ↓reduceIte,
                        Bool.and_eq_true] at hcont_ok
                      cases ops with
                      | nil =>
                        have hgl_eq : sh1.global = M₀ := by
                          have h1 : sh1.global = (g.cta 0).sh.global := by simpa using hglob'
                          exact h1.trans hglobM0
                        left
                        refine ⟨σ', by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinv',
                                by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using contHasAtMostOneStore_of_all_noGlobalWrite hcont_ok.2,
                                by simpa [SGridConfig.setPhase, SGridConfig.set, upd] using hgl_eq,
                                by simpa [SGridConfig.setPhase, SGridConfig.set, upd] using hval_or'⟩
                      | cons op rest =>
                        right
                        refine ⟨by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hcont_ok.2, ?_⟩
                        change ValOk sh1.global
                        rw [hglob']
                        exact hfold_ops (op :: rest) (g.cta 0).sh.global hall_ops (Or.inl (List.cons_ne_nil _ _))
          · obtain ⟨hgl_eq, hall_ng'⟩ := sexec_noGlobalWrite hall_ng hst_step
            have hnc_cont : ∀ s' ∈ ((g.cta 0).threads 0).cont, stmtIsNoCollAsync s' = true :=
              fun s' hs' => stmtIsNoCollAsync_of_noGlobalWrite (List.all_eq_true.mp hall_ng s' hs')
            have hinf' : sh'.inflight = [] :=
              (sexec_preserves_isNoCollAsync hnc_cont hst_step).2.trans hinf
            refine ⟨by simp [SGridConfig.setPhase, SGridConfig.set, upd],
                    by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hinf',
                    Or.inr ⟨by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd] using hall_ng', ?_⟩⟩
            change ValOk sh'.global; rw [hgl_eq]; exact hval_ok
        · cases hst_step
      | barFire hbar =>
        rename_i key
        refine ⟨by simp [SGridConfig.setPhase, SGridConfig.set, upd],
                by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseBar] using hinf, ?_⟩
        rcases hph with ⟨σ, hinv, hcont_ok, hglobM0, hval_or⟩ | ⟨hall_ng, hval_ok⟩
        · left
          refine ⟨σ, ?_, ?_, hglobM0, hval_or⟩
          · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
            by_cases hcond : ((g.ctas 0).threads 0).th.status = .atBar key.2 ∧ (L.cta (0 : Fin 1).val).rankOf (0 : Fin 1).val = key.1
            · simp only [hcond, ↓reduceIte]; exact (sim 0).bar_resume σ ((g.ctas 0).threads 0) key.2 hinv hcond.1
            · simp only [hcond, ↓reduceIte]; exact hinv
          · simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
            by_cases hcond : ((g.ctas 0).threads 0).th.status = .atBar key.2 ∧ (L.cta (0 : Fin 1).val).rankOf (0 : Fin 1).val = key.1
            · simp only [hcond, ↓reduceIte, SCTAConfig.setStatus]; exact hcont_ok
            · simp only [hcond, ↓reduceIte]; exact hcont_ok
        · right
          refine ⟨?_, hval_ok⟩
          simp only [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, ↓reduceIte, SCTAConfig.releaseBar]
          by_cases hcond : ((g.ctas 0).threads 0).th.status = .atBar key.2 ∧ (L.cta (0 : Fin 1).val).rankOf (0 : Fin 1).val = key.1
          · simp only [hcond, ↓reduceIte, SCTAConfig.setStatus]; exact hall_ng
          · simp only [hcond, ↓reduceIte]; exact hall_ng
      | clusterFire _ =>
        refine ⟨by simp [SGridConfig.setPhase, SGridConfig.set, upd],
                by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hinf, ?_⟩
        rcases hph with ⟨σ, hinv, hcont_ok, hglobM0, hval_or⟩ | ⟨hall_ng, hval_ok⟩
        · left
          exact ⟨σ, by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hinv,
                 by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hcont_ok,
                 hglobM0, hval_or⟩
        · right
          exact ⟨by simpa [SGridConfig.setPhase, SGridConfig.set, SGridConfig.cta, upd, SCTAConfig.releaseCluster] using hall_ng,
                 hval_ok⟩
      | asyncComplete hin _ _ =>
        rw [hinf] at hin; simp at hin
      | @warp t₀ _ _ _ hgrp _ _ =>
        exfalso
        have hnc0 : ∀ s' ∈ ((g.cta 0).threads 0).cont, stmtIsNoCollAsync s' = true := by
          rcases hph with ⟨σ, hinv, _, _, _⟩ | ⟨hall_ng, _⟩
          · exact hinv.2
          · exact fun s' hs' => stmtIsNoCollAsync_of_noGlobalWrite (List.all_eq_true.mp hall_ng s' hs')
        have hnot : ∀ w, (g.cta 0).laneState t₀ ≠ .waiting w := by
          intro w hw
          unfold SCTAConfig.laneState at hw
          split at hw
          · rename_i hlt
            dsimp only at hw
            split at hw
            · cases hw
            · have ht0 : (⟨t₀, hlt⟩ : Fin 1) = 0 := Fin.eq_zero _
              rw [ht0] at hw
              cases hcont : ((g.cta 0).threads 0).cont with
              | nil => rw [hcont] at hw; cases hw
              | cons hd tl =>
                rw [hcont] at hw
                cases hd with
                | skip | seq _ _ | ite _ _ _ | doWhile _ _ => cases hw
                | instr gi =>
                  dsimp only at hw
                  split at hw
                  · rename_i hcond
                    have hc := collective?_none_of_isNoCollAsync (hnc0 (.instr gi) (by rw [hcont]; exact List.mem_cons_self))
                    simp [hc] at hcond
                  · cases hw
          · cases hw
        have hnone := group_of_not_waiting (g.cta 0).laneState t₀ hnot
        rw [hnone] at hgrp; cases hgrp
      | @pairEarly t₀ _ _ hgrp _ =>
        exfalso
        have hnc0 : ∀ s' ∈ ((g.cta 0).threads 0).cont, stmtIsNoCollAsync s' = true := by
          rcases hph with ⟨σ, hinv, _, _, _⟩ | ⟨hall_ng, _⟩
          · exact hinv.2
          · exact fun s' hs' => stmtIsNoCollAsync_of_noGlobalWrite (List.all_eq_true.mp hall_ng s' hs')
        have hnot : ∀ w, (g.cta 0).laneState t₀ ≠ .waiting w := by
          intro w hw
          unfold SCTAConfig.laneState at hw
          split at hw
          · rename_i hlt
            dsimp only at hw
            split at hw
            · cases hw
            · have ht0 : (⟨t₀, hlt⟩ : Fin 1) = 0 := Fin.eq_zero _
              rw [ht0] at hw
              cases hcont : ((g.cta 0).threads 0).cont with
              | nil => rw [hcont] at hw; cases hw
              | cons hd tl =>
                rw [hcont] at hw
                cases hd with
                | skip | seq _ _ | ite _ _ _ | doWhile _ _ => cases hw
                | instr gi =>
                  dsimp only at hw
                  split at hw
                  · rename_i hcond
                    have hc := collective?_none_of_isNoCollAsync (hnc0 (.instr gi) (by rw [hcont]; exact List.mem_cons_self))
                    simp [hc] at hcond
                  · cases hw
          · cases hw
        have hnone := group_of_not_waiting (g.cta 0).laneState t₀ hnot
        rw [hnone] at hgrp; cases hgrp
  have hP_all : ∀ g : SGridConfig 𝕜 1 1,
      Relation.ReflTransGen (SGridStep L) (SGridConfig.init body L regs M₀) g → P g := by
    intro g hg
    induction hg with
    | refl => exact hinit
    | tail _ hst ih => exact hstep ih hst
  obtain ⟨hnc, _, hph⟩ := hP_all g_f hrun
  rcases hph with ⟨σ, hinv, _, _, hval_or⟩ | ⟨_, hval_ok⟩
  · have hex := (sim 0).done_complete σ ((g_f.cta 0).threads 0) hinv (hfin 0 0 hnc) sw List.mem_cons_self a hrun_sw
    rcases hval_or with hnex | hval_ok
    · exact False.elim (hnex hex)
    · exact hval_ok
  · exact hval_ok

end Helpers

end TensorLean.Spec.ValHelpers
