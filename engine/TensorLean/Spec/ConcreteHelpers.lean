import Spec.Lowering.MemSpec
import Reconstruct.FootprintCert
import Reconstruct.FootprintCertT
import Reconstruct.FootprintCertExt
import Reconstruct.SummaryTactic
import Reconstruct.StructuralCert
import TensorLean.Loop.BinarySearch

/-!
# Reusable Official `MemSpec` & `SGridStep*` Proof Helpers (`TensorLean.Spec.ConcreteHelpers`)

Standalone, zero-`sorryAx`, zero-`native_decide` library of pure bit-vector, `SymTerm.eval`,
`CudaLaunchFits`, `OutputCell`, and binary-search-to-`Finset.sum` bridge theorems.

Generated spec-bound certificates (`SpecBinding.lean`, `Concrete.lean`, `Functional.lean`)
import this library so each generated proof remains compact, fast to check, and strictly
kernel-verified against official `Spec.Lowering.MemSpec` and `Reconstruct.FootprintCert`.
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Lowering Frontend
open PtxSem.Symbolic.Reconstruct.Summary
open PtxSem.Symbolic.Reconstruct.PureCert
open PtxSem.Symbolic.Reconstruct.FootprintCert
open PtxSem.Symbolic.Reconstruct.StructuralCert
open PtxSem.Symbolic.Reconstruct.SummaryTactic

namespace TensorLean.Spec.ConcreteHelpers

/-! ## 1. Pure Integer `SymTerm` Evaluation Helpers -/

def isPureInt : SymTerm → Bool
  | .const _ | .var _ => true
  | .unknown => false
  | .app1 f a => !f.isData && isPureInt a
  | .app2 f a b =>
    !f.isData && (match f with | .cutValue _ _ => false | _ => true) && isPureInt a && isPureInt b
  | .app3 f a b c =>
    (match f with | .madLo _ | .madWide _ | .bfe _ | .prmt => true | _ => false) &&
      isPureInt a && isPureInt b && isPureInt c

theorem evalVal_eq_map_int_eval {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜]
    [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜]
    {env : Var → Option ℤ} {M₀ : Mem 𝕜} :
    ∀ {t : SymTerm}, isPureInt t = true →
      t.evalVal (fun v => (env v).map .int) M₀ = (t.eval env).map .int
  | .const _, _ => rfl
  | .var _, _ => rfl
  | .unknown, h => by simp [isPureInt] at h
  | .app1 f a, h => by
    simp only [isPureInt, Bool.and_eq_true, Bool.not_eq_true'] at h
    have iha := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.2
    simp only [SymTerm.evalVal, SymTerm.eval, iha, Option.bind_eq_bind]
    cases ha : a.eval env with
    | none => rfl
    | some za =>
      simp only [Option.map_some, Option.bind_some]
      rw [Fn1.evalIn_of_not_isData env (by simp [h.1]), Fn1.evalVal_int h.1]
  | .app2 f a b, h => by
    simp only [isPureInt, Bool.and_eq_true, Bool.not_eq_true'] at h
    have iha := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.1.2
    have ihb := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.2
    have hcut : ∀ s w, f ≠ .cutValue s w := by
      intro s w heq; subst heq; cases h.1.1.2
    simp only [SymTerm.evalVal, SymTerm.eval, iha, ihb, Option.bind_eq_bind]
    cases ha : a.eval env with
    | none => rfl
    | some za =>
      cases hb : b.eval env with
      | none => rfl
      | some zb =>
        simp only [Option.map_some, Option.bind_some]
        exact Fn2.evalVal_int h.1.1.1 hcut _ M₀ za zb
  | .app3 f a b c, h => by
    simp only [isPureInt, Bool.and_eq_true] at h
    have iha := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.1.1.2
    have ihb := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.1.2
    have ihc := evalVal_eq_map_int_eval (env := env) (M₀ := M₀) h.2
    cases f with
    | madLo _ | madWide _ | bfe _ | prmt =>
      simp only [SymTerm.evalVal, SymTerm.eval, iha, ihb, ihc, Option.bind_eq_bind]
      cases ha : a.eval env with
      | none => rfl
      | some za =>
        cases hb : b.eval env with
        | none => rfl
        | some zb =>
          cases hc : c.eval env with
          | none => rfl
          | some zc =>
            simp only [Option.map_some, Option.bind_some]
            exact Fn3.evalVal_int (𝕜 := 𝕜) rfl za zb zc
    | _ => cases h.1.1.1

theorem eval_of_evalInt_pure {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜]
    [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜]
    {env : Var → Option ℤ} {M₀ : Mem 𝕜} {t : SymTerm} {z : ℤ}
    (hp : isPureInt t = true)
    (he : evalInt (fun v => (env v).map Val.int) M₀ t = some z) :
    t.eval env = some z := by
  have hv : t.evalVal (fun v => (env v).map .int) M₀ = some (.int z) := evalVal_of_evalInt he
  rw [evalVal_eq_map_int_eval hp] at hv
  cases he' : t.eval env with
  | none => rw [he'] at hv; cases hv
  | some z' =>
    rw [he'] at hv
    simp only [Option.map_some, Option.some.injEq, Val.int.injEq] at hv
    exact congrArg some hv

/-- Reverse bridge: for any pure integer `SymTerm`, evaluating over the integer-projection of `env`
    directly yields `evalInt env M₀ t = some z` even if `env` holds non-integer values at other vars. -/
theorem evalVal_of_pure_eval {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜]
    [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜]
    {env : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} :
    ∀ {t : SymTerm} {z : ℤ}, isPureInt t = true →
      t.eval (fun v => match env v with | some (.int k) => some k | _ => none) = some z →
      t.evalVal env M₀ = some (.int z)
  | .const c, z, _, he => by simp [SymTerm.eval] at he; subst he; rfl
  | .var v, z, _, he => by
    simp only [SymTerm.eval] at he
    cases hv : env v with
    | none => rw [hv] at he; cases he
    | some val =>
      cases val with
      | int k => rw [hv] at he; simp at he; subst he; simp [SymTerm.evalVal, hv]
      | num _ _ | pair _ _ => rw [hv] at he; cases he
  | .unknown, _, h, _ => by simp [isPureInt] at h
  | .app1 f a, z, h, he => by
    simp only [isPureInt, Bool.and_eq_true, Bool.not_eq_true'] at h
    simp only [SymTerm.eval, Option.bind_eq_bind] at he
    cases ha : a.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
    | none => rw [ha] at he; cases he
    | some za =>
      rw [ha, Option.bind_some] at he
      have iha := evalVal_of_pure_eval (M₀ := M₀) h.2 ha
      simp only [SymTerm.evalVal, iha, Option.bind_eq_bind, Option.bind_some]
      rw [Fn1.evalIn_of_not_isData _ (by simp [h.1])] at he
      rw [Fn1.evalVal_int h.1, he]; rfl
  | .app2 f a b, z, h, he => by
    simp only [isPureInt, Bool.and_eq_true, Bool.not_eq_true'] at h
    have hcut : ∀ s w, f ≠ .cutValue s w := by intro s w heq; subst heq; cases h.1.1.2
    simp only [SymTerm.eval, Option.bind_eq_bind] at he
    cases ha : a.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
    | none => rw [ha] at he; cases he
    | some za =>
      cases hb : b.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
      | none => rw [ha, hb] at he; cases he
      | some zb =>
        rw [ha, hb, Option.bind_some, Option.bind_some] at he
        have iha := evalVal_of_pure_eval (M₀ := M₀) h.1.2 ha
        have ihb := evalVal_of_pure_eval (M₀ := M₀) h.2 hb
        simp only [SymTerm.evalVal, iha, ihb, Option.bind_eq_bind, Option.bind_some]
        rw [Fn2.evalVal_int h.1.1.1 hcut _ M₀ za zb, he]; rfl
  | .app3 f a b c, z, h, he => by
    simp only [isPureInt, Bool.and_eq_true] at h
    cases f with
    | madLo _ | madWide _ | bfe _ | prmt =>
      simp only [SymTerm.eval, Option.bind_eq_bind] at he
      cases ha : a.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
      | none => rw [ha] at he; cases he
      | some za =>
        cases hb : b.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
        | none => rw [ha, hb] at he; cases he
        | some zb =>
          cases hc : c.eval (fun v => match env v with | some (.int k) => some k | _ => none) with
          | none => rw [ha, hb, hc] at he; cases he
          | some zc =>
            rw [ha, hb, hc, Option.bind_some, Option.bind_some, Option.bind_some] at he
            have iha := evalVal_of_pure_eval (M₀ := M₀) h.1.1.2 ha
            have ihb := evalVal_of_pure_eval (M₀ := M₀) h.1.2 hb
            have ihc := evalVal_of_pure_eval (M₀ := M₀) h.2 hc
            simp only [SymTerm.evalVal, iha, ihb, ihc, Option.bind_eq_bind, Option.bind_some]
            rw [Fn3.evalVal_int (𝕜 := 𝕜) rfl za zb zc, he]; rfl
    | _ => cases h.1.1.1

theorem evalInt_of_pure_eval {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜]
    [IsStrictOrderedRing 𝕜] [FloorRing 𝕜] [Spec.Transcendental 𝕜]
    {env : Var → Option (Val 𝕜)} {M₀ : Mem 𝕜} {t : SymTerm} {z : ℤ}
    (hp : isPureInt t = true)
    (he : t.eval (fun v => match env v with | some (.int k) => some k | _ => none) = some z) :
    evalInt env M₀ t = some z := by
  simp [evalInt, evalVal_of_pure_eval hp he]

theorem emod_add_l (a b m : ℤ) : (a % m + b) % m = (a + b) % m := by
  rw [Int.add_emod, Int.emod_emod, ← Int.add_emod]

/-! ## 2. Bit-Vector Disjointness & Masking Lemmas -/

/-- General power-of-2 bit-packing identity: `(cx * 2^k) ||| tx = cx * 2^k + tx` whenever `tx < 2^k`. -/
theorem nat_shl_or_eq (k cx tx : ℕ) (htx : tx < 2 ^ k) :
    (cx * 2 ^ k) ||| tx = cx * 2 ^ k + tx := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.mul_comm cx (2 ^ k), Nat.testBit_two_pow_mul_add _ htx]
  by_cases hj : j < k
  · have hc0 : (2 ^ k * cx).testBit j = false := by
      have := Nat.testBit_two_pow_mul_add cx (b := 0) (Nat.two_pow_pos k) j
      simpa [hj] using this
    simp only [hj, ↓reduceIte, hc0, Bool.false_or]
  · have ht0 : tx.testBit j = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le htx
        (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : k ≤ j)))
    have hcj : (2 ^ k * cx).testBit j = cx.testBit (j - k) := by
      have := Nat.testBit_two_pow_mul_add cx (b := 0) (Nat.two_pow_pos k) j
      simpa [hj] using this
    simp only [hj, ↓reduceIte, ht0, hcj, Bool.or_false]

theorem nat_shl7_or_eq (cx tx : ℕ) (htx : tx < 128) :
    (cx * 128) ||| tx = cx * 128 + tx :=
  nat_shl_or_eq 7 cx tx htx

theorem nat_and_mask_low2 (n : Nat) (hn : n < 2 ^ 32) :
    n &&& 4294967292 = (n / 4) * 4 := by
  have hmask : ∀ j < 32, (4294967292 : Nat).testBit j = decide (2 ≤ j) := by
    have hc : (List.range 32).all (fun j => (4294967292 : Nat).testBit j == decide (2 ≤ j)) = true := by decide
    intro j hj
    exact beq_iff_eq.mp (List.all_eq_true.mp hc j (List.mem_range.mpr hj))
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_and]
  have hdecomp : n = 2 ^ 2 * (n / 4) + n % 4 := by omega
  have hL : n.testBit i = if i < 2 then (n % 4).testBit i else (n / 4).testBit (i - 2) := by
    conv_lhs => rw [hdecomp]
    exact Nat.testBit_two_pow_mul_add (n / 4) (by omega) i
  have hR : ((n / 4) * 4).testBit i = if i < 2 then false else (n / 4).testBit (i - 2) := by
    have : (n / 4) * 4 = 2 ^ 2 * (n / 4) + 0 := by omega
    rw [this, Nat.testBit_two_pow_mul_add (n / 4) (by decide) i]
    split_ifs <;> simp
  rw [hL, hR]
  by_cases h32 : i < 32
  · rw [hmask i h32]
    by_cases h2 : i < 2
    · simp [h2, show ¬ 2 ≤ i by omega]
    · simp [h2, show 2 ≤ i by omega]
  · have hM0 : (4294967292 : Nat).testBit i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le (by decide : (4294967292 : Nat) < 2 ^ 32)
        (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 32 ≤ i)))
    have hq0 : (n / 4).testBit (i - 2) = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le (show n / 4 < 2 ^ 30 by omega)
        (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 30 ≤ i - 2)))
    simp [hM0, hq0, show ¬ i < 2 by omega]

theorem nat_or_disjoint_512 (t s : Nat) (ht : t < 512) :
    t ||| (512 * s) = t + 512 * s := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or]
  have h512 : 512 * s = 2 ^ 9 * s + 0 := by omega
  have hadd : t + 512 * s = 2 ^ 9 * s + t := by omega
  rw [hadd, h512, Nat.testBit_two_pow_mul_add s (by decide : 0 < 2 ^ 9) i,
      Nat.testBit_two_pow_mul_add s (by omega : t < 2 ^ 9) i]
  by_cases hi : i < 9
  · simp [hi]
  · have ht0 : t.testBit i = false :=
      Nat.testBit_lt_two_pow (lt_of_lt_of_le (show t < 2 ^ 9 by omega)
        (Nat.pow_le_pow_right (by decide : 0 < 2) (by omega : 9 ≤ i)))
    simp [hi, ht0]

/-! ## 3. `evalInt` Compositional Arithmetic Rules -/

section EvalIntRules
variable {𝕜 : Type} [Field 𝕜] [LinearOrder 𝕜] [IsStrictOrderedRing 𝕜]
  [FloorRing 𝕜] [Spec.Transcendental 𝕜]

theorem evalInt_and_u32_mask {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a : SymTerm} {n : Nat}
    (ha : evalInt env M a = some (n : ℤ)) (hn : n < 2 ^ 32) :
    evalInt env M (.app2 (.ibin .and ⟨.b, .w32⟩) a (.const 4294967292)) = some (((n / 4) * 4 : ℕ) : ℤ) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, SymTerm.evalVal,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read, bitsOf,
    reduceCtorEq, ↓reduceIte, Width.bits, Option.map_some, Option.some.injEq]
  have h1 : ((n : ℤ) % 2 ^ 32).toNat = n := by
    rw [Int.emod_eq_of_lt (Int.natCast_nonneg n) (by omega)]; exact Int.toNat_natCast n
  have h2 : ((4294967292 : ℤ) % 2 ^ 32).toNat = 4294967292 := by decide
  rw [h1, h2, nat_and_mask_low2 n hn]
  exact Int.emod_eq_of_lt (by omega) (by omega)

theorem evalInt_or_b32_512 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a : SymTerm}
    {t s : Nat} (ha : evalInt env M a = some (t : ℤ)) (ht : t < 512) (hs : s < 4) :
    evalInt env M (.app2 (.ibin .or ⟨.b, .w32⟩) a (.const ((512 * s : ℕ) : ℤ))) =
      some ((t + 512 * s : ℕ) : ℤ) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, SymTerm.evalVal,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read, bitsOf,
    reduceCtorEq, ↓reduceIte, Width.bits, Option.map_some, Option.some.injEq]
  have h1 : ((t : ℤ) % 2 ^ 32).toNat = t := by
    rw [Int.emod_eq_of_lt (Int.natCast_nonneg t) (by omega)]; exact Int.toNat_natCast t
  have h2 : (((512 * s : ℕ) : ℤ) % 2 ^ 32).toNat = 512 * s := by
    rw [Int.emod_eq_of_lt (Int.natCast_nonneg _) (by omega)]; exact Int.toNat_natCast _
  rw [h1, h2, nat_or_disjoint_512 t s ht]
  exact Int.emod_eq_of_lt (by omega) (by omega)

theorem evalInt_cvt_u32_u16 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a : SymTerm} {x : ℤ}
    (ha : evalInt env M a = some x) (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 16) :
    evalInt env M (.app1 (.cvt false .w32 false .w16 .w16) a) = some x := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, Option.bind_some,
    Fn1.evalVal, Fn1.isData, Bool.false_eq_true, ↓reduceIte, Fn1.eval,
    false_and, Width.bits, Option.map_some, Option.some.injEq]
  omega

theorem evalInt_cvt_u16_u32 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a : SymTerm} {x : ℤ}
    (ha : evalInt env M a = some x) (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 16) :
    evalInt env M (.app1 (.cvt false .w16 false .w32 .w32) a) = some x := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, Option.bind_some,
    Fn1.evalVal, Fn1.isData, Bool.false_eq_true, ↓reduceIte, Fn1.eval,
    false_and, Width.bits, Option.map_some, Option.some.injEq]
  omega

theorem evalInt_div_u16 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b : SymTerm} {x y : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y)
    (hx0 : 0 ≤ x) (hxl : x < 2 ^ 16) (hy0 : 0 < y) (hyl : y < 2 ^ 16) :
    evalInt env M (.app2 (.ibin .div ⟨.u, .w16⟩) a b) = some (x / y) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read, Width.bits,
    reduceCtorEq, false_and, or_false, ↓reduceIte]
  have hy_mod : y % 2 ^ 16 = y := Int.emod_eq_of_lt (by omega) hyl
  have hx_mod : x % 2 ^ 16 = x := Int.emod_eq_of_lt hx0 hxl
  simp only [hy_mod, hx_mod, show y ≠ 0 by omega, ↓reduceIte, Option.map_some, Option.some.injEq]
  rw [Int.tdiv_eq_ediv_of_nonneg hx0]
  exact Int.emod_eq_of_lt (Int.ediv_nonneg hx0 (by omega)) (lt_of_le_of_lt (Int.ediv_le_self y hx0) hxl)

theorem evalInt_mulLo_s16 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b : SymTerm} {x y : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y)
    (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 15) (hy0 : 0 ≤ y) (hy1 : y < 2 ^ 15)
    (hxy : x * y < 2 ^ 15) :
    evalInt env M (.app2 (.ibin .mulLo ⟨.s, .w16⟩) a b) = some (x * y) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read, ↓reduceIte,
    Option.map_some, Option.some.injEq]
  have sx : toSigned .w16 x = x := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have sy : toSigned .w16 y = y := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  rw [sx, sy]
  exact Int.emod_eq_of_lt (mul_nonneg hx0 hy0) (by simp only [Width.bits]; omega)

theorem evalInt_sub_s16 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b : SymTerm} {x y : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y)
    (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 15) (hy0 : 0 ≤ y) (hyx : y ≤ x) :
    evalInt env M (.app2 (.ibin .sub ⟨.s, .w16⟩) a b) = some (x - y) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read,
    Option.map_some, Option.some.injEq]
  have sx : toSigned .w16 x = x := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have sy : toSigned .w16 y = y := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  rw [sx, sy]
  exact Int.emod_eq_of_lt (by omega) (by simp only [Width.bits]; omega)

theorem evalInt_madLo32 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b c : SymTerm} {x y z : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y) (hc : evalInt env M c = some z)
    (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 31) (hy0 : 0 ≤ y) (hy1 : y < 2 ^ 31)
    (hz0 : 0 ≤ z) (hz1 : z < 2 ^ 31) :
    evalInt env M (.app3 (.madLo ⟨.s, .w32⟩) a b c) = some ((x * y + z) % 2 ^ 32) := by
  have hva := evalVal_of_evalInt ha
  have hvb := evalVal_of_evalInt hb
  have hvc := evalVal_of_evalInt hc
  have hfv : Fn3.evalVal (𝕜 := 𝕜) (.madLo ⟨.s, .w32⟩) (.int x) (.int y) (.int z) =
      some (.int ((x * y + z) % 2 ^ 32)) := rfl
  simp only [evalInt, SymTerm.evalVal, Option.bind_eq_bind, hva, hvb, hvc, Option.bind_some, hfv]

theorem evalInt_mulWide_u32 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b : SymTerm} {x y : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y)
    (hx0 : 0 ≤ x) (hx1 : x < 2 ^ 32) (hy0 : 0 ≤ y) (hy1 : y < 2 ^ 32) :
    evalInt env M (.app2 (.mulWide ⟨.u, .w32⟩) a b) = some (x * y) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb,
    Option.bind_some, Fn2.evalVal, Fn2.isData, Bool.false_eq_true, ↓reduceIte,
    Fn2.eval, ITy.read, reduceCtorEq, Width.bits, Option.map_some, Option.some.injEq]
  have hmul_hi : x * y < 2 ^ 64 := by nlinarith
  exact Int.emod_eq_of_lt (mul_nonneg hx0 hy0) hmul_hi

theorem evalInt_add64 {env : Var → Option (Val 𝕜)} {M : Mem 𝕜} {a b : SymTerm} {x y : ℤ}
    (ha : evalInt env M a = some x) (hb : evalInt env M b = some y) :
    evalInt env M (.app2 (.ibin .add ⟨.s, .w64⟩) a b) = some ((x + y) % 2 ^ 64) := by
  rw [evalInt, SymTerm.evalVal]
  simp only [Option.bind_eq_bind, evalVal_of_evalInt ha, evalVal_of_evalInt hb,
    Option.bind_some, fn2_evalVal_ibin, Fn2.eval, IBin.eval, ITy.read,
    Option.map_some, Option.some.injEq]
  have hmod : ∀ u : ℤ, toSigned .w64 u % 2 ^ 64 = u % 2 ^ 64 := by
    intro u; dsimp [toSigned, Width.bits]; split_ifs <;> omega
  show (toSigned .w64 x + toSigned .w64 y) % 2 ^ 64 = (x + y) % 2 ^ 64
  rw [Int.add_emod, hmod x, hmod y, ← Int.add_emod]

/-- Pure `SymTerm.eval` rule for `mad.lo.s32(ctaid.x, B, tid.x)` when `cx * B + tx < 2^31`. -/
theorem eval_madLo32_linear {env : Var → Option ℤ} {B cx tx : ℕ} {bTy : Basic}
    (hcx_env : env (.sreg .ctaidX) = some (cx : ℤ))
    (htx_env : env (.sreg .tidX) = some (tx : ℤ))
    (hcx : cx < 2 ^ 31) (hB : B < 2 ^ 31) (htx : tx < 2 ^ 31)
    (hsum : cx * B + tx < 2 ^ 32) :
    (SymTerm.app3 (.madLo ⟨bTy, .w32⟩) (.var (.sreg .ctaidX)) (.const (B : ℤ)) (.var (.sreg .tidX))).eval env =
      some ((cx * B + tx : ℕ) : ℤ) := by
  have h1 : ((cx : ℤ) * (B : ℤ) + (tx : ℤ)) % (2 ^ 32 : ℤ) = ((cx * B + tx : ℕ) : ℤ) := by
    push_cast; exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hsum)
  have scx : toSigned .w32 (cx : ℤ) = (cx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have sB : toSigned .w32 (B : ℤ) = (B : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have stx : toSigned .w32 (tx : ℤ) = (tx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  simp only [SymTerm.eval, hcx_env, htx_env, Option.bind_eq_bind, Option.bind_some,
    Fn3.eval, ITy.read, Width.bits, scx, sB, stx, ite_self, Option.some.injEq]
  exact h1

/-- Pure `SymTerm.eval` rule for `or.b32(shl.b32(ctaid.x, k), tid.x)` when `tx < 2^k` and `cx * 2^k + tx < 2^32`. -/
theorem eval_shl_or32_linear {env : Var → Option ℤ} {k cx tx : ℕ}
    (hcx_env : env (.sreg .ctaidX) = some (cx : ℤ))
    (htx_env : env (.sreg .tidX) = some (tx : ℤ))
    (hk : k ≤ 31) (htx : tx < 2 ^ k) (hsum : cx * 2 ^ k + tx < 2 ^ 32) :
    (SymTerm.app2 (.ibin .or ⟨.b, .w32⟩)
      (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const (k : ℤ)))
      (.var (.sreg .tidX))).eval env =
      some ((cx * 2 ^ k + tx : ℕ) : ℤ) := by
  have h1 : (cx : ℤ) * (2 ^ k : ℤ) < 2 ^ 32 := by exact_mod_cast Nat.lt_of_le_of_lt (Nat.le_add_right _ tx) hsum
  have hmod1 : ((cx : ℤ) * (2 ^ k : ℤ)) % (2 ^ 32 : ℤ) = (cx : ℤ) * (2 ^ k : ℤ) :=
    Int.emod_eq_of_lt (by positivity) h1
  have hmod2 : ((tx : ℤ)) % (2 ^ 32 : ℤ) = (tx : ℤ) :=
    Int.emod_eq_of_lt (by positivity) (by exact_mod_cast Nat.lt_of_le_of_lt (Nat.le_add_left tx _) hsum)
  have htonat1 : ((cx : ℤ) * (2 ^ k : ℤ)).toNat = cx * 2 ^ k := by
    have : ((cx * 2 ^ k : ℕ) : ℤ) = (cx : ℤ) * (2 ^ k : ℤ) := by push_cast; rfl
    rw [← this, Int.toNat_natCast]
  have hmin : min k 32 = k := Nat.min_eq_left (by omega)
  have hor := nat_shl_or_eq k cx tx htx
  simp only [SymTerm.eval, hcx_env, htx_env, Option.bind_eq_bind, Option.bind_some,
    Fn2.eval, IBin.eval, ITy.read, bitsOf, Width.bits, Option.map_some,
    show (Basic.b = Basic.s) = False from by decide, ↓reduceIte,
    Int.toNat_natCast, hmin, hmod1, hmod2, htonat1, Option.some.injEq]
  rw [hor]
  exact Int.emod_eq_of_lt (by positivity) (by exact_mod_cast hsum)

/-- Pure `SymTerm.eval` rule for `add64(param outOff .w64, mulWide(idxTerm, elemBytes))`. -/
theorem eval_add64_mulWide {env : Var → Option ℤ} {outOff : ℕ} {idxTerm : SymTerm}
    {base idx elemBytes : ℕ} {bMul bAdd : Basic}
    (hbase_env : env (.param outOff .w64) = some (base : ℤ))
    (hidx_env : idxTerm.eval env = some (idx : ℤ))
    (hidx : idx < 2 ^ 31) (heb : elemBytes < 2 ^ 31)
    (hbase_lt : (base : ℤ) < 2 ^ 64)
    (hsum : (base : ℤ) + (idx : ℤ) * (elemBytes : ℤ) < 2 ^ 64) :
    (SymTerm.app2 (.ibin .add ⟨bAdd, .w64⟩) (.var (.param outOff .w64))
      (.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const (elemBytes : ℤ)))).eval env =
      some ((base : ℤ) + (idx : ℤ) * (elemBytes : ℤ)) := by
  have hmul_lt : (idx : ℤ) * (elemBytes : ℤ) < 2 ^ 64 := by nlinarith
  have hmul_mod : (idx : ℤ) * (elemBytes : ℤ) % (2 ^ 64 : ℤ) = (idx : ℤ) * (elemBytes : ℤ) :=
    Int.emod_eq_of_lt (by positivity) hmul_lt
  have hsum_mod : ((base : ℤ) + (idx : ℤ) * (elemBytes : ℤ)) % (2 ^ 64 : ℤ) =
      (base : ℤ) + (idx : ℤ) * (elemBytes : ℤ) :=
    Int.emod_eq_of_lt (by positivity) hsum
  have hmod64 : ∀ u : ℤ, toSigned .w64 u % (2 ^ 64 : ℤ) = u % (2 ^ 64 : ℤ) := by
    intro u; dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have si : toSigned .w32 (idx : ℤ) = (idx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have se : toSigned .w32 (elemBytes : ℤ) = (elemBytes : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hmul_ev : (SymTerm.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const (elemBytes : ℤ))).eval env =
      some ((idx : ℤ) * (elemBytes : ℤ)) := by
    simp only [SymTerm.eval, hidx_env, Option.bind_eq_bind, Option.bind_some,
      Fn2.eval, ITy.read, Width.bits, reduceCtorEq, ↓reduceIte, si, se, ite_self, Option.some.injEq]
    exact hmul_mod
  have hadd_ev : (SymTerm.app2 (.ibin .add ⟨bAdd, .w64⟩) (.var (.param outOff .w64))
      (.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const (elemBytes : ℤ)))).eval env =
      some ((base : ℤ) + (idx : ℤ) * (elemBytes : ℤ)) := by
    change Option.bind (env (.param outOff .w64)) (fun va =>
      Option.bind ((SymTerm.app2 (.mulWide ⟨bMul, .w32⟩) idxTerm (.const (elemBytes : ℤ))).eval env) (fun vb =>
        Fn2.eval (.ibin .add ⟨bAdd, .w64⟩) va vb)) = _
    rw [hbase_env, hmul_ev]
    simp only [Option.bind_some, Fn2.eval, IBin.eval, ITy.read, Width.bits, Option.map_some, Option.some.injEq]
    split_ifs
    · rw [Int.add_emod, hmod64, hmod64, ← Int.add_emod]; exact hsum_mod
    · exact hsum_mod
  exact hadd_ev

/-- Pure `SymTerm.eval` rule for `¬(setp.ge.s32 idx N)` returning `1` iff `idx < N`. -/
theorem eval_pnot_setp_ge32 {env : Var → Option ℤ} {idxTerm : SymTerm} {nOff idx N : ℕ}
    {bCmp : Basic}
    (hidx_env : idxTerm.eval env = some (idx : ℤ))
    (hN_env : env (.param nOff .w32) = some (N : ℤ))
    (hidx : idx < 2 ^ 31) (hN : N < 2 ^ 31) :
    (SymTerm.app1 .pnot (.app2 (.setp .ge ⟨bCmp, .w32⟩) idxTerm (.var (.param nOff .w32)))).eval env =
      some (if idx < N then 1 else 0) := by
  have hsi : toSigned .w32 (idx : ℤ) = (idx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hsN : toSigned .w32 (N : ℤ) = (N : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hinner : (SymTerm.app2 (.setp .ge ⟨bCmp, .w32⟩) idxTerm (.var (.param nOff .w32))).eval env =
      some (if (idx : ℤ) ≥ (N : ℤ) then 1 else 0) := by
    simp only [SymTerm.eval, hidx_env, hN_env, Option.bind_eq_bind, Option.bind_some,
      Fn2.eval, Cmp.eval, ITy.read, hsi, hsN, ite_self, decide_eq_true_eq, Option.some.injEq]
  change Option.bind ((SymTerm.app2 (.setp .ge ⟨bCmp, .w32⟩) idxTerm (.var (.param nOff .w32))).eval env)
    (fun v => Fn1.eval .pnot v) = _
  rw [hinner]
  simp only [Option.bind_some, Fn1.eval, Option.some.injEq]
  split_ifs <;> omega

/-- Pure `SymTerm.eval` rule for `¬(setp.le.s32 N idx)` returning `1` iff `idx < N`. -/
theorem eval_pnot_setp_le32 {env : Var → Option ℤ} {idxTerm : SymTerm} {nOff idx N : ℕ}
    {bCmp : Basic}
    (hidx_env : idxTerm.eval env = some (idx : ℤ))
    (hN_env : env (.param nOff .w32) = some (N : ℤ))
    (hidx : idx < 2 ^ 31) (hN : N < 2 ^ 31) :
    (SymTerm.app1 .pnot (.app2 (.setp .le ⟨bCmp, .w32⟩) (.var (.param nOff .w32)) idxTerm)).eval env =
      some (if idx < N then 1 else 0) := by
  have hsi : toSigned .w32 (idx : ℤ) = (idx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hsN : toSigned .w32 (N : ℤ) = (N : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hinner : (SymTerm.app2 (.setp .le ⟨bCmp, .w32⟩) (.var (.param nOff .w32)) idxTerm).eval env =
      some (if (N : ℤ) ≤ (idx : ℤ) then 1 else 0) := by
    simp only [SymTerm.eval, hidx_env, hN_env, Option.bind_eq_bind, Option.bind_some,
      Fn2.eval, Cmp.eval, ITy.read, hsi, hsN, ite_self, decide_eq_true_eq, Option.some.injEq]
  change Option.bind ((SymTerm.app2 (.setp .le ⟨bCmp, .w32⟩) (.var (.param nOff .w32)) idxTerm).eval env)
    (fun v => Fn1.eval .pnot v) = _
  rw [hinner]
  simp only [Option.bind_some, Fn1.eval, Option.some.injEq]
  split_ifs <;> omega

/-- Pure `SymTerm.eval` rule for `setp.lt.s32 idx N` returning `1` iff `idx < N`. -/
theorem eval_setp_lt32 {env : Var → Option ℤ} {idxTerm : SymTerm} {nOff idx N : ℕ}
    {bCmp : Basic}
    (hidx_env : idxTerm.eval env = some (idx : ℤ))
    (hN_env : env (.param nOff .w32) = some (N : ℤ))
    (hidx : idx < 2 ^ 31) (hN : N < 2 ^ 31) :
    (SymTerm.app2 (.setp .lt ⟨bCmp, .w32⟩) idxTerm (.var (.param nOff .w32))).eval env =
      some (if idx < N then 1 else 0) := by
  have hsi : toSigned .w32 (idx : ℤ) = (idx : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  have hsN : toSigned .w32 (N : ℤ) = (N : ℤ) := by dsimp [toSigned, Width.bits]; split_ifs <;> omega
  simp only [SymTerm.eval, hidx_env, hN_env, Option.bind_eq_bind, Option.bind_some,
    Fn2.eval, Cmp.eval, ITy.read, hsi, hsN, ite_self, decide_eq_true_eq, Option.some.injEq]
  split_ifs <;> omega

/-! ## 4. General `CudaLaunchFits` & `OutputCell` Helpers -/

theorem cuda_param_facts_gen {ms : MemSpec 𝕜} {L : Launch 𝕜}
    (hC : CudaLaunchFits ms L)
    (nm : String) (p : Param) (off : Nat) (ty : SrcType) (w : Width)
    (hbind : ms.binding nm = some (.param p.name off ty))
    (hpmem : p ∈ ms.params)
    (hpw : ty.ptxWidth = some w) (hnotf : ∀ fmt, ty ≠ .float fmt) :
    MemRead.load L.param (p.offset + off) w = some (.int (paramInt L (p.offset + off) w)) ∧
    MemRead.intAt? L.param (p.offset + off) w = some (paramInt L (p.offset + off) w) ∧
    0 ≤ paramInt L (p.offset + off) w ∧ paramInt L (p.offset + off) w < 2 ^ w.bits := by
  have h := hC.2.2.2.2 nm p.name off ty hbind p hpmem rfl
  cases ty with
  | float fmt => exact absurd rfl (hnotf fmt)
  | int _ _ | bool | pointer _ =>
    obtain ⟨_z, _hc, _h0, _hlt⟩ := h w hpw
    have _hload : MemRead.load L.param (p.offset + off) w = some (.int _z) := by
      unfold MemRead.load; rw [_hc]; rfl
    have _hint : MemRead.intAt? L.param (p.offset + off) w = some _z := by
      simp [MemRead.intAt?, _hload]
    have _hp : paramInt L (p.offset + off) w = _z := by
      simp [paramInt, Mem.intAt?, _hint]
    exact ⟨by rw [_hp]; exact _hload, by rw [_hp]; exact _hint, by rw [_hp]; exact _h0, by rw [_hp]; exact _hlt⟩

theorem outputCell_inMem_gen {St In Out : Type} {S : KernelSpec (State := St) In Out}
    {params : List Param} {binding : Binding} {L : Launch 𝕜} {M₀ : Mem 𝕜}
    (hvim : ViewsInMemory S params binding L M₀)
    {a : ℤ} {w : Width}
    (hoc : OutputCell S params binding L M₀ a w) :
    0 ≤ a ∧ a + (w.bytes : ℤ) ≤ 2 ^ 64 := by
  rcases hoc with ⟨layout, hlay, view, hv, fl, hfl, idx, target, hev, htw⟩
  exact (hvim layout hlay).2 view hv fl hfl idx a target w hev htw

theorem cta_bounds_of_le {L : Launch 𝕜} {m : Nat}
    (hcluster : L.cluster = ⟨1, 1, 1⟩)
    (hm : m ≤ L.nctaid.x * L.nctaid.y * L.nctaid.z)
    (c : Fin m) :
    (L.cta c.val).ctaid.x < L.nctaid.x ∧
    (L.cta c.val).ctaid.y < L.nctaid.y ∧
    (L.cta c.val).ctaid.z < L.nctaid.z := by
  have hcm : c.val < L.nctaid.x * L.nctaid.y * L.nctaid.z := lt_of_lt_of_le c.isLt hm
  have hxy_pos : 0 < L.nctaid.x * L.nctaid.y := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hcm
  have hxpos : 0 < L.nctaid.x := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hxy_pos
  have hypos : 0 < L.nctaid.y := Nat.pos_of_ne_zero fun h0 => by simp [h0] at hxy_pos
  have hctaid : (L.cta c.val).ctaid = L.nctaid.pos c.val := by
    unfold Launch.cta; simp [hcluster, Dim3.size]
  rw [hctaid]; dsimp only [Dim3.pos]
  refine ⟨Nat.mod_lt _ hxpos, Nat.mod_lt _ hypos, ?_⟩
  exact (Nat.div_lt_iff_lt_mul (Nat.mul_pos hxpos hypos)).mpr (by simpa [Nat.mul_comm] using hcm)

end EvalIntRules

/-! ## 5. Binary-Search-to-`Finset.sum` Counting Bridge for Official `CuBlocksToBatchKernel_spec` -/

/-- Bridges `TensorLean.Loop.binSearch` directly to `∑ b : Fin B with cu[b.succ] ≤ target, 1`,
    the exact `f_math` of official `CuBlocksToBatchKernel_spec`. -/
theorem binSearch_eq_fin_sum (B : Nat) (cu : Fin (B + 1) → Nat)
    (hmono : Monotone cu) (target : Nat) :
    TensorLean.Loop.binSearch (fun i => (cu ⟨min i B, by omega⟩ : ℤ)) (target : ℤ) 0 B =
      ∑ b : Fin B with cu b.succ ≤ target, (1 : Nat) := by
  let f : Nat → ℤ := fun i => (cu ⟨min i B, by omega⟩ : ℤ)
  have hf_mono : ∀ i j, i ≤ j → f i ≤ f j := by
    intro i j hij
    dsimp only [f]
    exact Int.ofNat_le.mpr (hmono (show (⟨min i B, by omega⟩ : Fin (B + 1)) ≤ ⟨min j B, by omega⟩ from by change min i B ≤ min j B; omega))
  have hcnt := TensorLean.Loop.binSearch_eq_count f hf_mono B (target : ℤ)
  rw [hcnt, Finset.sum_const, smul_eq_mul, mul_one]
  refine Finset.card_bij (fun (i : Nat) (hi : i ∈ (Finset.range B).filter (fun i => f (i + 1) ≤ (target : ℤ))) =>
      ⟨i, (Finset.mem_range.mp (Finset.mem_filter.mp hi).1)⟩)
    ?_ ?_ ?_
  · intro i hi
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_range] at hi ⊢
    obtain ⟨hiB, hle⟩ := hi
    dsimp only [f] at hle
    have hmin : min (i + 1) B = i + 1 := Nat.min_eq_left (by omega)
    have hle' : cu ⟨i + 1, by omega⟩ ≤ target := by
      have := Int.ofNat_le.mp hle
      simpa [hmin] using this
    exact hle'
  · intro i₁ _ i₂ _ h
    exact congrArg Fin.val h
  · intro b hb
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hb
    refine ⟨b.val, ?_, rfl⟩
    simp only [Finset.mem_filter, Finset.mem_range]
    refine ⟨b.isLt, ?_⟩
    dsimp only [f]
    have hmin : min (b.val + 1) B = b.val + 1 := Nat.min_eq_left (by omega)
    exact Int.ofNat_le.mpr (by simpa [hmin, Fin.succ] using hb)

/-! ## 6. TMA `TensorMap` Alignment & Upper-Bound Theorems -/

/-- Every PTX scalar width `w` with `w.bytes ≤ 8` (`w8, w16, w32, w64`) divides `16`. -/
theorem width_bytes_dvd_16 {w : Width} (hle : w.bytes ≤ 8) : w.bytes ∣ 16 := by
  cases w with
  | w8 => exact ⟨16, rfl⟩
  | w16 => exact ⟨8, rfl⟩
  | w32 => exact ⟨4, rfl⟩
  | w64 => exact ⟨2, rfl⟩
  | w128 => simp [Width.bytes] at hle

private theorem foldl_strides_mod_eq (eb : Nat) (h16 : eb ∣ 16) :
    ∀ (ps : List (Int × Nat)) (init : Nat),
      (∀ p ∈ ps, p.2 % 16 = 0) →
      (ps.foldl (fun a (x, s) => a + x.toNat * s) init) % eb = init % eb
  | [], init, _ => rfl
  | (x, s) :: rest, init, hall => by
    have hs16 : s % 16 = 0 := hall (x, s) (List.Mem.head _)
    have hseb : eb ∣ s := Nat.dvd_trans h16 (Nat.dvd_of_mod_eq_zero hs16)
    have hmul : (x.toNat * s) % eb = 0 := Nat.mod_eq_zero_of_dvd (Nat.dvd_mul_left_of_dvd hseb _)
    have hstep : (init + x.toNat * s) % eb = init % eb := by
      rw [Nat.add_mod, hmul, Nat.add_zero, Nat.mod_mod]
    dsimp only [List.foldl]
    rw [foldl_strides_mod_eq eb h16 rest (init + x.toNat * s)
      (fun p hp => hall p (List.Mem.tail _ hp)), hstep]

private theorem mem_zip_snd {α β : Type} : ∀ {xs : List α} {ys : List β} {p : α × β},
    p ∈ xs.zip ys → p.2 ∈ ys
  | [], _, _, h => by cases h
  | _ :: _, [], _, h => by cases h
  | _ :: xs, y :: ys, p, h => by
    simp only [List.zip_cons_cons, List.mem_cons] at h
    rcases h with rfl | htl
    · exact List.Mem.head _
    · exact List.Mem.tail _ (mem_zip_snd htl)

/-- General TMA element-alignment theorem: ANY well-formed `TensorMap` with `m.elem.bytes ≤ 8`
    and 16-byte-aligned `m.base` produces `m.elem.bytes`-aligned global addresses at EVERY
    coordinate tuple `c` (`m.gaddr? c = some a → a % m.elem.bytes = 0`). -/
theorem tma_gaddr_aligned {m : TensorMap} {c : List Int} {a : Nat}
    (hwf : m.wellFormed = true) (he8 : m.elem.bytes ≤ 8) (hbase16 : m.base % 16 = 0)
    (hg : m.gaddr? c = some a) :
    a % m.elem.bytes = 0 := by
  unfold TensorMap.gaddr? at hg
  split_ifs at hg with hcond
  injection hg with ha; subst ha
  have hdvd16 : m.elem.bytes ∣ 16 := width_bytes_dvd_16 he8
  have hbase_eb : m.base % m.elem.bytes = 0 :=
    Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hdvd16 (Nat.dvd_of_mod_eq_zero hbase16))
  have hstr16 : ∀ s ∈ m.strides, s % 16 = 0 :=
    fun s hs => ((tma_wellFormed_stride_facts hwf).2 s hs).1
  have hfold : (((c.drop 1).zip m.strides).foldl (fun a (x, s) => a + x.toNat * s) 0) % m.elem.bytes = 0 := by
    rw [foldl_strides_mod_eq m.elem.bytes hdvd16 _ 0 (fun p hp => hstr16 p.2 (mem_zip_snd hp))]
    exact Nat.zero_mod _
  rw [Nat.add_mod, hfold, Nat.add_zero, Nat.mod_mod, Nat.add_mod, hbase_eb, Nat.mul_mod_left, Nat.add_zero, Nat.zero_mod]

/-- General `TensorMap.place` alignment theorem: directly discharges TMA store alignment obligations
    from `m.wellFormed`, `m.elem.bytes ≤ 8`, and `m.base % 16 = 0` without kernel-specific lemmas. -/
theorem tma_place_aligned {m : TensorMap} {xs : List Int} {s : Addr} {idx a : Nat}
    (hwf : m.wellFormed = true) (he8 : m.elem.bytes ≤ 8) (hbase16 : m.base % 16 = 0)
    (hpl : (m.place xs s idx).1 = some a) :
    a % m.elem.bytes = 0 :=
  tma_gaddr_aligned hwf he8 hbase16 hpl

/-- Unconditional finite upper bound on `a + m.elem.bytes` for every global address `a` produced
    by `m.gaddr?` or `m.place` (zero `a < 2^64` assumption required!). -/
def tmaAddrUpperBound (m : TensorMap) : Nat :=
  m.base + m.dims.headD 0 * m.elem.bytes +
    ((m.dims.drop 1).zip m.strides).foldl (fun acc (d, s) => acc + d * s) 0 + m.elem.bytes

private theorem foldl_add_le_of_le :
    ∀ (cs : List Int) (ds ss : List Nat) (acc₁ acc₂ : Nat),
      cs.length = ds.length →
      acc₁ ≤ acc₂ →
      (cs.zip ds).all (fun p => decide (0 ≤ p.1 ∧ p.1 < (p.2 : Int))) = true →
      (cs.zip ss).foldl (fun a (x, s) => a + x.toNat * s) acc₁ ≤
        (ds.zip ss).foldl (fun a (d, s) => a + d * s) acc₂
  | [], [], _, acc₁, acc₂, _, hacc, _ => hacc
  | [], _ :: _, _, _, _, hlen, _, _ => by cases hlen
  | _ :: _, [], _, _, _, hlen, _, _ => by cases hlen
  | _ :: _, _ :: _, [], acc₁, acc₂, _, hacc, _ => hacc
  | c :: cs, d :: ds, s :: ss, acc₁, acc₂, hlen, hacc, hall => by
    simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
    have hc_le : c.toNat ≤ d := by omega
    have hstep : acc₁ + c.toNat * s ≤ acc₂ + d * s :=
      Nat.add_le_add hacc (Nat.mul_le_mul_right s hc_le)
    exact foldl_add_le_of_le cs ds ss (acc₁ + c.toNat * s) (acc₂ + d * s)
      (Nat.succ.inj hlen) hstep hall.2

/-- Every address `a` returned by `m.gaddr? c` satisfies `a + m.elem.bytes ≤ tmaAddrUpperBound m`
    unconditionally (no `a < 2^64` hypothesis needed). -/
theorem tma_gaddr_le_upperBound {m : TensorMap} {c : List Int} {a : Nat}
    (hg : m.gaddr? c = some a) :
    a + m.elem.bytes ≤ tmaAddrUpperBound m := by
  unfold TensorMap.gaddr? at hg
  split_ifs at hg with hcond
  injection hg with ha; subst ha
  rcases hcond with ⟨hlen, hall⟩
  unfold tmaAddrUpperBound
  cases hc : c with
  | nil =>
    cases hd : m.dims with
    | nil => simp [hc, hd]
    | cons _ _ => rw [hc, hd] at hlen; cases hlen
  | cons c0 cs =>
    cases hd : m.dims with
    | nil => rw [hc, hd] at hlen; cases hlen
    | cons d0 ds =>
      rw [hc, hd] at hlen hall
      simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hall
      have hc0_le : c0.toNat ≤ d0 := by omega
      have htail : (cs.zip m.strides).foldl (fun a (x, s) => a + x.toNat * s) 0 ≤
          (ds.zip m.strides).foldl (fun a (d, s) => a + d * s) 0 :=
        foldl_add_le_of_le cs ds m.strides 0 0 (Nat.succ.inj hlen) (le_refl 0) hall.2
      simp only [List.headD_cons, List.drop_succ_cons, List.drop_zero]
      have hhead : c0.toNat * m.elem.bytes ≤ d0 * m.elem.bytes :=
        Nat.mul_le_mul_right m.elem.bytes hc0_le
      exact Nat.add_le_add_right (Nat.add_le_add (Nat.add_le_add_left hhead m.base) htail) m.elem.bytes

/-- Every address `a` returned by `(m.place xs s idx).1` satisfies `a + m.elem.bytes ≤ tmaAddrUpperBound m`. -/
theorem tma_place_le_upperBound {m : TensorMap} {xs : List Int} {s : Addr} {idx a : Nat}
    (hpl : (m.place xs s idx).1 = some a) :
    a + m.elem.bytes ≤ tmaAddrUpperBound m :=
  tma_gaddr_le_upperBound hpl

/-- Finite upper bound across a list of tensor-map parameter offsets in launch `L`. -/
def tmaListUpperBound {𝕜 : Type} (L : Launch 𝕜) (ps : List Nat) : Nat :=
  ps.foldl (fun acc p => max acc (match L.tmaps p with | some m => tmaAddrUpperBound m | none => 0)) 0

private theorem foldl_max_ge_init {α : Type} (f : α → Nat) :
    ∀ (xs : List α) (init : Nat), init ≤ xs.foldl (fun acc x => max acc (f x)) init
  | [], init => le_refl init
  | x :: xs, init => Nat.le_trans (Nat.le_max_left init (f x)) (foldl_max_ge_init f xs _)

private theorem foldl_max_ge_mem {α : Type} (f : α → Nat) :
    ∀ {xs : List α} {x : α} (init : Nat), x ∈ xs → f x ≤ xs.foldl (fun acc y => max acc (f y)) init
  | [], _, _, h => by cases h
  | y :: ys, x, init, h => by
    simp only [List.mem_cons] at h
    rcases h with rfl | htl
    · exact Nat.le_trans (Nat.le_max_right init (f x)) (foldl_max_ge_init f ys _)
    · exact foldl_max_ge_mem f (max init (f y)) htl

/-- Every global address written by any TMA store offset `p ∈ ps` in launch `L` is bounded by
    `tmaListUpperBound L ps` — unconditionally proving the `far_witness` for `sgrid_footprint_of_fpExecB64`! -/
theorem tmaListUpperBound_ge {𝕜 : Type} {L : Launch 𝕜} {ps : List Nat} {p : Nat} {m : TensorMap}
    {xs : List Int} {s : Addr} {idx a : Nat}
    (hp : p ∈ ps) (hm : L.tmaps p = some m) (hpl : (m.place xs s idx).1 = some a) :
    a + m.elem.bytes ≤ tmaListUpperBound L ps := by
  have h1 := tma_place_le_upperBound hpl
  have h2 := foldl_max_ge_mem (fun q => match L.tmaps q with | some m => tmaAddrUpperBound m | none => 0) 0 hp
  rw [hm] at h2
  exact Nat.le_trans h1 h2

end TensorLean.Spec.ConcreteHelpers
