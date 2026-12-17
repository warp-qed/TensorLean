import Spec.TensorOps.Reduction
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Exact-real row epilogue, with masked entries represented by ⊥.
The shift may be any real number, including for the fully masked row. -/
namespace TensorLean.Spec.AttentionRow
open _root_.Spec
noncomputable section
variable {n : ℕ} (row : Tensor (WithBot ℝ) [n]) (m : ℝ)

def weight (j : Fin n) : ℝ :=
  if row[j] = ⊥ then 0 else Real.exp (WithBot.unbotD 0 row[j] - m)

def denom : ℝ := ∑ j, weight row m j

private theorem denom_eq :
    denom row m = (∑ j ∈ Finset.univ.filter (fun j => row[j] ≠ ⊥),
      Real.exp (WithBot.unbotD 0 row[j])) / Real.exp m := by
  rw [Finset.sum_div, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro j _
  simp only [weight, Real.exp_sub, ite_not]

/-- The zero-denominator path returns -∞, including a row of length zero. -/
theorem lse_eq :
    (if denom row m = 0 then (⊥ : WithBot ℝ) else ↑(m + Real.log (denom row m))) =
      Tensor.logsumexp row := by
  let keep := Finset.univ.filter fun j => row[j] ≠ ⊥
  let total := ∑ j ∈ keep, Real.exp (WithBot.unbotD 0 row[j])
  change _ = if keep.Nonempty then (↑(Real.log total) : WithBot ℝ) else ⊥
  rw [denom_eq]
  by_cases h : keep.Nonempty
  · have ht : 0 < total := Finset.sum_pos (fun _ _ => Real.exp_pos _) h
    rw [ite_eq_right (div_ne_zero ht.ne' (Real.exp_pos m).ne'), ite_eq_left h,
      Real.log_div ht.ne' (Real.exp_pos m).ne', Real.log_exp, add_sub_cancel]
  · have ht : total = 0 := by simp [total, Finset.not_nonempty_iff_eq_empty.mp h]
    rw [ite_eq_right h, ite_eq_left (show total / Real.exp m = 0 by rw [ht, zero_div])]

private theorem weight_eq (j : Fin n) :
    weight row m j = weight row 0 j / Real.exp m := by
  simp [weight, Real.exp_sub, ite_div]

/-- The real weighted value uses the same denominator as LSE. -/
theorem output_eq (v : Fin n → ℝ) :
    (∑ j, weight row m j * v j) / denom row m =
      ∑ j : Fin n, (Tensor.softmax row : Tensor ℝ [n])[j] * v j := by
  have hd : denom row m = denom row 0 / Real.exp m := by
    simp only [denom, Finset.sum_div, weight_eq row m]
  rw [hd, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro j _
  change _ = ((if row[j] = ⊥ then 0 else Real.exp (WithBot.unbotD 0 row[j])) /
    (∑ i, if row[i] = ⊥ then 0 else Real.exp (WithBot.unbotD 0 row[i]))) * v j
  rw [weight_eq row m, mul_div_right_comm, div_div_div_cancel_right₀ (Real.exp_pos m).ne']
  simp only [denom, weight, sub_zero, div_mul_eq_mul_div]

/-- Real counterpart of the SM90 epilogue. The scale applied to the
    maximum has already been converted to base two. The reciprocal input
    is one for an empty row, and lg2 and ln2 are exact here. -/
theorem epilogue_eq (v : Fin n → ℝ) (scaleLog2 top : ℝ)
    (hm : m = scaleLog2 * top * Real.log 2) :
    let d := denom row m
    let num := ∑ j, weight row m j * v j
    (if d ≠ 0 then (↑((scaleLog2 * top + Real.log d / Real.log 2) * Real.log 2) : WithBot ℝ)
              else ⊥) = Tensor.logsumexp row ∧
    (if d ≠ 0 then d else 1)⁻¹ * num =
      ∑ j : Fin n, (Tensor.softmax row : Tensor ℝ [n])[j] * v j := by
  dsimp only
  rw [← lse_eq row m, ← output_eq row m v]
  by_cases hd : denom row m = 0
  · have hzero : ∀ j, weight row m j = 0 := by
      intro j
      have hnonneg (i : Fin n) : 0 ≤ weight row m i := by
        unfold weight
        split
        · exact le_rfl
        · exact (Real.exp_pos _).le
      exact le_antisymm ((Finset.single_le_sum (s := Finset.univ)
        (f := weight row m) (fun i _ => hnonneg i) (Finset.mem_univ j)).trans_eq hd) (hnonneg j)
    simp [hd, hzero]
  · have hl : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
    rw [ite_eq_left hd, ite_eq_right hd, ite_eq_left hd, add_mul, div_mul_cancel₀ _ hl,
      ← hm, div_eq_inv_mul]
    exact ⟨rfl, rfl⟩

end
end TensorLean.Spec.AttentionRow
