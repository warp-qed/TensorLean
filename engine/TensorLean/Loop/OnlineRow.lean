import TensorLean.Spec.AttentionRow

/-! A row projection of a pipelined reduction. The two orders are extracted
from the scalar sum and the register operand of P×V independently. The pivot
is arbitrary. This model assumes exact arithmetic and the logical score and V
elements at the MMA inputs. It makes no scheduling or memory assumptions into
theorems about grid executions. -/
namespace TensorLean.Loop.OnlineRow
open _root_.Spec TensorLean.Spec.AttentionRow
noncomputable section

structure Plan where
  pairs : Nat
  firstDenOrder : List Nat
  denOrder : List Nat
  pvOrder : List Nat
  deriving Repr, BEq

def Plan.Valid (p : Plan) : Prop :=
  0 < p.pairs ∧ p.firstDenOrder.Perm (List.range (2*p.pairs)) ∧
  p.denOrder.Perm (List.range (2*p.pairs)) ∧
  p.pvOrder = List.range (2*p.pairs)

instance (p : Plan) : Decidable p.Valid := by unfold Plan.Valid; infer_instance

-- Each thread contributes two adjacent columns per eight-column group.
def slot (pairs j : Nat) := 2 * (j / 8 % pairs) + j % 2

variable {n : ℕ} (p : Plan) (row : Tensor (WithBot ℝ) [n]) (v : Fin n → ℝ)

def blockSum (pairs : Nat) (order : List Nat) (tile : Nat) (x : Fin n → ℝ) : ℝ :=
  (order.map fun s => ∑ i : Fin n,
    if i.val / (8*pairs) = tile ∧ slot pairs i.val = s then x i else 0).sum

private theorem blockSum_eq (h : 0 < p.pairs) (order : List Nat)
    (ho : order.Perm (List.range (2*p.pairs))) (tile : Nat) (x : Fin n → ℝ) :
    blockSum p.pairs order tile x =
      ∑ i : Fin n, if i.val / (8*p.pairs) = tile then x i else 0 := by
  unfold blockSum
  rw [(ho.map _).sum_eq]
  rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range, Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  have hs : slot p.pairs i.val < 2*p.pairs := by
    unfold slot
    have := Nat.mod_lt (i.val / 8) h
    omega
  by_cases he : i.val / (8*p.pairs) = tile <;> simp [he, hs]

structure State where
  pivot : ℝ
  den : ℝ
  acc : ℝ
  pending : ℝ

def start : State := ⟨0, 0, 0, 0⟩

/-- P×V uses the previous tile. Its last contribution is consumed by the drain. -/
def step (order : List Nat) (k : Nat) (m : ℝ) (s : State) : State :=
  let r := Real.exp (s.pivot - m)
  ⟨m, s.den * r + blockSum p.pairs order k (weight row m),
    (s.acc + s.pending) * r,
    blockSum p.pairs p.pvOrder k (fun j => weight row m j * v j)⟩

-- SM90 visits the highest tile first. A partial final tile needs no padding.
def run (m : Nat → ℝ) (lo : Nat) : Nat → State
  | 0 => start
  | t + 1 => step p row v (if t = 0 then p.firstDenOrder else p.denOrder) lo (m lo) (run m (lo+1) t)

abbrev covered (pairs lo count : Nat) (j : Fin n) : Prop :=
  lo ≤ j.val / (8*pairs) ∧ j.val / (8*pairs) < lo + count
private theorem rescale (a b : ℝ) (j : Fin n) :
    weight row a j * Real.exp (a - b) = weight row b j := by
  unfold weight
  split
  · exact zero_mul _
  · rw [← Real.exp_add, sub_add_sub_cancel]

private theorem extend (h : 0 < p.pairs) (order : List Nat)
    (ho : order.Perm (List.range (2*p.pairs))) (lo count : Nat) (a b : ℝ) :
    (∑ j : Fin n, if covered p.pairs (lo+1) count j then weight row a j * v j else 0)
      * Real.exp (a-b) +
      blockSum p.pairs order lo (fun j => weight row b j * v j) =
    ∑ j : Fin n, if covered p.pairs lo (count+1) j then weight row b j * v j else 0 := by
  rw [blockSum_eq p h order ho, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro j _
  unfold covered
  rw [ite_mul, zero_mul, mul_right_comm, rescale]
  split_ifs <;> first | omega | simp only [zero_add, add_zero]

theorem invariant (hp : p.Valid) (m : Nat → ℝ) (lo count : Nat) :
    let s := run p row v m lo count
    s.den = (∑ j : Fin n, if covered p.pairs lo count j then weight row s.pivot j else 0) ∧
    s.acc + s.pending =
      ∑ j : Fin n, if covered p.pairs lo count j then weight row s.pivot j * v j else 0 := by
  induction count generalizing lo with
  | zero =>
    have hempty (j : Fin n) : ¬covered p.pairs lo 0 j := by unfold covered; omega
    simp [run, start, hempty]
  | succ t ih =>
    have h := ih (lo+1)
    dsimp only at h
    simp only [run, step, h.1, h.2]
    have ho : (if t = 0 then p.firstDenOrder else p.denOrder).Perm
        (List.range (2*p.pairs)) := by split <;> first | exact hp.2.1 | exact hp.2.2.1
    constructor
    · simpa only [mul_one] using extend p row (fun _ => 1) hp.1 _ ho lo t
        (run p row v m (lo+1) t).pivot (m lo)
    · exact extend p row v hp.1 p.pvOrder (by rw [hp.2.2.2]) lo t _ _

def finish (s : State) : WithBot ℝ × ℝ :=
  (if s.den ≠ 0 then ↑((s.pivot / Real.log 2 + Real.log s.den / Real.log 2) * Real.log 2)
   else ⊥, (if s.den ≠ 0 then s.den else 1)⁻¹ * (s.acc + s.pending))

def Correct (q : Plan) : Prop :=
  ∀ {n : ℕ} (x : Tensor (WithBot ℝ) [n]) (val : Fin n → ℝ) (m : Nat → ℝ)
    (count : Nat), n ≤ count * (8*q.pairs) →
    finish (run q x val m 0 count) =
      (Tensor.logsumexp x, ∑ j : Fin n, (Tensor.softmax x : Tensor ℝ [n])[j] * val j)

theorem correct_of_valid (hp : p.Valid) : Correct p := by
  intro n x val m count hcount
  let s := run p x val m 0 count
  have hwidth : 0 < 8*p.pairs := Nat.mul_pos (by decide) hp.1
  have hall (j : Fin n) : covered p.pairs 0 count j :=
    ⟨Nat.zero_le _, by rw [zero_add]; exact (Nat.div_lt_iff_lt_mul hwidth).mpr (lt_of_lt_of_le j.isLt hcount)⟩
  have h := invariant p x val hp m 0 count
  have clean (f : Fin n → ℝ) :
      (∑ j : Fin n, if covered p.pairs 0 count j then f j else 0) = ∑ j, f j :=
    Finset.sum_congr rfl (fun j _ => ite_eq_left (hall j))
  dsimp only at h
  rw [clean, clean] at h
  have hl : Real.log 2 ≠ 0 := (Real.log_pos (by norm_num : (1 : ℝ) < 2)).ne'
  have he := epilogue_eq x s.pivot val (s.pivot / Real.log 2) 1
    (by rw [mul_one, div_mul_cancel₀ _ hl])
  simp only [mul_one, denom] at he
  unfold finish
  rw [h.1, h.2]
  exact Prod.ext he.1 he.2

end
end TensorLean.Loop.OnlineRow
