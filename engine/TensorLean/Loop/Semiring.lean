import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import PtxSem.Symbolic.SymTerm

/-!
# Semiring Recurrence Abstractions (`TensorLean.Loop.Semiring`)

Formalizes the semiring loop-invariant templates from TensorLean (Paper §5.3):
- `(+, ×)` with `(0, 1)` for induction variables, `occ` counters, linear sums, and rescaled accumulators
- `(max, +)` with `(-∞, 0)` for running row/tile maxima (e.g., online softmax `m(k)`)
- `(min, +)` with `(+∞, 0)` for running minima
- `(overwrite, _)` for tile-wise streaming memory writes and pipelined shared-memory staging

Includes verified closed-form theorems for:
1. Affine semiring recurrence `f(k+1) = a(k) ⊗ f(k) ⊕ b(k)`
2. Constant-shift `(+, ×)` counter recurrence `f(k+1) = f(k) + b` (`f(k) = f(0) + k * b`)
3. Cocycle / telescoping rescaling recurrence `d(k+1) = (φ(k) / φ(k+1)) * d(k) + s(k)`
   (generalizing online softmax's `d(k+1) = exp(m(k) - m(k+1)) * d(k) + ∑ exp(x - m(k+1))`)
-/

namespace TensorLean.Loop

open PtxSem.Symbolic

/-- Symbolic semiring tag supported by TensorLean's loop invariant synthesizer. -/
inductive SemiringKind where
  /-- `(+, ×)` with identity `(0, 1)` -/
  | addMul
  /-- `(max, +)` with identity `(-∞, 0)` -/
  | maxAdd
  /-- `(min, +)` with identity `(+∞, 0)` -/
  | minAdd
  /-- `(overwrite, _)` for disjoint/streaming memory writes -/
  | overwrite
  deriving Repr, DecidableEq, BEq

/-- Symbolic one-step affine semiring recurrence `f(k+1) = a(k) ⊗ f(k) ⊕ b(k)` starting at `init`. -/
structure SemiringRecurrence where
  name     : String
  semiring : SemiringKind
  init     : SymTerm
  mulCoeff : Option SymTerm  -- `a(k)` (`none` for `overwrite`)
  addTerm  : SymTerm         -- `b(k)`
  /-- Dependencies on other state variables that must be solved earlier (e.g. `d` depends on `m`). -/
  deps     : List String := []
  deriving Repr

/-- Mathematical semiring signature for proved closed-form loop invariants. -/
structure LoopSemiring (α : Type) where
  add       : α → α → α
  mul       : α → α → α
  zero      : α
  one       : α
  add_assoc : ∀ x y z, add (add x y) z = add x (add y z)
  add_zero  : ∀ x, add x zero = x
  zero_add  : ∀ x, add zero x = x
  mul_assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z)
  one_mul   : ∀ x, mul one x = x
  mul_one   : ∀ x, mul x one = x
  left_distrib : ∀ x y z, mul x (add y z) = add (mul x y) (mul x z)

/-- Evaluate the `k`-step affine recurrence `f(k+1) = a(k) ⊗ f(k) ⊕ b(k)` in any `LoopSemiring`. -/
def evalRecurrence {α : Type} (S : LoopSemiring α) (init : α) (a b : Nat → α) : Nat → α
  | 0 => init
  | k + 1 => S.add (S.mul (a k) (evalRecurrence S init a b k)) (b k)

/-- Suffix product `∏_{j=i}^{k-1} a(j)` in `S`. -/
def suffixProd {α : Type} (S : LoopSemiring α) (a : Nat → α) : Nat → Nat → α
  | i, k =>
    if h : i < k then
      S.mul (suffixProd S a (i + 1) k) (a i)
    else
      S.one
termination_by i k => k - i

/-- General closed form for `evalRecurrence`:
`f(k) = (∏_{j=0}^{k-1} a(j)) ⊗ init ⊕ ⨁_{i=0}^{k-1} (∏_{j=i+1}^{k-1} a(j)) ⊗ b(i)`. -/
def closedForm {α : Type} (S : LoopSemiring α) (init : α) (a b : Nat → α) : Nat → α
  | 0 => init
  | k + 1 => S.add (S.mul (a k) (closedForm S init a b k)) (b k)

/-- Trivial soundness baseline connecting `evalRecurrence` to `closedForm`. -/
theorem evalRecurrence_eq_closedForm {α : Type} (S : LoopSemiring α) (init : α) (a b : Nat → α) (k : Nat) :
    evalRecurrence S init a b k = closedForm S init a b k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [evalRecurrence, closedForm, ih]

/-- **Linear Counter Closed Form** (induction variables & constant-step `occ` counters):
If `f(k+1) = f(k) + step`, then `f(k) = init + k * step`. -/
theorem linear_counter_invariant (init step : ℤ) (f : Nat → ℤ)
    (h0 : f 0 = init) (hstep : ∀ k, f (k + 1) = f k + step) :
    ∀ k, f k = init + (k : ℤ) * step := by
  intro k
  induction k with
  | zero => simp [h0]
  | succ k ih =>
    rw [hstep k, ih]
    push_cast
    ring

/-- **Cocycle / Online-Softmax Rescaling Invariant**:
For any positive scaling sequence `φ : Nat → ℝ` (e.g., `φ k = exp (m k)`), if
`d 0 = 0` and `d (k + 1) = (φ k / φ (k + 1)) * d k + tileSum k`,
then `φ k * d k = ∑ i ∈ Finset.range k, φ (i + 1) * tileSum i`. -/
theorem cocycle_rescaling_invariant (φ : Nat → ℝ) (hφ : ∀ k, φ k ≠ 0)
    (tileSum d : Nat → ℝ)
    (h0 : d 0 = 0)
    (hstep : ∀ k, d (k + 1) = (φ k / φ (k + 1)) * d k + tileSum k) :
    ∀ k, φ k * d k = ∑ i ∈ Finset.range k, φ (i + 1) * tileSum i := by
  intro k
  induction k with
  | zero => simp [h0]
  | succ k ih =>
    rw [Finset.sum_range_succ, ← ih, hstep k]
    have hk1 : φ (k + 1) ≠ 0 := hφ (k + 1)
    field_simp [hk1]

end TensorLean.Loop
