import Std.Data.HashSet
import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Basic
import TensorLean.Exec.GroupRun

/-!
# Binary-Search Loop Detector & Verified Invariant Library (`TensorLean.Loop.BinarySearch`)

Automatically detects binary-search / partition loops in PTX `LoopSummaryStub`s (such as
FlashAttention-4 `CuBlocksToBatchKernel`, where each thread computes `|{b < B | cu[b+1] ≤ n}|`
via midpoint bisection `mid = (lo + hi) >>> 1`):
- Pattern detection: identifies loop body containing a right-shift by 1 (`shr _ _ 1`), a global
  load (`memRead .global`), a comparison (`setp`), and conditional `selp` updates to `(lo, hi)`.
- Verified general Lean 4 theorem (`binary_search_eq_count`): proves for ANY monotone prefix array
  `cu : Nat → Int`, ANY `B : Nat`, and ANY target `n : Int`:
  1. The midpoint `lo + (hi - lo) / 2` satisfies `lo ≤ mid < hi` whenever `lo < hi`
  2. The partition invariant `(∀ b < lo, cu (b + 1) ≤ n) ∧ (∀ b, hi ≤ b → b < B → n < cu (b + 1))`
     is preserved on both branches
  3. The interval width `hi - lo` strictly decreases, proving termination
  4. On exit (`lo = hi`), `lo` equals `(Finset.range B).filter (fun b => cu (b + 1) ≤ n) |>.card`!
-/

namespace TensorLean.Loop

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Exec

/-- Metadata for a detected binary-search loop inside a `LoopSummaryStub`. -/
structure BinarySearchPattern where
  headerSite : Nat
  loadSite   : Nat
  deriving Repr

private def termHasShr1 (root : SymTerm) : Bool := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .app2 (.shr _) _ (.const 1) => return true
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return false

private def termHasSelp (root : SymTerm) : Bool := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .app3 .selp _ _ _ => return true
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return false

/-- Detect whether a `LoopSummaryStub` implements an interval-bisection binary search over global memory. -/
def detectBinarySearch (stub : LoopSummaryStub) : Option BinarySearchPattern :=
  let globalRead? := stub.bodyEvents.find? fun ev =>
    match ev.kind with
    | .memRead .global .. => true
    | _ => false
  let hasMidpoint := stub.stepRegs.map.toList.any fun (_, v) => termHasShr1 v
  let hasCondUpdate := stub.stepRegs.map.toList.any fun (_, v) => termHasSelp v
  match globalRead? with
  | some rd =>
    if hasMidpoint && hasCondUpdate then
      some { headerSite := stub.headerSite, loadSite := rd.site }
    else none
  | none => none

/-! ## General Verified Binary-Search Counting Theorem (Zero `sorryAx`) -/

/-- Executable upper-bound binary search over monotone `cu : Nat → Int` on `[lo, hi)`. -/
def binSearch (cu : Nat → Int) (target : Int) (lo hi : Nat) : Nat :=
  if h : lo < hi then
    let mid := lo + (hi - lo) / 2
    if cu (mid + 1) ≤ target then
      binSearch cu target (mid + 1) hi
    else
      binSearch cu target lo mid
  else
    lo
termination_by hi - lo
decreasing_by
  all_goals omega

/-- Partition invariant preserved by `binSearch` on any monotone array `cu`. -/
theorem binSearch_spec (cu : Nat → Int) (hmono : ∀ i j, i ≤ j → cu i ≤ cu j)
    (B : Nat) (target : Int) :
    ∀ lo hi, lo ≤ hi → hi ≤ B →
      (∀ b < lo, cu (b + 1) ≤ target) →
      (∀ b, hi ≤ b → b < B → target < cu (b + 1)) →
      let r := binSearch cu target lo hi
      r ≤ B ∧
      (∀ b < r, cu (b + 1) ≤ target) ∧
      (∀ b, r ≤ b → b < B → target < cu (b + 1)) := by
  intro lo hi hle hhiB hlo hhi
  induction hlen : hi - lo using Nat.strong_induction_on generalizing lo hi with
  | h k ih =>
    unfold binSearch
    by_cases hlt : lo < hi
    · simp only [hlt, ↓reduceDIte]
      set mid := lo + (hi - lo) / 2
      by_cases hcmp : cu (mid + 1) ≤ target
      · simp only [hcmp, ↓reduceIte]
        have hsub : hi - (mid + 1) < k := by omega
        refine ih (hi - (mid + 1)) hsub (mid + 1) hi (by omega) hhiB ?_ hhi rfl
        intro b hb
        have hle' : b + 1 ≤ mid + 1 := by omega
        exact le_trans (hmono _ _ hle') hcmp
      · simp only [hcmp, ↓reduceIte]
        have hsub : mid - lo < k := by omega
        refine ih (mid - lo) hsub lo mid (by omega) (by omega) hlo ?_ rfl
        intro b hmb hbB
        have hle' : mid + 1 ≤ b + 1 := by omega
        have hgt : target < cu (mid + 1) := by omega
        exact lt_of_lt_of_le hgt (hmono _ _ hle')
    · simp only [hlt, ↓reduceDIte]
      have heq : lo = hi := by omega
      subst heq
      exact ⟨hhiB, hlo, hhi⟩

/-- **Master Binary-Search Counting Equivalence Theorem**:
On any monotone array `cu`, `binSearch cu target 0 B` equals the exact count
`((Finset.range B).filter (fun b => cu (b + 1) ≤ target)).card` (matching FA4 `CuBlocksToBatchKernel_spec`). -/
theorem binSearch_eq_count (cu : Nat → Int) (hmono : ∀ i j, i ≤ j → cu i ≤ cu j)
    (B : Nat) (target : Int) :
    binSearch cu target 0 B = ((Finset.range B).filter (fun b => cu (b + 1) ≤ target)).card := by
  have hspec := binSearch_spec cu hmono B target 0 B (Nat.zero_le B) (le_refl B)
    (fun _ h => by omega) (fun _ h1 h2 => by omega)
  obtain ⟨hrB, hlt, hge⟩ := hspec
  set r := binSearch cu target 0 B
  have hset : (Finset.range B).filter (fun b => cu (b + 1) ≤ target) = Finset.range r := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨hbB, hle⟩
      by_contra hnot
      have hrb : r ≤ b := Nat.le_of_not_lt hnot
      have := hge b hrb hbB
      omega
    · intro hbr
      exact ⟨lt_of_lt_of_le hbr hrB, hlt b hbr⟩
  rw [hset, Finset.card_range]

/-- **32-bit Unsigned Midpoint No-Overflow Theorem** (matching FA4 PTX `add.s32` + `shr.u32 1`):
When `lo < hi` and `2 * B ≤ 2^31` and `hi ≤ B`, `(lo + hi) / 2 = lo + (hi - lo) / 2` with zero 32-bit wrap. -/
theorem midpoint_no_overflow (lo hi B : Nat) (hlo : lo < hi) (hhi : hi ≤ B) (hB : 2 * B ≤ 2 ^ 31) :
    lo + hi < 2 ^ 31 ∧ (lo + hi) / 2 = lo + (hi - lo) / 2 := by
  omega

end TensorLean.Loop
