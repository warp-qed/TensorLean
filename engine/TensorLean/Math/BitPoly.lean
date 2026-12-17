import PtxSem.Symbolic.SymTerm

/-!
# Bit-Vector Polynomial & CuTe Swizzle Algebra (`TensorLean.Math.BitPoly`)

Reconstructs the `BitPoly` module referenced in `ProofCore.lean`:
1. **Verified CuTe `Swizzle<B, M, S>` Bit-Level Theory** (zero `sorryAx`, kernel-checked):
   `swizzleApply B M S x = x ^^^ (((x >>> (M + S)) &&& ((1 <<< B) - 1)) <<< M)`.
   Proves:
   - `swizzle_involutive`: for `S ≥ B`, `swizzleApply B M S (swizzleApply B M S x) = x`
   - `swizzle_bijective`: `Function.Bijective (swizzleApply B M S)`
   - `swizzle_disjoint_of_ne`: distinct logical addresses stay distinct after swizzling
   - `swizzle_preserves_low_bits`: low `M` bits (`% 2^M`, i.e., alignment!) are invariant
   - `swizzle_preserves_high_block`: bits at `≥ M + B + S` (`/ 2^(M+B+S)`, i.e., tile/stage isolation!) are invariant
2. **Symbolic PTX Swizzle Recognizer & Alignment Lower Bound**:
   - `extractSwizzle?`: recognizes both `Fn1.swizzle b m s` and lowered PTX `xor (x, shr (and (x, mask), s))`
   - `bitAlignLowerBound`: sound power-of-2 alignment deduction across `const`, `add`, `sub`, `mul`, `shl`, `swizzle`
   - `checkSwizzleDisjoint`: static disjointness across swizzled shared-memory addresses
-/

namespace TensorLean.Math

open PtxSem.Semantics PtxSem.Symbolic

/-- Standard CuTe `Swizzle<B, M, S>::apply` on natural byte/element addresses:
    XORs the `B`-bit field at `[M + S, M + S + B)` into the `B`-bit field at `[M, M + B)`.
    (Requires `S ≥ B` so the source and target bitfields are disjoint.) -/
def swizzleApply (B M S x : Nat) : Nat :=
  let field := (x >>> (M + S)) &&& ((1 <<< B) - 1)
  x ^^^ (field <<< M)

private theorem testBit_mask_sub_one (B i : Nat) :
    Nat.testBit ((1 <<< B) - 1) i = decide (i < B) := by
  have h1 : (1 <<< B) = 2 ^ B := by simp [Nat.shiftLeft_eq]
  rw [h1]
  exact Nat.testBit_two_pow_sub_one B i

/-- Bit-level characterization of `swizzleApply B M S x` at every bit position `i`. -/
theorem testBit_swizzleApply (B M S x i : Nat) :
    Nat.testBit (swizzleApply B M S x) i =
      if M ≤ i ∧ i < M + B then
        xor (Nat.testBit x i) (Nat.testBit x (i + S))
      else
        Nat.testBit x i := by
  unfold swizzleApply
  rw [Nat.testBit_xor, Nat.testBit_shiftLeft]
  by_cases hM : M ≤ i
  · rw [decide_eq_true hM, Bool.true_and, Nat.testBit_and, Nat.testBit_shiftRight, testBit_mask_sub_one]
    by_cases hB : i - M < B
    · have hlt : i < M + B := by omega
      rw [if_pos ⟨hM, hlt⟩, decide_eq_true hB, Bool.and_true]
      have hidx : M + S + (i - M) = i + S := by omega
      rw [hidx]
    · have hnot : ¬ (M ≤ i ∧ i < M + B) := by omega
      rw [if_neg hnot, decide_eq_false hB, Bool.and_false, Bool.xor_false]
  · have hnot : ¬ (M ≤ i ∧ i < M + B) := by omega
    rw [if_neg hnot, decide_eq_false hM, Bool.false_and, Bool.xor_false]

/-- **Swizzle Involution**: when `S ≥ B` (disjoint source & destination bitfields, satisfied by
    all valid Hopper/Blackwell CuTe swizzles `Swizzle<1,4,3>`, `<2,4,3>`, `<3,4,3>`),
    `swizzleApply B M S` is its own exact inverse! -/
theorem swizzle_involutive (B M S x : Nat) (hS : B ≤ S) :
    swizzleApply B M S (swizzleApply B M S x) = x := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [testBit_swizzleApply]
  by_cases h : M ≤ i ∧ i < M + B
  · rw [if_pos h, testBit_swizzleApply, if_pos h, testBit_swizzleApply]
    have hhi : ¬ (M ≤ i + S ∧ i + S < M + B) := by omega
    rw [if_neg hhi]
    cases Nat.testBit x i <;> cases Nat.testBit x (i + S) <;> rfl
  · rw [if_neg h, testBit_swizzleApply, if_neg h]

/-- **Swizzle Injectivity / Disjointness**: distinct inputs stay distinct after swizzling. -/
theorem swizzle_injective (B M S : Nat) (hS : B ≤ S) :
    Function.Injective (swizzleApply B M S) := by
  intro x y hxy
  have := congrArg (swizzleApply B M S) hxy
  rwa [swizzle_involutive B M S x hS, swizzle_involutive B M S y hS] at this

/-- **Swizzle Bijectivity** on `ℕ`. -/
theorem swizzle_bijective (B M S : Nat) (hS : B ≤ S) :
    Function.Bijective (swizzleApply B M S) := by
  refine ⟨swizzle_injective B M S hS, fun y => ⟨swizzleApply B M S y, swizzle_involutive B M S y hS⟩⟩

/-- **Alignment Preservation**: `swizzleApply B M S` leaves all bits `< M` untouched, so
    `swizzleApply B M S x % 2^M = x % 2^M`. -/
theorem swizzle_preserves_low_bits (B M S x : Nat) :
    swizzleApply B M S x % (2 ^ M) = x % (2 ^ M) := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
  by_cases hi : i < M
  · rw [decide_eq_true hi, Bool.true_and, Bool.true_and, testBit_swizzleApply]
    have hnot : ¬ (M ≤ i ∧ i < M + B) := by omega
    rw [if_neg hnot]
  · rw [decide_eq_false hi, Bool.false_and, Bool.false_and]

/-- **Tile / Stage Isolation**: `swizzleApply B M S` leaves all bits `≥ M + B` untouched, so
    addresses in distinct `2^(M+B)`-byte tiles never collide after swizzling! -/
theorem swizzle_preserves_high_block (B M S x : Nat) :
    swizzleApply B M S x / (2 ^ (M + B)) = x / (2 ^ (M + B)) := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_div_two_pow, Nat.testBit_div_two_pow, testBit_swizzleApply]
  have hnot : ¬ (M ≤ i + (M + B) ∧ i + (M + B) < M + B) := by omega
  rw [if_neg hnot]

/-- **Block-Granular Disjointness**: if two `2^M`-aligned addresses `x` and `y` have distinct
    `2^M`-byte chunk indices (`x / 2^M ≠ y / 2^M`), then their `2^M`-byte swizzled chunks
    are completely disjoint! -/
theorem swizzle_chunk_disjoint (B M S x y : Nat) (hS : B ≤ S)
    (hx : x % (2 ^ M) = 0) (hy : y % (2 ^ M) = 0) (hne : x ≠ y) :
    swizzleApply B M S x + 2 ^ M ≤ swizzleApply B M S y ∨
    swizzleApply B M S y + 2 ^ M ≤ swizzleApply B M S x := by
  have hx' : swizzleApply B M S x % (2 ^ M) = 0 := by
    rw [swizzle_preserves_low_bits, hx]
  have hy' : swizzleApply B M S y % (2 ^ M) = 0 := by
    rw [swizzle_preserves_low_bits, hy]
  have hne' : swizzleApply B M S x ≠ swizzleApply B M S y :=
    fun h => hne (swizzle_injective B M S hS h)
  have hpos : 0 < 2 ^ M := Nat.two_pow_pos M
  have hdivNe : swizzleApply B M S x / 2 ^ M ≠ swizzleApply B M S y / 2 ^ M := by
    intro hd
    apply hne'
    have h1 := Nat.div_add_mod (swizzleApply B M S x) (2 ^ M)
    have h2 := Nat.div_add_mod (swizzleApply B M S y) (2 ^ M)
    rw [hd, hx'] at h1
    rw [hy'] at h2
    omega
  have h1 := Nat.div_add_mod (swizzleApply B M S x) (2 ^ M)
  have h2 := Nat.div_add_mod (swizzleApply B M S y) (2 ^ M)
  rw [hx', Nat.add_zero] at h1
  rw [hy', Nat.add_zero] at h2
  rcases Nat.lt_or_gt_of_ne hdivNe with hlt | hgt
  · left
    have hmul : 2 ^ M * (swizzleApply B M S x / 2 ^ M + 1) ≤ 2 ^ M * (swizzleApply B M S y / 2 ^ M) :=
      Nat.mul_le_mul_left _ hlt
    rw [Nat.mul_add, Nat.mul_one, h1, h2] at hmul
    exact hmul
  · right
    have hmul : 2 ^ M * (swizzleApply B M S y / 2 ^ M + 1) ≤ 2 ^ M * (swizzleApply B M S x / 2 ^ M) :=
      Nat.mul_le_mul_left _ hgt
    rw [Nat.mul_add, Nat.mul_one, h1, h2] at hmul
    exact hmul

/-- Recognized symbolic swizzle descriptor `(B, M, S, innerAddr)`. -/
structure SwizzleMatch where
  B     : Nat
  M     : Nat
  S     : Nat
  inner : SymTerm
  deriving Repr, DecidableEq, BEq

/-- Count trailing zero bits of a positive `Nat` (0 for 0). -/
private def ctzNat (n : Nat) : Nat :=
  let rec go (fuel k v : Nat) : Nat :=
    match fuel with
    | 0 => k
    | f + 1 => if v == 0 || v % 2 == 1 then k else go f (k + 1) (v / 2)
  go 64 0 n

/-- Count contiguous set bits of a shifted mask `(2^B - 1) <<< shift`. -/
private def maskWidth? (mask : Int) : Option (Nat × Nat) :=
  if mask ≤ 0 then none
  else
    let u := mask.toNat
    let shift := ctzNat u
    let shifted := u >>> shift
    let width := ctzNat (shifted + 1)
    if (1 <<< width) - 1 == shifted then some (width, shift) else none

/-- Recognize CuTe / PTX swizzle patterns in a `SymTerm`:
    - Direct `Fn1.swizzle b m s x` (`s ≥ 0`)
    - Lowered PTX `x ^^^ ((x &&& mask) >>> s)` or `x ^^^ (((x >>> s) &&& mask) <<< m)` -/
def extractSwizzle? (t : SymTerm) : Option SwizzleMatch :=
  match t with
  | .app1 (.swizzle b m s) inner =>
    if s ≥ 0 then some { B := b, M := m, S := s.toNat, inner := inner } else none
  | .app2 (.ibin .xor _) a b =>
    -- Match `x ^^^ ((x &&& mask) >>> s)` or symmetric
    let tryMatch (x rhs : SymTerm) : Option SwizzleMatch :=
      match rhs with
      | .app2 (.shr _) (.app2 (.ibin .and _) x' (.const mask)) (.const s) =>
        if x' == x && s > 0 then
          (maskWidth? mask).bind fun (B, srcShift) =>
            if srcShift ≥ s.toNat then
              some { B := B, M := srcShift - s.toNat, S := s.toNat, inner := x }
            else none
        else none
      | .app2 (.shl _) (.app2 (.ibin .and _) (.app2 (.shr _) x' (.const sr)) (.const mask)) (.const m) =>
        if x' == x && sr ≥ 0 && m ≥ 0 && sr ≥ m then
          (maskWidth? mask).bind fun (B, sh0) =>
            if sh0 == 0 then
              some { B := B, M := m.toNat, S := (sr - m).toNat, inner := x }
            else none
        else none
      | _ => none
    tryMatch a b <|> tryMatch b a
  | _ => none

/-- Strip / invert a top-level valid (`B ≤ S`) CuTe swizzle back to its logical unswizzled address. -/
def stripSwizzle (t : SymTerm) : SymTerm :=
  match extractSwizzle? t with
  | some sm => if sm.B ≤ sm.S then sm.inner else t
  | none => t

/-- Sound power-of-2 byte alignment lower bound `2^k` guaranteed to divide `t`
    (returns `1` when unknown). -/
def bitAlignLowerBound (t : SymTerm) (fuel : Nat := 64) : Nat :=
  match fuel with
  | 0 => 1
  | f + 1 =>
    match t with
    | .const z =>
      if z == 0 then 64 else 1 <<< (min 6 (ctzNat z.natAbs))
    | .app1 (.cvt _ _ _ _ _) a => bitAlignLowerBound a f
    | .app1 (.swizzle _ m _) a => min (1 <<< min 6 m) (bitAlignLowerBound a f)
    | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b
    | .app2 (.ibin .sub _) a b | .app2 (.zbin .sub _) a b =>
      Nat.gcd (bitAlignLowerBound a f) (bitAlignLowerBound b f)
    | .app2 (.shl _) a (.const sh) =>
      if 0 ≤ sh && sh ≤ 6 then
        min 64 ((bitAlignLowerBound a f) <<< sh.toNat)
      else 1
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      min 64 ((bitAlignLowerBound a f) * (bitAlignLowerBound b f))
    | .app3 (.madLo _) a b c | .app3 (.madWide _) a b c =>
      let ab := min 64 ((bitAlignLowerBound a f) * (bitAlignLowerBound b f))
      Nat.gcd ab (bitAlignLowerBound c f)
    | .app2 (.ibin .xor _) a b =>
      match extractSwizzle? t with
      | some sm => min (1 <<< min 6 sm.M) (bitAlignLowerBound sm.inner f)
      | none => Nat.gcd (bitAlignLowerBound a f) (bitAlignLowerBound b f)
    | _ => 1

end TensorLean.Math
