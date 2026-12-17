import PtxSem.Symbolic.SymTerm
import TensorLean.Math.Quasi
import TensorLean.Math.BitPoly

/-!
# Address Alias & Disjointness Analysis (`TensorLean.Concurrency.Alias`)

Decides whether two symbolic byte ranges `[addr₁, addr₁ + bytes₁)` and `[addr₂, addr₂ + bytes₂)`
can overlap across threads / CTAs / iterations:
1. Fast syntactic constant-offset checks.
2. **Quasi-affine separation (`TensorLean.Math.Quasi`)**: constant difference, modular residue
   separation (`diff ≡ r (mod g)`), and injective per-thread stride separation (`base + s * tid`).
3. **Swizzle-bijection separation (`TensorLean.Math.BitPoly`)**: for matching valid CuTe swizzles
   `Swizzle<B, M, S>` (`B ≤ S`, chunk width `≤ 2^M`), reduces disjointness to the unswizzled inner
   addresses via `BitPoly.swizzle_chunk_disjoint`.
4. Generates cross-thread SMT-LIB2 disjointness queries (`AliasQuery`) when general nonlinear or
   modular wrapping requires Z3 verification.
-/

namespace TensorLean.Concurrency

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Math

/-- Result of a fast static alias check before invoking SMT. -/
inductive AliasStatus where
  /-- Provably disjoint (cannot overlap). -/
  | disjoint
  /-- Provably overlapping (concrete witness or identical address). -/
  | mustAlias
  /-- Needs SMT query to decide disjointness. -/
  | needsSmt
  deriving Repr, DecidableEq

/-- Symbolic overlap query between two memory accesses. -/
structure AliasQuery where
  event1Id : Nat
  event2Id : Nat
  space    : Space
  addr1    : SymTerm
  bytes1   : Nat
  guard1   : SymTerm
  addr2    : SymTerm
  bytes2   : Nat
  guard2   : SymTerm
  /-- True when comparing two distinct threads / CTAs (introduces `tid_a ≠ tid_b` / `ctaid_a ≠ ctaid_b`). -/
  crossThread : Bool := true
  deriving Repr

/-- Fast static alias check combining constant offsets, `Quasi` affine/residue/stride separation,
    and `BitPoly` CuTe swizzle bijection preservation. -/
def checkAliasFast (a₁ : SymTerm) (b₁ : Nat) (a₂ : SymTerm) (b₂ : Nat)
    (crossThread : Bool := true) : AliasStatus :=
  match a₁, a₂ with
  | .const p₁, .const p₂ =>
    if p₁ + b₁ ≤ p₂ || p₂ + b₂ ≤ p₁ then .disjoint else .mustAlias
  | _, _ =>
    if QuasiExpr.checkQuasiDisjoint a₁ a₂ b₁ b₂ crossThread then
      .disjoint
    else
      -- Check matching valid CuTe swizzle (`Swizzle<B, M, S>`, `B ≤ S`):
      -- if both accesses fit within aligned `2^M`-byte chunks and inner addresses are disjoint,
      -- `BitPoly.swizzle_chunk_disjoint` guarantees physical swizzled addresses are disjoint!
      let swzDisj : Bool :=
        match extractSwizzle? a₁, extractSwizzle? a₂ with
        | some s1, some s2 =>
          if s1.B == s2.B && s1.M == s2.M && s1.S == s2.S && s1.B ≤ s1.S then
            let chunkBytes := 1 <<< (min 12 s1.M)
            let aligned :=
              b₁ ≤ chunkBytes && b₂ ≤ chunkBytes &&
              bitAlignLowerBound s1.inner ≥ chunkBytes &&
              bitAlignLowerBound s2.inner ≥ chunkBytes
            aligned && QuasiExpr.checkQuasiDisjoint s1.inner s2.inner chunkBytes chunkBytes crossThread
          else false
        | _, _ => false
      if swzDisj then .disjoint
      else if !crossThread && a₁ == a₂ && b₁ > 0 && b₂ > 0 then .mustAlias
      else if crossThread && a₁ == a₂ && b₁ > 0 && b₂ > 0 &&
              !(a₁.mentions fun | .tid | .sreg .tidX | .sreg .laneid | .sreg .ctaidX | .sreg .ctaidY | .sreg .ctaidZ => true | _ => false) then
        -- Thread- and CTA-invariant identical address across threads is a definite alias
        .mustAlias
      else .needsSmt

/-- Construct the symbolic overlap formula:
`guard₁ ∧ guard₂ ∧ (addr₁ < addr₂ + bytes₂) ∧ (addr₂ < addr₁ + bytes₁)`.
Disjointness holds iff this formula is UNSAT. -/
def AliasQuery.overlapFormula (q : AliasQuery) : SymTerm :=
  let end1 := SymTerm.mk2 (.zbin .add .int) q.addr1 (.const q.bytes1)
  let end2 := SymTerm.mk2 (.zbin .add .int) q.addr2 (.const q.bytes2)
  let c1 := SymTerm.mk2 (.zcmp .lt) q.addr1 end2
  let c2 := SymTerm.mk2 (.zcmp .lt) q.addr2 end1
  let overlap := SymTerm.mk2 (.pbin .and) c1 c2
  let guards := SymTerm.mk2 (.pbin .and) q.guard1 q.guard2
  SymTerm.mk2 (.pbin .and) guards overlap

end TensorLean.Concurrency
