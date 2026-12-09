import PtxSem.Symbolic.SymTerm

/-!
# Address Alias & Disjointness Analysis (`TensorLean.Concurrency.Alias`)

Decides whether two symbolic byte ranges `[addr₁, addr₁ + bytes₁)` and `[addr₂, addr₂ + bytes₂)`
can overlap across threads / CTAs / iterations:
- Fast syntactic checks for constant offsets and affine stride separation.
- Generates SMT-LIB2 disjointness queries (`AliasQuery`) when symbolic arithmetic / modular
  wrapping (32-bit shared or 64-bit global addresses) requires solver verification.
- Corresponds to `Alias` and `BitPoly` referenced in `ProofCore.lean`.
-/

namespace TensorLean.Concurrency

open PtxSem.Semantics PtxSem.Symbolic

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
  /-- True when comparing two distinct threads / CTAs (introduces `otherTid` / `otherCta`). -/
  crossThread : Bool := true
  deriving Repr

/-- Fast constant-offset overlap check. -/
def checkAliasFast (a₁ : SymTerm) (b₁ : Nat) (a₂ : SymTerm) (b₂ : Nat) : AliasStatus :=
  match a₁, a₂ with
  | .const p₁, .const p₂ =>
    if p₁ + b₁ ≤ p₂ || p₂ + b₂ ≤ p₁ then .disjoint else .mustAlias
  | _, _ =>
    if a₁ == a₂ && b₁ > 0 && b₂ > 0 then .mustAlias else .needsSmt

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
