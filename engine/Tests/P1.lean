import TensorLean
import TensorLean.Math.Quasi
import TensorLean.Math.BitPoly
import TensorLean.Concurrency.Alias
import TensorLean.Lift.AddrInverse
import TensorLean.Loop.Recurrence
import TensorLean.Exec.UnifiedExec

/-!
# Phase 2 (P1) Kernel-Verified Algebra, Address Inversion, Coupled Recurrence & UnifiedExec Tests

Zero `sorryAx`, zero `native_decide`.
- Section 1 & 2 prove mathematical soundness theorems (`BitPoly` swizzle involution/alignment/disjointness
  and `Quasi.Interval` disjointness) strictly inside Lean 4's kernel.
- Section 3 runs build-time `#eval` assertions over the `SymTerm`-level analyzers (`Alias`, `Quasi`,
  `AddrInverse`, `Recurrence`) — since `SymTerm`'s `BEq` uses `withPtrEqDecEq`.
-/

namespace Tests.P1

open PtxSem.Semantics PtxSem.Symbolic
open TensorLean.Math TensorLean.Concurrency TensorLean.Lift TensorLean.Loop TensorLean.Exec

/-! ## 1. `BitPoly` Swizzle Involution, Alignment Preservation & Chunk Disjointness -/

theorem swizzle_128B_involutive (x : Nat) :
    swizzleApply 3 4 3 (swizzleApply 3 4 3 x) = x :=
  swizzle_involutive 3 4 3 x (by decide)

theorem swizzle_64B_involutive (x : Nat) :
    swizzleApply 2 4 3 (swizzleApply 2 4 3 x) = x :=
  swizzle_involutive 2 4 3 x (by decide)

theorem swizzle_128B_preserves_16B_align (x : Nat) :
    swizzleApply 3 4 3 x % 16 = x % 16 :=
  swizzle_preserves_low_bits 3 4 3 x

theorem swizzle_128B_chunk_disjoint (x y : Nat)
    (hx : x % 16 = 0) (hy : y % 16 = 0) (hne : x ≠ y) :
    swizzleApply 3 4 3 x + 16 ≤ swizzleApply 3 4 3 y ∨
    swizzleApply 3 4 3 y + 16 ≤ swizzleApply 3 4 3 x :=
  swizzle_chunk_disjoint 3 4 3 x y (by decide) hx hy hne

/-! ## 2. `Quasi.Interval` Kernel Soundness -/

theorem interval_disjoint_sound (x y : Int)
    (hx : (0 : Int) ≤ x ∧ x ≤ 12) (hy : (16 : Int) ≤ y ∧ y ≤ 28) :
    x + 4 ≤ y ∨ y + 4 ≤ x :=
  Interval.disjoint_of_disjointBytes (a := ⟨0, 12⟩) (b := ⟨16, 28⟩) hx hy (by decide)

theorem interval_scale_neg_sound (x : Int) (hx : (2 : Int) ≤ x ∧ x ≤ 5) :
    (-15 : Int) ≤ (-3) * x ∧ (-3) * x ≤ (-6 : Int) :=
  Interval.mem_scale (a := ⟨2, 5⟩) (c := -3) hx

#print axioms swizzle_128B_involutive
#print axioms swizzle_64B_involutive
#print axioms swizzle_128B_preserves_16B_align
#print axioms swizzle_128B_chunk_disjoint
#print axioms interval_disjoint_sound
#print axioms interval_scale_neg_sound

/-! ## 3. Build-Time Assertions for `Quasi`, `BitPoly`, `Alias`, `AddrInverse` & Coupled `Recurrence` -/

private def tidMul4 : SymTerm :=
  SymTerm.mk2 (.ibin .add ⟨.u, .w64⟩) (.var (.param 0 .w64))
    (SymTerm.mk2 (.shl ⟨.u, .w64⟩) (.var .tid) (.const 2))

private def tidMul16Swz : SymTerm :=
  SymTerm.mk1 (.swizzle 3 4 3) (SymTerm.mk2 (.shl ⟨.u, .w32⟩) (.var .tid) (.const 4))

private def sym2DAddr : SymTerm :=
  let base := SymTerm.var (.param 0 .w64)
  let stride0 := SymTerm.var (.param 24 .w64)
  let row := SymTerm.var (.sreg .ctaidX)
  let col := SymTerm.var .tid
  let elemOff := SymTerm.mk2 (.zbin .add .int)
    (SymTerm.mk2 (.zbin .mul .int) row stride0) col
  SymTerm.mk2 (.zbin .add .int) base (SymTerm.mk2 (.zbin .mul .int) (.const 4) elemOff)

private def coupledRescaleRec : SemiringRecurrence := {
  name := "d_accum"
  semiring := .addMul
  init := .var (.initReg 2 1)
  mulCoeff := some (.var (.param 16 .w32))
  addTerm := .var (.param 20 .w32)
}

#eval show IO Unit from do
  -- 1. Injective per-thread stride `base + 4 * tid` is statically disjoint across threads
  unless checkAliasFast tidMul4 4 tidMul4 4 true == .disjoint do
    throw (IO.userError "checkAliasFast failed to prove tidMul4 disjoint")
  -- 2. Swizzled 16B shared-memory accesses `Swizzle<3,4,3>(tid << 4)` are statically disjoint
  unless checkAliasFast tidMul16Swz 16 tidMul16Swz 16 true == .disjoint do
    throw (IO.userError "checkAliasFast failed to prove swizzled 16B disjoint")
  -- 3. Symbolic runtime-stride 2D address inverts cleanly against matching base pointer
  unless (QuasiExpr.invertSymbolicStrides sym2DAddr (.var (.param 0 .w64)) 4
            [.var (.param 24 .w64), .const 1]).isSome do
    throw (IO.userError "invertSymbolicStrides failed on symbolic 2D stride")
  -- 4. Base-pointer ownership check rejects wrong base pointer
  unless (QuasiExpr.invertSymbolicStrides sym2DAddr (.var (.param 8 .w64)) 4
            [.var (.param 24 .w64), .const 1]).isNone do
    throw (IO.userError "invertSymbolicStrides falsely accepted wrong base pointer")
  -- 5. Coupled recurrence preserves init, mulCoeff, and addTerm
  let inv := solveSingleRecurrence (.var (.iter 0)) coupledRescaleRec 0
  unless inv.closedForm.mentions (· == .param 16 .w32) &&
         inv.closedForm.mentions (· == .initReg 2 1) &&
         inv.closedForm.mentions (· == .param 20 .w32) do
    throw (IO.userError "coupled recurrence dropped init/mulCoeff/addTerm")
  IO.println "Tests.P1: all 5 symbolic algebra & recurrence assertions passed!"

end Tests.P1
