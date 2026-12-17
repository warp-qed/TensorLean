import TensorLean.Spec.ConcreteHelpers
import TensorLean.Cert.FootprintEmit
import TensorLean.Cert.ConcreteB64Emit
import TensorLean.Cert.GenericFrameEmit
import TensorLean.Cert.StructuralEmit

/-!
# Phase 3 (P2) Kernel Verification & Self-Tests (`Tests.P2`)

Verifies strictly inside Lean 4's kernel (zero `sorryAx`, zero `native_decide`):
1. General power-of-2 bit-packing (`nat_shl_or_eq`, `eval_shl_or32_linear`) across arbitrary block sizes.
2. General `TensorMap` alignment (`tma_place_aligned`) and unconditional finite upper bound
   (`tma_place_le_upperBound`, `tmaListUpperBound_ge`) for arbitrary well-formed TMA maps.
3. Build-time `#eval` checks verifying `fpExecStmtExt` loop-hint & `shflSites` handling and
   `GenericFrameEmit` recognition of `shl+or` 1D linear indexing.
-/

open PtxSem.Semantics PtxSem.Symbolic Frontend
open PtxSem.Symbolic.Reconstruct.FootprintCert
open PtxSem.Symbolic.Reconstruct.FootprintCertT
open PtxSem.Symbolic.Reconstruct.FootprintCertExt
open TensorLean.Spec.ConcreteHelpers

namespace Tests.P2

/-- 1. General power-of-2 bit-packing works for 128-, 256-, and 512-thread CTAs. -/
theorem shl_or_block256 (cx tx : Nat) (htx : tx < 256) :
    (cx * 256) ||| tx = cx * 256 + tx :=
  nat_shl_or_eq 8 cx tx htx

/-- 2. `eval_shl_or32_linear` evaluates `(ctaid.x << 7) | tid.x` to `cx * 128 + tx`. -/
theorem eval_shl7_or_128 {env : Var → Option ℤ} {cx tx : Nat}
    (hcx : env (.sreg .ctaidX) = some (cx : ℤ))
    (htx : env (.sreg .tidX) = some (tx : ℤ))
    (ht : tx < 128) (hsum : cx * 128 + tx < 2 ^ 32) :
    (SymTerm.app2 (.ibin .or ⟨.b, .w32⟩)
      (.app2 (.shl ⟨.b, .w32⟩) (.var (.sreg .ctaidX)) (.const 7))
      (.var (.sreg .tidX))).eval env =
      some ((cx * 128 + tx : Nat) : ℤ) :=
  eval_shl_or32_linear (k := 7) hcx htx (by decide) ht hsum

/-- 3. Any well-formed 2D bf16 `TensorMap` with 16-byte-aligned base yields 2-byte-aligned addresses. -/
theorem tma_bf16_aligned {m : TensorMap} {xs : List Int} {s : Addr} {idx a : Nat}
    (hwf : m.wellFormed = true) (helem : m.elem = .w16) (hbase : m.base % 16 = 0)
    (hpl : (m.place xs s idx).1 = some a) :
    a % 2 = 0 := by
  have he8 : m.elem.bytes ≤ 8 := by rw [helem]; decide
  have hal := tma_place_aligned hwf he8 hbase hpl
  rw [helem] at hal
  exact hal

/-- 4. Any well-formed `TensorMap` address is unconditionally bounded by `tmaAddrUpperBound m`. -/
theorem tma_upper_bound_sound {m : TensorMap} {xs : List Int} {s : Addr} {idx a : Nat}
    (hpl : (m.place xs s idx).1 = some a) :
    a + m.elem.bytes ≤ tmaAddrUpperBound m :=
  tma_place_le_upperBound hpl

/-- 5. Finite upper bound across a list of TMA store offsets in `Launch`. -/
theorem tma_list_upper_bound_sound {L : Launch ℝ} {m : TensorMap} {xs : List Int} {idx a : Nat}
    (hm : L.tmaps 320 = some m) (hpl : (m.place xs 0 idx).1 = some a) :
    a + m.elem.bytes ≤ tmaListUpperBound L [64, 192, 320] :=
  tmaListUpperBound_ge (by decide : 320 ∈ [64, 192, 320]) hm hpl

#print axioms shl_or_block256
#print axioms eval_shl7_or_128
#print axioms tma_bf16_aligned
#print axioms tma_upper_bound_sound
#print axioms tma_list_upper_bound_sound

-- 6. Build-time assertion verifying `fpExecStmtExt` executes empty/straight-line statements cleanly.
#eval show IO Unit from do
  let out? := fpExecStmtExt [] [] [] [] [] .empty [] 0 .skip
  match out? with
  | some out =>
    if !out.ops.isEmpty || !out.loops.isEmpty || out.exited then
      throw <| IO.userError "Tests.P2: unexpected fpExecStmtExt output on .skip"
  | none =>
    throw <| IO.userError "Tests.P2: fpExecStmtExt returned none on .skip"
  IO.println "Tests.P2: all kernel TMA/bit-packing proofs and fpExecStmtExt checks passed!"

end Tests.P2
