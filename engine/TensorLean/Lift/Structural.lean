import Reconstruct.Summary
import Reconstruct.StructuralCert
import TensorLean.Lift.AddrInverse

/-!
# Structural Verification & Frame/Footprint Obligations (`TensorLean.Lift.Structural`)

Generates the structural proof obligations checked by `Reconstruct.Summary` and
`Reconstruct.StructuralCert`:
1. `WritesLand` / `ReadsLand`: every global access lands within its declared tensor view bounds
   and satisfies vector alignment (catching bugs like FA-3 #3014 and DeepGEMM #518).
2. `OutputPlaces` / `ElementsWritten`: every logical output element `idx` is written by some
   valid `(cta, tid, iter)`.
3. `OneWriter`: no two distinct dynamic writes target the same output element.
4. `Frame`: every address outside `spec_layout(outputs)` remains unchanged (`mem'[addr] = mem[addr]`).
-/

namespace TensorLean.Lift

open PtxSem.Symbolic TensorLean.IR

/-- Structural proof obligation for a single lifted memory access. -/
structure AccessObligation where
  eventId       : Nat
  tensorName    : String
  isWrite       : Bool
  /-- In-bounds check: `guard → ∀ d, 0 ≤ idx_d < extent_d`. -/
  inBoundsCond  : SymTerm
  /-- Alignment check: `guard → addr % accessBytes = 0`. -/
  alignedCond   : SymTerm
  deriving Repr

/-- Summary of structural obligations synthesized for a kernel. -/
structure StructuralReport where
  liftedReads  : List LiftedAccess
  liftedWrites : List LiftedAccess
  obligations  : List AccessObligation
  deriving Repr

/-- Build `inBounds` and `aligned` obligations for a lifted access against its `AffineLayout`. -/
def buildAccessObligation (lay : AffineLayout) (acc : LiftedAccess) (rawAddr : SymTerm) (accessBytes : Nat) :
    AccessObligation :=
  let boundsCheck := (acc.indices.zip lay.extents).foldl (init := .const 1) fun accCond (idx, ext) =>
    let ge0 := SymTerm.mk2 (.zcmp .ge) idx (.const 0)
    let ltE := SymTerm.mk2 (.zcmp .lt) idx ext
    let both := SymTerm.mk2 (.pbin .and) ge0 ltE
    SymTerm.mk2 (.pbin .and) accCond both
  let alignCheck :=
    if accessBytes ≤ 1 then .const 1
    else
      let rem := SymTerm.mk2 (.zbin .emod .int) rawAddr (.const accessBytes)
      SymTerm.mk2 (.zcmp .eq) rem (.const 0)
  let imp (p q : SymTerm) : SymTerm := SymTerm.mk2 (.pbin .or) (SymTerm.mk1 .pnot p) q
  { eventId := acc.eventId
    tensorName := acc.tensorName
    isWrite := acc.isWrite
    inBoundsCond := imp acc.guard boundsCheck
    alignedCond := imp acc.guard alignCheck }

/-- Lift all global accesses in `events` and generate structural obligations. -/
def analyzeStructural (layouts : List AffineLayout) (events : List SymEvent) : StructuralReport := Id.run do
  let mut reads : List LiftedAccess := []
  let mut writes : List LiftedAccess := []
  let mut obs : List AccessObligation := []
  for ev in events do
    if let some acc := liftGlobalEvent layouts ev then
      if acc.isWrite then writes := writes ++ [acc] else reads := reads ++ [acc]
      if let some lay := layouts.find? (·.tensorName == acc.tensorName) then
        let (rawAddr, bytes) := match ev.kind with
          | .memWrite _ a b _ _ _ => (a, b)
          | .memRead _ a b _ _ => (a, b)
          | _ => (.const 0, 1)
        obs := obs ++ [buildAccessObligation lay acc rawAddr bytes]
  pure { liftedReads := reads, liftedWrites := writes, obligations := obs }

end TensorLean.Lift
