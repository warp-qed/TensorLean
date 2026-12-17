import TensorLean.Spec.WgmmaTmaSource

open PtxSem.Semantics PtxSem.Symbolic.GridSoundVal

namespace Tests.WgmmaTmaSource

private def map : TensorMap := ⟨0, .w16, [1], [], [1], .none⟩

private def before : CTAShared ℝ :=
  { shared := Mem.empty
    global := (Mem.empty : Mem ℝ).store 0 .w16 (.int 7)
    mbar := fun addr => if addr = 0 then some ⟨0, 0, 1, 4⟩ else none }

private noncomputable def complete (s : CTAShared ℝ) (xs : List Int) (dst : Nat) :=
  (performAsync (.tensorLoad map xs dst 0 false) (fun _ => none) s).toOption.map Prod.snd

private theorem emptyDisjoint : MemRead.CellsDisjoint (Mem.empty : Mem ℝ) := by
  intro a b c d ha
  change (Mem.empty : Mem ℝ).rd a = some c at ha
  rw [Mem.rd_empty] at ha
  contradiction

private theorem emptyLe : (Mem.empty : Mem ℝ).CellsLe8 := by
  intro a c ha
  rw [Mem.rd_empty] at ha
  contradiction

-- The second copy releases the phase and zero-fills a disjoint cell.
example :
    (do
      let first ← complete before [0] 32
      let second ← complete first [1] 64
      return ((first.mbar 0).map (·.parityComplete 0),
        (second.mbar 0).map (·.parityComplete 0),
        second.shared.rd 32, second.shared.rd 64)) =
      some (some false, some true, some ⟨.w16, .int 7⟩, some ⟨.w16, .int 0⟩) := by
  simp [complete, before, map, performAsync, MBar.completeTx, MBar.tryComplete,
    MBar.parityComplete, MBar.countMax, upd, TensorMap.load, TensorMap.place,
    TensorMap.boxBytes, TensorMap.boxElems, TensorMap.gaddr?, TensorMap.unflatten,
    Except.toOption, Option.map, Option.bind, Swizzle.apply, Width.bytes,
    Mem.load_store_self, Mem.rd_store_self]
  exact Mem.rd_store_disjoint_cell (Mem.store_cellsDisjoint emptyDisjoint emptyLe _ _ _)
    (Mem.store_cellsLe8 emptyLe _ (by decide) _) (by decide)
    (Mem.rd_store_self _ _ _ _) (Or.inr (by decide))

-- The same phase budget releases even if the second copy clobbers the first.
example :
    (do
      let first ← complete before [0] 32
      let second ← complete first [1] 32
      second.shared.rd 32) = some ⟨.w16, .int 0⟩ := by
  simp [complete, before, map, performAsync, MBar.completeTx, MBar.tryComplete,
    MBar.countMax, upd, TensorMap.load, TensorMap.place, TensorMap.boxBytes,
    TensorMap.boxElems, TensorMap.gaddr?, TensorMap.unflatten, Except.toOption,
    Option.map, Option.bind, Swizzle.apply, Width.bytes, Mem.rd_store_self]

end Tests.WgmmaTmaSource
