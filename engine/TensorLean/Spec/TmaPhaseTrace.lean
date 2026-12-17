import TensorLean.Spec.WgmmaTmaSource
import PtxSem.Semantics.Structured.CTAStep

namespace TensorLean.Spec.TmaPhaseTrace

open PtxSem.Semantics WgmmaTmaSource

variable {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] [FloorRing K]
  [Spec.Transcendental K] {n : Nat}

/-- The actual copy arguments retained from a completed queue entry. -/
structure Transfer where
  map : TensorMap
  coords : List Int
  dest : Addr
  deriving DecidableEq

def Transfer.bytes (x : Transfer) : Nat := x.map.boxBytes

/-- The ordinary PTX load instruction issues exactly the transfer decoded
    from its operands, with no immediate shared-memory write. -/
theorem exec_issue {L : Launch K} {tid : Nat} {th : Thread K} {sh : CTAShared K}
    {dst bar : Address B32} {tmap : PtxSem.Semantics.Operand B64}
    {cs : List (PtxSem.Semantics.Operand B32)} {x : Transfer}
    {rawDst rawBar barrier : Addr} {off : Int}
    (dstAddr : th.addr? dst = some rawDst) (dstCell : L.sharedCell tid true rawDst = some x.dest)
    (mapArg : (th.eval tmap).bits? .w64 = some off)
    (barAddr : th.addr? bar = some rawBar) (barCell : L.sharedCell tid true rawBar = some barrier)
    (rank : L.cellRank barrier = L.cellRank x.dest)
    (coords : cs.mapM (fun c => (th.int? c).map (toSigned .w32)) = some x.coords)
    (map : L.tmaps off.toNat = some x.map)
    (valid : x.map.wellFormed = true) (arity : x.coords.length = x.map.dims.length)
    (align : x.dest % x.map.swizzle.align = 0)
    {mb : MBar} (live : sh.mbar barrier = some mb)
    (separate : sh.mbarIn x.dest x.bytes = false) :
    exec L tid (.tmaLoad dst tmap cs bar false none false) th sh =
      .next th.next { sh with inflight :=
        sh.inflight ++ [.tensorLoad x.map x.coords x.dest barrier false] } := by
  simp [exec, withAddr, withCell, withInt, withSome, dstAddr, dstCell, mapArg, barAddr, barCell,
    rank, coords, map, valid, arity, align, live, Transfer.bytes] at separate ⊢
  simp [separate]

/-- A projection of a real CTA trace onto the completions of one barrier.
    A completion removes the selected ready queue entry. Steps omitted
    from the projection must leave the tracked barrier unchanged. -/
inductive PhaseSteps (L : Launch K) (bar : Addr) :
    List Transfer → SCTAConfig K n → SCTAConfig K n → Prop where
  | nil (s) : PhaseSteps L bar [] s s
  | frame {before next after sizes} :
      SCTAStep L before next → before.sh.mbar bar = next.sh.mbar bar →
      PhaseSteps L bar sizes next after → PhaseSteps L bar sizes before after
  | copy {before after : SCTAConfig K n} {q : Nat} {m : TensorMap} {coords : List Int}
      {dst : Addr} {newShared : CTAShared K} {regs : List (Nat × RegFile K)} {sizes} :
      before.sh.inflight[q]? = some (.tensorLoad m coords dst bar false) →
      (AsyncOp.tensorLoad m coords dst bar false).ready before.sh.inflight →
      performAsync (.tensorLoad m coords dst bar false) before.regs?
        { before.sh with inflight := before.sh.inflight.eraseIdx q } = .ok (regs, newShared) →
      PhaseSteps L bar sizes { threads := before.setRegs regs, sh := newShared } after →
      PhaseSteps L bar (⟨m, coords, dst⟩ :: sizes) before after

theorem PhaseSteps.run {L : Launch K} {bar : Addr} {sizes : List Transfer}
    {before after : SCTAConfig K n} (steps : PhaseSteps L bar sizes before after) :
    Relation.ReflTransGen (SCTAStep L) before after := by
  induction steps with
  | nil => exact .refl
  | frame step _ _ ih => exact .head step ih
  | copy selected ready done _ ih => exact .head (.asyncComplete selected ready done) ih

theorem PhaseSteps.completions {L : Launch K} {bar : Addr} {sizes : List Transfer}
    {before after : SCTAConfig K n} (steps : PhaseSteps L bar sizes before after) :
    TmaCompletions bar (sizes.map Transfer.bytes) before.sh after.sh := by
  induction steps with
  | nil => exact .nil _
  | frame _ same _ ih => exact .frame same ih
  | copy _ _ done _ ih =>
    refine .frame ?_ (.cons done ih)
    rfl

/-- A member of the completion trace identifies an executed, ready queue
    entry with the exact map, coordinates and destination. -/
theorem PhaseSteps.copy_completed {L : Launch K} {bar : Addr} {copies : List Transfer}
    {before after : SCTAConfig K n} (steps : PhaseSteps L bar copies before after)
    {copy : Transfer} (hCopy : copy ∈ copies) :
    ∃ first last : SCTAConfig K n, ∃ q out,
      Relation.ReflTransGen (SCTAStep L) before first ∧
      first.sh.inflight[q]? = some (.tensorLoad copy.map copy.coords copy.dest bar false) ∧
      (AsyncOp.tensorLoad copy.map copy.coords copy.dest bar false).ready first.sh.inflight ∧
      performAsync (.tensorLoad copy.map copy.coords copy.dest bar false) first.regs?
        { first.sh with inflight := first.sh.inflight.eraseIdx q } = .ok (out, last.sh) ∧
      SCTAStep L first last ∧
      Relation.ReflTransGen (SCTAStep L) last after := by
  induction steps with
  | nil => simp at hCopy
  | frame step _ _ ih =>
    obtain ⟨first, last, q, out, pre, select, ready, perform, step', post⟩ := ih hCopy
    exact ⟨first, last, q, out, .head step pre, select, ready, perform, step', post⟩
  | copy selected ready done rest ih =>
    have step := SCTAStep.asyncComplete (L := L) selected ready done
    rcases List.mem_cons.mp hCopy with rfl | tail
    · exact ⟨_, _, _, _, .refl, selected, ready, done, step, rest.run⟩
    · obtain ⟨first, last, q, out, pre, select, isReady, perform, step', post⟩ := ih tail
      exact ⟨first, last, q, out, .head step pre, select, isReady, perform, step', post⟩

/-- Replaying the wait instruction after an actual CTA prefix writes true
    exactly when there are no transfers left in the tracked generation. -/
theorem PhaseSteps.execWait {L : Launch K} {bar : Addr} {done : List Transfer} {todo : List Nat}
    {before waiting : SCTAConfig K n} {mb : MBar}
    (steps : PhaseSteps L bar done before waiting)
    (start : before.sh.mbar bar = some mb) (arrived : mb.pending = 0)
    (budget : mb.tx = (((done.map Transfer.bytes) ++ todo).sum : Int))
    (positive : ∀ x ∈ done.map Transfer.bytes ++ todo, 0 < x)
    (nonempty : done.map Transfer.bytes ++ todo ≠ [])
    {tid : Fin n} {dest : Reg .pred} {addr : Address B32}
    {parity : PtxSem.Semantics.Operand B32} {raw : Addr} {q : Int}
    (address : (waiting.threads tid).th.addr? addr = some raw)
    (cell : L.sharedCell tid.val false raw = some bar)
    (par : ((waiting.threads tid).th.eval parity).bits? .w32 = some q)
    (phase : q.toNat % 2 = mb.phase % 2) :
    exec L tid.val (.mbarTryWaitParity dest addr parity) (waiting.threads tid).th waiting.sh =
      .next ((waiting.threads tid).th.set dest (decide (todo = []))).next waiting.sh := by
  apply exec_wait_eq address cell par
  simpa [MBar.parityComplete, phase] using steps.completions.wait_eq start arrived budget positive nonempty

end TensorLean.Spec.TmaPhaseTrace
