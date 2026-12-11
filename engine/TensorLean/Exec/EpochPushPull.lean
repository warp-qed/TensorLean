import PtxSem.Symbolic.SymTerm
import TensorLean.IR.Events
import TensorLean.Exec.PushPull
import TensorLean.Concurrency.HB
import TensorLean.Lift.AddrInverse

/-!
# Barrier-Epoch Push-Pull Shared/TMEM Memory Resolution (`TensorLean.Exec.EpochPushPull`)

Extends straight-line `PushPull` with **barrier-epoch slicing** and **algebraic address
unification** across CTA threads (TensorLean Paper §4.2, §5.2):
1. Partitions each thread group's events into monotonically increasing synchronization epochs
   separated by `bar.sync`, `mbarrier.try_wait.parity`, `wgmma.wait_group`, `cp.async.wait`,
   or `cluster.wait`.
2. Publishes every `shared` / `tmem` write `(addr, val, guard, epoch)` into the CTA shared
   epoch table.
3. For every `shared` / `tmem` read `(readAddr, readEpoch)`:
   - Searches writes in the latest strictly preceding epoch `writeEpoch < readEpoch`.
   - Matches either by **exact syntactic address equality** OR by **affine lane/warp
     unification** (e.g., producer writes `[base + stride * (tid / 32)]` and consumer reads
     `[base + stride * (tid % 32)]` → substitutes `tid / 32 ↦ tid % 32` in the producer value!).
4. Produces an `EpochPushPullResult` that substitutes resolved shared/TMEM read `SymTerm`s
   into downstream consumer expressions (e.g., global store values and post-barrier reductions).
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Concurrency

/-- A single published write in a synchronization epoch. -/
structure EpochWrite where
  eventId    : Nat
  site       : Nat
  groupId    : Nat
  epoch      : Nat
  space      : Space
  addr       : SymTerm
  bytes      : Nat
  guard      : SymTerm
  val        : SymTerm
  deriving Repr

/-- Resolved consumer read linked to its epoch-preceding producer write(s). -/
structure EpochReadMatch where
  readEventId  : Nat
  readSite     : Nat
  readEpoch    : Nat
  writeEventId : Nat
  writeSite    : Nat
  writeEpoch   : Nat
  /-- Resolved `SymTerm` value (after substituting producer index variable if unified). -/
  resolvedVal  : SymTerm
  unifiedVia   : String
  deriving Repr

/-- Output of barrier-epoch Push-Pull resolution across a CTA. -/
structure EpochPushPullResult where
  numEpochs       : Nat
  published       : List EpochWrite
  resolvedReads   : List EpochReadMatch
  unresolvedReads : List Nat
  deriving Repr

/-- Whether an event advances the synchronization epoch boundary. -/
def isEpochBoundary : EventKind → Bool
  | .barSync _ _ => true
  | .mbarWait _ _ => true
  | .wgmmaWait _ _ => true
  | .cpAsyncWait _ => true
  | .tcWait _ => true
  | .clusterWait => true
  | _ => false

/-- Decompose an affine shared address `base + stride * idx` (or `base + (idx << shift)`). -/
def decomposeAffineAddr (a : SymTerm) : Option (SymTerm × Int × SymTerm) :=
  match a with
  | .app2 (.ibin .add _) base (.app2 (.shl _) idx (.const sh)) =>
    if 0 ≤ sh && sh ≤ 10 then some (base, (1 : Int) <<< sh.toNat, idx) else none
  | .app2 (.ibin .add _) (.app2 (.shl _) idx (.const sh)) base =>
    if 0 ≤ sh && sh ≤ 10 then some (base, (1 : Int) <<< sh.toNat, idx) else none
  | .app2 (.ibin .add _) base (.app2 (.ibin .mulLo _) idx (.const stride)) =>
    some (base, stride, idx)
  | .app2 (.ibin .add _) base (.app2 (.ibin .mulLo _) (.const stride) idx) =>
    some (base, stride, idx)
  | .app2 (.zbin .add _) base (.app2 (.zbin .mul _) idx (.const stride)) =>
    some (base, stride, idx)
  | .app2 (.zbin .add _) base (.app2 (.zbin .mul _) (.const stride) idx) =>
    some (base, stride, idx)
  | .app2 (.ibin .add _) base idx =>
    some (base, 1, idx)
  | .app2 (.zbin .add _) base idx =>
    some (base, 1, idx)
  | .app2 (.shl _) idx (.const sh) =>
    if 0 ≤ sh && sh ≤ 10 then some (.const 0, (1 : Int) <<< sh.toNat, idx) else none
  | .app2 (.ibin .mulLo _) idx (.const stride) =>
    some (.const 0, stride, idx)
  | .app2 (.zbin .mul _) idx (.const stride) =>
    some (.const 0, stride, idx)
  | _ => none

/-- Attempt to match consumer `readAddr` against producer `writeAddr` and specialize `writeVal`.
    Supports:
    1. Exact syntactic address equality (`exact`);
    2. Affine base+stride unification (`affine_unify`): when `writeAddr = base + s * pIdx` and
       `readAddr = base + s * cIdx`, substitutes `pIdx ↦ cIdx` inside `writeVal`! -/
def unifyEpochAddr (writeAddr readAddr writeVal : SymTerm) : Option (SymTerm × String) :=
  if writeAddr == readAddr then
    some (writeVal, "exact")
  else
    match decomposeAffineAddr writeAddr, decomposeAffineAddr readAddr with
    | some (wBase, wStride, wIdx), some (rBase, rStride, rIdx) =>
      if wBase == rBase && wStride == rStride then
        let specialized :=
          if wIdx == rIdx then writeVal
          else writeVal.replaceSubterm wIdx rIdx
        some (specialized, "affine_unify")
      else none
    | _, _ => none

/-- Run generic barrier-epoch Push-Pull resolution over all CTA `SymEvent`s. -/
def resolveBarrierEpochs (events : List SymEvent) : EpochPushPullResult := Id.run do
  -- Step 1: Tag each event with its per-group synchronization epoch
  let mut groupEpoch : Std.HashMap Nat Nat := {}
  let mut tagged : Array (Nat × SymEvent) := #[]
  let mut maxEpoch : Nat := 0
  for ev in events do
    let ep := groupEpoch.getD ev.groupId 0
    tagged := tagged.push (ep, ev)
    if isEpochBoundary ev.kind then
      let nextEp := ep + 1
      groupEpoch := groupEpoch.insert ev.groupId nextEp
      if nextEp > maxEpoch then maxEpoch := nextEp

  -- Step 2: Collect all shared / TMA / generic-shared writes with their epochs
  let mut writes : Array EpochWrite := #[]
  for (ep, ev) in tagged do
    match ev.kind with
    | .memWrite sp addr bytes val _ _ =>
      if sp == .shared then
        writes := writes.push {
          eventId := ev.id, site := ev.site, groupId := ev.groupId,
          epoch := ep, space := sp, addr := addr, bytes := bytes,
          guard := ev.guard, val := val
        }
    | .tmaLoad dst tmap _ _ _ =>
      writes := writes.push {
        eventId := ev.id, site := ev.site, groupId := ev.groupId,
        epoch := ep, space := .shared, addr := dst, bytes := 0,
        guard := ev.guard, val := tmap
      }
    | _ => pure ()

  -- Step 3: Resolve every shared read against the latest preceding epoch write
  let mut resolved : Array EpochReadMatch := #[]
  let mut unresolved : Array Nat := #[]
  for (ep, ev) in tagged do
    match ev.kind with
    | .memRead sp rAddr _ _ _ =>
      if sp == .shared then
        -- Candidate writes from strictly earlier epochs (or same group & earlier event id)
        let cands := writes.toList.filter fun w =>
          w.epoch < ep || (w.epoch == ep && w.groupId == ev.groupId && w.eventId < ev.id)
        -- Sort descending by epoch so latest write wins
        let best? := cands.foldl (init := (none : Option (EpochWrite × SymTerm × String))) fun acc w =>
          match unifyEpochAddr w.addr rAddr w.val with
          | none => acc
          | some (v, tag) =>
            match acc with
            | none => some (w, v, tag)
            | some (prevW, _, _) => if w.epoch ≥ prevW.epoch then some (w, v, tag) else acc
        match best? with
        | some (w, v, tag) =>
          resolved := resolved.push {
            readEventId := ev.id, readSite := ev.site, readEpoch := ep,
            writeEventId := w.eventId, writeSite := w.site, writeEpoch := w.epoch,
            resolvedVal := v, unifiedVia := tag
          }
        | none =>
          unresolved := unresolved.push ev.id
    | _ => pure ()

  pure {
    numEpochs := maxEpoch + 1
    published := writes.toList
    resolvedReads := resolved.toList
    unresolvedReads := unresolved.toList
  }

/-- Substitute all resolved `Var.sharedLoad site ...` occurrences in a `SymTerm` with their
    epoch-resolved producer `SymTerm`s. -/
def applyEpochResolutions (res : EpochPushPullResult) (t : SymTerm) : SymTerm :=
  t.replace fun v =>
    match v with
    | .sharedLoad site _ _ =>
      (res.resolvedReads.find? (fun m => m.readSite == site)).map (·.resolvedVal)
    | _ => none

end TensorLean.Exec
