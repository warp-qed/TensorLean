import TensorLean.IR.Events

/-!
# Push-Pull Memory Model (`TensorLean.Exec.PushPull`)

Implements TensorLean's Push-Pull symbolic memory model (Paper §5.1, Figure 9):
- Rather than maintaining one global interleaved memory state, each `ThreadGroup` maintains an
  independent **Local Memory View** (`LocalMemView`).
- **Push (at release / async copy completion)**: publishes the group's accumulated local writes
  onto the matching synchronization edge.
- **Pull (at acquire / wait)**: imports published writes from matching producer release edges into
  the consumer's local view (or drops them if they represent pure buffer ownership transfer, e.g.,
  `mbar_empty.wait` after consumer reads).
- **Load Resolution**: under DRF, every load resolves deterministically to the most recent write
  visible in the group's `LocalMemView` (either a same-group write or a pulled cross-group write).
- **Loop-Body Push-Pull Decoupling**: lifts per-iteration push/pull edges inside producer/consumer
  loops so each loop's invariant can be solved independently.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR

/-- A symbolic write entry held in a thread group's Local Memory View or published at a release. -/
structure MemWriteEntry where
  sourceEventId : Nat
  groupId       : Nat
  space         : Space
  addr          : SymTerm
  bytes         : Nat
  val           : SymTerm
  guard         : SymTerm
  deriving Repr

/-- Per-thread-group Local Memory View (ordered newest-first for last-write resolution). -/
structure LocalMemView where
  groupId : Nat
  writes  : List MemWriteEntry := []
  deriving Repr

/-- A release publication emitted at a synchronization edge `(srcEventId -> dstEventId)`. -/
structure PublishedBatch where
  releaseEventId : Nat
  fromGroupId    : Nat
  writes         : List MemWriteEntry
  deriving Repr

/-- Resolved source for a symbolic memory read. -/
inductive ReadResolution where
  /-- Read hits an explicit local or pulled write. -/
  | fromWrite (entry : MemWriteEntry)
  /-- Read observes initial launch memory (no preceding write in local view). -/
  | fromInitMem (space : Space) (addr : SymTerm) (bytes : Nat)
  /-- Conditional / unresolved fallback (needs SMT or address-disjointness case split). -/
  | conditional (candidates : List MemWriteEntry)
  deriving Repr

/-- Push-Pull transfer record for a single synchronization edge. -/
structure SyncTransfer where
  releaseEventId : Nat
  acquireEventId : Nat
  fromGroup      : Nat
  toGroup        : Nat
  /-- True when the edge only transfers buffer ownership (no data dependency), so pulled writes can be dropped. -/
  ownershipOnly  : Bool := false
  deriving Repr

namespace LocalMemView

/-- Record a local write into the group's view. -/
def recordWrite (v : LocalMemView) (w : MemWriteEntry) : LocalMemView :=
  { v with writes := w :: v.writes }

/-- Merge a pulled `PublishedBatch` into the consumer's local view. -/
def pullBatch (v : LocalMemView) (batch : PublishedBatch) : LocalMemView :=
  { v with writes := batch.writes ++ v.writes }

/-- Resolve a read at `(space, addr, bytes)` against the group's current local view. -/
def resolveRead (v : LocalMemView) (space : Space) (addr : SymTerm) (bytes : Nat) : ReadResolution :=
  let matching := v.writes.filter fun w => w.space == space
  match matching.find? fun w => w.addr == addr && w.bytes == bytes && w.guard == .const 1 with
  | some exact => .fromWrite exact
  | none =>
    match matching with
    | [] => .fromInitMem space addr bytes
    | cands => .conditional cands

end LocalMemView

/-- Result of running Push-Pull resolution across a list of events and sync transfers. -/
structure PushPullResult where
  published    : List PublishedBatch
  resolutions  : List (Nat × ReadResolution)
  finalViews   : List LocalMemView
  deriving Repr

/-- Execute Push-Pull propagation along a topologically ordered list of `SymEvent`s and `SyncTransfer`s. -/
def propagatePushPull (groupIds : List Nat) (orderedEvents : List SymEvent)
    (transfers : List SyncTransfer) : PushPullResult := Id.run do
  let mut views : Std.HashMap Nat LocalMemView := {}
  for gid in groupIds do
    views := views.insert gid { groupId := gid, writes := [] }
  let mut published : List PublishedBatch := []
  let mut publishedByEv : Std.HashMap Nat PublishedBatch := {}
  let mut resolutions : List (Nat × ReadResolution) := []

  for ev in orderedEvents do
    let mut view := views.getD ev.groupId { groupId := ev.groupId, writes := [] }
    -- 1. Acquire: pull published writes from all matching incoming sync transfers
    if ev.isAcquire then
      for tr in transfers do
        if tr.acquireEventId == ev.id && !tr.ownershipOnly then
          if let some batch := publishedByEv[tr.releaseEventId]? then
            view := view.pullBatch batch
    -- 2. Memory effect
    match ev.kind with
    | .memWrite sp addr bytes val _ _ =>
      let entry : MemWriteEntry := {
        sourceEventId := ev.id
        groupId := ev.groupId
        space := sp
        addr := addr
        bytes := bytes
        val := val
        guard := ev.guard
      }
      view := view.recordWrite entry
    | .tmaLoad dstShared tmap _ _ _ =>
      let entry : MemWriteEntry := {
        sourceEventId := ev.id
        groupId := ev.groupId
        space := .shared
        addr := dstShared
        bytes := 0
        val := tmap
        guard := ev.guard
      }
      view := view.recordWrite entry
    | .memRead sp addr bytes _ _ =>
      let res := view.resolveRead sp addr bytes
      resolutions := resolutions ++ [(ev.id, res)]
    | _ => pure ()
    -- 3. Release: publish accumulated writes
    if ev.isRelease then
      let batch : PublishedBatch := {
        releaseEventId := ev.id
        fromGroupId := ev.groupId
        writes := view.writes
      }
      published := published ++ [batch]
      publishedByEv := publishedByEv.insert ev.id batch
    views := views.insert ev.groupId view

  let finalViews := groupIds.map fun gid => views.getD gid { groupId := gid, writes := [] }
  pure { published, resolutions, finalViews }

/-- Classify cross-group loop synchronization transfers into data-carrying edges (`ownershipOnly = false`,
e.g., producer `mbar_full` → consumer) vs ownership-release back-edges (`ownershipOnly = true`,
e.g., consumer `mbar_empty` → producer where consumer only read the buffer, Paper Figure 9). -/
def classifyLoopTransfers (events : List SymEvent) (transfers : List SyncTransfer) : List SyncTransfer :=
  transfers.map fun tr =>
    let srcGroupWritesShared := events.any fun ev =>
      ev.groupId == tr.fromGroup && match ev.kind with
        | .memWrite .shared .. | .tmaLoad .. | .cpAsync .. => true
        | _ => false
    let dstGroupReadsShared := events.any fun ev =>
      ev.groupId == tr.toGroup && match ev.kind with
        | .memRead .shared .. => true
        | _ => false
    -- If source group does not write shared memory (only reads/consumes it), the release back to
    -- the producer is pure buffer-ownership transfer and can be dropped during loop decoupling.
    { tr with ownershipOnly := !srcGroupWritesShared || !dstGroupReadsShared }

end TensorLean.Exec
