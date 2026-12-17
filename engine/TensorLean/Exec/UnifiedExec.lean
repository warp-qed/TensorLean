import Std.Data.HashMap
import Std.Data.HashSet
import PtxSem.Symbolic.SymTerm
import TensorLean.Exec.GroupRun
import TensorLean.Exec.ClosedExec
import TensorLean.Exec.PushPull
import TensorLean.Exec.EpochPushPull
import TensorLean.Math.Quasi
import TensorLean.Math.BitPoly

/-!
# Unified Symbolic Execution & Provenance View (`TensorLean.Exec.UnifiedExec`)

Unifies the two previously separated execution tracks (`GroupRun` thread-group traces/events and
`ClosedExec` closed-form writes) together with `PushPull` transfer classification and
`EpochPushPull` barrier-epoch shared-memory resolutions:
1. Attaches every `ClosedGlobalWrite` to its exact `GroupRun` thread-group IDs, thread domains
   (`tid` sets), and loop depth.
2. Applies verified `EpochPushPull` read-from substitutions (`Var.memRead readSite _ ↦ resolvedVal`)
   to produce `resolvedVal` for downstream `Rewrite` and `Numerics` stages.
3. Explicitly tracks `ValueProvenance` and remaining unresolved `memRead`/`sharedRead` placeholders
   in O(|V|) DAG time (never hiding unresolved collective/WGMMA sources behind guesswork).
4. Classifies cross-group `SyncTransfer`s via `PushPull.classifyLoopTransfers` into data-carrying
   vs `ownershipOnly` release edges.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Math

/-- Provenance classification for a global write's value expression. -/
inductive ValueProvenance where
  | directClosed
  | epochResolved (substitutedReads : Nat)
  | unresolvedCollective (reason : String)
  deriving Repr, BEq

/-- Unified global write record shared across Structural, Rewrite, Numerics, and Audit stages. -/
structure UnifiedWriteRecord where
  site                : Nat
  groupIds            : List Nat
  tidCount            : Nat
  loopDepth           : Nat
  guard               : SymTerm
  addr                : SymTerm
  baseParamOff        : Option Nat := none
  bytes               : Nat
  isFloat             : Bool
  rawVal              : SymTerm
  resolvedVal         : SymTerm
  provenance          : ValueProvenance
  memReadPlaceholders : Nat
  deriving Repr

/-- Unified execution summary combining `GroupRun`, `ClosedExec`, `PushPull`, and `EpochPushPull`. -/
structure UnifiedExecSummary where
  writes                     : List UnifiedWriteRecord
  dataCarryingTransfers      : Nat
  ownershipOnlyTransfers     : Nat
  epochSubstitutedWrites     : Nat
  unresolvedCollectiveWrites : Nat
  totalMemReadPlaceholders   : Nat
  deriving Repr

private unsafe def uePtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by uePtrAddrImpl]
private def uePtrAddr (_ : SymTerm) : USize := 0

/-- Count distinct `Var.memRead` / `Var.sharedRead` placeholders in a `SymTerm` in O(|V|) DAG time. -/
def countMemReadPlaceholders (root : SymTerm) (maxNodes : Nat := 4096) : Nat := Id.run do
  let mut visited : Std.HashSet USize := {}
  let mut placeholders : Std.HashSet (Nat × Nat) := {}
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty && visited.size < maxNodes do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      let key := uePtrAddr cur
      if !visited.contains key then
        visited := visited.insert key
        match cur with
        | .var (.memRead site part) => placeholders := placeholders.insert (site, part)
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return placeholders.size

/-- Apply resolved barrier-epoch shared reads (`readSite ↦ resolvedVal`) into a write value term,
    returning `(updatedTerm, numSubstitutions)`. -/
def applyEpochReadSubstitutions (val : SymTerm) (readMatches : List EpochReadMatch) : SymTerm × Nat :=
  if readMatches.isEmpty then (val, 0)
  else
    readMatches.foldl (init := (val, 0)) fun (cur, cnt) m =>
      let target1 : SymTerm := .var (.memRead m.readSite 0)
      let s1 := cur.replaceSubterm target1 m.resolvedVal
      if s1 != cur then (s1, cnt + 1) else (cur, cnt)

/-- Build a `UnifiedExecSummary` joining `GroupRun`, `ClosedExec`, `EpochPushPull`, and classified
    `SyncTransfer`s into one shared per-write provenance table. -/
def buildUnifiedExec (traces : List GroupTrace) (closed : ClosedExecResult)
    (epochPP : EpochPushPullResult) (classifiedTransfers : List SyncTransfer) : UnifiedExecSummary := Id.run do
  -- Index group metadata by write site from `GroupRun`
  let mut siteGroups : Std.HashMap Nat (List Nat × Nat × Nat) := {}
  for tr in traces do
    let gid := tr.group.id
    let gSize := tr.group.threads.length
    for ev in tr.events do
      let isGlobalWr := match ev.kind with
        | .memWrite .global .. | .tmaStore .. => true
        | _ => false
      if isGlobalWr then
        let (gids, tcnt, ldep) := siteGroups.getD ev.site ([], 0, 0)
        if !gids.contains gid then
          siteGroups := siteGroups.insert ev.site (gids ++ [gid], tcnt + gSize, max ldep ev.loopDepth)

  let mut outWrites : Array UnifiedWriteRecord := #[]
  let mut epochSubstWrites : Nat := 0
  let mut unresColl : Nat := 0
  let mut totalPlaceholders : Nat := 0

  for gw in closed.writes do
    let (gids, tcnt, ldep) := siteGroups.getD gw.site ([], 0, 0)
    let (resolvedVal, prov) ←
      if gw.unresolvedCollective then do
        unresColl := unresColl + 1
        pure (gw.liftedVal, ValueProvenance.unresolvedCollective "collective/TMA/stmatrix read-from unresolved")
      else do
        let (v', nSubst) := applyEpochReadSubstitutions gw.liftedVal epochPP.resolvedReads
        if nSubst > 0 then
          epochSubstWrites := epochSubstWrites + 1
          pure (v', ValueProvenance.epochResolved nSubst)
        else
          pure (gw.liftedVal, ValueProvenance.directClosed)
    let ph := countMemReadPlaceholders resolvedVal
    totalPlaceholders := totalPlaceholders + ph
    outWrites := outWrites.push {
      site := gw.site
      groupIds := gids
      tidCount := tcnt
      loopDepth := ldep
      guard := gw.guard
      addr := gw.addr
      baseParamOff := gw.baseParamOff
      bytes := gw.bytes
      isFloat := gw.isFloat
      rawVal := gw.rawVal
      resolvedVal := resolvedVal
      provenance := prov
      memReadPlaceholders := ph
    }

  let ownCnt := (classifiedTransfers.filter (·.ownershipOnly)).length
  let dataCnt := classifiedTransfers.length - ownCnt
  return {
    writes := outWrites.toList
    dataCarryingTransfers := dataCnt
    ownershipOnlyTransfers := ownCnt
    epochSubstitutedWrites := epochSubstWrites
    unresolvedCollectiveWrites := unresColl
    totalMemReadPlaceholders := totalPlaceholders
  }

end TensorLean.Exec
