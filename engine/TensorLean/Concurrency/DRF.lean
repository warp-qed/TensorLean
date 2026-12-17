import Reconstruct.DlfDrf.DrfModel
import TensorLean.IR.Context
import TensorLean.Concurrency.HB
import TensorLean.Concurrency.Alias

/-!
# Data-Race Freedom Analyzer (`TensorLean.Concurrency.DRF`)

Checks Data-Race Freedom (Paper §3.2, §5.4) across all pairs of conflicting memory accesses
(at least one write, same memory space, not ordered by `hb`):
- Intra-CTA races: unordered accesses between distinct threads or thread groups.
- Cross-CTA races: accesses to `.global` memory without inter-CTA synchronization (like the FA-3
  `apply_K_contiguous` `k_cache` out-of-bounds corruption bug in Figure 1!).
- Unordered cell exemptions (Paper §5.4):
  1. Same-value concurrent writes
  2. Commutative atomic / TMA reductions
  3. Atomic read-modify-write
- Emits `AliasQuery` obligations for SMT and bridges proved DRF results to `Reconstruct.DlfDrf.DrfModel`.
-/

namespace TensorLean.Concurrency

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR

/-- Classification of a candidate conflicting access pair. -/
inductive RaceVerdict where
  | orderedByHB
  | exemptUnordered (kind : UnorderedCellKind)
  | provablyDisjoint
  | potentialRace (query : AliasQuery)
  | definiteRace (e1Id e2Id : Nat) (reason : String)
  deriving Repr

/-- Full DRF analysis report for a kernel. -/
structure DRFReport where
  checkedPairs   : Nat
  definiteRaces  : List (Nat × Nat × String)
  smtObligations : List AliasQuery
  deriving Repr

def DRFReport.isStaticallyClean (r : DRFReport) : Bool :=
  r.definiteRaces.isEmpty && r.smtObligations.isEmpty

private def extractMemInfo (e : SymEvent) : Option (Space × SymTerm × Nat × Bool × Option SymTerm × Option AtomOp) :=
  match e.kind with
  | .memRead sp addr bytes _ _ => some (sp, addr, bytes, false, none, none)
  | .memWrite sp addr bytes val _ _ => some (sp, addr, bytes, true, some val, none)
  | .memAtomic sp op addr bytes _ => some (sp, addr, bytes, true, none, some op)
  | _ => none

private def matchUnorderedCell (cells : List UnorderedCell) (sp : Space) (addr : SymTerm)
    (v₁ v₂ : Option SymTerm) (op₁ op₂ : Option AtomOp) : Option UnorderedCellKind :=
  match cells.find? fun c => c.space == sp && c.base == addr with
  | some c => some c.kind
  | none =>
    match op₁, op₂ with
    | some o₁, some o₂ =>
      if o₁ == o₂ && o₁.isCommutative then some (.atomicReduction o₁)
      else some (.atomicRmw o₁)
    | _, _ =>
      match v₁, v₂ with
      | some a, some b => if a == b then some .sameValue else none
      | _, _ => none

/-- Analyze all unordered memory-access pairs in `g` for potential data races using `HBReachIndex`.
    Deduplicates identical `(groupId, site, isWrite)` access records and bounds BFS cost on very large kernels. -/
def checkDRF (ctx : AnalysisCtx) (g : HBGraph) : DRFReport := Id.run do
  let idx := g.buildReachIndex
  let mut seen : Std.HashSet (Nat × Nat × Bool) := {}
  let mut memArr : Array (SymEvent × Space × SymTerm × Nat × Bool × Option SymTerm × Option AtomOp) := #[]
  for ev in g.events do
    if let some info := extractMemInfo ev then
      let key := (ev.groupId, ev.site, info.2.2.2.1)
      if !seen.contains key then
        seen := seen.insert key
        memArr := memArr.push (ev, info)
  let mut checked : Nat := 0
  let mut definite : Array (Nat × Nat × String) := #[]
  let mut queries : Array AliasQuery := #[]
  -- Precompute reachability only for write-involving events when graph is moderate; otherwise fast PO check
  let useFullBfs := idx.hasSyncEdges && memArr.size ≤ 256
  for i in [0:memArr.size] do
    if let some (e₁, sp₁, a₁, b₁, w₁, v₁, op₁) := memArr[i]? then
      for j in [i:memArr.size] do
        if let some (e₂, sp₂, a₂, b₂, w₂, v₂, op₂) := memArr[j]? then
          if sp₁ == sp₂ && (w₁ || w₂) then
            let sameEv := i == j
            let ordered :=
              if sameEv then false
              else if useFullBfs then idx.reaches e₁.id e₂.id || idx.reaches e₂.id e₁.id
              else
                match idx.groupPos[e₁.id]?, idx.groupPos[e₂.id]? with
                | some (g1, p1), some (g2, p2) => g1 == g2 && p1 != p2
                | _, _ => false
            if !ordered then
              checked := checked + 1
              match matchUnorderedCell ctx.unorderedCells sp₁ a₁ v₁ v₂ op₁ op₂ with
              | some _ => pure ()
              | none =>
                let status : AliasStatus := checkAliasFast a₁ b₁ a₂ b₂ true
                match status with
                | .disjoint => pure ()
                | .mustAlias =>
                  definite := definite.push (e₁.id, e₂.id, s!"Unordered conflicting {repr sp₁} accesses at identical address")
                | .needsSmt =>
                  if queries.size < 4096 then
                    queries := queries.push {
                      event1Id := e₁.id
                      event2Id := e₂.id
                      space := sp₁
                      addr1 := a₁
                      bytes1 := b₁
                      guard1 := e₁.guard
                      addr2 := a₂
                      bytes2 := b₂
                      guard2 := e₂.guard
                      crossThread := true
                    }
  pure { checkedPairs := checked, definiteRaces := definite.toList, smtObligations := queries.toList }

end TensorLean.Concurrency
