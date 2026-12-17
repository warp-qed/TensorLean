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
          else
            let s1 := writeVal.replaceSubterm wIdx rIdx
            -- Also unify equivalent warp-id forms (`tid >> 5` ↔ `tid / 32`) when `wIdx` is a warp index
            let isWarpIdx : Bool :=
              match wIdx with
              | .app2 (.shr _) (.var .tid) (.const 5)
              | .app2 (.shr _) (.var (.sreg .tidX)) (.const 5)
              | .app2 (.zbin .ediv _) (.var .tid) (.const 32)
              | .app2 (.zbin .ediv _) (.var (.sreg .tidX)) (.const 32) => true
              | _ => false
            if isWarpIdx then
              let s2 := s1.replaceSubterm (SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const 32)) rIdx
              s2.replaceSubterm (SymTerm.mk2 (.zbin .ediv .int) (.var (.sreg .tidX)) (.const 32)) rIdx
            else s1
        some (specialized, "affine_unify")
      else none
    | _, _ => none

/-- Strip integer width/sign conversions (`cvt`, `cvtData`). -/
private partial def epStripCvt : SymTerm → SymTerm
  | .app1 (.cvt _ _ _ _ _) a => epStripCvt a
  | .app1 (.cvtData _ _ _ _ _ _) a => epStripCvt a
  | t => t

/-- Flatten an integer additive chain (including `madLo` and 2's-complement negative constants)
    into `(nonConstTerms, constSum)`. -/
private partial def epFlattenAdd (t : SymTerm) : List SymTerm × Int :=
  match epStripCvt t with
  | .const c =>
    -- Normalize 32-bit unsigned negative offsets like `4294967288 = -8`
    let cSigned := if c ≥ 2147483648 && c < 4294967296 then c - 4294967296 else c
    ([], cSigned)
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
    let (ta, ca) := epFlattenAdd a
    let (tb, cb) := epFlattenAdd b
    (ta ++ tb, ca + cb)
  | .app3 (.madLo ty) a b c =>
    let (tc, cc) := epFlattenAdd c
    (SymTerm.mk2 (.ibin .mulLo ty) (epStripCvt a) (epStripCvt b) :: tc, cc)
  | other => ([other], 0)

/-- Divide a byte-offset `SymTerm` by exact element width `eb > 0` (distributing across `+`, `<<`, `*`). -/
private partial def epDivBytes (eb : Int) (t : SymTerm) : Option SymTerm :=
  if eb ≤ 1 then some (epStripCvt t)
  else
    match epStripCvt t with
    | .const c => if c % eb == 0 then some (.const (c / eb)) else none
    | .app2 (.shl _) a (.const sh) =>
      if 0 ≤ sh && sh ≤ 16 then
        let f : Int := (1 : Int) <<< sh.toNat
        if f == eb then some (epStripCvt a)
        else if f % eb == 0 then some (SymTerm.mk2 (.zbin .mul .int) (epStripCvt a) (.const (f / eb)))
        else none
      else none
    | .app2 (.mulWide _) a (.const c) | .app2 (.ibin .mulLo _) a (.const c) | .app2 (.zbin .mul _) a (.const c)
    | .app2 (.mulWide _) (.const c) a | .app2 (.ibin .mulLo _) (.const c) a | .app2 (.zbin .mul _) (.const c) a =>
      if c == eb then some (epStripCvt a)
      else if c % eb == 0 then some (SymTerm.mk2 (.zbin .mul .int) (epStripCvt a) (.const (c / eb)))
      else none
    | .app2 (.mulWide _) a b | .app2 (.ibin .mulLo _) a b | .app2 (.zbin .mul _) a b =>
      match epDivBytes eb a with
      | some a' => some (SymTerm.mk2 (.zbin .mul .int) a' (epStripCvt b))
      | none => (epDivBytes eb b).map fun b' => SymTerm.mk2 (.zbin .mul .int) (epStripCvt a) b'
    | .app2 (.ibin .add _) _ _ | .app2 (.zbin .add _) _ _ =>
      let (terms, cSum) := epFlattenAdd t
      if cSum % eb != 0 then none
      else
        let divided := terms.filterMap (epDivBytes eb)
        if divided.length != terms.length then none
        else
          let base := match divided with
            | [] => .const 0
            | x :: xs => xs.foldl (fun acc y => SymTerm.mk2 (.zbin .add .int) acc y) x
          let cDiv := cSum / eb
          if cDiv == 0 then some base
          else if base == .const 0 then some (.const cDiv)
          else some (SymTerm.mk2 (.zbin .add .int) base (.const cDiv))
    | .app3 (.madLo _) a b c =>
      let prod := SymTerm.mk2 (.zbin .mul .int) a b
      epDivBytes eb (SymTerm.mk2 (.zbin .add .int) prod c)
    | _ => none

private def epIsTid (t : SymTerm) : Bool :=
  match epStripCvt t with
  | .var .tid | .var (.sreg .tidX) => true
  | _ => false

private def epMatchTidDiv (t : SymTerm) : Option Int :=
  match epStripCvt t with
  | .app2 (.shr _) a (.const q) =>
    if epIsTid a && 1 ≤ q && q ≤ 10 then some ((1 : Int) <<< q.toNat) else none
  | .app2 (.zbin .ediv _) a (.const b) =>
    if epIsTid a && b > 1 then some b else none
  | _ => none

private def epMatchTidMod (t : SymTerm) : Option Int :=
  match epStripCvt t with
  | .app2 (.ibin .and _) a (.const m) =>
    if epIsTid a && m > 0 && (((m.toNat + 1) &&& m.toNat) == 0) then some (m + 1) else none
  | .app2 (.zbin .emod _) a (.const b) =>
    if epIsTid a && b > 1 then some b else none
  | _ => none

private def epMatchTidMul (t : SymTerm) : Option Int :=
  match epStripCvt t with
  | .app2 (.shl _) a (.const s) =>
    if epIsTid a && 0 ≤ s && s ≤ 8 then some ((1 : Int) <<< s.toNat) else none
  | .app2 (.mulWide _) a (.const k) | .app2 (.ibin .mulLo _) a (.const k) | .app2 (.zbin .mul _) a (.const k)
  | .app2 (.mulWide _) (.const k) a | .app2 (.ibin .mulLo _) (.const k) a | .app2 (.zbin .mul _) (.const k) a =>
    if epIsTid a && k > 0 then some k else none
  | other => if epIsTid other then some 1 else none

private def epMatchConstMul (t : SymTerm) : Option (SymTerm × Int) :=
  match epStripCvt t with
  | .app2 (.mulWide _) a (.const k) | .app2 (.ibin .mulLo _) a (.const k) | .app2 (.zbin .mul _) a (.const k)
  | .app2 (.mulWide _) (.const k) a | .app2 (.ibin .mulLo _) (.const k) a | .app2 (.zbin .mul _) (.const k) a =>
    if k > 0 then some (epStripCvt a, k) else none
  | .app2 (.shl _) a (.const s) =>
    if 1 ≤ s && s ≤ 10 then some (epStripCvt a, (1 : Int) <<< s.toNat) else none
  | _ => none

/-- Extract `(stride S, rowDiv B, laneStride L, lane)` from a 2D-tile shared write element offset:
    - Form 1 (compiler-folded padded tile): `(tid / B) + (tid * L) + lane` ⇒ `S = B * L + 1`
    - Form 2 (explicit 2D tile): `(tid / B) * S + (tid % B) * L + lane` (`S ≥ B * L`). -/
private def parseProducer2DTile (elemOff : SymTerm) : Option (Int × Int × Int × Int) :=
  let (terms, lane) := epFlattenAdd elemOff
  if lane < 0 then none
  else
    match terms with
    | [t1, t2] =>
      -- Form 1: `(tid / B) + (tid * L) + lane` = `(B * L + 1) * (tid / B) + (tid % B) * L + lane`
      let tryFolded (a b : SymTerm) : Option (Int × Int × Int × Int) := do
        let bVal ← epMatchTidDiv a
        let lVal ← epMatchTidMul b
        if lane < lVal then some (bVal * lVal + 1, bVal, lVal, lane) else none
      -- Form 2: `(tid / B) * S + (tid % B) * L + lane`
      let tryExplicit (a b : SymTerm) : Option (Int × Int × Int × Int) := do
        let (rowInner, sVal) ← epMatchConstMul a
        let bVal ← epMatchTidDiv rowInner
        let (bVal2, lVal) ←
          match epMatchConstMul b with
          | some (colInner, lv) => (epMatchTidMod colInner).map (·, lv)
          | none => (epMatchTidMod b).map (·, 1)
        if bVal == bVal2 && sVal ≥ bVal * lVal && lane < lVal then
          some (sVal, bVal, lVal, lane)
        else none
      tryFolded t1 t2 <|> tryFolded t2 t1 <|> tryExplicit t1 t2 <|> tryExplicit t2 t1
    | _ => none

/-- Extract `(rRow, rCol)` from a consumer 2D shared-memory element offset `rRow * S + rCol`. -/
private def parseConsumer2DTile (sVal : Int) (elemOff : SymTerm) : Option (SymTerm × SymTerm) :=
  let (terms, cSum) := epFlattenAdd elemOff
  let rowMatches := terms.filterMap fun t =>
    match epMatchConstMul t with
    | some (inner, k) => if k == sVal then some inner else none
    | none => none
  match rowMatches with
  | [rRow] =>
    let colTerms := terms.filter fun t =>
      match epMatchConstMul t with
      | some (_, k) => k != sVal
      | none => true
    let colBase := match colTerms with
      | [] => .const 0
      | x :: xs => xs.foldl (fun acc y => SymTerm.mk2 (.zbin .add .int) acc y) x
    let rCol :=
      if cSum == 0 then colBase
      else if colBase == .const 0 then .const cSum
      else SymTerm.mk2 (.zbin .add .int) colBase (.const cSum)
    some (rRow, rCol)
  | _ => none

/-- Split a global address `paramBase + byteOff` into `(paramTerm, byteOff)` for generic 2D-tile unification. -/
private partial def epSplitGlobalBase (a : SymTerm) : Option (SymTerm × SymTerm) :=
  let (terms, cSum) := epFlattenAdd a
  let isParamBase : SymTerm → Bool
    | .var (.param _ .w64) => true
    | _ => false
  match terms.find? isParamBase with
  | none => none
  | some pBase =>
    let rest := terms.filter (· != pBase)
    let offBase := match rest with
      | [] => .const 0
      | x :: xs => xs.foldl (fun acc y => SymTerm.mk2 (.zbin .add .int) acc y) x
    let byteOff :=
      if cSum == 0 then offBase
      else if offBase == .const 0 then .const cSum
      else SymTerm.mk2 (.zbin .add .int) offBase (.const cSum)
    some (pBase, byteOff)

/-- Generic 2D-tile shared-memory Epoch Push-Pull unification (`unifyEpoch2DTile`):
    When `L` producer writes cover lanes `0 .. L-1` of a 2D shared tile with stride `S` and row
    grouping `B` (`smem[S * (tid / B) + (tid % B) * L + lane] := initCell(base + (rest + tid * L + lane) * eb)`),
    and a consumer reads `smem[S * rRow + rCol]` after `bar.sync`, uniquely solves for
    `tid_prod = rRow * B + rCol / L`, `lane = rCol % L`, yielding `tid_prod * L + lane = rRow * (B * L) + rCol`
    and resolving the read to `initCell(base + (rest + rRow * (B * L) + rCol) * eb)`! -/
def unifyEpoch2DTile (cands : List EpochWrite) (readAddr : SymTerm) (readBytes : Nat) :
    Option (EpochWrite × SymTerm × String) := Id.run do
  let eb : Int := readBytes
  if eb ≤ 0 then return none
  let some rElem := epDivBytes eb readAddr | return none
  -- Parse every candidate producer write into `(S, B, L, lane, w)`
  let parsed := cands.filterMap fun w =>
    if w.bytes != readBytes then none
    else
      match epDivBytes eb w.addr with
      | none => none
      | some wElem =>
        (parseProducer2DTile wElem).map fun (sVal, bVal, lVal, lane) => (sVal, bVal, lVal, lane, w)
  -- Try each distinct `(S, B, L)` tile geometry present in producer writes
  let geoms := (parsed.map fun (s, b, l, _, _) => (s, b, l)).eraseDups
  for (sVal, bVal, lVal) in geoms do
    match parseConsumer2DTile sVal rElem with
    | none => pure ()
    | some (rRow, rCol) =>
      -- Collect latest-epoch producer write for each lane `0 .. L-1`
      let mut laneWrites : Array (Option EpochWrite) := Array.replicate lVal.toNat none
      for (s', b', l', lane, w) in parsed do
        if s' == sVal && b' == bVal && l' == lVal && 0 ≤ lane && lane < lVal then
          let idx := lane.toNat
          let replace := match laneWrites[idx]! with
            | none => true
            | some prev => w.epoch ≥ prev.epoch
          if replace then laneWrites := laneWrites.set! idx (some w)
      if laneWrites.all (·.isSome) then
        -- Extract uniform `initCell cellW (pBase + (rest + tid * L + lane) * eb)` template across all `L` lanes!
        let mut tmpl? : Option (Width × SymTerm × List SymTerm × Int) := none
        let mut allUniform := true
        for laneIdx in List.range lVal.toNat do
          match laneWrites[laneIdx]? with
          | some (some w) =>
            match w.val with
            | .app1 (.initCell cellW) gAddr =>
              if (cellW.bytes : Int) != eb then
                allUniform := false
              else
                match epSplitGlobalBase gAddr with
                | none => allUniform := false
                | some (pBase, byteOff) =>
                  match epDivBytes eb byteOff with
                  | none => allUniform := false
                  | some elemOff =>
                    let (eTerms, eConst) := epFlattenAdd elemOff
                    -- Remove ONE `tid * L` term and subtract `laneIdx` from `eConst`
                    let rec removeOneTidMul : List SymTerm → Option (List SymTerm)
                      | [] => none
                      | x :: xs =>
                        if epMatchTidMul x == some lVal then some xs
                        else (removeOneTidMul xs).map (x :: ·)
                    match removeOneTidMul eTerms with
                    | none => allUniform := false
                    | some restTerms =>
                      let restNoTid := restTerms.all fun rt =>
                        !(rt.mentions fun | .tid | .sreg .tidX => true | _ => false)
                      let restConst := eConst - (laneIdx : Int)
                      if !restNoTid then allUniform := false
                      else
                        match tmpl? with
                        | none => tmpl? := some (cellW, pBase, restTerms, restConst)
                        | some (cw0, pb0, rt0, rc0) =>
                          if cw0 != cellW || pb0 != pBase || rt0 != restTerms || rc0 != restConst then
                            allUniform := false
            | _ => allUniform := false
          | _ => allUniform := false
        if allUniform then
          if let some (cellW, pBase, restTerms, restConst) := tmpl? then
            let linearTile := SymTerm.mk2 (.zbin .add .int)
              (SymTerm.mk2 (.zbin .mul .int) rRow (.const (bVal * lVal))) rCol
            let fullTerms := restTerms ++ [linearTile]
            let elemSum := match fullTerms with
              | [] => .const restConst
              | x :: xs =>
                let base := xs.foldl (fun acc y => SymTerm.mk2 (.zbin .add .int) acc y) x
                if restConst == 0 then base else SymTerm.mk2 (.zbin .add .int) base (.const restConst)
            let fullByteOff := SymTerm.mk2 (.zbin .mul .int) elemSum (.const eb)
            let resolvedAddr := SymTerm.mk2 (.zbin .add .int) pBase fullByteOff
            let resolvedVal := SymTerm.mk1 (.initCell cellW) resolvedAddr
            if let some (some w0) := laneWrites[0]? then
              return some (w0, resolvedVal, s!"tile2d_unify_S{sVal}_B{bVal}_L{lVal}")
  return none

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
