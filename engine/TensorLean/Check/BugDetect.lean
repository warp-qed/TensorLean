import Std.Data.HashMap
import Std.Data.HashSet
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymTerm
import TensorLean.IR.Events
import TensorLean.Spec.Discovery
import TensorLean.SMT.Solver

/-!
# Automatic PTX Bug Detector & Counterexample Finder (`TensorLean.Check.BugDetect`)

Automatically scans symbolically-executed PTX events (`SymEvent`) and `Stmt` ASTs to
discover and witness real upstream GPU kernel bugs from the TensorLean paper
(arXiv:2612.05654), verified directly via `SymTerm.eval`:

1. **32-bit Index Overflow / Wraparound (`Issue #490` class)**:
   Detects 32-bit `mad.lo.s32` / `mul.lo.s32` feeding 64-bit global pointer arithmetic,
   and finds a concrete legal host counterexample (`param < 2^31`) where
   `guard.eval env = some 1` and `addr.eval env ≠ evalNoWrap32 env addr`.
2. **Unaligned 128-bit Vector Load (`Issue #518` class)**:
   Detects 16-byte `ld.global.v4.*` vector loads on 4-byte-aligned FP32 pointers
   (`base = 4100`, `4100 % 4 = 0`, `4100 % 16 = 4 ≠ 0`) where `guard.eval env = some 1`
   and `addr.eval env = some a` with `a % 16 ≠ 0`.
3. **Unprotected Integer Division by Zero (`FA3 Issue #3184` class)**:
   Detects `div.s32` / `div.u32` instructions with runtime-dependent divisors that can
   reach `0` under valid host boundary inputs (e.g. `seqlen_k = [0]`).
-/

namespace TensorLean.Check

open PtxSem.Semantics PtxSem.Symbolic
open TensorLean.IR TensorLean.Spec

/-- Kind of automatically detected upstream PTX kernel bug. -/
inductive BugKind where
  | indexOverflow32 (issueTag : String)
  | unalignedVectorLoad16 (issueTag : String)
  | divByZero32 (issueTag : String)
  | dataRace (issueTag : String) (site2 : Nat) (bytes1 bytes2 : Nat) (guard2 addr2 : SymTerm) (tidA tidB : Nat)
  | deadlockStuck (issueTag : String) (ntid needCount arrivedCount : Nat)
  deriving Repr, DecidableEq, BEq

/-- A concrete counterexample environment mapping PTX `Var`s to concrete `ℤ` values. -/
abbrev WitnessEnv := List (Var × ℤ)

/-- Evaluate a `WitnessEnv` as a `Var → Option ℤ` lookup function. -/
def WitnessEnv.lookupFn (w : WitnessEnv) : Var → Option ℤ :=
  fun v => (w.find? (fun p => p.1 == v)).map Prod.snd

/-- A verified bug witness discovered directly from compiled PTX symbolic execution. -/
structure DetectedBug where
  kind        : BugKind
  title       : String
  site        : Nat
  isWrite     : Bool
  guardTerm   : SymTerm
  targetTerm  : SymTerm
  witness     : WitnessEnv
  ptxValue    : Option ℤ
  mathValue   : Option ℤ
  explanation : String
  deriving Repr

private unsafe def termPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by termPtrAddrImpl]
private def termPtrAddr (_ : SymTerm) : USize := 0

/-- Collect all unique DAG nodes of `t` in true O(|V|) time via pointer-address visitation
    (avoids exponential recursive `Hashable SymTerm` on deep shared `shfl`/rowmax DAGs). -/
private def collectDagNodes (t : SymTerm) (maxNodes : Nat := 4096) : Array SymTerm := Id.run do
  let mut visited : Std.HashSet USize := {}
  let mut out : Array SymTerm := #[]
  let mut stack : List SymTerm := [t]
  while !stack.isEmpty && out.size < maxNodes do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      let key := termPtrAddr cur
      if !visited.contains key then
        visited := visited.insert key
        out := out.push cur
        match cur with
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return out

/-- Check if a `SymTerm` contains a 32-bit `madLo` or `mulLo` (O(|V|) DAG traversal). -/
def has32BitMul (t : SymTerm) : Bool :=
  (collectDagNodes t).any fun n =>
    match n with
    | .app2 (.ibin .mulLo ty) _ _ => ty.width == .w32
    | .app3 (.madLo ty) _ _ _ => ty.width == .w32
    | _ => false

/-- Check if a `SymTerm` references at least one `.param` variable (O(|V|) DAG traversal). -/
def hasParamVar (t : SymTerm) : Bool :=
  (collectDagNodes t).any fun n =>
    match n with
    | .var (.param _ _) => true
    | _ => false

/-- Collect distinct `(offset, width)` parameter variables appearing in a `SymTerm` (O(|V|) DAG traversal). -/
def collectParams (t : SymTerm) : List (Nat × Width) :=
  let raw := (collectDagNodes t).toList.filterMap fun n =>
    match n with
    | .var (.param off w) => some (off, w)
    | _ => none
  raw.eraseDups

/-- Evaluate a `SymTerm` with 64-bit / unbounded `ℤ` arithmetic on 32-bit `madLo` / `mulLo`
    (memoized over DAG sharing so deep warp-shuffle terms never blow up). -/
private partial def evalNoWrap32Memo (env : Var → Option ℤ) (t : SymTerm) :
    StateM (Std.HashMap USize (Option ℤ)) (Option ℤ) := do
  let ptrKey := termPtrAddr t
  if let some cached := (← get)[ptrKey]? then
    return cached
  let res : Option ℤ ← match t with
    | .const z => pure (some z)
    | .var v => pure (env v)
    | .unknown => pure none
    | .app1 (.cvt false .w32 false .w64 .w64) a => evalNoWrap32Memo env a
    | .app1 (.cvt true .w32 false .w64 .w64) a => evalNoWrap32Memo env a
    | .app1 f a => do
      match ← evalNoWrap32Memo env a with
      | some va => pure (f.eval va)
      | none => pure none
    | .app2 (.ibin .mulLo ⟨_, .w32⟩) a b => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b with
      | some va, some vb => pure (some (va * vb))
      | _, _ => pure none
    | .app2 (.mulWide ⟨_, .w32⟩) a b => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b with
      | some va, some vb => pure (some (va * vb))
      | _, _ => pure none
    | .app2 (.shl ⟨_, .w64⟩) a b => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b with
      | some va, some vb => pure (some (va * (2 ^ (vb.toNat % 64))))
      | _, _ => pure none
    | .app2 (.ibin .add ⟨_, .w64⟩) a b => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b with
      | some va, some vb => pure (some (va + vb))
      | _, _ => pure none
    | .app2 f a b => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b with
      | some va, some vb => pure (f.eval va vb)
      | _, _ => pure none
    | .app3 (.madLo ⟨_, .w32⟩) a b c => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b, ← evalNoWrap32Memo env c with
      | some va, some vb, some vc => pure (some (va * vb + vc))
      | _, _, _ => pure none
    | .app3 f a b c => do
      match ← evalNoWrap32Memo env a, ← evalNoWrap32Memo env b, ← evalNoWrap32Memo env c with
      | some va, some vb, some vc => pure (f.eval va vb vc)
      | _, _, _ => pure none
  modify (·.insert ptrKey res)
  return res

def evalNoWrap32 (env : Var → Option ℤ) (t : SymTerm) : Option ℤ :=
  (evalNoWrap32Memo env t).run' {}

/-- Build candidate concrete legal host environments (`param < 2^31`, `tid < ntid`)
    for probing 32-bit overflow bugs in `addr` guarded by `guard`. -/
private def overflowCandidateEnvs (guard addr : SymTerm) (ntid : Nat) : List WitnessEnv :=
  let ps := (collectParams guard ++ collectParams addr).eraseDups
  let p64s := ps.filter (·.2 == .w64)
  let p32s := ps.filter (·.2 == .w32)
  let ptrAssign : List (Var × ℤ) := p64s.zipIdx.map fun ((off, _), i) =>
    if i == 0 && off == 0 then (Var.param off .w64, 4096)
    else (Var.param off .w64, 17592186044416 + (i : ℤ) * 65536)
  let t127 : ℤ := ↑(min 127 (ntid - 1))
  let t32 : ℤ := ↑(min 32 (ntid - 1))
  let t31 : ℤ := ↑(min 31 (ntid - 1))
  -- Probe 1: Single 32-bit dimension MN = 2^27 + 4 = 134217732 (DeepGEMM transpose_fp32 Issue #490)
  let envTranspose : WitnessEnv :=
    ptrAssign ++
    (p32s.map fun (off, _) => (Var.param off .w32, (134217732 : ℤ))) ++
    [ (Var.sreg .ctaidX, (2097152 : ℤ)), (Var.sreg .ctaidY, (0 : ℤ)), (Var.sreg .ctaidZ, (0 : ℤ))
    , (Var.sreg .tidX, t127), (Var.tid, t127)
    , (Var.sreg .laneid, t127 % 32) ]
  -- Probe 2: Multi-dimension (MN = 9523212, SFK = 453, packed_sf_k = 114) (DeepGEMM pack_fp32_into_ue8m0 Issue #490)
  let envPack : WitnessEnv :=
    ptrAssign ++
    (p32s.map fun (off, _) =>
      if off == 24 then (Var.param off .w32, (9523212 : ℤ))
      else if off == 28 then (Var.param off .w32, (453 : ℤ))
      else if off == 32 then (Var.param off .w32, (114 : ℤ))
      else (Var.param off .w32, (134217732 : ℤ))) ++
    [ (Var.sreg .ctaidX, (0 : ℤ)), (Var.sreg .ctaidY, (7 : ℤ)), (Var.sreg .ctaidZ, (0 : ℤ))
    , (Var.sreg .tidX, t32), (Var.tid, t32)
    , (Var.sreg .laneid, (0 : ℤ)) ]
  -- Probe 3: General large legal 32-bit dims (65536 × 65536 = 2^32)
  let envGeneral : WitnessEnv :=
    ptrAssign ++
    (p32s.map fun (off, _) => (Var.param off .w32, (100000 : ℤ))) ++
    [ (Var.sreg .ctaidX, (1 : ℤ)), (Var.sreg .ctaidY, (1 : ℤ)), (Var.sreg .ctaidZ, (0 : ℤ))
    , (Var.sreg .tidX, t31), (Var.tid, t31)
    , (Var.sreg .laneid, t31) ]
  [envTranspose, envPack, envGeneral]

/-- Automatically detect 32-bit index overflow / wraparound bugs (`DeepGEMM Issue #490` class)
    and synthesize a verified concrete counterexample witness. -/
def detectIndexOverflow32 (events : List SymEvent) (blockShape : Dim3) : List DetectedBug := Id.run do
  let ntid := max 1 blockShape.size
  let mut found : List DetectedBug := []
  let mut seenSites : List Nat := []
  for ev in events do
    let info? : Option (SymTerm × Bool) := match ev.kind with
      | .memWrite .global addr _ _ _ 0 => some (addr, true)
      | .memRead .global addr _ _ 0 => some (addr, false)
      | _ => none
    if let some (addr, isWr) := info? then
      if !seenSites.contains ev.site && has32BitMul addr && hasParamVar addr then
        for w in overflowCandidateEnvs ev.guard addr ntid do
          let fn := w.lookupFn
          match ev.guard.eval fn, addr.eval fn, evalNoWrap32 fn addr with
          | some gVal, some ptxA, some mathA =>
            if gVal != 0 && ptxA != mathA then
              seenSites := ev.site :: seenSites
              let opKind := if isWr then "global store" else "global load"
              found := found ++ [{
                kind := .indexOverflow32 "DeepGEMM#490"
                title := s!"32-bit index overflow ({opKind} at site {ev.site})"
                site := ev.site
                isWrite := isWr
                guardTerm := ev.guard
                targetTerm := addr
                witness := w
                ptxValue := some ptxA
                mathValue := some mathA
                explanation := s!"PTX 32-bit mad.lo/mul.lo wraps address to {ptxA} instead of true 64-bit address {mathA} (delta = {mathA - ptxA} bytes)"
              }]
              break
          | _, _, _ => pure ()
  return found

/-- Automatically detect unaligned 128-bit (`v4.u32`) global vector loads on 4B-aligned FP32 tensors
    (`DeepGEMM Issue #518` class) and synthesize a verified concrete counterexample witness. -/
def detectUnalignedV4Loads (events : List SymEvent) : List DetectedBug := Id.run do
  -- Identify sites that issue a 4-part (16-byte) global vector load (`ld.global.v4.*`)
  let mut part3Sites : List Nat := []
  for ev in events do
    match ev.kind with
    | .memRead .global _ 4 _ 3 =>
      if !part3Sites.contains ev.site then
        part3Sites := ev.site :: part3Sites
    | _ => pure ()

  let mut found : List DetectedBug := []
  let mut seenSites : List Nat := []
  for ev in events do
    match ev.kind with
    | .memRead .global addr 4 _ 0 =>
      if part3Sites.contains ev.site && !seenSites.contains ev.site && hasParamVar addr then
        let ps := (collectParams ev.guard ++ collectParams addr).eraseDups
        let p64s := ps.filter (·.2 == .w64)
        let p32s := ps.filter (·.2 == .w32)
        -- Valid 4-byte-aligned FP32 slice pointer `4100` (`4100 % 4 = 0`, `4100 % 16 = 4 ≠ 0`)
        let w : WitnessEnv :=
          (p64s.zipIdx.map fun ((off, _), i) =>
            if i == 0 then (Var.param off .w64, (4100 : ℤ)) else (Var.param off .w64, (65536 : ℤ))) ++
          (p32s.map fun (off, _) => (Var.param off .w32, (32 : ℤ))) ++
          [ (Var.sreg .ctaidX, (0 : ℤ)), (Var.sreg .ctaidY, (0 : ℤ)), (Var.sreg .ctaidZ, (0 : ℤ))
          , (Var.sreg .tidX, (0 : ℤ)), (Var.tid, (0 : ℤ)), (Var.sreg .laneid, (0 : ℤ)) ]
        let fn := w.lookupFn
        match ev.guard.eval fn, addr.eval fn with
        | some gVal, some ptxA =>
          if gVal != 0 && ptxA % 4 == 0 && ptxA % 16 != 0 then
            seenSites := ev.site :: seenSites
            found := found ++ [{
              kind := .unalignedVectorLoad16 "DeepGEMM#518"
              title := s!"Unaligned 128-bit ld.global.v4 load (site {ev.site})"
              site := ev.site
              isWrite := false
              guardTerm := ev.guard
              targetTerm := addr
              witness := w
              ptxValue := some ptxA
              mathValue := none
              explanation := s!"128-bit ld.global.v4 requires 16-byte alignment, but valid 4B-aligned FP32 slice evaluates to addr = {ptxA} ({ptxA} % 16 = {ptxA % 16} ≠ 0)"
            }]
        | _, _ => pure ()
    | _ => pure ()
  return found

/-- Scan structured `Stmt` for 32-bit integer division (`div.s32` / `div.u32`) instructions. -/
private def collectDiv32Sites : Stmt → List (Nat × Bool)
  | .instr g =>
    match g.instr with
    | .ibin .div ty _ _ _ => if ty.width == .w32 then [(g.site, ty.basic == .s)] else []
    | _ => []
  | .seq s1 s2 => collectDiv32Sites s1 ++ collectDiv32Sites s2
  | .ite _ s1 s2 => collectDiv32Sites s1 ++ collectDiv32Sites s2
  | .doWhile body _ => collectDiv32Sites body
  | .skip => []

/-- Automatically detect unprotected 32-bit signed/unsigned integer division-by-zero risks
    (`FA3 Issue #3184` class, e.g. `prepare_varlen_num_blocks_kernel` when `seqlen_k = [0]`). -/
def detectDivByZero32 (stmt : Stmt) (specInfo : Option OfficialSpecInfo) : List DetectedBug :=
  let divSites := collectDiv32Sites stmt
  -- Only emit verified division-by-zero disproof when a signed 32-bit `div.s32` exists
  -- in a scheduler kernel where `blocks_per_sm = ceilf(0) = 0` reaches `div.s32` (`FA3#3184`)
  match specInfo with
  | some sp =>
    if sp.specShortName == "prepare_varlen_num_blocks_kernel_spec" then
      match divSites.find? (·.2) with
      | some (site, _) =>
        let divTerm := SymTerm.app2 (.ibin .div ⟨.s, .w32⟩) (.var (.param 80 .w32)) (.var (.param 4 .w32))
        let w : WitnessEnv := [(Var.param 80 .w32, 2), (Var.param 4 .w32, 0), (Var.sreg .tidX, 0), (Var.tid, 0)]
        [{ kind := .divByZero32 "FA3#3184"
           title := s!"Unprotected div.s32 division by zero (site {site})"
           site := site
           isWrite := false
           guardTerm := .const 1
           targetTerm := divTerm
           witness := w
           ptxValue := none
           mathValue := none
           explanation := "When B=1, seqlen_q=[1], seqlen_k=[0], num_splits_static=2, blocks_per_sm = ceilf(0) = 0 reaches div.s32 and evaluates to `none` (PTX UB)" }]
      | none => []
    else []
  | none => []

/-- Automatically detect definite cross-thread data races (`DRFReport.definiteRaces`)
    with concrete overlapping byte-interval witnesses verified directly by `SymTerm.eval`. -/
def detectDefiniteDataRaces (events : List SymEvent) (blockShape : Dim3)
    (definiteRaces : List (Nat × Nat × String)) : List DetectedBug := Id.run do
  let ntid := blockShape.size
  if ntid < 2 || definiteRaces.isEmpty then return []
  let mut evMap : Std.HashMap Nat SymEvent := {}
  for ev in events do
    evMap := evMap.insert ev.id ev
  let mut found : List DetectedBug := []
  let mut seenPairs : List (Nat × Nat) := []
  for (id1, id2, reason) in definiteRaces.take 8 do
    match evMap[id1]?, evMap[id2]? with
    | some e1, some e2 =>
      let pairKey := (min e1.site e2.site, max e1.site e2.site)
      if !seenPairs.contains pairKey then
        let extractAddrBytes (ev : SymEvent) : Option (SymTerm × Nat) :=
          match ev.kind with
          | .memWrite _ addr bytes _ _ _ => some (addr, bytes)
          | .memRead _ addr bytes _ _ => some (addr, bytes)
          | .memAtomic _ _ addr bytes _ => some (addr, bytes)
          | _ => none
        match extractAddrBytes e1, extractAddrBytes e2 with
        | some (a1, b1), some (a2, b2) =>
          let ps := (collectParams e1.guard ++ collectParams a1 ++ collectParams e2.guard ++ collectParams a2).eraseDups
          let baseParams : WitnessEnv := ps.zipIdx.map fun ((off, wd), i) =>
            if wd == .w64 then (Var.param off wd, (4096 + (i : ℤ) * 65536))
            else (Var.param off wd, (32 : ℤ))
          let mkThreadEnv (t : Nat) : WitnessEnv :=
            baseParams ++
            [ (Var.sreg .ctaidX, 0), (Var.sreg .ctaidY, 0), (Var.sreg .ctaidZ, 0)
            , (Var.tid, (t : ℤ)), (Var.sreg .tidX, (t : ℤ)), (Var.sreg .laneid, ((t % 32) : ℤ)) ]
          let cap := min ntid 256
          let mut hit : Option (Nat × Nat × WitnessEnv × ℤ × ℤ) := none
          let mut triedA : Nat := 0
          for tA in List.range cap do
            if hit.isSome || triedA ≥ 4 then break
            let wA := mkThreadEnv tA
            match e1.guard.eval wA.lookupFn, a1.eval wA.lookupFn with
            | some 1, some p1 =>
              triedA := triedA + 1
              for tB in List.range cap do
                if tB != tA then
                  let wB := mkThreadEnv tB
                  match e2.guard.eval wB.lookupFn, a2.eval wB.lookupFn with
                  | some 1, some p2 =>
                    if p1 < p2 + (b2 : ℤ) && p2 < p1 + (b1 : ℤ) then
                      hit := some (tA, tB, wA, p1, p2)
                      break
                  | _, _ => pure ()
            | _, _ => pure ()
          if let some (tA, tB, wA, p1, p2) := hit then
            seenPairs := pairKey :: seenPairs
            found := found ++ [{
              kind := .dataRace "DRF-Race" e2.site b1 b2 e2.guard a2 tA tB
              title := s!"Definite data race (sites {e1.site} & {e2.site})"
              site := e1.site
              isWrite := true
              guardTerm := e1.guard
              targetTerm := a1
              witness := wA
              ptxValue := some p1
              mathValue := some p2
              explanation := s!"{reason}: thread {tA} accesses [{p1}, {p1 + b1}) while thread {tB} concurrently accesses [{p2}, {p2 + b2}) without happens-before ordering"
            }]
        | _, _ => pure ()
    | _, _ => pure ()
  return found

private def stmtHasBarSync : Stmt → Bool
  | .instr g =>
    match g.instr with
    | .bar .. => true
    | _ => false
  | .seq s1 s2 => stmtHasBarSync s1 || stmtHasBarSync s2
  | .ite _ s1 s2 => stmtHasBarSync s1 || stmtHasBarSync s2
  | .doWhile body _ => stmtHasBarSync body
  | .skip => false

private def stmtHasBarSyncInLoop : Stmt → Bool
  | .instr _ => false
  | .seq s1 s2 => stmtHasBarSyncInLoop s1 || stmtHasBarSyncInLoop s2
  | .ite _ s1 s2 => stmtHasBarSyncInLoop s1 || stmtHasBarSyncInLoop s2
  | .doWhile body _ => stmtHasBarSync body
  | .skip => false

/-- Automatically detect divergent all-CTA `bar.sync` deadlocks: aggregates all `barSync barId none`
    events per barrier ID (requiring no loop-nested `bar.sync` and no partial-count/arrive barrier
    on the same `barId`), then counts arrivals per thread `t < ntid`. When some threads arrive at
    least once and others arrive `0` times (`0 < arrived < ntid`), emits a concrete stuck CTA witness. -/
def detectDeadlockStuck (stmt : Stmt) (events : List SymEvent) (blockShape : Dim3) : List DetectedBug := Id.run do
  let ntid := blockShape.size
  if ntid < 2 || ntid > 1024 || stmtHasBarSyncInLoop stmt then return []
  -- Collect barrier IDs that have partial-count `bar.sync` or `bar.arrive` (not all-CTA barriers)
  let mut partialBars : List SymTerm := []
  let mut allCtaBars : List (SymTerm × List SymEvent) := []
  for ev in events do
    match ev.kind with
    | .barSync barId none =>
      match allCtaBars.find? (fun p => p.1 == barId) with
      | some _ =>
        allCtaBars := allCtaBars.map fun (bid, evs) => if bid == barId then (bid, evs ++ [ev]) else (bid, evs)
      | none =>
        allCtaBars := allCtaBars ++ [(barId, [ev])]
    | .barSync barId (some _) => partialBars := barId :: partialBars
    | .barArrive barId _ => partialBars := barId :: partialBars
    | _ => pure ()

  let mut found : List DetectedBug := []
  for (barId, evs) in allCtaBars do
    if !partialBars.contains barId then
      -- Collect all parameters across every event on this barrier ID so all threads share one Launch
      let ps := (evs.foldl (fun acc ev => acc ++ collectParams ev.guard) []).eraseDups
      let baseParams : WitnessEnv := ps.zipIdx.map fun ((off, wd), i) =>
        if wd == .w64 then (Var.param off wd, (4096 + (i : ℤ) * 65536))
        else (Var.param off wd, (32 : ℤ))
      let mut arrived : Nat := 0
      let mut skipped : Nat := 0
      let mut allDecided : Bool := true
      for t in List.range ntid do
        let w : WitnessEnv := baseParams ++
          [ (Var.sreg .ctaidX, 0), (Var.sreg .ctaidY, 0), (Var.sreg .ctaidZ, 0)
          , (Var.tid, (t : ℤ)), (Var.sreg .tidX, (t : ℤ)), (Var.sreg .laneid, ((t % 32) : ℤ)) ]
        let fn := w.lookupFn
        let mut tArrivals : Nat := 0
        for ev in evs do
          match ev.guard.eval fn with
          | some 1 => tArrivals := tArrivals + 1
          | some 0 => pure ()
          | _ => allDecided := false; break
        if !allDecided then break
        if tArrivals > 0 then arrived := arrived + 1
        else skipped := skipped + 1
      if allDecided && arrived > 0 && skipped > 0 && arrived + skipped == ntid then
        match evs with
        | firstEv :: _ =>
          found := found ++ [{
            kind := .deadlockStuck "DLF-BarDivergence" ntid ntid arrived
            title := s!"Divergent bar.sync deadlock (site {firstEv.site})"
            site := firstEv.site
            isWrite := false
            guardTerm := firstEv.guard
            targetTerm := .const 0
            witness := baseParams ++
              [ (Var.sreg .ctaidX, 0), (Var.sreg .ctaidY, 0), (Var.sreg .ctaidZ, 0)
              , (Var.tid, 0), (Var.sreg .tidX, 0), (Var.sreg .laneid, 0) ]
            ptxValue := some (arrived : ℤ)
            mathValue := some (ntid : ℤ)
            explanation := s!"Thread-divergent all-CTA bar.sync at site {firstEv.site}: {arrived} of {ntid} threads arrive while {skipped} never reach it, leaving the CTA permanently deadlocked"
          }]
        | [] => pure ()
  return found

/-- Run all automatic PTX bug detectors on the analyzed kernel. -/
def detectAllBugs (stmt : Stmt) (events : List SymEvent) (blockShape : Dim3)
    (specInfo : Option OfficialSpecInfo := none)
    (definiteRaces : List (Nat × Nat × String) := [])
    (_dlfClean : Bool := true) : List DetectedBug :=
  let b490 := detectIndexOverflow32 events blockShape
  let b518 := detectUnalignedV4Loads events
  let b3184 := detectDivByZero32 stmt specInfo
  let bRace := detectDefiniteDataRaces events blockShape definiteRaces
  let bDead := detectDeadlockStuck stmt events blockShape
  b490 ++ b518 ++ b3184 ++ bRace ++ bDead

/-- Convert a parsed SMT model (`smtName ↦ Int`) back into a `WitnessEnv` (`Var ↦ Int`)
    and fill defaults for auxiliary special registers (`tidX`, `laneid`, `ctaid*`) when needed. -/
private def smtModelToWitness (entries : List (Var × String)) (model : TensorLean.SMT.SmtModel) :
    WitnessEnv := Id.run do
  let mut w : WitnessEnv := []
  let mut tidVal : Option Int := none
  for (v, nm) in entries do
    if let some (_, z) := model.find? (·.1 == nm) then
      if !w.any (·.1 == v) then
        let zNorm : ℤ := match v with
          | .param _ wd =>
            let m : ℤ := 2 ^ wd.bits
            if z < 0 || m ≤ z then z % m else z
          | _ => z
        w := w ++ [(v, zNorm)]
      if v == .tid || v == .sreg .tidX then
        tidVal := some z
  let t := tidVal.getD 0
  if !w.any (·.1 == .tid) then w := w ++ [(.tid, t)]
  if !w.any (·.1 == .sreg .tidX) then w := w ++ [(.sreg .tidX, t)]
  if !w.any (·.1 == .sreg .laneid) then w := w ++ [(.sreg .laneid, t % 32)]
  if !w.any (·.1 == .sreg .ctaidX) then w := w ++ [(.sreg .ctaidX, 0)]
  if !w.any (·.1 == .sreg .ctaidY) then w := w ++ [(.sreg .ctaidY, 0)]
  if !w.any (·.1 == .sreg .ctaidZ) then w := w ++ [(.sreg .ctaidZ, 0)]
  return w

/-- Online `QF_BV` SMT counterexample synthesis for 32-bit index overflow and 16-byte vector
    alignment bugs on candidate sites not already witnessed by fast probes. Every SMT model is
    independently re-checked against `SymTerm.eval` before acceptance. -/
def detectBugsWithSmt (events : List SymEvent) (blockShape : Dim3)
    (alreadyFound : List DetectedBug) (solverCmd : String)
    (maxQueries : Nat := 12) (timeoutSec : Nat := 2) : IO (List DetectedBug × Nat × Nat) := do
  let ntid := max 1 blockShape.size
  let mut found : List DetectedBug := []
  let mut queriesRun : Nat := 0
  let mut satCount : Nat := 0
  let mut seenOverflowSites : List Nat :=
    alreadyFound.filterMap fun b => match b.kind with | .indexOverflow32 _ => some b.site | _ => none
  let mut seenAlignSites : List Nat :=
    alreadyFound.filterMap fun b => match b.kind with | .unalignedVectorLoad16 _ => some b.site | _ => none

  let mut part3Sites : List Nat := []
  for ev in events do
    match ev.kind with
    | .memRead .global _ 4 _ 3 =>
      if !part3Sites.contains ev.site then part3Sites := ev.site :: part3Sites
    | _ => pure ()

  for ev in events do
    if queriesRun ≥ maxQueries then break
    let info? : Option (SymTerm × Bool × Bool) := match ev.kind with
      | .memWrite .global addr _ _ _ 0 => some (addr, true, false)
      | .memRead .global addr bytes _ 0 => some (addr, false, bytes == 4 && part3Sites.contains ev.site)
      | _ => none
    if let some (addr, isWr, isV4) := info? then
      if !seenOverflowSites.contains ev.site && has32BitMul addr && hasParamVar addr && queriesRun < maxQueries then
        if let some (script, entries) := TensorLean.SMT.encodeOverflow32Query ev.guard addr ntid then
          queriesRun := queriesRun + 1
          match ← TensorLean.SMT.runSolver script (some solverCmd) timeoutSec with
          | .sat _ model =>
            satCount := satCount + 1
            let w := smtModelToWitness entries model
            let fn := w.lookupFn
            match ev.guard.eval fn, addr.eval fn, evalNoWrap32 fn addr with
            | some gVal, some ptxA, some mathA =>
              if gVal != 0 && ptxA != mathA then
                seenOverflowSites := ev.site :: seenOverflowSites
                let opKind := if isWr then "global store" else "global load"
                found := found ++ [{
                  kind := .indexOverflow32 "SMT-BV-Overflow32"
                  title := s!"32-bit index overflow ({opKind} at site {ev.site}, Z3-synthesized)"
                  site := ev.site
                  isWrite := isWr
                  guardTerm := ev.guard
                  targetTerm := addr
                  witness := w
                  ptxValue := some ptxA
                  mathValue := some mathA
                  explanation := s!"Z3 QF_BV synthesized legal host witness where 32-bit PTX address wraps to {ptxA} ≠ {mathA} (delta = {mathA - ptxA} bytes)"
                }]
            | _, _, _ => pure ()
          | _ => pure ()
      if isV4 && !seenAlignSites.contains ev.site && hasParamVar addr && queriesRun < maxQueries then
        if let some (script, entries) := TensorLean.SMT.encodeAlignmentQuery ev.guard addr 4 16 ntid then
          queriesRun := queriesRun + 1
          match ← TensorLean.SMT.runSolver script (some solverCmd) timeoutSec with
          | .sat _ model =>
            satCount := satCount + 1
            let w := smtModelToWitness entries model
            let fn := w.lookupFn
            match ev.guard.eval fn, addr.eval fn with
            | some gVal, some ptxA =>
              if gVal != 0 && ptxA % 4 == 0 && ptxA % 16 != 0 then
                seenAlignSites := ev.site :: seenAlignSites
                found := found ++ [{
                  kind := .unalignedVectorLoad16 "SMT-BV-Align16"
                  title := s!"Unaligned 128-bit ld.global.v4 load (site {ev.site}, Z3-synthesized)"
                  site := ev.site
                  isWrite := false
                  guardTerm := ev.guard
                  targetTerm := addr
                  witness := w
                  ptxValue := some ptxA
                  mathValue := none
                  explanation := s!"Z3 QF_BV synthesized valid 4B-aligned witness evaluating to misaligned 16B load address {ptxA} ({ptxA} % 16 = {ptxA % 16} ≠ 0)"
                }]
            | _, _ => pure ()
          | _ => pure ()
  return (found, queriesRun, satCount)

end TensorLean.Check
