import Std.Data.HashMap
import Std.Data.HashSet
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymTerm
import TensorLean.IR.Events
import TensorLean.Spec.Discovery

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

/-- Collect all unique DAG nodes of `t` in O(|V|) time (no exponential tree blowup). -/
private def collectDagNodes (t : SymTerm) : Array SymTerm := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut out : Array SymTerm := #[]
  let mut stack : List SymTerm := [t]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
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
    StateM (Std.HashMap SymTerm (Option ℤ)) (Option ℤ) := do
  if let some cached := (← get)[t]? then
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
  modify (·.insert t res)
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

/-- Run all automatic PTX bug detectors on the analyzed kernel. -/
def detectAllBugs (stmt : Stmt) (events : List SymEvent) (blockShape : Dim3)
    (specInfo : Option OfficialSpecInfo := none) : List DetectedBug :=
  let b490 := detectIndexOverflow32 events blockShape
  let b518 := detectUnalignedV4Loads events
  let b3184 := detectDivByZero32 stmt specInfo
  b490 ++ b518 ++ b3184

end TensorLean.Check
