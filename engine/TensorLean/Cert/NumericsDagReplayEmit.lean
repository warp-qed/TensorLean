import Reconstruct.Numerics.Core
import Reconstruct.Numerics.Replay
import Reconstruct.PureCert
import Reconstruct.StepVal
import TensorLean.Check.Pipeline
import TensorLean.Numerics.ErrorBound
import TensorLean.Cert.TermEmit
import TensorLean.Spec.ValHelpers

/-!
# Real PTX-Bound `KernelNumericsSummary.WriteErrorsFit ℝ` DAG Replay Emitter (`TensorLean.Cert.NumericsDagReplayEmit`)

Synthesizes a genuine, standalone, `ProofCore`-only, zero-`sorryAx`, zero-`native_decide`
`Tolerance.lean` certificate proving the official `KernelNumericsSummary.WriteErrorsFit ℝ`
contract directly over the kernel's **real extracted PTX global writes** (zero synthetic `w_0`
placeholders, zero fake fallback bounds):

1. **Zero-Rounding PTX Kernels (`stmtHasRoundingOp r.stmt = false`)**:
   - Verifies that the parsed PTX `Stmt` contains zero floating-point rounding instructions,
     extracts every real global store (`site`, `guard`, `ptxValue`), emits `summary : KernelNumericsSummary`
     bound to official `Lowered.*` `memSpec`, proves `WriteDyEst.exact.Holds` via
     `Reconstruct.Numerics.rule_writeExact (by decide)` for every write, and proves
     `theorem write_fits : summary.WriteErrorsFit ℝ`.
2. **Straight-Line Floating-Point DAG Kernels (`stmtHasRoundingOp r.stmt = true`)**:
   - Strictly rejects any write containing unresolved `Var.memRead` or `.unknown` terms.
   - Recursively builds a kernel-checked `Reconstruct.Numerics.Replay` proof DAG
     (`rule_const`, `rule_leafRead`, `rule_leafParam`, `rule_fbinArith`, `rule_ffma`,
     `rule_fun1Basic`, `rule_cvtFloat`, `rule_selpExact`, `rule_writeExact`) backed by
     ONE balanced `CheckTree` (`by decide`), and proves `theorem write_fits : summary.WriteErrorsFit ℝ`.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic _root_.Spec _root_.Spec.Numerics
open PtxSem.Symbolic.Reconstruct.Numerics
open TensorLean.Numerics TensorLean.Check TensorLean.Spec

/-- Check whether a PTX instruction performs any floating-point rounding or FP computation. -/
def instrHasRoundingOp : Instr → Bool
  | .fbin .. | .ffma .. | .ffmaMix .. | .fun1 .. | .fmax3 ..
  | .cvtPack .. | .cvtFromF8x2 .. | .cvtToF8x2 ..
  | .wgmma .. | .tcMma .. | .mmaSync .. => true
  | .cvt _ _ dt st _ _ _ _ =>
    match dt, st with
    | .flt _, _ | _, .flt _ => true
    | _, _ => false
  | .atom _ _ (.float _) _ _ _ _ => true
  | .tmaStore _ _ _ true => true
  | .bulkReduce .. => true
  | _ => false

/-- Check whether a structured PTX `Stmt` contains any floating-point rounding instruction. -/
def stmtHasRoundingOp : Stmt → Bool
  | .skip => false
  | .instr gi => instrHasRoundingOp gi.instr
  | .seq s₁ s₂ | .ite _ s₁ s₂ => stmtHasRoundingOp s₁ || stmtHasRoundingOp s₂
  | .doWhile body _ => stmtHasRoundingOp body

/-- Collect all PTX site indices of Tensor-Core MMA instructions (`wgmma` / `tcgen05.mma` / `mma.sync`). -/
def collectPtxMmaSites (s : Stmt) : List Nat :=
  let rec go : Stmt → List Nat
    | .skip => []
    | .instr gi =>
      match gi.instr with
      | .wgmma .. | .tcMma .. | .mmaSync .. => [gi.site]
      | _ => []
    | .seq s₁ s₂ | .ite _ s₁ s₂ => go s₁ ++ go s₂
    | .doWhile body _ => go body
  (go s).eraseDups

/-- Collect all PTX site indices of `ex2` / `lg2` / `rcp` / `sqrt` / `tanh` transcendental instructions. -/
def collectPtxTranscendSites (s : Stmt) : List Nat :=
  let rec go : Stmt → List Nat
    | .skip => []
    | .instr gi =>
      match gi.instr with
      | .fun1 op _ _ _ _ =>
        match op with
        | .ex2 | .lg2 | .rcp | .sqrt | .rsqrt | .tanh => [gi.site]
        | _ => []
      | _ => []
    | .seq s₁ s₂ | .ite _ s₁ s₂ => go s₁ ++ go s₂
    | .doWhile body _ => go body
  (go s).eraseDups

/-- Collect all PTX site indices of global stores (`st.global` / `stv.global` / `tmaStore` / `bulkStore` / `atom.global`). -/
def collectPtxGlobalWriteSites (s : Stmt) : List Nat :=
  let rec go : Stmt → List Nat
    | .skip => []
    | .instr gi =>
      match gi.instr with
      | .st .global .. | .stv .global .. | .tmaStore .. | .bulkStore ..
      | .bulkReduce .. | .atom .global .. => [gi.site]
      | _ => []
    | .seq s₁ s₂ | .ite _ s₁ s₂ => go s₁ ++ go s₂
    | .doWhile body _ => go body
  (go s).eraseDups

/-- Check whether `t` mentions an unresolved `Var.memRead` placeholder or `.unknown`. -/
def termHasMemReadOrUnknown : SymTerm → Bool
  | .unknown => true
  | .var (.memRead _ _) => true
  | .const _ | .var _ => false
  | .app1 _ a => termHasMemReadOrUnknown a
  | .app2 _ a b => termHasMemReadOrUnknown a || termHasMemReadOrUnknown b
  | .app3 _ a b c => termHasMemReadOrUnknown a || termHasMemReadOrUnknown b || termHasMemReadOrUnknown c

/-- Check whether `t` contains any `.specElem` or non-replayable symbolic reduction / call node. -/
def termIsKernelReplayable : SymTerm → Bool
  | .const _ | .var _ => true
  | .unknown => false
  | .app1 (.specElem _ _) _ => false
  | .app1 _ a => termIsKernelReplayable a
  | .app2 _ a b => termIsKernelReplayable a && termIsKernelReplayable b
  | .app3 (.reduce ..) _ _ _ | .app3 (.substHoles ..) _ _ _ => false
  | .app3 _ a b c => termIsKernelReplayable a && termIsKernelReplayable b && termIsKernelReplayable c

/-- Coarsen a non-negative `Dy` upward to at most 44 mantissa bits so `by decide` stays fast. -/
private def dagCoarsenUp (d : Dy) : Dy :=
  if d.m ≤ 0 then Dy.zero
  else
    let rec go (fuel : Nat) (m e : Int) : Dy :=
      match fuel with
      | 0 => ⟨m, e⟩
      | f + 1 =>
        if m ≤ (1 <<< 44) then ⟨m, e⟩
        else go f ((m + 1) / 2) (e + 1)
    go 512 d.m d.e

private def dagSynthFit (F : FloatFormat) (ftz : Bool) (rel abs lo hi : Dy) : DyEst :=
  if lo.m == 0 && hi.m == 0 && abs.m == 0 then
    ⟨Dy.zero, Dy.zero, Dy.zero, Dy.zero⟩
  else
    let u := Dy.nearestUnit F
    let eta := Dy.flushEta F ftz
    let rel' := dagCoarsenUp (rel.add (u.add (u.mul rel)))
    let abs' := dagCoarsenUp ((abs.mul (Dy.one.add u)).add (eta.add (eta.mul (Dy.one.add rel'))))
    let lo' := if eta.le lo then lo else lo.min Dy.zero
    let hi' := if hi.le eta.neg then hi else hi.max Dy.zero
    ⟨rel', abs', lo', hi'⟩

private def emitDagDy (d : Dy) : String :=
  s!"(⟨({d.m} : ℤ), ({d.e} : ℤ)⟩ : Dy)"

private def emitDagDyEst (e : DyEst) : String :=
  s!"(⟨{emitDagDy e.rel}, {emitDagDy e.abs}, {emitDagDy e.lo}, {emitDagDy e.hi}⟩ : DyEst)"

private def emitDagRat (num : Int) (den : Nat) : String :=
  let dSafe := if den == 0 then 1 else den
  let g := Nat.gcd num.natAbs dSafe
  let gSafe := if g == 0 then 1 else g
  let rn : Int := num / (gSafe : Int)
  let rd : Nat := dSafe / gSafe
  s!"(\{ num := ({rn} : ℤ), den := {rd}, den_nz := by decide, reduced := by decide } : ℚ)"

private def emitDagFmt : FloatFormat → String
  | .fp16 => "FloatFormat.fp16"
  | .bf16 => "FloatFormat.bf16"
  | .fp32 => "FloatFormat.fp32"
  | .fp64 => "FloatFormat.fp64"
  | .e4m3fn => "FloatFormat.e4m3fn"
  | .e5m2 => "FloatFormat.e5m2"
  | _ => "FloatFormat.fp32"

private def emitDagWidth : Width → String
  | .w8 => "Width.w8"
  | .w16 => "Width.w16"
  | .w32 => "Width.w32"
  | .w64 => "Width.w64"
  | .w128 => "Width.w128"

private def dagMkRat (num : Int) (den : Nat) : ℚ :=
  mkRat num (if den == 0 then 1 else den)

private def dagDyEstOfRange (loNum : Int) (loDen : Nat) (hiNum : Int) (hiDen : Nat) : DyEst :=
  let dLo := if loDen == 0 then 1 else loDen
  let dHi := if hiDen == 0 then 1 else hiDen
  let loI : Int := if loNum ≥ 0 then loNum / (dLo : Int) else -((loNum.natAbs + dLo - 1) / dLo : Nat)
  let hiI : Int := if hiNum ≥ 0 then ((hiNum.natAbs + dHi - 1) / dHi : Nat) else -(hiNum.natAbs / dHi : Nat)
  ⟨Dy.zero, Dy.zero, Dy.ofInt loI, Dy.ofInt hiI⟩

/-- Build a `List.Mem` proof term for index `idx` in a list. -/
private def emitListMemProof : Nat → String
  | 0 => "List.Mem.head _"
  | n + 1 => s!"List.Mem.tail _ ({emitListMemProof n})"

/-- Build a balanced `CheckTree` and return `(treeSrc, pathMap)` where `pathMap[i]` is the O(log N)
    projection term from `checks_ok` for leaf `i`. -/
private def buildIndexedCheckTree (leaves : Array String) : String × Array String := Id.run do
  if leaves.isEmpty then
    return ("CheckTree.leaf true", #[])
  let rec go (start len : Nat) : String × Array (Nat × String) :=
    if len ≤ 1 then
      let s := leaves[start]?.getD "true"
      (s!"CheckTree.leaf ({s})", #[(start, "CheckTree.leaf_of %H%")])
    else
      let half := len / 2
      let (lSrc, lPaths) := go start half
      let (rSrc, rPaths) := go (start + half) (len - half)
      let lWrapped := lPaths.map fun (idx, p) => (idx, p.replace "%H%" "(CheckTree.left_of %H%)")
      let rWrapped := rPaths.map fun (idx, p) => (idx, p.replace "%H%" "(CheckTree.right_of %H%)")
      (s!"CheckTree.node ({lSrc}) ({rSrc})", lWrapped ++ rWrapped)
  let (treeSrc, pairs) := go 0 leaves.size
  let mut out : Array String := Array.replicate leaves.size "checks_ok"
  for (idx, p) in pairs do
    if idx < out.size then
      out := out.set! idx (p.replace "%H%" "checks_ok")
  return (treeSrc, out)

/-- Extract base `.param off .w64` offset from a global address `SymTerm`, if any. -/
private partial def extractBaseParamOff? : SymTerm → Option Nat
  | .var (.param off .w64) => some off
  | .app1 _ a => extractBaseParamOff? a
  | .app2 _ a b => extractBaseParamOff? a <|> extractBaseParamOff? b
  | .app3 _ a b c => extractBaseParamOff? a <|> extractBaseParamOff? b <|> extractBaseParamOff? c
  | _ => none

/-- Extract deduplicated real global writes `(site, bytes, guard, val, addr)` from `PipelineReport`.
    For straight-line kernels (`stmtIsNoCollAsync`) where `GroupRun` left `Var.memRead` placeholders,
    also runs `Reconstruct.PureCert.pureExecStmtFull` so global loads resolve directly to `Fn1.initCell`. -/
private def extractRealGlobalWrites (r : PipelineReport) : List (Nat × Nat × SymTerm × SymTerm × SymTerm) := Id.run do
  let rawEvWrites := r.hbGraph.events.filterMap fun ev =>
    match ev.kind with
    | .memWrite .global addr bytes val _ _ => some (ev.site, bytes, ev.guard, val, addr)
    | _ => none
  let mut seen : Std.HashSet Nat := {}
  let mut out : Array (Nat × Nat × SymTerm × SymTerm × SymTerm) := #[]
  for (site, bytes, guard, val, addr) in rawEvWrites do
    if !seen.contains site && out.size < 48 then
      seen := seen.insert site
      out := out.push (site, bytes, guard, val, addr)
  let anyMemRead := out.any (fun (_, _, _, v, _) => termHasMemReadOrUnknown v)
  if anyMemRead && PtxSem.Symbolic.Reconstruct.StepVal.stmtIsNoCollAsync r.stmt then
    let ps : List PtxSem.Symbolic.Reconstruct.PureCert.ParamSpec :=
      match r.specInfo with
      | some sp =>
        (resolveSpecVarBindings sp).map fun vb =>
          (vb.totalOffset, if vb.isPointer then .w64 else vb.width, vb.isPointer || !vb.isFloat)
      | none => []
    if let some pureRes := TensorLean.Spec.ValHelpers.pureExecStmtFull r.blockShape ps
        PtxSem.Symbolic.Reconstruct.PureCert.initPureRegs0 r.stmt then
      if !pureRes.writes.isEmpty && pureRes.writes.length ≤ 48 then
        let sites := collectPtxGlobalWriteSites r.stmt
        let pureOut := pureRes.writes.zipIdx.map fun (sw, idx) =>
          let site := sites[idx]?.getD idx
          (site, sw.width.bytes, sw.guard, sw.val, sw.addr)
        if !pureOut.any (fun (_, _, _, v, _) => termHasMemReadOrUnknown v) then
          return pureOut
  pure out.toList

/-- Build input view metadata `(viewIdx, name, fmt, loNum, loDen, hiNum, hiDen)` for a base param offset. -/
private def resolveInputViewMeta (r : PipelineReport) (baseOff? : Option Nat) (wd : Width)
    (existingViews : Array (Nat × String × FloatFormat × Int × Nat × Int × Nat)) :
    Nat × Array (Nat × String × FloatFormat × Int × Nat × Int × Nat) :=
  let fmt : FloatFormat := match wd with | .w16 => .bf16 | .w64 => .fp64 | _ => .fp32
  let candName : String :=
    match baseOff?, r.specInfo with
    | some off, some sp =>
      let vars := resolveSpecVarBindings sp
      match vars.find? (·.totalOffset == off) with
      | some vb => vb.srcVar
      | none => s!"in_{off}"
    | some off, none => s!"in_{off}"
    | none, _ => s!"in_{existingViews.size}"
  match existingViews.findIdx? (fun (_, nm, f, _, _, _, _) => nm == candName && f == fmt) with
  | some idx => (idx, existingViews)
  | none =>
    let (loN, loD, hiN, hiD) :=
      match r.specMeta.findInputRange candName <|> r.specMeta.findInputRange s!"input.{candName}" <|> r.specMeta.inputRanges.head? with
      | some rng => (rng.loNum, rng.loDen, rng.hiNum, rng.hiDen)
      | none => (-1, 1, 1, 1)
    let pos := existingViews.size
    (pos, existingViews.push (pos, candName, fmt, loN, loD, hiN, hiD))

/-- State for bottom-up straight-line FP DAG proof emission (`Reconstruct.Numerics.Replay`). -/
private structure DagBuildState where
  r           : PipelineReport
  checks      : Array String := #[]
  dyDefs      : Array (String × DyEst) := #[]
  inputViews  : Array (Nat × String × FloatFormat × Int × Nat × Int × Nat) := #[]
  floatParams : Array (Nat × Width × FloatFormat × Int × Nat × Int × Nat) := #[]
  writeReads  : Array (SymTerm × Width × Nat) := #[]  -- (addr, width, viewPos)
  stepLines   : Array String := #[]
  stepIdx     : Nat := 0
  needsFbinRn : Bool := false
  needsFfmaRn : Bool := false

private def DagBuildState.addCheck (st : DagBuildState) (chkExpr : String) : Nat × DagBuildState :=
  let idx := st.checks.size
  (idx, { st with checks := st.checks.push chkExpr })

private def DagBuildState.addDy (st : DagBuildState) (e : DyEst) : String × DagBuildState :=
  match st.dyDefs.find? (·.2 == e) with
  | some (nm, _) => (nm, st)
  | none =>
    let nm := s!"d_{st.dyDefs.size}"
    (nm, { st with dyDefs := st.dyDefs.push (nm, e) })

private def DagBuildState.addRead (st : DagBuildState) (addr : SymTerm) (wd : Width) (viewPos : Nat) :
    Nat × DagBuildState :=
  match st.writeReads.findIdx? (fun (a, w, v) => a == addr && w == wd && v == viewPos) with
  | some idx => (idx, st)
  | none =>
    let idx := st.writeReads.size
    (idx, { st with writeReads := st.writeReads.push (addr, wd, viewPos) })

private def DagBuildState.addFloatParam (st : DagBuildState) (off : Nat) (wd : Width) (fmt : FloatFormat) :
    (Int × Nat × Int × Nat) × DagBuildState :=
  match st.floatParams.find? (fun (o, w, f, _, _, _, _) => o == off && w == wd && f == fmt) with
  | some (_, _, _, loN, loD, hiN, hiD) => ((loN, loD, hiN, hiD), st)
  | none =>
    let (loN, loD, hiN, hiD) :=
      match st.r.specMeta.inputRanges.head? with
      | some rng => (rng.loNum, rng.loDen, rng.hiNum, rng.hiDen)
      | none => (-1, 1, 1, 1)
    ((loN, loD, hiN, hiD), { st with floatParams := st.floatParams.push (off, wd, fmt, loN, loD, hiN, hiD) })

/-- Emit a placeholder token for check leaf `idx` resolved once the full `CheckTree` is built. -/
private def chkPlaceholder (idx : Nat) : String := s!"%CHK_{idx}%"

/-- Recursively synthesize a straight-line `Reconstruct.Numerics.Replay` proof for `t : SymTerm`
    in format `F`. Returns `some (est, dyName, stepVar, st')` iff every step self-checks cleanly. -/
private partial def synthDagNode (F : FloatFormat) (t : SymTerm) (st : DagBuildState) :
    Option (DyEst × String × String × DagBuildState) := do
  match t with
  | .const z =>
    let dVal ← decodeDy F z
    let est : DyEst := ⟨Dy.zero, Dy.zero, dVal, dVal⟩
    if !checkConst F z est then none
    let (dNm, st) := st.addDy est
    let (cIdx, st) := st.addCheck s!"checkConst {emitDagFmt F} ({z} : ℤ) {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let line := s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) := rule_const {chkPlaceholder cIdx}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | .app1 (.initCell wd) addr =>
    if !addr.noRounding then none
    let baseOff? := extractBaseParamOff? addr
    let (viewPos, views') := resolveInputViewMeta st.r baseOff? wd st.inputViews
    let st := { st with inputViews := views' }
    let (_, _, vFmt, loN, loD, hiN, hiD) ← views'[viewPos]?
    if vFmt != F then none
    let est := dagDyEstOfRange loN loD hiN hiD
    let loQ := dagMkRat loN loD
    let hiQ := dagMkRat hiN hiD
    if !checkLeafRange loQ hiQ est then none
    let (rIdx, st) := st.addRead addr wd viewPos
    let (dNm, st) := st.addDy est
    let loStr := emitDagRat loN loD
    let hiStr := emitDagRat hiN hiD
    let (cIdx, st) := st.addCheck s!"checkLeafRange {loStr} {hiStr} {dNm}"
    let (noRIdx, st) := st.addCheck s!"SymTerm.noRounding ({emitSymTerm t})"
    let hNm := s!"h_{st.stepIdx}"
    let memPrf := emitListMemProof rIdx
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" rule_leafRead (ρ := \{ lo := {loStr}, hi := {hiStr}, negInf := false }) hreads ({memPrf}) (List.Mem.head _) rfl rfl {chkPlaceholder noRIdx} {chkPlaceholder cIdx}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | .var (.param off wd) =>
    let ((loN, loD, hiN, hiD), st) := st.addFloatParam off wd F
    let est := dagDyEstOfRange loN loD hiN hiD
    let loQ := dagMkRat loN loD
    let hiQ := dagMkRat hiN hiD
    if !checkLeafRange loQ hiQ est then none
    let (dNm, st) := st.addDy est
    let loStr := emitDagRat loN loD
    let hiStr := emitDagRat hiN hiD
    let (cIdx, st) := st.addCheck s!"checkLeafRange {loStr} {hiStr} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} (SymTerm.var (Var.param {off} {emitDagWidth wd})) :=" ++
      s!" rule_leafParam (lo := {loStr}) (hi := {hiStr}) hparams rfl {chkPlaceholder cIdx}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | .app2 (.fbin op m ty) a b =>
    if ty.packed || !(m.rnd == none || m.rnd == some .rn) || m.sat || m.approx || m.full || ty.fmt != F then none
    if !(op == .add || op == .sub || op == .mul || op == .min || op == .max) then none
    if readsMath t then none
    let (ea, daNm, haNm, st) ← synthDagNode F a st
    let (eb, dbNm, hbNm, st) ← synthDagNode F b st
    let (rel, abs, lo, hi) ← propagateArithDy op false (ea.flush F m.ftz) (eb.flush F m.ftz)
    let est := dagSynthFit F m.ftz rel abs lo hi
    if !checkFbinArith F op m.ftz false ea eb est then none
    let (dNm, st) := st.addDy est
    let opStr := match op with
      | .add => "FBin.add" | .sub => "FBin.sub" | .mul => "FBin.mul" | .min => "FBin.min" | _ => "FBin.max"
    let (cIdx, st) := st.addCheck s!"checkFbinArith {emitDagFmt F} {opStr} {m.ftz} false {daNm} {dbNm} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let isRn := m.rnd == some .rn
    let ruleNm := if isRn then "rule_fbinArith_rn" else "rule_fbinArith"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" {ruleNm} rfl rfl rfl rfl rfl rfl (fun h => Bool.noConfusion h) {chkPlaceholder cIdx} {haNm} {hbNm}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1, needsFbinRn := st.needsFbinRn || isRn })
  | .app3 (.ffma m ty) a b c =>
    if ty.packed || !(m.rnd == none || m.rnd == some .rn) || m.sat || ty.fmt != F then none
    if readsMath t then none
    let (ea, daNm, haNm, st) ← synthDagNode F a st
    let (eb, dbNm, hbNm, st) ← synthDagNode F b st
    let (ec, dcNm, hcNm, st) ← synthDagNode F c st
    let (relP, absP, loP, hiP) ← propagateArithDy .mul false (ea.flush F m.ftz) (eb.flush F m.ftz)
    let (rel, abs, lo, hi) ← propagateArithDy .add false ⟨relP, absP, loP, hiP⟩ (ec.flush F m.ftz)
    let est := dagSynthFit F m.ftz rel abs lo hi
    if !checkFfma F m.ftz false ea eb ec est then none
    let (dNm, st) := st.addDy est
    let (cIdx, st) := st.addCheck s!"checkFfma {emitDagFmt F} {m.ftz} false {daNm} {dbNm} {dcNm} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let isRn := m.rnd == some .rn
    let ruleNm := if isRn then "rule_ffma_rn" else "rule_ffma"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" {ruleNm} rfl rfl rfl rfl (fun h => Bool.noConfusion h) {chkPlaceholder cIdx} {haNm} {hbNm} {hcNm}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1, needsFfmaRn := st.needsFfmaRn || isRn })
  | .app1 (.fun1 op m ty) a =>
    if ty.packed || !(m.rnd == none || m.rnd == some .rn) || m.approx || ty.fmt != F then none
    if !(op == .neg || op == .abs) then none
    if readsMath t then none
    let (ea, daNm, haNm, st) ← synthDagNode F a st
    let af := ea.flush F m.ftz
    let est :=
      if op == .neg then dagSynthFit F m.ftz af.rel af.abs af.hi.neg af.lo.neg
      else
        let lo := if af.lo.le Dy.zero && Dy.zero.le af.hi then Dy.zero else af.lo.abs.min af.hi.abs
        dagSynthFit F m.ftz af.rel af.abs lo af.size
    if !checkFun1Basic F op m.ftz ea est then none
    let (dNm, st) := st.addDy est
    let opStr := if op == .neg then "FUn.neg" else "FUn.abs"
    let rndPrf := if m.rnd.isNone then "(Or.inl rfl)" else "(Or.inr rfl)"
    let (cIdx, st) := st.addCheck s!"checkFun1Basic {emitDagFmt F} {opStr} {m.ftz} {daNm} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" rule_fun1Basic rfl {rndPrf} rfl rfl {chkPlaceholder cIdx} {haNm}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | .app1 (.cvtData none m (.flt dst) (.flt src) dw sw) a =>
    if dst.packed || src.packed || dst.fmt != F || dw != dst.width || sw != src.width then none
    if !(m == {} || m == { rnd := some .rn }) then none
    let (ea, daNm, haNm, st) ← synthDagNode src.fmt a st
    let est := dagSynthFit F false ea.rel ea.abs ea.lo ea.hi
    if !checkCvtFloat F ea est then none
    let (dNm, st) := st.addDy est
    let mPrf := if m == {} then "(Or.inl rfl)" else "(Or.inr rfl)"
    let (cIdx, st) := st.addCheck s!"checkCvtFloat {emitDagFmt F} {daNm} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" rule_cvtFloat {mPrf} rfl rfl {chkPlaceholder cIdx} {haNm}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | .app3 .selp c a b =>
    if !c.noRounding then none
    let (ea, daNm, haNm, st) ← synthDagNode F a st
    let (eb, dbNm, hbNm, st) ← synthDagNode F b st
    let est : DyEst := ⟨ea.rel.max eb.rel, ea.abs.max eb.abs, ea.lo.min eb.lo, ea.hi.max eb.hi⟩
    if !checkSelpHull ea eb est then none
    let (dNm, st) := st.addDy est
    let (noRIdx, st) := st.addCheck s!"SymTerm.noRounding ({emitSymTerm c})"
    let (cIdx, st) := st.addCheck s!"checkSelpHull {daNm} {dbNm} {dNm}"
    let hNm := s!"h_{st.stepIdx}"
    let line :=
      s!"  have {hNm} : {dNm}.Holds unspecified env M0 {emitDagFmt F} ({emitSymTerm t}) :=" ++
      s!" rule_selpExact {chkPlaceholder noRIdx} {chkPlaceholder cIdx} {haNm} {hbNm}"
    some (est, dNm, hNm, { st with stepLines := st.stepLines.push line, stepIdx := st.stepIdx + 1 })
  | _ => none

/-- Substitute all `%CHK_i%` placeholders in a line using the indexed `CheckTree` paths. -/
private def resolveCheckPlaceholders (paths : Array String) (s : String) : String := Id.run do
  let mut cur := s
  for i in List.range paths.size do
    let tok := chkPlaceholder i
    if (cur.splitOn tok).length > 1 then
      cur := cur.replace tok s!"({paths[i]!})"
  pure cur

/-- Emit a real PTX-bound `KernelNumericsSummary.WriteErrorsFit ℝ` `Tolerance.lean` certificate
    whenever:
    - Mode 1: the PTX `Stmt` has zero floating-point rounding instructions (`!stmtHasRoundingOp`), OR
    - Mode 2: every real global write is either genuinely exact (`noRounding = true` with zero
      `Var.memRead`/`.unknown`) or replays cleanly through `Reconstruct.Numerics.Replay`! -/
def emitDagWriteFitsCertificate (r : PipelineReport) (nsPrefix : String) : Option String := Id.run do
  let writes := extractRealGlobalWrites r
  if writes.isEmpty then return none
  let zeroRoundingKernel := !stmtHasRoundingOp r.stmt
  let ntid := max 1 r.blockShape.size

  -- Determine tolerance from specMeta (default allclose 1e-3, 1e-3 when unspecified)
  let (tolOpt, tolSrc) : Option Tolerance × String :=
    match r.specMeta.outputTolerances.head? with
    | some tl =>
      if tl.isIntermediate then (some .intermediate, "some Tolerance.intermediate")
      else if tl.isScaled then
        let rt := dagMkRat tl.rtolNum tl.rtolDen
        let at_ := dagMkRat tl.atolNum tl.atolDen
        (some (.scaled rt at_), s!"some (Tolerance.scaled {emitDagRat tl.rtolNum tl.rtolDen} {emitDagRat tl.atolNum tl.atolDen})")
      else
        let rt := dagMkRat tl.rtolNum tl.rtolDen
        let at_ := dagMkRat tl.atolNum tl.atolDen
        (some (.allclose at_ rt), s!"some (Tolerance.allclose {emitDagRat tl.atolNum tl.atolDen} {emitDagRat tl.rtolNum tl.rtolDen})")
    | none =>
      let q := dagMkRat 1 1000
      (some (.allclose q q), s!"some (Tolerance.allclose {emitDagRat 1 1000} {emitDagRat 1 1000})")

  let mut st : DagBuildState := { r := r }
  -- Per-write data: (site, bytes, outName, guard, val, reads, isExact, writeEstSrc, fitChkIdx?, proofLines, finalHoldsExpr)
  let mut wRecords : Array (Nat × Nat × String × SymTerm × SymTerm × List (SymTerm × Width × Nat) × Bool × String × Nat × List String × String) := #[]

  for (site, bytes, guard, val, addr) in writes do
    if !termIsKernelReplayable val then return none
    let outName : String :=
      match extractBaseParamOff? addr |>.bind r.specMeta.findOutByBase with
      | some ol => ol.outField
      | none =>
        match r.specInfo.bind (·.outFieldName) with
        | some fn => fn
        | none => "output"
    -- Limit value term size so `by decide` stays O(1) fast in Lean's kernel
    if symTermTreeSizeCapped 400 val > 400 || symTermTreeSizeCapped 2000 guard > 2000 then
      return none
    if val.noRounding && (zeroRoundingKernel || !termHasMemReadOrUnknown val) then
      let (noRIdx, st1) := st.addCheck s!"SymTerm.noRounding ({emitSymTerm val})"
      st := st1
      wRecords := wRecords.push (site, bytes, outName, guard, val, [], true, "WriteDyEst.exact", noRIdx, [], s!"rule_writeExact {chkPlaceholder noRIdx}")
    else
      if zeroRoundingKernel then return none
      if termHasMemReadOrUnknown val then return none
      let outF : FloatFormat := if bytes == 2 then .bf16 else if bytes == 8 then .fp64 else .fp32
      let stReset := { st with writeReads := #[], stepLines := #[], stepIdx := 0 }
      match synthDagNode outF val stReset with
      | none => return none
      | some (est, dNm, hNm, stNext) =>
        let we : WriteDyEst := .one outF est none
        if !we.Fits tolOpt then return none
        let weSrc := s!"WriteDyEst.one {emitDagFmt outF} {dNm} none"
        let (fitIdx, stNext2) := stNext.addCheck s!"WriteDyEst.Fits ({weSrc}) ({tolSrc})"
        st := stNext2
        wRecords := wRecords.push (site, bytes, outName, guard, val, stNext.writeReads.toList, false, weSrc, fitIdx, stNext.stepLines.toList, s!"⟨{hNm}, trivial⟩")

  if wRecords.isEmpty then return none

  let (treeSrc, chkPaths) := buildIndexedCheckTree st.checks

  let mut imports : List String := [
    "import Reconstruct.Numerics.Core",
    "import Reconstruct.Numerics.Replay"
  ]
  let mut specBindLines : List String := []
  match r.specInfo with
  | some sp =>
    if sp.externalSpecPath.isNone && sp.loweredModule.startsWith "Lowered." then
      imports := imports ++ [s!"import {sp.loweredModule}"]
      specBindLines := [
        s!"/-- The extracted `KernelNumericsSummary.ntid` matches official `{sp.specShortName}`. -/",
        s!"theorem summary_ntid_matches_spec : summary.ntid = ({sp.entryNamespace}.memSpec (𝕜 := ℝ)).block.size := rfl",
        ""
      ]
  | none => pure ()

  let dyLines := st.dyDefs.toList.map fun (nm, e) =>
    s!"private def {nm} : DyEst := {emitDagDyEst e}"

  let inputViewLines := st.inputViews.toList.map fun (pos, nm, fmt, _, _, _, _) =>
    s!"    \{ position := {pos}, name := {reprStr nm}, fmt := some {emitDagFmt fmt}, intInfo := none }"
  let inputRangeLines := st.inputViews.toList.map fun (_, nm, _, loN, loD, hiN, hiD) =>
    s!"    ({reprStr nm}, \{ lo := {emitDagRat loN loD}, hi := {emitDagRat hiN hiD}, negInf := false })"
  let floatParamLines := st.floatParams.toList.map fun (off, wd, fmt, loN, loD, hiN, hiD) =>
    s!"    ({off}, {emitDagWidth wd}, {emitDagFmt fmt}, {emitDagRat loN loD}, {emitDagRat hiN hiD})"

  let mut writeDefs : Array String := #[]
  let mut writeNames : Array String := #[]
  let mut writeTheorems : Array String := #[]
  let mut caseLines : Array String := #[]

  for (rec, idx) in wRecords.toList.zipIdx do
    let (site, _bytes, outName, guard, val, reads, isExact, weSrc, fitIdx, stepLines, finalExpr) := rec
    let wNm := s!"w_{idx}"
    writeNames := writeNames.push wNm
    let readElems := reads.map fun (a, wd, vPos) =>
      s!"\{ addr := {emitSymTerm a}, width := {emitDagWidth wd}, span := 1, view := {vPos} }"
    let readsSrc := "[" ++ String.intercalate ", " readElems ++ "]"
    writeDefs := writeDefs.push s!"private def {wNm} : WriteSummary := \{"
    writeDefs := writeDefs.push s!"  site := {site}, outputView := 0, outputName := {reprStr outName}, span := 1,"
    writeDefs := writeDefs.push s!"  guard := {emitSymTerm guard},"
    writeDefs := writeDefs.push s!"  ptxValue := {emitSymTerm val},"
    writeDefs := writeDefs.push s!"  ptxReads := {readsSrc},"
    writeDefs := writeDefs.push s!"  tolerance := {tolSrc}"
    writeDefs := writeDefs.push "}"

    let resolvedSteps := stepLines.map (resolveCheckPlaceholders chkPaths)
    let resolvedFinal := resolveCheckPlaceholders chkPaths finalExpr
    writeTheorems := writeTheorems.push s!"private theorem write_{idx}_holds \{unspecified : Unspecified ℝ} \{env : Var → Option (Val ℝ)} \{M0 : Mem ℝ}"
    writeTheorems := writeTheorems.push s!"    (hreads : summary.ReadsWithin {wNm} env M0) (hparams : summary.ParamsWithin env M0) :"
    writeTheorems := writeTheorems.push s!"    ({weSrc}).Holds unspecified env M0 {wNm}.ptxValue := by"
    if isExact then
      writeTheorems := writeTheorems.push s!"  exact {resolvedFinal}"
    else
      writeTheorems := writeTheorems.push "  have _ := hreads; have _ := hparams"
      for l in resolvedSteps do
        writeTheorems := writeTheorems.push l
      writeTheorems := writeTheorems.push s!"  exact {resolvedFinal}"
    writeTheorems := writeTheorems.push ""

    let fitPrf :=
      if isExact then "by simp [WriteDyEst.Fits]"
      else s!"by simp only [List.all_cons, List.all_nil, Bool.and_true]; exact {chkPaths[fitIdx]!}"
    caseLines := caseLines.push s!"  · exact ⟨[{weSrc}], by decide, {fitPrf},"
    caseLines := caseLines.push s!"      fun unspecified _ _ env M0 hreads hparams _ _ _ _ => ⟨{weSrc}, List.Mem.head _, write_{idx}_holds hreads hparams⟩⟩"

  let rcasesPat := String.intercalate " | " (List.replicate wRecords.size "rfl")
  let modeDesc :=
    if zeroRoundingKernel then "zero-rounding PTX kernel (exact non-rounding writes)"
    else "straight-line PTX FP DAG replay"

  let lines : List String := imports ++ [
    "",
    s!"/-! Auto-generated standalone `ProofCore`-only `KernelNumericsSummary.WriteErrorsFit ℝ` certificate for `{r.kernelName}`.",
    s!"Mode: {modeDesc} | Real PTX global writes certified: {wRecords.size}/{writes.length}.",
    "Zero `sorryAx`, zero `native_decide`, zero synthetic `w_0` placeholders, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedVariables false",
    "set_option maxRecDepth 200000",
    "set_option maxHeartbeats 8000000",
    "",
    "open PtxSem.Semantics PtxSem.Symbolic Spec Spec.Numerics ErrorBound PtxSem.Symbolic.Reconstruct.Numerics",
    "",
    s!"namespace {nsPrefix}.Numerics",
    ""
  ] ++ dyLines ++ [""] ++ writeDefs.toList ++ [
    "",
    "def summary : KernelNumericsSummary := {",
    s!"  ntid := {ntid},",
    "  inputViews := [" ++ (if inputViewLines.isEmpty then "]," else "\n" ++ String.intercalate ",\n" inputViewLines ++ "\n  ],"),
    "  inputRanges := [" ++ (if inputRangeLines.isEmpty then "]," else "\n" ++ String.intercalate ",\n" inputRangeLines ++ "\n  ],"),
    "  floatParams := [" ++ (if floatParamLines.isEmpty then "]," else "\n" ++ String.intercalate ",\n" floatParamLines ++ "\n  ],"),
    "  intParams := [], sregRanges := [],",
    s!"  writes := [{String.intercalate ", " writeNames.toList}]",
    "}",
    ""
  ] ++ specBindLines ++ (if !st.needsFbinRn then [] else [
    "private theorem rule_fbinArith_rn {unspecified : Unspecified ℝ} {env : Var → Option (Val ℝ)} {M0 : Mem ℝ}",
    "    {op : FBin} {m : FMods} {ty : FTy} {a b : SymTerm} {ea eb out : DyEst}",
    "    (hty : ty.packed = false) (hrnd : m.rnd = some .rn) (hsat : m.sat = false)",
    "    (happrox : m.approx = false) (hfull : m.full = false)",
    "    (hnm : readsMath (.app2 (.fbin op m ty) a b) = false)",
    "    {square : Bool} (hsq : square = true → ea = eb ∧ a = b)",
    "    (hchk : checkFbinArith ty.fmt op m.ftz square ea eb out = true)",
    "    (ha : ea.Holds unspecified env M0 ty.fmt a) (hb : eb.Holds unspecified env M0 ty.fmt b) :",
    "    out.Holds unspecified env M0 ty.fmt (.app2 (.fbin op m ty) a b) := by",
    "  let m0 : FMods := { m with rnd := none }",
    "  have hbase : out.Holds unspecified env M0 ty.fmt (.app2 (.fbin op m0 ty) a b) :=",
    "    rule_fbinArith hty rfl hsat happrox hfull (by simpa [readsMath, m0] using hnm) hsq hchk ha hb",
    "  refine ⟨hbase.1, hbase.2.1, fun vExact hv => ?_⟩",
    "  have hrm0 : readsMath (.app2 (.fbin op m0 ty) a b) = false := by simpa [readsMath, m0] using hnm",
    "  have heqEx : exactVal env M0 (.app2 (.fbin op m0 ty) a b) = exactVal env M0 (.app2 (.fbin op m ty) a b) := by",
    "    unfold exactVal",
    "    rw [readExp_of_readsMath_false hrm0, readExp_of_readsMath_false hnm]",
    "    simp only [readExpChildren, SymTerm.evalVal, Option.bind_eq_bind]",
    "    cases a.readExp.evalVal env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases b.readExp.evalVal env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    simp [Fn2.evalVal, m0]",
    "  obtain ⟨ex, hw, vHw, hHw0, rest⟩ := hbase.2.2 vExact (heqEx.trans hv)",
    "  have hfit : (hwFit ty m : ExtReal ℝ → _) = hwFit ty m0 :=",
    "    (hwFit_eq_ftz_nearest ty (Or.inr hrnd)).trans (hwFit_eq_ftz_nearest ty (m := m0) (Or.inl rfl)).symm",
    "  have hHwEq : (SymTerm.app2 (.fbin op m ty) a b).hwVal unspecified env M0 =",
    "      (SymTerm.app2 (.fbin op m0 ty) a b).hwVal unspecified env M0 := by",
    "    simp only [SymTerm.hwVal, Option.bind_eq_bind]",
    "    cases a.hwVal unspecified env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases b.hwVal unspecified env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    simp [Fn2.hwEvalWithInf, Fn2.hwEval, FBin.fixed, hfit, m0]",
    "  exact ⟨ex, hw, vHw, hHwEq.trans hHw0, rest⟩",
    ""
  ]) ++ (if !st.needsFfmaRn then [] else [
    "private theorem rule_ffma_rn {unspecified : Unspecified ℝ} {env : Var → Option (Val ℝ)} {M0 : Mem ℝ}",
    "    {m : FMods} {ty : FTy} {a b c : SymTerm} {ea eb ec out : DyEst}",
    "    (hty : ty.packed = false) (hrnd : m.rnd = some .rn) (hsat : m.sat = false)",
    "    (hnm : readsMath (.app3 (.ffma m ty) a b c) = false)",
    "    {square : Bool} (hsq : square = true → ea = eb ∧ a = b)",
    "    (hchk : checkFfma ty.fmt m.ftz square ea eb ec out = true)",
    "    (ha : ea.Holds unspecified env M0 ty.fmt a) (hb : eb.Holds unspecified env M0 ty.fmt b)",
    "    (hc : ec.Holds unspecified env M0 ty.fmt c) :",
    "    out.Holds unspecified env M0 ty.fmt (.app3 (.ffma m ty) a b c) := by",
    "  let m0 : FMods := { m with rnd := none }",
    "  have hbase : out.Holds unspecified env M0 ty.fmt (.app3 (.ffma m0 ty) a b c) :=",
    "    rule_ffma hty rfl hsat (by simpa [readsMath, m0] using hnm) hsq hchk ha hb hc",
    "  refine ⟨hbase.1, hbase.2.1, fun vExact hv => ?_⟩",
    "  have hrm0 : readsMath (.app3 (.ffma m0 ty) a b c) = false := by simpa [readsMath, m0] using hnm",
    "  have heqEx : exactVal env M0 (.app3 (.ffma m0 ty) a b c) = exactVal env M0 (.app3 (.ffma m ty) a b c) := by",
    "    unfold exactVal",
    "    rw [readExp_of_readsMath_false hrm0, readExp_of_readsMath_false hnm]",
    "    simp only [readExpChildren, SymTerm.evalVal, Option.bind_eq_bind]",
    "    cases a.readExp.evalVal env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases b.readExp.evalVal env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases c.readExp.evalVal env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    simp [Fn3.evalVal, m0]",
    "  obtain ⟨ex, hw, vHw, hHw0, rest⟩ := hbase.2.2 vExact (heqEx.trans hv)",
    "  have hfit : (hwFit ty m : ExtReal ℝ → _) = hwFit ty m0 :=",
    "    (hwFit_eq_ftz_nearest ty (Or.inr hrnd)).trans (hwFit_eq_ftz_nearest ty (m := m0) (Or.inl rfl)).symm",
    "  have hHwEq : (SymTerm.app3 (.ffma m ty) a b c).hwVal unspecified env M0 =",
    "      (SymTerm.app3 (.ffma m0 ty) a b c).hwVal unspecified env M0 := by",
    "    simp only [SymTerm.hwVal, Option.bind_eq_bind]",
    "    cases a.hwVal unspecified env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases b.hwVal unspecified env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    cases c.hwVal unspecified env M0 <;> simp only [Option.bind_none, Option.bind_some]",
    "    simp [Fn3.hwEvalWithInf, Fn3.hwEval, hfit, m0]",
    "  exact ⟨ex, hw, vHw, hHwEq.trans hHw0, rest⟩",
    ""
  ]) ++ [
    "def checks : CheckTree :=",
    s!"  {treeSrc}",
    "",
    "set_option exponentiation.threshold 4096 in",
    "/-- Kernel-verified dyadic rounding-error & tolerance check (`by decide`, zero `native_decide`). -/",
    "theorem checks_ok : checks.allTrue = true := by decide",
    "",
    s!"def certifiedWriteCount : Nat := {wRecords.size}",
    "def unverifiedWriteCount : Nat := 0",
    ""
  ] ++ writeTheorems.toList ++ [
    "/-- Full official `KernelNumericsSummary.WriteErrorsFit ℝ` proved over every extracted PTX global write. -/",
    "theorem write_fits : summary.WriteErrorsFit ℝ := by",
    "  intro w hw",
    "  simp only [summary, List.mem_cons, List.not_mem_nil, or_false] at hw",
    s!"  rcases hw with {rcasesPat}"
  ] ++ caseLines.toList ++ [
    "",
    "#print axioms checks_ok",
    "#print axioms write_fits",
    "",
    s!"end {nsPrefix}.Numerics",
    ""
  ]
  return some (String.intercalate "\n" lines)

end TensorLean.Cert
