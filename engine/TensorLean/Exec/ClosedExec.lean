import PtxSem.Semantics.Structured.Syntax
import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.SymRegs
import PtxSem.Symbolic.ReadExp
import TensorLean.IR.Context
import TensorLean.Exec.LoopClose
import TensorLean.Exec.EpochPushPull
import TensorLean.Spec.SpecLower

/-!
# Generic Closed-Form Forward Symbolic Executor (`TensorLean.Exec.ClosedExec`)

Executes any structured PTX `Stmt` forward while closing loops, warp collectives, and
barrier-epoch shared-memory exchanges **inline** so downstream instructions (and final global
stores) hold true closed-form `PtxSem.Symbolic.SymTerm` expressions (TensorLean Paper §5.1–§5.3):
1. **Inline Loop Closing**: at `.doWhile body c`, executes the body symbolically, runs
   `LoopClose.closeLoopStub`, and substitutes closed-form counters (`init + trips * step`) and
   reductions (`Fn3.reduce op depth 0 trips body`) directly into the live `SymRegs`.
2. **Inline Barrier-Epoch Shared Memory**: records `st.shared` writes in the current epoch,
   advances the epoch at `bar.sync` / `mbarrier.try_wait.parity`, and resolves subsequent
   `ld.shared` reads via `unifyEpochAddr` (exact or affine index unification `warp ↦ lane`).
3. **Inline Warp Collective Folding**: detects 5-stage `shfl.sync.bfly` reduction chains and
   folds them into `Fn3.reduce op boundVar 0 32`.
4. **Global Load Lifting to `Fn1.specElem`**: uses `SpecLower.resolveSpecVarBindings` to lift
   global memory reads `[param_ptr + elemBytes * idx]` into canonical `Fn1.specElem` terms so
   the resulting closed global write `SymTerm` can be compared directly against `SpecExpr` via
   `Rewrite.CertSearch`.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Spec

/-- A single global store whose value has been closed across loops, warp collectives, and barriers. -/
structure ClosedGlobalWrite where
  site       : Nat
  guard      : SymTerm
  addr       : SymTerm
  rawVal     : SymTerm
  liftedVal  : SymTerm
  bytes      : Nat
  isFloat    : Bool
  deriving Repr

/-- Result of closed-form forward execution on a PTX kernel. -/
structure ClosedExecResult where
  writes        : List ClosedGlobalWrite
  closedLoops   : List ClosedLoop
  epochWrites   : List EpochWrite
  resolvedReads : List EpochReadMatch
  finalRegs     : SymRegs

private def ceConjoinGuard (g₁ g₂ : SymTerm) : SymTerm :=
  match g₁, g₂ with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

private def ceNegateGuard (g : SymTerm) : SymTerm :=
  match g with
  | .const 1 => .const 0
  | .const 0 => .const 1
  | x => SymTerm.mk1 .pnot x

private def ceFirstSite : Stmt → Nat
  | .skip => 0
  | .instr gi => gi.site
  | .seq s₁ s₂ => let a := ceFirstSite s₁; if a != 0 then a else ceFirstSite s₂
  | .ite _ s₁ s₂ => let a := ceFirstSite s₁; if a != 0 then a else ceFirstSite s₂
  | .doWhile body _ => ceFirstSite body

/-- Extract `(paramBaseOffset, byteOffsetTerm)` from an address `SymTerm` of the form
    `Var.param off .w64 + offset` (or bare `Var.param off .w64`). -/
def extractParamBaseOffset (addr : SymTerm) : Option (Nat × SymTerm) :=
  match addr with
  | .var (.param off .w64) => some (off, .const 0)
  | .app2 (.ibin .add _) (.var (.param off .w64)) offT => some (off, offT)
  | .app2 (.ibin .add _) offT (.var (.param off .w64)) => some (off, offT)
  | .app2 (.zbin .add _) (.var (.param off .w64)) offT => some (off, offT)
  | .app2 (.zbin .add _) offT (.var (.param off .w64)) => some (off, offT)
  | .app2 (.ibin .add _) inner (.const c) =>
    (extractParamBaseOffset inner).map fun (off, t) =>
      (off, SymTerm.mk2 (.zbin .add .int) t (.const c))
  | .app2 (.zbin .add _) inner (.const c) =>
    (extractParamBaseOffset inner).map fun (off, t) =>
      (off, SymTerm.mk2 (.zbin .add .int) t (.const c))
  | _ => none

/-- Divide a byte offset by `elemBytes` symbolically (recognizing `idx * elemBytes`, `idx << shift`,
    `mulWide idx elemBytes`, or constant 0). -/
def divideByteOffset (off : SymTerm) (elemBytes : Nat) : SymTerm :=
  if elemBytes ≤ 1 then off
  else
    let eb : Int := elemBytes
    match off with
    | .const 0 => .const 0
    | .const z => .const (z / eb)
    | .app2 (.mulWide _) idx (.const c) =>
      if c == eb then idx else SymTerm.mk2 (.zbin .ediv .int) off (.const eb)
    | .app2 (.mulWide _) (.const c) idx =>
      if c == eb then idx else SymTerm.mk2 (.zbin .ediv .int) off (.const eb)
    | .app2 (.ibin .mulLo _) idx (.const c) =>
      if c == eb then idx else SymTerm.mk2 (.zbin .ediv .int) off (.const eb)
    | .app2 (.zbin .mul _) idx (.const c) =>
      if c == eb then idx else SymTerm.mk2 (.zbin .ediv .int) off (.const eb)
    | .app2 (.shl _) idx (.const sh) =>
      if 0 ≤ sh && sh ≤ 6 && ((1 : Int) <<< sh.toNat) == eb then idx
      else SymTerm.mk2 (.zbin .ediv .int) off (.const eb)
    | .app2 (.zbin .add _) a b =>
      SymTerm.mk2 (.zbin .add .int) (divideByteOffset a elemBytes) (divideByteOffset b elemBytes)
    | .app2 (.ibin .add _) a b =>
      SymTerm.mk2 (.zbin .add .int) (divideByteOffset a elemBytes) (divideByteOffset b elemBytes)
    | _ => SymTerm.mk2 (.zbin .ediv .int) off (.const eb)

/-- Lift a global load address `addr` into `Fn1.specElem "input.<field>" ty (idxCons idx 0)`
    using the pointer bindings discovered from `OfficialSpecInfo`. -/
def liftGlobalReadToSpecElem (bindings : List SpecVarBinding) (inputItems : List (Nat × String × String × Bool))
    (addr : SymTerm) : Option SymTerm := do
  let (baseOff, byteOff) ← extractParamBaseOffset addr
  let b ← bindings.find? (fun x => x.isPointer && x.totalOffset == baseOff)
  let fieldName :=
    match inputItems.find? (fun (_, _, varNm, _) => varNm == b.srcVar) with
    | some (_, fld, _, _) => s!"input.{fld}"
    | none => s!"input.{b.srcVar}"
  let elemIdx := divideByteOffset byteOff b.elemBytes
  let elemTy : SpecElemTy := if b.isFloat then .real else .int
  let idxList := SymTerm.mk2 .idxCons elemIdx (.const 0)
  some (SymTerm.mk1 (.specElem fieldName elemTy) idxList)

/-- Mutable state for inline closed-form forward symbolic execution. -/
private structure CEState where
  regs          : SymRegs
  epoch         : Nat := 0
  loopDepth     : Nat := 0
  nextEvId      : Nat := 0
  epochWrites   : List EpochWrite := []
  resolvedReads : List EpochReadMatch := []
  globalReads   : Std.HashMap Nat SymTerm := {}
  closedLoops   : List ClosedLoop := []
  globalWrites  : List ClosedGlobalWrite := []

/-- Lift all recorded `Var.globalLoad site ...`, `Fn1.initCell w addr`, and scalar input `.param`
    occurrences inside `t` to `Fn1.specElem` using `bindings`. -/
partial def liftTermGlobalLoads (bindings : List SpecVarBinding)
    (inputItems : List (Nat × String × String × Bool))
    (globalReads : Std.HashMap Nat SymTerm) (t : SymTerm) : SymTerm :=
  let rec go : SymTerm → SymTerm
    | .const z => .const z
    | .unknown => .unknown
    | .var v =>
      match v with
      | .globalLoad site _ _ | .memRead site _ =>
        match globalReads.get? site with
        | some addr =>
          (liftGlobalReadToSpecElem bindings inputItems (go addr)).getD (.var v)
        | none => .var v
      | .param off _ =>
        -- Lift scalar input `.param` (e.g. `alpha`, `bias`) to `Fn1.specElem "input.<fld>" ty 0`
        match bindings.find? (fun b => !b.isPointer && b.totalOffset == off) with
        | some b =>
          match inputItems.find? (fun (_, _, varNm, hasLay) => !hasLay && varNm == b.srcVar) with
          | some (_, fld, _, _) =>
            let ty : SpecElemTy := if b.isFloat then .real else .int
            SymTerm.mk1 (.specElem s!"input.{fld}" ty) (.const 0)
          | none => .var v
        | none => .var v
      | _ => .var v
    | .app1 (.initCell w) addr =>
      let addr' := go addr
      (liftGlobalReadToSpecElem bindings inputItems addr').getD (SymTerm.mk1 (.initCell w) addr')
    | .app1 f a => SymTerm.mk1 f (go a)
    | .app2 f a b => SymTerm.mk2 f (go a) (go b)
    | .app3 f a b c => SymTerm.mk3 f (go a) (go b) (go c)
  go t

/-- Extract the logical output element index from a global store address `gw.addr` using `bindings`. -/
def extractWriteElemIndex (bindings : List SpecVarBinding) (gw : ClosedGlobalWrite) : Option SymTerm := do
  let (baseOff, byteOff) ← extractParamBaseOffset gw.addr
  let b ← bindings.find? (fun x => x.isPointer && x.totalOffset == baseOff)
  some (divideByteOffset byteOff b.elemBytes)

/-- Check whether an instruction's store `ITy` holds a floating-point value. -/
private def isFloatStoreType (t : ITy) : Bool :=
  t.basic == .f

/-- Register key of the destination of a `.ld` instruction (for inline shared-memory resolution). -/
private def ldDstRegKey? (i : Instr) : Option RegKey :=
  match i with
  | .ld _ _ w d _ =>
    let cls : Nat := match w with | .w16 => 1 | .w32 => 2 | .w64 => 3 | _ => 2
    some (cls, d.idx)
  | _ => none

/-- Walk `Stmt` forward with inline loop closing, barrier-epoch shared resolution, and
    warp-butterfly reduction folding. -/
private partial def execClosedStmt (L : Launch Unit)
    (bindings : List SpecVarBinding) (inputItems : List (Nat × String × String × Bool))
    (pathGuard : SymTerm) (st : CEState) : Stmt → CEState
  | .skip => st
  | .instr gi =>
    let g := match gi.guard with
      | none => pathGuard
      | some ig => ceConjoinGuard pathGuard (st.regs.guard ig)
    let stepped := SymRegs.step L st.regs gi.instr gi.site (lanes := true) (strong := gi.strong)
    let regs0 := match gi.guard with
      | none => stepped
      | some ig =>
        match st.regs.guard ig with
        | .const 1 => stepped
        | .const 0 => st.regs
        | cond => SymRegs.merge cond stepped st.regs
    match gi.instr with
    | .ld .global _ _ _ addr =>
      let gAddr := st.regs.addr addr
      { st with
        regs := regs0
        globalReads := st.globalReads.insert gi.site gAddr
        nextEvId := st.nextEvId + 1 }
    | .ld .shared t _ _ addr =>
      let rAddr := st.regs.addr addr
      let cands := st.epochWrites.filter fun w => w.epoch < st.epoch
      let best? := cands.foldl (init := (none : Option (EpochWrite × SymTerm × String))) fun acc w =>
        match unifyEpochAddr w.addr rAddr w.val with
        | none => acc
        | some (v, tag) =>
          match acc with
          | none => some (w, v, tag)
          | some (prevW, _, _) => if w.epoch ≥ prevW.epoch then some (w, v, tag) else acc
      match best?, ldDstRegKey? gi.instr with
      | some (w, v, tag), some rk =>
        let m : EpochReadMatch := {
          readEventId := st.nextEvId, readSite := gi.site, readEpoch := st.epoch,
          writeEventId := w.eventId, writeSite := w.site, writeEpoch := w.epoch,
          resolvedVal := v, unifiedVia := tag
        }
        -- Also record under `(class, idx)` in `regs0` directly so downstream ops see `v`
        let regs1 := { regs0 with map := regs0.map.insert rk v }
        { st with
          regs := regs1
          resolvedReads := st.resolvedReads ++ [m]
          nextEvId := st.nextEvId + 1 }
      | _, _ =>
        let _ := t
        { st with regs := regs0, nextEvId := st.nextEvId + 1 }
    | .st .shared t _ addr src =>
      let wAddr := st.regs.addr addr
      let wVal := foldWarpReduce32 (st.loopDepth + 1) (st.regs.opnd src)
      let ew : EpochWrite := {
        eventId := st.nextEvId, site := gi.site, groupId := 0,
        epoch := st.epoch, space := .shared, addr := wAddr, bytes := t.width.bytes,
        guard := g, val := wVal
      }
      { st with
        regs := regs0
        epochWrites := st.epochWrites ++ [ew]
        nextEvId := st.nextEvId + 1 }
    | .st .global t _ addr src =>
      let wAddr := st.regs.addr addr
      let rawV := foldWarpReduce32 (st.loopDepth + 2) (st.regs.opnd src)
      let liftedV := liftTermGlobalLoads bindings inputItems st.globalReads rawV
      let gw : ClosedGlobalWrite := {
        site := gi.site, guard := g, addr := wAddr,
        rawVal := rawV, liftedVal := liftedV,
        bytes := t.width.bytes, isFloat := isFloatStoreType t
      }
      { st with
        regs := regs0
        globalWrites := st.globalWrites ++ [gw]
        nextEvId := st.nextEvId + 1 }
    | .bar true _ _ | .mbarTryWaitParity _ _ _ | .wgmmaWait _ | .cpAsyncWait _ | .cpAsyncWaitAll | .tcWait _ | .clusterWait =>
      { st with regs := regs0, epoch := st.epoch + 1, nextEvId := st.nextEvId + 1 }
    | _ =>
      { st with regs := regs0, nextEvId := st.nextEvId + 1 }
  | .seq s₁ s₂ =>
    let mid := execClosedStmt L bindings inputItems pathGuard st s₁
    execClosedStmt L bindings inputItems pathGuard mid s₂
  | .ite c s₁ s₂ =>
    let cond := st.regs.guard c
    let stT := execClosedStmt L bindings inputItems (ceConjoinGuard pathGuard cond) st s₁
    let stF := execClosedStmt L bindings inputItems (ceConjoinGuard pathGuard (ceNegateGuard cond))
      { st with nextEvId := stT.nextEvId, globalReads := stT.globalReads } s₂
    let newWritesT := stT.globalWrites.drop st.globalWrites.length
    let newWritesF := stF.globalWrites.drop st.globalWrites.length
    let newEpochW := stT.epochWrites.drop st.epochWrites.length ++ stF.epochWrites.drop st.epochWrites.length
    let newResolved := stT.resolvedReads.drop st.resolvedReads.length ++ stF.resolvedReads.drop st.resolvedReads.length
    let newLoops := stT.closedLoops.drop st.closedLoops.length ++ stF.closedLoops.drop st.closedLoops.length
    { st with
      regs := SymRegs.merge cond stT.regs stF.regs
      epoch := max stT.epoch stF.epoch
      nextEvId := max stT.nextEvId stF.nextEvId
      epochWrites := st.epochWrites ++ newEpochW
      resolvedReads := st.resolvedReads ++ newResolved
      globalReads := stF.globalReads
      closedLoops := st.closedLoops ++ newLoops
      globalWrites := st.globalWrites ++ newWritesT ++ newWritesF }
  | .doWhile body c =>
    let headerSite := ceFirstSite body
    let bodyOut := execClosedStmt L bindings inputItems pathGuard
      { st with loopDepth := st.loopDepth + 1 } body
    let stub : LoopSummaryStub := {
      groupId := 0
      headerSite := headerSite
      condGuard := c
      bodyEvents := []
      entryRegs := st.regs
      stepRegs := bodyOut.regs
      exitCond := bodyOut.regs.guard c
    }
    let cl := closeLoopStub stub st.loopDepth
    { bodyOut with
      regs := cl.closedRegs
      loopDepth := st.loopDepth
      closedLoops := bodyOut.closedLoops ++ [cl] }

/-- Run generic closed-form forward symbolic execution on a kernel `AnalysisCtx` and optional
    `OfficialSpecInfo`, returning closed-form `SymTerm`s for every global write. -/
def runClosedKernel (ctx : TensorLean.IR.AnalysisCtx)
    (specInfo : Option OfficialSpecInfo := none) : ClosedExecResult :=
  let L := ctx.defaultLaunch
  let bindings := (specInfo.map resolveSpecVarBindings).getD []
  let inputItems := (specInfo.map (·.inputVarItems)).getD []
  let initSt : CEState := { regs := SymRegs.atLaunch L }
  let fin := execClosedStmt L bindings inputItems (.const 1) initSt ctx.stmt
  { writes := fin.globalWrites
    closedLoops := fin.closedLoops
    epochWrites := fin.epochWrites
    resolvedReads := fin.resolvedReads
    finalRegs := fin.regs }

end TensorLean.Exec
