import TensorLean.Lift.TmaWgmmaLift
import TensorLean.Exec.GroupRun
import TensorLean.Spec.TmaPhaseTrace

namespace TensorLean.Lift

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Spec.WgmmaTmaSource

/-- Static geometry for a descriptor evaluated at a particular lane.
    The original site and descriptor bits survive emission. A matching box
    alone leaves liveness, buffer generation, and read-from open. -/
structure WgBoxUse where
  issueSite : Nat
  operandA : Bool
  thread : Nat
  loadSite : Nat
  mapOffset : Nat
  operand : Operand
  box : Box
  deriving Repr, DecidableEq

-- Keep the opcode check independent of descriptor evaluation. Some TMA
-- forms share the same symbolic event but have different copy semantics.
private def ordinarySites (stmt : Stmt) (loads : List Nat) : List Nat :=
  match stmt with
  | .skip => loads
  | .instr g => match g.instr with
    | .tmaLoad _ _ _ _ false none false => g.site :: loads
    | _ => loads
  | .seq a b | .ite _ a b => ordinarySites a (ordinarySites b loads)
  | .doWhile body _ => ordinarySites body loads

private abbrev Bf16OperandSite := Nat × Bool × Bool × Nat × Nat

private def operandSites (stmt : Stmt) (sites : List Bf16OperandSite) : List Bf16OperandSite :=
  match stmt with
  | .skip => sites
  | .instr g => match g.instr with
    | .wgmma shape ty _ a _ _ _ _ ta tb =>
      let sites := if ty.b == .bf16 then (g.site, false, !tb, shape.n, shape.k) :: sites else sites
      match a with
      | .desc _ => if ty.a == .bf16 then (g.site, true, !ta, 64, shape.k) :: sites else sites
      | .regs _ => sites
    | _ => sites
  | .seq a b | .ite _ a b => operandSites a (operandSites b sites)
  | .doWhile body _ => operandSites body sites

private def sitesMatch (loads : List Nat) (operands : List Bf16OperandSite) (w : WgBoxUse) : Bool :=
  loads.contains w.loadSite && w.box.elem == .w16 && w.operand.elemBytes == 2 &&
    operands.contains (w.issueSite, w.operandA, w.operand.kMajor, w.operand.rows, w.operand.depth)

/-- Recheck the producer and consumer instruction forms against the
    structured PTX, independently of the symbolic geometry result. -/
def checkWgBoxSites (stmt : Stmt) (boxes : List WgBoxUse) : Bool :=
  boxes.all (sitesMatch (ordinarySites stmt []) (operandSites stmt []))

/-- For the given contraction sites, try the concrete descriptor at each
    warpgroup leader. Emit only a unique box whose entire address range
    is validated by the shared-address checker. -/
def synthesizeWgBoxUses (report : TmaWgmmaLiftReport) (sites : List Nat)
    (stmt : Stmt) (traces : List TensorLean.Exec.GroupTrace) : List WgBoxUse :=
  let candidates := traces.flatMap fun trace => trace.events.flatMap fun event =>
    if !sites.contains event.site then [] else
    match event.kind with
    | .wgmmaIssue _ shape _ aDesc? bDesc transA transB eA eB =>
      let operands := (aDesc?.toList.map fun a => (true, a, !transA, eA, 64)) ++
        [(false, bDesc, !transB, eB, shape.n)]
      operands.flatMap fun (isA, desc, kMajor, elem, rows) =>
        (trace.group.threads.filter (fun tid => tid % 128 == 0)).filterMap fun tid => do
          let raw ← desc.evalAt tid
          if raw < 0 || raw ≥ 2 ^ 64 then none else
            let operand : Operand := ⟨raw.toNat, kMajor, elem, rows, shape.k⟩
            let found := report.tmaLoads.filterMap fun load => do
              let layout ← load.layout?
              let .const base := load.smemBase | none
              if base < 0 || layout.boxDims.isEmpty || layout.boxDims.any (· == 0) then none else
                let box : Box := ⟨base.toNat, layout.boxDims, layout.elemWidth, load.swizzleMode⟩
                if covers operand box then
                  some (⟨event.site, isA, tid, load.site, load.tmapOffset, operand, box⟩ : WgBoxUse)
                else none
            match found with
            | [one] => some one
            | _ => none
    | _ => []
  (candidates.filter (sitesMatch (ordinarySites stmt []) (operandSites stmt []))).eraseDups

/-- Byte budget reconstructed from one straight-line arrival and the
    ordinary tensor loads on its barrier. Event guards and runtime phase
    membership are still obligations of the execution proof. -/
structure TmaPhaseBudget where
  barrier : Nat
  arrivalSite : Nat
  copies : List (Nat × Nat) -- PTX site and transfer bytes
  expectedBytes : Nat
  deriving Repr

def TmaPhaseBudget.check (b : TmaPhaseBudget) : Bool :=
  !b.copies.isEmpty && b.copies.all (fun copy => 0 < copy.2) &&
    (b.copies.map Prod.snd).sum == b.expectedBytes

/-- The checked budget suffices for any completion order of those copies
    in the same runtime phase. -/
theorem TmaPhaseBudget.releases (b : TmaPhaseBudget) (checked : b.check = true)
    (mb : MBar) (arrived : mb.pending = 0) (expected : mb.tx = (b.expectedBytes : Int))
    (earlier : List Nat) (last : Nat)
    (order : (earlier ++ [last]).Perm (b.copies.map Prod.snd)) :
    (earlier.foldl MBar.completeTx mb).parityComplete mb.phase = false ∧
    ((earlier ++ [last]).foldl MBar.completeTx mb).parityComplete mb.phase = true := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at checked
  have present : last ∈ b.copies.map Prod.snd := order.mem_iff.mp (by simp)
  obtain ⟨copy, hCopy, rfl⟩ := List.mem_map.mp present
  have positive : 0 < copy.2 := by
    simpa using List.all_eq_true.mp checked.1.2 copy hCopy
  have total := order.sum_eq
  simp [List.sum_append, checked.2] at total
  exact completeTx_batch mb earlier copy.2 arrived positive (by omega)

/-- Apply a byte budget to actual completed TMA operations. The start state
    identifies the full barrier generation whose parity is being tested. -/
theorem TmaPhaseBudget.releasesOnTrace
    {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] [FloorRing K]
    [Spec.Transcendental K] (b : TmaPhaseBudget) (checked : b.check = true)
    {before after : CTAShared K} {mb : MBar}
    (start : before.mbar b.barrier = some mb)
    (arrived : mb.pending = 0) (expected : mb.tx = (b.expectedBytes : Int))
    (earlier : List Nat) (last : Nat)
    (order : (earlier ++ [last]).Perm (b.copies.map Prod.snd))
    (trace : TmaCompletions b.barrier (earlier ++ [last]) before after) :
    (after.mbar b.barrier).map (·.parityComplete mb.phase) = some true := by
  rw [trace.barrier start]
  exact congrArg some (b.releases checked mb arrived expected earlier last order).2

/-- The original consumer wait can use the generated byte budget on a
    prefix of a CTA trace, independently of the async completion order. -/
theorem TmaPhaseBudget.waitOnCtaTrace
    {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K] [FloorRing K]
    [Spec.Transcendental K] (b : TmaPhaseBudget) (checked : b.check = true)
    {n : Nat} {L : Launch K} {before waiting : SCTAConfig K n} {mb : MBar}
    {done todo : List TensorLean.Spec.TmaPhaseTrace.Transfer}
    (steps : TensorLean.Spec.TmaPhaseTrace.PhaseSteps L b.barrier done before waiting)
    (start : before.sh.mbar b.barrier = some mb) (arrived : mb.pending = 0)
    (expected : mb.tx = (b.expectedBytes : Int))
    (plan : List (Nat × TensorLean.Spec.TmaPhaseTrace.Transfer))
    (sizes : plan.map (fun (site, copy) => (site, copy.bytes)) = b.copies)
    (order : (done ++ todo).Perm (plan.map Prod.snd))
    {tid : Fin n} {dest : Reg .pred} {addr : Address B32}
    {parity : PtxSem.Semantics.Operand B32} {raw : Addr} {q : Int}
    (address : (waiting.threads tid).th.addr? addr = some raw)
    (cell : L.sharedCell tid.val false raw = some b.barrier)
    (par : ((waiting.threads tid).th.eval parity).bits? .w32 = some q)
    (phase : q.toNat % 2 = mb.phase % 2) :
    exec L tid.val (.mbarTryWaitParity dest addr parity) (waiting.threads tid).th waiting.sh =
      .next ((waiting.threads tid).th.set dest (decide (todo = []))).next waiting.sh := by
  simp only [check, Bool.and_eq_true, beq_iff_eq] at checked
  let bytes := TensorLean.Spec.TmaPhaseTrace.Transfer.bytes
  have bytesOrder : ((done.map bytes) ++ todo.map bytes).Perm (b.copies.map Prod.snd) := by
    rw [← List.map_append, ← sizes, List.map_map]
    simpa [List.map_map, bytes, Function.comp_def] using order.map bytes
  have total := bytesOrder.sum_eq.trans checked.2
  have positive : ∀ x ∈ done.map bytes ++ todo.map bytes, 0 < x := by
    intro x hx
    obtain ⟨copy, hc, rfl⟩ := List.mem_map.mp (bytesOrder.mem_iff.mp hx)
    simpa using List.all_eq_true.mp checked.1.2 copy hc
  have hNonempty : done.map bytes ++ todo.map bytes ≠ [] := by
    intro h
    have he := bytesOrder.length_eq
    rw [h, List.length_nil, List.length_map, eq_comm, List.length_eq_zero_iff] at he
    simp [he] at checked
  have result := steps.execWait (dest := dest) start arrived (by rw [total]; exact expected)
    positive hNonempty address cell par phase
  simpa using result

private def transferBytes (report : TmaWgmmaLiftReport) (event : SymEvent) : Option Nat := do
  let .tmaLoad _ tmap _ _ _ := event.kind | none
  let offset ← extractTmapOffset tmap
  let sizes := (report.tmaLoads.filterMap fun l => do
    if l.site != event.site || l.tmapOffset != offset then none else
      let layout ← l.layout?
      if layout.boxDims.isEmpty || layout.boxDims.any (· == 0) then none else
        some (layout.boxDims.foldl (· * ·) 1 * layout.elemWidth.bytes)).eraseDups
  match sizes with
  | [n] => some n
  | _ => none

/-- Find candidate byte budgets only for the producers needed by the
    initial WGMMA operands. Never introduce a happens-before edge from a
    byte total alone. -/
def synthesizeInitialTmaBudgets (stmt : Stmt) (report : TmaWgmmaLiftReport)
    (uses : List WgBoxUse) (traces : List TensorLean.Exec.GroupTrace) : List TmaPhaseBudget := Id.run do
  let loads := ordinarySites stmt []
  let producers := (uses.map (·.loadSite)).eraseDups
  let events := (traces.flatMap (·.events)).zipIdx
  let mut budgets := []
  for (arrival, arrivalIndex) in events do
    let .mbarArrive (.const bar) (.const 1) (some (.const expected)) := arrival.kind
      | continue
    if !arrival.loopSites.isEmpty || bar < 0 || expected ≤ 0 then continue
    let mut uniqueArrival := true
    let mut transfers := []
    for (event, eventIndex) in events do
      if !event.loopSites.isEmpty then continue
      match event.kind with
      | .mbarArrive (.const addr) .. | .mbarExpectTx (.const addr) _ =>
        if addr == bar && event.id != arrival.id then uniqueArrival := false
      | .tmaLoad _ _ _ (.const addr) _ =>
        if addr == bar then transfers := (event, eventIndex) :: transfers
      | _ => pure ()
    if !uniqueArrival || !transfers.any (fun (e, _) => producers.contains e.site) then continue
    if !transfers.all (fun (e, i) => e.groupId == arrival.groupId && arrivalIndex < i &&
        loads.contains e.site) then continue
    let copies := transfers.reverse.filterMap fun (e, _) => (transferBytes report e).map (e.site, ·)
    if copies.length != transfers.length then continue
    let budget : TmaPhaseBudget := ⟨bar.toNat, arrival.site, copies, expected.toNat⟩
    if budget.check then budgets := budget :: budgets
  return budgets.reverse

/-- One unpredicated polling loop. Its back edge tests the negation of
    the predicate written by the wait. -/
private def spinSite? (body : Stmt) (condition : Guard) : Option Nat := do
  let .instr g := body | none
  let .mbarTryWaitParity dest _ _ := g.instr | none
  if g.guard.isNone && condition.neg && condition.pred.idx == dest.idx then some g.site else none

private structure WaitFlow where
  passed : Bool := false
  probe : Option Nat := none
  coversIssue : Bool := true

/-- Every path to the issue must pass a polling loop or take a branch
    proving that a nonblocking test returned true. Track the probe only
    while its predicate is live. -/
private def mustPassWait (waits : List Nat) (issue : Nat) (flow : WaitFlow) : Stmt → WaitFlow
  | .skip => flow
  | .instr g =>
    let probe := match g.instr with
      | .mbarTryWaitParity p _ _ =>
        if waits.contains g.site && g.guard.isNone then some p.idx
        else if flow.probe == some p.idx then none else flow.probe
      | _ => flow.probe.filter fun p => !g.instr.dsts.contains (.pred, p)
    { flow with probe, coversIssue := flow.coversIssue && (g.site != issue || flow.passed) }
  | .seq a b =>
    mustPassWait waits issue (mustPassWait waits issue flow a) b
  | .ite guard a b =>
    let isProbe := flow.probe == some guard.pred.idx
    let left := mustPassWait waits issue { flow with passed := flow.passed || (isProbe && !guard.neg) } a
    let right := mustPassWait waits issue { flow with passed := flow.passed || (isProbe && guard.neg) } b
    ⟨left.passed && right.passed, if left.probe == right.probe then left.probe else none,
      left.coversIssue && right.coversIssue⟩
  | .doWhile body cond =>
    -- The inherited probe is valid only in the first iteration.
    let once := mustPassWait waits issue { flow with probe := none } body
    let spun := (spinSite? body cond).any (waits.contains ·)
    ⟨once.passed || spun, none, once.coversIssue⟩

structure WgSpinHandoff where
  issueSite : Nat
  loadSite : Nat
  thread : Nat
  barrier : Nat
  waitSites : List Nat
  deriving Repr, DecidableEq

def WgSpinHandoff.checkControl (h : WgSpinHandoff) (stmt : Stmt) : Bool :=
  (operandSites stmt []).any (fun (site, _, _, _, _) => site == h.issueSite) &&
    !h.waitSites.isEmpty && (mustPassWait h.waitSites h.issueSite {} stmt).coversIssue

/-- Bind a producer budget to a polling wait dominating the consumer issue.
    Barrier addresses and parity come from the thread group's symbolic
    state. A dynamic proof still has to identify the phase and the operations. -/
def synthesizeWgSpinHandoffs (stmt : Stmt) (uses : List WgBoxUse)
    (budgets : List TmaPhaseBudget) (traces : List TensorLean.Exec.GroupTrace) : List WgSpinHandoff :=
  (uses.filterMap fun use => do
    let [budget] := budgets.filter (fun b => b.copies.any (·.1 == use.loadSite)) | none
    let [trace] := traces.filter (fun t => t.group.threads.contains use.thread) | none
    let preceding := trace.events.takeWhile (·.site != use.issueSite)
    let waits := (preceding.filterMap fun e => do
      let .mbarWait (.const address) (.const 0) := e.kind | none
      if address == (budget.barrier : Int) && (e.loopSites.isEmpty || e.loopSites == [e.site]) then
        some e.site else none).eraseDups
    let h : WgSpinHandoff := ⟨use.issueSite, use.loadSite, use.thread, budget.barrier, waits⟩
    if !waits.isEmpty && h.checkControl stmt then some h else none).eraseDups

/-- Shared-memory destinations of two loads covered by initial phase budgets. -/
structure TmaSiblingCopy where
  producerSite : Nat
  otherSite : Nat
  producer : Box
  other : Box
  deriving Repr

def TmaSiblingCopy.check (c : TmaSiblingCopy) : Bool :=
  c.producer.elem == .w16 && c.other.elem == .w16 && c.producer.disjoint c.other

theorem TmaSiblingCopy.provesDisjoint (c : TmaSiblingCopy) (ok : c.check = true) :
    c.producer.disjoint c.other = true :=
  (Bool.and_eq_true_iff.mp ok).2

def synthesizeTmaSiblingCopies (report : TmaWgmmaLiftReport) (uses : List WgBoxUse)
    (budgets : List TmaPhaseBudget) : List TmaSiblingCopy := Id.run do
  let copySites := (budgets.flatMap (fun b => b.copies.map Prod.fst)).eraseDups
  let boxes := copySites.filterMap fun site => do
    let [load] := report.tmaLoads.filter (·.site == site) | none
    let layout ← load.layout?
    let .const base := load.smemBase | none
    if base < 0 || layout.boxDims.isEmpty || layout.boxDims.any (· == 0) then none else
      some (site, (⟨base.toNat, layout.boxDims, layout.elemWidth, load.swizzleMode⟩ : Box))
  let mut witnesses := []
  for (site, box) in boxes do
    if !(uses.any (fun use => use.loadSite == site && use.box == box)) then continue
    for (otherSite, other) in boxes do
      let pair : TmaSiblingCopy := ⟨site, otherSite, box, other⟩
      if site != otherSite && pair.check then witnesses := pair :: witnesses
  return witnesses.reverse

end TensorLean.Lift
