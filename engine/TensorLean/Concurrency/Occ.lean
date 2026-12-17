import PtxSem.Symbolic.SymTerm
import TensorLean.IR.Events

/-!
# Synchronization Occurrence Counters (`TensorLean.Concurrency.Occ`)

Implements TensorLean's static occurrence numbering for synchronization matching (Paper §3.2):
- **mbarrier arrive**: `occ_b^arrive(e) = ⌊(∑_{e' ≺_po e} 1[e' arrives on b]) / a_b⌋`
- **mbarrier wait (parity)**: `occ_b^wait(w) = -q(w₁) + ∑_{w₁ ≺_po w' ⪯_po w} 1[w' flips parity on b]`
- **TMA complete_tx**: `occ_b^tma(e) = ⌊(∑_{e' ≺_po e} bytes_b(e')) / x_b⌋`
- **WGMMA issue / wait_group N**:
  - `occ_g^mma(e) = ∑_{e' ≺_po e} 1[e'.op = .commitGroup g]`
  - `occ_g^wg(w) = ∑_{e' ≺_po w} 1[e'.op = .commitGroup g] - N`
- **Named barrier (`bar.sync`/`bar.arrive`)**, **Cluster barrier**, **cp.async**, and **tcgen05**
  are counted analogously along program order (and lifted to loop recurrences when inside loops).
-/

namespace TensorLean.Concurrency

open PtxSem.Symbolic TensorLean.IR

/-- Role of an event in synchronization occurrence matching. -/
inductive OccRole where
  | mbarArrive (mbar : SymTerm)
  | mbarWait (mbar : SymTerm) (parity : SymTerm)
  | tmaTx (mbar : SymTerm) (txBytes : SymTerm)
  | wgmmaIssue (wg : Nat)
  | wgmmaWait (wg : Nat) (pending : Nat)
  | cpAsyncIssue
  | cpAsyncWait (pending : Nat)
  | namedBarArrive (barId : SymTerm)
  | namedBarWait (barId : SymTerm)
  | clusterArrive
  | clusterWait
  | tcCommit (mbar : SymTerm)
  | tcWait (ld : Bool)
  deriving Repr

/-- Computed static occurrence stamp attached to a synchronization event. -/
structure OccStamp where
  eventId : Nat
  groupId : Nat
  role    : OccRole
  occ     : SymTerm
  deriving Repr

/-- Per-barrier phase configuration parameters (`a_b` expected arrivals per phase, `x_b` expected tx bytes per phase). -/
structure BarrierSpec where
  mbarAddr       : SymTerm
  expectedArrive : SymTerm := .const 1
  expectedTx     : SymTerm := .const 1
  deriving Repr

private def zAdd (a b : SymTerm) : SymTerm :=
  match a, b with
  | .const 0, x => x
  | x, .const 0 => x
  | .const x, .const y => .const (x + y)
  | x, y => SymTerm.mk2 (.zbin .add .int) x y

private def zSub (a b : SymTerm) : SymTerm :=
  match a, b with
  | x, .const 0 => x
  | .const x, .const y => .const (x - y)
  | x, y => SymTerm.mk2 (.zbin .sub .int) x y

private def zFloorDiv (a b : SymTerm) : SymTerm :=
  match b with
  | .const 1 => a
  | _ => SymTerm.mk2 (.zbin .ediv .int) a b

/-- Compute static straight-line `OccStamp`s for a single thread group's PO-ordered events.
Loop-carried `occ` increments are composed with `TensorLean.Loop.Semiring` recurrences. -/
def computeGroupOccs (events : List SymEvent) (barSpecs : List BarrierSpec := []) : List OccStamp := Id.run do
  let mut stamps : List OccStamp := []
  let mut mbarArrives : List (SymTerm × SymTerm) := []
  let mut mbarTxBytes : List (SymTerm × SymTerm) := []
  let mut mbarWaits : List (SymTerm × SymTerm × Option SymTerm) := [] -- (mbar, occ, lastParity)
  let mut namedBarCounts : List (SymTerm × SymTerm) := []
  let mut wgmmaCommits : Nat := 0
  let mut cpAsyncCommits : Nat := 0
  let mut clusterArrives : Nat := 0
  let mut clusterWaits : Nat := 0
  let mut tcWaits : Nat := 0

  let getCount (tbl : List (SymTerm × SymTerm)) (k : SymTerm) : SymTerm :=
    (tbl.find? (fun p => p.1 == k)).map (·.2) |>.getD (.const 0)

  let setCount (tbl : List (SymTerm × SymTerm)) (k v : SymTerm) : List (SymTerm × SymTerm) :=
    if tbl.any (fun p => p.1 == k) then
      tbl.map fun p => if p.1 == k then (k, v) else p
    else
      (k, v) :: tbl

  let lookupBarSpec (mbar : SymTerm) : BarrierSpec :=
    (barSpecs.find? fun s => s.mbarAddr == mbar).getD { mbarAddr := mbar }

  for ev in events do
    match ev.kind with
    | .mbarArrive mbar cnt _ =>
      let prev := getCount mbarArrives mbar
      let spec := lookupBarSpec mbar
      let occ := zFloorDiv prev spec.expectedArrive
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .mbarArrive mbar, occ := occ }]
      mbarArrives := setCount mbarArrives mbar (zAdd prev cnt)
    | .tmaLoad _ _ _ mbar txBytes =>
      let prev := getCount mbarTxBytes mbar
      let spec := lookupBarSpec mbar
      let occ := zFloorDiv prev spec.expectedTx
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .tmaTx mbar txBytes, occ := occ }]
      mbarTxBytes := setCount mbarTxBytes mbar (zAdd prev txBytes)
    | .mbarWait mbar parity =>
      let mut occ : SymTerm := .const 0
      match mbarWaits.find? (fun e => e.1 == mbar) with
      | none =>
        -- First wait: -q(w₁)
        let initOcc := zSub (.const 0) parity
        mbarWaits := (mbar, initOcc, some parity) :: mbarWaits
        occ := initOcc
      | some (_, prevOcc, prevPar) =>
        let flipped := match prevPar with
          | some p => if p == parity then (.const 0) else (.const 1)
          | none => .const 1
        let nextOcc := zAdd prevOcc flipped
        mbarWaits := mbarWaits.map fun e => if e.1 == mbar then (mbar, nextOcc, some parity) else e
        occ := nextOcc
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .mbarWait mbar parity, occ := occ }]
    | .wgmmaIssue wg .. =>
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .wgmmaIssue wg, occ := .const wgmmaCommits }]
    | .wgmmaCommit _ =>
      wgmmaCommits := wgmmaCommits + 1
    | .wgmmaWait wg n =>
      let occ := zSub (.const wgmmaCommits) (.const n)
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .wgmmaWait wg n, occ := occ }]
    | .cpAsync .. =>
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .cpAsyncIssue, occ := .const cpAsyncCommits }]
    | .cpAsyncCommit =>
      cpAsyncCommits := cpAsyncCommits + 1
    | .cpAsyncWait n =>
      let occ := zSub (.const cpAsyncCommits) (.const n)
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .cpAsyncWait n, occ := occ }]
    | .barArrive id _ =>
      let prev := getCount namedBarCounts id
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .namedBarArrive id, occ := prev }]
      namedBarCounts := setCount namedBarCounts id (zAdd prev (.const 1))
    | .barSync id _ =>
      let prev := getCount namedBarCounts id
      stamps := stamps ++ [
        { eventId := ev.id, groupId := ev.groupId, role := .namedBarArrive id, occ := prev },
        { eventId := ev.id, groupId := ev.groupId, role := .namedBarWait id, occ := prev }
      ]
      namedBarCounts := setCount namedBarCounts id (zAdd prev (.const 1))
    | .clusterArrive _ =>
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .clusterArrive, occ := .const clusterArrives }]
      clusterArrives := clusterArrives + 1
    | .clusterWait =>
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .clusterWait, occ := .const clusterWaits }]
      clusterWaits := clusterWaits + 1
    | .tcCommit mbar =>
      let prev := getCount mbarArrives mbar
      let spec := lookupBarSpec mbar
      let occ := zFloorDiv prev spec.expectedArrive
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .tcCommit mbar, occ := occ }]
      mbarArrives := setCount mbarArrives mbar (zAdd prev (.const 1))
    | .tcWait ld =>
      stamps := stamps ++ [{ eventId := ev.id, groupId := ev.groupId, role := .tcWait ld, occ := .const tcWaits }]
      tcWaits := tcWaits + 1
    | _ => pure ()
  pure stamps

/-- Loop-carried occurrence recurrence `occ(iter) = base + iter * stepPerIter` (Paper §3.2). -/
structure LoopOccRecurrence where
  eventId     : Nat
  groupId     : Nat
  role        : OccRole
  loopDepth   : Nat
  baseOcc     : SymTerm
  stepPerIter : SymTerm
  deriving Repr

/-- Producer-consumer loop iteration matching `srcIter = scale * dstIter + offset` (e.g.,
`np = nc` for `mbar_full`, and `nc = np - 2` for double-buffered `mbar_empty` in FA-3 Figure 9). -/
structure IterMatch where
  srcEventId : Nat
  dstEventId : Nat
  srcDepth   : Nat
  dstDepth   : Nat
  scale      : Int := 1
  offset     : Int := 0
  deriving Repr, DecidableEq

/-- Solve constant-step linear iteration matching `b_s + k_s * d_s = b_d + k_d * d_d` when `d_s = d_d > 0`. -/
def solveLinearIterMatch (src dst : LoopOccRecurrence) : Option IterMatch :=
  match src.baseOcc, src.stepPerIter, dst.baseOcc, dst.stepPerIter with
  | .const bs, .const ds, .const bd, .const dd =>
    if ds > 0 && ds == dd && (bd - bs) % ds == 0 then
      some {
        srcEventId := src.eventId
        dstEventId := dst.eventId
        srcDepth := src.loopDepth
        dstDepth := dst.loopDepth
        scale := 1
        offset := (bd - bs) / ds
      }
    else none
  | _, _, _, _ => none

/-- Compute loop-carried `LoopOccRecurrence` for synchronization events inside a loop body. -/
def computeLoopOccs (bodyEvents : List SymEvent) (loopDepth : Nat := 0)
    (barSpecs : List BarrierSpec := []) : List LoopOccRecurrence :=
  let stamps := computeGroupOccs bodyEvents barSpecs
  stamps.map fun st =>
    -- Count how many times the same sync object is triggered per loop iteration
    let perIter : Int := stamps.foldl (init := 0) fun acc s =>
      match st.role, s.role with
      | .mbarArrive b₁, .mbarArrive b₂ => if b₁ == b₂ then acc + 1 else acc
      | .mbarWait b₁ _, .mbarWait b₂ _ => if b₁ == b₂ then acc + 1 else acc
      | .tmaTx b₁ _, .tmaTx b₂ _ => if b₁ == b₂ then acc + 1 else acc
      | .namedBarArrive b₁, .namedBarArrive b₂ => if b₁ == b₂ then acc + 1 else acc
      | .namedBarWait b₁, .namedBarWait b₂ => if b₁ == b₂ then acc + 1 else acc
      | _, _ => acc
    let step := if perIter == 0 then 1 else perIter
    { eventId := st.eventId
      groupId := st.groupId
      role := st.role
      loopDepth := loopDepth
      baseOcc := st.occ
      stepPerIter := .const step }

end TensorLean.Concurrency
