import TensorLean.Loop.OnlineExtract
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Semantics.InstrRegs

/-! Static epilogue check for the two-row SM90 BF16 forward kernel. This checks
    register producers and output bindings, not loop invariants, shared memory
    aliasing, or the denotation of the input accumulators. -/
namespace TensorLean.Check.AttentionOutput
open PtxSem.Semantics

structure Bindings where
  lse : Nat
  output : Nat
  scale : Nat
  deriving Repr

private inductive Tag where
  | base | address | descriptor | tma | scale
  | neighbor (src : Nat) | pairSum (d : Nat) | pairNeighbor (src d : Nat) | rowSum (d : Nat)
  | nonzero (d : Nat) | safe (d : Nat) | reciprocal (d : Nat)
  | logDen (d : Nat) | logSum (d s m : Nat) | scaled (d s m : Nat) | lse (d s m : Nat)
  | normalized (d acc : Nat) | packed (d hi lo : Nat)
  deriving BEq

private abbrev Regs := List ((Ty × Nat) × Tag)

private def read (regs : Regs) {t : Ty} (r : Reg t) : Option Tag :=
  regs.lookup (t, r.idx)

private def producer (b : Bindings) (rs : Regs) : Instr → Option Tag
  | .ld .param _ .w64 _ (.imm n) => if n == b.lse then some .base else none
  | .ld .param _ .w32 _ (.imm n) => if n == b.scale then some .scale else none
  | .mov (.bits .w64) _ (.imm n) => if n == b.output then some .descriptor else none
  | .mov _ _ (.reg r) => read rs r
  | .cvtaParam _ (.reg a) => if read rs a == some .descriptor then some .tma else none
  | .ibin .add ⟨_, .w64⟩ _ (.reg a) (.reg c) =>
    if read rs a == some .base || read rs c == some .base then some .address else none
  | .shfl .bfly _ none (.reg a) (.imm 1) (.imm 31) (.imm mask) =>
    if mask == -1 || mask == 0xffffffff then some (.neighbor a.idx) else none
  | .shfl .bfly _ none (.reg a) (.imm 2) (.imm 31) (.imm mask) => do
    let .pairSum d ← read rs a | none
    if mask == -1 || mask == 0xffffffff then some (.pairNeighbor a.idx d) else none
  | .fbin .add _ .f32 _ (.reg a) (.reg c) => do
    if read rs c == some (.neighbor a.idx) then return .pairSum a.idx
    let .pairSum d ← read rs a | none
    if read rs c == some (.pairNeighbor a.idx d) then some (.rowSum d) else none
  | .fsetp .ne false false .f32 _ none (.reg a) (.imm 0) => do
    let .rowSum d ← read rs a | none
    return .nonzero d
  | .selp ⟨_, .w32⟩ _ (.reg a) (.imm v) (.reg p) => do
    let .nonzero d ← read rs p | none
    if v == 0x3f800000 && read rs a == some (.rowSum d) then return .safe d
    let .scaled e s m ← read rs a | none
    if v == 0xff800000 && d == e then some (.lse d s m) else none
  | .fun1 .rcp _ .f32 _ (.reg a) => do
    let .safe d ← read rs a | none
    some (.reciprocal d)
  | .fun1 .lg2 _ .f32 _ (.reg a) => do
    let .rowSum d ← read rs a | none
    return .logDen d
  | .ffma _ .f32 _ (.reg s) (.reg m) (.reg a) => do
    let .logDen d ← read rs a | none
    if read rs s == some .scale then some (.logSum d s.idx m.idx) else none
  | .fbin .mul _ .f32 _ (.reg a) (.imm v) => do
    let .logSum d s m ← read rs a | none
    if v == 0x3f317218 then some (.scaled d s m) else none
  | .fbin .mul _ .f32 _ (.reg a) (.reg x) => do
    let .reciprocal d ← read rs a | none
    some (.normalized d x.idx)
  | .cvtPack .bf16x2 _ (.reg a) (.reg c) => do
    let .normalized d x ← read rs a | none
    let .normalized e y ← read rs c | none
    if d == e && x != y then some (.packed d x y) else none
  | _ => none

/-- A syntactic LSE store and the row registers that feed it. -/
structure LseStore where
  site : Nat
  offset : Int
  denominator : Nat
  scale : Nat
  pivot : Nat
  deriving Repr, BEq

private structure Sinks where
  rows : List LseStore := []
  drain : List Nat := []
  fragments : List (Nat × Nat × Nat) := []
  tiles : List Int := []
  deriving Inhabited, Repr

private structure Flow where
  regs : Regs := []
  -- Destination order of the most recent register/shared P×V instruction.
  lanes : List Nat := []
  inputs : List Nat := []

private def meet (x y : Flow) : Flow :=
  ⟨x.regs.filter (y.regs.contains ·), if x.lanes == y.lanes then x.lanes else [],
    if x.inputs == y.inputs then x.inputs else []⟩

private def advance (b : Bindings) (f : Flow) (g : GInstr) : Flow := Id.run do
  if g.instr matches .wgmmaFence then return { f with inputs := [] }
  let ds := g.instr.dsts
  if ds.isEmpty then return f
  let rs := f.regs.filter fun (k, _) => !ds.contains k
  if let .wgmma _ ⟨.f32, .bf16, .bf16⟩ dest (.regs src) .. := g.instr then
    if g.guard.isNone then return ⟨rs, dest.map (·.idx), f.inputs ++ src.map (·.idx)⟩
  let lanes := if ds.any (fun (t, d) => t == B32 && f.lanes.contains d) then [] else f.lanes
  if let [dst] := ds then
    if g.guard.isNone then
      if let some tag := producer b f.regs g.instr then return ⟨(dst, tag) :: rs, lanes, f.inputs⟩
  return ⟨rs, lanes, f.inputs⟩

private def observe (f : Flow) (s : Sinks) (g : GInstr) : Except String Sinks := do
  let rs := f.regs
  match g.instr with
  | .st .global _ .w32 (.reg a off) (.reg x) =>
    let some (.lse d scale top) := read rs x | throw "LSE store is missing the masked log-sum-exp chain"
    unless read rs a == some .address do throw "LSE store does not use mLSE"
    return { s with rows := s.rows ++ [⟨g.site, off, d, scale, top⟩] }
  | .st .global .. => throw "unexpected LSE store operand or width"
  | .stmatrix false [a,b,c,d] _ _ =>
    let mut fs := s.fragments
    for x in [a,b,c,d] do
      let some (.packed den hi lo) := read rs x | throw "O stmatrix requires two normalized BF16 lanes per packed register"
      -- stmatrix x4 consumes low/high pairs in accumulator order.
      let lane := 2 * fs.length
      unless f.lanes[lane]? == some lo && f.lanes[lane+1]? == some hi do
        throw "O accumulator lane order or producer mismatch"
      fs := (den, hi, lo) :: fs
    return { s with fragments := fs, drain := f.inputs }
  | .stmatrix .. => throw "unsupported O stmatrix layout"
  | .tmaStore (.reg map) [_,_,_,_] (.reg _ off) false =>
    unless read rs map == some .tma do throw "O store does not use mO"
    return { s with tiles := off :: s.tiles }
  | .tmaStore .. => throw "unexpected O TMA store"
  | _ => return s

-- Check syntactic store sites once. Branches start with the same input and
-- only retain agreeing producers. A loop is inspected for one traversal.
private def scan (b : Bindings) (rs : Flow) (s : Sinks) : Stmt → Except String (Flow × Sinks)
  | .skip => .ok (rs, s)
  | .instr g => do
    let s' ← observe rs s g
    return (advance b rs g, s')
  | .seq l r => do
    let (rs', s') ← scan b rs s l
    scan b rs' s' r
  | .ite _ l r => do
    let (ls, s') ← scan b rs s l
    let (rr, s'') ← scan b rs s' r
    return (meet ls rr, s'')
  | .doWhile body _ => do
    let (rs', s') ← scan b rs s body
    return (meet rs rs', s')

def checkStores (b : Bindings) (body : Stmt)
    (loops : List TensorLean.Loop.OnlineRow.Witness) : Except String (List LseStore) := do
  let (_, s) ← scan b {} {} body
  let [⟨first, 0, a, sa, ma⟩, ⟨second, 32, c, sc, mc⟩] := s.rows
    | throw "expected two LSE stores at rows 0 and 8"
  unless first != second do throw "repeated LSE site"
  unless a != c do throw "both LSE stores use the same row"
  -- Each m8n8.x4 instruction interleaves the two rows. In reverse
  -- order, fragments 0,2 belong to the second row and 1,3 to the first.
  unless s.fragments.length == 32 && s.fragments.zipIdx.all (fun ((d, _, _), j) =>
    d == if j % 2 == 0 then c else a) do throw "O fragments do not match LSE rows"
  let acc := s.fragments.flatMap fun (_, x, y) => [x,y]
  unless acc.eraseDups.length == 64 do throw "reused O accumulator lanes"
  let [loop] := loops | throw "expected one delayed online reduction"
  unless s.drain == loop.pending do throw "final PV drain uses different packed weights"
  for (den, scale, top) in [(a,sa,ma), (c,sc,mc)] do
    let some row := loop.rows.find? (·.den == den)
      | throw "row sum is not carried by the inferred loop"
    unless row.scale == scale && row.newMax == top do throw "LSE pivot or scale mismatch"
    let used := s.fragments.reverse.flatMap fun (d, h, l) => if d == den then [l,h] else []
    unless row.accum == used do throw "normalized lanes differ from the inferred PV recurrence"
  let [hi, lo] := s.tiles | throw "expected two O TMA stores"
  unless hi - lo == 128 * 64 * 2 do throw "unexpected O tile spacing"

  return s.rows

def check (b : Bindings) (body : Stmt)
    (loops : List TensorLean.Loop.OnlineRow.Witness :=
      (TensorLean.Loop.OnlineRow.extract body).toOption.getD []) : Except String Unit :=
  (checkStores b body loops).map fun _ => ()

/-- Recover the first LSE store's plan from its denominator register. -/
def firstLsePlan (stores : List LseStore) (loops : List TensorLean.Loop.OnlineRow.Witness) :
    Option (LseStore × TensorLean.Loop.OnlineRow.Plan) := do
  let store ← stores.head?
  let row ← (loops.flatMap (·.rows)).find? (·.den == store.denominator)
  return (store, row.plan)

end TensorLean.Check.AttentionOutput
