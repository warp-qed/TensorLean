import TensorLean.Loop.OnlineRow
import PtxSem.Semantics.Structured.Syntax
import PtxSem.Semantics.InstrRegs
import PtxSem.Semantics.Wgmma

/-! Infer a delayed online reduction from structured PTX, without consulting
kernel names, register numbers, certificates or source lines. The projection
starts at the QK and PV fragment interfaces. It treats the row pivot as a
parameter, since the exact rescaling identity works for any finite pivot. -/
namespace TensorLean.Loop.OnlineRow
open PtxSem.Semantics

structure Row where
  den : Nat
  oldMax : Nat
  newMax : Nat
  scale : Nat
  ratio : Nat
  accum : List Nat
  plan : Plan
  deriving Repr, BEq

structure Witness where
  maskShift : Nat
  firstMma : Nat
  enable : Nat
  pending : List Nat
  firstSites : List Nat
  qkSites : List Nat
  pvSites : List Nat
  drainSites : List Nat
  rows : List Row
  deriving Repr, BEq

-- Keep symbolic definitions at their use point. Overwritten registers cannot
-- retroactively change an earlier expression.
private inductive Expr where
  | unknown
  | input (r : Nat)
  | lit (i : Int)
  | score (lane : Nat)
  | mask (shift : Nat)
  | bit (shift : Nat) (value : Int)
  | keep (shift : Nat) (value : Int) (whenTrue : Bool)
  | masked (lane : Nat)
  | acc (r : Nat)
  | top (r : Nat)
  | negInf (r : Nat)
  | pivot (r : Nat)
  | sub (a b : Expr)
  | mul (a b : Expr)
  | exp2 (r : Nat) (x : Expr)
  | add (a b : Expr)
  | pack (lo hi : Expr)
  | test (v : Expr)

-- A persistent trie keeps kernel replay logarithmic in the register index.
private inductive File where
  | empty
  | node (v : Option Expr) (left right : File)

private def File.get (f : File) (k fuel : Nat) : Option Expr :=
  match f, fuel with
  | .node v l r, n+1 =>
    if k == 0 then v else (if k % 2 == 0 then l else r).get (k/2) n
  | _, _ => none

private def File.put (f : File) (k : Nat) (x : Expr) : Nat → File
  | 0 => f
  | n+1 =>
    let (v,l,r) := match f with
      | .empty => (none, File.empty, File.empty)
      | .node a b c => (a,b,c)
    if k == 0 then .node (some x) l r
    else if k % 2 == 0 then .node v (l.put (k/2) x n) r
    else .node v l (r.put (k/2) x n)

private def File.read (f : File) (r : Nat) : Expr :=
  (f.get r (r+1)).getD (.input r)

private def File.set (f : File) (r : Nat) (x : Expr) := f.put r x (r+1)

private structure Trace where
  regs : File := .empty
  preds : File := .empty
  qk : List Nat := []
  pv : List Nat := []
  pending : List Nat := []
  qkSites : List Nat := []
  pvSites : List Nat := []
  seeds : List Nat := []
  enable : Option Nat := none
  maskShift : Option Nat := none

private def kill (s : Trace) (g : GInstr) : Trace :=
  g.instr.dsts.foldl (fun t k => match k with
    | (.bits .w32, r) => { t with regs := t.regs.set r .unknown }
    | (.pred, r) => { t with preds := t.preds.set r .unknown }
    | _ => t) s

private def mma (s : Trace) (g : GInstr) (ds : List (Reg B32)) (a : WgA)
    (pred : Reg .pred) : Except String Trace := do
  let regs := ds.map (·.idx)
  unless !regs.isEmpty && regs.eraseDups.length == regs.length do throw "invalid WGMMA destinations"
  let .test flag := s.preds.read pred.idx | throw "unresolved WGMMA accumulation predicate"
  let on := match flag with | .lit 1 => true | _ => false
  match a with
  | .desc _ =>
    if s.qk.isEmpty then
      unless flag matches .lit 0 do throw "QK reduction does not start with a reset"
    else
      unless s.qk == regs && on do throw "broken QK accumulation chain"
      for (r,i) in regs.zipIdx do
        let .score j := s.regs.read r | throw "clobbered QK accumulator"
        unless i == j do throw "reordered QK accumulator"
    let f := if s.qk.isEmpty then regs.zipIdx.foldl
        (fun f (r,i) => f.set r (.score i)) s.regs else s.regs
    return { s with regs := f, qk := regs, qkSites := g.site :: s.qkSites }
  | .regs src =>
    let mut enable := s.enable
    if s.pv.isEmpty then
      let .input r := flag | throw "PV must start with the carried accumulate predicate"
      enable := some r
      for d in regs do
        let .input i := s.regs.read d | throw "overwritten incoming PV accumulator"
        unless i == d do throw "reordered incoming PV accumulator"
    else
      unless s.pv == regs && on do throw "broken PV accumulation chain"
      for r in regs do
        let .acc j := s.regs.read r | throw "clobbered PV accumulator"
        unless j == r do throw "reordered PV accumulator"
    for x in src do
      let .input i := s.regs.read x.idx | throw "expected delayed P fragment"
      unless i == x.idx do throw "reordered incoming P fragment"
    let f := if s.pv.isEmpty then regs.foldl
        (fun f r => f.set r (.acc r)) s.regs else s.regs
    return { s with
      regs := f, pv := regs, pvSites := g.site :: s.pvSites,
      pending := s.pending ++ src.map (·.idx), enable }

private def slotOf (j : Nat) : Nat := (wgAccumAt 0 j).2 / 8 * 2 + j % 2

-- Both rows use the same lane-local mask. The sign test implements the
-- most significant bit. The shift itself is still an input to the projection.
private def selectMask (s : Trace) (g : GInstr) (d x p : Nat) (n : Int)
    (whenTrue : Bool) : Except String Trace := do
  let .score i := s.regs.read x | return kill s g
  let .keep shift value polarity := s.preds.read p | throw "unresolved first-tile mask"
  unless n == 0xff800000 && polarity == whenTrue && slotOf i < 32 &&
      value == (2 : Int) ^ slotOf i do throw "mask bit or polarity disagrees with the QK column"
  unless s.maskShift.getD shift == shift do throw "inconsistent mask shifts"
  return { s with regs := s.regs.set d (.masked i), maskShift := some shift }

private def interpret (s : Trace) (g : GInstr) : Except String Trace := do
  if g.guard.isSome then return kill s g
  let read := s.regs.read
  let wr (r : Nat) (e : Expr) := { s with regs := s.regs.set r e }
  let pred (r : Nat) (e : Expr) := { s with preds := s.preds.set r e }
  match g.instr with
  | .mov (.bits .w32) d (.imm n) => return wr d.idx (.lit n)
  | .mov (.bits .w32) d (.reg x) => return wr d.idx (read x.idx)
  | .shr ⟨.u, .w32⟩ d (.reg a) (.reg b) =>
    let .lit m := read a.idx | return kill s g
    let .input shift := read b.idx | return kill s g
    if m == -1 || m == 0xffffffff then return wr d.idx (.mask shift)
    return kill s g
  | .ibin .and ⟨_, .w32⟩ d (.reg a) (.imm bit) =>
    let .mask shift := read a.idx | return kill s g
    return wr d.idx (.bit shift bit)
  | .setp .gt ⟨.s, .w32⟩ p (.reg a) (.imm (-1)) =>
    let .mask shift := read a.idx | return kill s g
    return pred p.idx (.keep shift 0x80000000 false)
  | .setp .eq ⟨_, .w32⟩ p (.reg a) (.imm 0) =>
    let .bit shift value := read a.idx | return kill s g
    return pred p.idx (.keep shift value false)
  | .setp .ne ⟨_, .w32⟩ p (.reg a) (.imm 0) =>
    if let .bit shift value := read a.idx then return pred p.idx (.keep shift value true)
    return pred p.idx (.test (read a.idx))
  | .wgmma sh ⟨.f32,.bf16,.bf16⟩ ds a _ (.reg p) false false false tb =>
    unless sh.k == 16 && sh.n == 2 * ds.length && tb == (a matches .regs _) do
      throw "unsupported WGMMA layout"
    mma s g ds a p
  | .wgmma .. => throw "unsupported WGMMA operation"
  | .fbin .max _ .f32 d _ _ => return wr d.idx (.top d.idx)
  | .fsetp .eq false false .f32 p none (.reg a) (.imm n) =>
    if n == 0xff800000 then return pred p.idx (.negInf a.idx)
    return kill s g
  | .selp ⟨_,.w32⟩ d (.imm 0) (.reg a) (.reg p) =>
    if let .negInf r := s.preds.read p.idx then
      if let .top t := read a.idx then
        if r == t then return wr d.idx (.pivot t)
    return kill s g
  | .selp ⟨_,.w32⟩ d (.reg x) (.imm n) (.reg p) => selectMask s g d.idx x.idx p.idx n true
  | .selp ⟨_,.w32⟩ d (.imm n) (.reg x) (.reg p) => selectMask s g d.idx x.idx p.idx n false
  | .fbin .add m .f32 d (.reg a) (.imm 0) =>
    if m.sat then return kill s g
    return wr d.idx (.add (.lit 0) (read a.idx))
  | .fbin op mods .f32 d (.reg a) (.reg b) =>
    if mods.sat then return kill s g
    let x := read a.idx
    let y := read b.idx
    return wr d.idx (match op with
      | .sub => .sub x y
      | .mul => .mul x y
      | .add => .add x y
      | _ => .unknown)
  | .fun1 .ex2 m .f32 d (.reg a) =>
    if m.sat then return kill s g
    return wr d.idx (.exp2 d.idx (read a.idx))
  | .ffma m .f32 d (.reg a) (.reg b) (.reg c) =>
    if m.sat then return kill s g
    let t := wr d.idx (.add (.mul (read a.idx) (read b.idx)) (read c.idx))
    return { t with seeds := a.idx :: b.idx :: t.seeds }
  | .cvtPack .bf16x2 d (.reg hi) (.reg lo) =>
    return wr d.idx (.pack (read lo.idx) (read hi.idx))
  | _ => return kill s g

-- An inner branch or wait loop is not a straight-line recurrence. Forget
-- any register it could modify instead of assuming a path was taken.
private def forget (s : Trace) : Stmt → Trace
  | .skip => s
  | .instr g => kill s g
  | .seq a b | .ite _ a b => forget (forget s a) b
  | .doWhile a _ => forget s a

private def execute (s : Trace) : Stmt → Except String Trace
  | .skip => .ok s
  | .instr g => interpret s g
  | .seq a b => do execute (← execute s a) b
  | st => .ok (forget s st)

private def sumChain : Expr → Expr × List Expr
  | .add a b =>
    let (base, terms) := sumChain a
    (base, b :: terms)
  | x => (x, [])

private def factor : Expr → Option (Nat × Nat × Nat × Nat)
  | .exp2 r (.mul (.input s) (.sub (.input a) (.pivot b)))
  | .exp2 r (.mul (.sub (.input a) (.pivot b)) (.input s)) => some (r,s,a,b)
  | _ => none

private def weightLane (scale top : Nat) (masked : Bool) : Expr → Option Nat
  | .exp2 _ (.sub (.mul (.input s) (.score i)) (.mul (.input t) (.pivot m))) =>
    if !masked && s == scale && t == scale && m == top then some i else none
  | .exp2 _ (.sub (.mul (.input s) (.masked i)) (.mul (.input t) (.pivot m))) =>
    if masked && s == scale && t == scale && m == top then some i else none
  | _ => none

private def rowLanes (regs : List Nat) (row : Nat) : List Nat :=
  regs.zipIdx.filterMap fun (r,i) => if (wgAccumAt 0 i).1 == row then some r else none

private def slots (t : Trace) (pending : List Nat) (scale top : Nat)
    (terms : List Expr) (masked : Bool) : Option (Nat × List Nat × List Nat) := do
  let lane := weightLane scale top masked
  let lanes ← terms.reverse.mapM lane
  let i :: _ := lanes | none
  let row := (wgAccumAt 0 i).1
  guard (lanes.all (fun j => (wgAccumAt 0 j).1 == row))
  let packedRegs := pending.zipIdx.filterMap fun (x,j) =>
    if j % 2 == row / 8 then some x else none
  let packs ← packedRegs.mapM fun x => do
    let .pack l h := t.regs.read x | none
    let lo ← lane l
    let hi ← lane h
    guard ((wgAccumAt 0 lo).1 == row && (wgAccumAt 0 hi).1 == row)
    return [lo,hi]
  return (row, lanes.map slotOf, packs.flatten.map slotOf)

private def inferRow (init t : Trace) (d : Nat) : Option Row := do
  let (.mul lhs rhs, terms) := sumChain (t.regs.read d) | none
  let (r,s,old,top) ← match lhs, rhs with
    | .input a, x | x, .input a => if a == d then factor x else none
    | _, _ => none
  for state in [init, t] do
    let .top carried := state.regs.read old | none
    guard (carried == top)
    let .input scale := state.regs.read s | none
    guard (scale == s)
  let (row, den, pv) ← slots t t.pending s top terms false
  let (.lit 0, firstTerms) := sumChain (init.regs.read d) | none
  let (firstRow, firstDen, firstPV) ← slots init t.pending s top firstTerms true
  guard (row == firstRow && firstPV == pv)
  let accum := rowLanes t.pv row
  guard (!accum.isEmpty)
  for a in accum do
    let .mul l h := t.regs.read a | none
    let some f := (match l,h with
      | .acc b,x | x,.acc b => if b == a then factor x else none
      | _,_ => none) | none
    guard (f == (r,s,old,top))
  let plan : Plan := ⟨t.qk.length / 4, firstDen, den, pv⟩
  guard (decide plan.Valid)
  return ⟨d,old,top,s,r,accum,plan⟩

-- A guarded steady state, surrounded by a masked first tile and a final PV.
-- Keep the two arms separate. In particular the one-tile path bypasses the
-- steady state and must enter the drain with its accumulator disabled.
private structure Region where
  first : List Stmt
  enter : List Stmt
  body : Stmt
  drain : List Stmt

private def infer (region : Region) : Except String Witness := do
  let t ← execute {} region.body
  let some enable := t.enable | throw "missing delayed P×V"
  unless t.regs.read enable matches .lit 1 do throw "PV carry is not enabled for the next tile"
  unless t.qk.length == 2 * t.pending.length && !t.qk.isEmpty do throw "incomplete QK to PV packing"
  let first ← region.first.foldlM execute {}
  unless first.regs.read enable matches .lit 0 do throw "first tile must reset the PV carry"
  unless first.qk.length == t.qk.length && first.qkSites.length == t.qkSites.length &&
      first.pv.isEmpty do throw "first tile QK shape differs from the loop"
  -- The short path consumes the first tile directly. The loop entry may
  -- copy the pivots and initialise counters, but cannot replace that tile.
  let entry ← region.enter.foldlM execute {}
  let init ← region.enter.foldlM execute first
  unless init.regs.read enable matches .lit 0 do throw "loop must enter with the PV carry reset"
  let rows := t.seeds.reverse.filterMap (inferRow init t)
  let [a,b] := rows | throw "incomplete denominator, rescale or packed PV recurrence"
  unless a.den != b.den && a.scale == b.scale && a.ratio != b.ratio &&
      a.accum.head? != b.accum.head? do throw "inconsistent row dependencies"
  let carried := [a.den,b.den,a.newMax,b.newMax,a.scale] ++ t.pending
  for reg in carried do
    let .input r := entry.regs.read reg | throw "loop entry clobbers the first tile"
    unless r == reg do throw "loop entry reorders the first tile"
  unless first.pending.isEmpty && init.pending.isEmpty && init.qkSites == first.qkSites do
    throw "unexpected MMA at loop entry"
  let last ← region.drain.foldlM execute {}
  for reg in [a.den,b.den,a.newMax,b.newMax,a.scale] do
    let .input r := last.regs.read reg | throw "drain clobbers a carried scalar"
    unless r == reg do throw "drain reorders carried scalars"
  unless last.enable == some enable && last.pv == t.pv && last.pending == t.pending &&
      last.qk.isEmpty && last.pvSites.length == t.pvSites.length do
    throw "drain must consume the carried PV fragments in order"
  let some shift := first.maskShift | throw "missing first-tile mask"
  return ⟨shift, t.qkSites.reverse.headD 0, enable, t.pending, first.qkSites.reverse,
    t.qkSites.reverse, t.pvSites.reverse, last.pvSites.reverse, rows⟩

private def findOps : Stmt → Bool × Bool
  | .instr g => (g.instr matches .wgmma _ _ _ (.regs _) .., g.instr matches .fun1 .ex2 ..)
  | .seq a b =>
    let x := findOps a
    let y := findOps b
    (x.1 || y.1, x.2 || y.2)
  | _ => (false,false)

-- Flatten only straight-line statements. Never concatenate alternative arms.
private def linear (st : Stmt) (tail : List Stmt) : List Stmt :=
  match st with
  | .skip => tail
  | .seq x y => linear x (linear y tail)
  | _ => st :: tail

private def isFence : Stmt → Bool
  | .instr g => g.guard.isNone && (g.instr matches .wgmmaFence)
  | _ => false

private def isCommit : Stmt → Bool
  | .instr g => g.guard.isNone && (g.instr matches .wgmmaCommit)
  | _ => false

private def candidates (outside : Option (List Stmt × List Stmt))
    (before after : List Stmt) : Stmt → Except String (List Region)
  | .seq x y => do
    let a ← candidates outside before (y :: after) x
    let b ← candidates outside (x :: before) after y
    return a ++ b
  | .ite _ x y => do
    let context := some (before,after)
    let a ← candidates (if linear y [] |>.isEmpty then context else none) [] [] x
    let b ← candidates (if linear x [] |>.isEmpty then context else none) [] [] y
    return a ++ b
  | .doWhile body _ => do
    let nested ← candidates none [] [] body
    let (pv,ex) := findOps body
    if !pv || !ex then return nested
    let some (pre,post) := outside | throw "expected a guarded delayed loop"
    unless (after.foldr linear []).isEmpty do throw "unexpected instructions after the steady state"
    let rev := (pre.reverse.foldr linear []).reverse
    unless rev.any isFence do throw "missing first tile fence"
    let drain := post.foldr linear []
    unless drain.any isCommit do throw "missing drain commit"
    unless (drain.takeWhile (!isCommit ·)).any isFence do throw "missing drain fence"
    let first := (rev.takeWhile (!isFence ·)).reverse
    return ⟨first, before.reverse.foldr linear [], body, drain.takeWhile (!isCommit ·)⟩ :: nested
  | _ => .ok []

def extract (st : Stmt) : Except String (List Witness) := do
  (← candidates none [] [] st).mapM infer

/-- Explicitly bind every row proof to a nonempty extraction from the
    supplied statement. A failed extraction cannot discharge this goal. -/
def Solved (st : Stmt) (ws : List Witness) : Prop :=
  extract st = .ok ws ∧ ws ≠ [] ∧
    ∀ w ∈ ws, w.rows ≠ [] ∧ ∀ r ∈ w.rows, Correct r.plan

def valid (ws : List Witness) : Bool :=
  !ws.isEmpty && ws.all fun w => !w.rows.isEmpty && w.rows.all fun r => decide r.plan.Valid

theorem solve {st : Stmt} {ws : List Witness} (he : extract st = .ok ws)
    (hv : valid ws = true) : Solved st ws := by
  simp only [valid, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    List.all_eq_true, decide_eq_true_eq] at hv
  refine ⟨he, hv.1, fun w hw => ⟨(hv.2 w hw).1, ?_⟩⟩
  exact fun r hr => correct_of_valid _ ((hv.2 w hw).2 r hr)

end TensorLean.Loop.OnlineRow
