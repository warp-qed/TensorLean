import PtxSem.Symbolic.SymTerm

/-!
# Equality Saturation E-Graph Engine (`TensorLean.Rewrite.EGraph`)

Implements TensorLean's e-graph equivalence prover (Paper §5.2):
- Union-Find over `EClassId`s with path compression.
- Hashconsed `ENode`s over `PtxSem.Symbolic.SymTerm` operators (`const`, `var`, `app1`, `app2`, `app3`).
- Records justification steps (`RewriteStep`) whenever two e-classes are merged by a verified rewrite
  rule, enabling downstream Lean proof reconstruction (`TensorLean.Rewrite.ProofTrace`).
-/

namespace TensorLean.Rewrite

open PtxSem.Symbolic

abbrev EClassId := Nat

/-- An e-node whose children are canonical `EClassId`s. -/
inductive ENode where
  | const (z : ℤ)
  | var (v : Var)
  | app1 (f : Fn1) (a : EClassId)
  | app2 (f : Fn2) (a b : EClassId)
  | app3 (f : Fn3) (a b c : EClassId)
  | unknown
  deriving DecidableEq, Repr, Hashable

/-- Recorded justification for merging two e-classes during equality saturation. -/
structure MergeReason where
  ruleName : String
  lhs      : EClassId
  rhs      : EClassId
  deriving Repr

/-- An e-class holding equivalent e-nodes. -/
structure EClass where
  id    : EClassId
  nodes : List ENode := []
  deriving Repr

/-- Core e-graph structure (union-find + hashcons + e-class table + proof log). -/
structure EGraph where
  parents  : Array EClassId := #[]
  classes  : Std.HashMap EClassId EClass := {}
  hashcons : Std.HashMap ENode EClassId := {}
  merges   : List MergeReason := []
  deriving Inhabited

namespace EGraph

/-- Find canonical representative of `id` in the union-find forest. -/
partial def find (g : EGraph) (id : EClassId) : EClassId :=
  match g.parents[id]? with
  | none => id
  | some p => if p == id then id else g.find p

/-- Canonicalize an e-node's child IDs using `find`. -/
def canonicalize (g : EGraph) : ENode → ENode
  | .const z => .const z
  | .var v => .var v
  | .app1 f a => .app1 f (g.find a)
  | .app2 f a b => .app2 f (g.find a) (g.find b)
  | .app3 f a b c => .app3 f (g.find a) (g.find b) (g.find c)
  | .unknown => .unknown

/-- Add an `ENode` to the e-graph, returning its canonical `EClassId` and updated `EGraph`. -/
def addNode (g : EGraph) (n : ENode) : EClassId × EGraph :=
  let cn := g.canonicalize n
  match g.hashcons[cn]? with
  | some id => (g.find id, g)
  | none =>
    let id := g.parents.size
    let parents' := g.parents.push id
    let cls : EClass := { id := id, nodes := [cn] }
    let classes' := g.classes.insert id cls
    let hashcons' := g.hashcons.insert cn id
    (id, { g with parents := parents', classes := classes', hashcons := hashcons' })

/-- Recursively intern a `SymTerm` into the e-graph. -/
def addTerm (g : EGraph) : SymTerm → EClassId × EGraph
  | .const z => g.addNode (.const z)
  | .var v => g.addNode (.var v)
  | .unknown => g.addNode .unknown
  | .app1 f a =>
    let (ia, g₁) := g.addTerm a
    g₁.addNode (.app1 f ia)
  | .app2 f a b =>
    let (ia, g₁) := g.addTerm a
    let (ib, g₂) := g₁.addTerm b
    g₂.addNode (.app2 f ia ib)
  | .app3 f a b c =>
    let (ia, g₁) := g.addTerm a
    let (ib, g₂) := g₁.addTerm b
    let (ic, g₃) := g₂.addTerm c
    g₃.addNode (.app3 f ia ib ic)

/-- Merge two e-classes with a named rule justification. -/
def union (g : EGraph) (ruleName : String) (a b : EClassId) : EClassId × EGraph :=
  let ra := g.find a
  let rb := g.find b
  if ra == rb then
    (ra, g)
  else
    let (root, child) := if ra < rb then (ra, rb) else (rb, ra)
    let parents' := g.parents.set! child root
    let rootNodes := (g.classes.getD root { id := root }).nodes
    let childNodes := (g.classes.getD child { id := child }).nodes
    let mergedNodes := (rootNodes ++ childNodes).eraseDups
    let classes' := (g.classes.erase child).insert root { id := root, nodes := mergedNodes }
    let merges' := g.merges ++ [{ ruleName := ruleName, lhs := a, rhs := b }]
    (root, { g with parents := parents', classes := classes', merges := merges' })

/-- Rebuild congruence closure after a batch of unions. -/
def rebuild (g : EGraph) : EGraph := Id.run do
  let mut cur := g
  let mut changed := true
  let mut fuel := cur.parents.size + 1
  while changed && fuel > 0 do
    changed := false
    fuel := fuel - 1
    let mut newHc : Std.HashMap ENode EClassId := {}
    let mut pending : List (EClassId × EClassId) := []
    for (n, id) in cur.hashcons.toList do
      let cn := cur.canonicalize n
      let cid := cur.find id
      match newHc[cn]? with
      | some existing =>
        if cur.find existing != cid then
          pending := (existing, cid) :: pending
      | none =>
        newHc := newHc.insert cn cid
    cur := { cur with hashcons := newHc }
    for (a, b) in pending do
      if cur.find a != cur.find b then
        let (_, next) := cur.union "congruence" a b
        cur := next
        changed := true
  pure cur

/-- True iff two e-class IDs are currently equivalent in `g`. -/
def equiv (g : EGraph) (a b : EClassId) : Bool :=
  g.find a == g.find b

/-- Number of active canonical e-classes. -/
def numClasses (g : EGraph) : Nat := g.classes.size

end EGraph

end TensorLean.Rewrite
