import Std.Data.HashSet
import PtxSem.Symbolic.SymTerm
import TensorLean.Concurrency.Alias
import TensorLean.Loop.Ranking

/-!
# SMT-LIB2 Encoder (`TensorLean.SMT.Encoder`)

Encodes TensorLean `SymTerm` predicates (alias overlap checks, loop ranking obligations,
happens-before `Fed`/`NoCycle` queries, and structural bounds) into SMT-LIB2 (`QF_NIA` / `QF_AUFNIA`).
-/

namespace TensorLean.SMT

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Concurrency TensorLean.Loop

private def sanitizeIdent (s : String) : String :=
  s.map fun c => if c.isAlphanum || c == '_' then c else '_'

/-- Canonical SMT-LIB2 symbol name for a `PtxSem.Symbolic.Var`. -/
def varToSmt : Var → String
  | .tid => "tid"
  | .otherTid => "other_tid"
  | .iter d => s!"iter_{d}"
  | .srcIter d => s!"src_iter_{d}"
  | .outer d => s!"outer_{d}"
  | .param off w => s!"param_{off}_{w.bits}"
  | .sreg s => s!"sreg_{sanitizeIdent (reprStr s)}"
  | .tmapBytes a => s!"tmap_bytes_{a}"
  | .tmapBase a => s!"tmap_base_{a}"
  | .tmapDim a i => s!"tmap_dim_{a}_{i}"
  | .tmapStride a i => s!"tmap_stride_{a}_{i}"
  | .initReg c i => s!"init_reg_{c}_{i}"
  | .memRead site part => s!"mem_read_{site}_{part}"
  | .outIndex k => s!"out_idx_{k}"
  | .bound k => s!"bound_{k}"
  | v => s!"v_{sanitizeIdent (reprStr v)}"

/-- Collect all distinct integer/boolean variable names occurring in a `SymTerm` in O(|V|) time. -/
def collectVars (root : SymTerm) : List String := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut vars : Std.HashSet String := {}
  let mut out : Array String := #[]
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .var v =>
          let nm := varToSmt v
          if !vars.contains nm then
            vars := vars.insert nm
            out := out.push nm
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return out.toList

/-- Encode a `SymTerm` as an SMT-LIB2 integer expression (`Int` sort; booleans encoded as `0`/`1`). -/
def termToSmtInt : SymTerm → String
  | .const z => if z < 0 then s!"(- {z.natAbs})" else s!"{z}"
  | .var v => varToSmt v
  | .unknown => "0"
  | .app1 (.iun .neg _) a => s!"(- {termToSmtInt a})"
  | .app1 (.iun .abs _) a => s!"(abs {termToSmtInt a})"
  | .app1 .pnot a => s!"(ite (= {termToSmtInt a} 0) 1 0)"
  | .app1 (.cvt ..) a => termToSmtInt a
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b => s!"(+ {termToSmtInt a} {termToSmtInt b})"
  | .app2 (.ibin .sub _) a b | .app2 (.zbin .sub _) a b => s!"(- {termToSmtInt a} {termToSmtInt b})"
  | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
    s!"(* {termToSmtInt a} {termToSmtInt b})"
  | .app2 (.ibin .div _) a b | .app2 (.zbin .ediv _) a b | .app2 (.zbin .tdiv _) a b => s!"(div {termToSmtInt a} {termToSmtInt b})"
  | .app2 (.ibin .rem _) a b | .app2 (.zbin .emod _) a b | .app2 (.zbin .tmod _) a b => s!"(mod {termToSmtInt a} {termToSmtInt b})"
  | .app2 (.ibin .min _) a b | .app2 (.zbin .min _) a b =>
    let sa := termToSmtInt a; let sb := termToSmtInt b
    s!"(ite (<= {sa} {sb}) {sa} {sb})"
  | .app2 (.ibin .max _) a b | .app2 (.zbin .max _) a b =>
    let sa := termToSmtInt a; let sb := termToSmtInt b
    s!"(ite (>= {sa} {sb}) {sa} {sb})"
  | .app2 (.shl _) a (.const s) => s!"(* {termToSmtInt a} {2 ^ s.toNat})"
  | .app2 (.shr _) a (.const s) => s!"(div {termToSmtInt a} {2 ^ s.toNat})"
  | .app2 (.setp c _) a b | .app2 (.zcmp c) a b =>
    let sa := termToSmtInt a; let sb := termToSmtInt b
    let op := match c with
      | .eq => "=" | .ne => "distinct" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="
      | _ => "="
    s!"(ite ({op} {sa} {sb}) 1 0)"
  | .app2 (.pbin .and) a b => s!"(ite (and (not (= {termToSmtInt a} 0)) (not (= {termToSmtInt b} 0))) 1 0)"
  | .app2 (.pbin .or) a b => s!"(ite (or (not (= {termToSmtInt a} 0)) (not (= {termToSmtInt b} 0))) 1 0)"
  | .app2 (.pbin .xor) a b => s!"(ite (distinct (= {termToSmtInt a} 0) (= {termToSmtInt b} 0)) 1 0)"
  | .app3 .selp c a b => s!"(ite (not (= {termToSmtInt c} 0)) {termToSmtInt a} {termToSmtInt b})"
  | .app3 (.madLo _) a b c | .app3 (.madWide _) a b c =>
    s!"(+ (* {termToSmtInt a} {termToSmtInt b}) {termToSmtInt c})"
  | _ => "0"

/-- Encode a validity query `∀ vars, term ≠ 0` (checks UNSAT of `term = 0`). -/
def encodeValidityQuery (assumptions : List SymTerm) (goal : SymTerm) : String :=
  let allTerms := goal :: assumptions
  let vars := (allTerms.flatMap collectVars).eraseDups
  let header := "(set-logic QF_NIA)\n"
  let decls := String.intercalate "\n" (vars.map fun v => s!"(declare-const {v} Int)")
  let assms := String.intercalate "\n" (assumptions.map fun a => s!"(assert (not (= {termToSmtInt a} 0)))")
  let negGoal := s!"(assert (= {termToSmtInt goal} 0))"
  s!"{header}{decls}\n{assms}\n{negGoal}\n(check-sat)\n"

/-- Encode an `AliasQuery` (disjoint iff UNSAT). -/
def encodeAliasQuery (q : AliasQuery) : String :=
  let formula := q.overlapFormula
  let vars := collectVars formula
  let decls := String.intercalate "\n" (vars.map fun v => s!"(declare-const {v} Int)")
  s!"(set-logic QF_NIA)\n{decls}\n(assert (not (= {termToSmtInt formula} 0)))\n(check-sat)\n"

/-- Encode ranking obligations (both non-negativity and strict decrease). -/
def encodeRankingQueries (obs : RankingObligations) : String × String :=
  (encodeValidityQuery [] obs.nonNegCheck, encodeValidityQuery [] obs.decreaseCheck)

end TensorLean.SMT
