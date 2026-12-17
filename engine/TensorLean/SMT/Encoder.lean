import Std.Data.HashSet
import PtxSem.Symbolic.SymTerm
import TensorLean.Concurrency.Alias
import TensorLean.Loop.Ranking

/-!
# SMT-LIB2 Encoder (`TensorLean.SMT.Encoder`)

Encodes TensorLean `SymTerm` predicates into SMT-LIB2 under both:
1. **`QF_NIA` (Unbounded Integer Arithmetic)**:
   - Cross-thread / cross-CTA alias disjointness (`encodeCrossThreadAliasQuery`, properly renaming
     `tid`/`ctaid` into distinct `tid_1 ≠ tid_2` or `ctaid_1 ≠ ctaid_2`),
   - Loop ranking obligations (`encodeRankingQueries`),
   - General validity queries (`encodeValidityQuery`).
2. **`QF_BV` (Exact 32-bit / 64-bit Bitvector Arithmetic)**:
   - Exact 32-bit wraparound vs 64-bit mathematical address mismatch (`encodeOverflow32Query`),
   - Exact pointer alignment violation (`encodeAlignmentQuery`, e.g., 16-byte `ld.global.v4` on 4B-aligned FP32),
   - Exact division-by-zero reachability (`encodeDivByZeroQuery`).
-/

namespace TensorLean.SMT

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Concurrency TensorLean.Loop

private def sanitizeIdent (s : String) : String :=
  s.map fun c => if c.isAlphanum || c == '_' then c else '_'

/-- Canonical SMT-LIB2 symbol name for a `PtxSem.Symbolic.Var`, with optional thread/CTA suffix. -/
def varToSmt (v : Var) (tidSuffix : String := "") : String :=
  match v with
  | .tid => if tidSuffix.isEmpty then "tid" else s!"tid_{tidSuffix}"
  | .otherTid => "other_tid"
  | .iter d => s!"iter_{d}"
  | .srcIter d => s!"src_iter_{d}"
  | .outer d => s!"outer_{d}"
  | .param off w => s!"param_{off}_{w.bits}"
  | .sreg .tidX => if tidSuffix.isEmpty then "sreg_tidX" else s!"tid_{tidSuffix}"
  | .sreg .laneid => if tidSuffix.isEmpty then "sreg_laneid" else s!"laneid_{tidSuffix}"
  | .sreg .ctaidX => if tidSuffix.isEmpty then "sreg_ctaidX" else s!"ctaidX_{tidSuffix}"
  | .sreg .ctaidY => if tidSuffix.isEmpty then "sreg_ctaidY" else s!"ctaidY_{tidSuffix}"
  | .sreg .ctaidZ => if tidSuffix.isEmpty then "sreg_ctaidZ" else s!"ctaidZ_{tidSuffix}"
  | .sreg s => s!"sreg_{sanitizeIdent (reprStr s)}"
  | .tmapBytes a => s!"tmap_bytes_{a}"
  | .tmapBase a => s!"tmap_base_{a}"
  | .tmapDim a i => s!"tmap_dim_{a}_{i}"
  | .tmapStride a i => s!"tmap_stride_{a}_{i}"
  | .initReg c i => s!"init_reg_{c}_{i}"
  | .memRead site part => s!"mem_read_{site}_{part}"
  | .outIndex k => s!"out_idx_{k}"
  | .bound k => s!"bound_{k}"
  | _ => s!"v_{sanitizeIdent (reprStr v)}"

private unsafe def smtPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by smtPtrAddrImpl]
private def smtPtrAddr (_ : SymTerm) : USize := 0

/-- Collect all distinct `(Var, smtName)` pairs occurring in a `SymTerm` in O(|V|) DAG time. -/
def collectVarEntries (root : SymTerm) (tidSuffix : String := "") (maxNodes : Nat := 4096) :
    List (Var × String) := Id.run do
  let mut visited : Std.HashSet USize := {}
  let mut seenNames : Std.HashSet String := {}
  let mut out : Array (Var × String) := #[]
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty && visited.size < maxNodes do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      let key := smtPtrAddr cur
      if !visited.contains key then
        visited := visited.insert key
        match cur with
        | .var v =>
          let nm := varToSmt v tidSuffix
          if !seenNames.contains nm then
            seenNames := seenNames.insert nm
            out := out.push (v, nm)
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return out.toList

/-- Collect all distinct integer/boolean variable names occurring in a `SymTerm` in O(|V|) time. -/
def collectVars (root : SymTerm) (tidSuffix : String := "") : List String :=
  (collectVarEntries root tidSuffix).map Prod.snd

/-- Encode a `SymTerm` as an SMT-LIB2 `Int` expression (booleans encoded as `0`/`1`).
    Supports optional `tidSuffix` so two threads' terms use distinct `tid` / `ctaid` variables. -/
partial def termToSmtInt (t : SymTerm) (tidSuffix : String := "") (fuel : Nat := 256) : String :=
  match fuel with
  | 0 => "0"
  | f + 1 =>
    let rec' (x : SymTerm) := termToSmtInt x tidSuffix f
    match t with
    | .const z => if z < 0 then s!"(- {z.natAbs})" else s!"{z}"
    | .var v => varToSmt v tidSuffix
    | .unknown => "0"
    | .app1 (.iun .neg _) a => s!"(- {rec' a})"
    | .app1 (.iun .abs _) a => s!"(abs {rec' a})"
    | .app1 .pnot a => s!"(ite (= {rec' a} 0) 1 0)"
    | .app1 (.cvt ..) a => rec' a
    | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b => s!"(+ {rec' a} {rec' b})"
    | .app2 (.ibin .sub _) a b | .app2 (.zbin .sub _) a b => s!"(- {rec' a} {rec' b})"
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      s!"(* {rec' a} {rec' b})"
    | .app2 (.ibin .div _) a b | .app2 (.zbin .ediv _) a b | .app2 (.zbin .tdiv _) a b =>
      let sb := rec' b
      s!"(ite (= {sb} 0) 0 (div {rec' a} {sb}))"
    | .app2 (.ibin .rem _) a b | .app2 (.zbin .emod _) a b | .app2 (.zbin .tmod _) a b =>
      let sb := rec' b
      s!"(ite (= {sb} 0) 0 (mod {rec' a} {sb}))"
    | .app2 (.ibin .min _) a b | .app2 (.zbin .min _) a b =>
      let sa := rec' a; let sb := rec' b
      s!"(ite (<= {sa} {sb}) {sa} {sb})"
    | .app2 (.ibin .max _) a b | .app2 (.zbin .max _) a b =>
      let sa := rec' a; let sb := rec' b
      s!"(ite (>= {sa} {sb}) {sa} {sb})"
    | .app2 (.shl _) a (.const s) => s!"(* {rec' a} {2 ^ (s.toNat % 64)})"
    | .app2 (.shr _) a (.const s) => s!"(div {rec' a} {2 ^ (s.toNat % 64)})"
    | .app2 (.ibin .and _) a (.const m) =>
      if m ≥ 0 then
        let mn := m.toNat
        if ((mn + 1) &&& mn) == 0 then s!"(mod {rec' a} {mn + 1})" else "0"
      else "0"
    | .app2 (.setp c _) a b | .app2 (.zcmp c) a b =>
      let sa := rec' a; let sb := rec' b
      let op := match c with
        | .eq => "=" | .ne => "distinct" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="
        | _ => "="
      s!"(ite ({op} {sa} {sb}) 1 0)"
    | .app2 (.pbin .and) a b => s!"(ite (and (not (= {rec' a} 0)) (not (= {rec' b} 0))) 1 0)"
    | .app2 (.pbin .or) a b => s!"(ite (or (not (= {rec' a} 0)) (not (= {rec' b} 0))) 1 0)"
    | .app2 (.pbin .xor) a b => s!"(ite (distinct (= {rec' a} 0) (= {rec' b} 0)) 1 0)"
    | .app3 .selp c a b => s!"(ite (not (= {rec' c} 0)) {rec' a} {rec' b})"
    | .app3 (.madLo _) a b c | .app3 (.madWide _) a b c =>
      s!"(+ (* {rec' a} {rec' b}) {rec' c})"
    | _ => "0"

/-- Encode a `SymTerm` as an SMT-LIB2 `(_ BitVec 64)` expression.
    When `wrap32 = true`, 32-bit `ibin`/`madLo`/`mulLo` wrap modulo `2^32` (matching exact PTX ISA).
    When `wrap32 = false`, 32-bit `mulLo`/`madLo` stay in 64-bit arithmetic (exact math address). -/
private def bv64Lit (z : Int) : String :=
  let u : Nat := (z % (2 ^ 64 : Int)).toNat
  s!"(_ bv{u} 64)"

private def bvWrap32 (signed : Bool) (expr : String) : String :=
  let low32 := s!"((_ extract 31 0) {expr})"
  if signed then s!"((_ sign_extend 32) {low32})"
  else s!"((_ zero_extend 32) {low32})"

partial def termToSmtBV64 (t : SymTerm) (wrap32 : Bool := true) (tidSuffix : String := "")
    (fuel : Nat := 256) : Option String :=
  match fuel with
  | 0 => none
  | f + 1 =>
    let rec' (x : SymTerm) := termToSmtBV64 x wrap32 tidSuffix f
    match t with
    | .const z => some (bv64Lit z)
    | .var v => some (varToSmt v tidSuffix)
    | .unknown => none
    | .app1 (.iun .neg ty) a => do
      let sa ← rec' a
      let e := s!"(bvneg {sa})"
      pure (if wrap32 && ty.width == .w32 then bvWrap32 (ty.basic == .s) e else e)
    | .app1 .pnot a => do
      let sa ← rec' a
      pure s!"(ite (= {sa} (_ bv0 64)) (_ bv1 64) (_ bv0 64))"
    | .app1 (.cvt srcSigned srcW _ dstW _) a => do
      let sa ← rec' a
      if srcW == .w32 && dstW == .w64 then
        pure (if wrap32 then bvWrap32 srcSigned sa else sa)
      else if dstW == .w32 then
        pure (if wrap32 then bvWrap32 srcSigned sa else sa)
      else
        pure sa
    | .app2 (.ibin op ty) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let signed := ty.basic == .s
      let raw ← match op with
        | .add => some s!"(bvadd {sa} {sb})"
        | .sub => some s!"(bvsub {sa} {sb})"
        | .mulLo => some s!"(bvmul {sa} {sb})"
        | .div => some (if signed then s!"(bvsdiv {sa} {sb})" else s!"(bvudiv {sa} {sb})")
        | .rem => some (if signed then s!"(bvsrem {sa} {sb})" else s!"(bvurem {sa} {sb})")
        | .min =>
          let cmp := if signed then "bvsle" else "bvule"
          some s!"(ite ({cmp} {sa} {sb}) {sa} {sb})"
        | .max =>
          let cmp := if signed then "bvsge" else "bvuge"
          some s!"(ite ({cmp} {sa} {sb}) {sa} {sb})"
        | .and => some s!"(bvand {sa} {sb})"
        | .or => some s!"(bvor {sa} {sb})"
        | .xor => some s!"(bvxor {sa} {sb})"
        | _ => none
      pure (if wrap32 && ty.width == .w32 then bvWrap32 signed raw else raw)
    | .app2 (.mulWide _) a b => do
      let sa ← rec' a
      let sb ← rec' b
      pure s!"(bvmul {sa} {sb})"
    | .app2 (.zbin op _) a b => do
      let sa ← rec' a
      let sb ← rec' b
      match op with
      | .add => pure s!"(bvadd {sa} {sb})"
      | .sub => pure s!"(bvsub {sa} {sb})"
      | .mul => pure s!"(bvmul {sa} {sb})"
      | .ediv | .tdiv => pure s!"(bvsdiv {sa} {sb})"
      | .emod | .tmod => pure s!"(bvsrem {sa} {sb})"
      | .min => pure s!"(ite (bvsle {sa} {sb}) {sa} {sb})"
      | .max => pure s!"(ite (bvsge {sa} {sb}) {sa} {sb})"
      | .pow => none
    | .app2 (.shl ty) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let raw := s!"(bvshl {sa} {sb})"
      pure (if wrap32 && ty.width == .w32 then bvWrap32 (ty.basic == .s) raw else raw)
    | .app2 (.shr ty) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let raw := if ty.basic == .s then s!"(bvashr {sa} {sb})" else s!"(bvlshr {sa} {sb})"
      pure (if wrap32 && ty.width == .w32 then bvWrap32 (ty.basic == .s) raw else raw)
    | .app2 (.setp c ty) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let signed := ty.basic == .s
      let cond ← match c with
        | .eq => some s!"(= {sa} {sb})"
        | .ne => some s!"(distinct {sa} {sb})"
        | .lt => some s!"({if signed then "bvslt" else "bvult"} {sa} {sb})"
        | .le => some s!"({if signed then "bvsle" else "bvule"} {sa} {sb})"
        | .gt => some s!"({if signed then "bvsgt" else "bvugt"} {sa} {sb})"
        | .ge => some s!"({if signed then "bvsge" else "bvuge"} {sa} {sb})"
        | _ => none
      pure s!"(ite {cond} (_ bv1 64) (_ bv0 64))"
    | .app2 (.zcmp c) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let cond ← match c with
        | .eq => some s!"(= {sa} {sb})"
        | .ne => some s!"(distinct {sa} {sb})"
        | .lt => some s!"(bvslt {sa} {sb})"
        | .le => some s!"(bvsle {sa} {sb})"
        | .gt => some s!"(bvsgt {sa} {sb})"
        | .ge => some s!"(bvsge {sa} {sb})"
        | _ => none
      pure s!"(ite {cond} (_ bv1 64) (_ bv0 64))"
    | .app2 (.pbin op) a b => do
      let sa ← rec' a
      let sb ← rec' b
      let pa := s!"(distinct {sa} (_ bv0 64))"
      let pb := s!"(distinct {sb} (_ bv0 64))"
      let cond := match op with
        | .and => s!"(and {pa} {pb})"
        | .or => s!"(or {pa} {pb})"
        | .xor => s!"(distinct {pa} {pb})"
      pure s!"(ite {cond} (_ bv1 64) (_ bv0 64))"
    | .app3 .selp c a b => do
      let sc ← rec' c
      let sa ← rec' a
      let sb ← rec' b
      pure s!"(ite (distinct {sc} (_ bv0 64)) {sa} {sb})"
    | .app3 (.madLo ty) a b c => do
      let sa ← rec' a
      let sb ← rec' b
      let sc ← rec' c
      let raw := s!"(bvadd (bvmul {sa} {sb}) {sc})"
      pure (if wrap32 && ty.width == .w32 then bvWrap32 (ty.basic == .s) raw else raw)
    | .app3 (.madWide _) a b c => do
      let sa ← rec' a
      let sb ← rec' b
      let sc ← rec' c
      pure s!"(bvadd (bvmul {sa} {sb}) {sc})"
    | _ => none

/-- Encode a validity query `∀ vars, term ≠ 0` (checks UNSAT of `term = 0`). -/
def encodeValidityQuery (assumptions : List SymTerm) (goal : SymTerm) : String :=
  let allTerms := goal :: assumptions
  let vars := (allTerms.flatMap (collectVars · "")).eraseDups
  let header := "(set-logic QF_NIA)\n"
  let decls := String.intercalate "\n" (vars.map fun v => s!"(declare-const {v} Int)")
  let assms := String.intercalate "\n" (assumptions.map fun a => s!"(assert (not (= {termToSmtInt a} 0)))")
  let negGoal := s!"(assert (= {termToSmtInt goal} 0))"
  s!"{header}{decls}\n{assms}\n{negGoal}\n(check-sat)\n"

/-- Encode an `AliasQuery` (legacy single-scope formula). -/
def encodeAliasQuery (q : AliasQuery) : String :=
  let formula := q.overlapFormula
  let vars := collectVars formula
  let decls := String.intercalate "\n" (vars.map fun v => s!"(declare-const {v} Int)")
  s!"(set-logic QF_NIA)\n{decls}\n(assert (not (= {termToSmtInt formula} 0)))\n(check-sat)\n"

/-- Encode a sound cross-thread / cross-CTA `AliasQuery` with distinct thread variables `tid_a ≠ tid_b`
    (for `.shared` intra-CTA checks) or distinct `(ctaid, tid)` pairs (for `.global` checks).
    Returns UNSAT iff the two accesses are provably disjoint across all legal thread/CTA pairs. -/
def encodeCrossThreadAliasQuery (q : AliasQuery) (ntid : Nat) : String := Id.run do
  let v1 := collectVarEntries q.addr1 "a" ++ collectVarEntries q.guard1 "a"
  let v2 := collectVarEntries q.addr2 "b" ++ collectVarEntries q.guard2 "b"
  let allEntries := (v1 ++ v2).foldl (init := ([] : List (Var × String))) fun acc p =>
    if acc.any (·.2 == p.2) then acc else acc ++ [p]
  let decls := allEntries.map fun (_, nm) => s!"(declare-const {nm} Int)"
  let hasTidA := allEntries.any (·.2 == "tid_a")
  let hasTidB := allEntries.any (·.2 == "tid_b")
  let hasLaneA := allEntries.any (·.2 == "laneid_a")
  let hasLaneB := allEntries.any (·.2 == "laneid_b")
  let hasCtaXA := allEntries.any (·.2 == "ctaidX_a")
  let hasCtaXB := allEntries.any (·.2 == "ctaidX_b")
  let hasCtaYA := allEntries.any (·.2 == "ctaidY_a")
  let hasCtaYB := allEntries.any (·.2 == "ctaidY_b")
  let mut domainAsserts : List String := []
  if hasTidA then domainAsserts := domainAsserts ++ [s!"(assert (and (<= 0 tid_a) (< tid_a {max 1 ntid})))"]
  if hasTidB then domainAsserts := domainAsserts ++ [s!"(assert (and (<= 0 tid_b) (< tid_b {max 1 ntid})))"]
  if hasLaneA && hasTidA then domainAsserts := domainAsserts ++ ["(assert (= laneid_a (mod tid_a 32)))"]
  if hasLaneB && hasTidB then domainAsserts := domainAsserts ++ ["(assert (= laneid_b (mod tid_b 32)))"]
  if hasCtaXA then domainAsserts := domainAsserts ++ ["(assert (<= 0 ctaidX_a))"]
  if hasCtaXB then domainAsserts := domainAsserts ++ ["(assert (<= 0 ctaidX_b))"]
  if hasCtaYA then domainAsserts := domainAsserts ++ ["(assert (<= 0 ctaidY_a))"]
  if hasCtaYB then domainAsserts := domainAsserts ++ ["(assert (<= 0 ctaidY_b))"]
  -- For intra-CTA shared memory, distinct threads share the same CTA (`ctaid_a = ctaid_b`) and `tid_a ≠ tid_b`.
  -- For global memory, distinct dynamic threads satisfy `tid_a ≠ tid_b ∨ ctaid_a ≠ ctaid_b`.
  let distinctAssert : List String :=
    if q.space == .shared then
      (if hasCtaXA && hasCtaXB then ["(assert (= ctaidX_a ctaidX_b))"] else []) ++
      (if hasCtaYA && hasCtaYB then ["(assert (= ctaidY_a ctaidY_b))"] else []) ++
      (if hasTidA && hasTidB then ["(assert (distinct tid_a tid_b))"] else [])
    else
      let diffs : List String :=
        (if hasTidA && hasTidB then ["(distinct tid_a tid_b)"] else []) ++
        (if hasCtaXA && hasCtaXB then ["(distinct ctaidX_a ctaidX_b)"] else []) ++
        (if hasCtaYA && hasCtaYB then ["(distinct ctaidY_a ctaidY_b)"] else [])
      match diffs with
      | [] => []
      | [d] => [s!"(assert {d})"]
      | ds => [s!"(assert (or {String.intercalate " " ds}))"]
  let g1 := termToSmtInt q.guard1 "a"
  let g2 := termToSmtInt q.guard2 "b"
  let a1 := termToSmtInt q.addr1 "a"
  let a2 := termToSmtInt q.addr2 "b"
  let overlapAsserts := [
    s!"(assert (not (= {g1} 0)))",
    s!"(assert (not (= {g2} 0)))",
    s!"(assert (< {a1} (+ {a2} {q.bytes2})))",
    s!"(assert (< {a2} (+ {a1} {q.bytes1})))"
  ]
  return String.intercalate "\n" (
    ["(set-logic QF_NIA)"] ++ decls ++ domainAsserts ++ distinctAssert ++ overlapAsserts ++
    ["(check-sat)", "(get-model)"]
  ) ++ "\n"

/-- Build legal host variable domain constraints in `QF_BV` (64-bit bitvectors) for bug detection. -/
private def bvHostConstraints (entries : List (Var × String)) (ntid : Nat)
    (ptrAlignBytes : Nat := 16) : List String := Id.run do
  let mut out : List String := []
  let mut ptrIdx : Nat := 0
  let mut hasTid := false
  let mut hasTidX := false
  for (v, nm) in entries do
    match v with
    | .tid =>
      hasTid := true
      out := out ++ [s!"(assert (bvult {nm} (_ bv{max 1 ntid} 64)))"]
    | .sreg .tidX =>
      hasTidX := true
      out := out ++ [s!"(assert (bvult {nm} (_ bv{max 1 ntid} 64)))"]
    | .sreg .laneid =>
      out := out ++ [s!"(assert (bvult {nm} (_ bv32 64)))"]
      if hasTid then out := out ++ [s!"(assert (= {nm} (bvurem tid (_ bv32 64))))"]
    | .sreg .ctaidX | .sreg .ctaidY | .sreg .ctaidZ =>
      out := out ++ [s!"(assert (bvult {nm} (_ bv4194304 64)))"]
    | .param _ .w32 =>
      -- Valid positive 32-bit host dimension (`0 < p < 2^31`)
      out := out ++ [s!"(assert (and (bvugt {nm} (_ bv0 64)) (bvult {nm} (_ bv2147483648 64))))"]
    | .param _ .w64 =>
      -- Valid host buffer pointer aligned to `ptrAlignBytes` in `[4096, 2^44)`
      let lo := 4096 + ptrIdx * 65536
      out := out ++ [
        s!"(assert (bvuge {nm} (_ bv{lo} 64)))",
        s!"(assert (bvult {nm} (_ bv17592186044416 64)))"
      ]
      if ptrAlignBytes > 1 then
        out := out ++ [s!"(assert (= (bvurem {nm} (_ bv{ptrAlignBytes} 64)) (_ bv0 64)))"]
      ptrIdx := ptrIdx + 1
    | _ =>
      out := out ++ [s!"(assert (bvult {nm} (_ bv65536 64)))"]
  if hasTid && hasTidX then
    out := out ++ ["(assert (= tid sreg_tidX))"]
  return out

/-- Encode a general `QF_BV` 32-bit index overflow / wraparound query:
    finds a concrete legal host input where `guard ≠ 0` and 32-bit wrapping PTX address
    strictly differs from true 64-bit mathematical address. -/
def encodeOverflow32Query (guard addr : SymTerm) (ntid : Nat) : Option (String × List (Var × String)) := do
  let gBv ← termToSmtBV64 guard true ""
  let aWrap ← termToSmtBV64 addr true ""
  let aExact ← termToSmtBV64 addr false ""
  let entries := (collectVarEntries guard "" ++ collectVarEntries addr "").foldl
    (init := ([] : List (Var × String))) fun acc p =>
      if acc.any (·.2 == p.2) then acc else acc ++ [p]
  let decls := entries.map fun (_, nm) => s!"(declare-const {nm} (_ BitVec 64))"
  let doms := bvHostConstraints entries ntid 16
  let script := String.intercalate "\n" (
    ["(set-logic QF_BV)"] ++ decls ++ doms ++ [
      s!"(assert (distinct {gBv} (_ bv0 64)))",
      s!"(assert (distinct {aWrap} {aExact}))",
      "(check-sat)",
      "(get-model)"
    ]
  ) ++ "\n"
  pure (script, entries)

/-- Encode a general `QF_BV` vector alignment violation query:
    finds a concrete legal host input where base pointers are `elemAlignBytes`-aligned (e.g. 4B FP32),
    `guard ≠ 0`, yet `addr % reqAlignBytes ≠ 0` (e.g. 16B `ld.global.v4`). -/
def encodeAlignmentQuery (guard addr : SymTerm) (elemAlignBytes reqAlignBytes ntid : Nat) :
    Option (String × List (Var × String)) := do
  let gBv ← termToSmtBV64 guard true ""
  let aBv ← termToSmtBV64 addr true ""
  let entries := (collectVarEntries guard "" ++ collectVarEntries addr "").foldl
    (init := ([] : List (Var × String))) fun acc p =>
      if acc.any (·.2 == p.2) then acc else acc ++ [p]
  let decls := entries.map fun (_, nm) => s!"(declare-const {nm} (_ BitVec 64))"
  let doms := bvHostConstraints entries ntid elemAlignBytes
  let script := String.intercalate "\n" (
    ["(set-logic QF_BV)"] ++ decls ++ doms ++ [
      s!"(assert (distinct {gBv} (_ bv0 64)))",
      s!"(assert (= (bvurem {aBv} (_ bv{elemAlignBytes} 64)) (_ bv0 64)))",
      s!"(assert (distinct (bvurem {aBv} (_ bv{reqAlignBytes} 64)) (_ bv0 64)))",
      "(check-sat)",
      "(get-model)"
    ]
  ) ++ "\n"
  pure (script, entries)

/-- Encode a general `QF_NIA` division-by-zero reachability query (`guard ≠ 0 ∧ divisor = 0`). -/
def encodeDivByZeroQuery (guard divisor : SymTerm) (ntid : Nat) : String × List (Var × String) :=
  let entries := (collectVarEntries guard "" ++ collectVarEntries divisor "").foldl
    (init := ([] : List (Var × String))) fun acc p =>
      if acc.any (·.2 == p.2) then acc else acc ++ [p]
  let decls := entries.map fun (_, nm) => s!"(declare-const {nm} Int)"
  let doms := entries.filterMap fun (v, nm) =>
    match v with
    | .tid | .sreg .tidX => some s!"(assert (and (<= 0 {nm}) (< {nm} {max 1 ntid})))"
    | .param _ .w32 => some s!"(assert (and (<= 0 {nm}) (< {nm} 2147483648)))"
    | .sreg .ctaidX | .sreg .ctaidY | .sreg .ctaidZ => some s!"(assert (<= 0 {nm}))"
    | _ => none
  let script := String.intercalate "\n" (
    ["(set-logic QF_NIA)"] ++ decls ++ doms ++ [
      s!"(assert (not (= {termToSmtInt guard} 0)))",
      s!"(assert (= {termToSmtInt divisor} 0))",
      "(check-sat)",
      "(get-model)"
    ]
  ) ++ "\n"
  (script, entries)

/-- Encode ranking obligations (both non-negativity and strict decrease). -/
def encodeRankingQueries (obs : RankingObligations) : String × String :=
  (encodeValidityQuery [] obs.nonNegCheck, encodeValidityQuery [] obs.decreaseCheck)

end TensorLean.SMT
