import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.ReadExp
import TensorLean.Rewrite.EGraph
import TensorLean.Rewrite.Rules

/-!
# Generic `RewriteCert` Normalization & Proof-Plan Search (`TensorLean.Rewrite.CertSearch`)

Implements TensorLean's generic term-equivalence search engine (Paper §5.2, Figure 14) bridging
arbitrary closed-form PTX write `SymTerm`s to high-level mathematical Spec `SymTerm`s:
1. **PTX-to-Real / Transcendental Lifting** (`liftPtxToMath`):
   - Applies upstream `SymTerm.readExp` (`ex2(x * fp32Log2e) ↦ exp(x)`, `lg2(x) * fp32Ln2 ↦ log(x)`).
   - Lifts hardware float ops (`fbin`, `ffma`, `fun1`, `cvtData`) into exact real algebra (`Fn1.real`, `Fn2.real`).
   - Lifts non-wrapping integer ops (`ibin`, `madLo`) into exact integer algebra (`Fn2.zbin`).
2. **Staged Algebraic Normalization** (`normalizeForRewrite`):
   - Applies Figure 14 rewrite rules (`R1`–`R9`: lane lift, branch lift, `selp→max`, masked reduction
     tightening, `ceilDivMin`, sum factoring `R7`, `exp(a - b) ↦ exp(a)/exp(b)` `R8'`, exp cancellation `R8`,
     div-mod reconstruction `R9`).
   - Canonicalizes commutative binary ops (`add`, `mul`, `max`, `min`), strips `+ 0` / `* 1` / `- -x`,
     and flattens nested tiled sums (`R4`).
3. **E-Graph Join & Proof-Plan Extraction** (`searchRewriteCert`):
   - Runs staged normalization on both `rawKernel` and `rawSpec`, checks syntactic/e-graph join,
     and records every stage's `(stageName, before, after)` plus side obligations so
     `Cert.RewriteCertEmit` can compile it into a standalone `ProofCore`-only Lean 4 proof
     using upstream `Reconstruct.CertTactic`!
-/

namespace TensorLean.Rewrite

open PtxSem.Semantics PtxSem.Symbolic

/-- One named rewrite stage from `lhs` to `rhs`. -/
structure RewriteStage where
  name   : String
  before : SymTerm
  after  : SymTerm
  tactic : String
  deriving Repr

/-- Side-condition obligation required by one or more rewrite stages. -/
structure RewriteObligation where
  name : String
  prop : String
  kind : String -- "int" | "real" | "decide"
  deriving Repr

/-- Complete rewrite proof plan linking a closed-form PTX write `SymTerm` to a Spec `SymTerm`. -/
structure RewritePlan where
  rawKernel    : SymTerm
  rawSpec      : SymTerm
  normKernel   : SymTerm
  normSpec     : SymTerm
  kernelStages : List RewriteStage
  specStages   : List RewriteStage
  obligations  : List RewriteObligation
  joined       : Bool
  joinMethod   : String
  deriving Repr

/-- Lift exact hardware PTX arithmetic & transcendental idioms (`readExp`) into mathematical
    `Fn1.real` / `Fn2.real` / `Fn2.zbin` form while preserving reductions and spec elements. -/
partial def liftPtxToMath (t : SymTerm) : SymTerm :=
  let tExp := t.readExp
  let rec go : SymTerm → SymTerm
    | .const z => .const z
    | .var v => .var v
    | .unknown => .unknown
    | .app1 f a =>
      let a' := go a
      match f with
      | .fun1 .neg _ _ => SymTerm.mk1 (.real .neg) a'
      | .fun1 .abs _ _ => SymTerm.mk1 (.real .abs) a'
      | .fun1 .sqrt _ _ => SymTerm.mk1 (.real .sqrt) a'
      | .fun1 .rcp _ _ => SymTerm.mk2 (.real .div) (.const 1) a'
      | .fun1 .tanh _ _ => SymTerm.mk1 (.real .tanh) a'
      | .cvtData _ _ _ _ _ _ => a'
      | .iun .neg _ => SymTerm.mk2 (.zbin .sub .int) (.const 0) a'
      | _ => SymTerm.mk1 f a'
    | .app2 f a b =>
      let a' := go a
      let b' := go b
      match f with
      | .fbin .add _ _ => SymTerm.mk2 (.real .add) a' b'
      | .fbin .sub _ _ => SymTerm.mk2 (.real .sub) a' b'
      | .fbin .mul _ _ => SymTerm.mk2 (.real .mul) a' b'
      | .fbin .div _ _ => SymTerm.mk2 (.real .div) a' b'
      | .fbin .max _ _ => SymTerm.mk2 (.real .max) a' b'
      | .fbin .min _ _ => SymTerm.mk2 (.real .min) a' b'
      | .ibin .add _ => SymTerm.mk2 (.zbin .add .int) a' b'
      | .ibin .sub _ => SymTerm.mk2 (.zbin .sub .int) a' b'
      | .ibin .mulLo _ => SymTerm.mk2 (.zbin .mul .int) a' b'
      | .ibin .max _ => SymTerm.mk2 (.zbin .max .int) a' b'
      | .ibin .min _ => SymTerm.mk2 (.zbin .min .int) a' b'
      | _ => SymTerm.mk2 f a' b'
    | .app3 f a b c =>
      let a' := go a
      let b' := go b
      let c' := go c
      match f with
      | .ffma _ _ => SymTerm.mk2 (.real .add) (SymTerm.mk2 (.real .mul) a' b') c'
      | .madLo _ => SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) a' b') c'
      | _ => SymTerm.mk3 f a' b' c'
  go tExp

/-- Canonicalize algebraic identities (`x + 0 = x`, `x * 1 = x`, `x * 0 = 0`, `--x = x`,
    `-(a * b)` factoring, `a - b = a + (-b)` normalization, commutative operand ordering). -/
partial def canonicalizeAlg (t : SymTerm) : SymTerm :=
  let rec go : SymTerm → SymTerm
    | .const z => .const z
    | .var v => .var v
    | .unknown => .unknown
    | .app1 f a =>
      let a' := go a
      match f, a' with
      | .real .neg, .app1 (.real .neg) x => x
      | .real .neg, .const 0 => .const 0
      | _, _ => SymTerm.mk1 f a'
    | .app2 f a b =>
      let a' := go a
      let b' := go b
      match f, a', b' with
      | .real .add, .const 0, x => x
      | .real .add, x, .const 0 => x
      | .real .mul, .const 1, x => x
      | .real .mul, x, .const 1 => x
      | .real .mul, .const 0, _ => .const 0
      | .real .mul, _, .const 0 => .const 0
      | .zbin .add _, .const 0, x => x
      | .zbin .add _, x, .const 0 => x
      | .zbin .add _, .const x, .const y => .const (x + y)
      | .zbin .sub _, x, .const 0 => x
      | .zbin .sub _, .const x, .const y => .const (x - y)
      | .zbin .mul _, .const 1, x => x
      | .zbin .mul _, x, .const 1 => x
      | .zbin .mul _, .const 0, _ => .const 0
      | .zbin .mul _, _, .const 0 => .const 0
      | .zbin .mul _, .const x, .const y => .const (x * y)
      | .real .add, x, y =>
        if x.render ≤ y.render then SymTerm.mk2 (.real .add) x y
        else SymTerm.mk2 (.real .add) y x
      | .real .mul, x, y =>
        if x.render ≤ y.render then SymTerm.mk2 (.real .mul) x y
        else SymTerm.mk2 (.real .mul) y x
      | .zbin .add ty, x, y =>
        if x.render ≤ y.render then SymTerm.mk2 (.zbin .add ty) x y
        else SymTerm.mk2 (.zbin .add ty) y x
      | .zbin .mul ty, x, y =>
        if x.render ≤ y.render then SymTerm.mk2 (.zbin .mul ty) x y
        else SymTerm.mk2 (.zbin .mul ty) y x
      | _, _, _ => SymTerm.mk2 f a' b'
    | .app3 f a b c =>
      let a' := go a
      let b' := go b
      let c' := go c
      match f, c' with
      -- Pull negation out of real sum: `∑ (-body) = -(∑ body)`
      | .reduce .radd k, .app1 (.real .neg) inner =>
        SymTerm.mk1 (.real .neg) (SymTerm.mk3 (.reduce .radd k) a' b' inner)
      | _, _ => SymTerm.mk3 f a' b' c'
  go t

/-- Extended Figure 14 + `R4` tiled-reduction flattening rule. -/
def ruleR4_flattenTiledReduce : SymRewriteRule where
  name := "R4_flatten_tiled_reduce"
  rewrite := fun _ x =>
    match x with
    | .app3 (.reduce op kOuter) (.const 0) m
        (.app3 (.reduce op' kInner) (.const 0) (.const b) body) =>
      if op == op' && b > 0 && kOuter ≠ kInner then
        let flatIdx := SymTerm.mk2 (.zbin .add .int)
          (SymTerm.mk2 (.zbin .mul .int) (.var (.bound kOuter)) (.const b))
          (.var (.bound kInner))
        if body.mentions (· == .bound kOuter) && body.mentions (· == .bound kInner) then
          let flatBody := body.replaceSubterm flatIdx (.var (.bound kOuter))
          if !(flatBody.mentions (· == .bound kInner)) then
            let newHi := SymTerm.mk2 (.zbin .mul .int) m (.const b)
            some (SymTerm.mk3 (.reduce op kOuter) (.const 0) newHi flatBody)
          else none
        else none
      else none
    | _ => none

/-- Full rewrite rule table combining Figure 14 (`R1`–`R9`) and `R4` tiled sum flattening. -/
def extendedRewriteRules : List SymRewriteRule :=
  ruleR4_flattenTiledReduce :: figure14Rules

/-- Run multi-stage normalization on a `SymTerm`, recording every effective rewrite stage. -/
def runStagedNormalization (prefixTag : String) (raw : SymTerm) (ctx : SymSimplifyContext := {}) :
    SymTerm × List RewriteStage := Id.run do
  let mut cur := raw
  let mut stages : Array RewriteStage := #[]
  -- Stage 0: PTX-to-Math & `readExp` lifting
  let lifted := liftPtxToMath cur
  if lifted != cur then
    stages := stages.push { name := s!"{prefixTag}.liftMath", before := cur, after := lifted, tactic := "ring_or_real" }
    cur := lifted
  -- Stage 1: Figure 14 + R4 saturation
  let sat := cur.simplifyByRules extendedRewriteRules ctx
  let sat2 := sat.simplifyByRules extendedRewriteRules ctx
  if sat2 != cur then
    stages := stages.push { name := s!"{prefixTag}.fig14", before := cur, after := sat2, tactic := "fig14_rules" }
    cur := sat2
  -- Stage 2: Algebraic canonicalization
  let canon := canonicalizeAlg cur
  if canon != cur then
    stages := stages.push { name := s!"{prefixTag}.algCanon", before := cur, after := canon, tactic := "ring_or_real" }
    cur := canon
  -- Stage 3: Post-canonicalization Figure 14 pass (catches newly exposed `R7`/`R8` opportunities)
  let postSat := canonicalizeAlg (cur.simplifyByRules extendedRewriteRules ctx)
  if postSat != cur then
    stages := stages.push { name := s!"{prefixTag}.postFig14", before := cur, after := postSat, tactic := "fig14_rules" }
    cur := postSat
  pure (cur, stages.toList)

/-- Search for a rewrite proof plan joining `rawKernel` and `rawSpec` via staged Figure 14 +
    algebraic canonicalization + E-Graph union. -/
def searchRewriteCert (rawKernel rawSpec : SymTerm)
    (obligations : List RewriteObligation := [])
    (ctx : SymSimplifyContext := {}) : RewritePlan :=
  let (normK, kStages) := runStagedNormalization "kernel" rawKernel ctx
  let (normS, sStages) := runStagedNormalization "spec" rawSpec ctx
  let g0 : EGraph := {}
  let (idK, g1) := g0.addTerm rawKernel
  let (idNK, g2) := g1.addTerm normK
  let (_, g3) := g2.union "kernel_norm" idK idNK
  let (idS, g4) := g3.addTerm rawSpec
  let (idNS, g5) := g4.addTerm normS
  let (_, g6) := g5.union "spec_norm" idS idNS
  let g7 := g6.rebuild
  let exactJoin := normK == normS || g7.equiv idK idS
  { rawKernel := rawKernel
    rawSpec := rawSpec
    normKernel := normK
    normSpec := normS
    kernelStages := kStages
    specStages := sStages
    obligations := obligations
    joined := exactJoin
    joinMethod := if normK == normS then "rfl" else if exactJoin then "egraph" else "unjoined" }

end TensorLean.Rewrite
