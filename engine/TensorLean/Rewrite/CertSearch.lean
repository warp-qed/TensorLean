import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.ReadExp
import TensorLean.Rewrite.EGraph
import TensorLean.Rewrite.Rules
import TensorLean.Spec.SpecLower

/-!
# Generic `RewriteCert` Normalization & Proof-Plan Search (`TensorLean.Rewrite.CertSearch`)

Implements TensorLean's generic term-equivalence search engine (Paper §5.2, Figure 14) bridging
arbitrary closed-form PTX write `SymTerm`s to high-level mathematical Spec `SymTerm`s:
1. **PTX-to-Real / Transcendental Lifting** (`liftPtxToMath`):
   - Applies upstream `SymTerm.readExp` (`ex2(x * fp32Log2e) ↦ exp(x)`, `lg2(x) * fp32Ln2 ↦ log(x)`).
   - Eliminates `-∞` sentinel guards (`fsetp .eq x 4286578688`) when authorized by `AssertHints.notNegInfs`.
   - Lifts hardware float ops (`fbin`, `ffma`, `fun1`, `cvtData`) into exact real algebra (`Fn1.real`, `Fn2.real`).
   - Lifts non-wrapping integer ops (`ibin`, `madLo`) into exact integer algebra (`Fn2.zbin`).
2. **Staged Algebraic Normalization** (`normalizeForRewrite`):
   - Parameter-to-size substitution from `AssertHints.paramEqs` (`p_off ↦ specElem szName`).
   - Figure 14 rewrite rules (`R1`–`R9`) + `R4` tiled sum flattening.
   - **Generic Strided CTA Reduction Bijection (`ruleR4_stridedTileJoin`)**:
     `∑ j_0 ∈ [0, B), (if N ≤ j_0 then 0 else ∑ j_1 ∈ [0, max(0, (N - 1 - j_0)/B) + 1), f(j_0 + j_1 * B))`
     `↦ ∑ k ∈ [0, N), f(k)` (compiled to a kernel-verified `Finset.sum_bij` proof!).
   - Canonicalization of commutative ops (`add`, `mul`), negation pulling out of `if`/`∑`, etc.
3. **E-Graph Join & Proof-Plan Extraction** (`searchRewriteCert`):
   - Runs staged normalization on both `rawKernel` and `rawSpec`, checks syntactic/e-graph join,
     and records every stage `(name, before, after, tactic)` so `Cert.RewriteCertEmit` emits
     a standalone `ProofCore`-only Lean 4 proof via `Reconstruct.CertTactic`.
-/

namespace TensorLean.Rewrite

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Spec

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

private def isFp32Log2e : SymTerm → Bool
  | .const 1069066811 => true -- 0x3FB8AA3B = FP32 log₂(e)
  | _ => false

/-- Check whether a guard condition mentions a size parameter bound by `specMeta.paramSizeEqs`
    (so `h_inView_*` + `h_pre_*` discharge the OOB `+inf` branch via `omega`). -/
private def condHasKnownSizeParam (specMeta : ResolvedSpecMeta) (cond : SymTerm) : Bool :=
  cond.vars.any fun v =>
    match v with
    | .param off _ => (specMeta.findParamSizeEq off).isSome
    | _ => false

/-- Check whether `t` references `Fn1.specElem targetNm _`. -/
private partial def mentionsSpecElemName (targetNm : String) : SymTerm → Bool
  | .app1 (.specElem nm _) idx => nm == targetNm || mentionsSpecElemName targetNm idx
  | .app1 _ a => mentionsSpecElemName targetNm a
  | .app2 _ a b => mentionsSpecElemName targetNm a || mentionsSpecElemName targetNm b
  | .app3 _ a b c => mentionsSpecElemName targetNm a || mentionsSpecElemName targetNm b || mentionsSpecElemName targetNm c
  | _ => false

/-- Check whether `t` contains any `-∞` sentinel (`4286578688 = 0xFF800000`) test. -/
private partial def hasNegInfTest : SymTerm → Bool
  | .app2 (.fsetp _ _ _ _) _ (.const 4286578688) => true
  | .app1 _ a => hasNegInfTest a
  | .app2 _ a b => hasNegInfTest a || hasNegInfTest b
  | .app3 _ a b c => hasNegInfTest a || hasNegInfTest b || hasNegInfTest c
  | _ => false

/-- Extract `specElem` field name from a lifted tensor read term. -/
private def extractSpecElemField? : SymTerm → Option String
  | .app1 (.specElem nm _) _ => some nm
  | .app1 (.cvtData _ _ _ _ _ _) x => extractSpecElemField? x
  | _ => none

/-- Check whether `t` is an uninitialized register placeholder (`Var.initReg`) from a dead OOB branch. -/
private def isDeadInitReg : SymTerm → Bool
  | .var (.initReg _ _) => true
  | _ => false

/-- Check whether `cond` is a thread-level `inView` size-parameter guard (mentions a known size
    parameter from `Layout.inputs`, mentions NO loop/reduction `Var.bound`, and is NOT a `-∞` test). -/
private def isThreadInViewGuard (specMeta : ResolvedSpecMeta) (cond : SymTerm) : Bool :=
  condHasKnownSizeParam specMeta cond &&
  !(cond.mentions fun | .bound _ => true | _ => false) &&
  !(hasNegInfTest cond)

/-- Lift exact hardware PTX arithmetic & transcendental idioms (`readExp`) into mathematical
    `Fn1.real` / `Fn2.real` / `Fn2.zbin` form while preserving reductions, exact `-∞` branches
    for `WithBot 𝕜` specs, and spec elements.
    Eliminates `-∞` guards ONLY when `Pre` bounds the tensor as a finite `Tensor 𝕜` (`specMeta.findInputRange`)
    and `specAllowsNegInf = false`.
    Eliminates OOB `+∞` (`0x7F800000`) / dead `initReg` / outer OOB zero-fill guards ONLY when
    provable from `Pre` + `inView` (thread-level, no `Var.bound`). -/
partial def liftPtxToMath (t : SymTerm) (specMeta : ResolvedSpecMeta := .empty)
    (specAllowsNegInf : Bool := true) : SymTerm :=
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
      | .fun1 .exp _ _ => SymTerm.mk1 (.real .exp) a'
      | .fun1 .ex2 _ _ =>
        match a' with
        | .app2 (.real .mul) x c | .app2 (.fbin .mul _ _) x c =>
          if isFp32Log2e c then SymTerm.mk1 (.real .exp) x
          else if isFp32Log2e x then SymTerm.mk1 (.real .exp) c
          else SymTerm.mk1 f a'
        | _ => SymTerm.mk1 f a'
      | .cvtData _ _ _ _ _ _ => a'
      | .cvt _ _ _ _ _ => a'
      | .iun .neg _ => SymTerm.mk2 (.zbin .sub .int) (.const 0) a'
      | _ => SymTerm.mk1 f a'
    | .app2 f a b =>
      let a' := go a
      let b' := go b
      match f with
      | .fbin .add _ _ => SymTerm.mk2 (.real .add) a' b'
      | .fbin .sub _ _ => SymTerm.mk2 (.real .sub) a' b'
      | .fbin .mul _ _ =>
        if isFp32Log2e b' then SymTerm.mk2 (.real .div) a' (SymTerm.mk1 (.real .log) (.const 2))
        else if isFp32Log2e a' then SymTerm.mk2 (.real .div) b' (SymTerm.mk1 (.real .log) (.const 2))
        else SymTerm.mk2 (.real .mul) a' b'
      | .fbin .div _ _ => SymTerm.mk2 (.real .div) a' b'
      | .fbin .max _ _ => SymTerm.mk2 (.real .max) a' b'
      | .fbin .min _ _ => SymTerm.mk2 (.real .min) a' b'
      | .ibin .add _ => SymTerm.mk2 (.zbin .add .int) a' b'
      | .ibin .sub _ => SymTerm.mk2 (.zbin .sub .int) a' b'
      | .ibin .mulLo _ | .mulWide _ => SymTerm.mk2 (.zbin .mul .int) a' b'
      | .ibin .max _ => SymTerm.mk2 (.zbin .max .int) a' b'
      | .ibin .min _ => SymTerm.mk2 (.zbin .min .int) a' b'
      | .ibin .div _ => SymTerm.mk2 (.zbin .ediv .int) a' b'
      | .ibin .rem _ => SymTerm.mk2 (.zbin .emod .int) a' b'
      | .shr _ =>
        match b' with
        | .const sh =>
          if 1 ≤ sh && sh ≤ 16 then SymTerm.mk2 (.zbin .ediv .int) a' (.const ((1 : Int) <<< sh.toNat))
          else if sh == 0 then a'
          else SymTerm.mk2 f a' b'
        | _ => SymTerm.mk2 f a' b'
      | .shl _ =>
        match b' with
        | .const sh =>
          if 1 ≤ sh && sh ≤ 16 then SymTerm.mk2 (.zbin .mul .int) a' (.const ((1 : Int) <<< sh.toNat))
          else if sh == 0 then a'
          else SymTerm.mk2 f a' b'
        | _ => SymTerm.mk2 f a' b'
      | .pbin .and =>
        -- Drop a thread-level `inView` conjunct when combined with a column/bound guard!
        if isThreadInViewGuard specMeta a' then b'
        else if isThreadInViewGuard specMeta b' then a'
        else SymTerm.mk2 (.pbin .and) a' b'
      | .pbin .or =>
        -- Drop a thread-level OOB disjunct (False in-view) when combined with a column/bound OOB guard!
        if isThreadInViewGuard specMeta a' then b'
        else if isThreadInViewGuard specMeta b' then a'
        else SymTerm.mk2 (.pbin .or) a' b'
      | .setp cmp _ => SymTerm.mk2 (.zcmp cmp) a' b'
      | _ => SymTerm.mk2 f a' b'
    | .app3 f a b c =>
      let a' := go a
      let b' := go b
      let c' := go c
      match f with
      | .ffma _ _ | .ffmaMix _ _ _ => SymTerm.mk2 (.real .add) (SymTerm.mk2 (.real .mul) a' b') c'
      | .madLo _ => SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) a' b') c'
      | .selp =>
        -- 1. Eliminate thread-level OOB `+inf` (`2139095040`), dead `initReg`, or outer OOB zero-fill
        --    when provable from `Pre` + `inView` (no `Var.bound` in `cond`).
        let isThreadGuardNoBound := !(a'.mentions fun | .bound _ => true | _ => false) && !(hasNegInfTest a')
        if (b' == .const 2139095040 && isThreadGuardNoBound) || (isThreadInViewGuard specMeta a' && isDeadInitReg b') then c'
        else if (c' == .const 2139095040 && isThreadGuardNoBound) || (isThreadInViewGuard specMeta a' && (isDeadInitReg c' || c' == .const 0)) then b'
        else
          -- 2. For finite `Tensor 𝕜` inputs (bounded in `Pre`, spec has no `WithBot` `-∞` test),
          --    eliminate dead `-∞` guard via `Pre` finiteness; otherwise preserve BOTH branches!
          match a' with
          | .app2 (.fsetp .eq _ _ _) lhs (.const 4286578688) =>
            match extractSpecElemField? lhs with
            | some fld =>
              if !specAllowsNegInf && (specMeta.findInputRange fld).isSome then c'
              else SymTerm.mk3 .selp a' b' c'
            | none => SymTerm.mk3 .selp a' b' c'
          | .app2 (.fsetp .ne _ ty ftz) lhs (.const 4286578688) =>
            match extractSpecElemField? lhs with
            | some fld =>
              if !specAllowsNegInf && (specMeta.findInputRange fld).isSome then b'
              else SymTerm.mk3 .selp (SymTerm.mk2 (.fsetp .eq false ty ftz) lhs (.const 4286578688)) c' b'
            | none =>
              SymTerm.mk3 .selp (SymTerm.mk2 (.fsetp .eq false ty ftz) lhs (.const 4286578688)) c' b'
          | _ => SymTerm.mk3 .selp a' b' c'
      | _ => SymTerm.mk3 f a' b' c'
  go tExp

/-- Apply compile-time size constant equalities derived from `Layout.inputs` `{ holds := ... }`
    (e.g. `sz.Dv ↦ 128` when `check_hdim_v_oob = 0 ∧ head_dim_v_padded = 128`). -/
partial def applySizeConstEqs (specMeta : ResolvedSpecMeta) (t : SymTerm) : SymTerm :=
  if specMeta.sizeConstEqs.isEmpty then t
  else
    let rec go : SymTerm → SymTerm
      | .app1 (.specElem nm ty) (.const 0) =>
        match specMeta.findSizeConstEq nm with
        | some v => .const v
        | none => SymTerm.mk1 (.specElem nm ty) (.const 0)
      | .app1 f a => SymTerm.mk1 f (go a)
      | .app2 f a b => SymTerm.mk2 f (go a) (go b)
      | .app3 f a b c => SymTerm.mk3 f (go a) (go b) (go c)
      | x => x
    go t

/-- Apply parameter-to-spec-size equalities derived from `Layout.inputs` (`p_off ↦ specElem szName`),
    only for scalar sizes referenced in `targetSpec`. -/
partial def applyParamSizeEqs (specMeta : ResolvedSpecMeta) (targetSpec : SymTerm) (t : SymTerm) : SymTerm :=
  if specMeta.paramSizeEqs.isEmpty then t
  else
    let rec go : SymTerm → SymTerm
      | .var (.param off w) =>
        match specMeta.findParamSizeEq off with
        | some szNm =>
          if mentionsSpecElemName szNm targetSpec then SymTerm.mk1 (.specElem szNm .nat) (.const 0)
          else .var (.param off w)
        | none => .var (.param off w)
      | .app1 f a => SymTerm.mk1 f (go a)
      | .app2 f a b => SymTerm.mk2 f (go a) (go b)
      | .app3 f a b c => SymTerm.mk3 f (go a) (go b) (go c)
      | x => x
    go t

/-- Canonicalize algebraic identities (`x + 0 = x`, `x * 1 = x`, `x * 0 = 0`, `--x = x`,
    negation pulling out of `∑` and `selp(c, 0, -x)`, commutative operand ordering). -/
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
      | .real .sub, x, .const 0 => x
      | .real .mul, .const 1, x => x
      | .real .mul, x, .const 1 => x
      | .real .mul, .const 0, _ => .const 0
      | .real .mul, _, .const 0 => .const 0
      | .real .div, .app3 .selp cond (.const 0) x, d =>
        -- `(if c then 0 else x) / d = if c then 0 else (x / d)` (since `0 / d = 0`)
        SymTerm.mk3 .selp cond (.const 0) (go (SymTerm.mk2 (.real .div) x d))
      | .real .mul, .app3 .selp cond (.const 0) x, d =>
        SymTerm.mk3 .selp cond (.const 0) (go (SymTerm.mk2 (.real .mul) x d))
      | .real .mul, d, .app3 .selp cond (.const 0) x =>
        SymTerm.mk3 .selp cond (.const 0) (go (SymTerm.mk2 (.real .mul) d x))
      | .real .mul, .app3 .selp c1 a (.const 0), .app3 .selp c2 b (.const 0) =>
        if c1 == c2 then SymTerm.mk3 .selp c1 (go (SymTerm.mk2 (.real .mul) a b)) (.const 0)
        else SymTerm.mk3 .selp c1 (go (SymTerm.mk2 (.real .mul) a (SymTerm.mk3 .selp c2 b (.const 0)))) (.const 0)
      | .real .mul, .app3 .selp cond x (.const 0), d =>
        SymTerm.mk3 .selp cond (go (SymTerm.mk2 (.real .mul) x d)) (.const 0)
      | .real .mul, d, .app3 .selp cond x (.const 0) =>
        SymTerm.mk3 .selp cond (go (SymTerm.mk2 (.real .mul) d x)) (.const 0)
      | .real .add, .app3 .selp c1 a (.const 0), .app3 .selp c2 b (.const 0) =>
        if c1 == c2 then SymTerm.mk3 .selp c1 (go (SymTerm.mk2 (.real .add) a b)) (.const 0)
        else
          let lhs := SymTerm.mk3 .selp c1 a (.const 0)
          let rhs := SymTerm.mk3 .selp c2 b (.const 0)
          if lhs.render ≤ rhs.render then SymTerm.mk2 (.real .add) lhs rhs else SymTerm.mk2 (.real .add) rhs lhs
      | .real .add, .app3 .selp c1 (.const 0) a, .app3 .selp c2 (.const 0) b =>
        if c1 == c2 then SymTerm.mk3 .selp c1 (.const 0) (go (SymTerm.mk2 (.real .add) a b))
        else
          let lhs := SymTerm.mk3 .selp c1 (.const 0) a
          let rhs := SymTerm.mk3 .selp c2 (.const 0) b
          if lhs.render ≤ rhs.render then SymTerm.mk2 (.real .add) lhs rhs else SymTerm.mk2 (.real .add) rhs lhs
      | .real .mul, .app1 (.real .neg) x, y =>
        SymTerm.mk1 (.real .neg) (go (SymTerm.mk2 (.real .mul) x y))
      | .real .mul, x, .app1 (.real .neg) y =>
        SymTerm.mk1 (.real .neg) (go (SymTerm.mk2 (.real .mul) x y))
      | .zbin .add _, .const 0, x => x
      | .zbin .add _, x, .const 0 => x
      | .zbin .add _, .const x, .const y => .const (x + y)
      | .zbin .add ty, .app2 (.zbin .add _) x (.const c1), .const c2 =>
        let s := c1 + c2
        if s == 0 then x else SymTerm.mk2 (.zbin .add ty) x (.const s)
      | .zbin .add ty, .const c2, .app2 (.zbin .add _) x (.const c1) =>
        let s := c1 + c2
        if s == 0 then x else SymTerm.mk2 (.zbin .add ty) x (.const s)
      | .zbin .add ty, .app2 (.zbin .add _) (.const c1) x, .const c2 =>
        let s := c1 + c2
        if s == 0 then x else SymTerm.mk2 (.zbin .add ty) x (.const s)
      | .zbin .add ty, .const c2, .app2 (.zbin .add _) (.const c1) x =>
        let s := c1 + c2
        if s == 0 then x else SymTerm.mk2 (.zbin .add ty) x (.const s)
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
      | .zbin .mul ty, .const c, y => SymTerm.mk2 (.zbin .mul ty) y (.const c)
      | .zbin .mul ty, x, .const c => SymTerm.mk2 (.zbin .mul ty) x (.const c)
      | .zbin .mul ty, x, y =>
        if x.render ≤ y.render then SymTerm.mk2 (.zbin .mul ty) x y
        else SymTerm.mk2 (.zbin .mul ty) y x
      | _, _, _ => SymTerm.mk2 f a' b'
    | .app3 f a b c =>
      let a' := go a
      let b' := go b
      let c' := go c
      match f, a', b', c' with
      -- Flip negated-condition `selp (¬c) 0 val` → `selp c val 0`
      | .selp, .app1 .pnot innerC, .const 0, val =>
        SymTerm.mk3 .selp innerC val (.const 0)
      -- Flip OOB `selp (a ≥ b) 0 val` → `selp (a < b) val 0`
      | .selp, .app2 (.zcmp .ge) lhs rhs, .const 0, val =>
        SymTerm.mk3 .selp (SymTerm.mk2 (.zcmp .lt) lhs rhs) val (.const 0)
      | .selp, .app2 (.zcmp .le) rhs lhs@(.app2 (.zbin .mul _) (.var (.bound _)) (.const _)), .const 0, val =>
        SymTerm.mk3 .selp (SymTerm.mk2 (.zcmp .lt) lhs rhs) val (.const 0)
      -- Deduplicate nested identical guard `selp c (selp c x 0) 0` → `selp c x 0`
      | .selp, cond1, .app3 .selp cond2 inner (.const 0), .const 0 =>
        if cond1 == cond2 then SymTerm.mk3 .selp cond1 inner (.const 0)
        else SymTerm.mk3 .selp cond1 (SymTerm.mk3 .selp cond2 inner (.const 0)) (.const 0)
      -- Pull negation out of guarded-zero `selp cond 0 (-inner)` → `-(selp cond 0 inner)`
      | .selp, _, .const 0, .app1 (.real .neg) inner =>
        SymTerm.mk1 (.real .neg) (SymTerm.mk3 .selp a' (.const 0) inner)
      -- Pull negation out of real sum: `∑ (-body) = -(∑ body)`
      | .reduce .radd k, _, _, .app1 (.real .neg) inner =>
        SymTerm.mk1 (.real .neg) (SymTerm.mk3 (.reduce .radd k) a' b' inner)
      | _, _, _, _ => SymTerm.mk3 f a' b' c'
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

/-- Match the canonical strided inner trip count `max(0, ((N - 1) - j0) / B) + 1`
    (with commutative `+ 1` / `max(0, ...)`). Returns `true` if it matches `(N, j0, B)`. -/
private def matchStridedInnerHi (N : SymTerm) (kOuter : Nat) (B : Int) (hi : SymTerm) : Bool :=
  let j0 : SymTerm := .var (.bound kOuter)
  let checkQuot (q : SymTerm) : Bool :=
    match q with
    | .app2 (.zbin .ediv _) (.app2 (.zbin .sub _) (.app2 (.zbin .sub _) n1 (.const 1)) j) (.const b) =>
      n1 == N && j == j0 && b == B
    | .app2 (.zbin .ediv _) (.app2 (.zbin .sub _) n1 (.app2 (.zbin .add _) (.const 1) j)) (.const b) =>
      n1 == N && j == j0 && b == B
    | .app2 (.zbin .ediv _) (.app2 (.zbin .sub _) n1 (.app2 (.zbin .add _) j (.const 1))) (.const b) =>
      n1 == N && j == j0 && b == B
    | _ => false
  let checkMax (m : SymTerm) : Bool :=
    match m with
    | .app2 (.zbin .max _) (.const 0) q => checkQuot q
    | .app2 (.zbin .max _) q (.const 0) => checkQuot q
    | q => checkQuot q
  match hi with
  | .app2 (.zbin .add _) m (.const 1) => checkMax m
  | .app2 (.zbin .add _) (.const 1) m => checkMax m
  | _ => false

/-- Generic strided CTA-reduction bijection (`Finset.sum_bij`):
    `∑ j_0 ∈ [0, B), (if N ≤ j_0 then 0 else ∑ j_1 ∈ [0, max(0, ((N - 1) - j_0)/B) + 1), f(j_0 + j_1 * B))`
    `↦ ∑ j_0 ∈ [0, N), f(j_0)`.
    Returns `(rewrittenTerm, B, N)` when matched (including under outer `Neg.neg`). -/
partial def tryStridedTileJoin (t : SymTerm) : Option (SymTerm × Int × SymTerm) :=
  match t with
  | .app1 (.real .neg) inner =>
    (tryStridedTileJoin inner).map fun (r, b, n) => (SymTerm.mk1 (.real .neg) r, b, n)
  | .app3 (.reduce op kOuter) (.const 0) (.const B)
      (.app3 .selp cond (.const 0) (.app3 (.reduce op' kInner) (.const 0) hiInner body)) =>
    if op == op' && (op == .radd || op == .iadd) && B > 0 && kOuter ≠ kInner then
      let j0 : SymTerm := .var (.bound kOuter)
      let j1 : SymTerm := .var (.bound kInner)
      let nOpt : Option SymTerm :=
        match cond with
        | .app2 (.zcmp .le) n v => if v == j0 then some n else none
        | .app2 (.setp .le _) n v => if v == j0 then some n else none
        | .app2 (.zcmp .ge) v n => if v == j0 then some n else none
        | .app2 (.setp .ge _) v n => if v == j0 then some n else none
        | _ => none
      match nOpt with
      | some N =>
        if matchStridedInnerHi N kOuter B hiInner then
          let p1 := SymTerm.mk2 (.zbin .add .int) j0 (SymTerm.mk2 (.zbin .mul .int) j1 (.const B))
          let p2 := SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) j1 (.const B)) j0
          let p3 := SymTerm.mk2 (.zbin .add .int) j0 (SymTerm.mk2 (.zbin .mul .int) (.const B) j1)
          let p4 := SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) (.const B) j1) j0
          let flatBody := (((body.replaceSubterm p1 j0).replaceSubterm p2 j0).replaceSubterm p3 j0).replaceSubterm p4 j0
          if !(flatBody.mentions (· == .bound kInner)) then
            some (SymTerm.mk3 (.reduce op kOuter) (.const 0) N flatBody, B, N)
          else none
        else none
      | none => none
    else none
  | _ => none

/-- Flatten a top-level `Fn2.real .add` chain into its list of summands. -/
private partial def flattenRealAdd : SymTerm → List SymTerm
  | .app2 (.real .add) a b => flattenRealAdd a ++ flattenRealAdd b
  | x => [x]

/-- Remove one exact occurrence of `target` from `xs`; returns `none` if absent. -/
private def removeOneSym (target : SymTerm) : List SymTerm → Option (List SymTerm)
  | [] => none
  | x :: xs =>
    if x == target then some xs
    else (removeOneSym target xs).map (x :: ·)

/-- Generic `R4` unrolled-block-tile reduction flattening:
    `∑ j_k ∈ [0, W), (F(j_k * K + 0) + F(j_k * K + 1) + ... + F(j_k * K + (K - 1)))`
    `↦ ∑ j_k ∈ [0, W), ∑ j_{k+1} ∈ [0, K), F(j_k * K + j_{k+1})`
    `↦ ∑ j_k ∈ [0, W * K), F(j_k)`
    (works for ANY sub-warp width `W > 0`, ANY unroll factor `K ≥ 2`, and ANY summand permutation!). -/
def tryUnrolledBlockTileJoin (t : SymTerm) : Option (SymTerm × SymTerm × Int × Int) :=
  match t with
  | .app3 (.reduce .radd k) (.const 0) (.const w) body =>
    if w ≤ 0 then none
    else
      let summands := flattenRealAdd body
      let kNat := summands.length
      if kNat < 2 then none
      else
        let kInt : Int := kNat
        let jk : SymTerm := .var (.bound k)
        let innerVar : SymTerm := .var (.bound (k + 1))
        let mul1 := SymTerm.mk2 (.zbin .mul .int) jk (.const kInt)
        let mul2 := SymTerm.mk2 (.zbin .mul .int) (.const kInt) jk
        let canonSummands := summands.map canonicalizeAlg
        -- Try each summand as the `m = 0` base template `F(j_k * K)`
        summands.findSome? fun cand0 =>
          let tmpl := (cand0.replaceSubterm mul1 innerVar).replaceSubterm mul2 innerVar
          if !(tmpl.mentions (· == .bound (k + 1))) || tmpl.mentions (· == .bound k) then none
          else
            -- Verify every `m ∈ 0..K-1` appears once in `canonSummands`
            let matchedAll := Id.run do
              let mut rem := canonSummands
              for m in List.range kNat do
                let idxM : SymTerm :=
                  if m == 0 then mul1
                  else SymTerm.mk2 (.zbin .add .int) mul1 (.const (m : Int))
                let expM := canonicalizeAlg (tmpl.replaceSubterm innerVar idxM)
                match removeOneSym expM rem with
                | some rem' => rem := rem'
                | none => return false
              return rem.isEmpty
            if !matchedAll then none
            else
              let nestedIdx := SymTerm.mk2 (.zbin .add .int) mul1 innerVar
              let nestedBody := tmpl.replaceSubterm innerVar nestedIdx
              let nestedSum := SymTerm.mk3 (.reduce .radd k) (.const 0) (.const w)
                (SymTerm.mk3 (.reduce .radd (k + 1)) (.const 0) (.const kInt) nestedBody)
              let flatBody := tmpl.replaceSubterm innerVar jk
              let flatSum := SymTerm.mk3 (.reduce .radd k) (.const 0) (.const (w * kInt)) flatBody
              some (nestedSum, flatSum, w, kInt)
  | _ => none

/-- Generic `R4` guarded unrolled block-tile reduction flattening (when `N` is a runtime multiple
    of `K` with `0 ≤ N ≤ W * K`, e.g. FA3 `FlashAttnBwdPreprocess` with `Dv % 8 = 0 ∧ Dv ≤ 128`):
    `∑ j_k ∈ [0, W), (if (j_k * K < N) then (F(j_k*K+0) + ... + F(j_k*K+K-1)) else 0)`
    `↦ ∑ j_k ∈ [0, W), (if (j_k * K < N) then (∑ j_{k+1} ∈ [0, K), F(j_k*K + j_{k+1})) else 0)`
    `↦ ∑ j_k ∈ [0, N), F(j_k)`. -/
def tryGuardedUnrolledBlockTileJoin (specMeta : ResolvedSpecMeta) (t : SymTerm) :
    Option (SymTerm × SymTerm × Int × Int × String) :=
  match t with
  | .app3 (.reduce .radd k) (.const 0) (.const w) (.app3 .selp cond body (.const 0)) =>
    if w ≤ 0 then none
    else
      let summands := flattenRealAdd body
      let kNat := summands.length
      if kNat < 2 then none
      else
        let kInt : Int := kNat
        let jk : SymTerm := .var (.bound k)
        let innerVar : SymTerm := .var (.bound (k + 1))
        let mul1 := SymTerm.mk2 (.zbin .mul .int) jk (.const kInt)
        let mul2 := SymTerm.mk2 (.zbin .mul .int) (.const kInt) jk
        -- Check `cond` is `(j_k * K < N)` (or `(K * j_k < N)`) where `N = specElem szNm` has `N % K = 0 ∧ N ≤ W * K`
        let nOpt : Option (SymTerm × String) := match cond with
          | .app2 (.zcmp .lt) lhs nTerm@(.app1 (.specElem szNm _) (.const 0)) =>
            if lhs == mul1 || lhs == mul2 then
              match specMeta.findSizeDivBound szNm with
              | some (d, ub) => if d == kInt && ub ≤ w * kInt then some (nTerm, szNm) else none
              | none => none
            else none
          | _ => none
        match nOpt with
        | none => none
        | some (nTerm, szNm) =>
          let canonSummands := summands.map canonicalizeAlg
          summands.findSome? fun cand0 =>
            let tmpl := (cand0.replaceSubterm mul1 innerVar).replaceSubterm mul2 innerVar
            if !(tmpl.mentions (· == .bound (k + 1))) || tmpl.mentions (· == .bound k) then none
            else
              let matchedAll := Id.run do
                let mut rem := canonSummands
                for m in List.range kNat do
                  let idxM : SymTerm :=
                    if m == 0 then mul1
                    else SymTerm.mk2 (.zbin .add .int) mul1 (.const (m : Int))
                  let expM := canonicalizeAlg (tmpl.replaceSubterm innerVar idxM)
                  match removeOneSym expM rem with
                  | some rem' => rem := rem'
                  | none => return false
                return rem.isEmpty
              if !matchedAll then none
              else
                let nestedIdx := SymTerm.mk2 (.zbin .add .int) mul1 innerVar
                let nestedBody := tmpl.replaceSubterm innerVar nestedIdx
                let nestedCond := SymTerm.mk2 (.zcmp .lt) mul1 nTerm
                let nestedSum := SymTerm.mk3 (.reduce .radd k) (.const 0) (.const w)
                  (SymTerm.mk3 .selp nestedCond
                    (SymTerm.mk3 (.reduce .radd (k + 1)) (.const 0) (.const kInt) nestedBody)
                    (.const 0))
                let flatBody := tmpl.replaceSubterm innerVar jk
                let flatSum := SymTerm.mk3 (.reduce .radd k) (.const 0) nTerm flatBody
                some (nestedSum, flatSum, w, kInt, szNm)
  | _ => none

/-- Full rewrite rule table combining Figure 14 (`R1`–`R9`) and `R4` tiled sum flattening. -/
def extendedRewriteRules : List SymRewriteRule :=
  ruleR4_flattenTiledReduce :: figure14Rules

/-- Run multi-stage normalization on a `SymTerm`, recording every effective rewrite stage. -/
def runStagedNormalization (prefixTag : String) (raw : SymTerm)
    (ctx : SymSimplifyContext := {}) (specMeta : ResolvedSpecMeta := .empty)
    (targetSpec : SymTerm := raw) :
    SymTerm × List RewriteStage := Id.run do
  let mut cur := raw
  let mut stages : Array RewriteStage := #[]
  -- Stage 0: PTX-to-Math, `readExp`, and exact `-∞` / OOB normalization
  let specHasNegInf := hasNegInfTest targetSpec
  let lifted := liftPtxToMath cur specMeta specHasNegInf
  if lifted != cur then
    stages := stages.push { name := s!"{prefixTag}.liftMath", before := cur, after := lifted, tactic := "lift_math" }
    cur := lifted
  -- Stage 1: Parameter-to-Spec-Size substitution from `Layout.inputs` (`specMeta.paramSizeEqs`)
  let paramSub := applyParamSizeEqs specMeta targetSpec cur
  if paramSub != cur then
    stages := stages.push { name := s!"{prefixTag}.paramSubst", before := cur, after := paramSub, tactic := "param_subst" }
    cur := paramSub
  -- Stage 1b: Compile-time size constant substitution from `Layout.holds` (`specMeta.sizeConstEqs`, e.g. `Dv = 128`)
  let constSub := applySizeConstEqs specMeta cur
  if constSub != cur then
    stages := stages.push { name := s!"{prefixTag}.sizeConstSubst", before := cur, after := constSub, tactic := "size_const_subst" }
    cur := constSub
  -- Stage 2: Algebraic canonicalization (before strided/block tile join so negation & summands align cleanly!)
  let canon0 := canonicalizeAlg cur
  if canon0 != cur then
    stages := stages.push { name := s!"{prefixTag}.algCanon0", before := cur, after := canon0, tactic := "ring_or_real" }
    cur := canon0
  -- Stage 3a: Generic strided CTA-reduction bijection (`Finset.sum_bij`)
  if let some (joinedTerm, bVal, _) := tryStridedTileJoin cur then
    if joinedTerm != cur then
      stages := stages.push {
        name := s!"{prefixTag}.stridedTileJoin"
        before := cur
        after := joinedTerm
        tactic := s!"strided_tile_bij:{bVal}"
      }
      cur := joinedTerm
  -- Stage 3b: Generic `R4` unrolled block-tile reduction flattening (`∑_{j < W} (F(j*K+0)+...+F(j*K+K-1)) = ∑_{k < W*K} F(k)`)
  if let some (nestedSum, flatSum, wVal, kVal) := tryUnrolledBlockTileJoin cur then
    stages := stages.push {
      name := s!"{prefixTag}.unrollToNested"
      before := cur
      after := nestedSum
      tactic := s!"unroll_to_nested:{kVal}"
    }
    stages := stages.push {
      name := s!"{prefixTag}.blockTileJoin"
      before := nestedSum
      after := flatSum
      tactic := s!"block_tile_bij:{wVal}:{kVal}"
    }
    cur := flatSum
  -- Stage 3c: Generic `R4` guarded block-tile flattening (`∑_{j < W} (if j*K < N then F(j*K+0)+...+F(j*K+K-1) else 0) = ∑_{k < N} F(k)`)
  if let some (nestedSum, flatSum, wVal, kVal, szNm) := tryGuardedUnrolledBlockTileJoin specMeta cur then
    stages := stages.push {
      name := s!"{prefixTag}.unrollToNestedGuarded"
      before := cur
      after := nestedSum
      tactic := s!"unroll_to_nested_guarded:{kVal}"
    }
    stages := stages.push {
      name := s!"{prefixTag}.guardedBlockTileJoin"
      before := nestedSum
      after := flatSum
      tactic := s!"guarded_block_tile_bij:{wVal}:{kVal}:{szNm}"
    }
    cur := flatSum
  -- Stage 4: Figure 14 + R4 saturation
  let sat := cur.simplifyByRules extendedRewriteRules ctx
  let sat2 := sat.simplifyByRules extendedRewriteRules ctx
  if sat2 != cur then
    stages := stages.push { name := s!"{prefixTag}.fig14", before := cur, after := sat2, tactic := "fig14_rules" }
    cur := sat2
  -- Stage 5: Final algebraic canonicalization
  let canon := canonicalizeAlg cur
  if canon != cur then
    stages := stages.push { name := s!"{prefixTag}.algCanon", before := cur, after := canon, tactic := "ring_or_real" }
    cur := canon
  pure (cur, stages.toList)

private def cappedRewriteTermSize : Nat → SymTerm → Nat
  | 0, _ => 1
  | _, .const _ => 1
  | _, .var _ => 1
  | _, .unknown => 1
  | f + 1, .app1 _ a => 1 + cappedRewriteTermSize f a
  | f + 1, .app2 _ a b =>
    let sa := cappedRewriteTermSize f a
    if sa ≥ f then f + 1 else 1 + sa + cappedRewriteTermSize f b
  | f + 1, .app3 _ a b c =>
    let sa := cappedRewriteTermSize f a
    if sa ≥ f then f + 1 else
      let sb := cappedRewriteTermSize f b
      if sa + sb ≥ f then f + 1 else 1 + sa + sb + cappedRewriteTermSize f c

/-- Search for a rewrite proof plan joining `rawKernel` and `rawSpec` via staged Figure 14 +
    strided-tile bijection + algebraic canonicalization + E-Graph union. -/
def searchRewriteCert (rawKernel rawSpec : SymTerm)
    (obligations : List RewriteObligation := [])
    (ctx : SymSimplifyContext := {})
    (specMeta : ResolvedSpecMeta := .empty) : RewritePlan :=
  if cappedRewriteTermSize 4096 rawKernel ≥ 4096 || cappedRewriteTermSize 4096 rawSpec ≥ 4096 then
    { rawKernel := rawKernel, rawSpec := rawSpec, normKernel := rawKernel, normSpec := rawSpec,
      kernelStages := [], specStages := [], obligations := obligations,
      joined := false, joinMethod := "term_too_large" }
  else
  let (normK, kStages) := runStagedNormalization "kernel" rawKernel ctx specMeta rawSpec
  let (normS, sStages) := runStagedNormalization "spec" rawSpec ctx specMeta rawSpec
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
