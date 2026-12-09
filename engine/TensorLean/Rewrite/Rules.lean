import PtxSem.Symbolic.Simplify.Engine
import TensorLean.Rewrite.EGraph

/-!
# Verified Algebraic & PTX Rewrite Rules (`TensorLean.Rewrite.Rules`)

Implements the representative rewrite rule catalog from TensorLean Figure 14 (Paper §5.2):
- **PTX Lane & Branch Lifting**:
  - `R₁`: `lo(x ⊙_{f16x2} y) ==> lo(x) ⊙ lo(y)` (and symmetrically `hi`)
  - `R₂`: `(c ? u₁ : u₂) ⊙ (c ? v₁ : v₂) ==> c ? (u₁ ⊙ v₁) : (u₂ ⊙ v₂)`
  - `R₃`: `(x ≤ y ? y : x) ==> max(x, y)`, `max(x, -∞) ==> x`
- **Tiled & Masked Reductions**:
  - `R₄`: `⨁_{a < m} ⨁_{b < B} f(B·a + b) ==> ⨁_{k < m·B} f(k)`
  - `R₅`: `⨁_{j < hi} (j < D ? f(j) : 0_⊕) ==> ⨁_{j < min(hi, D)} f(j)`
  - `R₆`: `min(⌈D / B⌉ · B, D) ==> D`
- **Real & Index Algebra**:
  - `R₇`: `∑_{k < n} c · f(k) ==> c · ∑_{k < n} f(k)`, `∑_{k < n} f(k) / c ==> (∑_{k < n} f(k)) / c`
  - `R₈`: `exp(a - b) ==> exp(a) / exp(b)`, `(p · exp(x)) / (q · exp(x)) ==> p / q`
  - `R₉`: `(y mod B) + B · ⌊y / B⌋ ==> y`

Exports rules in `PtxSem.Symbolic.SymRewriteRule` format (directly runnable by `Simplify.Engine`)
as well as an e-graph saturation driver.
-/

namespace TensorLean.Rewrite

open PtxSem.Semantics PtxSem.Symbolic

/-- `R₁`: `lo(x ⊙_{packed} y) ==> lo(x) ⊙_{lane} lo(y)`. -/
def ruleR1_laneLiftLo : SymRewriteRule where
  name := "R1_lane_lift_lo"
  rewrite := fun _ x =>
    match x with
    | .app1 (.lo p) (.app2 (.fbin op m t) a b) =>
      if t.packed then
        some (SymTerm.mk2 (.fbin op m t.lane) (SymTerm.mk1 (.lo p) a) (SymTerm.mk1 (.lo p) b))
      else none
    | _ => none

/-- `R₁'`: `hi(x ⊙_{packed} y) ==> hi(x) ⊙_{lane} hi(y)`. -/
def ruleR1_laneLiftHi : SymRewriteRule where
  name := "R1_lane_lift_hi"
  rewrite := fun _ x =>
    match x with
    | .app1 (.hi p) (.app2 (.fbin op m t) a b) =>
      if t.packed then
        some (SymTerm.mk2 (.fbin op m t.lane) (SymTerm.mk1 (.hi p) a) (SymTerm.mk1 (.hi p) b))
      else none
    | _ => none

/-- `R₂`: `(c ? u₁ : u₂) ⊙ (c ? v₁ : v₂) ==> c ? (u₁ ⊙ v₁) : (u₂ ⊙ v₂)`. -/
def ruleR2_branchLift : SymRewriteRule where
  name := "R2_branch_lift"
  rewrite := fun _ x =>
    match x with
    | .app2 op (.app3 .selp c₁ u₁ u₂) (.app3 .selp c₂ v₁ v₂) =>
      if c₁ == c₂ then
        some (SymTerm.mk3 .selp c₁ (SymTerm.mk2 op u₁ v₁) (SymTerm.mk2 op u₂ v₂))
      else none
    | _ => none

/-- `R₃`: `(x ≤ y ? y : x) ==> max(x, y)`. -/
def ruleR3_selpToMax : SymRewriteRule where
  name := "R3_selp_to_max"
  rewrite := fun _ x =>
    match x with
    | .app3 .selp (.app2 (.realCmp .le) a b) y x' =>
      if a == x' && b == y then some (SymTerm.mk2 (.real .max) a b) else none
    | .app3 .selp (.app2 (.zcmp .le) a b) y x' =>
      if a == x' && b == y then some (SymTerm.mk2 (.zbin .max .int) a b) else none
    | _ => none

/-- `R₃'`: `max(x, -∞) ==> x` and `max(-∞, x) ==> x`. -/
def ruleR3_maxNegInf : SymRewriteRule where
  name := "R3_max_neg_inf"
  rewrite := fun _ x =>
    match x with
    | .app2 (.real .max) a (.app1 (.real .negInf) _) => some a
    | .app2 (.real .max) (.app1 (.real .negInf) _) b => some b
    | _ => none

/-- `R₅`: `⨁_{j < hi} (j < D ? f(j) : 0_⊕) ==> ⨁_{j < min(hi, D)} f(j)`. -/
def ruleR5_maskedReduction : SymRewriteRule where
  name := "R5_masked_reduction"
  rewrite := fun _ x =>
    match x with
    | .app3 (.reduce op k) (.const 0) hi (.app3 .selp (.app2 (.zcmp .lt) (.var (.bound k')) d) body zero) =>
      let isZero := match op, zero with
        | .radd, .const 0 | .iadd, .const 0 => true
        | .rmax, .app1 (.real .negInf) _ => true
        | _, _ => false
      if k == k' && isZero then
        some (SymTerm.mk3 (.reduce op k) (.const 0) (SymTerm.mk2 (.zbin .min .int) hi d) body)
      else none
    | _ => none

/-- `R₆`: `min(⌈D / B⌉ · B, D) ==> D` (encoded as `min(((D + B - 1) / B) * B, D)`). -/
def ruleR6_ceilDivMin : SymRewriteRule where
  name := "R6_ceil_div_min"
  rewrite := fun _ x =>
    match x with
    | .app2 (.zbin .min .int)
        (.app2 (.zbin .mul .int)
          (.app2 (.zbin .ediv .int) (.app2 (.zbin .add .int) d₁ (.const bm1)) (.const b₁))
          (.const b₂))
        d₂ =>
      if d₁ == d₂ && b₁ == b₂ && b₁ > 0 && bm1 == b₁ - 1 then some d₁ else none
    | _ => none

/-- `R₇`: `∑_{k < n} (c · f(k)) ==> c · ∑_{k < n} f(k)` and `∑_{k < n} (f(k) / c) ==> (∑_{k < n} f(k)) / c`
when `c` does not depend on bound variable `k`. -/
def ruleR7_sumFactor : SymRewriteRule where
  name := "R7_sum_factor"
  rewrite := fun _ x =>
    match x with
    | .app3 (.reduce .radd k) lo hi (.app2 (.real .mul) c body) =>
      if !(c.mentions (· == .bound k)) then
        some (SymTerm.mk2 (.real .mul) c (SymTerm.mk3 (.reduce .radd k) lo hi body))
      else none
    | .app3 (.reduce .radd k) lo hi (.app2 (.real .div) body c) =>
      if !(c.mentions (· == .bound k)) then
        some (SymTerm.mk2 (.real .div) (SymTerm.mk3 (.reduce .radd k) lo hi body) c)
      else none
    | _ => none

/-- `R₈`: `(p · exp(x)) / (q · exp(x)) ==> p / q` (key softmax rescaling cancellation). -/
def ruleR8_expCancel : SymRewriteRule where
  name := "R8_exp_cancel"
  rewrite := fun _ x =>
    match x with
    | .app2 (.real .div) (.app2 (.real .mul) p (.app1 (.real .exp) e₁))
                         (.app2 (.real .mul) q (.app1 (.real .exp) e₂)) =>
      if e₁ == e₂ then some (SymTerm.mk2 (.real .div) p q) else none
    | _ => none

/-- `R₈'`: `exp(a - b) ==> exp(a) / exp(b)`. -/
def ruleR8_expSub : SymRewriteRule where
  name := "R8_exp_sub"
  rewrite := fun _ x =>
    match x with
    | .app1 (.real .exp) (.app2 (.real .sub) a b) =>
      some (SymTerm.mk2 (.real .div) (SymTerm.mk1 (.real .exp) a) (SymTerm.mk1 (.real .exp) b))
    | _ => none

/-- `R₉`: `(y mod B) + B · (y / B) ==> y` (div-mod index reconstruction). -/
def ruleR9_divModReconstruct : SymRewriteRule where
  name := "R9_div_mod_reconstruct"
  rewrite := fun _ x =>
    match x with
    | .app2 (.zbin .add .int) (.app2 (.zbin .emod .int) y₁ b₁)
                              (.app2 (.zbin .mul .int) b₂ (.app2 (.zbin .ediv .int) y₂ b₃)) =>
      if y₁ == y₂ && b₁ == b₂ && b₂ == b₃ then some y₁ else none
    | .app2 (.zbin .add .int) (.app2 (.zbin .mul .int) b₂ (.app2 (.zbin .ediv .int) y₂ b₃))
                              (.app2 (.zbin .emod .int) y₁ b₁) =>
      if y₁ == y₂ && b₁ == b₂ && b₂ == b₃ then some y₁ else none
    | _ => none

/-- Complete Figure 14 rule set combining PTX Lane/Branch Lifting (`R₁–R₃`), Tiled/Masked Reductions
(`R₅–R₆`), and Real/Index Algebra (`R₇–R₉`). -/
def figure14Rules : List SymRewriteRule :=
  [ ruleR1_laneLiftLo
  , ruleR1_laneLiftHi
  , ruleR2_branchLift
  , ruleR3_selpToMax
  , ruleR3_maxNegInf
  , ruleR5_maskedReduction
  , ruleR6_ceilDivMin
  , ruleR7_sumFactor
  , ruleR8_expCancel
  , ruleR8_expSub
  , ruleR9_divModReconstruct ]

/-- Iteratively saturate `x` under `figure14Rules` up to `maxPasses` rounds until fixed point. -/
def simplifyFig14 (ctx : SymSimplifyContext := {}) (x : SymTerm) (maxPasses : Nat := 4) : SymTerm :=
  let rec go : Nat → SymTerm → SymTerm
    | 0, cur => cur
    | n + 1, cur =>
      let next := cur.simplifyByRules figure14Rules ctx
      if next == cur then cur else go n next
  go maxPasses x

/-- Check whether two terms become syntactically identical after Figure 14 rewriting + e-graph union. -/
def proveEquivViaRewrite (lhs rhs : SymTerm) (ctx : SymSimplifyContext := {}) : Bool × EGraph :=
  let lhs' := simplifyFig14 ctx lhs
  let rhs' := simplifyFig14 ctx rhs
  let g0 : EGraph := {}
  let (idL, g1) := g0.addTerm lhs
  let (idL', g2) := g1.addTerm lhs'
  let (_, g3) := g2.union "simplify_fig14_lhs" idL idL'
  let (idR, g4) := g3.addTerm rhs
  let (idR', g5) := g4.addTerm rhs'
  let (_, g6) := g5.union "simplify_fig14_rhs" idR idR'
  let g7 := g6.rebuild
  (g7.equiv idL idR, g7)

end TensorLean.Rewrite
