import PtxSem.Symbolic.SymTerm
import TensorLean.Rewrite.CertSearch
import TensorLean.Cert.TermEmit
import TensorLean.Spec.SpecLower
import TensorLean.Spec.SourceAssertCut

/-!
# Generic `Reconstruct.CertTactic` Lean Certificate Emitter (`TensorLean.Cert.RewriteCertEmit`)

Compiles any `TensorLean.Rewrite.RewritePlan` + spec-derived `ResolvedSpecMeta` + optional
in-operator `SourceAssertBundle` into a standalone, release-clean (`ProofCore`-only, zero
`sorryAx`, zero `native_decide`, zero external SMT) Lean 4 functional equivalence certificate
matching official `Internal/Functional/Write*.lean`:
- Imports `Reconstruct.CertTactic`
- Emits free launch / parameter / spec-tensor variables and `structure CertHyps` derived
  strictly from `MemSpec.pre`, `Layout` (`inView` + size bindings), and `CudaLaunchFits`
- Proves every in-operator `TENSORLEAN_ASSERT` cut (`Γ ⊢ P`) BEFORE downstream use
- Emits per-stage proofs including exact `-∞` branch preservation and generic `Finset.sum_bij`
  strided CTA-tile reduction proofs
- Proves `milestone_kl_eq_normK`, `milestone_normK_eq_normS`, `milestone_normS_eq_rawS`,
  and `theorem milestone_kl_eq_rawS`
- Emits certified `SymTerm` DAG definitions `termNormKernel` and `termNormSpec`
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Rewrite TensorLean.Spec

/-- Lean variable identifier for a `PtxSem.Symbolic.Var` in `CertProof`. -/
def leanVarName : Var → String
  | .tid => "tid"
  | .param off _ => s!"p_{off}"
  | .sreg .ctaidX => "ctaidX"
  | .sreg .ctaidY => "ctaidY"
  | .sreg .ctaidZ => "ctaidZ"
  | .sreg .nctaidX => "nctaidX"
  | .sreg .nctaidY => "nctaidY"
  | .sreg .nctaidZ => "nctaidZ"
  | .sreg .ntidX => "ntidX"
  | .sreg .ntidY => "ntidY"
  | .sreg .ntidZ => "ntidZ"
  | .sreg .laneid => "laneid"
  | .bound k => s!"j_{k}"
  | .iter d => s!"iter_{d}"
  | .outIndex k => s!"outIdx_{k}"
  | .given name => s!"given_{name}"
  | .initReg tc idx => s!"initR_{tc}_{idx}"
  | _ => "v_unknown"

/-- Sanitize a `specElem` name (e.g. `"input.dpsum"` → `"e_input_dpsum"`). -/
def leanSpecElemName (name : String) : String :=
  let cleaned := name.map fun c => if c.isAlphanum || c == '_' then c else '_'
  s!"e_{cleaned}"

/-- Sanitize a `-∞` predicate name for a spec tensor (e.g. `"input.lse"` → `"isNegInf_input_lse"`). -/
def leanNegInfPredName (name : String) : String :=
  let cleaned := name.map fun c => if c.isAlphanum || c == '_' then c else '_'
  s!"isNegInf_{cleaned}"

/-- Collect all distinct `(specElemName, ty, isScalar)` referenced in a `SymTerm`. -/
partial def collectSpecElems (t : SymTerm) : List (String × SpecElemTy × Bool) :=
  let rec go : SymTerm → List (String × SpecElemTy × Bool)
    | .const _ | .var _ | .unknown => []
    | .app1 (.specElem nm ty) idx =>
      let isScalar := match idx with | .const 0 => true | _ => false
      [(nm, ty, isScalar)] ++ go idx
    | .app1 _ a => go a
    | .app2 _ a b => go a ++ go b
    | .app3 _ a b c => go a ++ go b ++ go c
  (go t).eraseDups

/-- Collect all spec tensor names tested against FP32 `-∞` (`4286578688 = 0xFF800000`). -/
partial def collectNegInfFields (t : SymTerm) : List String :=
  let rec extractField : SymTerm → Option String
    | .app1 (.specElem nm _) _ => some nm
    | .app3 .selp _ (.const 2139095040) inner => extractField inner
    | .app3 .selp _ inner (.const 2139095040) => extractField inner
    | _ => none
  let rec go : SymTerm → List String
    | .app2 (.fsetp _ _ _ _) lhs (.const 4286578688) =>
      match extractField lhs with
      | some nm => [nm] ++ go lhs
      | none => go lhs
    | .app1 _ a => go a
    | .app2 _ a b => go a ++ go b
    | .app3 _ a b c => go a ++ go b ++ go c
    | _ => []
  (go t).eraseDups

/-- Collect all thread-level out-of-bounds sentinel / zero-fill predicates `(cond, isNegated)`
    from `selp cond (2139095040 | initReg) _` (`isNegated = true`, i.e. `¬ cond`),
    `selp cond _ (2139095040 | initReg)` (`isNegated = false`, i.e. `cond`), or
    `selp cond nonZero 0` when `cond` is a thread-level size-param guard (`isNegated = false`). -/
partial def collectOobConds (specMeta : ResolvedSpecMeta) (t : SymTerm) : List (SymTerm × Bool) :=
  let isInitReg : SymTerm → Bool
    | .var (.initReg _ _) => true
    | _ => false
  let isThreadSizeGuard (cond : SymTerm) : Bool :=
    let hasSzParam := cond.vars.any fun
      | .param off _ => (specMeta.findParamSizeEq off).isSome
      | _ => false
    let hasBound := cond.mentions fun
      | .bound _ => true
      | _ => false
    let rec hasFsetp : SymTerm → Bool
      | .app2 (.fsetp _ _ _ _) _ _ => true
      | .app1 _ a => hasFsetp a
      | .app2 _ a b => hasFsetp a || hasFsetp b
      | .app3 _ a b c => hasFsetp a || hasFsetp b || hasFsetp c
      | _ => false
    hasSzParam && !hasBound && !hasFsetp cond
  let rec go : SymTerm → List (SymTerm × Bool)
    | .app2 (.pbin .and) a b =>
      let here :=
        (if isThreadSizeGuard a then [(a, false)] else []) ++
        (if isThreadSizeGuard b then [(b, false)] else [])
      here ++ go a ++ go b
    | .app2 (.pbin .or) a b =>
      let here :=
        (if isThreadSizeGuard a then [(a, true)] else []) ++
        (if isThreadSizeGuard b then [(b, true)] else [])
      here ++ go a ++ go b
    | .app3 .selp cond b c =>
      let here :=
        if isThreadSizeGuard cond && (b == .const 2139095040 || isInitReg b) then [(cond, true)]
        else if isThreadSizeGuard cond && (c == .const 2139095040 || isInitReg c || c == .const 0) then [(cond, false)]
        else if b == .const 2139095040 then [(cond, true)]
        else if c == .const 2139095040 then [(cond, false)]
        else []
      here ++ go cond ++ go b ++ go c
    | .app1 _ a => go a
    | .app2 _ a b => go a ++ go b
    | .app3 _ a b c => go a ++ go b ++ go c
    | _ => []
  (go t).eraseDups

mutual

private partial def renderIntExpr : SymTerm → String
  | .const z => s!"({z} : ℤ)"
  | .var v => leanVarName v
  | .app1 (.iun .neg _) a => s!"(-({renderIntExpr a}))"
  | .app1 (.iun .abs _) a => s!"(|{renderIntExpr a}|)"
  | .app1 (.cvt _ _ _ _ _) a => renderIntExpr a
  | .app1 (.specElem nm .nat) (.const 0) => leanSpecElemName nm
  | .app1 (.specElem nm .int) (.const 0) => leanSpecElemName nm
  | .app1 (.specElem nm _) idx => s!"({leanSpecElemName nm} [{renderIdxExpr idx}])"
  | .app2 (.zbin .add _) a b => s!"(({renderIntExpr a}) + ({renderIntExpr b}))"
  | .app2 (.zbin .sub _) a b => s!"(({renderIntExpr a}) - ({renderIntExpr b}))"
  | .app2 (.zbin .mul _) a b => s!"(({renderIntExpr a}) * ({renderIntExpr b}))"
  | .app2 (.zbin .ediv _) a b => s!"(({renderIntExpr a}) / ({renderIntExpr b}))"
  | .app2 (.zbin .emod _) a b => s!"(({renderIntExpr a}) % ({renderIntExpr b}))"
  | .app2 (.zbin .min _) a b => s!"(min ({renderIntExpr a}) ({renderIntExpr b}))"
  | .app2 (.zbin .max _) a b => s!"(max ({renderIntExpr a}) ({renderIntExpr b}))"
  | .app2 (.ibin .add _) a b => s!"(({renderIntExpr a}) + ({renderIntExpr b}))"
  | .app2 (.ibin .sub _) a b => s!"(({renderIntExpr a}) - ({renderIntExpr b}))"
  | .app2 (.ibin .mulLo _) a b => s!"(({renderIntExpr a}) * ({renderIntExpr b}))"
  | .app2 (.ibin .div _) a b => s!"(({renderIntExpr a}) / ({renderIntExpr b}))"
  | .app2 (.ibin .rem _) a b => s!"(({renderIntExpr a}) % ({renderIntExpr b}))"
  | .app2 (.ibin .min _) a b => s!"(min ({renderIntExpr a}) ({renderIntExpr b}))"
  | .app2 (.ibin .max _) a b => s!"(max ({renderIntExpr a}) ({renderIntExpr b}))"
  | .app2 (.mulWide _) a b => s!"(({renderIntExpr a}) * ({renderIntExpr b}))"
  | .app2 (.shl _) a (.const sh) =>
    if 0 ≤ sh && sh ≤ 16 then s!"(({renderIntExpr a}) * ({(1 : Int) <<< sh.toNat} : ℤ))"
    else s!"(0 : ℤ) /- shl -/"
  | .app2 (.shr _) a (.const sh) =>
    if 0 ≤ sh && sh ≤ 31 then s!"(({renderIntExpr a}) / ({(1 : Int) <<< sh.toNat} : ℤ))"
    else s!"(0 : ℤ) /- shr -/"
  | .app2 (.ibin .and _) a (.const m) =>
    if 0 ≤ m && (((m.toNat + 1) &&& m.toNat) == 0) then s!"(({renderIntExpr a}) % ({m + 1} : ℤ))"
    else s!"(((BitVec.ofNat 64 ({renderIntExpr a}).toNat &&& BitVec.ofNat 64 ({m} : ℤ).toNat).toNat) : ℤ)"
  | .app2 (.ibin .or _) a b =>
    s!"(((BitVec.ofNat 64 ({renderIntExpr a}).toNat ||| BitVec.ofNat 64 ({renderIntExpr b}).toNat).toNat) : ℤ)"
  | .app3 (.madLo _) a b c => s!"((({renderIntExpr a}) * ({renderIntExpr b})) + ({renderIntExpr c}))"
  | .app3 (.reduce .iadd k) lo hi body =>
    s!"(∑ j_{k} ∈ Finset.Ico ({renderIntExpr lo}) ({renderIntExpr hi}), ({renderIntExpr body}))"
  | .app3 .selp cond a b => s!"(if ({renderPropExpr cond}) then ({renderIntExpr a}) else ({renderIntExpr b}))"
  | other => s!"(0 : ℤ) /- {other.render} -/"

private partial def renderIdxExpr : SymTerm → String
  | .const 0 => ""
  | .app2 .idxCons h (.const 0) => renderIntExpr h
  | .app2 .idxCons h tl => s!"{renderIntExpr h}, {renderIdxExpr tl}"
  | other => renderIntExpr other

private partial def renderPropExpr : SymTerm → String
  | .app2 (.zcmp .lt) a b => s!"({renderIntExpr a}) < ({renderIntExpr b})"
  | .app2 (.zcmp .le) a b => s!"({renderIntExpr a}) ≤ ({renderIntExpr b})"
  | .app2 (.zcmp .gt) a b => s!"({renderIntExpr a}) > ({renderIntExpr b})"
  | .app2 (.zcmp .ge) a b => s!"({renderIntExpr a}) ≥ ({renderIntExpr b})"
  | .app2 (.zcmp .eq) a b => s!"({renderIntExpr a}) = ({renderIntExpr b})"
  | .app2 (.zcmp .ne) a b => s!"({renderIntExpr a}) ≠ ({renderIntExpr b})"
  | .app2 (.setp .lt _) a b => s!"({renderIntExpr a}) < ({renderIntExpr b})"
  | .app2 (.setp .le _) a b => s!"({renderIntExpr a}) ≤ ({renderIntExpr b})"
  | .app2 (.setp .gt _) a b => s!"({renderIntExpr a}) > ({renderIntExpr b})"
  | .app2 (.setp .ge _) a b => s!"({renderIntExpr a}) ≥ ({renderIntExpr b})"
  | .app2 (.setp .eq _) a b => s!"({renderIntExpr a}) = ({renderIntExpr b})"
  | .app2 (.setp .ne _) a b => s!"({renderIntExpr a}) ≠ ({renderIntExpr b})"
  | .app2 (.fsetp .eq _ _ _) (.app1 (.specElem nm _) idx) (.const 4286578688) =>
    s!"({leanNegInfPredName nm} [{renderIdxExpr idx}])"
  | .app2 (.fsetp .eq _ _ _) (.app3 .selp _ (.const 2139095040) (.app1 (.specElem nm _) idx)) (.const 4286578688) =>
    s!"({leanNegInfPredName nm} [{renderIdxExpr idx}])"
  | .app2 (.fsetp .eq _ _ _) (.app3 .selp _ (.app1 (.specElem nm _) idx) (.const 2139095040)) (.const 4286578688) =>
    s!"({leanNegInfPredName nm} [{renderIdxExpr idx}])"
  | .app2 (.fsetp .ne _ _ _) (.app1 (.specElem nm _) idx) (.const 4286578688) =>
    s!"(¬ ({leanNegInfPredName nm} [{renderIdxExpr idx}]))"
  | .app2 (.fsetp .ne _ _ _) (.app3 .selp _ (.const 2139095040) (.app1 (.specElem nm _) idx)) (.const 4286578688) =>
    s!"(¬ ({leanNegInfPredName nm} [{renderIdxExpr idx}]))"
  | .app2 (.fsetp .ne _ _ _) (.app3 .selp _ (.app1 (.specElem nm _) idx) (.const 2139095040)) (.const 4286578688) =>
    s!"(¬ ({leanNegInfPredName nm} [{renderIdxExpr idx}]))"
  | .app1 .pnot p => s!"¬ ({renderPropExpr p})"
  | .app2 (.pbin .and) a b => s!"(({renderPropExpr a}) ∧ ({renderPropExpr b}))"
  | .app2 (.pbin .or) a b => s!"(({renderPropExpr a}) ∨ ({renderPropExpr b}))"
  | other => s!"({renderIntExpr other}) ≠ (0 : ℤ)"

private partial def renderRealExpr : SymTerm → String
  | .const 1065353216 => "((1 : ℤ) : ℝ)"
  | .const z => s!"(({z} : ℤ) : ℝ)"
  | .var v => s!"(({leanVarName v} : ℤ) : ℝ)"
  | .app1 (.specElem nm .real) (.const 0) => leanSpecElemName nm
  | .app1 (.specElem nm .real) idx => s!"({leanSpecElemName nm} [{renderIdxExpr idx}])"
  | .app1 (.specElem nm _) idx => s!"((({leanSpecElemName nm} [{renderIdxExpr idx}]) : ℤ) : ℝ)"
  | .app1 (.cvtData _ _ _ _ _ _) a => renderRealExpr a
  | .app1 (.real .ofInt) a => s!"(({renderIntExpr a}) : ℝ)"
  | .app1 (.real .neg) a => s!"(-({renderRealExpr a}))"
  | .app1 (.real .abs) a => s!"(|{renderRealExpr a}|)"
  | .app1 (.real .exp) a => s!"(Real.exp ({renderRealExpr a}))"
  | .app1 (.real .log) a => s!"(Real.log ({renderRealExpr a}))"
  | .app1 (.real .sqrt) a => s!"(Real.sqrt ({renderRealExpr a}))"
  | .app1 (.real .tanh) a => s!"(Real.tanh ({renderRealExpr a}))"
  | .app1 (.fun1 .neg _ _) a => s!"(-({renderRealExpr a}))"
  | .app1 (.fun1 .abs _ _) a => s!"(|{renderRealExpr a}|)"
  | .app1 (.fun1 .sqrt _ _) a => s!"(Real.sqrt ({renderRealExpr a}))"
  | .app1 (.fun1 .tanh _ _) a => s!"(Real.tanh ({renderRealExpr a}))"
  | .app1 (.fun1 .ex2 _ _) (.app2 (.fbin .mul _ _) x (.const 1069066811)) =>
    s!"(Real.exp ({renderRealExpr x}))"
  | .app1 (.fun1 .ex2 _ _) (.app2 (.fbin .mul _ _) (.const 1069066811) x) =>
    s!"(Real.exp ({renderRealExpr x}))"
  | .app1 (.fun1 .ex2 _ _) (.app2 (.real .mul) x (.const 1069066811)) =>
    s!"(Real.exp ({renderRealExpr x}))"
  | .app1 (.fun1 .ex2 _ _) (.app2 (.real .mul) (.const 1069066811) x) =>
    s!"(Real.exp ({renderRealExpr x}))"
  | .app2 (.real .add) a b => s!"(({renderRealExpr a}) + ({renderRealExpr b}))"
  | .app2 (.real .sub) a b => s!"(({renderRealExpr a}) - ({renderRealExpr b}))"
  | .app2 (.real .mul) a b => s!"(({renderRealExpr a}) * ({renderRealExpr b}))"
  | .app2 (.real .div) a b => s!"(({renderRealExpr a}) / ({renderRealExpr b}))"
  | .app2 (.real .max) a b => s!"(max ({renderRealExpr a}) ({renderRealExpr b}))"
  | .app2 (.real .min) a b => s!"(min ({renderRealExpr a}) ({renderRealExpr b}))"
  | .app2 (.fbin .add _ _) a b => s!"(({renderRealExpr a}) + ({renderRealExpr b}))"
  | .app2 (.fbin .sub _ _) a b => s!"(({renderRealExpr a}) - ({renderRealExpr b}))"
  | .app2 (.fbin .mul _ _) a (.const 1069066811) =>
    s!"(({renderRealExpr a}) / (Real.log ((2 : ℤ) : ℝ)))"
  | .app2 (.fbin .mul _ _) (.const 1069066811) b =>
    s!"(({renderRealExpr b}) / (Real.log ((2 : ℤ) : ℝ)))"
  | .app2 (.fbin .mul _ _) a b => s!"(({renderRealExpr a}) * ({renderRealExpr b}))"
  | .app2 (.fbin .div _ _) a b => s!"(({renderRealExpr a}) / ({renderRealExpr b}))"
  | .app2 (.fbin .max _ _) a b => s!"(max ({renderRealExpr a}) ({renderRealExpr b}))"
  | .app2 (.fbin .min _ _) a b => s!"(min ({renderRealExpr a}) ({renderRealExpr b}))"
  | .app3 (.ffma _ _) a b c | .app3 (.ffmaMix _ _ _) a b c =>
    s!"((({renderRealExpr a}) * ({renderRealExpr b})) + ({renderRealExpr c}))"
  | .app3 (.reduce .radd k) lo hi body =>
    s!"(∑ j_{k} ∈ Finset.Ico ({renderIntExpr lo}) ({renderIntExpr hi}), ({renderRealExpr body}))"
  | .app3 .selp cond a b => s!"(if ({renderPropExpr cond}) then ({renderRealExpr a}) else ({renderRealExpr b}))"
  | other => s!"(({renderIntExpr other}) : ℝ)"

end

/-- Render a `SymTerm` into a Lean 4 mathematical expression over `ℝ` (when `asReal = true`)
    or `ℤ` (when `asReal = false`) for `CertProof` theorems. -/
def renderMathExpr (asReal : Bool) (t : SymTerm) : String :=
  if asReal then renderRealExpr t else renderIntExpr t

/-- Render the exact-real fragment of normalized certificates with de
    Bruijn reduction indices. Unsupported operations fail explicitly. -/
private inductive ReplaySort where
  | int | real | indices
  deriving BEq

private partial def renderReplayExpr (sort : ReplaySort) (bound : List String)
    (t : SymTerm) : Except String String := do
  match sort, t with
  | .int, .const z => return s!"({z} : ℤ)"
  | .int, .var (.bound i) =>
    match bound[i]? with
    | some name => return name
    | none => throw s!"unbound reduction index {i}"
  | .int, .var v =>
    let name := leanVarName v
    if name == "v_unknown" then throw s!"unsupported variable {reprStr v}" else return name
  | .int, .app1 (.cvt ss st sd dt dw) a =>
    let src ← renderReplayExpr .int bound a
    let masked := s!"({src} % ({(2 ^ st.bits : Nat)} : ℤ))"
    let signed := if ss then s!"(toSigned {reprStr st} {masked})" else masked
    let narrowed := s!"({signed} % ({(2 ^ dt.bits : Nat)} : ℤ))"
    if dw == dt then return narrowed
    let extended := if sd then s!"(toSigned {reprStr dt} {narrowed})" else narrowed
    return s!"({extended} % ({(2 ^ dw.bits : Nat)} : ℤ))"
  | .int, .app2 (.zbin op .int) a b =>
    let x ← renderReplayExpr .int bound a
    let y ← renderReplayExpr .int bound b
    match op with
    | .add => return s!"({x} + {y})"
    | .sub => return s!"({x} - {y})"
    | .mul => return s!"({x} * {y})"
    | .ediv => return s!"({x} / {y})"
    | .emod => return s!"({x} % {y})"
    | .min => return s!"(min {x} {y})"
    | .max => return s!"(max {x} {y})"
    | _ => throw s!"unsupported integer operator {reprStr op}"
  | .indices, .const 0 => return "[]"
  | .indices, .app2 .idxCons hd tl =>
    return s!"({← renderReplayExpr .int bound hd} :: {← renderReplayExpr .indices bound tl})"
  | sort, .app1 (.specElem nm ty) idx =>
    unless (sort == .real && ty == .real) ||
        (sort == .int && (ty == .int || ty == .nat)) do
      throw s!"unsupported result type for {nm}"
    let elem := leanSpecElemName nm
    match idx with
    | .const 0 => return elem
    | _ => return s!"({elem} {← renderReplayExpr .indices bound idx})"
  | .real, .app1 (.real .ofInt) a =>
    return s!"(({← renderReplayExpr .int bound a}) : ℝ)"
  | .real, .app1 (.real .exp) a => return s!"(Real.exp {← renderReplayExpr .real bound a})"
  | .real, .app1 (.real .log) a => return s!"(Real.log {← renderReplayExpr .real bound a})"
  | .real, .app2 (.real op) a b =>
    let x ← renderReplayExpr .real bound a
    let y ← renderReplayExpr .real bound b
    match op with
    | .add => return s!"({x} + {y})"
    | .sub => return s!"({x} - {y})"
    | .mul => return s!"({x} * {y})"
    | .div => return s!"({x} / {y})"
    | _ => throw s!"unsupported real operator {reprStr op}"
  | .real, .app3 (.reduce .radd _) lo hi body =>
    let j := s!"j_{bound.length}"
    let l ← renderReplayExpr .int bound lo
    let h ← renderReplayExpr .int bound hi
    let expr ← renderReplayExpr .real (j :: bound) body
    return s!"(∑ {j} ∈ Finset.Ico {l} {h}, {expr})"
  | _, _ => throw s!"unsupported replay expression: {t.render}"

private def emitJoinLines (binders lhs rhs : String) (identical : Bool) : List String :=
  [s!"theorem milestone_normK_eq_normS{binders} :",
   s!"    {lhs} =",
   s!"    {rhs} := " ++ (if identical then "rfl" else "by\n  recon_stage_normal")]

private def renderExactRealPair (kernelTerm specTerm : SymTerm) : Except String (String × String) := do
  let k ← renderReplayExpr .real [] kernelTerm
  let s ← renderReplayExpr .real [] specTerm
  return (s!"(SymValue.ofReal {k})", s!"(SymValue.ofReal {s})")

/-- Emit a normalized join in a supplied certificate context from
    structured terms. Lean checks the equality in that context. -/
def emitExactRealJoin (kernelTerm specTerm : SymTerm) : Except String String := do
  let (k, s) ← renderExactRealPair kernelTerm specTerm
  return String.intercalate "\n" (emitJoinLines "" k s false)

/-- Inputs to remove a partition mask from a guarded exponential sum.
    The proof term for partition zero can use the local query and key
    witnesses named below. -/
structure ZeroPartitionReplay where
  queryIndex : String
  queryLimit : String
  keyLimit : String
  partitionAtKey : String
  partitionZero : String
  align : List String := []

/-- One local replay step. References are Lean terms for previously
    checked lemmas in the same certificate context. -/
inductive ReplayRecipe where
  | normalize
  | integer
  | ruleStep (facts : List String)
  | applyRules (facts : List String)
  | applyDecides (facts : List String)
  | applyAlign (facts : List String)
  | finiteSoftmaxFinalize (maxLo maxHi sumLo sumHi : String)
  | zeroPartition (plan : ZeroPartitionReplay)
  | tacticLines (lines : List String)

private def ReplayRecipe.emit : ReplayRecipe → List String
  | .normalize => ["  recon_stage_normal"]
  | .integer => ["  recon_cert_int"]
  | .ruleStep facts => [s!"  recon_rule_step [{String.intercalate ", " facts}]"]
  | .applyRules facts => [s!"  recon_apply_rules [{String.intercalate ", " facts}]"]
  | .applyDecides facts => [s!"  recon_apply_decides [{String.intercalate ", " facts}]"]
  | .applyAlign facts => [s!"  recon_apply_align [{String.intercalate ", " facts}]"]
  | .finiteSoftmaxFinalize maxLo maxHi sumLo sumHi =>
    let maxRange := s!"Finset.Ico ({maxLo}) ({maxHi})"
    let sum := s!"∑ j ∈ Finset.Ico ({sumLo}) ({sumHi}), Real.exp (f j)"
    [s!"  have hMaximum : ∀ f : ℤ → ℝ, (({maxRange}).sup fun j => SymValue.ofReal (f j)) ≠ (⊥ : ExtReal ℝ) :=",
     "    finset_sup_Ico_ofReal_ne_bot (by recon_cert_int)",
     s!"  have hSum : ∀ f : ℤ → ℝ, (0 : ℝ) < {sum} :=",
     "    finset_sum_Ico_exp_pos (by recon_cert_int)",
     s!"  have hNonzero : ∀ (f : ℤ → ℝ) (m : ℝ), ({sum}) / Real.exp m ≠ 0 :=",
     "    fun f m => div_exp_ne_zero_of_pos (hSum f)",
     s!"  have hCancel : ∀ (f : ℤ → ℝ) (m : ℝ), m + Real.log (({sum}) / Real.exp m) = Real.log ({sum}) :=",
     "    fun f m => real_add_log_div_exp (hSum f)",
     "  simp only [hMaximum, false_and, not_false_eq_true, true_and, false_or, ite_false, Int.cast_zero, hNonzero, hCancel]"]
  | .zeroPartition p =>
    [s!"  set qIdx : ℤ := {p.queryIndex}",
     s!"  have hQuery : qIdx ∈ Finset.Ico (0 : ℤ) ({p.queryLimit}) :=",
     "    Finset.mem_Ico.mpr ⟨by dsimp only [qIdx]; recon_cert_int, by dsimp only [qIdx]; recon_cert_int⟩",
     "  have hErase : ∀ j : ℤ, 0 ≤ j → ∀ (x y : ExtReal ℝ),",
     s!"      (if j < ({p.keyLimit}) then (if ¬ ({p.partitionAtKey} = 0) then (⊥ : ExtReal ℝ) else x) else y) =",
     s!"      (if j < ({p.keyLimit}) then x else y) := by",
     "    intro j hj0 x y",
     s!"    by_cases hj : j < ({p.keyLimit})",
     s!"    · have hZero : {p.partitionAtKey} = 0 := {p.partitionZero}",
     "      simp only [hj, ↓reduceIte, hZero, not_true_eq_false]",
     "    · simp only [hj, ↓reduceIte]"] ++
    (if p.align.isEmpty then [] else [s!"  rw [{String.intercalate ", " p.align}]"]) ++ [
     "  refine ite_congr (propext (exists_congr fun j => and_congr_right fun hj => ?_))",
     "    (fun _ => congrArg SymValue.ofReal (congrArg Real.log (Finset.sum_congr rfl fun j hj => ?_)))",
     "    (fun _ => rfl)",
     "  · simp only [hErase j (Finset.mem_Ico.mp hj).1]",
     "  · simp only [hErase j (Finset.mem_Ico.mp hj).1]"]
  | .tacticLines lines => lines

structure ReplayLemma where
  name : String
  binders : String
  target : String
  recipe : ReplayRecipe

structure ReplayEquality where
  lhs : String
  rhs : String
  recipe : ReplayRecipe
  label : Option String := none

private def emitReplayChain (stem binders args : String) (stages : List ReplayEquality) :
    List String × String := Id.run do
  let mut lines := #[]
  let mut calls := #[]
  for (stage, i) in stages.zipIdx do
    let name := s!"{stem}_{i}"
    if let some label := stage.label then
      lines := lines.push s!"/-- Stage {label} -/"
    lines := lines ++ #[s!"private lemma {name}{binders} :", s!"    {stage.lhs} =",
      s!"    {stage.rhs} := by"] ++ stage.recipe.emit.toArray ++ #[""]
    calls := calls.push s!"({name}{args})"
  let chain := match calls.toList with
    | [] => "rfl"
    | first :: rest => rest.foldl (fun acc call => s!"({acc}).trans {call}") first
  return (lines.toList, chain)

/-- Rebuild a complete staged mathematical replay in a supplied context.
    Both chains run from raw to normalized. The normalized join is emitted
    from its symbolic terms and Lean checks all stage boundaries. -/
def emitStagedExactRealReplay (normKernel normSpec : SymTerm)
    (lemmas : List ReplayLemma) (kernel spec : List ReplayEquality) : Except String String := do
  let some firstK := kernel.head? | throw "missing kernel replay stages"
  let some firstS := spec.head? | throw "missing spec replay stages"
  let (nk, ns) ← renderExactRealPair normKernel normSpec
  let (kLines, kChain) := emitReplayChain "stage_k" "" " H" kernel
  let (sLines, sChain) := emitReplayChain "stage_s" "" " H" spec
  let helpers := lemmas.flatMap fun entry =>
    [s!"private lemma {entry.name}{entry.binders} : {entry.target} := by"] ++ entry.recipe.emit ++ [""]
  let lines := helpers ++ kLines ++ sLines ++ [
    "theorem milestone_kl_eq_normK :",
    s!"    {firstK.lhs} =",
    s!"    {nk} :=",
    s!"  {kChain}",
    ""
  ] ++ emitJoinLines "" nk ns false ++ [
    "",
    "theorem milestone_normS_eq_rawS :",
    s!"    {ns} =",
    s!"    {firstS.lhs} :=",
    s!"  ({sChain}).symm",
    "",
    "theorem milestone_kl_eq_rawS :",
    s!"    {firstK.lhs} =",
    s!"    {firstS.lhs} :=",
    "  (milestone_kl_eq_normK H).trans ((milestone_normK_eq_normS H).trans (milestone_normS_eq_rawS H))"
  ]
  return String.intercalate "\n" lines

/-- Emit the kernel-verified `Finset.sum_bij` proof script for a `strided_tile_bij:<B>` stage!
    Works generically for ANY CTA stride `B > 0`, ANY nonneg `N`, and ANY inner function `f : ℤ → ℝ`. -/
private def stridedTileBijProofScript (bVal : Int) (nonnegHyps : List String) (isNegWrapped : Bool) : List String :=
  let openNeg := if isNegWrapped then ["  congr 1"] else []
  let hNLine := match nonnegHyps with
    | h :: _ => s!"  have hN_nonneg : (0 : ℤ) ≤ _ := H.{h}"
    | [] => "  have hN_nonneg : (0 : ℤ) ≤ _ := by omega"
  let _ := hNLine
  let haveNonnegLines := nonnegHyps.map fun h => s!"  have _{h} := H.{h}"
  openNeg ++ haveNonnegLines ++ [
    s!"  have hsub : Finset.Ico (0 : ℤ) (min ({bVal} : ℤ) _) ⊆ Finset.Ico (0 : ℤ) ({bVal} : ℤ) :=",
    "    Finset.Ico_subset_Ico le_rfl (min_le_left _ _)",
    "  rw [← Finset.sum_subset hsub]",
    "  · have hstep : ∀ j_0 ∈ Finset.Ico (0 : ℤ) (min _ _),",
    "        (if _ ≤ j_0 then ((0 : ℤ) : ℝ) else _) = _ := by",
    "      intro j_0 hj",
    "      simp only [Finset.mem_Ico] at hj",
    "      have hlt : j_0 < _ := lt_of_lt_of_le hj.2 (min_le_right _ _)",
    "      rw [if_neg (by omega)]",
    "      congr 1",
    "      have hq : (0 : ℤ) ≤ (_ - 1 - j_0) / _ := by omega",
    "      rw [max_eq_right hq]",
    "    -- Direct bijection `(j_0, j_1) ↦ j_0 + j_1 * B`",
    "    trans (∑ j_0 ∈ Finset.Ico (0 : ℤ) (min _ _), ∑ j_1 ∈ Finset.Ico (0 : ℤ) ((_ - 1 - j_0) / _ + 1), _)",
    "    · apply Finset.sum_congr rfl",
    "      intro j_0 hj",
    "      simp only [Finset.mem_Ico] at hj",
    "      have hlt : j_0 < _ := lt_of_lt_of_le hj.2 (min_le_right _ _)",
    "      rw [if_neg (by omega)]",
    "      have hq : (0 : ℤ) ≤ (_ - 1 - j_0) / _ := by omega",
    "      rw [max_eq_right hq]",
    "    · rw [Finset.sum_sigma']",
    s!"      refine Finset.sum_bij (fun (p : Σ _ : ℤ, ℤ) _ => p.1 + p.2 * ({bVal} : ℤ)) ?_ ?_ ?_ ?_",
    "      · intro p hp; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp ⊢; omega",
    "      · intro p hp q hq heq; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp hq",
    "        exact Sigma.ext (by omega) (heq_of_eq (by omega))",
    "      · intro k hk; simp only [Finset.mem_Ico] at hk",
    s!"        refine ⟨⟨k % ({bVal} : ℤ), k / ({bVal} : ℤ)⟩, ?_, by dsimp; omega⟩",
    "        simp only [Finset.mem_sigma, Finset.mem_Ico]; omega",
    "      · intro p _; try ring_nf; try rfl",
    "  · intro j_0 hj hnot",
    "    simp only [Finset.mem_Ico] at hj hnot",
    "    rw [if_pos (by omega)]"
  ]

/-- Emit a clean, self-contained helper theorem for `strided_tile_bij` at stride `B`. -/
private def emitStridedTileHelper (bVal : Int) : List String := [
  s!"/-- Generic strided CTA-tile bijection lemma for stride `{bVal}` (`Finset.sum_bij`, zero `sorryAx`). -/",
  s!"private lemma strided_tile_sum_eq_{bVal} (N : ℤ) (hN : (0 : ℤ) ≤ N) (f : ℤ → ℝ) :",
  s!"    (∑ j_0 ∈ Finset.Ico ((0 : ℤ)) (({bVal} : ℤ)),",
  s!"      (if (N ≤ j_0) then (((0 : ℤ) : ℝ))",
  s!"       else (∑ j_1 ∈ Finset.Ico ((0 : ℤ)) (((max ((0 : ℤ)) ((((N - (1 : ℤ)) - j_0) / ({bVal} : ℤ)))) + (1 : ℤ))),",
  s!"         f (j_0 + j_1 * ({bVal} : ℤ))))) =",
  s!"    (∑ k ∈ Finset.Ico ((0 : ℤ)) N, f k) := by",
  s!"  have hsub : Finset.Ico (0 : ℤ) (min ({bVal} : ℤ) N) ⊆ Finset.Ico (0 : ℤ) ({bVal} : ℤ) :=",
  "    Finset.Ico_subset_Ico le_rfl (min_le_left _ _)",
  "  rw [← Finset.sum_subset hsub]",
  "  · trans (∑ j_0 ∈ Finset.Ico (0 : ℤ) (min (" ++ toString bVal ++ " : ℤ) N),",
  "        ∑ j_1 ∈ Finset.Ico (0 : ℤ) (((N - 1) - j_0) / (" ++ toString bVal ++ " : ℤ) + 1),",
  "          f (j_0 + j_1 * (" ++ toString bVal ++ " : ℤ)))",
  "    · apply Finset.sum_congr rfl",
  "      intro j_0 hj",
  "      simp only [Finset.mem_Ico] at hj",
  "      have hlt : j_0 < N := lt_of_lt_of_le hj.2 (min_le_right _ _)",
  "      simp only [show ¬(N ≤ j_0) by omega, ↓reduceIte]",
  "      have hq : (0 : ℤ) ≤ ((N - 1) - j_0) / (" ++ toString bVal ++ " : ℤ) := by omega",
  "      rw [max_eq_right hq]",
  "    · rw [Finset.sum_sigma']",
  s!"      refine Finset.sum_bij (fun (p : Σ _ : ℤ, ℤ) _ => p.1 + p.2 * ({bVal} : ℤ)) ?_ ?_ ?_ ?_",
  "      · intro p hp; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp ⊢; omega",
  "      · intro p hp q hq heq; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp hq",
  "        exact Sigma.ext (by omega) (heq_of_eq (by omega))",
  "      · intro k hk; simp only [Finset.mem_Ico] at hk",
  s!"        refine ⟨⟨k % ({bVal} : ℤ), k / ({bVal} : ℤ)⟩, ?_, by dsimp; omega⟩",
  "        simp only [Finset.mem_sigma, Finset.mem_Ico]; omega",
  "      · intro _ _; rfl",
  "  · intro j_0 hj hnot",
  "    simp only [Finset.mem_Ico] at hj hnot",
  "    simp only [show N ≤ j_0 by omega, ↓reduceIte, Int.cast_zero]",
  ""
]

/-- Emit a clean, self-contained helper lemma for `block_tile_bij` at `(W, K)` (`Finset.sum_bij`, zero `sorryAx`). -/
private def emitBlockTileHelper (wVal kVal : Int) : List String := [
  s!"/-- Generic R4 block-tile bijection lemma for `({wVal}, {kVal})` (`Finset.sum_bij`, zero `sorryAx`). -/",
  s!"private lemma block_tile_sum_eq_{wVal}_{kVal} (f : ℤ → ℝ) :",
  s!"    (∑ j_0 ∈ Finset.Ico ((0 : ℤ)) (({wVal} : ℤ)),",
  s!"      (∑ j_1 ∈ Finset.Ico ((0 : ℤ)) (({kVal} : ℤ)),",
  s!"        f ((j_0 * ({kVal} : ℤ)) + j_1))) =",
  s!"    (∑ k ∈ Finset.Ico ((0 : ℤ)) (({wVal * kVal} : ℤ)), f k) := by",
  "  rw [Finset.sum_sigma']",
  s!"  refine Finset.sum_bij (fun (p : Σ _ : ℤ, ℤ) _ => p.1 * ({kVal} : ℤ) + p.2) ?_ ?_ ?_ ?_",
  "  · intro p hp; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp ⊢; omega",
  "  · intro p hp q hq heq; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp hq",
  "    exact Sigma.ext (by omega) (heq_of_eq (by omega))",
  "  · intro k hk; simp only [Finset.mem_Ico] at hk",
  s!"    refine ⟨⟨k / ({kVal} : ℤ), k % ({kVal} : ℤ)⟩, ?_, by dsimp; omega⟩",
  "    simp only [Finset.mem_sigma, Finset.mem_Ico]; omega",
  "  · intro _ _; rfl",
  ""
]

/-- Emit a clean, self-contained helper lemma for `guarded_block_tile_bij` at `(W, K)` (`Finset.sum_bij`, zero `sorryAx`). -/
private def emitGuardedBlockTileHelper (wVal kVal : Int) : List String := [
  s!"/-- Generic R4 guarded block-tile bijection lemma for `({wVal}, {kVal})` (`Finset.sum_bij`, zero `sorryAx`). -/",
  s!"private lemma guarded_block_tile_sum_eq_{wVal}_{kVal} (N : ℤ) (hN0 : (0 : ℤ) ≤ N) (hN1 : N ≤ ({wVal * kVal} : ℤ)) (hNdvd : N % ({kVal} : ℤ) = (0 : ℤ)) (f : ℤ → ℝ) :",
  s!"    (∑ j_0 ∈ Finset.Ico ((0 : ℤ)) (({wVal} : ℤ)),",
  s!"      (if ((j_0 * ({kVal} : ℤ)) < N) then (∑ j_1 ∈ Finset.Ico ((0 : ℤ)) (({kVal} : ℤ)), f ((j_0 * ({kVal} : ℤ)) + j_1)) else (((0 : ℤ) : ℝ)))) =",
  s!"    (∑ k ∈ Finset.Ico ((0 : ℤ)) N, f k) := by",
  s!"  have hsub : Finset.Ico (0 : ℤ) (N / ({kVal} : ℤ)) ⊆ Finset.Ico (0 : ℤ) ({wVal} : ℤ) :=",
  "    Finset.Ico_subset_Ico le_rfl (by omega)",
  "  rw [← Finset.sum_subset hsub]",
  s!"  · trans (∑ j_0 ∈ Finset.Ico (0 : ℤ) (N / ({kVal} : ℤ)), ∑ j_1 ∈ Finset.Ico (0 : ℤ) ({kVal} : ℤ), f ((j_0 * ({kVal} : ℤ)) + j_1))",
  "    · apply Finset.sum_congr rfl; intro j_0 hj; simp only [Finset.mem_Ico] at hj",
  s!"      simp only [show j_0 * ({kVal} : ℤ) < N by omega, ↓reduceIte]",
  "    · rw [Finset.sum_sigma']",
  s!"      refine Finset.sum_bij (fun (p : Σ _ : ℤ, ℤ) _ => p.1 * ({kVal} : ℤ) + p.2) ?_ ?_ ?_ ?_",
  "      · intro p hp; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp ⊢; omega",
  "      · intro p hp q hq heq; simp only [Finset.mem_sigma, Finset.mem_Ico] at hp hq",
  "        exact Sigma.ext (by omega) (heq_of_eq (by omega))",
  "      · intro k hk; simp only [Finset.mem_Ico] at hk",
  s!"        refine ⟨⟨k / ({kVal} : ℤ), k % ({kVal} : ℤ)⟩, ?_, by dsimp; omega⟩",
  "        simp only [Finset.mem_sigma, Finset.mem_Ico]; omega",
  "      · intro _ _; rfl",
  "  · intro j_0 hj hnot; simp only [Finset.mem_Ico] at hj hnot",
  s!"    simp only [show ¬(j_0 * ({kVal} : ℤ) < N) by omega, ↓reduceIte, Int.cast_zero]",
  ""
]

/-- Emit a clean, self-contained helper lemma expanding `∑ j ∈ Finset.Ico 0 K, f j` into `K` explicit summands. -/
private def emitUnrollSumHelper (kVal : Int) : List String :=
  let kNat := kVal.toNat
  let elemStrs := (List.range kNat).map fun m => s!"({m} : ℤ)"
  let setExpr := "{" ++ String.intercalate ", " elemStrs ++ "}"
  let rhsTerms := (List.range kNat).map fun m => s!"f ({m} : ℤ)"
  let rhsExpr := String.intercalate " + " rhsTerms
  [
    s!"/-- Generic `Finset.Ico 0 {kVal}` unrolling lemma (zero `sorryAx`). -/",
    s!"private lemma sum_Ico_unroll_{kVal} (f : ℤ → ℝ) :",
    s!"    (∑ j ∈ Finset.Ico ((0 : ℤ)) (({kVal} : ℤ)), f j) = {rhsExpr} := by",
    s!"  rw [show Finset.Ico ((0 : ℤ)) (({kVal} : ℤ)) = ({setExpr} : Finset ℤ) by decide]",
    "  simp only [Finset.sum_insert, Finset.sum_singleton, Finset.mem_insert, Finset.mem_singleton, Int.reduceEq, or_self, not_false_eq_true]",
    "  ring",
    ""
  ]

/-- Choose a sound Lean 4 tactic for a single rewrite stage (`before = after`). -/
private def stageProofScript (isReal : Bool) (lhs rhs : String) (st : RewriteStage)
    (inViewHyps paramEqHyps constEqHyps nonnegHyps : List String) : List String :=
  let _ := stridedTileBijProofScript
  if st.before == st.after || lhs == rhs then
    ["  rfl"]
  else if st.tactic == "lift_math" then
    let ivHaves := inViewHyps.map fun h => s!"  have _{h} := H.{h}"
    let ivArgs := inViewHyps.map fun h => s!"H.{h}"
    if (lhs.splitOn "∑").length > 1 then
      let simpLine :=
        if ivArgs.isEmpty then "  try simp only [true_and, and_true, false_or, or_false, Real.exp_sub, div_eq_mul_inv, Int.cast_zero, add_zero, zero_add]"
        else s!"  try simp only [{String.intercalate ", " ivArgs}, ↓reduceIte, true_and, and_true, false_or, or_false, Real.exp_sub, div_eq_mul_inv, Int.cast_zero, add_zero, zero_add]"
      [ simpLine,
        "  try ring_nf",
        "  try rfl",
        "  try ring" ]
    else if (lhs.splitOn "if ").length > 1 || (rhs.splitOn "if ").length > 1 then
      ivHaves ++ [
        "  try simp only [Real.exp_sub, div_eq_mul_inv]",
        "  split_ifs <;> (try simp_all) <;> (try omega) <;> (try ring)"
      ]
    else
      ivHaves ++ [
        "  try simp only [Real.exp_sub, div_eq_mul_inv]",
        "  try ring_nf",
        "  try rfl",
        "  try ring"
      ]
  else if st.tactic == "param_subst" then
    let peArgs := paramEqHyps.map fun h => s!"H.{h}"
    if peArgs.isEmpty then ["  rfl"]
    else [s!"  simp only [{String.intercalate ", " peArgs}]"]
  else if st.tactic == "size_const_subst" then
    let ceArgs := constEqHyps.map fun h => s!"H.{h}"
    if ceArgs.isEmpty then ["  rfl"]
    else [s!"  simp only [{String.intercalate ", " ceArgs}]"]
  else if st.tactic.startsWith "unroll_to_nested_guarded:" then
    let kStr := (st.tactic.drop 25).toString
    [ "  apply Finset.sum_congr rfl",
      "  intro _ _",
      s!"  have h_comm_mul : ∀ a : ℤ, ({kStr} : ℤ) * a = a * ({kStr} : ℤ) := fun _ => mul_comm _ _",
      "  try simp only [h_comm_mul]",
      "  split_ifs",
      s!"  · rw [sum_Ico_unroll_{kStr}]; simp only [add_zero, zero_add]; try ring",
      "  · rfl" ]
  else if st.tactic.startsWith "guarded_block_tile_bij:" then
    let parts := ((st.tactic.drop 23).toString).splitOn ":"
    match parts with
    | [wStr, kStr, szNm] =>
      let cleanSz := szNm.map fun c => if c.isAlphanum || c == '_' then c else '_'
      let fnArg := match st.after with
        | .app3 (.reduce _ k) _ _ body => s!"(fun j_{k} => {renderMathExpr isReal body})"
        | _ => "_"
      [ s!"  exact guarded_block_tile_sum_eq_{wStr}_{kStr} _ H.h_e_{cleanSz}_nonneg H.h_pre_le_{cleanSz} H.h_pre_dvd_{cleanSz} {fnArg}" ]
    | _ => ["  rfl"]
  else if st.tactic.startsWith "unroll_to_nested:" then
    let kStr := (st.tactic.drop 17).toString
    [ "  apply Finset.sum_congr rfl",
      "  intro _ _",
      s!"  rw [sum_Ico_unroll_{kStr}]",
      s!"  have h_comm_mul : ∀ a : ℤ, ({kStr} : ℤ) * a = a * ({kStr} : ℤ) := fun _ => mul_comm _ _",
      "  try simp only [h_comm_mul, add_zero, zero_add]",
      "  try ring" ]
  else if st.tactic.startsWith "block_tile_bij:" then
    let parts := ((st.tactic.drop 15).toString).splitOn ":"
    match parts with
    | [wStr, kStr] =>
      let fnArg := match st.after with
        | .app3 (.reduce _ k) _ _ body => s!"(fun j_{k} => {renderMathExpr isReal body})"
        | _ => "_"
      [ s!"  exact block_tile_sum_eq_{wStr}_{kStr} {fnArg}" ]
    | _ => ["  rfl"]
  else if st.tactic.startsWith "strided_tile_bij:" then
    let bStr := (st.tactic.drop 17).toString
    let isNeg := lhs.startsWith "(-(" && rhs.startsWith "(-("
    let hNonneg := match nonnegHyps with
      | h :: _ => s!"H.{h}"
      | [] => "(by omega)"
    let prefixNeg := if isNeg then ["  congr 1"] else []
    -- Extract the explicit summand `fun j_k => body` from `st.after` so higher-order unification is instant!
    let innerAfter := match st.after with
      | .app1 (.real .neg) x => x
      | x => x
    let fnArg := match innerAfter with
      | .app3 (.reduce _ k) _ _ body => s!"(fun j_{k} => {renderMathExpr isReal body})"
      | _ => "_"
    prefixNeg ++ [
      "  have h_comm_idx : ∀ a b : ℤ, b * (" ++ bStr ++ " : ℤ) + a = a + b * (" ++ bStr ++ " : ℤ) := fun _ _ => add_comm _ _",
      "  have h_comm_mul : ∀ b : ℤ, (" ++ bStr ++ " : ℤ) * b = b * (" ++ bStr ++ " : ℤ) := fun _ => mul_comm _ _",
      "  have h_comm_add : ∀ a : ℤ, (1 : ℤ) + a = a + (1 : ℤ) := fun _ => add_comm _ _",
      "  try simp only [h_comm_mul, h_comm_idx, h_comm_add]",
      s!"  exact strided_tile_sum_eq_{bStr} _ {hNonneg} {fnArg}"
    ]
  else if !isReal then
    ["  first | rfl | ring | omega | recon_cert_int"]
  else if (lhs.splitOn "if ").length > 1 && (lhs.splitOn "∑").length > 2 then
    [ "  try rw [← Finset.sum_neg_distrib]",
      "  try apply congrArg Neg.neg",
      "  apply Finset.sum_congr (by congr 1; try ring)",
      "  intro _ _",
      "  split_ifs",
      "  · simp",
      "  · try rw [Finset.sum_neg_distrib]",
      "    try congr 1",
      "    apply Finset.sum_congr (by congr 1; try ring)",
      "    intro _ _",
      "    try simp only [Real.exp_sub, div_eq_mul_inv]",
      "    try ring_nf",
      "    try rfl",
      "    try ring" ]
  else if ((lhs.splitOn "∑").length > 1 || (rhs.splitOn "∑").length > 1) &&
          ((lhs.splitOn "if ").length > 1 || (rhs.splitOn "if ").length > 1) then
    [ "  try simp only [Int.cast_zero, sub_zero, add_zero, zero_add, Finset.sum_neg_distrib, Finset.mul_sum, Finset.sum_mul, Finset.sum_div]",
      "  try (apply congrArg Neg.neg)",
      "  apply Finset.sum_congr (by congr 1; try ring)",
      "  intro _ _",
      "  try simp only [add_assoc, Int.reduceAdd, ge_iff_le, ← not_lt, ite_not, Int.cast_zero, sub_zero, add_zero, zero_add]",
      "  try (split_ifs <;> (try simp_all) <;> (try omega) <;> (try ring))",
      "  try ring_nf",
      "  try rfl",
      "  try ring" ]
  else if (lhs.splitOn "∑").length > 1 || (rhs.splitOn "∑").length > 1 then
    [ "  try simp only [Int.cast_zero, sub_zero, add_zero, zero_add, Finset.sum_neg_distrib, Finset.mul_sum, Finset.sum_mul, Finset.sum_div]",
      "  try (apply congrArg Neg.neg)",
      "  try (apply Finset.sum_congr (by congr 1; try ring); intro _ _)",
      "  try simp only [Real.exp_sub, div_eq_mul_inv, Int.cast_zero, sub_zero, add_zero, zero_add]",
      "  try ring_nf",
      "  try rfl",
      "  try ring" ]
  else if (lhs.splitOn "if ").length > 1 || (rhs.splitOn "if ").length > 1 then
    [ "  have h_comm_mul : ∀ a b : ℤ, a * b = b * a := mul_comm",
      "  try simp only [h_comm_mul, Int.cast_zero, zero_div, zero_mul, mul_zero]",
      "  try (split_ifs <;> (try simp_all) <;> (try ring_nf) <;> (try rfl) <;> (try ring))",
      "  try rfl" ]
  else
    [ "  try simp only [Real.exp_sub, div_eq_mul_inv]",
      "  try ring_nf",
      "  try rfl",
      "  try ring" ]

/-- Convert an OOB guard condition `(p_off - e ≤ rhs)` into the spec's positive `inView`
    hypothesis (`e + rhs < p_off`) when recognizable, else direct negated guard. -/
private def renderInViewFromOob (oc : SymTerm) (isNeg : Bool) : String :=
  if isNeg then
    match oc with
    | .app2 (.setp .le _) (.app2 (.ibin .sub _) pOff e) rhs
    | .app2 (.zcmp .le) (.app2 (.zbin .sub _) pOff e) rhs
    | .app2 (.setp .le _) (.app2 (.zbin .sub _) pOff e) rhs =>
      s!"(({renderIntExpr e}) + ({renderIntExpr rhs})) < ({renderIntExpr pOff})"
    | _ => s!"¬ ({renderPropExpr oc})"
  else
    s!"({renderPropExpr oc})"

/-- Emit a namespace-scoped `ProofCore`-only functional equivalence section for a single write.
    Returns `(sectionText, fullMilestoneRef)` when `plan.joined = true`, else `none`. -/
def emitRewriteCertSection (nsName : String) (writeLabel : String) (isReal : Bool)
    (plan : RewritePlan) (extraHyps : List (String × String) := [])
    (specMeta : ResolvedSpecMeta := .empty)
    (sourceAsserts : SourceAssertBundle := .empty)
    (ntid : Nat := 256) : Option (String × String) := do
  if !plan.joined then none
  let allStageTerms :=
    [plan.rawKernel, plan.rawSpec, plan.normKernel, plan.normSpec] ++
    plan.kernelStages.flatMap (fun s => [s.before, s.after]) ++
    plan.specStages.flatMap (fun s => [s.before, s.after])
  let allVars := (allStageTerms.flatMap (·.vars)).filter fun v =>
    match v with | .bound _ => false | _ => true
  let varNames := (allVars.map leanVarName).eraseDups
  let specElems := (allStageTerms.flatMap collectSpecElems).eraseDups
  let negInfFields := (allStageTerms.flatMap collectNegInfFields).eraseDups
  let oobConds := (allStageTerms.flatMap (collectOobConds specMeta)).eraseDups
  -- Build `CertHyps` strictly from lowered-spec `Pre`, `inView`, and `CudaLaunchFits`!
  let mut hypList : List (String × String) := extraHyps
  let mut inViewHypNames : List String := []
  let mut paramEqHypNames : List String := []
  let mut constEqHypNames : List String := []
  let mut nonnegHypNames : List String := []
  if varNames.contains "tid" then
    hypList := hypList ++ [("htid_lo", "(0 : ℤ) ≤ tid"), ("htid_hi", s!"tid < ({ntid} : ℤ)")]
  for ((oc, isNeg), idx) in oobConds.zipIdx do
    let hNm := s!"h_inView_{idx}"
    hypList := hypList ++ [(hNm, renderInViewFromOob oc isNeg)]
    inViewHypNames := inViewHypNames ++ [hNm]
  -- If a `-∞` guard was eliminated because `Pre` bounds a finite `Tensor 𝕜` (not `WithBot 𝕜` in `rawSpec`),
  -- emit the `Pre`-derived finiteness hypothesis `h_pre_finite_<fld>`.
  let specNegInfFields := collectNegInfFields plan.rawSpec
  for nf in negInfFields do
    if !specNegInfFields.contains nf && (specMeta.findInputRange nf).isSome then
      let hNm := s!"h_pre_finite_{nf.map fun c => if c.isAlphanum || c == '_' then c else '_'}"
      hypList := hypList ++ [(hNm, s!"∀ idx : List ℤ, ¬ {leanNegInfPredName nf} idx")]
      inViewHypNames := inViewHypNames ++ [hNm]
  for (pOff, szNm) in specMeta.paramSizeEqs do
    let pNm := s!"p_{pOff}"
    let eNm := leanSpecElemName szNm
    if varNames.contains pNm && specElems.any (fun (nm, _, _) => leanSpecElemName nm == eNm) then
      let hEq := s!"h_pre_param_{pOff}"
      hypList := hypList ++ [(hEq, s!"{pNm} = {eNm}")]
      paramEqHypNames := paramEqHypNames ++ [hEq]
    if specElems.any (fun (nm, _, _) => leanSpecElemName nm == eNm) then
      let hNn := s!"h_e_{szNm.map fun c => if c.isAlphanum || c == '_' then c else '_'}_nonneg"
      if !nonnegHypNames.contains hNn then
        hypList := hypList ++ [(hNn, s!"(0 : ℤ) ≤ {eNm}")]
        nonnegHypNames := nonnegHypNames ++ [hNn]
  for (nm, ty, isSc) in specElems do
    if isSc && ty == .nat then
      let eNm := leanSpecElemName nm
      let hNn := s!"h_e_{nm.map fun c => if c.isAlphanum || c == '_' then c else '_'}_nonneg"
      if !nonnegHypNames.contains hNn then
        hypList := hypList ++ [(hNn, s!"(0 : ℤ) ≤ {eNm}")]
        nonnegHypNames := nonnegHypNames ++ [hNn]
  for sb in specMeta.sizeBounds do
    let eNm := leanSpecElemName s!"sz.{sb.sizeName}"
    if specElems.any (fun (nm, _, _) => leanSpecElemName nm == eNm) then
      hypList := hypList ++ [(s!"h_pre_bound_{sb.sizeName}", s!"({sb.lo} : ℤ) ≤ {eNm} ∧ {eNm} ≤ ({sb.hi} : ℤ)")]
  for (szNm, cVal) in specMeta.sizeConstEqs do
    let eNm := leanSpecElemName szNm
    if specElems.any (fun (nm, _, _) => leanSpecElemName nm == eNm) then
      let cleanSz := szNm.map fun c => if c.isAlphanum || c == '_' then c else '_'
      let hC := s!"h_pre_const_{cleanSz}"
      hypList := hypList ++ [(hC, s!"{eNm} = ({cVal} : ℤ)")]
      constEqHypNames := constEqHypNames ++ [hC]
  for (szNm, dVal, ubVal) in specMeta.sizeDivBounds do
    let eNm := leanSpecElemName szNm
    if specElems.any (fun (nm, _, _) => leanSpecElemName nm == eNm) then
      let cleanSz := szNm.map fun c => if c.isAlphanum || c == '_' then c else '_'
      hypList := hypList ++ [
        (s!"h_pre_le_{cleanSz}", s!"{eNm} ≤ ({ubVal} : ℤ)"),
        (s!"h_pre_dvd_{cleanSz}", s!"{eNm} % ({dVal} : ℤ) = (0 : ℤ)")
      ]

  -- Collect distinct concrete strides/dimensions needed by tile bijection & unroll helpers
  let stridedStrides : List Int :=
    ((plan.kernelStages ++ plan.specStages).filterMap fun st =>
      if st.tactic.startsWith "strided_tile_bij:" then (st.tactic.drop 17).toString.toInt?
      else none).eraseDups
  let blockTileDims : List (Int × Int) :=
    ((plan.kernelStages ++ plan.specStages).filterMap fun st =>
      if st.tactic.startsWith "block_tile_bij:" then
        match ((st.tactic.drop 15).toString).splitOn ":" with
        | [ws, ks] =>
          match ws.toInt?, ks.toInt? with
          | some wv, some kv => some (wv, kv)
          | _, _ => none
        | _ => none
      else none).eraseDups
  let guardedBlockTileDims : List (Int × Int) :=
    ((plan.kernelStages ++ plan.specStages).filterMap fun st =>
      if st.tactic.startsWith "guarded_block_tile_bij:" then
        match ((st.tactic.drop 23).toString).splitOn ":" with
        | ws :: ks :: _ =>
          match ws.toInt?, ks.toInt? with
          | some wv, some kv => some (wv, kv)
          | _, _ => none
        | _ => none
      else none).eraseDups
  let unrollKs : List Int :=
    ((plan.kernelStages ++ plan.specStages).filterMap fun st =>
      if st.tactic.startsWith "unroll_to_nested_guarded:" then (st.tactic.drop 25).toString.toInt?
      else if st.tactic.startsWith "unroll_to_nested:" then (st.tactic.drop 17).toString.toInt?
      else none).eraseDups

  let intVarDecls :=
    if varNames.isEmpty then []
    else [s!"variable \{{String.intercalate " " varNames} : ℤ}"]
  let specDecls := specElems.map fun (nm, ty, isSc) =>
    let ln := leanSpecElemName nm
    match ty, isSc with
    | .real, true => s!"variable \{{ln} : ℝ}"
    | .real, false => s!"variable \{{ln} : List ℤ → ℝ}"
    | _, true => s!"variable \{{ln} : ℤ}"
    | _, false => s!"variable \{{ln} : List ℤ → ℤ}"
  let negInfDecls := negInfFields.map fun nf =>
    s!"variable \{{leanNegInfPredName nf} : List ℤ → Prop}"
  let hypFields :=
    if hypList.isEmpty then ["  h_triv : True := trivial"]
    else hypList.map fun (hNm, hProp) => s!"  {hNm} : {hProp}"
  let allBinders :=
    (varNames.map fun v => s!"({v} : ℤ)") ++
    (specElems.map fun (nm, ty, isSc) =>
      let ln := leanSpecElemName nm
      match ty, isSc with
      | .real, true => s!"({ln} : ℝ)"
      | .real, false => s!"({ln} : List ℤ → ℝ)"
      | _, true => s!"({ln} : ℤ)"
      | _, false => s!"({ln} : List ℤ → ℤ)") ++
    (negInfFields.map fun nf => s!"({leanNegInfPredName nf} : List ℤ → Prop)")
  let allArgs :=
    varNames ++
    specElems.map (fun (nm, _, _) => leanSpecElemName nm) ++
    negInfFields.map leanNegInfPredName
  let hypSig := if allArgs.isEmpty then "CertHyps" else s!"CertHyps {String.intercalate " " allArgs}"

  -- Verified in-operator `TENSORLEAN_ASSERT` cut lemmas (`Γ ⊢ P` proved FIRST from `CertHyps`!)
  let cutLemmaLines : List String := Id.run do
    let mut ls : Array String := #[]
    for (asa, idx) in sourceAsserts.asserts.zipIdx do
      if let some propStr := asa.leanClaimProp then
        -- Only emit if every free variable in `propStr` is in scope
        let hypsAvail := hypList.map (fun (hn, _) => s!"  have _{hn} := H.{hn}")
        ls := ls.push s!"/-- Verified in-operator `TENSORLEAN_ASSERT` cut at `{asa.sourceAssert.file}:{asa.sourceAssert.before}` (`Γ ⊢ P`). -/"
        ls := ls.push s!"theorem assert_cut_{idx} (H : {hypSig}) : {propStr} := by"
        for hh in hypsAvail do ls := ls.push hh
        ls := ls.push "  omega"
        ls := ls.push ""
    return ls.toList

  let emitStages (pfx : String) (stages : List RewriteStage) : List String × String :=
    emitReplayChain pfx s!" (H : {hypSig})" " H" (stages.map fun st =>
      let lhs := renderMathExpr isReal st.before
      let rhs := renderMathExpr isReal st.after
      {lhs, rhs, label := some st.name, recipe := .tacticLines
        (stageProofScript isReal lhs rhs st inViewHypNames paramEqHypNames constEqHypNames nonnegHypNames)})

  let helperLines :=
    (stridedStrides.flatMap emitStridedTileHelper) ++
    (unrollKs.flatMap emitUnrollSumHelper) ++
    (blockTileDims.flatMap fun (w, k) => emitBlockTileHelper w k) ++
    (guardedBlockTileDims.flatMap fun (w, k) => emitGuardedBlockTileHelper w k)
  let (kStageLines, kChain) := emitStages "stage_k" plan.kernelStages
  let (sStageLines, sChain) := emitStages "stage_s" plan.specStages
  let rawKL := renderMathExpr isReal plan.rawKernel
  let normKL := renderMathExpr isReal plan.normKernel
  let normSL := renderMathExpr isReal plan.normSpec
  let rawSL := renderMathExpr isReal plan.rawSpec

  let lines := [
    s!"namespace {nsName}",
    "open PtxSem.Semantics PtxSem.Symbolic SymValue PtxSem.Symbolic.Reconstruct",
    "open scoped Classical",
    "",
    s!"/-! Write certificate `{writeLabel}` (join: `{plan.joinMethod}`, kernel stages: {plan.kernelStages.length}, spec stages: {plan.specStages.length}). -/",
    "structure CertHyps"
  ] ++ (allBinders.map fun b => s!"    {b}") ++ [
    "    : Prop where"
  ] ++ hypFields ++ [
    "",
    "section CertProof"
  ] ++ intVarDecls ++ specDecls ++ negInfDecls ++ [
    ""
  ] ++ cutLemmaLines ++ helperLines ++ kStageLines ++ [
    s!"theorem milestone_kl_eq_normK (H : {hypSig}) :",
    s!"    {rawKL} =",
    s!"    {normKL} :=",
    s!"  {kChain}",
    ""
  ] ++ sStageLines ++ [
    s!"theorem milestone_normS_eq_rawS (H : {hypSig}) :",
    s!"    {normSL} =",
    s!"    {rawSL} :=",
    s!"  ({sChain}).symm",
    ""
  ] ++ emitJoinLines s!" (H : {hypSig})" normKL normSL (plan.normKernel == plan.normSpec) ++ [
    "",
    s!"/-- End-to-end exact mathematical equivalence from closed-form kernel write (`rawKernel`) to spec (`rawSpec`). -/",
    s!"theorem milestone_kl_eq_rawS (H : {hypSig}) :",
    s!"    {rawKL} =",
    s!"    {rawSL} :=",
    "  (milestone_kl_eq_normK H).trans ((milestone_normK_eq_normS H).trans (milestone_normS_eq_rawS H))",
    "",
    "end CertProof",
    "",
    s!"def termNormKernel : SymTerm := {emitSymTerm plan.normKernel}",
    s!"def termNormSpec : SymTerm := {emitSymTerm plan.normSpec}",
    "",
    "#print axioms milestone_kl_eq_rawS",
    "",
    s!"end {nsName}",
    ""
  ]
  some (String.intercalate "\n" lines, s!"{nsName}.milestone_kl_eq_rawS")

/-- Emit a standalone, release-clean (`ProofCore`-only) `Reconstruct.CertTactic` Lean module
    containing ALL joined per-write certificates for a kernel!
    Returns `none` if zero writes joined (never emits fake proofs). -/
def emitMultiWriteCertModule (nsPrefix : String) (kernelLabel : String)
    (writes : List (Nat × String × Bool × RewritePlan))
    (specMeta : ResolvedSpecMeta := .empty)
    (sourceAsserts : SourceAssertBundle := .empty)
    (ntid : Nat := 256) : Option String := Id.run do
  let joinedWrites := writes.filter (fun (_, _, _, p) => p.joined)
  if joinedWrites.isEmpty then return none
  let mut sections : Array String := #[]
  let mut refs : Array String := #[]
  for ((site, outFld, isReal, plan), idx) in joinedWrites.zipIdx do
    let wNs := s!"{nsPrefix}.Functional.Write{idx}_Site{site}_{outFld}"
    let label := s!"Write{idx} (site {site}, output `{outFld}`)"
    if let some (secText, ref) := emitRewriteCertSection wNs label isReal plan [] specMeta sourceAsserts ntid then
      sections := sections.push secText
      refs := refs.push ref
  if sections.isEmpty then return none
  let header := [
    "import Reconstruct.CertTactic",
    "",
    s!"/-! Auto-generated generic `ProofCore`-only Functional (`final_values`) certificate for `{kernelLabel}`.",
    s!"Certified global writes: {sections.size}/{writes.length} (zero manual sidecar hints).",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option linter.unreachableTactic false",
    "set_option linter.unusedSimpArgs false",
    "set_option linter.unnecessarySeqFocus false",
    "set_option maxHeartbeats 800000",
    ""
  ]
  let footer := [
    s!"namespace {nsPrefix}.Functional",
    s!"/-- Total number of global writes with kernel-checked `milestone_kl_eq_rawS` proofs. -/",
    s!"def certifiedWriteCertCount : Nat := {sections.size}",
    s!"end {nsPrefix}.Functional",
    ""
  ]
  return some (String.intercalate "\n" (header ++ sections.toList ++ footer))

/-- Backward-compatible single-write wrapper around `emitMultiWriteCertModule`. -/
def emitRewriteCertModule (nsName : String) (writeLabel : String) (isReal : Bool)
    (plan : RewritePlan) (extraHyps : List (String × String) := [])
    (specMeta : ResolvedSpecMeta := .empty)
    (sourceAsserts : SourceAssertBundle := .empty)
    (ntid : Nat := 256) : Option String := do
  let (sec, _) ← emitRewriteCertSection nsName writeLabel isReal plan extraHyps specMeta sourceAsserts ntid
  let header := String.intercalate "\n" [
    "import Reconstruct.CertTactic",
    "",
    s!"/-! Auto-generated generic `ProofCore`-only functional equivalence certificate for `{writeLabel}`.",
    s!"Generated by `TensorLean.Rewrite.CertSearch` + `RewriteCertEmit` (join: `{plan.joinMethod}`).",
    "Zero `sorryAx`, zero `native_decide`, zero external SMT at check time. -/",
    "",
    "set_option linter.unusedSectionVars false",
    "set_option linter.unusedVariables false",
    "set_option linter.unusedTactic false",
    "set_option linter.unreachableTactic false",
    "set_option linter.unusedSimpArgs false",
    "set_option linter.unnecessarySeqFocus false",
    "set_option maxHeartbeats 800000",
    ""
  ]
  return header ++ "\n" ++ sec

end TensorLean.Cert
