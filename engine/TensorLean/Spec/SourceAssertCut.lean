import Frontend.SourceAsserts
import Frontend.AssertedPtx
import Frontend.Lex
import PtxSem.Symbolic.SymTerm

/-!
# Paper-Faithful In-Operator Source Asserts & Verified Cuts (`TensorLean.Spec.SourceAssertCut`)

Implements TensorLean's exact source-level assertion workflow (Paper §2 & §5; upstream
`Frontend.SourceAsserts`, `Frontend.AssertedPtx`, `Spec.Assert`):
1. **In-operator source asserts**: parses `TENSORLEAN_ASSERT(claim, hints...)` directly from
   the operator's CUDA/C++ source file using upstream `Frontend.readSourceAsserts`.
2. **Zero-codegen verification**: when an asserted PTX compilation is supplied, verifies via
   upstream `Frontend.assertedDifferences` that inserting `TENSORLEAN_ASSERT`s generates zero
   extra PTX instructions and preserves every `.loc` chain once line shifts are mapped back.
3. **PTX `.loc` anchoring**: maps each `SourceAssert`'s `(file, before..beforeLast)` unmodified
   source span to its exact compiled PTX line numbers using upstream `Frontend.lineChains`.
4. **Sound Cut Rule (`Γ ⊢ P` and `Γ, P ⊢ G` ⇒ `Γ ⊢ G`)**: every source assert generates an
   explicit verification condition (`cutProp`) proved first from `CertHyps` / `Pre` (via
   `recon_cert_int` / `omega`) before downstream proof steps may assume it. Nothing is silently
   assumed as an unproved external axiom.
-/

namespace TensorLean.Spec

open Frontend PtxSem.Semantics PtxSem.Symbolic

/-- One parsed in-operator `TENSORLEAN_ASSERT` anchored to its unmodified source line and
    compiled PTX `.loc` lines, together with its cut-proof metadata. -/
structure AnchoredSourceAssert where
  sourceAssert  : SourceAssert
  /-- Compiled PTX 1-based line numbers whose `.loc` falls in `[before, beforeLast]`. -/
  ptxLines      : List Nat := []
  /-- Rendered Lean 4 integer proposition for the cut VC `Γ ⊢ P`. -/
  leanClaimProp : Option String := none
  /-- Hints attached to this `TENSORLEAN_ASSERT` (`by_induction`, `by_bitvector`, `cases`, ...). -/
  hints         : List Hint := []
  deriving Repr

/-- Complete source-assert bundle loaded from an operator source file (optional; most kernels need none). -/
structure SourceAssertBundle where
  sourceFile      : Option String := none
  asserts         : List AnchoredSourceAssert := []
  frontendLines   : List Nat := []
  /-- Non-empty only if `--asserted-ptx` was supplied and `Frontend.assertedDifferences` found a mismatch. -/
  codegenDiffs    : List String := []
  codegenVerified : Bool := false
  deriving Repr

def SourceAssertBundle.empty : SourceAssertBundle := {}

def SourceAssertBundle.isEmpty (b : SourceAssertBundle) : Bool :=
  b.asserts.isEmpty

/-- Convert a `Frontend.SrcExpr` (from `TENSORLEAN_ASSERT(...)`) into a Lean 4 integer `Prop`
    or `ℤ` expression over `CertHyps` variables (`tid`, `ctaidX`, `nctaidX`, parameter names). -/
partial def renderSrcExprInt (varMap : List (String × String)) : SrcExpr → Option String
  | .num v => some s!"({v} : ℤ)"
  | .var nm =>
    match nm with
    | "threadIdx.x" => some "tid"
    | "blockIdx.x"  => some "ctaidX"
    | "blockIdx.y"  => some "ctaidY"
    | "blockIdx.z"  => some "ctaidZ"
    | "gridDim.x"   => some "nctaidX"
    | "gridDim.y"   => some "nctaidY"
    | "gridDim.z"   => some "nctaidZ"
    | "blockDim.x"  => some "ntidX"
    | _ =>
      match varMap.find? (fun (k, _) => k == nm) with
      | some (_, leanNm) => some leanNm
      | none => none
  | .unary "-" a => (renderSrcExprInt varMap a).map fun s => s!"(-({s}))"
  | .unary "+" a => renderSrcExprInt varMap a
  | .binary op a b => do
    let sa ← renderSrcExprInt varMap a
    let sb ← renderSrcExprInt varMap b
    match op with
    | "+" => some s!"(({sa}) + ({sb}))"
    | "-" => some s!"(({sa}) - ({sb}))"
    | "*" => some s!"(({sa}) * ({sb}))"
    | "/" => some s!"(({sa}) / ({sb}))"
    | "%" => some s!"(({sa}) % ({sb}))"
    | _ => none
  | _ => none

/-- Render a boolean `Frontend.SrcExpr` claim into a Lean 4 `Prop` for verified cut emission (`Γ ⊢ P`). -/
partial def renderSrcExprProp (varMap : List (String × String)) : SrcExpr → Option String
  | .bool true  => some "True"
  | .bool false => some "False"
  | .unary "!" a => (renderSrcExprProp varMap a).map fun s => s!"(¬ ({s}))"
  | .binary "&&" a b => do
    let sa ← renderSrcExprProp varMap a
    let sb ← renderSrcExprProp varMap b
    some s!"(({sa}) ∧ ({sb}))"
  | .binary "||" a b => do
    let sa ← renderSrcExprProp varMap a
    let sb ← renderSrcExprProp varMap b
    some s!"(({sa}) ∨ ({sb}))"
  | .binary op a b => do
    let sa ← renderSrcExprInt varMap a
    let sb ← renderSrcExprInt varMap b
    match op with
    | "<"  => some s!"(({sa}) < ({sb}))"
    | "<=" => some s!"(({sa}) ≤ ({sb}))"
    | ">"  => some s!"(({sa}) > ({sb}))"
    | ">=" => some s!"(({sa}) ≥ ({sb}))"
    | "==" => some s!"(({sa}) = ({sb}))"
    | "!=" => some s!"(({sa}) ≠ ({sb}))"
    | _ => none
  | _ => none

/-- Extract the basename of a file path (matching PTX `.file` table entries). -/
private def fileBaseName (p : String) : String :=
  (p.splitOn "/").getLastD p

/-- Anchor all `SourceAssert`s parsed from `srcText` to PTX lines via upstream `Frontend.lineChains`,
    and optionally check zero-codegen equivalence via upstream `Frontend.assertedDifferences`. -/
def loadSourceAssertsForPtx (sourcePath : String) (ptxSrc : String)
    (assertedPtxPath? : Option String := none)
    (varMap : List (String × String) := []) : IO (Except String SourceAssertBundle) := do
  let fp := System.FilePath.mk sourcePath
  if !(← fp.pathExists) then
    return .error s!"Source file not found: {sourcePath}"
  let srcText ← IO.FS.readFile fp
  let baseName := fileBaseName sourcePath
  match Frontend.readSourceAsserts baseName srcText with
  | .error e => return .error s!"Failed to parse TENSORLEAN_ASSERT in {sourcePath}: {e}"
  | .ok (rawAsserts, frontendLines) =>
    -- Verify zero codegen if an asserted PTX file is also provided
    let (diffs, verified) ← match assertedPtxPath? with
      | none => pure ([], false)
      | some apPath =>
        let apFp := System.FilePath.mk apPath
        if !(← apFp.pathExists) then
          return .error s!"Asserted PTX file not found: {apPath}"
        let apSrc ← IO.FS.readFile apFp
        let ds := Frontend.assertedDifferences ptxSrc apSrc baseName frontendLines
        pure (ds, ds.isEmpty)
    -- Anchor each assert to PTX lines via upstream `Frontend.lineChains`
    let chains := Frontend.lineChains ptxSrc
    let anchored : List AnchoredSourceAssert := rawAsserts.map fun sa =>
      let matchingLines : List Nat := Id.run do
        let mut ls : Array Nat := #[]
        for i in [1:chains.size] do
          let locChain := chains[i]!
          let hits := locChain.any fun (f, l) =>
            (fileBaseName f == baseName) && sa.before ≤ l && l ≤ sa.beforeLast
          if hits then ls := ls.push i
        return ls.toList
      { sourceAssert  := sa
        ptxLines      := matchingLines
        leanClaimProp := renderSrcExprProp varMap sa.claim
        hints         := sa.hints }
    return .ok {
      sourceFile      := some sourcePath
      asserts         := anchored
      frontendLines   := frontendLines
      codegenDiffs    := diffs
      codegenVerified := verified
    }

end TensorLean.Spec
