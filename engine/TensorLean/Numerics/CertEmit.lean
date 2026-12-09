import Reconstruct.Numerics.Core
import TensorLean.Numerics.ErrorBound

/-!
# Numerics Certificate Synthesizer (`TensorLean.Numerics.CertEmit`)

Packages propagated dyadic error estimates (`PropResult`) into a balanced `CheckTree`
(`Reconstruct.Numerics.CheckTree`) for O(log N) kernel-reducible `by decide` verification
in exported `Tolerance.lean` / `Internal/Numerics/WriteFits.lean` modules.
-/

namespace TensorLean.Numerics

open PtxSem.Symbolic.Reconstruct.Numerics

/-- Build a balanced `CheckTree` from a list of boolean kernel checks (kernel-reducible for `by decide`). -/
def buildCheckTreeAux : Nat → List Bool → CheckTree
  | 0, xs => xs.foldl (fun acc b => .node acc (.leaf b)) (.leaf true)
  | _, [] => .leaf true
  | _, [b] => .leaf b
  | fuel + 1, xs =>
    let mid := xs.length / 2
    .node (buildCheckTreeAux fuel (xs.take mid)) (buildCheckTreeAux fuel (xs.drop mid))

def buildCheckTree (checks : List Bool) : CheckTree :=
  buildCheckTreeAux (checks.length + 1) checks

/-- Rendered Lean 4 snippet defining a kernel-verified `CheckTree` theorem for `WriteFits.lean`. -/
structure NumericsCert where
  writeName : String
  est       : DyEst
  tree      : CheckTree
  allPassed : Bool
  deriving Repr

/-- Synthesize a `NumericsCert` from a propagated `PropResult` and target `Tolerance`. -/
def synthesizeNumericsCert (writeName : String) (res : PropResult) (tol : Option Spec.Tolerance) :
    NumericsCert :=
  let checks := res.checks ++ [res.est.fitsTol tol]
  let tree := buildCheckTree checks
  { writeName := writeName
    est := res.est
    tree := tree
    allPassed := tree.allTrue }

end TensorLean.Numerics
