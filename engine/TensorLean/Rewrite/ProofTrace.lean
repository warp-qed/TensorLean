import Reconstruct.TermEquiv
import TensorLean.Rewrite.EGraph

/-!
# Proof Trace Extraction (`TensorLean.Rewrite.ProofTrace`)

Extracts step-by-step equational rewrite traces from `EGraph.merges` and formats them for
kernel-checked replay in `ProofCore` (`Reconstruct.Replay` / `Reconstruct.TermEquiv`).
-/

namespace TensorLean.Rewrite

/-- A serialized rewrite proof certificate extracted from equality saturation. -/
structure RewriteCertificate where
  goalName : String
  proved   : Bool
  steps    : List MergeReason
  deriving Repr

/-- Build a `RewriteCertificate` from an e-graph equivalence check. -/
def extractCertificate (goalName : String) (proved : Bool) (g : EGraph) : RewriteCertificate :=
  { goalName := goalName
    proved := proved
    steps := g.merges }

end TensorLean.Rewrite
