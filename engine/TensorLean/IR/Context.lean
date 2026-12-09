import Frontend.Kernel
import PtxSem.Semantics.Launch
import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.SymRegs

/-!
# TensorLean Analysis Context (`TensorLean.IR.Context`)

Holds kernel metadata, launch shape, thread-group descriptors, and path conditions shared across
symbolic execution, happens-before construction, loop invariant synthesis, and certificate emission.
-/

namespace TensorLean.IR

open PtxSem.Semantics PtxSem.Symbolic Frontend

/-- A uniform thread group: CTA threads sharing identical control-flow structure. -/
structure ThreadGroup where
  id      : Nat
  threads : List Nat
  guard   : SymTerm := .const 1
  deriving Repr

/-- Unordered cell exemption policy (Paper §5.4): benign concurrent accesses permitted by DRF. -/
inductive UnorderedCellKind where
  /-- All concurrent writes write the exact same value (e.g. warp-uniform smem write without lane 0 branch). -/
  | sameValue
  /-- Commutative atomic or TMA reduction (`atom`, `red`, `tma.reduce`, `bulkReduce`). -/
  | atomicReduction (op : AtomOp)
  /-- Atomic read-modify-write (`exch`, `cas`, etc.). -/
  | atomicRmw (op : AtomOp)
  deriving Repr, DecidableEq

/-- Region marked as an unordered cell in the kernel context. -/
structure UnorderedCell where
  space : Space
  base  : SymTerm
  bytes : Nat
  kind  : UnorderedCellKind
  deriving Repr

/-- Top-level kernel analysis configuration derived from `Frontend.Kernel`. -/
structure AnalysisCtx where
  kernel         : Kernel
  stmt           : Stmt
  blockShape     : Dim3
  clusterShape   : Dim3
  gridBounds     : Option Dim3 := none
  unorderedCells : List UnorderedCell := []

namespace AnalysisCtx

/-- Total number of threads tracked in a single CTA/cluster analysis scope. -/
def totalThreads (ctx : AnalysisCtx) : Nat :=
  ctx.blockShape.size * ctx.clusterShape.size

/-- Default concrete `Launch Unit` skeleton used to initialize `SymRegs.atLaunch`. -/
def defaultLaunch (ctx : AnalysisCtx) : Launch Unit :=
  { ctaid := ⟨0, 0, 0⟩
    nctaid := ctx.gridBounds.getD ⟨1, 1, 1⟩
    ntid := ctx.blockShape
    cluster := ctx.clusterShape
    param := Mem.empty
    tmaps := fun _ => none
    sharedWindowHigh := 0 }

/-- Build an `AnalysisCtx` from a parsed `Frontend.Kernel`. -/
def ofKernel (k : Kernel) (fallbackBlock : Dim3 := ⟨32, 1, 1⟩) : Except String AnalysisCtx := do
  let stmt ← k.translatedE
  let blockShape : Dim3 := match k.shape with
    | some (x, y, z) => ⟨x, y, z⟩
    | none => match k.ntid with
      | some n => ⟨n, 1, 1⟩
      | none => fallbackBlock
  let clusterShape := k.clusterDims
  pure {
    kernel := k
    stmt := stmt
    blockShape := blockShape
    clusterShape := clusterShape
  }

end AnalysisCtx

end TensorLean.IR
