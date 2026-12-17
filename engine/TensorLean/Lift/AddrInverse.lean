import Spec.Lowering.MemSpec
import Reconstruct.Summary
import TensorLean.IR.Events
import TensorLean.Math.Quasi
import TensorLean.Math.BitPoly

/-!
# Event-to-Tensor Space Lifting & Address Inversion (`TensorLean.Lift.AddrInverse`)

Bridges flat 1D PTX byte addresses to logical multi-dimensional tensor coordinates using
`Spec.Lowering.MemSpec` (`spec_layout`, Paper §3.1, §5.1, Figure 7) backed by
`TensorLean.Math.Quasi` and `TensorLean.Math.BitPoly`:
- Verifies base-pointer ownership before lifting (never blindly matches the first layout!).
- Strips valid CuTe XOR swizzles (`BitPoly.stripSwizzle`) before coordinate inversion.
- Inverts BOTH constant `Nat` strides and symbolic runtime parameter strides
  (`QuasiExpr.invertSymbolicStrides`) into logical tensor indices `(idx_0, …, idx_{r-1})`.
-/

namespace TensorLean.Lift

open PtxSem.Semantics PtxSem.Symbolic Spec.Lowering TensorLean.IR TensorLean.Math

/-- A lifted tensor-space coordinate mapping for a 1D physical memory access. -/
structure LiftedAccess where
  eventId    : Nat
  tensorName : String
  indices    : List SymTerm
  elemWidth  : Width
  isWrite    : Bool
  guard      : SymTerm
  deriving Repr

/-- Layout descriptor for affine / symbolic-stride address inversion:
    `addr = base + elemBytes * ∑ i, idx_i * stride_i`. -/
structure AffineLayout where
  tensorName : String
  baseAddr   : SymTerm
  elemWidth  : Width
  strides    : List Nat
  extents    : List SymTerm
  /-- Optional symbolic runtime strides (e.g., `Var.param off .w64`); falls back to `strides` if empty. -/
  symStrides : List SymTerm := []
  deriving Repr

/-- Attempt to invert a linear byte offset `offset = addr - base` against constant `Nat` strides
    into logical tensor indices `[idx_0, …, idx_{r-1}]`. -/
def invertAffineOffset (offset : SymTerm) (elemBytes : Nat) (strides : List Nat) : Option (List SymTerm) :=
  if elemBytes == 0 then none
  else
    let qOff := QuasiExpr.ofSymTerm offset
    let qElem :=
      if elemBytes == 1 then qOff
      else
        match qOff.divExact? (Int.ofNat elemBytes) with
        | some exact => exact
        | none => QuasiExpr.ofAtom (.ediv qOff.toSymTerm (Int.ofNat elemBytes))
    let elemIdx := qElem.toSymTerm
    let rec go (rem : SymTerm) : List Nat → List SymTerm
      | [] => []
      | [s] =>
        if s == 0 then [.const 0]
        else if s == 1 then [rem]
        else [SymTerm.mk2 (.zbin .ediv .int) rem (.const s)]
      | s :: rest =>
        if s == 0 then
          .const 0 :: go rem rest
        else
          let q := if s == 1 then rem else SymTerm.mk2 (.zbin .ediv .int) rem (.const s)
          let r := if s == 1 then .const 0 else SymTerm.mk2 (.zbin .emod .int) rem (.const s)
          q :: go r rest
    some (go elemIdx strides)

/-- Lift a single `.global` `SymEvent` against a candidate list of `AffineLayout`s, verifying
    base-pointer ownership via `QuasiExpr.invertSymbolicStrides` and stripping valid swizzles. -/
def liftGlobalEvent (layouts : List AffineLayout) (ev : SymEvent) : Option LiftedAccess :=
  let (isWrite, addr) := match ev.kind with
    | .memWrite .global a _ _ _ _ => (true, some a)
    | .memRead .global a _ _ _ => (false, some a)
    | _ => (false, none)
  match addr with
  | none => none
  | some a =>
    let cleanAddr := stripSwizzle a
    layouts.findSome? fun lay =>
      let effStrides : List SymTerm :=
        if !lay.symStrides.isEmpty then lay.symStrides
        else lay.strides.map fun s => .const (Int.ofNat s)
      match QuasiExpr.invertSymbolicStrides cleanAddr lay.baseAddr lay.elemWidth.bytes effStrides with
      | some idxs =>
        some { eventId := ev.id
               tensorName := lay.tensorName
               indices := idxs
               elemWidth := lay.elemWidth
               isWrite := isWrite
               guard := ev.guard }
      | none => none

end TensorLean.Lift
