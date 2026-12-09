import Spec.Lowering.MemSpec
import Reconstruct.Summary
import TensorLean.IR.Events

/-!
# Event-to-Tensor Space Lifting & Address Inversion (`TensorLean.Lift.AddrInverse`)

Bridges flat 1D PTX byte addresses to logical multi-dimensional tensor coordinates using
`Spec.Lowering.MemSpec` (`spec_layout`, Paper §3.1, §5.1, Figure 7):
- Inverts affine / strided / swizzled byte address formulas `base + ∑ idx_k * stride_k` into
  logical tensor indices `(idx_0, …, idx_{r-1})`.
- Builds `ViewElem` records (`Reconstruct.Summary.ViewElem`) linking each PTX memory read/write
  event to its corresponding tensor element in `spec_layout`.
-/

namespace TensorLean.Lift

open PtxSem.Semantics PtxSem.Symbolic Spec.Lowering TensorLean.IR

/-- A lifted tensor-space coordinate mapping for a 1D physical memory access. -/
structure LiftedAccess where
  eventId    : Nat
  tensorName : String
  indices    : List SymTerm
  elemWidth  : Width
  isWrite    : Bool
  guard      : SymTerm
  deriving Repr

/-- Layout descriptor for affine address inversion: `addr = base + elemBytes * ∑ i, idx_i * stride_i`. -/
structure AffineLayout where
  tensorName : String
  baseAddr   : SymTerm
  elemWidth  : Width
  strides    : List Nat
  extents    : List SymTerm
  deriving Repr

/-- Attempt to invert a linear byte offset `offset = addr - base` against row-major `strides`
into logical tensor indices `[idx_0, …, idx_{r-1}]`. -/
def invertAffineOffset (offset : SymTerm) (elemBytes : Nat) (strides : List Nat) : Option (List SymTerm) :=
  if elemBytes == 0 then none
  else
    let elemIdx :=
      if elemBytes == 1 then offset
      else SymTerm.mk2 (.zbin .ediv .int) offset (.const elemBytes)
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

/-- Lift a single `.global` `SymEvent` against a candidate list of `AffineLayout`s. -/
def liftGlobalEvent (layouts : List AffineLayout) (ev : SymEvent) : Option LiftedAccess :=
  let (isWrite, addr) := match ev.kind with
    | .memWrite .global a _ _ _ _ => (true, some a)
    | .memRead .global a _ _ _ => (false, some a)
    | _ => (false, none)
  match addr with
  | none => none
  | some a =>
    layouts.findSome? fun lay =>
      let diff := SymTerm.mk2 (.zbin .sub .int) a lay.baseAddr
      match invertAffineOffset diff lay.elemWidth.bytes lay.strides with
      | some idxs =>
        some { eventId := ev.id
               tensorName := lay.tensorName
               indices := idxs
               elemWidth := lay.elemWidth
               isWrite := isWrite
               guard := ev.guard }
      | none => none

end TensorLean.Lift
