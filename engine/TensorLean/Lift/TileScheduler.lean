import TensorLean.Spec.SpecLower
import TensorLean.Lift.TmaWgmmaLift

/-!
# Generic Persistent 2D Swizzled Tile-Scheduler Analyzer (`TensorLean.Lift.TileScheduler`)

Automatically extracts the multi-CTA grid & persistent tile-scheduler geometry from
`ResolvedSpecMeta` (`compileTimeMap` + `tmaLayouts`) and `TmaWgmmaLiftReport`, with
zero kernel-name hardcoding:
- `numSMs`: persistent SM grid stride (`kNumSMs` when persistent, else `1`)
- `blockM`, `blockN`: CTA output tile dimensions (`BLOCK_M`/`tile_m`, `BLOCK_N`/`tile_hdimv`/TMA box)
- `boxM`, `boxN`: individual TMA store box dimensions (`boxN ∣ blockN`, `subBoxes = blockN / boxN`)
- `swizzleGroup`: 2D rasterization swizzle group height (`8` for persistent swizzled GEMM, `1` for direct/row-major)

Provides the exact parameters needed by `Cert.StructuralEmit` to synthesize kernel-checked
multi-CTA persistent-grid `OneWriter` & `ElementsWritten` bijection proofs.
-/

namespace TensorLean.Lift

open TensorLean.Spec

/-- Automatically discovered multi-CTA persistent tile-scheduler & TMA output-box geometry. -/
structure TileSchedulerSpec where
  numSMs       : Nat
  blockM       : Nat
  blockN       : Nat
  boxM         : Nat
  boxN         : Nat
  subBoxes     : Nat
  swizzleGroup : Nat
  isPersistent : Bool
  deriving Repr, BEq

private def lookupPosCT (ct : List (String × Int)) (keys : List String) : Option Nat :=
  keys.findSome? fun k =>
    match ct.find? (·.1 == k) with
    | some (_, v) => if v > 0 then some v.toNat else none
    | none => none

/-- Generically infer `TileSchedulerSpec` from `specMeta` + `tmaWgmma`. -/
def analyzeTileScheduler (specMeta : ResolvedSpecMeta) (tmaWgmma : Option TmaWgmmaLiftReport) :
    Option TileSchedulerSpec := do
  let tw ← tmaWgmma
  if tw.tmaLoads.isEmpty && tw.tmaStores.isEmpty && tw.wgDescs.isEmpty then
    failure
  let ct := specMeta.compileTimeMap
  let outTma? := specMeta.tmaLayouts.find? (·.isOutput)
  let anyTma? := outTma? <|> specMeta.tmaLayouts.head?
  let numSMsRaw := (lookupPosCT ct ["kNumSMs", "NUM_SMS", "num_sms"]).getD 1
  let isPersistent := numSMsRaw > 1
  let outBox0? := outTma?.bind fun l => l.boxDims[0]?
  let outBox1? := outTma?.bind fun l => l.boxDims[1]?
  let anyBox0? := anyTma?.bind fun l => l.boxDims[0]?
  let anyBox1? := anyTma?.bind fun l => l.boxDims[1]?

  let blockM := max 1 <|
    (lookupPosCT ct ["BLOCK_M", "tile_m", "kBlockM"]).getD <|
      (outBox1? <|> anyBox1?).getD 128
  let blockN := max 1 <|
    (lookupPosCT ct ["BLOCK_N", "tile_hdimv", "tile_hdim", "kBlockN", "kHeadDimV", "kHeadDim"]).getD <|
      (if tw.inferredWgN > 0 then tw.inferredWgN else (outBox0? <|> anyBox0?).getD 128)

  let rawBoxN := max 1 ((outBox0? <|> anyBox0?).getD blockN)
  -- Ensure `boxN ∣ blockN` cleanly (if `rawBoxN` divides `blockN`, keep exact sub-box decomposition; else `blockN`)
  let boxN := if rawBoxN ≤ blockN && blockN % rawBoxN == 0 then rawBoxN else blockN
  let subBoxes := max 1 (blockN / boxN)
  let boxM := blockM

  -- Persistent GEMM kernels (`kNumSMs > 1` with `kSwizzle*Mode` or `BLOCK_M`/`BLOCK_N`) use 8-row L2 swizzle groups
  let hasSwzGroup := isPersistent &&
    ((lookupPosCT ct ["kSwizzleDMode", "kSwizzleCDMode", "kSwizzleAMode"]).isSome ||
     (lookupPosCT ct ["BLOCK_M"]).isSome)
  let swizzleGroup := if hasSwzGroup then 8 else 1

  some {
    numSMs := max 1 numSMsRaw
    blockM := blockM
    blockN := blockN
    boxM := boxM
    boxN := boxN
    subBoxes := subBoxes
    swizzleGroup := swizzleGroup
    isPersistent := isPersistent
  }

end TensorLean.Lift
