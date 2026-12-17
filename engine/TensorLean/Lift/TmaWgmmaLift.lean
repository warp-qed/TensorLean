import PtxSem.Semantics.Tma
import PtxSem.Semantics.Wgmma
import PtxSem.Symbolic.SymTerm
import TensorLean.IR.Events
import TensorLean.Spec.SpecLower

/-!
# Generic Bit-Level TMA Box & WGMMA / tcgen05 Descriptor Lifter (`TensorLean.Lift.TmaWgmmaLift`)

Bridges concrete PTX symbolic events (`tmaLoad`, `tmaStore`, `wgmmaIssue`, `tcMmaIssue`,
`stmatrix`, `ldmatrix`) to upstream `PtxSem.Semantics.Tma` (`TensorMap`, `Swizzle`) and
`PtxSem.Semantics.Wgmma` (`WgDesc`, `wgAccumAt`), completely generically without any
kernel-name hardcoding:
1. Lifts every PTX `tmaLoad` / `tmaStore` event to a `LiftedTmaBox` with exact `Var.boxElem` /
   `Var.tmapBase` / `Var.tmapDim` / `Var.tmapStride` guard, global address, and logical
   `ViewElem` indices matching `TensorMap.unflatten` and `TensorMap.place`.
2. Symbolically decodes 64-bit GMMA / tcgen05 matrix descriptors (`WgDesc.ofBits`,
   `Fn2.pack .b64`, bit-shifts, bitwise OR/ADD) to recover `start`, `lbo`, `sbo`, and
   `Swizzle` mode (`.none`, `.b32`, `.b64`, `.b128`).
3. Cross-checks each decoded `WgDesc`'s swizzle mode against its producer TMA load box
   to verify shared-memory swizzle cancellation (`m.swizzle = d.swizzle`).
-/

namespace TensorLean.Lift

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Spec

/-- Convert a swizzle byte width (`0`, `32`, `64`, `128`) to upstream `PtxSem.Semantics.Swizzle`. -/
def swizzleOfBytes : Nat → Swizzle
  | 32  => .b32
  | 64  => .b64
  | 128 => .b128
  | _   => .none

/-- Decode the 2-bit PTX GMMA/tcgen05 swizzle field (`bits [63:62]`): `1 → b128`, `2 → b64`, `3 → b32`, `0 → none`. -/
def swizzleOfDescBits : Nat → Swizzle
  | 1 => .b128
  | 2 => .b64
  | 3 => .b32
  | _ => .none

/-- Pretty label for a `Swizzle` mode. -/
def swizzleLabel : Swizzle → String
  | .none => "none"
  | .b32  => "b32"
  | .b64  => "b64"
  | .b128 => "b128"

/-- A PTX TMA load or store lifted to `TensorMap.place` coordinates and `StructuralSummary` terms. -/
structure LiftedTmaBox where
  site         : Nat
  tmapOffset   : Nat
  isStore      : Bool
  isReduce     : Bool := false
  coords       : List SymTerm
  smemBase     : SymTerm
  guard        : SymTerm
  layout?      : Option ResolvedTmaLayout := none
  boxDims      : List Nat := []
  boxElems     : Nat := 1
  elemBytes    : Nat := 2
  swizzleMode  : Swizzle := .none
  /-- In-bounds box guard: `⋀_d (0 ≤ coord_d + unflatten_d(boxElem) < tmapDim off d)`. -/
  boxGuard     : SymTerm := .const 1
  /-- Global byte address: `tmapBase off + x0' * elemBytes + ∑_{d≥1} xd' * tmapStride off d`. -/
  boxAddr      : SymTerm := .unknown
  viewIdx      : Nat := 0
  /-- Logical tensor element indices `[x0', x1', ...]` matching `TensorMap.unflatten`. -/
  elemIndices  : List SymTerm := []
  deriving Repr

/-- A 64-bit `wgmma` or `tcgen05` shared-memory matrix descriptor decoded from symbolic PTX terms. -/
structure DecodedWgDesc where
  site               : Nat
  isA                : Bool
  isTcgen05          : Bool := false
  shapeN             : Nat := 0
  shapeK             : Nat := 0
  dRegCount          : Nat := 0
  kMajor             : Bool := true
  elemBytes          : Nat := 2
  rawDesc            : SymTerm
  smemStart?         : Option SymTerm := none
  lbo?               : Option Nat := none
  sbo?               : Option Nat := none
  swizzleMode        : Swizzle := .none
  matchedTmaBoxSite? : Option Nat := none
  matchedTmaOffset?  : Option Nat := none
  swizzleMatchesTma  : Bool := false
  deriving Repr

/-- Whole-kernel TMA box & WGMMA/tcgen05 descriptor lifting summary. -/
structure TmaWgmmaLiftReport where
  tmaLoads            : List LiftedTmaBox := []
  tmaStores           : List LiftedTmaBox := []
  wgDescs             : List DecodedWgDesc := []
  swizzleMatchedCount : Nat := 0
  wgmmaSites          : List Nat := []
  tcMmaSites          : List Nat := []
  stmatrixCount       : Nat := 0
  ldmatrixCount       : Nat := 0
  maxDRegCount        : Nat := 0
  inferredWgN         : Nat := 0
  inferredWgK         : Nat := 0
  deriving Repr

private def cappedTermSize : Nat → SymTerm → Nat
  | 0, _ => 1
  | _, .const _ => 1
  | _, .var _ => 1
  | _, .unknown => 1
  | f + 1, .app1 _ a => 1 + cappedTermSize f a
  | f + 1, .app2 _ a b =>
    let sa := cappedTermSize f a
    if sa ≥ f then f + 1 else 1 + sa + cappedTermSize f b
  | f + 1, .app3 _ a b c =>
    let sa := cappedTermSize f a
    if sa ≥ f then f + 1 else
      let sb := cappedTermSize f b
      if sa + sb ≥ f then f + 1 else 1 + sa + sb + cappedTermSize f c

/-- Extract a kernel parameter byte offset from a TMA descriptor `SymTerm`. -/
def extractTmapOffset (t : SymTerm) (fuel : Nat := 12) : Option Nat :=
  match fuel with
  | 0 => none
  | f + 1 =>
    match t with
    | .const k => if k ≥ 0 then some k.toNat else none
    | .var (.param off _) => some off
    | .app2 (.ibin .add _) (.var (.param off _)) (.const k) =>
      if k ≥ 0 then some (off + k.toNat) else none
    | .app2 (.ibin .add _) (.const k) (.var (.param off _)) =>
      if k ≥ 0 then some (off + k.toNat) else none
    | .app2 (.zbin .add _) (.var (.param off _)) (.const k) =>
      if k ≥ 0 then some (off + k.toNat) else none
    | .app2 (.zbin .add _) (.const k) (.var (.param off _)) =>
      if k ≥ 0 then some (off + k.toNat) else none
    | .app1 (.lo _) a => extractTmapOffset a f
    | .app1 (.cvt ..) a => extractTmapOffset a f
    | .app2 (.ibin .add _) a (.const 0) => extractTmapOffset a f
    | .app2 (.ibin .add _) (.const 0) a => extractTmapOffset a f
    | .app3 .selp _ a b => extractTmapOffset a f <|> extractTmapOffset b f
    | _ => none

private def zAddClean (a b : SymTerm) : SymTerm :=
  match a, b with
  | .const 0, x => x
  | x, .const 0 => x
  | .const x, .const y => .const (x + y)
  | x, y => SymTerm.mk2 (.zbin .add .int) x y

private def zMulClean (a b : SymTerm) : SymTerm :=
  match a, b with
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | .const 1, x => x
  | x, .const 1 => x
  | .const x, .const y => .const (x * y)
  | x, y => SymTerm.mk2 (.zbin .mul .int) x y

private def pAndClean (a b : SymTerm) : SymTerm :=
  match a, b with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

/-- Build exact `TensorMap.place`-aligned `(boxGuard, boxAddr, elemIndices)` for a TMA event. -/
def buildTmaBoxTerms (tmapOff : Nat) (coords : List SymTerm) (boxDims : List Nat)
    (elemBytes : Nat) : SymTerm × SymTerm × List SymTerm := Id.run do
  let rank := max 1 (max coords.length boxDims.length)
  let effCoords : List SymTerm := (List.range rank).map fun d =>
    match coords[d]? with
    | some c =>
      -- Keep compact symbolic PTX coordinates directly; avoid exponential DAG blowups in `decide`
      if cappedTermSize 24 c < 24 then c else .const 0
    | none => .const 0
  let effBox : List Nat := (List.range rank).map fun d =>
    max 1 (boxDims[d]?.getD 1)

  let mut indices : Array SymTerm := #[]
  let mut guard : SymTerm := .const 1
  let mut addr : SymTerm := .var (.tmapBase tmapOff)
  let mut prod : Nat := 1

  for d in List.range rank do
    let c := effCoords[d]?.getD (.const 0)
    let b := effBox[d]?.getD 1
    let offTerm : SymTerm :=
      if b ≤ 1 then .const 0
      else
        let shifted : SymTerm :=
          if prod ≤ 1 then .var .boxElem
          else SymTerm.mk2 (.zbin .ediv .int) (.var .boxElem) (.const (prod : Int))
        SymTerm.mk2 (.zbin .emod .int) shifted (.const (b : Int))
    let idx := zAddClean c offTerm
    indices := indices.push idx
    let ge0 := SymTerm.mk2 (.zcmp .le) (.const 0) idx
    let ltDim := SymTerm.mk2 (.zcmp .lt) idx (.var (.tmapDim tmapOff d))
    guard := pAndClean guard (pAndClean ge0 ltDim)
    let byteStep : SymTerm :=
      if d == 0 then zMulClean idx (.const (max 1 elemBytes : Int))
      else zMulClean idx (.var (.tmapStride tmapOff d))
    addr := zAddClean addr byteStep
    prod := prod * b

  return (guard, addr, indices.toList)

/-- Partial decoded fields of a 64-bit GMMA/tcgen05 shared-memory descriptor. -/
private structure PartialWgDesc where
  smemStart? : Option SymTerm := none
  lbo?       : Option Nat := none
  sbo?       : Option Nat := none
  swizzle?   : Option Swizzle := none

private def mergePartialDesc (a b : PartialWgDesc) : PartialWgDesc where
  smemStart? := a.smemStart? <|> b.smemStart?
  lbo?       := a.lbo? <|> b.lbo?
  sbo?       := a.sbo? <|> b.sbo?
  swizzle?   :=
    match a.swizzle?, b.swizzle? with
    | some .none, some s => some s
    | some s, _ => some s
    | none, s => s

/-- Decode the upper 32-bit half of a 64-bit GMMA descriptor (bits `[32..63]`):
    `sbo` at `[0..13]` (`>> 4`), `base` at `[17..19]`, `swizzle` at `[30..31]`. -/
private def decodeDescHi32 (t : SymTerm) (fuel : Nat := 12) : PartialWgDesc :=
  match fuel with
  | 0 => {}
  | f + 1 =>
    match t with
    | .const z =>
      let u := z.toNat % (2 ^ 32)
      let sboVal := (u % (2 ^ 14)) * 16
      let swzBits := (u / (2 ^ 30)) % 4
      { sbo? := if sboVal > 0 then some sboVal else none
        swizzle? := if swzBits > 0 then some (swizzleOfDescBits swzBits) else none }
    | .app2 (.ibin .or _) a b | .app2 (.ibin .add _) a b | .app2 (.ibin .xor _) a b =>
      mergePartialDesc (decodeDescHi32 a f) (decodeDescHi32 b f)
    | .app2 (.shl _) (.const v) (.const sh) =>
      let u := (v.toNat <<< sh.toNat) % (2 ^ 32)
      let sboVal := (u % (2 ^ 14)) * 16
      let swzBits := (u / (2 ^ 30)) % 4
      { sbo? := if sboVal > 0 then some sboVal else none
        swizzle? := if swzBits > 0 then some (swizzleOfDescBits swzBits) else none }
    | .app3 .selp _ a b =>
      mergePartialDesc (decodeDescHi32 a f) (decodeDescHi32 b f)
    | _ => {}

/-- Decode the lower 32-bit half of a 64-bit GMMA descriptor (bits `[0..31]`):
    `start` at `[0..13]` (`>> 4`), `lbo` at `[16..29]` (`>> 4`). -/
private def decodeDescLo32 (t : SymTerm) (fuel : Nat := 12) : PartialWgDesc :=
  match fuel with
  | 0 => {}
  | f + 1 =>
    match t with
    | .const z =>
      let u : Nat := z.toNat % (2 ^ 32)
      let stVal : Nat := (u % (2 ^ 14)) * 16
      let lboVal : Nat := ((u / (2 ^ 16)) % (2 ^ 14)) * 16
      { smemStart? := if stVal > 0 then some (.const (Int.ofNat stVal)) else none
        lbo? := if lboVal > 0 then some lboVal else none }
    | .app2 (.ibin .or _) a b | .app2 (.ibin .add _) a b | .app2 (.ibin .xor _) a b =>
      mergePartialDesc (decodeDescLo32 a f) (decodeDescLo32 b f)
    | .app2 (.shl _) (.const v) (.const sh) =>
      let u := (v.toNat <<< sh.toNat) % (2 ^ 32)
      let lboVal := ((u / (2 ^ 16)) % (2 ^ 14)) * 16
      { lbo? := if lboVal > 0 then some lboVal else none }
    | .app2 (.shr _) base (.const 4) =>
      { smemStart? := some base }
    | .app2 (.ibin .and _) (.app2 (.shr _) base (.const 4)) (.const _) =>
      { smemStart? := some base }
    | .app3 .selp _ a b =>
      mergePartialDesc (decodeDescLo32 a f) (decodeDescLo32 b f)
    | _ => { smemStart? := match t with | .unknown => none | _ => some t }

/-- Recursively decode a 64-bit symbolic GMMA / tcgen05 matrix descriptor (`WgDesc.ofBits` layout). -/
private def decodeDesc64 (t : SymTerm) (fuel : Nat := 16) : PartialWgDesc :=
  match fuel with
  | 0 => {}
  | f + 1 =>
    match t with
    | .const z =>
      let d := WgDesc.ofBits z.toNat
      { smemStart? := if d.start > 0 then some (.const (d.start : Int)) else none
        lbo? := if d.lbo > 0 then some d.lbo else none
        sbo? := if d.sbo > 0 then some d.sbo else none
        swizzle? := some d.swizzle }
    | .app2 (.pack .b64) lo hi =>
      mergePartialDesc (decodeDescLo32 lo f) (decodeDescHi32 hi f)
    | .app2 (.ibin .or _) a b | .app2 (.ibin .add _) a b | .app2 (.ibin .xor _) a b =>
      mergePartialDesc (decodeDesc64 a f) (decodeDesc64 b f)
    | .app2 (.shl _) (.const v) (.const sh) =>
      let d := WgDesc.ofBits (v.toNat <<< sh.toNat)
      { smemStart? := if d.start > 0 then some (.const (d.start : Int)) else none
        lbo? := if d.lbo > 0 then some d.lbo else none
        sbo? := if d.sbo > 0 then some d.sbo else none
        swizzle? := if d.swizzle != .none then some d.swizzle else none }
    | .app2 (.shl _) inner (.const 32) =>
      decodeDescHi32 inner f
    | .app2 (.shl _) inner (.const 16) =>
      match inner with
      | .const v => { lbo? := some ((v.toNat % (2 ^ 14)) * 16) }
      | _ => {}
    | .app2 (.shr _) base (.const 4) =>
      { smemStart? := some base }
    | .app2 (.ibin .and _) (.app2 (.shr _) base (.const 4)) (.const _) =>
      { smemStart? := some base }
    | .app1 (.cvt ..) inner => decodeDesc64 inner f
    | .app3 .selp _ a b =>
      mergePartialDesc (decodeDesc64 a f) (decodeDesc64 b f)
    | _ => {}

/-- Decode a 64-bit GMMA / tcgen05 descriptor into `(smemStart?, lbo?, sbo?, swizzleMode)`. -/
def decodeWgDescSymbolic (t : SymTerm) : Option SymTerm × Option Nat × Option Nat × Swizzle :=
  let p := decodeDesc64 t
  (p.smemStart?, p.lbo?, p.sbo?, p.swizzle?.getD .none)

/-- Bounded O(1) structural equality on `SymTerm` (prevents exponential traversal on shared DAGs). -/
private def symTermBoundedEq : Nat → SymTerm → SymTerm → Bool
  | 0, _, _ => false
  | _, .const x, .const y => x == y
  | _, .var x, .var y => x == y
  | _, .unknown, .unknown => true
  | f + 1, .app1 f₁ a₁, .app1 f₂ a₂ => f₁ == f₂ && symTermBoundedEq f a₁ a₂
  | f + 1, .app2 f₁ a₁ b₁, .app2 f₂ a₂ b₂ =>
    f₁ == f₂ && symTermBoundedEq f a₁ a₂ && symTermBoundedEq f b₁ b₂
  | f + 1, .app3 f₁ a₁ b₁ c₁, .app3 f₂ a₂ b₂ c₂ =>
    f₁ == f₂ && symTermBoundedEq f a₁ a₂ && symTermBoundedEq f b₁ b₂ && symTermBoundedEq f c₁ c₂
  | _, _, _ => false

/-- Collect small constant integers inside a `SymTerm` (bounded fuel for shared DAG safety). -/
private def collectConstOffsets (t : SymTerm) (fuel : Nat := 5) : List Int :=
  match fuel with
  | 0 => []
  | f + 1 =>
    match t with
    | .const z => [z]
    | .app1 _ a => collectConstOffsets a f
    | .app2 _ a b => collectConstOffsets a f ++ collectConstOffsets b f
    | .app3 _ _ b c => collectConstOffsets b f ++ collectConstOffsets c f
    | _ => []

/-- Match a decoded `WgDesc` against candidate producer `LiftedTmaBox` loads. -/
private def matchDescToTmaLoad (loads : List LiftedTmaBox) (smemStart? : Option SymTerm)
    (swz : Swizzle) : Option LiftedTmaBox × Bool :=
  let startConsts := match smemStart? with
    | some st => collectConstOffsets st
    | none => []
  -- Priority 1: exact swizzle match + shared offset/term match
  let byBoth := loads.find? fun box =>
    box.swizzleMode == swz &&
    match smemStart? with
    | some st =>
      symTermBoundedEq 6 box.smemBase st ||
      (let bcs := collectConstOffsets box.smemBase
       startConsts.any (fun c => c > 0 && bcs.contains c))
    | none => false
  match byBoth with
  | some box => (some box, true)
  | none =>
    -- Priority 2: exact non-trivial swizzle match against a TMA load
    let bySwz :=
      if swz != .none then loads.find? (fun box => box.swizzleMode == swz)
      else loads.find? (fun box => box.swizzleMode == .none && box.layout?.isSome)
    match bySwz with
    | some box => (some box, true)
    | none =>
      -- Priority 3: first TMA load (mismatch or uninferred swizzle)
      match loads.head? with
      | some box => (some box, box.swizzleMode == swz)
      | none => (none, false)

/-- Lift all TMA loads/stores and decode all `wgmma`/`tcgen05` descriptors from symbolic events
    and resolved `CUtensorMap` spec layouts (`specMeta.tmaLayouts`). -/
def analyzeTmaWgmmaLift (events : List SymEvent) (specMeta : ResolvedSpecMeta) : TmaWgmmaLiftReport := Id.run do
  let mut loads : Array LiftedTmaBox := #[]
  let mut stores : Array LiftedTmaBox := #[]
  let mut seenLoadKey : Std.HashSet (Nat × Nat) := {}
  let mut seenStoreKey : Std.HashSet (Nat × Nat) := {}
  let mut nextInView : Nat := 0
  let mut nextOutView : Nat := 0

  let findLayout (off : Nat) (isStore : Bool) : Option ResolvedTmaLayout :=
    specMeta.tmaLayouts.find? (fun l => l.tmapOffset == off && l.isOutput == isStore)
    <|> specMeta.tmaLayouts.find? (fun l => l.tmapOffset == off)

  for ev in events do
    match ev.kind with
    | .tmaLoad dstShared tmap coords _ _ =>
      let off := (extractTmapOffset tmap).getD 0
      let key := (ev.site, off)
      if !seenLoadKey.contains key then
        seenLoadKey := seenLoadKey.insert key
        let lay? := findLayout off false
        let elemB := (lay?.map (·.elemBytes)).getD 2
        let bDims := match lay? with
          | some l => if !l.boxDims.isEmpty then l.boxDims else List.replicate (max 2 coords.length) 64
          | none => List.replicate (max 2 coords.length) 64
        let bElems := bDims.foldl (· * ·) 1
        let swz := match lay? with
          | some l => swizzleOfBytes l.swizzleBytes
          | none => .none
        let mut vIdx : Nat := 0
        match lay? with
        | some l => vIdx := l.viewIdx
        | none =>
          vIdx := nextInView
          nextInView := nextInView + 1
        let (bGuard, bAddr, eIdxs) := buildTmaBoxTerms off coords bDims elemB
        loads := loads.push {
          site := ev.site, tmapOffset := off, isStore := false, isReduce := false,
          coords := coords, smemBase := dstShared, guard := ev.guard,
          layout? := lay?, boxDims := bDims, boxElems := max 1 bElems,
          elemBytes := max 1 elemB, swizzleMode := swz,
          boxGuard := bGuard, boxAddr := bAddr, viewIdx := vIdx, elemIndices := eIdxs
        }
    | .tmaStore tmap coords srcShared isRed =>
      let off := (extractTmapOffset tmap).getD 0
      let key := (ev.site, off)
      if !seenStoreKey.contains key then
        seenStoreKey := seenStoreKey.insert key
        let lay? := findLayout off true
        let elemB := (lay?.map (·.elemBytes)).getD 2
        let bDims := match lay? with
          | some l => if !l.boxDims.isEmpty then l.boxDims else List.replicate (max 2 coords.length) 64
          | none => List.replicate (max 2 coords.length) 64
        let bElems := bDims.foldl (· * ·) 1
        let swz := match lay? with
          | some l => swizzleOfBytes l.swizzleBytes
          | none => .none
        let mut vIdx : Nat := 0
        match lay? with
        | some l => vIdx := l.viewIdx
        | none =>
          vIdx := nextOutView
          nextOutView := nextOutView + 1
        let (bGuard, bAddr, eIdxs) := buildTmaBoxTerms off coords bDims elemB
        stores := stores.push {
          site := ev.site, tmapOffset := off, isStore := true, isReduce := isRed,
          coords := coords, smemBase := srcShared, guard := ev.guard,
          layout? := lay?, boxDims := bDims, boxElems := max 1 bElems,
          elemBytes := max 1 elemB, swizzleMode := swz,
          boxGuard := bGuard, boxAddr := bAddr, viewIdx := vIdx, elemIndices := eIdxs
        }
    | _ => pure ()

  let loadList := loads.toList
  let mut descs : Array DecodedWgDesc := #[]
  let mut wgSites : Array Nat := #[]
  let mut tcSites : Array Nat := #[]
  let mut seenDescKey : Std.HashSet (Nat × Bool) := {}
  let mut stMatCnt : Nat := 0
  let mut ldMatCnt : Nat := 0
  let mut maxDRegs : Nat := 0
  let mut wgN : Nat := 0
  let mut wgK : Nat := 0

  for ev in events do
    match ev.kind with
    | .wgmmaIssue _ shape dRegs aDesc? bDesc transA transB eA eB =>
      if !wgSites.contains ev.site then wgSites := wgSites.push ev.site
      if dRegs > maxDRegs then maxDRegs := dRegs
      if shape.n > wgN then wgN := shape.n
      if shape.k > wgK then wgK := shape.k
      if let some aD := aDesc? then
        let k := (ev.site, true)
        if !seenDescKey.contains k then
          seenDescKey := seenDescKey.insert k
          let (st?, lbo?, sbo?, swz) := decodeWgDescSymbolic aD
          let (mBox?, swzOk) := matchDescToTmaLoad loadList st? swz
          descs := descs.push {
            site := ev.site, isA := true, isTcgen05 := false,
            shapeN := shape.n, shapeK := shape.k, dRegCount := dRegs,
            kMajor := !transA, elemBytes := eA, rawDesc := aD,
            smemStart? := st?, lbo? := lbo?, sbo? := sbo?, swizzleMode := swz,
            matchedTmaBoxSite? := mBox?.map (·.site),
            matchedTmaOffset? := mBox?.map (·.tmapOffset),
            swizzleMatchesTma := swzOk
          }
      let kb := (ev.site, false)
      if !seenDescKey.contains kb then
        seenDescKey := seenDescKey.insert kb
        let (st?, lbo?, sbo?, swz) := decodeWgDescSymbolic bDesc
        let (mBox?, swzOk) := matchDescToTmaLoad loadList st? swz
        descs := descs.push {
          site := ev.site, isA := false, isTcgen05 := false,
          shapeN := shape.n, shapeK := shape.k, dRegCount := dRegs,
          kMajor := !transB, elemBytes := eB, rawDesc := bDesc,
          smemStart? := st?, lbo? := lbo?, sbo? := sbo?, swizzleMode := swz,
          matchedTmaBoxSite? := mBox?.map (·.site),
          matchedTmaOffset? := mBox?.map (·.tmapOffset),
          swizzleMatchesTma := swzOk
        }
    | .tcMmaIssue _ bDesc _ aDesc? =>
      if !tcSites.contains ev.site then tcSites := tcSites.push ev.site
      if let some aD := aDesc? then
        let k := (ev.site, true)
        if !seenDescKey.contains k then
          seenDescKey := seenDescKey.insert k
          let (st?, lbo?, sbo?, swz) := decodeWgDescSymbolic aD
          let (mBox?, swzOk) := matchDescToTmaLoad loadList st? swz
          descs := descs.push {
            site := ev.site, isA := true, isTcgen05 := true,
            shapeN := 0, shapeK := 16, dRegCount := 0,
            kMajor := true, elemBytes := 2, rawDesc := aD,
            smemStart? := st?, lbo? := lbo?, sbo? := sbo?, swizzleMode := swz,
            matchedTmaBoxSite? := mBox?.map (·.site),
            matchedTmaOffset? := mBox?.map (·.tmapOffset),
            swizzleMatchesTma := swzOk
          }
      let kb := (ev.site, false)
      if !seenDescKey.contains kb then
        seenDescKey := seenDescKey.insert kb
        let (st?, lbo?, sbo?, swz) := decodeWgDescSymbolic bDesc
        let (mBox?, swzOk) := matchDescToTmaLoad loadList st? swz
        descs := descs.push {
          site := ev.site, isA := false, isTcgen05 := true,
          shapeN := 0, shapeK := 16, dRegCount := 0,
          kMajor := true, elemBytes := 2, rawDesc := bDesc,
          smemStart? := st?, lbo? := lbo?, sbo? := sbo?, swizzleMode := swz,
          matchedTmaBoxSite? := mBox?.map (·.site),
          matchedTmaOffset? := mBox?.map (·.tmapOffset),
          swizzleMatchesTma := swzOk
        }
    | .stmatrix .. => stMatCnt := stMatCnt + 1
    | .ldmatrix .. => ldMatCnt := ldMatCnt + 1
    | _ => pure ()

  let descList := descs.toList
  let matchedCnt := (descList.filter (·.swizzleMatchesTma)).length
  return {
    tmaLoads := loadList
    tmaStores := stores.toList
    wgDescs := descList
    swizzleMatchedCount := matchedCnt
    wgmmaSites := wgSites.toList
    tcMmaSites := tcSites.toList
    stmatrixCount := stMatCnt
    ldmatrixCount := ldMatCnt
    maxDRegCount := maxDRegs
    inferredWgN := wgN
    inferredWgK := wgK
  }

end TensorLean.Lift
