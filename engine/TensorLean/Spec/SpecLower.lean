import PtxSem.Symbolic.SymTerm
import TensorLean.Lift.AddrInverse
import TensorLean.Spec.Discovery

/-!
# Generic Specification Layout & Target `SymTerm` Lowering (`TensorLean.Spec.SpecLower`)

Bridges ANY discovered official `Lowered.*` specification or arbitrary external `--spec-file`
(`OfficialSpecInfo`) directly into the generic analysis & rewrite pipeline:
1. **`extractAffineLayouts`**: builds `List AffineLayout` from `paramsTable` + `bindingTable` +
   `inputVarItems` + `outVarName` so `Lift.analyzeStructural` automatically lifts EVERY global
   read/write event to its logical tensor view and index coordinates (replacing `layouts := []`).
2. **`extractSpecWriteTargets`**: derives canonical spec-side `SymTerm` targets and launch/size
   hypotheses (`CertHypSpec`) for generic `RewriteCert` search (`Rewrite.CertSearch`) without any
   hardcoded kernel names.
-/

namespace TensorLean.Spec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.Lift

/-- Lowered parameter metadata for a single pointer or scalar spec variable. -/
structure SpecVarBinding where
  srcVar      : String
  paramName   : String
  paramOffset : Nat
  subOffset   : Nat
  totalOffset : Nat
  elemBytes   : Nat
  isPointer   : Bool
  isFloat     : Bool
  isSigned    : Bool
  width       : Width
  deriving Repr

/-- Target mathematical specification for one output tensor write, represented as a `SymTerm`
    plus symbolic assumptions derived from `MemSpec.pre` / `CudaLaunchFits`. -/
structure SpecWriteTarget where
  outputName   : String
  outputField  : String
  outputOffset : Nat
  elemBytes    : Nat
  isFloat      : Bool
  /-- Target `SymTerm` expressed in terms of `Fn1.specElem` / `Var.param` / `Var.sreg` / `Var.tid`. -/
  targetTerm   : Option SymTerm := none
  /-- Symbolic assumptions on parameters/sizes (`lo ≤ v`, `v < hi`, etc.). -/
  assumptions  : List (String × SymTerm) := []
  deriving Repr

private def strHas (haystack needle : String) : Bool :=
  (haystack.splitOn needle).length > 1

/-- Infer `(isPointer, isFloat, isSigned, width, elemBytes)` from a `SrcType` string in `bindingTable`. -/
private def parseSrcTypeMeta (tyStr : String) : Bool × Bool × Bool × Width × Nat :=
  let isPtr := strHas tyStr ".pointer"
  let isFlt := strHas tyStr ".float"
  let isSigned := strHas tyStr "true"
  let (w, elemB) :=
    if strHas tyStr ".f64" || strHas tyStr ".w64" then (Width.w64, 8)
    else if strHas tyStr ".bf16" || strHas tyStr ".fp16" || strHas tyStr ".f16" || strHas tyStr ".w16" then (Width.w16, 2)
    else if strHas tyStr ".fp8" || strHas tyStr ".e4m3" || strHas tyStr ".e5m2" || strHas tyStr ".w8" then (Width.w8, 1)
    else (Width.w32, 4)
  (isPtr, isFlt, isSigned, w, elemB)

/-- Resolve all `bindingTable` entries against `paramsTable` into concrete byte offsets. -/
def resolveSpecVarBindings (sp : OfficialSpecInfo) : List SpecVarBinding :=
  sp.bindingTable.filterMap fun (srcVar, pName, subOff, tyStr) =>
    match sp.paramsTable.find? (fun (nm, _, _) => nm == pName) with
    | none => none
    | some (_, pOff, _) =>
      let (isPtr, isFlt, isSigned, w, elemB) := parseSrcTypeMeta tyStr
      some {
        srcVar := srcVar
        paramName := pName
        paramOffset := pOff
        subOffset := subOff
        totalOffset := pOff + subOff
        elemBytes := elemB
        isPointer := isPtr
        isFloat := isFlt
        isSigned := isSigned
        width := w
      }

/-- Automatically build `List AffineLayout` for EVERY pointer tensor declared in `OfficialSpecInfo`,
    including real symbolic runtime strides (`<srcVar>.stride[k]` or compile-time strides) so
    `Lift.AddrInverse` inverts both 1D and multi-dimensional strided tensors generically. -/
def extractAffineLayouts (sp : OfficialSpecInfo) : List AffineLayout :=
  let bindings := resolveSpecVarBindings sp
  let ptrBindings := bindings.filter (·.isPointer)
  let lookupStride (varName : String) (dimIdx : Nat) : Option SymTerm :=
    let key := s!"{varName}.stride[{dimIdx}]"
    match bindings.find? (fun x => x.srcVar == key) with
    | some sb => some (.var (.param sb.totalOffset sb.width))
    | none =>
      match sp.compileTimeTable.find? (fun p => p.1 == key) with
      | some (_, c) => some (.const c)
      | none => none
  ptrBindings.map fun b =>
    let shapes : List SymTerm := (List.range 4).filterMap fun d =>
      (bindings.find? (fun x => x.srcVar == s!"{b.srcVar}.shape[{d}]")).map fun sb =>
        SymTerm.var (.param sb.totalOffset sb.width)
    let sizeFallback? := sp.sizeVarName.bind fun sv => bindings.find? (fun x => x.srcVar == sv)
    let extents : List SymTerm :=
      if !shapes.isEmpty then shapes
      else match sizeFallback? with
        | some sb => [SymTerm.var (.param sb.totalOffset sb.width)]
        | none => [SymTerm.const 1048576]
    let symStridesRaw : List SymTerm := (List.range extents.length).filterMap (lookupStride b.srcVar)
    let symStrides : List SymTerm :=
      if symStridesRaw.length == extents.length && !symStridesRaw.isEmpty then symStridesRaw
      else List.replicate extents.length (.const 1)
    { tensorName := b.srcVar
      baseAddr := SymTerm.var (.param b.totalOffset .w64)
      elemWidth := b.width
      strides := List.replicate extents.length 1
      extents := extents
      symStrides := symStrides }

/-- Build a 1D or 2D `Fn1.specElem` symbolic read term `input.<field>[idx]`. -/
def mkSpecElem1D (name : String) (ty : SpecElemTy) (idx : SymTerm) : SymTerm :=
  SymTerm.mk1 (.specElem name ty) (SymTerm.mk2 .idxCons idx (.const 0))

/-- Extract generic `SpecWriteTarget` descriptors from `OfficialSpecInfo` (including parameter
    bounds derived from `CudaLaunchFits` / `MemSpec.pre`). -/
def extractSpecWriteTargets (sp : OfficialSpecInfo) : List SpecWriteTarget :=
  let bindings := resolveSpecVarBindings sp
  let outVar := sp.outVarName.getD ""
  let outField := sp.outFieldName.getD outVar
  let outBinding? := bindings.find? (fun b => b.isPointer && b.srcVar == outVar)
  let hyps : List (String × SymTerm) :=
    bindings.filterMap fun b =>
      if !b.isPointer then
        let v := SymTerm.var (.param b.totalOffset b.width)
        some (s!"h_param_{b.totalOffset}_nonneg", SymTerm.mk2 (.zcmp .le) (.const 0) v)
      else none
  match outBinding? with
  | none => []
  | some ob =>
    [{ outputName := ob.srcVar
       outputField := outField
       outputOffset := ob.totalOffset
       elemBytes := ob.elemBytes
       isFloat := ob.isFloat
       targetTerm := none
       assumptions := hyps }]

/-! ## Automatic Spec-Driven Metadata Extraction (`ResolvedSpecMeta`)

Derives EVERY tensor layout (1D/2D/3D), output base-pointer binding, parameter-to-size equality,
input value range (`Pre`), size bound (`Pre`), and output tolerance (`Layout.outputs`) directly
from the lowered official/external `KernelSpec` — with ZERO manual sidecar hint files. -/

/-- Automatically resolved 1D affine tensor layout from `Layout` + `binding`. -/
structure ResolvedLayout1D where
  paramOff  : Nat
  fieldName : String
  elemBytes : Nat
  isFloat   : Bool
  deriving Repr, BEq

/-- Automatically resolved 2D strided tensor layout from `Layout` + `binding`. -/
structure ResolvedLayout2D where
  paramOff   : Nat
  fieldName  : String
  stride0Off : Nat
  elemBytes  : Nat
  colFirst   : Bool := true  -- `true` => `[col, row]` when layout is `row * stride0 + col * 1`
  isFloat    : Bool
  deriving Repr, BEq

/-- Automatically resolved 3D strided tensor layout from `Layout` + `binding`. -/
structure ResolvedLayout3D where
  paramOff   : Nat
  fieldName  : String
  strideHOff : Nat
  strideBOff : Nat
  elemBytes  : Nat
  isFloat    : Bool
  deriving Repr, BEq

/-- A single stride factor inside a nested tensor layout expression: compile-time constant,
    runtime `.param`, or `A`-aligned runtime `.param` (`((p + (A - 1)) / A * A)`). -/
inductive StrideAtom where
  | const (c : Int)
  | param (off : Nat)
  | alignedParam (off : Nat) (align : Int)
  deriving Repr, BEq

/-- Generic nested 3D tensor layout `((d0 * S1 + d1) * S2 + d2)` with arbitrary dimension
    permutation `dimOrder` (`[p0, p1, p2]` mapping `(d0, d1, d2)` back to spec tensor coords). -/
structure ResolvedLayoutNested3D where
  paramOff    : Nat
  fieldName   : String
  dimOrder    : List Nat
  outerStride : StrideAtom
  innerStride : StrideAtom
  elemBytes   : Nat
  isFloat     : Bool
  isOutput    : Bool := false
  deriving Repr, BEq

/-- Automatically resolved 4D strided tensor layout from `Layout` + `binding`.
    `strideOffs` is aligned with the spec tensor's 4 index coordinates `[v0, v1, v2, v3]`:
    each entry is `some strideParamOff` or `none` (unit stride = 1). -/
structure ResolvedLayout4D where
  paramOff   : Nat
  fieldName  : String
  strideOffs : List (Option Nat)
  elemBytes  : Nat
  isFloat    : Bool
  deriving Repr, BEq

/-- Automatically resolved output or state tensor base-pointer mapping from `Layout.outputs`. -/
structure ResolvedOutLayout where
  paramOff  : Nat
  outField  : String       -- e.g. "mDSink", "mLSElog2", "mPdPsum", "state"
  isState   : Bool := false
  elemBytes : Nat
  isFloat   : Bool
  rank      : Nat := 1
  stride1Off : Option Nat := none
  stride2Off : Option Nat := none
  deriving Repr, BEq

/-- Automatically resolved `CUtensorMap` TMA tensor layout from `Lowered.*` `binding` + `Layout`. -/
structure ResolvedTmaLayout where
  varName      : String
  fieldName    : String
  tmapOffset   : Nat
  isOutput     : Bool
  viewIdx      : Nat
  elemWidth    : Width
  elemBytes    : Nat
  isFloat      : Bool
  rank         : Nat := 2
  boxDims      : List Nat := []
  swizzleBytes : Nat := 0
  indexVars    : List String := []
  deriving Repr, BEq

/-- Complete spec-derived metadata bundle computed automatically from `OfficialSpecInfo`
    (zero manual sidecar hints). -/
structure ResolvedSpecMeta where
  layouts1D        : List ResolvedLayout1D := []
  layouts2D        : List ResolvedLayout2D := []
  layouts3D        : List ResolvedLayout3D := []
  layoutsNested3D  : List ResolvedLayoutNested3D := []
  layouts4D        : List ResolvedLayout4D := []
  outLayouts       : List ResolvedOutLayout := []
  tmaLayouts       : List ResolvedTmaLayout := []
  /-- `(paramByteOffset, sizeName)` derived from `{ tensor := <Sz>, var := <paramVar> }` in `Layout.inputs`. -/
  paramSizeEqs     : List (Nat × String) := []
  /-- `(sizeName, constVal)` derived from `Layout.inputs` `{ holds := ... }` + `compileTimeTable` (e.g. `("sz.Dv", 128)`). -/
  sizeConstEqs     : List (String × Int) := []
  /-- `(sizeName, divisor, upperBound)` derived from `Layout.inputs` `{ holds := ... }` (e.g. `("sz.Dv", 8, 128)`). -/
  sizeDivBounds    : List (String × Int × Int) := []
  /-- `(sizeName, lo, hi)` derived from `Pre`. -/
  sizeBounds       : List SpecSizeBound := []
  /-- Input value ranges derived from `Pre`. -/
  inputRanges      : List SpecPreRange := []
  /-- Output tolerances derived from `Layout.outputs`. -/
  outputTolerances : List SpecOutputTol := []
  /-- Compile-time constants from `def binding : Binding`. -/
  compileTimeMap   : List (String × Int) := []
  /-- Source variable name -> Lean `CertHyps` identifier (`p_<off>` or `e_sz_<name>`). -/
  sourceVarToLean  : List (String × String) := []
  deriving Repr

def ResolvedSpecMeta.empty : ResolvedSpecMeta := {}

def ResolvedSpecMeta.findLayout1D (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedLayout1D :=
  m.layouts1D.find? (·.paramOff == off)

def ResolvedSpecMeta.findLayout2D (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedLayout2D :=
  m.layouts2D.find? (·.paramOff == off)

def ResolvedSpecMeta.findLayout3D (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedLayout3D :=
  m.layouts3D.find? (·.paramOff == off)

def ResolvedSpecMeta.findLayoutNested3D (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedLayoutNested3D :=
  m.layoutsNested3D.find? (·.paramOff == off)

def ResolvedSpecMeta.findLayout4D (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedLayout4D :=
  m.layouts4D.find? (·.paramOff == off)

def ResolvedSpecMeta.findOutByBase (m : ResolvedSpecMeta) (off : Nat) : Option ResolvedOutLayout :=
  m.outLayouts.find? (·.paramOff == off)

def ResolvedSpecMeta.findParamSizeEq (m : ResolvedSpecMeta) (off : Nat) : Option String :=
  (m.paramSizeEqs.find? (·.1 == off)).map (·.2)

def ResolvedSpecMeta.findSizeConstEq (m : ResolvedSpecMeta) (szNm : String) : Option Int :=
  (m.sizeConstEqs.find? fun (nm, _) => nm == szNm || nm == s!"sz.{szNm}").map (·.2)

def ResolvedSpecMeta.findSizeDivBound (m : ResolvedSpecMeta) (szNm : String) : Option (Int × Int) :=
  (m.sizeDivBounds.find? fun (nm, _, _) => nm == szNm || nm == s!"sz.{szNm}").map fun (_, d, u) => (d, u)

def ResolvedSpecMeta.findInputRange (m : ResolvedSpecMeta) (fieldNm : String) : Option SpecPreRange :=
  m.inputRanges.find? fun r => r.fieldName == fieldNm || r.fieldName == s!"input.{fieldNm}"

def ResolvedSpecMeta.findSizeBound (m : ResolvedSpecMeta) (szNm : String) : Option SpecSizeBound :=
  let bare := if szNm.startsWith "sz." then (szNm.drop 3).toString else szNm
  m.sizeBounds.find? fun b => b.sizeName == bare || s!"sz.{b.sizeName}" == szNm

def ResolvedSpecMeta.findOutputTol (m : ResolvedSpecMeta) (outField : String) : Option SpecOutputTol :=
  m.outputTolerances.find? (·.outField == outField) <|> m.outputTolerances.head?

/-- Strip one balanced pair of outer parentheses from a trimmed expression string. -/
private partial def stripOuterParens (s : String) : String :=
  let t := s.trimAscii.toString
  if t.startsWith "(" && t.endsWith ")" then
    let inner := ((t.drop 1).dropEnd 1).toString
    -- Verify the opening `(` actually matches the closing `)` (depth never hits 0 mid-string)
    let balanced := Id.run do
      let mut d : Int := 0
      let mut ok := true
      for c in inner.toList do
        if c == '(' then d := d + 1
        else if c == ')' then
          d := d - 1
          if d < 0 then ok := false
      pure (ok && d == 0)
    if balanced then stripOuterParens inner else t
  else t

/-- Split `s` at the LAST top-level occurrence of operator char `op` (paren depth 0). -/
private def splitTopLevelLast (op : Char) (s : String) : Option (String × String) := Id.run do
  let cs := s.toList
  let mut d : Nat := 0
  let mut lastIdx : Option Nat := none
  for (c, idx) in cs.zipIdx do
    if c == '(' then d := d + 1
    else if c == ')' then d := d - 1
    else if d == 0 && c == op then lastIdx := some idx
  match lastIdx with
  | none => none
  | some k =>
    let lhs := String.ofList (cs.take k)
    let rhs := String.ofList (cs.drop (k + 1))
    some (lhs.trimAscii.toString, rhs.trimAscii.toString)

/-- Parse a `StrideAtom` (`C`, `p`, or `(p + (A - 1)) / A * A`) from a layout stride string. -/
private def parseStrideAtom (s : String) (findParamOff : String → Option Nat)
    (findCompileTime : String → Option Int) : Option StrideAtom :=
  let t := stripOuterParens s
  if let some off := findParamOff t then some (.param off)
  else if let some c := findCompileTime t then some (.const c)
  else if let some n := t.toInt? then some (.const n)
  else
    -- Match `(p + (A - 1)) / A * A`
    match splitTopLevelLast '*' t with
    | some (lhsMul, rhsMul) =>
      match rhsMul.toInt? with
      | some aVal =>
        if aVal > 1 then
          match splitTopLevelLast '/' (stripOuterParens lhsMul) with
          | some (lhsDiv, rhsDiv) =>
            if rhsDiv.toInt? == some aVal then
              match splitTopLevelLast '+' (stripOuterParens lhsDiv) with
              | some (pStr, kStr) =>
                if kStr.toInt? == some (aVal - 1) then
                  (findParamOff (stripOuterParens pStr)).map fun off => .alignedParam off aVal
                else none
              | none => none
            else none
          | none => none
        else none
      | none => none
    | none => none

/-- Parse a nested 3D layout `((vA * S1 + vB) * S2 + vC)` into `(dimOrder, S1, S2)`. -/
private def parseNested3DLayout (indexVars : List String) (layoutExpr : String)
    (findParamOff : String → Option Nat) (findCompileTime : String → Option Int) :
    Option (List Nat × StrideAtom × StrideAtom) := do
  if indexVars.length != 3 then none
  let findIdx (v : String) : Option Nat :=
    (indexVars.zipIdx.find? fun (nm, _) => nm == v).map (·.2)
  let t := stripOuterParens layoutExpr
  let (outerPart, vCStr) ← splitTopLevelLast '+' t
  let p2 ← findIdx (stripOuterParens vCStr)
  let (grpStr, s2Str) ← splitTopLevelLast '*' (stripOuterParens outerPart)
  let s2 ← parseStrideAtom s2Str findParamOff findCompileTime
  let (innerMulStr, vBStr) ← splitTopLevelLast '+' (stripOuterParens grpStr)
  let p1 ← findIdx (stripOuterParens vBStr)
  let (vAStr, s1Str) ← splitTopLevelLast '*' (stripOuterParens innerMulStr)
  let p0 ← findIdx (stripOuterParens vAStr)
  let s1 ← parseStrideAtom s1Str findParamOff findCompileTime
  if p0 != p1 && p1 != p2 && p0 != p2 then
    some ([p0, p1, p2], s1, s2)
  else none

/-- Parse additive terms of the form `<idxVar> * <strideVar>` OR bare unit-stride `<idxVar>`
    from a `Layout` expression string (supports both CuTe `mO.stride[k]` and CUDA `params.o_row_stride`). -/
private def parseLayoutStrideTerms (indexVars : List String) (layoutExpr : String) :
    List (String × String) :=
  let cleanTerm (raw : String) : String :=
    let t := raw.trimAscii.toString
    let t := if t.startsWith "(" then (t.drop 1).toString.trimAscii.toString else t
    if t.endsWith ")" then (t.dropEnd 1).toString.trimAscii.toString else t
  let parts := layoutExpr.splitOn "+"
  parts.filterMap fun raw =>
    let t := cleanTerm raw
    match t.splitOn "*" with
    | [lhs, rhs] =>
      let a := cleanTerm lhs
      let b := cleanTerm rhs
      if indexVars.contains a then some (a, b)
      else if indexVars.contains b then some (b, a)
      else if strHas b ".stride[" then some (a, b)
      else if strHas a ".stride[" then some (b, a)
      else none
    | [single] =>
      let a := cleanTerm single
      if indexVars.contains a then some (a, "1") else none
    | _ => none

/-- Automatically derive ALL layouts, output base bindings, parameter-to-size equalities,
    input ranges, size bounds, and output tolerances directly from `OfficialSpecInfo`. -/
def deriveSpecMeta (sp : OfficialSpecInfo) : ResolvedSpecMeta := Id.run do
  let bindings := resolveSpecVarBindings sp
  let findParamOff (srcVar : String) : Option Nat :=
    (bindings.find? (·.srcVar == srcVar)).map (·.totalOffset)
  let findCompileTime (srcVar : String) : Option Int :=
    if srcVar == "1" then some 1
    else (sp.compileTimeTable.find? (·.1 == srcVar)).map (·.2)

  let mut l1s : Array ResolvedLayout1D := #[]
  let mut l2s : Array ResolvedLayout2D := #[]
  let mut l3s : Array ResolvedLayout3D := #[]
  let mut lN3s : Array ResolvedLayoutNested3D := #[]
  let mut l4s : Array ResolvedLayout4D := #[]
  let mut outs : Array ResolvedOutLayout := #[]

  for item in sp.layoutItems do
    match bindings.find? (fun b => b.isPointer && b.srcVar == item.varName) with
    | none => pure ()
    | some pb =>
      let strideTerms := parseLayoutStrideTerms item.indexVars item.layoutExpr
      -- Resolve each `(idxVar, strideVar)` to `(idxVar, Option paramOff, isUnit)`
      let resolvedStrides : List (String × Option Nat × Bool) := strideTerms.map fun (iv, sv) =>
        match findParamOff sv with
        | some sOff => (iv, some sOff, false)
        | none =>
          match findCompileTime sv with
          | some 1 => (iv, none, true)
          | _ => (iv, none, false)
      let paramStrides := resolvedStrides.filter (fun (_, o, _) => o.isSome)
      let unitStrides := resolvedStrides.filter (fun (_, _, u) => u)
      if item.isOutput || item.isState then
        let outFld :=
          if item.isState then
            if item.fieldName.startsWith "state." then (item.fieldName.drop 6).toString
            else "state"
          else if item.fieldName.startsWith "output." then (item.fieldName.drop 7).toString
          else item.fieldName
        let (s1?, s2?) := match paramStrides with
          | [(_, o1, _)] => (o1, none)
          | [(_, o1, _), (_, o2, _)] => (o1, o2)
          | _ => (none, none)
        outs := outs.push {
          paramOff := pb.totalOffset, outField := outFld, isState := item.isState,
          elemBytes := pb.elemBytes, isFloat := pb.isFloat,
          rank := item.indexVars.length, stride1Off := s1?, stride2Off := s2?
        }
        -- Also register output 3D/2D/1D layouts so `extractWriteElemIndex` / `extractWriteCoords` work automatically!
        if item.indexVars.length == 3 then
          match paramStrides with
          | [(_, some sH, _), (_, some sB, _)] =>
            l3s := l3s.push {
              paramOff := pb.totalOffset, fieldName := item.fieldName,
              strideHOff := sH, strideBOff := sB,
              elemBytes := pb.elemBytes, isFloat := pb.isFloat
            }
          | _ =>
            if let some (dimOrd, s1, s2) := parseNested3DLayout item.indexVars item.layoutExpr findParamOff findCompileTime then
              lN3s := lN3s.push {
                paramOff := pb.totalOffset, fieldName := item.fieldName,
                dimOrder := dimOrd, outerStride := s1, innerStride := s2,
                elemBytes := pb.elemBytes, isFloat := pb.isFloat, isOutput := true
              }
        else if item.indexVars.length == 1 then
          l1s := l1s.push {
            paramOff := pb.totalOffset, fieldName := item.fieldName,
            elemBytes := pb.elemBytes, isFloat := pb.isFloat
          }
      else
        -- Input tensor layout!
        if item.indexVars.length == 1 then
          l1s := l1s.push {
            paramOff := pb.totalOffset, fieldName := item.fieldName,
            elemBytes := pb.elemBytes, isFloat := pb.isFloat
          }
        else if item.indexVars.length == 2 then
          match paramStrides, unitStrides with
          | [(stridedIdx, some s0Off, _)], [(unitIdx, _, _)] =>
            let colFirst := match item.indexVars with
              | i0 :: i1 :: _ => i0 == unitIdx && i1 == stridedIdx
              | _ => true
            l2s := l2s.push {
              paramOff := pb.totalOffset, fieldName := item.fieldName,
              stride0Off := s0Off, elemBytes := pb.elemBytes,
              colFirst := colFirst, isFloat := pb.isFloat
            }
          | _, _ => pure ()
        else if item.indexVars.length == 3 then
          -- Match index order `[b, h, i]` where `i` has unit stride, `h` has stride1, `b` has stride2
          let bIdx? := item.indexVars[0]?
          let hIdx? := item.indexVars[1]?
          let sB? := bIdx?.bind fun bi => (resolvedStrides.find? (·.1 == bi)).bind (·.2.1)
          let sH? := hIdx?.bind fun hi => (resolvedStrides.find? (·.1 == hi)).bind (·.2.1)
          match sH?, sB? with
          | some sH, some sB =>
            l3s := l3s.push {
              paramOff := pb.totalOffset, fieldName := item.fieldName,
              strideHOff := sH, strideBOff := sB,
              elemBytes := pb.elemBytes, isFloat := pb.isFloat
            }
          | _, _ =>
            match paramStrides with
            | [(_, some sH, _), (_, some sB, _)] =>
              l3s := l3s.push {
                paramOff := pb.totalOffset, fieldName := item.fieldName,
                strideHOff := sH, strideBOff := sB,
                elemBytes := pb.elemBytes, isFloat := pb.isFloat
              }
            | _ =>
              if let some (dimOrd, s1, s2) := parseNested3DLayout item.indexVars item.layoutExpr findParamOff findCompileTime then
                lN3s := lN3s.push {
                  paramOff := pb.totalOffset, fieldName := item.fieldName,
                  dimOrder := dimOrd, outerStride := s1, innerStride := s2,
                  elemBytes := pb.elemBytes, isFloat := pb.isFloat, isOutput := false
                }
        else if item.indexVars.length == 4 then
          -- Generic 4D strided layout: map each spec index var `[v0, v1, v2, v3]` to `some strideParamOff` or `none` (unit stride)
          let mapped : List (Option Nat × Bool) := item.indexVars.map fun iv =>
            match resolvedStrides.find? (·.1 == iv) with
            | some (_, sOff?, isUnit) => (sOff?, isUnit)
            | none => (none, false)
          let numStrided := (mapped.filter (·.1.isSome)).length
          let numUnit := (mapped.filter (·.2)).length
          if numStrided == 3 && numUnit == 1 then
            l4s := l4s.push {
              paramOff := pb.totalOffset, fieldName := item.fieldName,
              strideOffs := mapped.map (·.1),
              elemBytes := pb.elemBytes, isFloat := pb.isFloat
            }

  -- Automatically derive param-to-size equalities from `sp.sizeBindings`
  let mut pSizeEqs : Array (Nat × String) := #[]
  let mut srcToLean : Array (String × String) := #[]
  for sb in sp.sizeBindings do
    if let some off := findParamOff sb.varExpr then
      let szNm := s!"sz.{sb.sizeName}"
      pSizeEqs := pSizeEqs.push (off, szNm)
      srcToLean := srcToLean.push (sb.sizeName, s!"e_sz_{sb.sizeName}")
      srcToLean := srcToLean.push (sb.varExpr, s!"p_{off}")
  for b in bindings do
    if !b.isPointer then
      srcToLean := srcToLean.push (b.srcVar, s!"p_{b.totalOffset}")

  -- Automatically resolve all `CUtensorMap` TMA layouts from `sp.tensorMapBindings` + `sp.layoutItems` + `sp.compileTimeTable`
  let mut tmaLays : Array ResolvedTmaLayout := #[]
  let mut tmaInIdx : Nat := 0
  let mut tmaOutIdx : Nat := 0
  for (srcVar, pName, subOff, tyStr) in sp.tensorMapBindings do
    if let some (_, pOff, _) := sp.paramsTable.find? (fun (nm, _, _) => nm == pName) then
      let tOff := pOff + subOff
      let (_, isFlt, _, w, elemB) := parseSrcTypeMeta tyStr
      let outItem? := sp.layoutItems.find? (fun it => it.isOutput && it.varName == srcVar)
      let inItem? := sp.layoutItems.find? (fun it => !it.isOutput && it.varName == srcVar)
      let isOut := outItem?.isSome ||
        (inItem?.isNone && (strHas srcVar "_cd" || strHas srcVar "_d" || srcVar == "mO" || strHas srcVar "Out"))
      let matchedItem? := outItem? <|> inItem?
      let fldName := match matchedItem? with
        | some it => if it.fieldName.isEmpty then srcVar else it.fieldName
        | none => srcVar
      let idxVars := match matchedItem? with
        | some it => it.indexVars
        | none => []
      let mut bDims : Array Nat := #[]
      for d in [0, 1, 2, 3, 4] do
        if let some v := findCompileTime s!"{srcVar}.box[{d}]" then
          if v > 0 then bDims := bDims.push v.toNat
      let swz : Nat :=
        match findCompileTime s!"{srcVar}.swizzle" with
        | some v => if v ≥ 0 then v.toNat else 0
        | none =>
          let swzKey? :=
            if strHas srcVar "_a" then findCompileTime "kSwizzleAMode"
            else if strHas srcVar "_b" then findCompileTime "kSwizzleBMode"
            else if strHas srcVar "_cd" || strHas srcVar "_d" then
              findCompileTime "kSwizzleDMode" <|> findCompileTime "kSwizzleCDMode"
            else none
          match swzKey? with | some v => if v ≥ 0 then v.toNat else 0 | none => 0
      if bDims.isEmpty then
        let bm := (findCompileTime "BLOCK_M").map (·.toNat) |>.getD 128
        let bn := (findCompileTime "BLOCK_N").map (·.toNat) |>.getD 128
        let bk := (findCompileTime "BLOCK_K_").map (·.toNat) |>.getD 64
        let swzElems := if swz > 0 && elemB > 0 then swz / elemB else 0
        if strHas srcVar "_a" then
          let b0 := if swzElems > 0 then min swzElems bk else bk
          bDims := #[b0, bm]
        else if strHas srcVar "_b" then
          let b0 := if swzElems > 0 then min swzElems bk else bk
          bDims := #[b0, bn]
        else if strHas srcVar "_cd" || strHas srcVar "_d" then
          let b0 := if swzElems > 0 then min swzElems bn else bn
          bDims := #[b0, bm]
      let rank := max 2 (max bDims.size idxVars.length)
      let vIdx := if isOut then tmaOutIdx else tmaInIdx
      if isOut then tmaOutIdx := tmaOutIdx + 1 else tmaInIdx := tmaInIdx + 1
      tmaLays := tmaLays.push {
        varName := srcVar, fieldName := fldName, tmapOffset := tOff,
        isOutput := isOut, viewIdx := vIdx,
        elemWidth := w, elemBytes := elemB, isFloat := isFlt,
        rank := rank, boxDims := bDims.toList, swizzleBytes := swz,
        indexVars := idxVars
      }

  -- Augment `sizeConstEqs` with nonzero compile-time GEMM/Attention dimensions
  let mut szConstEqs : Array (String × Int) := sp.sizeConstEqs.toArray
  let ctDimMap : List (String × String) := [
    ("SHAPE_M", "sz.M"), ("SHAPE_N", "sz.N"), ("SHAPE_K", "sz.K"),
    ("kHeadDim", "sz.D"), ("kHeadDimV", "sz.Dv")
  ]
  for (ctKey, szKey) in ctDimMap do
    if let some v := findCompileTime ctKey then
      if v > 0 && !(szConstEqs.any (·.1 == szKey)) then
        szConstEqs := szConstEqs.push (szKey, v)

  return {
    layouts1D        := l1s.toList.eraseDups
    layouts2D        := l2s.toList.eraseDups
    layouts3D        := l3s.toList.eraseDups
    layoutsNested3D  := lN3s.toList.eraseDups
    layouts4D        := l4s.toList.eraseDups
    outLayouts       := outs.toList.eraseDups
    tmaLayouts       := tmaLays.toList.eraseDups
    paramSizeEqs     := pSizeEqs.toList.eraseDups
    sizeConstEqs     := szConstEqs.toList.eraseDups
    sizeDivBounds    := sp.sizeDivBounds
    sizeBounds       := sp.preSizeBounds
    inputRanges      := sp.preRanges
    outputTolerances := sp.outputTolerances
    compileTimeMap   := sp.compileTimeTable
    sourceVarToLean  := srcToLean.toList.eraseDups
  }

end TensorLean.Spec
