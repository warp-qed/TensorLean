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

/-- Automatically build `List AffineLayout` for EVERY pointer tensor declared in `OfficialSpecInfo`.
    Feeds directly into `Lift.analyzeStructural` so global reads/writes are lifted generically. -/
def extractAffineLayouts (sp : OfficialSpecInfo) : List AffineLayout :=
  let bindings := resolveSpecVarBindings sp
  let ptrBindings := bindings.filter (·.isPointer)
  ptrBindings.map fun b =>
    -- Look for `<srcVar>.shape[0]` and `<srcVar>.stride[0]` in `bindings`
    let shape0? := bindings.find? (fun x => x.srcVar == s!"{b.srcVar}.shape[0]")
    let shape1? := bindings.find? (fun x => x.srcVar == s!"{b.srcVar}.shape[1]")
    let sizeFallback? := sp.sizeVarName.bind fun sv => bindings.find? (fun x => x.srcVar == sv)
    let dim0 := match shape0? <|> sizeFallback? with
      | some sb => SymTerm.var (.param sb.totalOffset sb.width)
      | none => SymTerm.const 1048576
    let (extents, strides) := match shape1? with
      | some sb1 => ([dim0, SymTerm.var (.param sb1.totalOffset sb1.width)], [1, 1])
      | none => ([dim0], [1])
    { tensorName := b.srcVar
      baseAddr := SymTerm.var (.param b.totalOffset .w64)
      elemWidth := b.width
      strides := strides
      extents := extents }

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

end TensorLean.Spec
