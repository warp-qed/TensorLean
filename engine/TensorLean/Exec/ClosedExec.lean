import PtxSem.Symbolic.SymTerm
import PtxSem.Symbolic.SymRegs
import TensorLean.IR.Context
import TensorLean.Exec.LoopClose
import TensorLean.Exec.EpochPushPull
import TensorLean.Exec.TensorCoreClose
import TensorLean.Spec.Discovery
import TensorLean.Spec.SpecLower

/-!
# Generic Closed-Form Forward Symbolic Execution (`TensorLean.Exec.ClosedExec`)

Executes ANY PTX `Stmt` forward in a single pass, combining:
1. **Inline Loop Closing (`LoopClose`)**: closes every `doWhile` loop into `Fn3.reduce`
   over inferred `tripCount` (and parameterizes in-loop global read addresses by `Var.bound depth`).
2. **Inline Barrier-Epoch Shared-Memory Push-Pull (`EpochPushPull`)**: resolves every
   `ld.shared` after `bar.sync` / `mbarrier` wait back to its matching `st.shared` value
   using exact `SymRegs.tyCode` register keys.
3. **Inline Warp-Butterfly Folding**: tracks `.shfl .bfly` XOR-mask sequences `{16, 8, 4, 2, 1}`
   and folds 32-lane warp reductions and K-warp cross-warp reductions (composing `Σ_w Σ_l`
   into a single `Σ_{j ∈ [0, 32*K)}` CTA reduction).
4. **Generic 1D & 2D Global Load / Vector Store Lifting**: lifts `ld.global` / `ldv.global`
   addresses (both 1D affine and 2D strided via `OfficialSpecInfo` / `AssertHints`) and scalar
   input `.param`s into `Fn1.specElem`, and records both `.st .global` and `.stv .global`.
-/

namespace TensorLean.Exec

open PtxSem.Semantics PtxSem.Symbolic TensorLean.IR TensorLean.Spec

/-- One closed-form global store produced by `runClosedKernel`. -/
structure ClosedGlobalWrite where
  site         : Nat
  guard        : SymTerm
  addr         : SymTerm
  baseParamOff : Option Nat := none
  rawVal       : SymTerm
  liftedVal    : SymTerm
  bytes        : Nat
  isFloat      : Bool
  unresolvedCollective : Bool := false
  deriving Repr

/-- Output of generic closed-form forward symbolic execution for a kernel. -/
structure ClosedExecResult where
  writes        : List ClosedGlobalWrite
  closedLoops   : List ClosedLoop
  epochWrites   : List EpochWrite
  resolvedReads : List EpochReadMatch
  finalRegs     : SymRegs
  tmaTileCount  : Nat := 0
  tmemTileCount : Nat := 0

private def ceConjoinGuard (a b : SymTerm) : SymTerm :=
  match a, b with
  | .const 1, x => x
  | x, .const 1 => x
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, y => SymTerm.mk2 (.pbin .and) x y

private def ceNegateGuard : SymTerm → SymTerm
  | .const 0 => .const 1
  | .const 1 => .const 0
  | .app1 .pnot x => x
  | x => SymTerm.mk1 .pnot x

private def ceFirstSite : Stmt → Nat
  | .skip => 0
  | .instr gi => gi.site
  | .seq s₁ s₂ => let a := ceFirstSite s₁; if a != 0 then a else ceFirstSite s₂
  | .ite _ s₁ s₂ => let a := ceFirstSite s₁; if a != 0 then a else ceFirstSite s₂
  | .doWhile body _ => ceFirstSite body

/-- Strip integer width conversions (`cvt`) for structural address matching. -/
private def stripAddrCvt : SymTerm → SymTerm
  | .app1 (.cvt _ _ _ _ _) x => stripAddrCvt x
  | t => t

/-- Extract `(paramBaseOffset, byteOffsetTerm)` from an address `SymTerm` of the form
    `Var.param off .w64 + offset` (or bare `Var.param off .w64`). -/
partial def extractParamBaseOffset (addr : SymTerm) : Option (Nat × SymTerm) :=
  match stripAddrCvt addr with
  | .var (.param off .w64) => some (off, .const 0)
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
    match extractParamBaseOffset a with
    | some (off, t) =>
      let off' := if t == .const 0 then b else SymTerm.mk2 (.zbin .add .int) t b
      some (off, off')
    | none =>
      (extractParamBaseOffset b).map fun (off, t) =>
        let off' := if t == .const 0 then a else SymTerm.mk2 (.zbin .add .int) a t
        (off, off')
  | _ => none

/-- Divide a byte offset by `elemBytes` symbolically (recognizing `idx * (k * elemBytes)`,
    `idx << shift`, `(a * b)` with divisible factor, or constant 0). -/
partial def divideByteOffset (off : SymTerm) (elemBytes : Nat) : SymTerm :=
  if elemBytes ≤ 1 then stripAddrCvt off
  else
    let eb : Int := elemBytes
    let rec tryExact (t : SymTerm) : Option SymTerm :=
      match stripAddrCvt t with
      | .const 0 => some (.const 0)
      | .const z => if z % eb == 0 then some (.const (z / eb)) else none
      | .app2 (.mulWide _) idx (.const c) | .app2 (.ibin .mulLo _) idx (.const c) | .app2 (.zbin .mul _) idx (.const c)
      | .app2 (.mulWide _) (.const c) idx | .app2 (.ibin .mulLo _) (.const c) idx | .app2 (.zbin .mul _) (.const c) idx =>
        if c == eb then some (stripAddrCvt idx)
        else if c % eb == 0 then some (SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt idx) (.const (c / eb)))
        else none
      | .app2 (.shl _) idx (.const sh) =>
        if 0 ≤ sh && sh ≤ 16 then
          let f : Int := (1 : Int) <<< sh.toNat
          if f == eb then some (stripAddrCvt idx)
          else if f % eb == 0 then some (SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt idx) (.const (f / eb)))
          else none
        else none
      | .app2 (.mulWide _) a b | .app2 (.ibin .mulLo _) a b | .app2 (.zbin .mul _) a b =>
        match tryExact a with
        | some a' => some (SymTerm.mk2 (.zbin .mul .int) a' (stripAddrCvt b))
        | none => (tryExact b).map fun b' => SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt a) b'
      | .app2 (.zbin .add _) a b | .app2 (.ibin .add _) a b =>
        some (SymTerm.mk2 (.zbin .add .int) (divideByteOffset a elemBytes) (divideByteOffset b elemBytes))
      | _ => none
    (tryExact off).getD (SymTerm.mk2 (.zbin .ediv .int) off (.const eb))

/-- Check whether `t` denotes `Var.param strideOff _` (possibly under integer `cvt`). -/
private def isParamAtOffset (strideOff : Nat) (t : SymTerm) : Bool :=
  match stripAddrCvt t with
  | .var (.param off _) => off == strideOff
  | _ => false

/-- Decompose a 2D element offset `row * stride0 + col` (or `madLo row stride0 col`,
    `mulWide row stride0 + col`, commutative) given `stride0Off`. Returns `(row, col)`. -/
private def decompose2DStrided (stride0Off : Nat) (elemOff : SymTerm) : Option (SymTerm × SymTerm) :=
  let matchMulStride (t : SymTerm) : Option SymTerm :=
    match stripAddrCvt t with
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      if isParamAtOffset stride0Off a then some (stripAddrCvt b)
      else if isParamAtOffset stride0Off b then some (stripAddrCvt a)
      else none
    | _ => none
  match stripAddrCvt elemOff with
  | .app3 (.madLo _) a b c =>
    if isParamAtOffset stride0Off a then some (stripAddrCvt b, stripAddrCvt c)
    else if isParamAtOffset stride0Off b then some (stripAddrCvt a, stripAddrCvt c)
    else none
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
    match matchMulStride a with
    | some row => some (row, stripAddrCvt b)
    | none =>
      match matchMulStride b with
      | some row => some (row, stripAddrCvt a)
      | none => none
  | other =>
    (matchMulStride other).map fun row => (row, .const 0)

/-- Flatten an additive chain `a + (b + c)` (including `mad.lo(a, b, c) = a * b + c`) into a list of summands. -/
private partial def flattenAddTerms (t : SymTerm) : List SymTerm :=
  match stripAddrCvt t with
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
    flattenAddTerms a ++ flattenAddTerms b
  | .app3 (.madLo ty) a b c =>
    SymTerm.mk2 (.ibin .mulLo ty) a b :: flattenAddTerms c
  | other => [other]

/-- Decompose a 3D strided element offset `b * strideB + h * strideH + i` into `(b, h, i)`. -/
private def decompose3DStrided (strideHOff strideBOff : Nat) (elemOff : SymTerm) :
    Option (SymTerm × SymTerm × SymTerm) :=
  let matchMul (sOff : Nat) (t : SymTerm) : Option SymTerm :=
    match stripAddrCvt t with
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      if isParamAtOffset sOff a then some (stripAddrCvt b)
      else if isParamAtOffset sOff b then some (stripAddrCvt a)
      else none
    | _ => none
  let parts := flattenAddTerms elemOff
  let bOpt := parts.findSome? (matchMul strideBOff)
  let hOpt := parts.findSome? (matchMul strideHOff)
  let rem := parts.filter fun p => (matchMul strideBOff p).isNone && (matchMul strideHOff p).isNone
  match bOpt, hOpt, rem with
  | some b, some h, [i] => some (b, h, i)
  | some b, some h, r0 :: rs =>
    some (b, h, rs.foldl (fun acc x => SymTerm.mk2 (.zbin .add .int) acc x) r0)
  | some b, some h, [] => some (b, h, .const 0)
  | _, _, _ => none

/-- Smallest power of 2 strictly greater than `v` (or ≥ `v` when `strict = false`). -/
private def ceilPow2Int (v : Int) (strict : Bool) : Int :=
  let rec loop (p : Int) (fuel : Nat) : Int :=
    match fuel with
    | 0 => p
    | f + 1 => if (if strict then v < p else v ≤ p) then p else loop (p * 2) f
  loop 1 32

/-- Maximum strict upper bound `P` (a power of 2) such that `0 ≤ t < P` holds for all CTA threads. -/
private def knownTightUpperPow2 (ntid : Nat) (t : SymTerm) : Option Int :=
  match stripAddrCvt t with
  | .const c =>
    if 0 ≤ c then some (ceilPow2Int c true) else none
  | .var .tid | .var (.sreg .tidX) =>
    some (ceilPow2Int (ntid : Int) false)
  | .app2 (.shr _) (.var .tid) (.const s) | .app2 (.shr _) (.var (.sreg .tidX)) (.const s)
  | .app2 (.zbin .ediv _) (.var .tid) (.const s) | .app2 (.zbin .ediv _) (.var (.sreg .tidX)) (.const s) =>
    let divVal : Int := match stripAddrCvt t with
      | .app2 (.shr _) _ _ => if 0 ≤ s && s ≤ 16 then ((1 : Int) <<< s.toNat) else 0
      | _ => s
    if divVal > 0 then
      let hi := ((ntid : Int) + divVal - 1) / divVal
      some (ceilPow2Int hi false)
    else none
  | .app2 (.ibin .and _) _ (.const m) =>
    if 0 ≤ m && (((m.toNat + 1) &&& m.toNat) == 0) then some (m + 1) else none
  | .app2 (.zbin .emod _) _ (.const m) =>
    if m > 0 && ((m.toNat &&& (m.toNat - 1)) == 0) then some m else none
  | _ => none

/-- Check whether `t` is provably a multiple of `p` (`p > 0`). -/
private def isKnownMultipleOf (p : Int) (t : SymTerm) : Bool :=
  if p ≤ 1 then true
  else
    match stripAddrCvt t with
    | .const c => c % p == 0
    | .app2 (.mulWide _) _ (.const c) | .app2 (.mulWide _) (.const c) _
    | .app2 (.ibin .mulLo _) _ (.const c) | .app2 (.ibin .mulLo _) (.const c) _
    | .app2 (.zbin .mul _) _ (.const c) | .app2 (.zbin .mul _) (.const c) _ => c % p == 0
    | .app2 (.shl _) _ (.const sh) => 0 ≤ sh && sh ≤ 16 && (((1 : Int) <<< sh.toNat) % p == 0)
    | _ => false

/-- Check whether `(x + y) | c` has pairwise disjoint bit ranges (`x` multiple of `P_hi`,
    `0 ≤ y < P_lo`, `0 ≤ c < P_hi`, and `c % P_lo = 0`), e.g. `(128 * ctaidX + tid / 16) | 16`. -/
private def isBitSliceDisjointConst (ntid : Nat) (sumTerm : SymTerm) (c : Int) : Bool :=
  if c ≤ 0 then false
  else
    let checkPair (hiPart loPart : SymTerm) : Bool :=
      match knownTightUpperPow2 ntid loPart with
      | some pLo =>
        if c % pLo == 0 then
          let pHi := ceilPow2Int c true
          isKnownMultipleOf pHi hiPart
        else false
      | none => false
    match stripAddrCvt sumTerm with
    | .app2 (.zbin .add _) a b | .app2 (.ibin .add _) a b =>
      checkPair a b || checkPair b a
    | _ => false

/-- Check whether `t` is provably in `[0, 2^31)` (non-negative 32-bit thread/CTA index), so
    NVCC's signed-division sign-correction `(t >> 31)` is identically `0`! -/
private def isNonNegSmallThreadExpr (t : SymTerm) : Bool :=
  match stripAddrCvt t with
  | .var .tid | .var (.sreg .tidX) | .var (.sreg .laneid) => true
  | .app2 (.zbin .add _) (.app2 (.zbin .mul _) (.app2 (.zbin .ediv _) (.var .tid) (.const _)) (.const _)) (.var (.bound _)) => true
  | _ => false

/-- Normalize index expressions:
    1. Disjoint bitwise OR `(a * M) | b` → `(a * M) + b` whenever `M % P = 0` and `0 ≤ b < P`,
       plus bit-slice disjoint `(x + y) | c` → `(x + y) + c`.
    2. NVCC non-negative signed-division sign-correction `((t >> 31) >> k) + t` → `t`.
    3. Logical right/left shifts by small constant `x >> s` → `x / 2^s`, `x << s` → `x * 2^s`.
    4. Strip integer width conversions (`cvt`). -/
private partial def normalizeIndexExpr (ntid : Nat) (t : SymTerm) : SymTerm :=
  match stripAddrCvt t with
  | .app2 (.shr _) a (.const 31) =>
    if isNonNegSmallThreadExpr a then .const 0
    else SymTerm.mk2 (.shr ⟨.s, .w32⟩) (normalizeIndexExpr ntid a) (.const 31)
  | .app2 (.shr _) a (.const s) =>
    let a' := normalizeIndexExpr ntid a
    if a' == .const 0 then .const 0
    else if 1 ≤ s && s ≤ 16 then SymTerm.mk2 (.zbin .ediv .int) a' (.const ((1 : Int) <<< s.toNat))
    else if s == 0 then a'
    else SymTerm.mk2 (.shr ⟨.u, .w32⟩) a' (.const s)
  | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
    let a' := normalizeIndexExpr ntid a
    let b' := normalizeIndexExpr ntid b
    if a' == .const 0 then b'
    else if b' == .const 0 then a'
    else SymTerm.mk2 (.zbin .add .int) a' b'
  | .app2 (.ibin .or _) a b =>
    let a' := normalizeIndexExpr ntid a
    let b' := normalizeIndexExpr ntid b
    match a', b' with
    | x, .const c =>
      let xBelowC := match knownTightUpperPow2 ntid x with | some p => c % p == 0 | none => false
      if isKnownMultipleOf (ceilPow2Int c true) x || isBitSliceDisjointConst ntid x c || xBelowC then
        SymTerm.mk2 (.zbin .add .int) x (.const c)
      else SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
    | .const c, x =>
      let xBelowC := match knownTightUpperPow2 ntid x with | some p => c % p == 0 | none => false
      if isKnownMultipleOf (ceilPow2Int c true) x || isBitSliceDisjointConst ntid x c || xBelowC then
        SymTerm.mk2 (.zbin .add .int) x (.const c)
      else SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
    | _, _ =>
      match knownTightUpperPow2 ntid b' with
      | some p =>
        if isKnownMultipleOf p a' then SymTerm.mk2 (.zbin .add .int) a' b'
        else
          match knownTightUpperPow2 ntid a' with
          | some p2 =>
            if isKnownMultipleOf p2 b' then SymTerm.mk2 (.zbin .add .int) b' a'
            else SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
          | none => SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
      | none =>
        match knownTightUpperPow2 ntid a' with
        | some p2 =>
          if isKnownMultipleOf p2 b' then SymTerm.mk2 (.zbin .add .int) b' a'
          else SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
        | none => SymTerm.mk2 (.ibin .or ⟨.b, .w64⟩) a' b'
  | .app2 (.shl _) a (.const s) =>
    let a' := normalizeIndexExpr ntid a
    if 1 ≤ s && s ≤ 16 then SymTerm.mk2 (.zbin .mul .int) a' (.const ((1 : Int) <<< s.toNat))
    else if s == 0 then a'
    else SymTerm.mk2 (.shl ⟨.b, .w64⟩) a' (.const s)
  | .app2 (.ibin .sub _) a b | .app2 (.zbin .sub _) a b =>
    SymTerm.mk2 (.zbin .sub .int) (normalizeIndexExpr ntid a) (normalizeIndexExpr ntid b)
  | .app2 (.mulWide _) a b | .app2 (.ibin .mulLo _) a b | .app2 (.zbin .mul _) a b =>
    SymTerm.mk2 (.zbin .mul .int) (normalizeIndexExpr ntid a) (normalizeIndexExpr ntid b)
  | .app2 f a b => SymTerm.mk2 f (normalizeIndexExpr ntid a) (normalizeIndexExpr ntid b)
  | .app1 f a => SymTerm.mk1 f (normalizeIndexExpr ntid a)
  | .app3 f a b c => SymTerm.mk3 f (normalizeIndexExpr ntid a) (normalizeIndexExpr ntid b) (normalizeIndexExpr ntid c)
  | other => other

/-- Decompose a 4D strided element offset according to `strideOffs` (3 strided dims + 1 unit-stride dim).
    Returns the 4 coordinates in spec tensor index order `[c0, c1, c2, c3]`. -/
private def decompose4DStrided (strideOffs : List (Option Nat)) (ntid : Nat) (elemOff : SymTerm) :
    Option (List SymTerm) :=
  let matchMul (sOff : Nat) (t : SymTerm) : Option SymTerm :=
    match stripAddrCvt t with
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      if isParamAtOffset sOff a then some (normalizeIndexExpr ntid b)
      else if isParamAtOffset sOff b then some (normalizeIndexExpr ntid a)
      else none
    | _ => none
  let parts := flattenAddTerms elemOff
  let stridedParams := strideOffs.filterMap id
  let matchedAll := stridedParams.all fun sOff => (parts.findSome? (matchMul sOff)).isSome
  if !matchedAll then none
  else
    let rem := parts.filter fun p => stridedParams.all fun sOff => (matchMul sOff p).isNone
    let unitCoord : SymTerm := match rem with
      | [] => .const 0
      | [r] => normalizeIndexExpr ntid r
      | r0 :: rs =>
        normalizeIndexExpr ntid (rs.foldl (fun acc x => SymTerm.mk2 (.zbin .add .int) acc x) r0)
    let coords := strideOffs.map fun sOff? =>
      match sOff? with
      | some sOff => (parts.findSome? (matchMul sOff)).getD (.const 0)
      | none => unitCoord
    some coords

/-- Check whether `t` matches a `StrideAtom` (`.param off` or `.alignedParam off A` as `(p + (A-1)) & -A`). -/
private def matchesStrideAtom (sa : StrideAtom) (t : SymTerm) : Bool :=
  match sa, stripAddrCvt t with
  | .param off, .var (.param o _) => o == off
  | .alignedParam off aVal, .app2 (.ibin .and _) sumT (.const mask) =>
    let isAlignMask := mask == -aVal || mask == 4294967296 - aVal
    if !isAlignMask then false
    else
      match stripAddrCvt sumT with
      | .app2 (.ibin .add _) p (.const k) | .app2 (.zbin .add _) p (.const k)
      | .app2 (.ibin .add _) (.const k) p | .app2 (.zbin .add _) (.const k) p =>
        k == aVal - 1 && isParamAtOffset off p
      | _ => false
  | _, _ => false

/-- Try to factor out `sa` from a multiplicative term `t`, returning the quotient term if divisible. -/
private partial def factorTermByStrideAtom (sa : StrideAtom) (t : SymTerm) : Option SymTerm :=
  match sa with
  | .const c =>
    if c ≤ 1 then some (stripAddrCvt t)
    else
      match stripAddrCvt t with
      | .const k => if k % c == 0 then some (.const (k / c)) else none
      | .app2 (.mulWide _) a (.const k) | .app2 (.ibin .mulLo _) a (.const k) | .app2 (.zbin .mul _) a (.const k)
      | .app2 (.mulWide _) (.const k) a | .app2 (.ibin .mulLo _) (.const k) a | .app2 (.zbin .mul _) (.const k) a =>
        if k == c then some (stripAddrCvt a)
        else if k % c == 0 then some (SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt a) (.const (k / c)))
        else none
      | .app2 (.shl _) a (.const sh) =>
        if 0 ≤ sh && sh ≤ 16 then
          let f : Int := (1 : Int) <<< sh.toNat
          if f == c then some (stripAddrCvt a)
          else if f % c == 0 then some (SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt a) (.const (f / c)))
          else none
        else none
      | .app2 (.mulWide _) a b | .app2 (.ibin .mulLo _) a b | .app2 (.zbin .mul _) a b =>
        match factorTermByStrideAtom sa a with
        | some a' => some (SymTerm.mk2 (.zbin .mul .int) a' (stripAddrCvt b))
        | none => (factorTermByStrideAtom sa b).map fun b' => SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt a) b'
      | _ => none
  | .param _ | .alignedParam _ _ =>
    if matchesStrideAtom sa t then some (.const 1)
    else
      match stripAddrCvt t with
      | .app2 (.mulWide _) a b | .app2 (.ibin .mulLo _) a b | .app2 (.zbin .mul _) a b =>
        if matchesStrideAtom sa a then some (stripAddrCvt b)
        else if matchesStrideAtom sa b then some (stripAddrCvt a)
        else
          match factorTermByStrideAtom sa a with
          | some a' => some (SymTerm.mk2 (.zbin .mul .int) a' (stripAddrCvt b))
          | none => (factorTermByStrideAtom sa b).map fun b' => SymTerm.mk2 (.zbin .mul .int) (stripAddrCvt a) b'
      | _ => none

/-- Split an additive offset `elemOff = q * sa + r` using `factorTermByStrideAtom`. -/
private def splitByStrideAtom (sa : StrideAtom) (elemOff : SymTerm) : Option (SymTerm × SymTerm) :=
  let parts := flattenAddTerms elemOff
  let qParts := parts.filterMap (factorTermByStrideAtom sa)
  if qParts.isEmpty then none
  else
    let rParts := parts.filter fun p => (factorTermByStrideAtom sa p).isNone
    let sumList (xs : List SymTerm) : SymTerm := match xs with
      | [] => .const 0
      | x :: rest => rest.foldl (fun acc y => SymTerm.mk2 (.zbin .add .int) acc y) x
    some (sumList qParts, sumList rParts)

/-- Generic nested 3D layout decomposition for `((d0 * S1 + d1) * S2 + d2)` with arbitrary `dimOrder`.
    Returns the 3 coordinates in spec tensor index order `[c0, c1, c2]` only when BOTH strides factor cleanly
    (and `d2` contains no unresolved `.tid * L` producer linear offset). -/
private def decomposeNested3D (lay : ResolvedLayoutNested3D) (ntid : Nat) (elemOff : SymTerm) :
    Option (List SymTerm) := do
  let (q, d2) ← splitByStrideAtom lay.innerStride elemOff
  let (d0, d1) ← splitByStrideAtom lay.outerStride q
  let vals := [normalizeIndexExpr ntid d0, normalizeIndexExpr ntid d1, normalizeIndexExpr ntid d2]
  -- Reject incomplete pre-transpose decomposition if a `.const` inner stride left `tid * k` in remainder
  match lay.innerStride with
  | .const c =>
    if c > 1 then
      let hasUnresolvedTidMul := (flattenAddTerms d2).any fun p =>
        match stripAddrCvt p with
        | .app2 (.mulWide _) a (.const _) | .app2 (.ibin .mulLo _) a (.const _) | .app2 (.zbin .mul _) a (.const _)
        | .app2 (.mulWide _) (.const _) a | .app2 (.ibin .mulLo _) (.const _) a | .app2 (.zbin .mul _) (.const _) a =>
          match stripAddrCvt a with | .var .tid | .var (.sreg .tidX) => true | _ => false
        | _ => false
      if hasUnresolvedTidMul then none
      else
        match lay.dimOrder with
        | [p0, p1, p2] =>
          let mut out : Array SymTerm := #[.const 0, .const 0, .const 0]
          out := out.set! p0 (vals[0]!)
          out := out.set! p1 (vals[1]!)
          out := out.set! p2 (vals[2]!)
          some out.toList
        | _ => none
    else none
  | _ =>
    match lay.dimOrder with
    | [p0, p1, p2] =>
      let mut out : Array SymTerm := #[.const 0, .const 0, .const 0]
      out := out.set! p0 (vals[0]!)
      out := out.set! p1 (vals[1]!)
      out := out.set! p2 (vals[2]!)
      some out.toList
    | _ => none

/-- Lift a global load address `addr` into `Fn1.specElem "input.<field>" ty idxList`
    using 4D/3D/2D/1D strided layouts automatically derived from `OfficialSpecInfo` (`ResolvedSpecMeta`). -/
def liftGlobalReadToSpecElem (bindings : List SpecVarBinding)
    (inputItems : List (Nat × String × String × Bool))
    (specMeta : ResolvedSpecMeta) (addr : SymTerm) (ntid : Nat := 256) : Option SymTerm := do
  let (baseOff, byteOff) ← extractParamBaseOffset addr
  -- Check spec-derived 4D, 3D, 2D, and 1D layouts from `Layout.inputs` + `binding`
  if let some l4 := specMeta.findLayout4D baseOff then
    let elemOff := divideByteOffset byteOff l4.elemBytes
    if let some coords := decompose4DStrided l4.strideOffs ntid elemOff then
      let elemTy : SpecElemTy := if l4.isFloat then .real else .int
      let fieldNm := if l4.fieldName.startsWith "input." then l4.fieldName else s!"input.{l4.fieldName}"
      let idxList := coords.foldr (fun c acc => SymTerm.mk2 .idxCons c acc) (.const 0)
      return SymTerm.mk1 (.specElem fieldNm elemTy) idxList
  if let some lN3 := specMeta.findLayoutNested3D baseOff then
    let elemOff := divideByteOffset byteOff lN3.elemBytes
    match decomposeNested3D lN3 ntid elemOff with
    | some coords =>
      let elemTy : SpecElemTy := if lN3.isFloat then .real else .int
      let fieldNm := if lN3.fieldName.startsWith "input." then lN3.fieldName else s!"input.{lN3.fieldName}"
      let idxList := coords.foldr (fun c acc => SymTerm.mk2 .idxCons c acc) (.const 0)
      return SymTerm.mk1 (.specElem fieldNm elemTy) idxList
    | none =>
      -- Keep un-lifted (preserving `initCell w addr`) so shared-memory 2D-tile Epoch Push-Pull can unify first!
      none
  if let some l3 := specMeta.findLayout3D baseOff then
    let elemOff := divideByteOffset byteOff l3.elemBytes
    if let some (bIdx, hIdx, iIdx) := decompose3DStrided l3.strideHOff l3.strideBOff elemOff then
      let elemTy : SpecElemTy := if l3.isFloat then .real else .int
      let fieldNm := if l3.fieldName.startsWith "input." then l3.fieldName else s!"input.{l3.fieldName}"
      let idxList := SymTerm.mk2 .idxCons (normalizeIndexExpr ntid bIdx)
        (SymTerm.mk2 .idxCons (normalizeIndexExpr ntid hIdx)
          (SymTerm.mk2 .idxCons (normalizeIndexExpr ntid iIdx) (.const 0)))
      return SymTerm.mk1 (.specElem fieldNm elemTy) idxList
  if let some l2 := specMeta.findLayout2D baseOff then
    let elemOff := divideByteOffset byteOff l2.elemBytes
    if let some (row, col) := decompose2DStrided l2.stride0Off elemOff then
      let elemTy : SpecElemTy := if l2.isFloat then .real else .int
      let fieldNm := if l2.fieldName.startsWith "input." then l2.fieldName else s!"input.{l2.fieldName}"
      let (i0, i1) := if l2.colFirst then (col, row) else (row, col)
      let idxList := SymTerm.mk2 .idxCons i0 (SymTerm.mk2 .idxCons i1 (.const 0))
      return SymTerm.mk1 (.specElem fieldNm elemTy) idxList
  if let some l1 := specMeta.findLayout1D baseOff then
    let elemOff := divideByteOffset byteOff l1.elemBytes
    let elemTy : SpecElemTy := if l1.isFloat then .real else .int
    let fieldNm := if l1.fieldName.startsWith "input." then l1.fieldName else s!"input.{l1.fieldName}"
    let idxList := SymTerm.mk2 .idxCons elemOff (.const 0)
    return SymTerm.mk1 (.specElem fieldNm elemTy) idxList
  let b ← bindings.find? (fun x => x.isPointer && x.totalOffset == baseOff)
  let fieldName :=
    match inputItems.find? (fun (_, _, varNm, _) => varNm == b.srcVar) with
    | some (_, fld, _, _) => s!"input.{fld}"
    | none => s!"input.{b.srcVar}"
  let elemOff := divideByteOffset byteOff b.elemBytes
  let elemTy : SpecElemTy := if b.isFloat then .real else .int
  -- Auto-detect 2D layout from `<srcVar>.stride[0]` in `bindings`
  if let some sb0 := bindings.find? (fun x => x.srcVar == s!"{b.srcVar}.stride[0]") then
    if let some (row, col) := decompose2DStrided sb0.totalOffset elemOff then
      let idxList := SymTerm.mk2 .idxCons col (SymTerm.mk2 .idxCons row (.const 0))
      return SymTerm.mk1 (.specElem fieldName elemTy) idxList
  let idxList := SymTerm.mk2 .idxCons elemOff (.const 0)
  some (SymTerm.mk1 (.specElem fieldName elemTy) idxList)

private unsafe def ceTermPtrAddrImpl (t : SymTerm) : USize :=
  ptrAddrUnsafe t

@[implemented_by ceTermPtrAddrImpl]
private def ceTermPtrAddr (_ : SymTerm) : USize := 0

/-- Substitute `Var.tid` everywhere in `t` with `repl` (O(|V|) pointer-memoized on shared DAGs). -/
private def substTid (repl : SymTerm) (t : SymTerm) : SymTerm :=
  let rec go (f : Nat) (cur : SymTerm) : StateM (Std.HashMap USize SymTerm) SymTerm := do
    match f with
    | 0 => return cur
    | f' + 1 =>
      let key := ceTermPtrAddr cur
      if let some cached := (← get)[key]? then return cached
      let res ← match cur with
        | .var .tid | .var (.sreg .tidX) => pure repl
        | .app1 fn a => do
          let a' ← go f' a
          pure (if symTermFastEq a' a then cur else SymTerm.mk1 fn a')
        | .app2 fn a b => do
          let a' ← go f' a
          let b' ← go f' b
          pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 fn a' b')
        | .app3 fn a b c => do
          let a' ← go f' a
          let b' ← go f' b
          let c' ← go f' c
          pure (if symTermFastEq a' a && symTermFastEq b' b && symTermFastEq c' c then cur
                else match fn with | .selp => .app3 .selp a' b' c' | _ => SymTerm.mk3 fn a' b' c')
        | _ => pure cur
      modify (·.insert key res)
      return res
  ((go 64 t).run {}).1

/-- Replace lane-index expressions (`tid % 32` / `tid & 31` / `sreg.laneid`) with `repl` (O(|V|) memoized). -/
private def substLaneExpr (repl : SymTerm) (t : SymTerm) : SymTerm :=
  let rec go (f : Nat) (cur : SymTerm) : StateM (Std.HashMap USize SymTerm) SymTerm := do
    match f with
    | 0 => return cur
    | f' + 1 =>
      let key := ceTermPtrAddr cur
      if let some cached := (← get)[key]? then return cached
      let res ← match cur with
        | .var (.sreg .laneid) => pure repl
        | .app2 (.zbin .emod _) (.var .tid) (.const 32) => pure repl
        | .app2 (.zbin .emod _) (.var (.sreg .tidX)) (.const 32) => pure repl
        | .app2 (.ibin .rem _) (.var .tid) (.const 32) => pure repl
        | .app2 (.ibin .rem _) (.var (.sreg .tidX)) (.const 32) => pure repl
        | .app2 (.ibin .and _) (.var .tid) (.const 31) => pure repl
        | .app2 (.ibin .and _) (.var (.sreg .tidX)) (.const 31) => pure repl
        | .app1 fn a => do
          let a' ← go f' a
          pure (if symTermFastEq a' a then cur else SymTerm.mk1 fn a')
        | .app2 fn a b => do
          let a' ← go f' a
          let b' ← go f' b
          pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 fn a' b')
        | .app3 fn a b c => do
          let a' ← go f' a
          let b' ← go f' b
          let c' ← go f' c
          pure (if symTermFastEq a' a && symTermFastEq b' b && symTermFastEq c' c then cur
                else match fn with | .selp => .app3 .selp a' b' c' | _ => SymTerm.mk3 fn a' b' c')
        | _ => pure cur
      modify (·.insert key res)
      return res
  ((go 64 t).run {}).1

/-- Detect whether `t` is a lane-guarded zero-padded value `(lane > K - 1 ? 0 : body)`
    or `(lane ≥ K ? 0 : body)` or `(lane < K ? body : 0)`, returning `(K, body)`. -/
private def matchLaneGuardZero (t : SymTerm) : Option (Int × SymTerm) :=
  let isLane (e : SymTerm) : Bool :=
    match stripAddrCvt e with
    | .var (.sreg .laneid) => true
    | .app2 (.zbin .emod _) (.var .tid) (.const 32) => true
    | .app2 (.zbin .emod _) (.var (.sreg .tidX)) (.const 32) => true
    | .app2 (.ibin .and _) (.var .tid) (.const 31) => true
    | .app2 (.ibin .and _) (.var (.sreg .tidX)) (.const 31) => true
    | .app2 (.ibin .rem _) (.var .tid) (.const 32) => true
    | _ => false
  match t with
  | .app3 .selp (.app2 (.setp .gt _) lhs (.const k)) (.const 0) body
  | .app3 .selp (.app2 (.zcmp .gt) lhs (.const k)) (.const 0) body =>
    if isLane lhs && 0 ≤ k && k < 31 then some (k + 1, body) else none
  | .app3 .selp (.app2 (.setp .ge _) lhs (.const k)) (.const 0) body
  | .app3 .selp (.app2 (.zcmp .ge) lhs (.const k)) (.const 0) body =>
    if isLane lhs && 1 ≤ k && k ≤ 32 then some (k, body) else none
  | .app3 .selp (.app2 (.setp .lt _) lhs (.const k)) body (.const 0)
  | .app3 .selp (.app2 (.zcmp .lt) lhs (.const k)) body (.const 0) =>
    if isLane lhs && 1 ≤ k && k ≤ 32 then some (k, body) else none
  | .app3 .selp (.app1 .pnot (.app2 (.setp .lt _) lhs (.const k))) (.const 0) body =>
    if isLane lhs && 1 ≤ k && k ≤ 32 then some (k, body) else none
  | _ => none

/-- Check whether `t` is a thread-0 / warp-0 guard wrapper `((tid >> 5) ≠ 0 ? 0 : inner)`
    or `(tid ≠ 0 ? 0 : inner)` and unwrap `inner` when active writer is `tid = 0`. -/
private def unwrapWriterGuardIfTid0 (tidEq0 : Bool) : SymTerm → SymTerm
  | .app3 .selp (.app2 (.setp .ne _) lhs (.const 0)) (.const 0) body =>
    if !tidEq0 then .app3 .selp (.app2 (.setp .ne ⟨.b, .w32⟩) lhs (.const 0)) (.const 0) body
    else
      match stripAddrCvt lhs with
      | .var .tid | .var (.sreg .tidX)
      | .app2 (.shr _) (.var .tid) (.const _)
      | .app2 (.shr _) (.var (.sreg .tidX)) (.const _)
      | .app2 (.zbin .ediv _) (.var .tid) (.const _) => unwrapWriterGuardIfTid0 true body
      | _ => .app3 .selp (.app2 (.setp .ne ⟨.b, .w32⟩) lhs (.const 0)) (.const 0) body
  | .app1 f a => SymTerm.mk1 f (unwrapWriterGuardIfTid0 tidEq0 a)
  | t => t

/-- Flatten a nested 2-level `(warp ∈ [0, W), lane ∈ [0, 32))` sum into a single CTA sum
    `j ∈ [0, 32 * W)` whenever `inner` references `j_w * 32 + j_l`! -/
private def tryFlattenWarpLaneSum (wDepth lDepth : Nat) (nWarps : Int) (inner : SymTerm) : Option SymTerm :=
  let jw : SymTerm := .var (.bound wDepth)
  let jl : SymTerm := .var (.bound lDepth)
  let combo1 := SymTerm.mk2 (.zbin .add .int) (SymTerm.mk2 (.zbin .mul .int) jw (.const 32)) jl
  let combo2 := SymTerm.mk2 (.zbin .add .int) jl (SymTerm.mk2 (.zbin .mul .int) jw (.const 32))
  let combo3 := SymTerm.mk2 (.ibin .add ⟨.s, .w32⟩) (SymTerm.mk2 (.ibin .mulLo ⟨.s, .w32⟩) jw (.const 32)) jl
  let flatVar : SymTerm := .var (.bound wDepth)
  let replaced := (inner.replaceSubterm combo1 flatVar).replaceSubterm combo2 flatVar |>.replaceSubterm combo3 flatVar
  -- Verify neither `jw` nor `jl` escaped outside the combined `(jw * 32 + jl)` index!
  if !(replaced.mentions (· == .bound lDepth)) then
    some (SymTerm.mk3 (.reduce .radd wDepth) (.const 0) (.const (32 * nWarps)) replaced)
  else none

/-- Simplify modular/shift idioms after substituting `tid := (tid / W) * W + bound depth`
    for a power-of-2 sub-warp width `W = 2^k` (`0 ≤ bound depth < W`):
    - `((tid / W) * W + j_d) / W` → `tid / W`
    - `((tid / W) * W + j_d) >> k` → `tid / W`
    - `(((tid / W) * W + j_d) << sh) & ((W - 1) * 2^sh)` → `j_d * 2^sh`
    - `((tid / W) * W + j_d) & (W - 1)` or `% W` → `j_d`. -/
private def simplifySubWarpTid (w : Int) (depth : Nat) (tidRepl : SymTerm) (t : SymTerm) : SymTerm :=
  let jv : SymTerm := .var (.bound depth)
  let groupExpr : SymTerm := SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const w)
  let alignedBase : SymTerm := SymTerm.mk2 (.zbin .mul .int) groupExpr (.const w)
  let rec go (f : Nat) (cur : SymTerm) : StateM (Std.HashMap USize SymTerm) SymTerm := do
    match f with
    | 0 => return cur
    | f' + 1 =>
      let key := ceTermPtrAddr cur
      if let some cached := (← get)[key]? then return cached
      let res ← match cur with
        | .app2 (.shr _) a (.const 31) =>
          if symTermFastEq a tidRepl || a == .var .tid then pure (.const 0)
          else do pure (SymTerm.mk2 (.shr ⟨.s, .w32⟩) (← go f' a) (.const 31))
        | .app2 (.shr _) a (.const sh) => do
          let a' ← go f' a
          if a' == .const 0 then pure (.const 0)
          else if symTermFastEq a' tidRepl && 0 ≤ sh && sh ≤ 6 && ((1 : Int) <<< sh.toNat) == w then pure groupExpr
          else pure (SymTerm.mk2 (.shr ⟨.u, .w32⟩) a' (.const sh))
        | .app2 (.zbin .ediv _) a (.const d) => do
          let a' ← go f' a
          if symTermFastEq a' tidRepl && d == w then pure groupExpr
          else pure (SymTerm.mk2 (.zbin .ediv .int) a' (.const d))
        | .app2 (.ibin .add ty) a b => do
          let a' ← go f' a; let b' ← go f' b
          if a' == .const 0 then pure b'
          else if b' == .const 0 then pure a'
          else pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 (.ibin .add ty) a' b')
        | .app2 (.zbin .add ty) a b => do
          let a' ← go f' a; let b' ← go f' b
          if a' == .const 0 then pure b'
          else if b' == .const 0 then pure a'
          else pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 (.zbin .add ty) a' b')
        | .app2 (.ibin .sub ty) a b => do
          let a' ← go f' a; let b' ← go f' b
          if symTermFastEq a' tidRepl && symTermFastEq b' alignedBase then pure jv
          else pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 (.ibin .sub ty) a' b')
        | .app2 (.zbin .sub ty) a b => do
          let a' ← go f' a; let b' ← go f' b
          if symTermFastEq a' tidRepl && symTermFastEq b' alignedBase then pure jv
          else pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 (.zbin .sub ty) a' b')
        | .app2 (.ibin .and _) (.app2 (.shl _) a (.const sh)) (.const mask) => do
          if symTermFastEq a tidRepl && 0 ≤ sh && sh ≤ 6 && mask == (w - 1) * ((1 : Int) <<< sh.toNat) then
            let scale : Int := (1 : Int) <<< sh.toNat
            pure (if scale == 1 then jv else SymTerm.mk2 (.zbin .mul .int) jv (.const scale))
          else do pure (SymTerm.mk2 (.ibin .and ⟨.b, .w32⟩) (← go f' (SymTerm.mk2 (.shl ⟨.b, .w32⟩) a (.const sh))) (.const mask))
        | .app2 (.ibin .and _) (.app2 (.zbin .mul _) a (.const scale)) (.const mask) => do
          if symTermFastEq a tidRepl && scale > 0 && mask == (w - 1) * scale then
            pure (if scale == 1 then jv else SymTerm.mk2 (.zbin .mul .int) jv (.const scale))
          else do pure (SymTerm.mk2 (.ibin .and ⟨.b, .w32⟩) (← go f' (SymTerm.mk2 (.zbin .mul .int) a (.const scale))) (.const mask))
        | .app2 (.ibin .and _) (.app2 (.zbin .mul _) (.const scale) a) (.const mask) => do
          if symTermFastEq a tidRepl && scale > 0 && mask == (w - 1) * scale then
            pure (if scale == 1 then jv else SymTerm.mk2 (.zbin .mul .int) jv (.const scale))
          else do pure (SymTerm.mk2 (.ibin .and ⟨.b, .w32⟩) (← go f' (SymTerm.mk2 (.zbin .mul .int) (.const scale) a)) (.const mask))
        | .app2 (.ibin .and _) a (.const mask) => do
          let a' ← go f' a
          if symTermFastEq a' tidRepl && mask == w - 1 then pure jv
          else if symTermFastEq a' tidRepl && (mask == 4294967296 - w || mask == -w) then pure alignedBase
          else pure (SymTerm.mk2 (.ibin .and ⟨.b, .w32⟩) a' (.const mask))
        | .app2 (.zbin .emod _) a (.const m) => do
          let a' ← go f' a
          if symTermFastEq a' tidRepl && m == w then pure jv
          else pure (SymTerm.mk2 (.zbin .emod .int) a' (.const m))
        | .app2 (.shl ty) a (.const sh) => do
          let a' ← go f' a
          if symTermFastEq a' jv && 1 ≤ sh && sh ≤ 6 then pure (SymTerm.mk2 (.zbin .mul .int) jv (.const ((1 : Int) <<< sh.toNat)))
          else pure (SymTerm.mk2 (.shl ty) a' (.const sh))
        | .app1 fn a => do
          let a' ← go f' a
          pure (if symTermFastEq a' a then cur else SymTerm.mk1 fn a')
        | .app2 fn a b => do
          let a' ← go f' a; let b' ← go f' b
          pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 fn a' b')
        | .app3 fn a b c => do
          let a' ← go f' a; let b' ← go f' b; let c' ← go f' c
          pure (if symTermFastEq a' a && symTermFastEq b' b && symTermFastEq c' c then cur
                else match fn with | .selp => .app3 .selp a' b' c' | _ => SymTerm.mk3 fn a' b' c')
        | _ => pure cur
      modify (·.insert key res)
      return res
  ((go 64 t).run {}).1

/-- Determine the exact sub-warp butterfly reduction width `W = 2^k` (`k ∈ 1..5`) covered by `deltas`. -/
private def butterflyWidth? (deltas : List Int) : Option Int :=
  if [16, 8, 4, 2, 1].all (deltas.contains ·) then some 32
  else if [8, 4, 2, 1].all (deltas.contains ·) && !deltas.contains 16 then some 16
  else if [4, 2, 1].all (deltas.contains ·) && !deltas.contains 8 && !deltas.contains 16 then some 8
  else if [2, 1].all (deltas.contains ·) && !deltas.contains 4 && !deltas.contains 8 && !deltas.contains 16 then some 4
  else if deltas == [1] then some 2
  else none

/-- Generically fold any power-of-2 XOR warp/sub-warp butterfly reduction (`shfl.sync.bfly` with
    contiguous deltas `{1, 2, ..., W/2}` for `W ∈ {2, 4, 8, 16, 32}` in any order) recorded in
    `shflBfly` into a closed `Fn3.reduce`. -/
private def foldShflButterfly (depth : Nat)
    (shflBfly : Std.HashMap Nat (SymTerm × Int)) (t : SymTerm) (fuel : Nat := 32) : SymTerm :=
  if shflBfly.isEmpty then t else
  match fuel with
  | 0 => t
  | fuel' + 1 =>
  -- Unwind associative binary reduction chains `op(op(...(base, memRead s1), ...), memRead sk)`
  let rec unwind (cur : SymTerm) (wantOp : Option RedOp) (seenDeltas : List Int) (uf : Nat) :
      Option (RedOp × SymTerm × List Int) :=
    match uf with
    | 0 => none
    | uf' + 1 =>
    let step (op : RedOp) (a b : SymTerm) : Option (RedOp × SymTerm × List Int) :=
      if wantOp.isSome && wantOp != some op then none
      else
        let tryPair (accTerm readTerm : SymTerm) : Option (RedOp × SymTerm × List Int) :=
          match readTerm with
          | .var (.memRead site 0) =>
            match shflBfly.get? site with
            | some (src, delta) =>
              if src == accTerm && (delta == 16 || delta == 8 || delta == 4 || delta == 2 || delta == 1) then
                match unwind accTerm (some op) (delta :: seenDeltas) uf' with
                | some res => some res
                | none => some (op, accTerm, delta :: seenDeltas)
              else none
            | none => none
          | _ => none
        tryPair a b <|> tryPair b a
    match cur with
    | .app2 (.fbin .add _ _) a b => step .radd a b
    | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b => step .iadd a b
    | .app2 (.fbin .max _ _) a b => step .rmax a b
    | .app2 (.ibin .max _) a b | .app2 (.zbin .max _) a b => step .imax a b
    | _ => none
  match unwind t none [] 12 with
  | some (op, base0, deltas) =>
    match butterflyWidth? deltas with
    | some 32 =>
      let base := foldShflButterfly (depth + 1) shflBfly base0 fuel'
      match matchLaneGuardZero base with
      | some (nWarps, body) =>
        let bodyW := substLaneExpr (.var (.bound depth)) body
        match bodyW with
        | .app3 (.reduce .radd lDepth) (.const 0) (.const 32) inner =>
          if op == .radd then
            (tryFlattenWarpLaneSum depth lDepth nWarps inner).getD
              (SymTerm.mk3 (.reduce op depth) (.const 0) (.const nWarps) bodyW)
          else SymTerm.mk3 (.reduce op depth) (.const 0) (.const nWarps) bodyW
        | _ => SymTerm.mk3 (.reduce op depth) (.const 0) (.const nWarps) bodyW
      | none =>
        let warpExpr := SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const 32)
        let tidRepl := SymTerm.mk2 (.zbin .add .int)
          (SymTerm.mk2 (.zbin .mul .int) warpExpr (.const 32)) (.var (.bound depth))
        let bodyL := simplifySubWarpTid 32 depth tidRepl (substTid tidRepl base)
        SymTerm.mk3 (.reduce op depth) (.const 0) (.const 32) bodyL
    | some w =>
      let base := foldShflButterfly (depth + 1) shflBfly base0 fuel'
      let grpExpr := SymTerm.mk2 (.zbin .ediv .int) (.var .tid) (.const w)
      let tidRepl := SymTerm.mk2 (.zbin .add .int)
        (SymTerm.mk2 (.zbin .mul .int) grpExpr (.const w)) (.var (.bound depth))
      let bodyL := simplifySubWarpTid w depth tidRepl (substTid tidRepl base)
      SymTerm.mk3 (.reduce op depth) (.const 0) (.const w) bodyL
    | none =>
      match t with
      | .app1 f a => SymTerm.mk1 f (foldShflButterfly depth shflBfly a fuel')
      | .app2 f a b => SymTerm.mk2 f (foldShflButterfly depth shflBfly a fuel') (foldShflButterfly depth shflBfly b fuel')
      | .app3 f a b c => SymTerm.mk3 f (foldShflButterfly depth shflBfly a fuel') (foldShflButterfly depth shflBfly b fuel') (foldShflButterfly depth shflBfly c fuel')
      | _ => t
  | none =>
    match t with
    | .app1 f a => SymTerm.mk1 f (foldShflButterfly depth shflBfly a fuel')
    | .app2 f a b => SymTerm.mk2 f (foldShflButterfly depth shflBfly a fuel') (foldShflButterfly depth shflBfly b fuel')
    | .app3 f a b c => SymTerm.mk3 f (foldShflButterfly depth shflBfly a fuel') (foldShflButterfly depth shflBfly b fuel') (foldShflButterfly depth shflBfly c fuel')
    | _ => t

/-- Mutable state for inline closed-form forward symbolic execution. -/
private structure CEState where
  regs          : SymRegs
  epoch         : Nat := 0
  loopDepth     : Nat := 0
  nextEvId      : Nat := 0
  epochWrites   : List EpochWrite := []
  resolvedReads : List EpochReadMatch := []
  globalReads   : Std.HashMap (Nat × Nat) SymTerm := {}
  shflBfly      : Std.HashMap Nat (SymTerm × Int) := {}
  tmaTiles      : List (SymTerm × SymTerm × List SymTerm) := []
  tmemTiles     : List (SymTerm × SymTerm) := []
  closedLoops   : List ClosedLoop := []
  globalWrites  : List ClosedGlobalWrite := []

/-- Extract `(baseGlobalAddr, extraByteOffset)` from a (possibly nested) `.lo`/`.hi` unpack
    OR NVCC IEEE-754 BF16→FP32 bit-unpack (`x << 16` = low half `+0`, `x & 0xFFFF0000` = high half `+2`)
    of a global load (`Var.globalLoad`, `Var.memRead`, or `Fn1.initCell`). -/
private partial def extractPackedGlobalAddr (globalReads : Std.HashMap (Nat × Nat) SymTerm) :
    SymTerm → Option (SymTerm × Int)
  | .var (.globalLoad site lane _) | .var (.memRead site lane) =>
    (globalReads.get? (site, lane)).map (·, 0)
  | .app1 (.initCell _) addr => some (addr, 0)
  | .app1 (.lo _) x => extractPackedGlobalAddr globalReads x
  | .app1 (.hi p) x =>
    (extractPackedGlobalAddr globalReads x).map fun (addr, delta) =>
      (addr, delta + (p.part.bytes : Int))
  | .app2 (.shl _) x (.const 16) =>
    extractPackedGlobalAddr globalReads x
  | .app2 (.ibin .and _) x (.const m) =>
    if m == -65536 || m == 4294901760 then
      (extractPackedGlobalAddr globalReads x).map fun (addr, delta) => (addr, delta + 2)
    else none
  | _ => none

/-- Lift all recorded `Var.globalLoad` / `Var.memRead`, packed `.lo`/`.hi` unpacks,
    `Fn1.initCell w addr`, and scalar input `.param` occurrences inside `t` to `Fn1.specElem`
    using `bindings` & `specMeta`. Memoized by pointer address (`O(|V|)` on arbitrary shared DAGs!). -/
def liftTermGlobalLoads (bindings : List SpecVarBinding)
    (inputItems : List (Nat × String × String × Bool))
    (specMeta : ResolvedSpecMeta)
    (globalReads : Std.HashMap (Nat × Nat) SymTerm) (t : SymTerm) (ntid : Nat := 256)
    (fuel : Nat := 64) : SymTerm :=
  let rec go (f : Nat) (cur : SymTerm) : StateM (Std.HashMap USize SymTerm) SymTerm := do
    match f with
    | 0 => return cur
    | f' + 1 =>
      let key := ceTermPtrAddr cur
      if let some cached := (← get)[key]? then
        return cached
      let res : SymTerm ←
        match cur with
        | .const z => pure (.const z)
        | .unknown => pure .unknown
        | .var v =>
          match v with
          | .globalLoad site lane w =>
            match globalReads.get? (site, lane) with
            | some addr => do
              let addr' ← go f' addr
              pure ((liftGlobalReadToSpecElem bindings inputItems specMeta addr' ntid).getD (SymTerm.mk1 (.initCell w) addr'))
            | none => pure (.var v)
          | .memRead site lane =>
            match globalReads.get? (site, lane) with
            | some addr => do
              let addr' ← go f' addr
              match liftGlobalReadToSpecElem bindings inputItems specMeta addr' ntid with
              | some lifted => pure lifted
              | none =>
                match extractParamBaseOffset addr' with
                | some (baseOff, _) =>
                  match specMeta.findLayoutNested3D baseOff with
                  | some lN3 =>
                    let w : Width := match lN3.elemBytes with | 1 => .w8 | 2 => .w16 | 8 => .w64 | _ => .w32
                    pure (SymTerm.mk1 (.initCell w) addr')
                  | none => pure (.var v)
                | none => pure (.var v)
            | none => pure (.var v)
          | .param off _ =>
            match bindings.find? (fun b => !b.isPointer && b.totalOffset == off) with
            | some b =>
              match inputItems.find? (fun (_, _, varNm, hasLay) => !hasLay && varNm == b.srcVar) with
              | some (_, fld, _, _) =>
                let ty : SpecElemTy := if b.isFloat then .real else .int
                pure (SymTerm.mk1 (.specElem s!"input.{fld}" ty) (.const 0))
              | none => pure (.var v)
            | none => pure (.var v)
          | _ => pure (.var v)
        | .app1 (.initCell w) addr => do
          let addr' ← go f' addr
          pure ((liftGlobalReadToSpecElem bindings inputItems specMeta addr' ntid).getD (SymTerm.mk1 (.initCell w) addr'))
        | tPack@(.app1 (.lo p) inner) | tPack@(.app1 (.hi p) inner) => do
          let isHi := match tPack with | .app1 (.hi _) _ => true | _ => false
          match inner with
          | .app3 .selp cond a b =>
            let wrap (x : SymTerm) : SymTerm :=
              match x with
              | .var (.initReg _ _) => x
              | _ => if isHi then SymTerm.mk1 (.hi p) x else SymTerm.mk1 (.lo p) x
            go f' (.app3 .selp cond (wrap a) (wrap b))
          | _ =>
            match extractPackedGlobalAddr globalReads tPack with
            | some (baseA, byteDelta) =>
              let ba ← go f' baseA
              let fullAddr := if byteDelta == 0 then ba
                else SymTerm.mk2 (.zbin .add .int) ba (.const byteDelta)
              match liftGlobalReadToSpecElem bindings inputItems specMeta fullAddr ntid with
              | some lifted => pure lifted
              | none =>
                let a' ← go f' inner
                pure (if symTermFastEq a' inner then tPack else if isHi then SymTerm.mk1 (.hi p) a' else SymTerm.mk1 (.lo p) a')
            | none =>
              let a' ← go f' inner
              pure (if symTermFastEq a' inner then tPack else if isHi then SymTerm.mk1 (.hi p) a' else SymTerm.mk1 (.lo p) a')
        | tShl@(.app2 (.shl ty) inner (.const 16)) => do
          match inner with
          | .app3 .selp cond a b =>
            let wrap (x : SymTerm) : SymTerm :=
              match x with
              | .const 0 | .var (.initReg _ _) => x
              | _ => SymTerm.mk2 (.shl ty) x (.const 16)
            go f' (.app3 .selp cond (wrap a) (wrap b))
          | _ =>
            match extractPackedGlobalAddr globalReads tShl with
            | some (baseA, byteDelta) =>
              let ba ← go f' baseA
              let fullAddr := if byteDelta == 0 then ba
                else SymTerm.mk2 (.zbin .add .int) ba (.const byteDelta)
              match liftGlobalReadToSpecElem bindings inputItems specMeta fullAddr ntid with
              | some lifted => pure lifted
              | none =>
                let i' ← go f' inner
                pure (if symTermFastEq i' inner then tShl else SymTerm.mk2 (.shl ty) i' (.const 16))
            | none =>
              let i' ← go f' inner
              pure (if symTermFastEq i' inner then tShl else SymTerm.mk2 (.shl ty) i' (.const 16))
        | tAnd@(.app2 (.ibin .and ty) inner (.const m)) => do
          if m == -65536 || m == 4294901760 then
            match inner with
            | .app3 .selp cond a b =>
              let wrap (x : SymTerm) : SymTerm :=
                match x with
                | .const 0 | .var (.initReg _ _) => x
                | _ => SymTerm.mk2 (.ibin .and ty) x (.const m)
              go f' (.app3 .selp cond (wrap a) (wrap b))
            | _ =>
              match extractPackedGlobalAddr globalReads tAnd with
              | some (baseA, byteDelta) =>
                let ba ← go f' baseA
                let fullAddr := if byteDelta == 0 then ba
                  else SymTerm.mk2 (.zbin .add .int) ba (.const byteDelta)
                match liftGlobalReadToSpecElem bindings inputItems specMeta fullAddr ntid with
                | some lifted => pure lifted
                | none =>
                  let i' ← go f' inner
                  pure (if symTermFastEq i' inner then tAnd else SymTerm.mk2 (.ibin .and ty) i' (.const m))
              | none =>
                let i' ← go f' inner
                pure (if symTermFastEq i' inner then tAnd else SymTerm.mk2 (.ibin .and ty) i' (.const m))
          else
            let i' ← go f' inner
            pure (if symTermFastEq i' inner then tAnd else SymTerm.mk2 (.ibin .and ty) i' (.const m))
        | .app1 fn a => do
          let a' ← go f' a
          pure (if symTermFastEq a' a then cur else SymTerm.mk1 fn a')
        | .app2 fn a b => do
          let a' ← go f' a
          let b' ← go f' b
          pure (if symTermFastEq a' a && symTermFastEq b' b then cur else SymTerm.mk2 fn a' b')
        | .app3 fn a b c => do
          let a' ← go f' a
          let b' ← go f' b
          let c' ← go f' c
          pure (if symTermFastEq a' a && symTermFastEq b' b && symTermFastEq c' c then cur
                else match fn with | .selp => .app3 .selp a' b' c' | _ => SymTerm.mk3 fn a' b' c')
      modify (·.insert key res)
      return res
  ((go fuel t).run {}).1

/-- Extract multi-dimensional logical output coordinates `[c0, c1, ...]` from a global store
    address `gw.addr` using `specMeta` (nested 3D / strided 3D / 4D layouts). -/
def extractWriteCoords (gw : ClosedGlobalWrite) (specMeta : ResolvedSpecMeta := .empty)
    (ntid : Nat := 256) : List SymTerm :=
  match extractParamBaseOffset gw.addr with
  | none => []
  | some (baseOff, byteOff) =>
    if let some lN3 := specMeta.findLayoutNested3D baseOff then
      let elemOff := divideByteOffset byteOff lN3.elemBytes
      (decomposeNested3D lN3 ntid elemOff).getD []
    else []

/-- Extract the logical output element index from a global store address `gw.addr` using
    `specMeta` (3D/2D/1D spec layouts) or `bindings` (1D layout). -/
def extractWriteElemIndex (bindings : List SpecVarBinding) (gw : ClosedGlobalWrite)
    (specMeta : ResolvedSpecMeta := .empty) (ntid : Nat := 256) : Option SymTerm := do
  let (baseOff, byteOff) ← extractParamBaseOffset gw.addr
  if let some l3 := specMeta.findLayout3D baseOff then
    let elemOff := divideByteOffset byteOff l3.elemBytes
    if let some (_, _, iIdx) := decompose3DStrided l3.strideHOff l3.strideBOff elemOff then
      return normalizeIndexExpr ntid iIdx
  let b ← bindings.find? (fun x => x.isPointer && x.totalOffset == baseOff)
  some (normalizeIndexExpr ntid (divideByteOffset byteOff b.elemBytes))

private def isFloatStoreType (t : ITy) : Bool :=
  t.basic == .f

/-- Exact `SymRegs` `RegKey` (`tyCode (.bits w), d.idx`) of the destination of a `.ld` instruction. -/
private def ldDstRegKey? (i : Instr) : Option RegKey :=
  match i with
  | .ld _ _ w d _ => some (tyCode (.bits w), d.idx)
  | _ => none

/-- Walk `Stmt` forward with inline loop closing, barrier-epoch shared resolution,
    warp-butterfly folding, and 1D/2D/3D/4D global load/store lifting. -/
private partial def execClosedStmt (L : Launch Unit) (ntid : Nat)
    (bindings : List SpecVarBinding) (inputItems : List (Nat × String × String × Bool))
    (specMeta : ResolvedSpecMeta) (pathGuard : SymTerm) (st : CEState) : Stmt → CEState
  | .skip => st
  | .instr gi =>
    let g := match gi.guard with
      | none => pathGuard
      | some ig => ceConjoinGuard pathGuard (st.regs.guard ig)
    let stepped := SymRegs.step L st.regs gi.instr gi.site (lanes := true) (strong := gi.strong)
    let regs0 := match gi.guard with
      | none => stepped
      | some ig =>
        match st.regs.guard ig with
        | .const 1 => stepped
        | .const 0 => st.regs
        | cond => fastMergeRegs cond stepped st.regs
    match gi.instr with
    | .ld .global _ _ _ addr =>
      let gAddr := st.regs.addr addr
      { st with
        regs := regs0
        globalReads := st.globalReads.insert (gi.site, 0) gAddr
        nextEvId := st.nextEvId + 1 }
    | .ldv .global _ w ds addr =>
      let baseA := st.regs.addr addr
      let eb : Int := w.bytes
      let gr' := ds.zipIdx.foldl (init := st.globalReads) fun mp (_, j) =>
        let aJ := if j == 0 then baseA else SymTerm.mk2 (.zbin .add .int) baseA (.const (j * eb))
        mp.insert (gi.site, j) aJ
      { st with
        regs := regs0
        globalReads := gr'
        nextEvId := st.nextEvId + 1 }
    | .shfl .bfly _ _ a b c m =>
      let shfl' :=
        match st.regs.opnd b, st.regs.opnd c, st.regs.opnd m with
        | .const delta, .const 31, .const mask =>
          if mask == 4294967295 || mask == -1 then st.shflBfly.insert gi.site (st.regs.opnd a, delta)
          else st.shflBfly
        | _, _, _ => st.shflBfly
      { st with regs := regs0, shflBfly := shfl', nextEvId := st.nextEvId + 1 }
    | .ld .shared t _ _ addr =>
      let rAddr := st.regs.addr addr
      let cands := st.epochWrites.filter fun w => w.epoch < st.epoch
      let best? := cands.foldl (init := (none : Option (EpochWrite × SymTerm × String))) fun acc w =>
        match unifyEpochAddr w.addr rAddr w.val with
        | none => acc
        | some (v, tag) =>
          match acc with
          | none => some (w, v, tag)
          | some (prevW, _, _) => if w.epoch ≥ prevW.epoch then some (w, v, tag) else acc
      let bestFinal? := best? <|> unifyEpoch2DTile cands rAddr t.width.bytes
      match bestFinal?, ldDstRegKey? gi.instr with
      | some (w, v, tag), some rk =>
        let m : EpochReadMatch := {
          readEventId := st.nextEvId, readSite := gi.site, readEpoch := st.epoch,
          writeEventId := w.eventId, writeSite := w.site, writeEpoch := w.epoch,
          resolvedVal := v, unifiedVia := tag
        }
        let regs1 := { regs0 with map := regs0.map.insert rk v }
        { st with
          regs := regs1
          resolvedReads := st.resolvedReads ++ [m]
          nextEvId := st.nextEvId + 1 }
      | _, _ =>
        let _ := t
        { st with regs := regs0, nextEvId := st.nextEvId + 1 }
    | .st .shared t _ addr src =>
      let wAddr := st.regs.addr addr
      let liftedSrc := liftTermGlobalLoads bindings inputItems specMeta st.globalReads (st.regs.opnd src) ntid
      let liftedShfl := st.shflBfly.fold (init := ({} : Std.HashMap Nat (SymTerm × Int))) fun mp k (s, d) =>
        mp.insert k (liftTermGlobalLoads bindings inputItems specMeta st.globalReads s ntid, d)
      let wVal := foldWarpReduce32 (st.loopDepth + 1) (foldShflButterfly (st.loopDepth + 1) liftedShfl liftedSrc)
      let ew : EpochWrite := {
        eventId := st.nextEvId, site := gi.site, groupId := 0,
        epoch := st.epoch, space := .shared, addr := wAddr, bytes := t.width.bytes,
        guard := g, val := wVal
      }
      { st with
        regs := regs0
        epochWrites := st.epochWrites ++ [ew]
        nextEvId := st.nextEvId + 1 }
    | .st .global t _ addr src =>
      let wAddr := st.regs.addr addr
      let raw0 := liftTermGlobalLoads bindings inputItems specMeta st.globalReads (st.regs.opnd src) ntid
      let liftedShfl := st.shflBfly.fold (init := ({} : Std.HashMap Nat (SymTerm × Int))) fun mp k (s, d) =>
        mp.insert k (liftTermGlobalLoads bindings inputItems specMeta st.globalReads s ntid, d)
      -- Depth 0 for outer CTA/warp reduction so inner loop's `bound 1` doesn't collide with outer `bound 0`!
      let folded0 := foldShflButterfly 0 liftedShfl raw0
      let tid0 := g.render.contains "tid"
      let rawV := unwrapWriterGuardIfTid0 tid0 (foldWarpReduce32 0 folded0)
      let liftedV := liftTermGlobalLoads bindings inputItems specMeta st.globalReads rawV ntid
      let gw : ClosedGlobalWrite := {
        site := gi.site, guard := g, addr := wAddr,
        baseParamOff := (extractParamBaseOffset wAddr).map (·.1),
        rawVal := rawV, liftedVal := liftedV,
        bytes := t.width.bytes, isFloat := isFloatStoreType t
      }
      { st with
        regs := regs0
        globalWrites := st.globalWrites ++ [gw]
        nextEvId := st.nextEvId + 1 }
    | .stv .global t w addr srcs =>
      let baseA := st.regs.addr addr
      let baseP := (extractParamBaseOffset baseA).map (·.1)
      let eb : Int := w.bytes
      let gws := srcs.zipIdx.map fun (src, j) =>
        let aJ := if j == 0 then baseA else SymTerm.mk2 (.zbin .add .int) baseA (.const (j * eb))
        let raw0 := foldShflButterfly 0 st.shflBfly (st.regs.opnd src)
        let rawV := foldWarpReduce32 0 raw0
        let liftedV := liftTermGlobalLoads bindings inputItems specMeta st.globalReads rawV ntid
        { site := gi.site, guard := g, addr := aJ, baseParamOff := baseP,
          rawVal := rawV, liftedVal := liftedV,
          bytes := w.bytes, isFloat := isFloatStoreType t : ClosedGlobalWrite }
      { st with
        regs := regs0
        globalWrites := st.globalWrites ++ gws
        nextEvId := st.nextEvId + 1 }
    | .stmatrix _ srcs w addr =>
      let wAddr := st.regs.addr addr
      let newEws := srcs.zipIdx.map fun (r, j) =>
        let rVal := st.regs.opnd (.reg r)
        let aJ := if j == 0 then wAddr else SymTerm.mk2 (.zbin .add .int) wAddr (.const (j * w.bytes))
        { eventId := st.nextEvId + j, site := gi.site, groupId := 0,
          epoch := st.epoch, space := .shared, addr := aJ, bytes := w.bytes,
          guard := g, val := rVal : EpochWrite }
      { st with
        regs := regs0
        epochWrites := st.epochWrites ++ newEws
        nextEvId := st.nextEvId + max 1 srcs.length }
    | .tmaLoad dst tmap coords _ _ _ _ =>
      let dAddr := st.regs.addr dst
      let tDesc := st.regs.opnd tmap
      let cVals := coords.map st.regs.opnd
      { st with
        regs := regs0
        tmaTiles := st.tmaTiles ++ [(dAddr, tDesc, cVals)]
        nextEvId := st.nextEvId + 1 }
    | .tmaStore tmap _ _ _ =>
      let tDesc := st.regs.opnd tmap
      -- A shared address match alone does not identify a TMA element. The
      -- store also needs the element layout and a visible last writer.
      let gw : ClosedGlobalWrite := {
        site := gi.site, guard := g, addr := .unknown,
        baseParamOff := (extractParamBaseOffset tDesc).map (·.1),
        rawVal := .unknown, liftedVal := .unknown,
        bytes := 16, isFloat := true, unresolvedCollective := true
      }
      { st with
        regs := regs0
        globalWrites := st.globalWrites ++ [gw]
        nextEvId := st.nextEvId + 1 }
    | .tcMma _ _ d _ bDesc _ _ _ _ _ =>
      let dAddr := st.regs.addr d
      let bVal := st.regs.opnd bDesc
      let prev := match st.tmemTiles.reverse.find? (fun (a, _) => symTermFastEq a dAddr) with
        | some (_, v) => v
        | none => .const 0
      let accTerm := SymTerm.mk2 .mmaAcc prev bVal
      { st with
        regs := regs0
        tmemTiles := st.tmemTiles ++ [(dAddr, accTerm)]
        nextEvId := st.nextEvId + 1 }
    | .tcLd _ ds taddr _ =>
      let tA := st.regs.addr taddr
      let regs1 :=
        match st.tmemTiles.reverse.find? (fun (a, _) => symTermFastEq a tA) <|> st.tmemTiles.reverse.head? with
        | some (_, tileVal) =>
          let mp := ds.foldl (init := regs0.map) fun m r =>
            m.insert (tyCode (.bits .w32), r.idx) tileVal
          { regs0 with map := mp }
        | none => regs0
      { st with regs := regs1, nextEvId := st.nextEvId + 1 }
    | .bar true _ _ | .mbarTryWaitParity _ _ _ | .wgmmaWait _ | .cpAsyncWait _ | .cpAsyncWaitAll | .tcWait _ | .clusterWait =>
      { st with regs := regs0, epoch := st.epoch + 1, nextEvId := st.nextEvId + 1 }
    | _ =>
      { st with regs := regs0, nextEvId := st.nextEvId + 1 }
  | .seq s₁ s₂ =>
    let mid := execClosedStmt L ntid bindings inputItems specMeta pathGuard st s₁
    execClosedStmt L ntid bindings inputItems specMeta pathGuard mid s₂
  | .ite c s₁ s₂ =>
    let cond := st.regs.guard c
    if cond == .const 1 then
      execClosedStmt L ntid bindings inputItems specMeta pathGuard st s₁
    else if cond == .const 0 then
      execClosedStmt L ntid bindings inputItems specMeta pathGuard st s₂
    else
      let stT := execClosedStmt L ntid bindings inputItems specMeta (ceConjoinGuard pathGuard cond) st s₁
      let stF := execClosedStmt L ntid bindings inputItems specMeta (ceConjoinGuard pathGuard (ceNegateGuard cond))
        { st with nextEvId := stT.nextEvId, globalReads := stT.globalReads, shflBfly := stT.shflBfly } s₂
      let newWritesT := stT.globalWrites.drop st.globalWrites.length
      let newWritesF := stF.globalWrites.drop st.globalWrites.length
      let newEpochW := stT.epochWrites.drop st.epochWrites.length ++ stF.epochWrites.drop st.epochWrites.length
      let newResolved := stT.resolvedReads.drop st.resolvedReads.length ++ stF.resolvedReads.drop st.resolvedReads.length
      let newLoops := stT.closedLoops.drop st.closedLoops.length ++ stF.closedLoops.drop st.closedLoops.length
      let newTma := stT.tmaTiles.drop st.tmaTiles.length ++ stF.tmaTiles.drop st.tmaTiles.length
      let newTmem := stT.tmemTiles.drop st.tmemTiles.length ++ stF.tmemTiles.drop st.tmemTiles.length
      { st with
        regs := fastMergeRegs cond stT.regs stF.regs
        epoch := max stT.epoch stF.epoch
        nextEvId := max stT.nextEvId stF.nextEvId
        epochWrites := st.epochWrites ++ newEpochW
        resolvedReads := st.resolvedReads ++ newResolved
        globalReads := stF.globalReads
        shflBfly := stF.shflBfly
        tmaTiles := st.tmaTiles ++ newTma
        tmemTiles := st.tmemTiles ++ newTmem
        closedLoops := st.closedLoops ++ newLoops
        globalWrites := st.globalWrites ++ newWritesT ++ newWritesF }
  | .doWhile body c =>
    let headerSite := ceFirstSite body
    -- Use `bound (st.loopDepth + 2)` for inner loops so outer cross-warp (`bound 0`) and
    -- warp (`bound 1`) butterfly reductions never collide with loop induction variables!
    let iterDepth := st.loopDepth + 2
    let bodyOut := execClosedStmt L ntid bindings inputItems specMeta pathGuard
      { st with loopDepth := iterDepth } body
    let stub : LoopSummaryStub := {
      groupId := 0
      headerSite := headerSite
      condGuard := c
      bodyEvents := []
      entryRegs := st.regs
      stepRegs := bodyOut.regs
      exitCond := bodyOut.regs.guard c
    }
    let cl := closeLoopStub stub iterDepth
    -- Close Tensor-Core MMA (`wgmma` / `mma.sync`) loop-carried accumulators into `Fn2.mmaAcc init (reduce .msum ...)`
    let mmaClosed := closeMmaLoopStub stub iterDepth cl.counters cl.tripCount
    let closedMapWithMma := mmaClosed.foldl (init := cl.closedRegs.map) fun mp m =>
      mp.insert m.regKey m.closedTerm
    -- Parameterize every global read address recorded inside the loop by `Var.bound iterDepth`,
    -- and immediately lift in-loop global reads inside `cl.closedRegs` so `tid` is explicit
    -- before any downstream warp-butterfly or shared-memory epoch unification!
    let paramGlobalReads := bodyOut.globalReads.toList.foldl (init := st.globalReads) fun mp (k, addr) =>
      if st.globalReads.contains k then mp
      else mp.insert k (parameterizeBodyByIter iterDepth cl.counters addr)
    let liftedClosedMap := closedMapWithMma.fold (init := ({} : Std.HashMap RegKey SymTerm)) fun mp rk v =>
      mp.insert rk (liftTermGlobalLoads bindings inputItems specMeta paramGlobalReads v ntid)
    let liftedClosedRegs : SymRegs := { cl.closedRegs with map := liftedClosedMap }
    { bodyOut with
      regs := liftedClosedRegs
      loopDepth := st.loopDepth
      globalReads := paramGlobalReads
      closedLoops := bodyOut.closedLoops ++ [cl] }

/-- Run generic closed-form forward symbolic execution on a kernel `AnalysisCtx` and optional
    `OfficialSpecInfo` (deriving all tensor layouts automatically from `Layout` + `binding`). -/
def runClosedKernel (ctx : TensorLean.IR.AnalysisCtx)
    (specInfo : Option OfficialSpecInfo := none) : ClosedExecResult :=
  let L := ctx.defaultLaunch
  let bindings := (specInfo.map resolveSpecVarBindings).getD []
  let inputItems := (specInfo.map (·.inputVarItems)).getD []
  let specMeta := (specInfo.map deriveSpecMeta).getD .empty
  let initSt : CEState := { regs := SymRegs.atLaunch L }
  let fin := execClosedStmt L ctx.blockShape.size bindings inputItems specMeta (.const 1) initSt ctx.stmt
  { writes := fin.globalWrites
    closedLoops := fin.closedLoops
    epochWrites := fin.epochWrites
    resolvedReads := fin.resolvedReads
    finalRegs := fin.regs
    tmaTileCount := fin.tmaTiles.length
    tmemTileCount := fin.tmemTiles.length }

end TensorLean.Exec
