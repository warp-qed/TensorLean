import Std.Data.HashMap
import Std.Data.HashSet
import PtxSem.Symbolic.SymTerm
import PtxSem.Semantics.Syntax
import Reconstruct.DlfDrf.CertCore

/-!
# Lean 4 Syntax & Bitvector Emitter for `SymTerm` (`TensorLean.Cert.TermEmit`)

Provides two clean emitters used by all automatic certificate generators:
1. `emitSymTerm`: renders any `PtxSem.Symbolic.SymTerm` into valid Lean 4 source syntax
   (matching `PtxSem.Symbolic.SymTerm.*` constructors, for `Concrete.lean` / `Summary.lean`).
2. `compileTidNatExpr` & `evalTidNat`: compiles pure `(tid, part)`-dependent 32-bit/64-bit
   `SymTerm` addresses and guards into executable Lean `Nat → Nat → Nat` / `Nat → Nat → Bool`
   expressions compatible with `Reconstruct.DlfDrf.buildThreadPartPairs` & `disjoint_of_sideTables`.
-/

namespace TensorLean.Cert

open PtxSem.Semantics PtxSem.Symbolic PtxSem.Symbolic.Reconstruct.DlfDrf

/-! ## 1. Pretty-Printing `SymTerm` as Lean 4 AST Expressions -/

def emitBasic : Basic → String
  | .u => "Basic.u" | .s => "Basic.s" | .b => "Basic.b" | .f => "Basic.f"

def emitWidth : Width → String
  | .w8 => "Width.w8" | .w16 => "Width.w16" | .w32 => "Width.w32"
  | .w64 => "Width.w64" | .w128 => "Width.w128"

def emitITy (t : ITy) : String :=
  s!"\{ basic := {emitBasic t.basic}, width := {emitWidth t.width} }"

def emitFTy : FTy → String
  | .f16 => "FTy.f16" | .bf16 => "FTy.bf16" | .f32 => "FTy.f32" | .f64 => "FTy.f64"
  | .f16x2 => "FTy.f16x2" | .bf16x2 => "FTy.bf16x2" | .f32x2 => "FTy.f32x2"

private def singleLineRepr {α : Type} [Repr α] (a : α) : String :=
  (reprStr a).replace "\n" " "

def emitSReg (s : SReg) : String :=
  match s with
  | .tidX => "SReg.tidX" | .tidY => "SReg.tidY" | .tidZ => "SReg.tidZ"
  | .ntidX => "SReg.ntidX" | .ntidY => "SReg.ntidY" | .ntidZ => "SReg.ntidZ"
  | .ctaidX => "SReg.ctaidX" | .ctaidY => "SReg.ctaidY" | .ctaidZ => "SReg.ctaidZ"
  | .nctaidX => "SReg.nctaidX" | .nctaidY => "SReg.nctaidY" | .nctaidZ => "SReg.nctaidZ"
  | .laneid => "SReg.laneid"
  | _ => singleLineRepr s

def emitIBin : IBin → String
  | .add => "IBin.add" | .sub => "IBin.sub" | .mulLo => "IBin.mulLo" | .mulHi => "IBin.mulHi"
  | .div => "IBin.div" | .rem => "IBin.rem" | .min => "IBin.min" | .max => "IBin.max"
  | .maxRelu => "IBin.maxRelu"
  | .and => "IBin.and" | .or => "IBin.or" | .xor => "IBin.xor"

def emitIUn : IUn → String
  | .neg => "IUn.neg" | .abs => "IUn.abs" | .not => "IUn.not"

def emitCmp : Cmp → String
  | .eq => "Cmp.eq" | .ne => "Cmp.ne" | .lt => "Cmp.lt" | .le => "Cmp.le"
  | .gt => "Cmp.gt" | .ge => "Cmp.ge" | .num => "Cmp.num" | .nan => "Cmp.nan"

def emitPBin : PBin → String
  | .and => "PBin.and" | .or => "PBin.or" | .xor => "PBin.xor"

def emitPackTy : PackTy → String
  | .b32 => "PackTy.b32" | .b64 => "PackTy.b64" | .b128 => "PackTy.b128"

def emitVar : Var → String
  | .tid => "Var.tid"
  | .iter d => s!"Var.iter {d}"
  | .iterStart d c i => s!"Var.iterStart {d} {c} {i}"
  | .param off w => s!"Var.param {off} ({emitWidth w})"
  | .sreg s => s!"Var.sreg ({emitSReg s})"
  | .tmapBytes a => s!"Var.tmapBytes {a}"
  | .globalLoad s p w => s!"Var.globalLoad {s} {p} ({emitWidth w})"
  | .initCell a w => s!"Var.initCell ({a}) ({emitWidth w})"
  | .sharedLoad s p w => s!"Var.sharedLoad {s} {p} ({emitWidth w})"
  | .warpValue s p m => s!"Var.warpValue {s} {p} {m}"
  | .memRead s p => s!"Var.memRead {s} {p}"
  | .initReg c i => s!"Var.initReg {c} {i}"
  | .outIndex k => s!"Var.outIndex {k}"
  | .bound k => s!"Var.bound {k}"
  | .sharedWindowHigh => "Var.sharedWindowHigh"
  | v => singleLineRepr v

def emitRUn : RUn → String
  | .ofInt => "RUn.ofInt" | .neg => "RUn.neg" | .abs => "RUn.abs"
  | .exp => "RUn.exp" | .log => "RUn.log" | .sqrt => "RUn.sqrt"
  | .tanh => "RUn.tanh" | .pow n => s!"RUn.pow {n}"
  | .negInf => "RUn.negInf" | .posInf => "RUn.posInf" | .pi => "RUn.pi"

def emitRBin : RBin → String
  | .add => "RBin.add" | .sub => "RBin.sub" | .mul => "RBin.mul" | .div => "RBin.div"
  | .max => "RBin.max" | .min => "RBin.min"

def emitZBin : ZBin → String
  | .add => "ZBin.add" | .sub => "ZBin.sub" | .mul => "ZBin.mul"
  | .ediv => "ZBin.ediv" | .emod => "ZBin.emod" | .tdiv => "ZBin.tdiv" | .tmod => "ZBin.tmod"
  | .max => "ZBin.max" | .min => "ZBin.min" | .pow => "ZBin.pow"

def emitZTy : ZTy → String
  | .int => "ZTy.int" | .nat => "ZTy.nat"

def emitSpecElemTy : SpecElemTy → String
  | .int => "SpecElemTy.int" | .nat => "SpecElemTy.nat"
  | .bool => "SpecElemTy.bool" | .real => "SpecElemTy.real"
  | .extReal => "SpecElemTy.extReal" | .upperExtReal => "SpecElemTy.upperExtReal"
  | .fin n => s!"SpecElemTy.fin {n}" | .finOf s => s!"SpecElemTy.finOf {reprStr s}"

def emitRedOp : RedOp → String
  | .iadd => "RedOp.iadd" | .imul => "RedOp.imul" | .imax => "RedOp.imax" | .imin => "RedOp.imin"
  | .and => "RedOp.and" | .or => "RedOp.or" | .radd => "RedOp.radd" | .rmul => "RedOp.rmul"
  | .rmax => "RedOp.rmax" | .rmin => "RedOp.rmin" | .msum => "RedOp.msum"

def emitFn1 : Fn1 → String
  | .iun op t => s!"Fn1.iun ({emitIUn op}) ({emitITy t})"
  | .popc t => s!"Fn1.popc ({emitITy t})"
  | .cvt ss st sd dt dw => s!"Fn1.cvt {ss} ({emitWidth st}) {sd} ({emitWidth dt}) ({emitWidth dw})"
  | .lo p => s!"Fn1.lo ({emitPackTy p})"
  | .hi p => s!"Fn1.hi ({emitPackTy p})"
  | .pnot => "Fn1.pnot"
  | .initCell w => s!"Fn1.initCell ({emitWidth w})"
  | .initShared w => s!"Fn1.initShared ({emitWidth w})"
  | .real u => s!"Fn1.real ({emitRUn u})"
  | .specElem nm ty => s!"Fn1.specElem {reprStr nm} ({emitSpecElemTy ty})"
  | f => singleLineRepr f

def emitFn2 : Fn2 → String
  | .ibin op t => s!"Fn2.ibin ({emitIBin op}) ({emitITy t})"
  | .shl t => s!"Fn2.shl ({emitITy t})"
  | .shr t => s!"Fn2.shr ({emitITy t})"
  | .mulWide t => s!"Fn2.mulWide ({emitITy t})"
  | .setp c t => s!"Fn2.setp ({emitCmp c}) ({emitITy t})"
  | .pbin op => s!"Fn2.pbin ({emitPBin op})"
  | .pack p => s!"Fn2.pack ({emitPackTy p})"
  | .addx2 sub => s!"Fn2.addx2 {sub}"
  | .idxCons => "Fn2.idxCons"
  | .real b => s!"Fn2.real ({emitRBin b})"
  | .zbin b ty => s!"Fn2.zbin ({emitZBin b}) ({emitZTy ty})"
  | .zcmp c => s!"Fn2.zcmp ({emitCmp c})"
  | f => singleLineRepr f

def emitFn3 : Fn3 → String
  | .bfe t => s!"Fn3.bfe ({emitITy t})"
  | .madLo t => s!"Fn3.madLo ({emitITy t})"
  | .madWide t => s!"Fn3.madWide ({emitITy t})"
  | .selp => "Fn3.selp"
  | .prmt => "Fn3.prmt"
  | .reduce op k => s!"Fn3.reduce ({emitRedOp op}) {k}"
  | f => singleLineRepr f

private structure DagEmitState where
  seen   : Std.HashMap SymTerm String := {}
  binds  : Array (String × String) := #[]
  nextId : Nat := 0

private partial def emitSymTermDagAux (t : SymTerm) : StateM DagEmitState String := do
  match t with
  | .const z =>
    return if z < 0 then s!"(SymTerm.const ({z}))" else s!"(SymTerm.const {z})"
  | .var v =>
    return s!"(SymTerm.var ({emitVar v}))"
  | .unknown =>
    return "SymTerm.unknown"
  | _ =>
    if let some nm := (← get).seen[t]? then
      return nm
    let rhs ← match t with
      | .app1 f a => do
        let sa ← emitSymTermDagAux a
        pure s!"SymTerm.app1 ({emitFn1 f}) {sa}"
      | .app2 f a b => do
        let sa ← emitSymTermDagAux a
        let sb ← emitSymTermDagAux b
        pure s!"SymTerm.app2 ({emitFn2 f}) {sa} {sb}"
      | .app3 f a b c => do
        let sa ← emitSymTermDagAux a
        let sb ← emitSymTermDagAux b
        let sc ← emitSymTermDagAux c
        pure s!"SymTerm.app3 ({emitFn3 f}) {sa} {sb} {sc}"
      | _ => pure "SymTerm.unknown"
    let st ← get
    let nm := s!"t_{st.nextId}"
    set ({ seen := st.seen.insert t nm, binds := st.binds.push (nm, rhs), nextId := st.nextId + 1 } : DagEmitState)
    return nm

/-- Count unique DAG nodes in a `SymTerm` up to `limit` in O(|V|) time (no exponential tree blowup). -/
def symTermDagSize (t : SymTerm) (limit : Nat := 256) : Nat := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut stack : List SymTerm := [t]
  while !stack.isEmpty && visited.size ≤ limit do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .app1 _ a => stack := a :: stack
        | .app2 _ a b => stack := a :: b :: stack
        | .app3 _ a b c => stack := a :: b :: c :: stack
        | _ => pure ()
  return visited.size

/-- Emit a `SymTerm` as valid, linear-size, CSE `let`-shared Lean 4 source code
    (assuming `open PtxSem.Semantics PtxSem.Symbolic`). Runs in O(|V|) even on deep warp-shuffle DAGs. -/
def emitSymTerm (t : SymTerm) : String :=
  let (root, st) := (emitSymTermDagAux t).run {}
  if st.binds.isEmpty then root
  else
    let lets := st.binds.toList.map fun (nm, rhs) => s!"let {nm} : SymTerm := {rhs}"
    "(" ++ String.intercalate "; " lets ++ s!"; {root})"

/-- Tree-size check (bounded) to avoid emitting giant inline Nat expressions into `by decide`. -/
def symTermTreeSizeCapped (limit : Nat) : SymTerm → Nat
  | .const _ | .var _ | .unknown => 1
  | .app1 _ a =>
    if limit == 0 then 1 else 1 + symTermTreeSizeCapped (limit - 1) a
  | .app2 _ a b =>
    if limit == 0 then 1 else
      let sa := symTermTreeSizeCapped (limit - 1) a
      if sa ≥ limit then limit + 1 else 1 + sa + symTermTreeSizeCapped (limit - 1 - sa) b
  | .app3 _ a b c =>
    if limit == 0 then 1 else
      let sa := symTermTreeSizeCapped (limit - 1) a
      if sa ≥ limit then limit + 1 else
        let sb := symTermTreeSizeCapped (limit - 1 - sa) b
        if sa + sb ≥ limit then limit + 1 else 1 + sa + sb + symTermTreeSizeCapped (limit - 1 - sa - sb) c

/-! ## 2. Compiling Pure `(tid, part)` Bitvector Terms to Lean `Nat` Expressions (`CertCore`) -/

private def maskOfWidth (w : Width) : Nat := (1 <<< w.bits) - 1

/-- O(|V|) DAG-memoized check whether a `SymTerm` depends only on `.tid` / `.sreg .tidX` / constants. -/
def isPureTidTerm (root : SymTerm) : Bool := Id.run do
  let mut visited : Std.HashSet SymTerm := {}
  let mut stack : List SymTerm := [root]
  while !stack.isEmpty do
    match stack with
    | [] => break
    | cur :: rest =>
      stack := rest
      if !visited.contains cur then
        visited := visited.insert cur
        match cur with
        | .const _ | .var .tid | .var (.sreg .tidX) | .var (.sreg .laneid) => pure ()
        | .app1 (.cvt false _ false _ _) a | .app1 .pnot a => stack := a :: stack
        | .app2 (.ibin _ _) a b | .app2 (.shl _) a b | .app2 (.shr _) a b
        | .app2 (.mulWide _) a b | .app2 (.setp _ _) a b | .app2 (.pbin _) a b =>
          stack := a :: b :: stack
        | .app3 (.madLo _) a b c | .app3 .selp c a b =>
          stack := a :: b :: c :: stack
        | _ => return false
  return true

/-- Evaluate a pure `(tid)`-dependent `SymTerm` directly to a `Nat` (mod `2^32`),
    memoized over DAG sharing so deep terms never blow up. -/
private partial def evalPureTidNatMemo (tid : Nat) (t : SymTerm) :
    StateM (Std.HashMap SymTerm (Option Nat)) (Option Nat) := do
  if let some cached := (← get)[t]? then
    return cached
  let res : Option Nat ← match t with
    | .const z => pure (some (Int.toNat (z % (4294967296 : Int))))
    | .var .tid | .var (.sreg .tidX) => pure (some (tid &&& 4294967295))
    | .var (.sreg .laneid) => pure (some (tid % 32))
    | .app1 (.cvt false _ false _ dw) a => do
      match ← evalPureTidNatMemo tid a with
      | some va => pure (some (va &&& maskOfWidth dw))
      | none => pure none
    | .app1 .pnot a => do
      match ← evalPureTidNatMemo tid a with
      | some va => pure (some (if va == 0 then 1 else 0))
      | none => pure none
    | .app2 (.ibin op ty) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb =>
        let m := maskOfWidth ty.width
        let ma := va &&& m
        let mb := vb &&& m
        let r := match op with
          | .add => (ma + mb) &&& m
          | .sub => (ma + (m + 1) - mb) &&& m
          | .mulLo => (ma * mb) &&& m
          | .div => if mb == 0 then 0 else (ma / mb) &&& m
          | .rem => if mb == 0 then 0 else (ma % mb) &&& m
          | .min => min ma mb
          | .max | .maxRelu => max ma mb
          | .and => ma &&& mb
          | .or => ma ||| mb
          | .xor => ma ^^^ mb
          | .mulHi => ((ma * mb) >>> ty.width.bits) &&& m
        pure (some r)
      | _, _ => pure none
    | .app2 (.shl ty) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb => pure (some ((va <<< (vb % 64)) &&& maskOfWidth ty.width))
      | _, _ => pure none
    | .app2 (.shr ty) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb => pure (some ((va &&& maskOfWidth ty.width) >>> (vb % 64)))
      | _, _ => pure none
    | .app2 (.mulWide ty) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb => pure (some ((va * vb) &&& maskOfWidth ty.width.dbl))
      | _, _ => pure none
    | .app2 (.setp c ty) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb =>
        let m := maskOfWidth ty.width
        let ma := va &&& m
        let mb := vb &&& m
        let bres := match c with
          | .eq => ma == mb | .ne => ma != mb | .lt => ma < mb
          | .le => ma ≤ mb | .gt => ma > mb | .ge => ma ≥ mb
          | _ => false
        pure (some (if bres then 1 else 0))
      | _, _ => pure none
    | .app2 (.pbin op) a b => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some va, some vb =>
        let ba := va != 0
        let bb := vb != 0
        let r := match op with | .and => ba && bb | .or => ba || bb | .xor => ba != bb
        pure (some (if r then 1 else 0))
      | _, _ => pure none
    | .app3 (.madLo ty) a b c => do
      match ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b, ← evalPureTidNatMemo tid c with
      | some va, some vb, some vc =>
        let m := maskOfWidth ty.width
        pure (some (((va &&& m) * (vb &&& m) + (vc &&& m)) &&& m))
      | _, _, _ => pure none
    | .app3 .selp c a b => do
      match ← evalPureTidNatMemo tid c, ← evalPureTidNatMemo tid a, ← evalPureTidNatMemo tid b with
      | some vc, some va, some vb => pure (some (if vc != 0 then va else vb))
      | _, _, _ => pure none
    | _ => pure none
  modify (·.insert t res)
  return res

def evalPureTidNat (tid : Nat) (t : SymTerm) : Option Nat :=
  (evalPureTidNatMemo tid t).run' {}

/-- Smart bitmask emission that folds numeric literals and avoids redundant nested `&&& m`. -/
private def smartMask (s : String) (m : Nat) : String :=
  match s.toNat? with
  | some n => s!"{n &&& m}"
  | none =>
    if s == "tid" && m ≥ 4294967295 then "tid"
    else if s == "(tid % 32)" && m ≥ 255 then s
    else if s.endsWith s!" &&& {m})" then s
    else if m == 18446744073709551615 && (s.endsWith " &&& 4294967295)" || s.endsWith " &&& 65535)" || s.endsWith " &&& 255)") then s
    else if m == 4294967295 && (s.endsWith " &&& 65535)" || s.endsWith " &&& 255)") then s
    else s!"({s} &&& {m})"

private def smartShiftAmt (s : String) : String :=
  match s.toNat? with
  | some k => s!"{k % 64}"
  | none => s!"({s} % 64)"

/-- Compile a pure `(tid)`-dependent `SymTerm` into a Lean `Nat` expression in free variable `tid`.
    Guarded by tree-size cap (≤ 48) so huge warp-reduction expressions don't blow up `by decide`. -/
private def emitPureTidNatExprAux : SymTerm → Option String
  | .const z => some s!"{Int.toNat (z % (4294967296 : Int))}"
  | .var .tid | .var (.sreg .tidX) => some "tid"
  | .var (.sreg .laneid) => some "(tid % 32)"
  | .app1 (.cvt false _ false _ dw) a => do
    let sa ← emitPureTidNatExprAux a
    pure (smartMask sa (maskOfWidth dw))
  | .app1 .pnot a => do
    let sa ← emitPureTidNatExprAux a
    pure s!"(if {sa} == 0 then 1 else 0)"
  | .app2 (.ibin op t) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    let m := maskOfWidth t.width
    let ma := smartMask sa m
    let mb := smartMask sb m
    match op with
    | .add => pure (smartMask s!"({ma} + {mb})" m)
    | .sub => pure (smartMask s!"({ma} + {m + 1} - {mb})" m)
    | .mulLo => pure (smartMask s!"({ma} * {mb})" m)
    | .div => pure s!"(if {mb} == 0 then 0 else {smartMask s!"({ma} / {mb})" m})"
    | .rem => pure s!"(if {mb} == 0 then 0 else {smartMask s!"({ma} % {mb})" m})"
    | .min => pure s!"(min {ma} {mb})"
    | .max | .maxRelu => pure s!"(max {ma} {mb})"
    | .and => pure s!"({ma} &&& {mb})"
    | .or => pure s!"({ma} ||| {mb})"
    | .xor => pure s!"({ma} ^^^ {mb})"
    | .mulHi => pure (smartMask s!"(({ma} * {mb}) >>> {t.width.bits})" m)
  | .app2 (.shl t) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    pure (smartMask s!"({sa} <<< {smartShiftAmt sb})" (maskOfWidth t.width))
  | .app2 (.shr t) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    pure s!"({smartMask sa (maskOfWidth t.width)} >>> {smartShiftAmt sb})"
  | .app2 (.mulWide t) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    pure (smartMask s!"({sa} * {sb})" (maskOfWidth t.width.dbl))
  | .app2 (.setp c t) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    let m := maskOfWidth t.width
    let ma := smartMask sa m
    let mb := smartMask sb m
    let cmpStr := match c with
      | .eq => "==" | .ne => "!=" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="
      | _ => "=="
    pure s!"(if {ma} {cmpStr} {mb} then 1 else 0)"
  | .app2 (.pbin op) a b => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    let opStr := match op with | .and => "&&" | .or => "||" | .xor => "!="
    pure s!"(if ({sa} != 0) {opStr} ({sb} != 0) then 1 else 0)"
  | .app3 (.madLo t) a b c => do
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    let sc ← emitPureTidNatExprAux c
    let m := maskOfWidth t.width
    pure (smartMask s!"({smartMask sa m} * {smartMask sb m} + {smartMask sc m})" m)
  | .app3 .selp c a b => do
    let sc ← emitPureTidNatExprAux c
    let sa ← emitPureTidNatExprAux a
    let sb ← emitPureTidNatExprAux b
    pure s!"(if {sc} != 0 then {sa} else {sb})"
  | _ => none

def emitPureTidNatExpr (t : SymTerm) : Option String :=
  if symTermTreeSizeCapped 48 t > 48 then none
  else emitPureTidNatExprAux t

/-- Emit a `Nat → Nat → Bool` guard expression (returns `true` if guard depends on runtime params,
i.e., conservative over-approximation when proving disjointness!). -/
def emitConservativeGuardExpr (g : SymTerm) : String :=
  if g == .const 1 then "fun _ _ => true"
  else
    match emitPureTidNatExpr g with
    | some expr => s!"fun tid _ => ({expr}) != 0"
    | none => "fun _ _ => true"

/-- Evaluate conservative guard for a concrete thread `tid`.
    MUST stay in exact lockstep with `emitConservativeGuardExpr`: if `emitPureTidNatExpr g`
    declines `g` (e.g. tree size > 48 or non-tid subterm), returns `true` for all threads. -/
def evalConservativeGuard (g : SymTerm) (tid : Nat) : Bool :=
  if g == .const 1 then true
  else if (emitPureTidNatExpr g).isNone then true
  else
    match evalPureTidNat tid g with
    | some v => v != 0
    | none => true

/-- Compute the sorted `(tid, addr)` side table matching `CertCore.sortPairs (buildThreadPartPairs ntid 1 g a)`. -/
def computeSideTable (ntid : Nat) (guardTerm addrTerm : SymTerm) : Option (List (Nat × Nat)) :=
  let gFun : Nat → Nat → Bool := fun tid _ => evalConservativeGuard guardTerm tid
  let checkAll : Option (List (Nat × Nat)) :=
    (List.range ntid).mapM fun t =>
      (evalPureTidNat t addrTerm).map (t, ·)
  match checkAll with
  | none => none
  | some _ =>
    let aFun : Nat → Nat → Nat := fun tid _ => (evalPureTidNat tid addrTerm).getD 0
    some (sortPairs (buildThreadPartPairs ntid 1 gFun aFun))

/-- Format a `List (Nat × Nat)` side table as Lean 4 source. -/
def formatSideTable (tbl : List (Nat × Nat)) : String :=
  "[" ++ String.intercalate ", " (tbl.map fun (a, b) => s!"({a}, {b})") ++ "]"

end TensorLean.Cert
