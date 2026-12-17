import Std.Data.HashMap
import PtxSem.Symbolic.SymTerm

/-!
# Quasi-Affine Integer Expression & Symbolic Stride Algebra (`TensorLean.Math.Quasi`)

Reconstructs the `Quasi` module referenced in `ProofCore.lean`:
1. **Canonical Quasi-Affine Normal Form (`QuasiExpr`)**:
   Represents `const + ∑ coeff_i * atom_i` over atoms (`var`, `ediv(q, d)`, `emod(q, d)`,
   and bilinear runtime-stride products `stride * idx`), flattening nested `add`, `sub`, `madLo`,
   `mulLo`, `mulWide`, `shl`, `shr`, `div`, `rem`, and width `cvt`s.
2. **Sound Interval Bounds (`Interval`, `evalInterval`)**:
   Computes sound `[lo, hi]` integer ranges for quasi-affine expressions given variable bounds
   (e.g., `tid ∈ [0, ntid - 1]`, `laneid ∈ [0, 31]`).
3. **Static Disjointness Analysis (`checkQuasiDisjoint`)**:
   Decides non-overlap of byte intervals `[a₁, a₁ + b₁)` and `[a₂, a₂ + b₂)` across threads
   via constant difference, modular residue separation (`a₁ ≡ r₁ (mod m)` vs `a₂ ≡ r₂ (mod m)`),
   injective stride separation (`s * tid + c`), and interval disjointness.
4. **Symbolic-Stride Address Inversion (`invertSymbolicStrides`)**:
   Inverts flat 1D byte addresses `base + elemBytes * (∑ idx_k * stride_k)` against BOTH constant
   `Nat` strides and symbolic runtime parameter strides (e.g., `mLSE.stride[1]`, `q_row_stride`),
   verifying base-pointer ownership before returning logical tensor indices.
-/

namespace TensorLean.Math

open PtxSem.Semantics PtxSem.Symbolic

/-- Closed integer interval `[lo, hi]` with `lo ≤ hi`. -/
structure Interval where
  lo : Int
  hi : Int
  deriving Repr, DecidableEq, BEq

namespace Interval

def singleton (z : Int) : Interval := ⟨z, z⟩

def add (a b : Interval) : Interval := ⟨a.lo + b.lo, a.hi + b.hi⟩

def sub (a b : Interval) : Interval := ⟨a.lo - b.hi, a.hi - b.lo⟩

def scale (c : Int) (a : Interval) : Interval :=
  if c ≥ 0 then ⟨c * a.lo, c * a.hi⟩
  else ⟨c * a.hi, c * a.lo⟩

def mul (a b : Interval) : Interval :=
  let p1 := a.lo * b.lo
  let p2 := a.lo * b.hi
  let p3 := a.hi * b.lo
  let p4 := a.hi * b.hi
  ⟨min (min p1 p2) (min p3 p4), max (max p1 p2) (max p3 p4)⟩

def edivConst (a : Interval) (d : Int) : Option Interval :=
  if d > 0 then some ⟨a.lo / d, a.hi / d⟩ else none

def emodConst (a : Interval) (d : Int) : Option Interval :=
  if d > 0 then
    if a.lo ≥ 0 && a.hi < d then some a
    else some ⟨0, d - 1⟩
  else none

def disjointBytes (a : Interval) (bytesA : Nat) (b : Interval) (bytesB : Nat) : Bool :=
  a.hi + (bytesA : Int) ≤ b.lo || b.hi + (bytesB : Int) ≤ a.lo

/-- Soundness of `Interval.add`: `x ∈ a → y ∈ b → x + y ∈ a.add b`. -/
theorem mem_add {a b : Interval} {x y : Int}
    (hx : a.lo ≤ x ∧ x ≤ a.hi) (hy : b.lo ≤ y ∧ y ≤ b.hi) :
    (a.add b).lo ≤ x + y ∧ x + y ≤ (a.add b).hi := by
  simp only [add]
  omega

/-- Soundness of `Interval.scale`. -/
theorem mem_scale {a : Interval} {c x : Int} (hx : a.lo ≤ x ∧ x ≤ a.hi) :
    (a.scale c).lo ≤ c * x ∧ c * x ≤ (a.scale c).hi := by
  simp only [scale]
  split
  · next hc =>
    constructor
    · exact Int.mul_le_mul_of_nonneg_left hx.1 hc
    · exact Int.mul_le_mul_of_nonneg_left hx.2 hc
  · next hc =>
    have hneg : 0 ≤ -c := by omega
    constructor
    · dsimp only
      have h := Int.mul_le_mul_of_nonneg_left hx.2 hneg
      rw [Int.neg_mul, Int.neg_mul] at h
      omega
    · dsimp only
      have h := Int.mul_le_mul_of_nonneg_left hx.1 hneg
      rw [Int.neg_mul, Int.neg_mul] at h
      omega

/-- Soundness of `Interval.disjointBytes`. -/
theorem disjoint_of_disjointBytes {a b : Interval} {bytesA bytesB : Nat} {x y : Int}
    (hx : a.lo ≤ x ∧ x ≤ a.hi) (hy : b.lo ≤ y ∧ y ≤ b.hi)
    (hdisj : a.disjointBytes bytesA b bytesB = true) :
    x + (bytesA : Int) ≤ y ∨ y + (bytesB : Int) ≤ x := by
  simp only [disjointBytes, Bool.or_eq_true, decide_eq_true_eq] at hdisj
  rcases hdisj with h1 | h2
  · left; omega
  · right; omega

end Interval

/-- Atomic factor inside a canonical quasi-affine sum. -/
inductive QuasiAtom where
  | var (v : Var)
  | ediv (num : SymTerm) (den : Int)
  | emod (num : SymTerm) (den : Int)
  | prod (lhs rhs : SymTerm)
  | opaque (t : SymTerm)
  deriving Repr, DecidableEq, BEq

/-- Canonical quasi-affine linear combination `const + ∑ (coeff, atom)`. -/
structure QuasiExpr where
  const : Int := 0
  terms : List (Int × QuasiAtom) := []
  deriving Repr, DecidableEq, BEq, Inhabited

namespace QuasiExpr

def zero : QuasiExpr := {}

def ofConst (c : Int) : QuasiExpr := { const := c, terms := [] }

def ofAtom (a : QuasiAtom) (c : Int := 1) : QuasiExpr :=
  if c == 0 then zero else { const := 0, terms := [(c, a)] }

def ofVar (v : Var) : QuasiExpr := ofAtom (.var v) 1

/-- Insert `(c, a)` into a normalized term list, coalescing identical atoms and dropping zeros. -/
private def addTermEntry (acc : List (Int × QuasiAtom)) (c : Int) (a : QuasiAtom) :
    List (Int × QuasiAtom) :=
  if c == 0 then acc
  else
    let rec go : List (Int × QuasiAtom) → Bool × List (Int × QuasiAtom)
      | [] => (false, [(c, a)])
      | (c0, a0) :: rest =>
        if a0 == a then
          let s := c0 + c
          if s == 0 then (true, rest) else (true, (s, a0) :: rest)
        else
          let (hit, rest') := go rest
          (hit, (c0, a0) :: rest')
    (go acc).2

def add (x y : QuasiExpr) : QuasiExpr :=
  { const := x.const + y.const
    terms := y.terms.foldl (fun acc (c, a) => addTermEntry acc c a) x.terms }

def scale (k : Int) (x : QuasiExpr) : QuasiExpr :=
  if k == 0 then zero
  else { const := k * x.const, terms := x.terms.map fun (c, a) => (k * c, a) }

def sub (x y : QuasiExpr) : QuasiExpr := add x (scale (-1) y)

def neg (x : QuasiExpr) : QuasiExpr := scale (-1) x

/-- Look up the integer coefficient of `a` in `q`. -/
def coeffOf (q : QuasiExpr) (a : QuasiAtom) : Int :=
  match q.terms.find? (fun p => p.2 == a) with
  | some (c, _) => c
  | none => 0

/-- True iff `q` is a pure constant (no variable/symbolic terms). -/
def isConst (q : QuasiExpr) : Bool := q.terms.isEmpty

/-- Greatest common divisor of all non-constant coefficients (0 if pure constant). -/
def coeffGcd (q : QuasiExpr) : Nat :=
  q.terms.foldl (init := 0) fun g (c, _) => Nat.gcd g c.natAbs

/-- Extract a `QuasiExpr` from an arbitrary `SymTerm` (flattening `add`, `sub`, `mul`, `madLo`,
    `shl`, `shr`, `div`, `rem`, `cvt`, and 32-bit unsigned negative constants). -/
def ofSymTerm (t : SymTerm) (fuel : Nat := 128) : QuasiExpr :=
  match fuel with
  | 0 => ofAtom (.opaque t)
  | f + 1 =>
    match t with
    | .const z =>
      -- Normalize 32-bit unsigned negative wrap constants (e.g. `4294967292 = -4`) when small negative
      let zNorm := if z ≥ 4294967040 && z < 4294967296 then z - 4294967296 else z
      ofConst zNorm
    | .var v => ofVar v
    | .unknown => ofAtom (.opaque .unknown)
    | .app1 (.cvt _ _ _ _ _) a => ofSymTerm a f
    | .app1 (.iun .neg _) a => neg (ofSymTerm a f)
    | .app2 (.ibin .add _) a b | .app2 (.zbin .add _) a b =>
      add (ofSymTerm a f) (ofSymTerm b f)
    | .app2 (.ibin .sub _) a b | .app2 (.zbin .sub _) a b =>
      sub (ofSymTerm a f) (ofSymTerm b f)
    | .app2 (.ibin .mulLo _) a b | .app2 (.mulWide _) a b | .app2 (.zbin .mul _) a b =>
      let qa := ofSymTerm a f
      let qb := ofSymTerm b f
      if qa.isConst then scale qa.const qb
      else if qb.isConst then scale qb.const qa
      else
        -- Distribute `(c * var) * b` cleanly
        match qa.const, qa.terms with
        | 0, [(c, QuasiAtom.var _)] => scale c (ofAtom (.prod a b))
        | _, _ => ofAtom (.prod a b)
    | .app3 (.madLo _) a b c | .app3 (.madWide _) a b c =>
      let prod := ofSymTerm (.app2 (.zbin .mul .int) a b) f
      add prod (ofSymTerm c f)
    | .app2 (.shl _) a (.const sh) =>
      if 0 ≤ sh && sh ≤ 30 then
        scale ((1 : Int) <<< sh.toNat) (ofSymTerm a f)
      else ofAtom (.opaque t)
    | .app2 (.shr _) a (.const sh) =>
      if 0 ≤ sh && sh ≤ 30 then
        let d : Int := (1 : Int) <<< sh.toNat
        if d == 1 then ofSymTerm a f
        else ofAtom (.ediv a d)
      else ofAtom (.opaque t)
    | .app2 (.ibin .div _) a (.const d) | .app2 (.zbin .ediv _) a (.const d) | .app2 (.zbin .tdiv _) a (.const d) =>
      if d > 1 then ofAtom (.ediv a d)
      else if d == 1 then ofSymTerm a f
      else ofAtom (.opaque t)
    | .app2 (.ibin .rem _) a (.const d) | .app2 (.zbin .emod _) a (.const d) | .app2 (.zbin .tmod _) a (.const d) =>
      if d > 1 then ofAtom (.emod a d)
      else ofAtom (.opaque t)
    | .app2 (.ibin .and _) a (.const m) =>
      if m ≥ 0 then
        let mn := m.toNat
        if mn > 0 && ((mn + 1) &&& mn) == 0 then
          ofAtom (.emod a (Int.ofNat (mn + 1)))
        else ofAtom (.opaque t)
      else ofAtom (.opaque t)
    | other => ofAtom (.opaque other)

/-- Convert a `QuasiAtom` back into a `SymTerm`. -/
def atomToSymTerm : QuasiAtom → SymTerm
  | .var v => .var v
  | .ediv n d => SymTerm.mk2 (.zbin .ediv .int) n (.const d)
  | .emod n d => SymTerm.mk2 (.zbin .emod .int) n (.const d)
  | .prod a b => SymTerm.mk2 (.zbin .mul .int) a b
  | .opaque t => t

/-- Convert a `QuasiExpr` back into a simplified `SymTerm`. -/
def toSymTerm (q : QuasiExpr) : SymTerm :=
  let termList := q.terms.map fun (c, a) =>
    let ta := atomToSymTerm a
    if c == 1 then ta
    else if c == -1 then SymTerm.mk2 (.zbin .sub .int) (.const 0) ta
    else SymTerm.mk2 (.zbin .mul .int) (.const c) ta
  let sumNonConst : Option SymTerm :=
    termList.foldl (init := none) fun acc t =>
      match acc with
      | none => some t
      | some prev => some (SymTerm.mk2 (.zbin .add .int) prev t)
  match sumNonConst with
  | none => .const q.const
  | some s =>
    if q.const == 0 then s
    else SymTerm.mk2 (.zbin .add .int) s (.const q.const)

/-- Evaluate a sound `Interval` bound for `q` given variable domains `env`. -/
def evalInterval (q : QuasiExpr) (env : Var → Option Interval) (fuel : Nat := 16) :
    Option Interval :=
  match fuel with
  | 0 => none
  | f + 1 =>
    q.terms.foldlM (init := Interval.singleton q.const) fun acc (c, a) => do
      let ia ← match a with
        | .var v => env v
        | .ediv n d =>
          let inum ← evalInterval (ofSymTerm n) env f
          inum.edivConst d
        | .emod n d =>
          let inum ← evalInterval (ofSymTerm n) env f
          inum.emodConst d
        | .prod lhs rhs =>
          let il ← evalInterval (ofSymTerm lhs) env f
          let ir ← evalInterval (ofSymTerm rhs) env f
          some (il.mul ir)
        | .opaque _ => none
      pure (acc.add (ia.scale c))

/-- Exact division of a `QuasiExpr` by positive integer `d` (succeeds iff `d` divides `const`
    and every coefficient). -/
def divExact? (q : QuasiExpr) (d : Int) : Option QuasiExpr :=
  if d ≤ 0 then none
  else if q.const % d != 0 then none
  else if q.terms.all (fun (c, _) => c % d == 0) then
    some { const := q.const / d, terms := q.terms.map fun (c, a) => (c / d, a) }
  else none

/-- Rename thread-local variables (`tid`, `sreg.tidX`, `sreg.laneid`) in a `QuasiAtom` to
    `otherTid` so cross-thread difference `q1(t₁) - q2(t₂)` never falsely cancels distinct threads! -/
private def renameThreadAtom : QuasiAtom → QuasiAtom
  | .var .tid | .var (.sreg .tidX) => .var .otherTid
  | .var (.sreg .laneid) => .emod (.var .otherTid) 32
  | .ediv n d => .ediv (n.replaceSubterm (.var .tid) (.var .otherTid) |>.replaceSubterm (.var (.sreg .tidX)) (.var .otherTid)) d
  | .emod n d => .emod (n.replaceSubterm (.var .tid) (.var .otherTid) |>.replaceSubterm (.var (.sreg .tidX)) (.var .otherTid)) d
  | .prod l r =>
    let ren (x : SymTerm) := x.replaceSubterm (.var .tid) (.var .otherTid) |>.replaceSubterm (.var (.sreg .tidX)) (.var .otherTid)
    .prod (ren l) (ren r)
  | .opaque t =>
    .opaque (t.replaceSubterm (.var .tid) (.var .otherTid) |>.replaceSubterm (.var (.sreg .tidX)) (.var .otherTid))
  | other => other

private def isThreadAtom : QuasiAtom → Bool
  | .var .tid | .var (.sreg .tidX) | .var (.sreg .laneid) => true
  | .ediv n _ | .emod n _ => n.mentions fun | .tid | .sreg .tidX | .sreg .laneid => true | _ => false
  | .prod l r =>
    l.mentions (fun | .tid | .sreg .tidX | .sreg .laneid => true | _ => false) ||
    r.mentions (fun | .tid | .sreg .tidX | .sreg .laneid => true | _ => false)
  | .opaque t => t.mentions fun | .tid | .sreg .tidX | .sreg .laneid => true | _ => false
  | _ => false

/-- Check whether two addresses `[a₁, a₁ + b₁)` and `[a₂, a₂ + b₂)` are statically disjoint
    (either for the same thread or across distinct threads `t₁ ≠ t₂` when `crossThread = true`). -/
def checkQuasiDisjoint (a₁ a₂ : SymTerm) (b₁ b₂ : Nat) (crossThread : Bool := true) : Bool :=
  let q1 := ofSymTerm a₁
  let q2 := ofSymTerm a₂
  -- 1. Cross-thread injective stride separation:
  --    If `q1 == q2` and `q1 = base + stride * tid` (with `|stride| ≥ max b₁ b₂` and no other
  --    thread-varying atom), then `t₁ ≠ t₂` implies `|q1(t₁) - q1(t₂)| ≥ |stride| ≥ max b₁ b₂`!
  let sameInjectiveStride : Bool :=
    if crossThread && q1 == q2 then
      match q1.terms.filter (fun p => isThreadAtom p.2) with
      | [(c, .var .tid)] | [(c, .var (.sreg .tidX))] => c.natAbs ≥ max b₁ b₂
      | _ => false
    else false
  if sameInjectiveStride then true
  else
    -- 2. For `crossThread = true`, rename `q2`'s thread vars (`tid → otherTid`) before subtracting
    --    so `a₁(t₁) - a₂(t₂)` never falsely cancels distinct threads' `tid`s!
    let q2Eff : QuasiExpr :=
      if crossThread then { const := q2.const, terms := q2.terms.map fun (c, a) => (c, renameThreadAtom a) }
      else q2
    let diff := sub q1 q2Eff
    if diff.isConst then
      diff.const ≥ (b₂ : Int) || diff.const + (b₁ : Int) ≤ 0
    else
      -- 3. Modular residue separation mod `g = gcd(all coefficients of a₁(t₁) - a₂(t₂))`
      let g := diff.coeffGcd
      if g > 0 then
        let gi : Int := Int.ofNat g
        let rem := ((diff.const % gi) + gi) % gi
        rem ≥ (b₂ : Int) && rem + (b₁ : Int) ≤ gi
      else false

/-- Extract `(baseParamVar, byteOffsetQuasi)` from an address `SymTerm`, verifying that the
    64-bit base pointer `baseAddr` actually appears with coefficient `+1` in `addr`. -/
def extractOffsetFromBase (addr baseAddr : SymTerm) : Option QuasiExpr :=
  let qAddr := ofSymTerm addr
  let qBase := ofSymTerm baseAddr
  if qBase.terms.isEmpty then none
  else
    -- Require every non-constant term of `baseAddr` to appear with identical coefficient in `addr`
    let baseMatches := qBase.terms.all fun (cb, ab) => qAddr.coeffOf ab == cb
    if !baseMatches then none
    else some (sub qAddr qBase)

/-- Normalize a single symbolic stride factor against a `QuasiExpr` element offset:
    extracts all terms containing `strideTerm` as a multiplicative factor `(coeff, idx)`,
    returning `(extractedIdx, remainder)`. -/
private def extractStrideFactor (elemOff : QuasiExpr) (strideTerm : SymTerm) :
    Option (SymTerm × QuasiExpr) :=
  let qStride := ofSymTerm strideTerm
  if qStride.isConst then
    let s := qStride.const
    if s ≤ 0 then none
    else if s == 1 then some (elemOff.toSymTerm, zero)
    else
      -- Split terms divisible by `s` vs remainder
      let (quotTerms, remTerms) := elemOff.terms.partition fun (c, _) => c % s == 0
      let quotQ : QuasiExpr := {
        const := elemOff.const / s
        terms := quotTerms.map fun (c, a) => (c / s, a)
      }
      let remQ : QuasiExpr := {
        const := elemOff.const % s
        terms := remTerms
      }
      some (quotQ.toSymTerm, remQ)
  else Id.run do
    -- Symbolic runtime stride `S` (e.g., `Var.param off .w64`): match `.prod idx S` or `.prod S idx`!
    let matchesStride (t : SymTerm) : Bool := ofSymTerm t == qStride
    let mut idxQ : QuasiExpr := zero
    let mut remTerms : List (Int × QuasiAtom) := []
    let mut found := false
    for (c, a) in elemOff.terms do
      match a with
      | .prod l r =>
        if matchesStride r then
          idxQ := add idxQ (scale c (ofSymTerm l))
          found := true
        else if matchesStride l then
          idxQ := add idxQ (scale c (ofSymTerm r))
          found := true
        else
          remTerms := remTerms ++ [(c, a)]
      | other =>
        if ofSymTerm (atomToSymTerm other) == qStride then
          idxQ := add idxQ (ofConst c)
          found := true
        else
          remTerms := remTerms ++ [(c, a)]
    if found then
      return some (idxQ.toSymTerm, { const := elemOff.const, terms := remTerms })
    else
      return some (.const 0, elemOff)

/-- Invert a flat byte address `addr` relative to `baseAddr`, `elemBytes`, and a list of
    (constant OR symbolic runtime) strides `symStrides`, returning logical tensor coordinates
    `[idx_0, ..., idx_{r-1}]` ONLY if `addr` genuinely derives from `baseAddr`. -/
def invertSymbolicStrides (addr baseAddr : SymTerm) (elemBytes : Nat)
    (symStrides : List SymTerm) : Option (List SymTerm) := do
  if elemBytes == 0 then none
  let byteOff ← extractOffsetFromBase addr baseAddr
  let elemOff ←
    if elemBytes == 1 then some byteOff
    else
      match byteOff.divExact? (Int.ofNat elemBytes) with
      | some exact => some exact
      | none => some (ofAtom (.ediv byteOff.toSymTerm (Int.ofNat elemBytes)))
  -- Process symbolic strides first (non-unit, descending priority), then unit stride last
  let mut rem := elemOff
  let mut idxs : List SymTerm := []
  for st in symStrides do
    match extractStrideFactor rem st with
    | some (idx, rem') =>
      idxs := idxs ++ [idx]
      rem := rem'
    | none =>
      idxs := idxs ++ [.const 0]
  pure idxs

end QuasiExpr

end TensorLean.Math
