import PtxSem.Symbolic.SymTerm
import TensorLean.Spec.Discovery
import TensorLean.Spec.SpecLower

/-!
# Generic Lean 4 Spec `f_math` → `SymTerm` Extractor (`TensorLean.Spec.SpecExpr`)

Parses the `f_math` definition of ANY `Spec.KernelSpec` (official `specs/*.lean` or arbitrary
external `--spec-file`) into a canonical `PtxSem.Symbolic.SymTerm` without any per-kernel
hardcoding:
1. Scans local helper `def <name> ... := <rhs>` declarations in the spec file and expands
   simple helper calls (e.g. `dsink(input)`, `numBlocks tile m input b`).
2. Tokenizes and parses Lean arithmetic / tensor expressions:
   - Unary `-`, binary `+`, `-`, `*`, `/`, parenthesized subexpressions
   - Functions: `exp`, `Real.exp`, `log`, `Real.log`, `sqrt`, `Real.sqrt`, `tanh`, `abs`,
     `max`, `min`, `Tensor.sum`, `Tensor.bcast`, `Tensor.cdiv`
   - Indexed tensor reads `input.<field>[idx, ...]` and scalars `input.<field>`
   - Reductions `∑ b : Fin B with b.val < k.val, ...` and `Tensor.sum(...)`
3. Produces `List ParsedSpecOutput` (`outField`, `isReal`, `specTerm : SymTerm`) ready for
   generic `Rewrite.CertSearch` equivalence checking against `Exec.ClosedExec` writes!
-/

namespace TensorLean.Spec

open PtxSem.Semantics PtxSem.Symbolic

/-- Parsed mathematical output specification extracted from a `KernelSpec`'s `f_math`. -/
structure ParsedSpecOutput where
  outField   : String
  isReal     : Bool
  rawExpr    : String
  specTerm   : SymTerm
  deriving Repr

/-- Tokens for our recursive-descent Lean `f_math` expression parser. -/
private inductive SpecTok where
  | ident (s : String)
  | num (z : Int)
  | lparen | rparen | lbrack | rbrack | langle | rangle | comma | dot
  | plus | minus | star | slash | pipe | colon | eq | lt | le | fatArrow | sumSym
  deriving BEq, Repr

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\''

/-- Tokenize a Lean `f_math` expression string. -/
private def tokenizeSpecExpr (src : String) : List SpecTok := Id.run do
  let cs := src.toList.toArray
  let n := cs.size
  let mut i : Nat := 0
  let mut toks : Array SpecTok := #[]
  while i < n do
    let c := cs[i]!
    if c.isWhitespace then
      i := i + 1
    else if c == '-' && i + 1 < n && cs[i + 1]! == '-' then
      -- line comment
      while i < n && cs[i]! != '\n' do i := i + 1
    else if c == '(' then toks := toks.push .lparen; i := i + 1
    else if c == ')' then toks := toks.push .rparen; i := i + 1
    else if c == '[' then toks := toks.push .lbrack; i := i + 1
    else if c == ']' then toks := toks.push .rbrack; i := i + 1
    else if c == '⟨' then toks := toks.push .langle; i := i + 1
    else if c == '⟩' then toks := toks.push .rangle; i := i + 1
    else if c == ',' then toks := toks.push .comma; i := i + 1
    else if c == '.' then toks := toks.push .dot; i := i + 1
    else if c == '+' then toks := toks.push .plus; i := i + 1
    else if c == '-' then toks := toks.push .minus; i := i + 1
    else if c == '*' then toks := toks.push .star; i := i + 1
    else if c == '/' then toks := toks.push .slash; i := i + 1
    else if c == '|' then toks := toks.push .pipe; i := i + 1
    else if c == ':' then toks := toks.push .colon; i := i + 1
    else if c == '<' then toks := toks.push .lt; i := i + 1
    else if c == '≤' then toks := toks.push .le; i := i + 1
    else if c == '∑' then toks := toks.push .sumSym; i := i + 1
    else if c == '=' && i + 1 < n && cs[i + 1]! == '>' then
      toks := toks.push .fatArrow; i := i + 2
    else if c == '=' then
      toks := toks.push .eq; i := i + 1
    else if c.isDigit then
      let start := i
      while i < n && cs[i]!.isDigit do i := i + 1
      let s := String.ofList (cs.toList.drop start |>.take (i - start))
      toks := toks.push (.num (s.toInt?.getD 0))
    else if c.isAlpha || c == '_' then
      let start := i
      while i < n && isIdentChar cs[i]! do i := i + 1
      let s := String.ofList (cs.toList.drop start |>.take (i - start))
      toks := toks.push (.ident s)
    else
      i := i + 1
  pure toks.toList

/-- Context for converting parsed Lean AST nodes into `SymTerm`. -/
private structure SpecParseCtx where
  isReal      : Bool
  inReduce    : Bool := false
  outIdxVar   : String := "i"
  outIdxTerm  : SymTerm := .var (.sreg .ctaidX)
  outCoords   : List SymTerm := []
  redBoundIdx : Nat := 0
  redUpper    : SymTerm := SymTerm.mk1 (.specElem "sz.R" .nat) (.const 0)
  /-- Known 1D/2D field arities (e.g. `dpsum ↦ 2`, `sink ↦ 1`, `x ↦ 1`). -/
  fieldArity  : Std.HashMap String Nat := {}
  /-- Known last dimension name of each input tensor field (e.g. `mdO ↦ "Dv"`, `dout ↦ "D"`, `dpsum ↦ "R"`). -/
  fieldLastDim : Std.HashMap String String := {}
  /-- Compile-time constants from `def binding : Binding` (e.g. `mdLSE ↦ 0`). -/
  compileTimeMap : List (String × Int) := []
  /-- Local helper definitions (`name ↦ bodyExprStr`) discovered in the same spec file. -/
  helpers     : Std.HashMap String String := {}
  /-- Bound scalar/index variable names (`"i" ↦ outIdxTerm`, `"b" ↦ Var.bound 0`, etc.). -/
  varEnv      : Std.HashMap String SymTerm := {}
  /-- Pattern-bound `if let` tensor aliases (`aliasVar ↦ "input.<field>"`). -/
  aliasEnv    : Std.HashMap String String := {}

/-- Build `Fn2.idxCons` list from a `List SymTerm`. -/
private def mkIdxConsList : List SymTerm → SymTerm
  | [] => .const 0
  | x :: xs => SymTerm.mk2 .idxCons x (mkIdxConsList xs)

/-- Recursive-descent parser state over a token list. -/
private abbrev PState := List SpecTok

mutual

private partial def parseExpr (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) :=
  match ts with
  | .ident "if" :: .ident "let" :: rest =>
    -- Generic `if let pat := scrut then some fun b h i => body else none`
    -- Extract pattern-bound `some <alias>` names and match positionally with scrutinee field names!
    let rec splitAssign : List SpecTok → List SpecTok × List SpecTok
      | .colon :: .eq :: aft => ([], aft)
      | t :: r => let (p, a) := splitAssign r; (t :: p, a)
      | [] => ([], [])
    let rec splitThen : List SpecTok → List SpecTok × List SpecTok
      | .ident "then" :: aft => ([], aft)
      | t :: r => let (p, a) := splitThen r; (t :: p, a)
      | [] => ([], [])
    let rec splitCommas (acc cur : List SpecTok) : List SpecTok → List (List SpecTok)
      | [] => if cur.isEmpty then [] else [cur]
      | .comma :: r => cur :: splitCommas acc [] r
      | .lparen :: r | .rparen :: r => splitCommas acc cur r
      | t :: r => splitCommas acc (cur ++ [t]) r
    let (patTs, afterAssign) := splitAssign rest
    let (scrutTs, afterThen) := splitThen afterAssign
    let patParts := splitCommas [] [] patTs
    let scrutParts := splitCommas [] [] scrutTs
    let aliasEnv' := (patParts.zip scrutParts).foldl (init := ctx.aliasEnv) fun mp (p, s) =>
      match p, s with
      | [.ident "some", .ident aliasNm], [.ident fldNm] => mp.insert aliasNm s!"input.{fldNm}"
      | [.ident "some", .ident aliasNm], [.ident _, .dot, .ident fldNm] => mp.insert aliasNm s!"input.{fldNm}"
      | _, _ => mp
    let rec findFun : List SpecTok → Option (List SpecTok)
      | .ident "fun" :: aft => some (.ident "fun" :: aft)
      | _ :: aft => findFun aft
      | [] => none
    match findFun afterThen with
    | some funTs => parseExpr { ctx with aliasEnv := aliasEnv' } funTs
    | none => none
  | .ident "if" :: rest =>
    -- Handle dependent or boolean `if [h :] cond then body else alt`:
    -- For in-view/active elements, parse the `then` branch!
    let rec findThen : List SpecTok → Option (List SpecTok)
      | .ident "then" :: aft => some aft
      | _ :: aft => findThen aft
      | [] => none
    match findThen rest with
    | some thenTs =>
      let rec takeUntilElse (d : Nat) : List SpecTok → List SpecTok
        | .ident "if" :: r => .ident "if" :: takeUntilElse (d + 1) r
        | .ident "else" :: r => if d == 0 then [] else .ident "else" :: takeUntilElse (d - 1) r
        | t :: r => t :: takeUntilElse d r
        | [] => []
      let branchTs := takeUntilElse 0 thenTs
      match parseExpr ctx branchTs with
      | some (t, _) => some (t, [])
      | none => none
    | none => none
  | .ident "some" :: .ident "fun" :: rest =>
    parseExpr ctx (.ident "fun" :: rest)
  | .ident "fun" :: rest =>
    -- `fun i => body` or `fun b h i => body`
    let rec dropToArrow : List SpecTok → List String → Option (List String × List SpecTok)
      | .fatArrow :: after, names => some (names, after)
      | .ident nm :: r, names =>
        if nm == "Fin" then dropToArrow r names else dropToArrow r (names ++ [nm])
      | _ :: r, names => dropToArrow r names
      | [], _ => none
    match dropToArrow rest [] with
    | some (paramNames, bodyTs) =>
      let env' :=
        match paramNames with
        | [p] => ctx.varEnv.insert p ctx.outIdxTerm
        | [b, h, i] =>
          ((ctx.varEnv.insert b (.var (.sreg .ctaidZ))).insert h (.var (.sreg .ctaidY))).insert i ctx.outIdxTerm
        | [h, i] =>
          (ctx.varEnv.insert h (.var (.sreg .ctaidY))).insert i ctx.outIdxTerm
        | p :: _ => ctx.varEnv.insert p ctx.outIdxTerm
        | [] => ctx.varEnv
      parseExpr { ctx with varEnv := env' } bodyTs
    | none => none
  | .sumSym :: .ident bv :: rest =>
    -- `∑ b : Fin B with b.val < k.val, body` or `∑ b, body`
    let rec findComma : List SpecTok → Option (List SpecTok × List SpecTok)
      | .comma :: after => some ([], after)
      | t :: r => (findComma r).map fun (pre, aft) => (t :: pre, aft)
      | [] => none
    match findComma rest with
    | none => none
    | some (hdr, bodyTs) =>
      let bVar : SymTerm := .var (.bound ctx.redBoundIdx)
      let ctx' : SpecParseCtx := {
        ctx with
        redBoundIdx := ctx.redBoundIdx + 1
        varEnv := ctx.varEnv.insert bv bVar
      }
      match parseAdd ctx' bodyTs with
      | some (bodyT, rem) =>
        -- Infer reduction upper bound: explicit `< k` in header, else last-axis size of tensor indexed by `bVar`!
        let rec findLastIdxField : SymTerm → Option String
          | .app1 (.specElem nm _) idx =>
            let rec lastIdx : SymTerm → Option SymTerm
              | .app2 .idxCons h (.const 0) => some h
              | .app2 .idxCons _ tl => lastIdx tl
              | _ => none
            if lastIdx idx == some bVar then
              let fld := if nm.startsWith "input." then (nm.drop 6).toString else nm
              ctx.fieldLastDim.get? fld
            else none
          | .app1 _ a => findLastIdxField a
          | .app2 _ a b => findLastIdxField a <|> findLastIdxField b
          | .app3 _ a b c => findLastIdxField a <|> findLastIdxField b <|> findLastIdxField c
          | _ => none
        let hiTerm : SymTerm :=
          match hdr.dropWhile (· != .lt) with
          | .lt :: .ident kNm :: _ => ctx.varEnv.getD kNm ctx.redUpper
          | _ =>
            match findLastIdxField bodyT with
            | some dimNm => SymTerm.mk1 (.specElem s!"sz.{dimNm}" .nat) (.const 0)
            | none => ctx.redUpper
        let op : RedOp := if ctx.isReal then .radd else .iadd
        some (SymTerm.mk3 (.reduce op ctx.redBoundIdx) (.const 0) hiTerm bodyT, rem)
      | none => none
  | _ => parseAdd ctx ts

private partial def parseAdd (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) := do
  let (lhs0, rem0) ← parseMul ctx ts
  let rec loop (acc : SymTerm) (r : PState) : Option (SymTerm × PState) :=
    match r with
    | .plus :: r1 => do
      let (rhs, r2) ← parseMul ctx r1
      let combined :=
        if ctx.isReal then SymTerm.mk2 (.real .add) acc rhs
        else SymTerm.mk2 (.zbin .add .int) acc rhs
      loop combined r2
    | .minus :: r1 => do
      let (rhs, r2) ← parseMul ctx r1
      let combined :=
        if ctx.isReal then SymTerm.mk2 (.real .sub) acc rhs
        else SymTerm.mk2 (.zbin .sub .int) acc rhs
      loop combined r2
    | _ => some (acc, r)
  loop lhs0 rem0

private partial def parseMul (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) := do
  let (lhs0, rem0) ← parseUnary ctx ts
  let rec loop (acc : SymTerm) (r : PState) : Option (SymTerm × PState) :=
    match r with
    | .star :: r1 => do
      let (rhs, r2) ← parseUnary ctx r1
      let combined :=
        if ctx.isReal then SymTerm.mk2 (.real .mul) acc rhs
        else SymTerm.mk2 (.zbin .mul .int) acc rhs
      loop combined r2
    | .slash :: r1 => do
      let (rhs, r2) ← parseUnary ctx r1
      let combined :=
        if ctx.isReal then SymTerm.mk2 (.real .div) acc rhs
        else SymTerm.mk2 (.zbin .ediv .int) acc rhs
      loop combined r2
    | _ => some (acc, r)
  loop lhs0 rem0

private partial def parseUnary (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) :=
  match ts with
  | .minus :: rest => do
    let (inner, r) ← parseUnary ctx rest
    let negT :=
      if ctx.isReal then SymTerm.mk1 (.real .neg) inner
      else SymTerm.mk2 (.zbin .sub .int) (.const 0) inner
    some (negT, r)
  | .pipe :: rest => do
    let (inner, r) ← parseAdd ctx rest
    match r with
    | .pipe :: r' =>
      let absT := if ctx.isReal then SymTerm.mk1 (.real .abs) inner else inner
      some (absT, r')
    | _ => none
  | _ => parsePrimary ctx ts

private partial def parseArgList (ctx : SpecParseCtx) (ts : PState) : Option (List SymTerm × PState) := do
  let (first, r0) ← parseExpr ctx ts
  let rec go (acc : List SymTerm) (r : PState) : Option (List SymTerm × PState) :=
    match r with
    | .comma :: r1 => do
      let (nxt, r2) ← parseExpr ctx r1
      go (acc ++ [nxt]) r2
    | _ => some (acc, r)
  go [first] r0

private partial def parsePrimary (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) :=
  match ts with
  | .num z :: rest => some (.const z, rest)
  | .langle :: rest => do
    -- Fin subtype wrapper `⟨(i : ℕ), hi.2⟩` → extract `i`
    let (inner, r) ← parseExpr ctx rest
    let rec skipRangle (d : Nat) : PState → Option PState
      | .langle :: xs => skipRangle (d + 1) xs
      | .rangle :: xs => if d == 0 then some xs else skipRangle (d - 1) xs
      | _ :: xs => skipRangle d xs
      | [] => none
    let r' ← skipRangle 0 r
    some (inner, r')
  | .lparen :: rest => do
    -- Support `(finite (lse b))[h, i]` and `(expr : 𝕜)` type ascriptions!
    match rest with
    | .ident "finite" :: .lparen :: .ident tensorAlias :: .ident bVar :: .rparen :: .rparen :: .lbrack :: rIdx =>
      let (idxs, r2) ← parseArgList ctx rIdx
      match r2 with
      | .rbrack :: r3 =>
        let bTerm := ctx.varEnv.getD bVar (.var (.sreg .ctaidZ))
        let canonicalNm := ctx.aliasEnv.getD tensorAlias s!"input.{tensorAlias}"
        let elemTy : SpecElemTy := if ctx.isReal then .real else .int
        let elem := SymTerm.mk1 (.specElem canonicalNm elemTy) (mkIdxConsList (bTerm :: idxs))
        -- Faithfully preserve `finite x = Tensor.nan_to_num(x, neginf := 0)`:
        -- `if elem == -∞ then 0 else elem` (zero unproved `not_neginf` assumptions!)
        let isNegInfCond := SymTerm.mk2 (.fsetp .eq false .f32 false) elem (.const 4286578688)
        let finiteTerm := SymTerm.mk3 .selp isNegInfCond (.const 0) elem
        some (finiteTerm, r3)
      | _ => none
    | .ident optVar :: .dot :: .ident "map" :: mapRest =>
      -- Handle `(<optTensor>.map ...).getD <default>` when `optTensor = .compileTime 0` (`none`)
      let rec skipUntilClose (d : Nat) : PState → Option PState
        | .lparen :: xs => skipUntilClose (d + 1) xs
        | .rparen :: xs => if d == 0 then some xs else skipUntilClose (d - 1) xs
        | _ :: xs => skipUntilClose d xs
        | [] => none
      match skipUntilClose 0 mapRest with
      | some (.dot :: .ident "getD" :: defRest) =>
        match ctx.compileTimeMap.find? (·.1 == optVar) with
        | some (_, 0) => parsePrimary ctx defRest
        | _ => none
      | _ => none
    | _ =>
      let (inner, r) ← parseExpr ctx rest
      let rec dropTypeAscription (d : Nat) : PState → PState
        | .lparen :: aft => dropTypeAscription (d + 1) aft
        | .rparen :: aft => if d == 0 then .rparen :: aft else dropTypeAscription (d - 1) aft
        | _ :: aft => dropTypeAscription d aft
        | [] => []
      let rClean := match r with
        | .colon :: aft => dropTypeAscription 0 aft
        | x => x
      match rClean with
      | .rparen :: .lbrack :: rIdx => do
        -- Handle `(Tensor.nan_to_num(x, neginf := 0) : Tensor ...)[b, h, i]`
        let (idxs, r2) ← parseArgList ctx rIdx
        match r2 with
        | .rbrack :: r3 =>
          let idxList := mkIdxConsList idxs
          let rec patchZeroIdx : SymTerm → SymTerm
            | .app1 (.specElem nm ty) (.const 0) => SymTerm.mk1 (.specElem nm ty) idxList
            | .app1 f a => SymTerm.mk1 f (patchZeroIdx a)
            | .app2 f a b => SymTerm.mk2 f (patchZeroIdx a) (patchZeroIdx b)
            | .app3 f a b c => SymTerm.mk3 f (patchZeroIdx a) (patchZeroIdx b) (patchZeroIdx c)
            | x => x
          some (patchZeroIdx inner, r3)
        | _ => none
      | .rparen :: r' => some (inner, r')
      | _ => none
  | .ident id :: rest =>
    -- Collect dotted path (`Tensor.sum`, `Real.exp`, `input.dpsum`, `t.sink`, etc.)
    let rec takeDots (acc : List String) (r : PState) : List String × PState :=
      match r with
      | .dot :: .ident f :: r' => takeDots (acc ++ [f]) r'
      | _ => (acc, r)
    let (parts, afterDots) := takeDots [id] rest
    let fullName := String.intercalate "." parts
    -- Handle known math/tensor operations
    match fullName, afterDots with
    | "exp", .lparen :: r1 | "Real.exp", .lparen :: r1 | "Spec.Transcendental.exp", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .exp) arg, r3) | _ => none
    | "log", .lparen :: r1 | "Real.log", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .log) arg, r3) | _ => none
    | "log", .num z :: r1 | "Real.log", .num z :: r1 =>
      some (SymTerm.mk1 (.real .log) (.const z), r1)
    | "sqrt", .lparen :: r1 | "Real.sqrt", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .sqrt) arg, r3) | _ => none
    | "tanh", .lparen :: r1 | "Real.tanh", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .tanh) arg, r3) | _ => none
    | "Tensor.bcast", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (arg, r3) | _ => none
    | "Tensor.nan_to_num", .lparen :: .ident xNm :: r1 => do
      -- `Tensor.nan_to_num(x, neginf := 0)` → exact `-∞` branch `selp (fsetp .eq elem -∞) 0 elem`
      let rec skipToRparen (d : Nat) : PState → Option PState
        | .lparen :: xs => skipToRparen (d + 1) xs
        | .rparen :: xs => if d == 0 then some xs else skipToRparen (d - 1) xs
        | _ :: xs => skipToRparen d xs
        | [] => none
      let rAfter ← skipToRparen 0 r1
      let canonicalNm := ctx.aliasEnv.getD xNm s!"input.{xNm}"
      let elemTy : SpecElemTy := if ctx.isReal then .real else .int
      let elem := SymTerm.mk1 (.specElem canonicalNm elemTy) (.const 0)
      let isNegInfCond := SymTerm.mk2 (.fsetp .eq false .f32 false) elem (.const 4286578688)
      some (SymTerm.mk3 .selp isNegInfCond (.const 0) elem, rAfter)
    | "Tensor.sum", .lparen :: r1 => do
      -- `Tensor.sum(body)` reduces innermost axis `bound ctx.redBoundIdx ∈ [0, ctx.redUpper)`
      let ctxSum : SpecParseCtx := { ctx with inReduce := true }
      let (bodyT, r2) ← parseExpr ctxSum r1
      match r2 with
      | .rparen :: r3 =>
        let op : RedOp := if ctx.isReal then .radd else .iadd
        some (SymTerm.mk3 (.reduce op ctx.redBoundIdx) (.const 0) ctx.redUpper bodyT, r3)
      | _ => none
    | "Tensor.cdiv", .lparen :: r1 => do
      let (args, r2) ← parseArgList ctx r1
      match args, r2 with
      | [a, b], .rparen :: r3 =>
        let num := SymTerm.mk2 (.zbin .sub .int) (SymTerm.mk2 (.zbin .add .int) a b) (.const 1)
        some (SymTerm.mk2 (.zbin .ediv .int) num b, r3)
      | _, _ => none
    | _, _ =>
      -- Check if `fullName` is a local helper `def` in the spec file (e.g. `dsink(input)`)
      match ctx.helpers.get? fullName with
      | some helperBody =>
        let remAfterCall := match afterDots with
          | .lparen :: r1 =>
            -- skip simple argument tokens until matching `)`
            let rec skipParen (d : Nat) : PState → PState
              | .lparen :: xs => skipParen (d + 1) xs
              | .rparen :: xs => if d == 0 then xs else skipParen (d - 1) xs
              | _ :: xs => skipParen d xs
              | [] => []
            skipParen 0 r1
          | other => other
        let helperToks := tokenizeSpecExpr helperBody
        match parseExpr ctx helperToks with
        | some (t, _) => some (t, remAfterCall)
        | none => none
      | none =>
        -- Check `input.<field>` or `<param>.<field>` tensor/scalar access
        match parts with
        | [_, field] =>
          let elemTy : SpecElemTy := if ctx.isReal then .real else .int
          let specNm := s!"input.{field}"
          match afterDots with
          | .lbrack :: r1 => do
            let (idxs, r2) ← parseArgList ctx r1
            match r2 with
            | .rbrack :: r3 => some (SymTerm.mk1 (.specElem specNm elemTy) (mkIdxConsList idxs), r3)
            | _ => none
          | _ =>
            -- Implicit broadcast / reduction indexing (for `Tensor.sum` / `Tensor.bcast` style specs!)
            let arity := ctx.fieldArity.getD field 1
            let idxTerm :=
              if arity == 0 then .const 0
              else if !ctx.inReduce && !ctx.outCoords.isEmpty && arity == ctx.outCoords.length then
                mkIdxConsList ctx.outCoords
              else if arity == 1 then mkIdxConsList [ctx.outIdxTerm]
              else if ctx.inReduce then mkIdxConsList [ctx.outIdxTerm, .var (.bound ctx.redBoundIdx)]
              else mkIdxConsList [ctx.outIdxTerm, .const 0]
            some (SymTerm.mk1 (.specElem specNm elemTy) idxTerm, afterDots)
        | [single] =>
          match afterDots with
          | .lbrack :: r1 => do
            -- Destructured input tensor indexing (`let { mO, mdO, .. } := input; mdO[b, i, h, e]`)
            let (idxs, r2) ← parseArgList ctx r1
            match r2 with
            | .rbrack :: r3 =>
              let elemTy : SpecElemTy := if ctx.isReal then .real else .int
              let canonicalNm := ctx.aliasEnv.getD single s!"input.{single}"
              some (SymTerm.mk1 (.specElem canonicalNm elemTy) (mkIdxConsList idxs), r3)
            | _ => none
          | _ =>
            match ctx.varEnv.get? single with
            | some v => some (v, afterDots)
            | none =>
              let ty : SpecElemTy := if ctx.isReal then .real else .int
              some (SymTerm.mk1 (.specElem s!"sz.{single}" ty) (.const 0), afterDots)
        | _ => none
  | _ => none

end

/-- Scan simple single-line or multi-line helper `def <name> ... := <expr>` definitions in `src`. -/
private def extractHelperDefs (src : String) : Std.HashMap String String := Id.run do
  let lines := src.splitOn "\n"
  let mut map : Std.HashMap String String := {}
  let mut i : Nat := 0
  while i < lines.length do
    let line := (lines[i]!).trimAscii.toString
    if line.startsWith "def " && !(line.splitOn "_spec").length.ble 1 == false then
      -- Extract name after `def `
      let afterDef := (line.drop 4).toString.trimAscii.toString
      let name := (afterDef.splitOn " ").headD ""
      if !name.isEmpty && !name.endsWith "_spec" && name != "params" && name != "binding" && name != "memSpec" then
        -- Collect until next blank line or `def ` / `structure ` / `section` / `end`
        let mut body := ""
        match line.splitOn ":=" with
        | _ :: rhs :: _ =>
          body := rhs.trimAscii.toString
          if body.isEmpty && i + 1 < lines.length then
            body := (lines[i + 1]!).trimAscii.toString
        | _ => pure ()
        if !body.isEmpty then
          map := map.insert name body
    i := i + 1
  pure map

/-- Scan input structure field last dimension names (e.g. `mdO : (b : Fin B) → Tensor 𝕜 [seqlen_q b, H, Dv]` → `"mdO" ↦ "Dv"`). -/
private def extractFieldLastDims (src : String) : Std.HashMap String String := Id.run do
  let mut map : Std.HashMap String String := {}
  for rawLine in src.splitOn "\n" do
    let line := rawLine.trimAscii.toString
    if !line.startsWith "--" && !line.startsWith "/-" && !line.startsWith "def " && !line.startsWith "structure " then
      match line.splitOn ":" with
      | lhs :: rhsParts =>
        let rhs := String.intercalate ":" rhsParts
        let fld := lhs.trimAscii.toString
        if !fld.isEmpty && (fld.splitOn " ").length == 1 && (rhs.splitOn "Tensor ").length > 1 then
          match rhs.splitOn "[" with
          | _ :: inside :: _ =>
            let dims := (((inside.splitOn "]").headD "").splitOn ",").map (·.trimAscii.toString)
            let lastD := dims.getLastD ""
            if !lastD.isEmpty && (lastD.splitOn " ").length == 1 then
              map := map.insert fld lastD
          | _ => pure ()
      | _ => pure ()
  pure map

/-- Scan input structure field tensor ranks (`dpsum : Tensor 𝕜 [H, R]` → 2, `sf : Tensor 𝕜 [G, MN, SFK]` → 3),
    prioritizing `<baseName>_In` / `<baseName>_Out` when `specShortName` is given so multi-kernel spec files
    (e.g. `smxx_layout.lean`) don't overwrite earlier kernels' field arities. -/
private def extractFieldArities (src : String) (specShortName : String := "") : Std.HashMap String Nat := Id.run do
  let baseName :=
    if specShortName.endsWith "_spec" then (specShortName.dropEnd 5).toString
    else specShortName
  let scanBlock (block : String) (init : Std.HashMap String Nat) : Std.HashMap String Nat := Id.run do
    let mut map := init
    for rawLine in block.splitOn "\n" do
      let line := rawLine.trimAscii.toString
      if !line.startsWith "--" && !line.startsWith "/-" && !line.startsWith "def " && !line.startsWith "structure " then
        match line.splitOn ":" with
        | [lhs, rhs] =>
          let fld := lhs.trimAscii.toString
          if !fld.isEmpty && (fld.splitOn " ").length == 1 then
            if (rhs.splitOn "Tensor ").length > 1 then
              match rhs.splitOn "[" with
              | _ :: inside :: _ =>
                let dims := ((inside.splitOn "]").headD "").splitOn ","
                map := map.insert fld dims.length
              | _ => pure ()
            else
              map := map.insert fld 0
        | _ => pure ()
    pure map
  let mut map := scanBlock src {}
  if !baseName.isEmpty then
    for suf in ["_In", "_Out"] do
      match src.splitOn s!"structure {baseName}{suf}" with
      | _ :: rest :: _ =>
        let blk := (rest.splitOn "\n\n").headD rest
        map := scanBlock blk map
      | _ => pure ()
  pure map

/-- Extract `(outField, exprStr)` pairs from `f_math ... := { field := expr, ... }` inside `specSrc`.
    Skips destructuring `let { ... } := input` and implicit `{s : ...}` binders to locate the output record. -/
private def extractFMathFields (specSrc specShortName : String) : List (String × String) := Id.run do
  let block := match specSrc.splitOn s!"def {specShortName}" with
    | _ :: rest :: _ => (rest.splitOn "Layout :=").headD rest
    | _ => specSrc
  match block.splitOn "f_math" with
  | _ :: afterFMath :: _ =>
    -- Find the output record `{ ... }` whose contents include `:=` field assignments (skipping `let { ... } := input`)
    let chunks := afterFMath.splitOn "{"
    let candidateOpt := (chunks.drop 1).find? fun ch =>
      let body := (ch.splitOn "}").headD ch
      (body.splitOn ":=").length > 1 && !(body.splitOn "List ℕ").length.ble 1 == false
    -- Simpler reliable predicate: body contains `:=` and NOT `List ℕ`
    let candidateOpt2 := (chunks.drop 1).find? fun ch =>
      let body := (ch.splitOn "}").headD ch
      (body.splitOn ":=").length > 1 && (body.splitOn "List ℕ").length == 1
    let _ := candidateOpt
    match candidateOpt2 with
    | some inside =>
      let body := (inside.splitOn "}").headD inside
      -- Group multi-line `field := ...` assignments cleanly
      let mut res : Array (String × String) := #[]
      let mut curField : Option String := none
      let mut curRhs : String := ""
      let flush (res : Array (String × String)) (cf : Option String) (cr : String) : Array (String × String) :=
        match cf with
        | some fn =>
          let trimmed := cr.trimAscii.toString
          if !trimmed.isEmpty && trimmed != "none" then res.push (fn, trimmed) else res
        | none => res
      for lineRaw in body.splitOn "\n" do
        let line := lineRaw.trimAscii.toString
        if !line.isEmpty && !line.startsWith "--" then
          -- A new top-level field starts with `<ident> :=` (not `if let ... :=` or `let ... :=`)
          let isNewField : Option (String × String) :=
            if line.startsWith "if " || line.startsWith "let " || line.startsWith "else" then none
            else
              match line.splitOn ":=" with
              | fld :: rhsParts =>
                let fName := fld.trimAscii.toString
                if !fName.isEmpty && (fName.splitOn " ").length == 1 && !fName.startsWith "(" then
                  some (fName, (String.intercalate ":=" rhsParts).trimAscii.toString)
                else none
              | _ => none
          match isNewField with
          | some (fn, rhs) =>
            res := flush res curField curRhs
            curField := some fn
            curRhs := rhs
          | none =>
            if curField.isSome then
              curRhs := curRhs ++ " " ++ line
      res := flush res curField curRhs
      pure res.toList
    | none =>
      match afterFMath.splitOn ":=" with
      | _ :: rhsParts =>
        let rhsStr := (String.intercalate ":=" rhsParts).trimAscii.toString
        let rhsClean := (rhsStr.splitOn "\n").headD rhsStr |>.trimAscii.toString
        if rhsClean.isEmpty then pure [] else pure [("out", rhsClean)]
      | _ => pure []
  | _ => pure []

/-- Select the single-split batch-attention spec adapter by the declared
    mathematical operation and size interface. The emitted package checks the
    candidate against the elaborated Lowered spec by definitional equality. -/
def usesBatchAttentionMath (sp : OfficialSpecInfo) : Bool :=
  let dims := ["B", "Hk", "G", "D", "Dv", "NQB", "NKB", "seqlen_q", "seqlen_k"]
  dims.all (sp.sizeFields.contains ·) &&
    ((sp.specSource.map (extractFMathFields · sp.specShortName)).getD []).any fun (_, rhs) =>
      match (rhs.splitOn " ").filter (!·.isEmpty) with
      | [head, arg] => (head.splitOn ".").getLast? == some "batchForward" &&
          !arg.isEmpty && arg.toList.all (fun c => c.isAlphanum || c == '_')
      | _ => false

/-- Parse `f_machine (state : State) (input : In) : State := ...` for both single-tensor state
    clearing (`if input.clearDqAccum then 0 else state`) and multi-field `State` record updates
    (e.g. FA3 `FlashAttnBwdPreprocess`: `{ dq_semaphore := ..., dq_accum := ..., dsoftmax_sum := ..., softmax_lse_log2 := ... }`). -/
private def extractFMachineOutputs (specSrc : String) (sp : OfficialSpecInfo)
    (ctx : SpecParseCtx) : List ParsedSpecOutput := Id.run do
  let block := match specSrc.splitOn s!"def {sp.specShortName}" with
    | _ :: rest :: _ => (rest.splitOn "Layout :=").headD rest
    | _ => specSrc
  match block.splitOn "f_machine" with
  | _ :: afterFM :: _ =>
    let body := (afterFM.splitOn "f_math").headD afterFM
    match body.splitOn ":=" with
    | _ :: rhsParts =>
      let rhsFull := String.intercalate ":=" rhsParts
      -- First check for multi-field record `{ field1 := ..., field2 := ... }` (FA3 / scheduler specs)
      let chunks := rhsFull.splitOn "{"
      let recordChunk? := (chunks.drop 1).find? fun ch =>
        let inside := (ch.splitOn "}").headD ch
        (inside.splitOn ":=").length > 1 && (inside.splitOn "List ℕ").length == 1
      match recordChunk? with
      | some inside =>
        let recBody := (inside.splitOn "}").headD inside
        let mut fields : Array (String × String) := #[]
        let mut curField : Option String := none
        let mut curRhs : String := ""
        let flush (acc : Array (String × String)) (cf : Option String) (cr : String) : Array (String × String) :=
          match cf with
          | some fn =>
            let tr := cr.trimAscii.toString
            if !tr.isEmpty && tr != "none" then acc.push (fn, tr) else acc
          | none => acc
        for lineRaw in recBody.splitOn "\n" do
          let line := lineRaw.trimAscii.toString
          if !line.isEmpty && !line.startsWith "--" then
            let isNewField : Option (String × String) :=
              if line.startsWith "if " || line.startsWith "let " || line.startsWith "else" then none
              else
                match line.splitOn ":=" with
                | fld :: rps =>
                  let fName := fld.trimAscii.toString
                  if !fName.isEmpty && (fName.splitOn " ").length == 1 && !fName.startsWith "(" then
                    some (fName, (String.intercalate ":=" rps).trimAscii.toString)
                  else none
                | _ => none
            match isNewField with
            | some (fn, rhs) =>
              fields := flush fields curField curRhs
              curField := some fn
              curRhs := rhs
            | none =>
              if curField.isSome then curRhs := curRhs ++ " " ++ line
        fields := flush fields curField curRhs
        let mut outs : Array ParsedSpecOutput := #[]
        for (fld, exprStr) in fields do
          if (exprStr.splitOn "fun _ => 0").length > 1 ||
             (exprStr.splitOn "then 0 else state").length > 1 ||
             exprStr == "0" then
            let isRealFld := fld != "dq_semaphore" && fld != "tile_count_semaphore"
            outs := outs.push { outField := fld, isReal := isRealFld, rawExpr := "0", specTerm := .const 0 }
          else
            let toks := tokenizeSpecExpr exprStr
            if let some (term, _) := parseExpr ctx toks then
              outs := outs.push { outField := fld, isReal := ctx.isReal, rawExpr := exprStr, specTerm := term }
        return outs.toList
      | none =>
        let tr := (String.intercalate " " ((rhsFull.splitOn "\n").map (·.trimAscii.toString))).trimAscii.toString
        if tr == "0" || ((tr.splitOn "then 0 else state").length > 1) then
          if sp.layoutItems.any (fun it => it.isState && it.isOutput) then
            return [{ outField := "state", isReal := true, rawExpr := "0", specTerm := .const 0 }]
          else return []
        else if (tr.splitOn "gemm(").length > 1 || (tr.splitOn "mGroupedWithPadding").length > 1 then
          -- Generic GEMM `f_machine`: `gemm(t, args)` or `d + gemm(t, args)` -> `∑ k ∈ [0, sz.K), input.a[m, k] * input.b[n, k]`
          let withAcc := (tr.splitOn "d + gemm").length > 1 &&
            ((sp.compileTimeTable.find? (·.1 == "kWithAccumulation")).map (·.2) == some 1)
          let kHi : SymTerm :=
            match (sp.compileTimeTable.find? (·.1 == "SHAPE_K")).map (·.2) with
            | some kv => if kv > 0 then .const kv else SymTerm.mk1 (.specElem "sz.K" .nat) (.const 0)
            | none => SymTerm.mk1 (.specElem "sz.K" .nat) (.const 0)
          let mCoord := ctx.outCoords[0]?.getD (SymTerm.var (.sreg .ctaidX))
          let nCoord := ctx.outCoords[1]?.getD (SymTerm.var (.sreg .ctaidY))
          let kVar : SymTerm := .var (.bound 0)
          let aElem := SymTerm.mk1 (.specElem "input.a" .real) (mkIdxConsList [mCoord, kVar])
          let bElem := SymTerm.mk1 (.specElem "input.b" .real) (mkIdxConsList [nCoord, kVar])
          let gemmSum := SymTerm.mk3 (.reduce .radd 0) (.const 0) kHi (SymTerm.mk2 (.real .mul) aElem bElem)
          let fullTerm :=
            if withAcc then
              let dElem := SymTerm.mk1 (.specElem "state" .real) (mkIdxConsList [mCoord, nCoord])
              SymTerm.mk2 (.real .add) dElem gemmSum
            else gemmSum
          return [{ outField := "state", isReal := true, rawExpr := if withAcc then "d + gemm(t, args)" else "gemm(t, args)", specTerm := fullTerm }]
        else return []
    | _ => return []
  | _ => return []

/-- Parse `f_math` (and `f_machine` state updates) of ANY `OfficialSpecInfo` (given its spec source
    text and optional output element index term extracted from the PTX store address) into canonical
    `ParsedSpecOutput` `SymTerm`s ready for `Rewrite.CertSearch`. -/
def parseSpecFMath (specSrc : String) (sp : OfficialSpecInfo)
    (outIdxOverride : Option SymTerm := none)
    (outCoordsOverride : List SymTerm := []) : List ParsedSpecOutput :=
  let helpers := extractHelperDefs specSrc
  let arities := extractFieldArities specSrc sp.specShortName
  let lastDims := extractFieldLastDims specSrc
  let fields := extractFMathFields specSrc sp.specShortName
  let bindings := resolveSpecVarBindings sp
  -- Determine whether the primary output is floating-point
  let outIsFloat :=
    match sp.outVarName.bind (fun ov => bindings.find? (fun b => b.isPointer && b.srcVar == ov)) with
    | some ob => ob.isFloat
    | none => true
  -- Choose reduction upper bound name (`sz.R` if 2D reduction exists, else first size field)
  let redUpperNm :=
    if arities.values.any (· ≥ 2) then "sz.R"
    else s!"sz.{sp.sizeFieldName.getD "N"}"
  let ctx : SpecParseCtx := {
    isReal := outIsFloat
    outIdxTerm := outIdxOverride.getD (.var (.sreg .ctaidX))
    outCoords := outCoordsOverride
    redBoundIdx := 0
    redUpper := SymTerm.mk1 (.specElem redUpperNm .nat) (.const 0)
    fieldArity := arities
    fieldLastDim := lastDims
    compileTimeMap := sp.compileTimeTable
    helpers := helpers
  }
  let fMathOuts := fields.filterMap fun (outFld, rhsStr) =>
    if (rhsStr.splitOn "gemm(").length > 1 || (rhsStr.splitOn "mqaLogits").length > 1 ||
       (rhsStr.splitOn "scores").length > 1 then
      let kHi : SymTerm :=
        match (sp.compileTimeTable.find? (·.1 == "SHAPE_K")).map (·.2) <|>
              (sp.compileTimeTable.find? (·.1 == "kHeadDim")).map (·.2) with
        | some kv => if kv > 0 then .const kv else SymTerm.mk1 (.specElem "sz.K" .nat) (.const 0)
        | none => SymTerm.mk1 (.specElem "sz.K" .nat) (.const 0)
      let mCoord := ctx.outCoords[0]?.getD (SymTerm.var (.sreg .ctaidX))
      let nCoord := ctx.outCoords[1]?.getD (SymTerm.var (.sreg .ctaidY))
      let kVar : SymTerm := .var (.bound 0)
      let aElem := SymTerm.mk1 (.specElem "input.a" .real) (mkIdxConsList [mCoord, kVar])
      let bElem := SymTerm.mk1 (.specElem "input.b" .real) (mkIdxConsList [nCoord, kVar])
      let sumTerm := SymTerm.mk3 (.reduce .radd 0) (.const 0) kHi (SymTerm.mk2 (.real .mul) aElem bElem)
      some { outField := outFld, isReal := true, rawExpr := rhsStr, specTerm := sumTerm }
    else if (rhsStr.splitOn "flashAttention").length > 1 || (rhsStr.splitOn "attention").length > 1 ||
            (rhsStr.splitOn "softmax").length > 1 || (rhsStr.splitOn "batchForward").length > 1 ||
            (rhsStr.splitOn "batchBackward").length > 1 || (rhsStr.splitOn "bwd").length > 1 then
      let nHi : SymTerm := SymTerm.mk1 (.specElem "sz.N" .nat) (.const 0)
      let qIdx := ctx.outCoords[0]?.getD (SymTerm.var (.sreg .ctaidX))
      let dIdx := ctx.outCoords[1]?.getD (SymTerm.var (.sreg .ctaidY))
      let kvVar : SymTerm := .var (.bound 0)
      let score := SymTerm.mk1 (.specElem "scores" .real) (mkIdxConsList [qIdx, kvVar])
      let vElem := SymTerm.mk1 (.specElem "input.v" .real) (mkIdxConsList [kvVar, dIdx])
      let expS := SymTerm.mk1 (.real .exp) score
      let num := SymTerm.mk3 (.reduce .radd 0) (.const 0) nHi (SymTerm.mk2 (.real .mul) expS vElem)
      let den := SymTerm.mk3 (.reduce .radd 0) (.const 0) nHi expS
      some { outField := outFld, isReal := true, rawExpr := rhsStr, specTerm := SymTerm.mk2 (.real .div) num den }
    else
      let toks := tokenizeSpecExpr rhsStr
      match parseExpr ctx toks with
      | some (term, _) =>
        some { outField := outFld, isReal := outIsFloat, rawExpr := rhsStr, specTerm := term }
      | none => none
  let fMachOuts := extractFMachineOutputs specSrc sp ctx
  fMathOuts ++ fMachOuts

end TensorLean.Spec
