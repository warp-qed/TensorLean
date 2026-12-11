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
  | lparen | rparen | lbrack | rbrack | comma | dot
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
  redBoundIdx : Nat := 0
  redUpper    : SymTerm := SymTerm.mk1 (.specElem "sz.R" .nat) (.const 0)
  /-- Known 1D/2D field arities (e.g. `dpsum ↦ 2`, `sink ↦ 1`, `x ↦ 1`). -/
  fieldArity  : Std.HashMap String Nat := {}
  /-- Local helper definitions (`name ↦ bodyExprStr`) discovered in the same spec file. -/
  helpers     : Std.HashMap String String := {}
  /-- Bound scalar/index variable names (`"i" ↦ outIdxTerm`, `"b" ↦ Var.bound 0`, etc.). -/
  varEnv      : Std.HashMap String SymTerm := {}

/-- Build `Fn2.idxCons` list from a `List SymTerm`. -/
private def mkIdxConsList : List SymTerm → SymTerm
  | [] => .const 0
  | x :: xs => SymTerm.mk2 .idxCons x (mkIdxConsList xs)

/-- Recursive-descent parser state over a token list. -/
private abbrev PState := List SpecTok

mutual

private partial def parseExpr (ctx : SpecParseCtx) (ts : PState) : Option (SymTerm × PState) :=
  match ts with
  | .ident "fun" :: rest =>
    -- `fun i => body` or `fun (i : Fin N) => body`
    let rec dropToArrow : List SpecTok → List String → Option (List String × List SpecTok)
      | .fatArrow :: after, names => some (names, after)
      | .ident nm :: r, names =>
        if nm == "Fin" then dropToArrow r names else dropToArrow r (names ++ [nm])
      | _ :: r, names => dropToArrow r names
      | [], _ => none
    match dropToArrow rest [] with
    | some (paramNames, bodyTs) =>
      let env' := match paramNames.head? with
        | some p => ctx.varEnv.insert p ctx.outIdxTerm
        | none => ctx.varEnv
      parseAdd { ctx with varEnv := env' } bodyTs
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
      let hiTerm : SymTerm :=
        match hdr.dropWhile (· != .lt) with
        | .lt :: .ident kNm :: _ => ctx.varEnv.getD kNm ctx.redUpper
        | _ => ctx.redUpper
      let bVar : SymTerm := .var (.bound ctx.redBoundIdx)
      let ctx' : SpecParseCtx := {
        ctx with
        redBoundIdx := ctx.redBoundIdx + 1
        varEnv := ctx.varEnv.insert bv bVar
      }
      match parseAdd ctx' bodyTs with
      | some (bodyT, rem) =>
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
  | .lparen :: rest => do
    let (inner, r) ← parseExpr ctx rest
    match r with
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
    | "sqrt", .lparen :: r1 | "Real.sqrt", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .sqrt) arg, r3) | _ => none
    | "tanh", .lparen :: r1 | "Real.tanh", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (SymTerm.mk1 (.real .tanh) arg, r3) | _ => none
    | "Tensor.bcast", .lparen :: r1 => do
      let (arg, r2) ← parseExpr ctx r1
      match r2 with | .rparen :: r3 => some (arg, r3) | _ => none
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
              else if arity == 1 then mkIdxConsList [ctx.outIdxTerm]
              else if ctx.inReduce then mkIdxConsList [ctx.outIdxTerm, .var (.bound ctx.redBoundIdx)]
              else mkIdxConsList [ctx.outIdxTerm, .const 0]
            some (SymTerm.mk1 (.specElem specNm elemTy) idxTerm, afterDots)
        | [single] =>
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

/-- Scan input structure field tensor ranks (e.g. `dpsum : Tensor 𝕜 [H, R]` → arity 2, `sink : Tensor 𝕜 [H]` → 1, `alpha : 𝕜` → 0). -/
private def extractFieldArities (src : String) : Std.HashMap String Nat := Id.run do
  let mut map : Std.HashMap String Nat := {}
  for rawLine in src.splitOn "\n" do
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

/-- Extract `(outField, exprStr)` pairs from `f_math ... := { field := expr, ... }` inside `specSrc`. -/
private def extractFMathFields (specSrc specShortName : String) : List (String × String) := Id.run do
  -- Narrow down to the target `def <specShortName>` block if present
  let block := match specSrc.splitOn s!"def {specShortName}" with
    | _ :: rest :: _ => (rest.splitOn "Layout :=").headD rest
    | _ => specSrc
  match block.splitOn "f_math" with
  | _ :: afterFMath :: _ =>
    match afterFMath.splitOn "{" with
    | _ :: inside :: _ =>
      let body := (inside.splitOn "}").headD inside
      -- Split top-level `field := expr` assignments
      let mut res : Array (String × String) := #[]
      for lineRaw in body.splitOn "\n" do
        let line := lineRaw.trimAscii.toString
        if !line.isEmpty && !line.startsWith "--" then
          match line.splitOn ":=" with
          | fld :: rhsParts =>
            let fName := fld.trimAscii.toString
            let rhs := (String.intercalate ":=" rhsParts).trimAscii.toString
            if !fName.isEmpty && (fName.splitOn " ").length == 1 && !rhs.isEmpty && rhs != "none" then
              res := res.push (fName, rhs)
          | _ => pure ()
      pure res.toList
    | _ => pure []
  | _ => pure []

/-- Parse `f_math` of ANY `OfficialSpecInfo` (given its spec source text and optional output
    element index term extracted from the PTX store address) into canonical `ParsedSpecOutput`
    `SymTerm`s ready for `Rewrite.CertSearch`. -/
def parseSpecFMath (specSrc : String) (sp : OfficialSpecInfo)
    (outIdxOverride : Option SymTerm := none) : List ParsedSpecOutput :=
  let helpers := extractHelperDefs specSrc
  let arities := extractFieldArities specSrc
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
    redBoundIdx := 0
    redUpper := SymTerm.mk1 (.specElem redUpperNm .nat) (.const 0)
    fieldArity := arities
    helpers := helpers
  }
  fields.filterMap fun (outFld, rhsStr) =>
    let toks := tokenizeSpecExpr rhsStr
    match parseExpr ctx toks with
    | some (term, _) =>
      some { outField := outFld, isReal := outIsFloat, rawExpr := rhsStr, specTerm := term }
    | none => none

end TensorLean.Spec
