import TensorLean.SMT.Encoder

/-!
# External SMT Solver Runner & Model Parser (`TensorLean.SMT.Solver`)

Runs Z3 (auto-discovered on `PATH` or local `.pixi/envs/default/bin/z3`) or cvc5 on SMT-LIB2
scripts emitted by `TensorLean.SMT.Encoder`, parses concrete `sat` models (both `Int` and
`(_ BitVec 64)` literals), and provides structured `SmtPipelineSummary` reporting for `Pipeline`.
-/

namespace TensorLean.SMT

open PtxSem.Symbolic

/-- Concrete variable assignment extracted from a solver `(get-model)` output. -/
abbrev SmtModel := List (String × Int)

/-- Result returned by an external SMT solver. -/
inductive SmtOutcome where
  | unsat
  | sat (rawModel : String) (parsed : SmtModel := [])
  | unknown (detail : String)
  | error (msg : String)
  deriving Repr

/-- Aggregated online SMT verification statistics recorded on `PipelineReport`. -/
structure SmtPipelineSummary where
  enabled           : Bool := true
  solverAvailable   : Bool := false
  solverPath        : String := ""
  drfQueried        : Nat := 0
  drfProvedDisjoint : Nat := 0
  drfSatWitnesses   : List (Nat × Nat × SmtModel) := []
  drfUnknown        : Nat := 0
  rankingQueried    : Nat := 0
  rankingProved     : Nat := 0
  bugQueries        : Nat := 0
  bugSatCount       : Nat := 0
  deriving Repr

private def hexCharVal (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c && c ≤ 'f' then some (10 + c.toNat - 'a'.toNat)
  else if 'A' ≤ c && c ≤ 'F' then some (10 + c.toNat - 'A'.toNat)
  else none

private def parseHexNat? (s : String) : Option Nat :=
  s.toList.foldlM (init := 0) fun acc c => do
    let d ← hexCharVal c
    pure (acc * 16 + d)

private def parseBinNat? (s : String) : Option Nat :=
  s.toList.foldlM (init := 0) fun acc c =>
    if c == '0' then some (acc * 2)
    else if c == '1' then some (acc * 2 + 1)
    else none

/-- Parse an SMT-LIB2 numeric value token (`123`, `(- 5)`, `#x00001004`, `#b0101`). -/
def parseSmtValue? (raw : String) : Option Int :=
  let s := raw.trimAscii.toString
  if s.startsWith "#x" then
    (parseHexNat? (s.drop 2).toString).map Int.ofNat
  else if s.startsWith "#b" then
    (parseBinNat? (s.drop 2).toString).map Int.ofNat
  else if s.startsWith "(- " && s.endsWith ")" then
    let inner := ((s.drop 3).toString.dropEnd 1).toString.trimAscii.toString
    inner.toNat?.map fun n => -(Int.ofNat n)
  else
    s.toInt?

/-- Parse `(define-fun <name> () <sort> <value>)` entries from Z3 `(get-model)` output. -/
def parseSmtModel (modelText : String) : SmtModel := Id.run do
  let chunks := (modelText.splitOn "(define-fun ").drop 1
  let mut out : Array (String × Int) := #[]
  for ch in chunks do
    let flat := ch.replace "\n" " " |>.replace "\r" " "
    let parts := (flat.splitOn " ").filter (!·.isEmpty)
    if let some name := parts.head? then
      -- Value lies after `Int` or `(_ BitVec 64)` and before the closing `)` of `define-fun`.
      let afterSort? : Option String :=
        if (flat.splitOn "(_ BitVec 64)").length > 1 then
          (flat.splitOn "(_ BitVec 64)").drop 1 |>.head?
        else if (flat.splitOn " Int ").length > 1 then
          (flat.splitOn " Int ").drop 1 |>.head?
        else none
      if let some afterSort := afterSort? then
        let trimmed := afterSort.trimAscii.toString
        -- Strip outer closing `)` of `define-fun` (preserving `(- N)` if negative)
        let valStr :=
          if trimmed.startsWith "(- " then
            match trimmed.splitOn ")" with
            | first :: _ => first ++ ")"
            | [] => trimmed
          else
            match trimmed.splitOn ")" with
            | first :: _ => first
            | [] => trimmed
        if let some v := parseSmtValue? valStr then
          out := out.push (name, v)
  return out.toList

/-- Probe for an available Z3 binary (`z3` on `PATH`, or repo-local `.pixi/envs/default/bin/z3`). -/
def findZ3Binary : IO (Option String) := do
  let candidates := [
    "z3",
    ".pixi/envs/default/bin/z3",
    "../.pixi/envs/default/bin/z3"
  ]
  for cmd in candidates do
    try
      let out ← IO.Process.output { cmd := cmd, args := #["--version"] }
      if out.exitCode == 0 then
        return some cmd
    catch _ =>
      pure ()
  return none

/-- Invoke an external SMT-LIB2 solver (default auto-discovered `z3`) on `script` with timeout. -/
def runSolver (script : String) (solverCmd? : Option String := none) (timeoutSec : Nat := 2) :
    IO SmtOutcome := do
  let solverCmd ← match solverCmd? with
    | some c => pure c
    | none =>
      match ← findZ3Binary with
      | some c => pure c
      | none => return .error "no z3 binary found on PATH or .pixi/envs/default/bin/z3"
  try
    let args : Array String := #[s!"-T:{max 1 timeoutSec}", "-in"]
    let child ← IO.Process.spawn {
      cmd := solverCmd
      args := args
      stdin := .piped
      stdout := .piped
      stderr := .piped
    }
    child.stdin.putStr script
    child.stdin.flush
    let (_, child) ← child.takeStdin
    let out ← child.stdout.readToEnd
    let err ← child.stderr.readToEnd
    let code ← child.wait
    let trimmed := out.trimAscii.toString
    let firstLine := (trimmed.splitOn "\n").headD "" |>.trimAscii.toString
    if firstLine == "unsat" then
      pure .unsat
    else if firstLine == "sat" then
      pure (.sat trimmed (parseSmtModel trimmed))
    else if firstLine == "unknown" || firstLine == "timeout" then
      pure (.unknown trimmed)
    else
      pure (.error s!"solver exited with code {code}: {trimmed} {err.trimAscii.toString}")
  catch e =>
    pure (.error s!"failed to invoke `{solverCmd}`: {e}")

end TensorLean.SMT
