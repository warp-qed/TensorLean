import TensorLean.SMT.Encoder

/-!
# External SMT Solver Runner (`TensorLean.SMT.Solver`)

Runs Z3 or cvc5 on SMT-LIB2 scripts emitted by `TensorLean.SMT.Encoder` and returns a structured
`SmtOutcome` (`unsat`, `sat`, `unknown`, or `error`).
-/

namespace TensorLean.SMT

/-- Result returned by an external SMT solver. -/
inductive SmtOutcome where
  | unsat
  | sat (model : String)
  | unknown (detail : String)
  | error (msg : String)
  deriving Repr

/-- Invoke an external SMT-LIB2 solver (default `z3 -in`) on `script`. -/
def runSolver (script : String) (solverCmd : String := "z3") (args : Array String := #["-in"]) :
    IO SmtOutcome := do
  try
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
      pure (.sat trimmed)
    else if firstLine == "unknown" then
      pure (.unknown trimmed)
    else
      pure (.error s!"solver exited with code {code}: {trimmed} {err.trimAscii.toString}")
  catch e =>
    pure (.error s!"failed to invoke `{solverCmd}`: {e}")

end TensorLean.SMT
