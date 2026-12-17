import TensorLean

/-! Run with `lake env lean --run Tests/Fa4Replay.lean <kernel.ptx>` from engine/.
Use the official SM90 forward kernel. A missed tolerance or unknown trip
count must not trigger a shorter reduction or a looser bound. -/

open TensorLean.Check TensorLean.Numerics

def main (args : List String) : IO Unit := do
  let [path] := args | throw (IO.userError "expected PTX path")
  let src ← IO.FS.readFile path
  let .ok pt := Frontend.parseModule src | throw (IO.userError "parser failed")
  let [k] := pt.kernels | throw (IO.userError "expected one kernel")
  let some sp ← TensorLean.Spec.discoverOfficialSpec k.name src path
    | throw (IO.userError "missing official spec")
  let .ok r := runPipeline k (specInfo := some sp) | throw (IO.userError "pipeline failed")
  let some model := synthesizeGemmReplaySummary r | throw (IO.userError "missing model")
  unless model.nMax == 8 && model.outFTy == .bf16 do throw (IO.userError "unexpected precision or tiles")
  IO.println s!"OK: {model.nMax} tiles, {repr model.outFTy}, {model.outName}"
  let strict := r.specMeta.outputTolerances.map fun t => { t with rtolNum := 0, atolNum := 0 }
  let swapped := r.specMeta.outputTolerances.map fun t => { t with outField := "other" }
  for (label, candidate) in [
    ("zero tolerance", { r.specMeta with outputTolerances := strict }),
    ("unrelated tolerance", { r.specMeta with outputTolerances := swapped }),
    ("partial tile", { r.specMeta with sizeConstEqs := [("D", 127)] }),
    ("unknown reduction length", { r.specMeta with sizeConstEqs := [] })] do
    unless (synthesizeGemmReplaySummary { r with specMeta := candidate }).isNone do
      throw (IO.userError s!"accepted {label}")
    IO.println s!"Rejected {label}"
