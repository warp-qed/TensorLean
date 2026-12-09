import TensorLean

/-!
# TensorLean Reconstruction CLI Executable (`Main.lean`)

Usage:
  lake exe tensorlean inspect <kernel.ptx> [--entry <name>]
  lake exe tensorlean verify  <kernel.ptx> [--entry <name>] [--out <dir>]
-/

open Frontend TensorLean.Check

private def parseFlag (args : List String) (flag : String) : Option String :=
  match args with
  | [] => none
  | a :: b :: rest => if a == flag then some b else parseFlag (b :: rest) flag
  | [_] => none

private def loadKernel (ptxPath : System.FilePath) (entry? : Option String) : IO (Except String (String × Kernel)) := do
  let src ← IO.FS.readFile ptxPath
  match entry? with
  | some name =>
    let sliced := TensorLean.Cert.extractSingleEntryPtx src name
    match Frontend.parseEntry sliced name with
    | .ok k => pure (.ok (sliced, k))
    | .error _ =>
      match Frontend.parseEntry src name with
      | .ok k => pure (.ok (src, k))
      | .error e => pure (.error e)
  | none =>
    match Frontend.parseModule src with
    | .error e => pure (.error e)
    | .ok m =>
      match m.kernels with
      | k :: _ => pure (.ok (src, k))
      | [] => pure (.error s!"No `.entry` kernel found in {ptxPath}")

private def resolveSpec (entryName ptxSrc ptxStr : String)
    (specFile? specMod? : Option String) : IO (Except String (Option TensorLean.Spec.OfficialSpecInfo)) := do
  match specFile? with
  | some path =>
    match ← TensorLean.Spec.discoverExternalSpec path entryName with
    | .ok info => pure (.ok (some info))
    | .error e => pure (.error e)
  | none =>
    let info ← TensorLean.Spec.discoverOfficialSpec entryName ptxSrc ptxStr specMod?
    pure (.ok info)

def main (args : List String) : IO UInt32 := do
  match args with
  | "inspect" :: ptxStr :: rest =>
    let entry? := parseFlag rest "--entry"
    let spec? := parseFlag rest "--spec"
    let specFile? := parseFlag rest "--spec-file"
    match ← loadKernel ptxStr entry? with
    | .error e =>
      IO.eprintln s!"Error parsing PTX: {e}"
      return 1
    | .ok (ptxSrc, k) =>
      match ← resolveSpec k.name ptxSrc ptxStr specFile? spec? with
      | .error e =>
        IO.eprintln s!"Error loading external spec: {e}"
        return 1
      | .ok specInfo =>
        match runPipeline k (specInfo := specInfo) with
        | .error e =>
          IO.eprintln s!"Pipeline error: {e}"
          return 1
        | .ok report =>
          IO.println report.formatSummary
          return 0
  | "verify" :: ptxStr :: rest =>
    let entry? := parseFlag rest "--entry"
    let out? := parseFlag rest "--out"
    let spec? := parseFlag rest "--spec"
    let specFile? := parseFlag rest "--spec-file"
    match ← loadKernel ptxStr entry? with
    | .error e =>
      IO.eprintln s!"Error parsing PTX: {e}"
      return 1
    | .ok (ptxSrc, k) =>
      match ← resolveSpec k.name ptxSrc ptxStr specFile? spec? with
      | .error e =>
        IO.eprintln s!"Error loading external spec: {e}"
        return 1
      | .ok specInfo =>
        match runPipeline k (specInfo := specInfo) with
        | .error e =>
          IO.eprintln s!"Pipeline error: {e}"
          return 1
        | .ok report =>
          IO.println report.formatSummary
          if let some outDir := out? then
            let pkg := renderProofPackage ptxSrc report
            writeProofPackage outDir pkg
            IO.println s!"Exported {pkg.files.length} proof files to {outDir}"
          return 0
  | _ =>
    IO.eprintln "Usage:"
    IO.eprintln "  tensorlean inspect <kernel.ptx> [--entry <name>] [--spec <Lowered.Module>] [--spec-file <path/to/Spec.lean>]"
    IO.eprintln "  tensorlean verify  <kernel.ptx> [--entry <name>] [--spec <Lowered.Module>] [--spec-file <path/to/Spec.lean>] [--out <dir>]"
    return 1
