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

/-- Score how well a PTX `.entry` name matches the enclosing file path (for multi-entry PTX files
    such as FA3 `FlashAttnBwdSm90/.../kernel.ptx` that bundle Preprocess + Mainloop + Postprocess). -/
private def entryPathScore (ptxPath : System.FilePath) (entryName : String) : Nat :=
  let parts := ptxPath.toString.splitOn "/"
  -- Match the kernel family directory (typically 2nd-to-last component: `.../<Kernel>/<Hash>/kernel.ptx`)
  let targetDir? := match parts.reverse with
    | _ :: _ :: kern :: _ => some kern
    | _ :: kern :: _ => some kern
    | _ => none
  match targetDir? with
  | some kd =>
    if kd.isEmpty then 0
    else if (entryName.splitOn kd).length > 1 then 100 + kd.length
    else if (entryName.toLower.splitOn kd.toLower).length > 1 then 50 + kd.length
    else 0
  | none => 0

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
      | [] => pure (.error s!"No `.entry` kernel found in {ptxPath}")
      | [k] => pure (.ok (src, k))
      | k0 :: rest =>
        let best := rest.foldl (init := (k0, entryPathScore ptxPath k0.name)) fun (bk, bs) k =>
          let sc := entryPathScore ptxPath k.name
          if sc > bs then (k, sc) else (bk, bs)
        let k := best.1
        let sliced := TensorLean.Cert.extractSingleEntryPtx src k.name
        pure (.ok (if sliced.isEmpty then src else sliced, k))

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
  | "inspect-spec" :: modStr :: rest =>
    let entry? := parseFlag rest "--entry"
    match ← TensorLean.Spec.extractMetaMemSpecs modStr entry? with
    | .error e =>
      IO.eprintln s!"MetaM spec extraction error: {e}"
      return 1
    | .ok specs =>
      IO.println s!"Extracted {specs.length} MemSpec declaration(s) from `{modStr}` via Lean 4 MetaM:"
      for (sp, idx) in specs.zipIdx do
        IO.println s!"\n--- Entry #{idx + 1} ---"
        IO.println sp.formatSummary
      return 0
  | "inspect" :: ptxStr :: rest =>
    let entry? := parseFlag rest "--entry"
    let spec? := parseFlag rest "--spec"
    let specFile? := parseFlag rest "--spec-file"
    let sourceFile? := parseFlag rest "--source-file"
    let assertedPtx? := parseFlag rest "--asserted-ptx"
    let enableSmt := !(rest.contains "--no-smt")
    let enableMetaSpec := !(rest.contains "--no-meta-spec")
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
        let varMap := (specInfo.map (fun sp => (TensorLean.Spec.deriveSpecMeta sp).sourceVarToLean)).getD []
        let srcAsserts ← match sourceFile? with
          | none => pure TensorLean.Spec.SourceAssertBundle.empty
          | some sf =>
            match ← TensorLean.Spec.loadSourceAssertsForPtx sf ptxSrc assertedPtx? varMap with
            | .ok b =>
              if !b.codegenDiffs.isEmpty then
                IO.eprintln s!"Error: TENSORLEAN_ASSERT modified PTX codegen: {b.codegenDiffs}"
                return 1
              pure b
            | .error e =>
              IO.eprintln s!"Error loading in-operator source asserts from {sf}: {e}"
              return 1
        match ← runPipelineIO k (specInfo := specInfo) (sourceAsserts := srcAsserts) (enableSmt := enableSmt) (enableMetaSpec := enableMetaSpec) with
        | .error e =>
          IO.eprintln s!"Pipeline error: {e}"
          return 1
        | .ok report =>
          IO.println report.formatSummary
          if rest.contains "--debug-writes" then
            IO.println s!"--- specMeta.layouts4D: {reprStr report.specMeta.layouts4D}"
            IO.println s!"--- specMeta.sizeConstEqs: {reprStr report.specMeta.sizeConstEqs}"
            IO.println s!"--- specMeta.inputRanges: {reprStr report.specMeta.inputRanges}"
            for (site, outFld, _, plan) in report.rewritePlans do
              if !plan.joined then
                IO.println s!"[UNJOINED site={site} field={outFld}]"
                IO.println s!"  normK: {(plan.normKernel.render.take 350).toString}"
                IO.println s!"  normS: {(plan.normSpec.render.take 350).toString}"
          return 0
  | "verify" :: ptxStr :: rest =>
    let entry? := parseFlag rest "--entry"
    let out? := parseFlag rest "--out"
    let spec? := parseFlag rest "--spec"
    let specFile? := parseFlag rest "--spec-file"
    let sourceFile? := parseFlag rest "--source-file"
    let assertedPtx? := parseFlag rest "--asserted-ptx"
    let enableSmt := !(rest.contains "--no-smt")
    let enableMetaSpec := !(rest.contains "--no-meta-spec")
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
        let varMap := (specInfo.map (fun sp => (TensorLean.Spec.deriveSpecMeta sp).sourceVarToLean)).getD []
        let srcAsserts ← match sourceFile? with
          | none => pure TensorLean.Spec.SourceAssertBundle.empty
          | some sf =>
            match ← TensorLean.Spec.loadSourceAssertsForPtx sf ptxSrc assertedPtx? varMap with
            | .ok b =>
              if !b.codegenDiffs.isEmpty then
                IO.eprintln s!"Error: TENSORLEAN_ASSERT modified PTX codegen: {b.codegenDiffs}"
                return 1
              pure b
            | .error e =>
              IO.eprintln s!"Error loading in-operator source asserts from {sf}: {e}"
              return 1
        match ← runPipelineIO k (specInfo := specInfo) (sourceAsserts := srcAsserts) (enableSmt := enableSmt) (enableMetaSpec := enableMetaSpec) with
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
    IO.eprintln "  tensorlean inspect      <kernel.ptx> [--entry <name>] [--spec <Lowered.Module>] [--spec-file <Spec.lean>] [--source-file <op.cu>] [--asserted-ptx <asserted.ptx>] [--no-smt] [--no-meta-spec]"
    IO.eprintln "  tensorlean verify       <kernel.ptx> [--entry <name>] [--spec <Lowered.Module>] [--spec-file <Spec.lean>] [--source-file <op.cu>] [--asserted-ptx <asserted.ptx>] [--out <dir>] [--no-smt] [--no-meta-spec]"
    IO.eprintln "  tensorlean inspect-spec <Lowered.Module> [--entry <name>]"
    return 1
