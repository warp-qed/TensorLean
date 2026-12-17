"""Orchestration driver bridging the Lean 4 reconstruction engine and ProofCore checking."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from tensorlean.toolchain import ENGINE_DIR, UPSTREAM_PROOFS_DIR, build_lean_env


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: str
    stderr: str


_CACHED_LAKE_LEAN_PATH: str | None = None


def _get_lake_lean_path(cwd: Path = ENGINE_DIR) -> str:
    global _CACHED_LAKE_LEAN_PATH
    if _CACHED_LAKE_LEAN_PATH is not None:
        return _CACHED_LAKE_LEAN_PATH
    res = run_lake(["env", "printenv", "LEAN_PATH"], cwd=cwd, timeout_s=120)
    if res.returncode == 0 and res.stdout.strip():
        _CACHED_LAKE_LEAN_PATH = res.stdout.strip()
        return _CACHED_LAKE_LEAN_PATH
    return ""


def run_lake(args: list[str], cwd: Path = ENGINE_DIR, timeout_s: int = 300) -> RunResult:
    env = build_lean_env()
    try:
        proc = subprocess.run(
            ["lake", *args],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        return RunResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    except subprocess.TimeoutExpired:
        return RunResult(returncode=124, stdout="", stderr=f"timeout after {timeout_s}s: lake {' '.join(args)}")


def run_lean_direct(
    args: list[str],
    cwd: Path = ENGINE_DIR,
    timeout_s: int = 300,
    extra_lean_path: Path | None = None,
) -> RunResult:
    env = build_lean_env()
    base_lp = _get_lake_lean_path(cwd=cwd)
    if extra_lean_path is not None:
        env["LEAN_PATH"] = f"{extra_lean_path.resolve()}:{base_lp}" if base_lp else str(extra_lean_path.resolve())
    elif base_lp:
        env["LEAN_PATH"] = base_lp
    try:
        proc = subprocess.run(
            ["lean", *args],
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        return RunResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    except subprocess.TimeoutExpired:
        return RunResult(returncode=124, stdout="", stderr=f"timeout after {timeout_s}s: lean {' '.join(args)}")


def build_engine(target: str | None = None) -> RunResult:
    args = ["build"]
    if target:
        args.append(target)
    return run_lake(args, cwd=ENGINE_DIR)


def test_engine() -> RunResult:
    return run_lake(["build", "Tests.Smoke"], cwd=ENGINE_DIR)


def run_engine_cli(args: list[str]) -> RunResult:
    exe = ENGINE_DIR / ".lake" / "build" / "bin" / "tensorlean"
    env = build_lean_env()
    lean_path = _get_lake_lean_path(cwd=ENGINE_DIR)
    if lean_path and not env.get("LEAN_PATH"):
        env["LEAN_PATH"] = lean_path
    if exe.is_file():
        try:
            proc = subprocess.run(
                [str(exe), *args],
                cwd=ENGINE_DIR.parent,
                env=env,
                text=True,
                capture_output=True,
                timeout=180,
                check=False,
            )
            return RunResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        except subprocess.TimeoutExpired:
            return RunResult(returncode=124, stdout="", stderr=f"timeout after 180s: tensorlean {' '.join(args)}")
    return run_lake(["env", "lean", "--run", "Main.lean", *args], cwd=ENGINE_DIR)


FORBIDDEN_AXIOMS = ("sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler")

REQUIRED_CORE_FILES = (
    "DataRaceFree.lean",
    "Termination.lean",
    "Concrete.lean",
    "Functional.lean",
    "Tolerance.lean",
    "Goal.lean",
)

OPTIONAL_FILES = (
    "SpecBinding.lean",
    "BugDisproof.lean",
)


def _check_vacuous_patterns(lean_file: Path) -> list[str]:
    """Reject vacuous placeholder theorems (`functional_holds : True := trivial` or `spec_f_math_sound ... := rfl`)."""
    text = lean_file.read_text(encoding="utf-8", errors="replace")
    issues: list[str] = []
    compact = " ".join(text.split())
    if "theorem functional_holds : True :=" in compact:
        issues.append("vacuous `theorem functional_holds : True`")
    if "theorem spec_f_math_sound" in compact and ":= rfl" in text:
        for line in text.splitlines():
            if "spec_f_math_sound" in line and ":= rfl" in line:
                issues.append("tautological `spec_f_math_sound ... := rfl`")
                break
        if not issues:
            idx = text.find("theorem spec_f_math_sound")
            snippet = text[idx : idx + 400]
            if ":= rfl" in snippet:
                issues.append("tautological `spec_f_math_sound ... := rfl`")
    return issues


OFFICIAL_TOP_FILES = (
    "DataRaceFree.lean",
    "Termination.lean",
    "Functional.lean",
    "Tolerance.lean",
    "Goal.lean",
)

OFFICIAL_FORBIDDEN_SOURCE_TOKENS = (
    "sorry",
    "native_decide",
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
)


@dataclass(frozen=True)
class OfficialProofInfo:
    suite: str
    kernel: str
    instance: str
    proof_dir: Path
    module_prefix: str
    goal_checks: tuple[str, ...]
    has_bug_disproof: bool
    built_olean: bool


def is_official_proof_dir(proof_dir: Path) -> bool:
    """Return True if `proof_dir` matches an official `proofs/<Suite>/<Kernel>/<Hash>/` directory
    (either a full `Goal.lean` proof package or a `BugDisproof.lean` counterexample package)."""
    if not proof_dir.is_dir():
        return False
    has_entry = (proof_dir / "Goal.lean").is_file() or (proof_dir / "BugDisproof.lean").is_file()
    return has_entry and (proof_dir / "Internal").is_dir() and (proof_dir / "kernel.ptx").is_file()


def _official_module_prefix(proof_dir: Path) -> tuple[Path, str] | None:
    """Find the enclosing `proofs/` lake root and Lean module prefix (e.g. `FA4.DSink.hash`)."""
    resolved = proof_dir.resolve()
    for root_cand in (UPSTREAM_PROOFS_DIR.resolve(), *resolved.parents):
        if (root_cand / "lakefile.toml").is_file() and (root_cand / "Lowered").is_dir():
            try:
                rel = resolved.relative_to(root_cand)
            except ValueError:
                continue
            if len(rel.parts) >= 2:
                return root_cand, ".".join(rel.parts)
    return None


def _parse_goal_checks(goal_file: Path) -> tuple[str, ...]:
    if not goal_file.is_file():
        return ()
    checks: list[str] = []
    for line in goal_file.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s.startswith("#check "):
            checks.append(s[len("#check ") :].strip())
    return tuple(checks)


def list_official_proofs(suite: str | None = None, proofs_root: Path = UPSTREAM_PROOFS_DIR) -> list[OfficialProofInfo]:
    """Enumerate all official proof instances under `proofs/<Suite>/<Kernel>/<Hash>/`."""
    root = proofs_root.resolve()
    if not root.is_dir():
        return []
    out: list[OfficialProofInfo] = []
    for kptx in sorted(root.rglob("kernel.ptx")):
        pdir = kptx.parent
        if not is_official_proof_dir(pdir):
            continue
        rel = pdir.relative_to(root)
        if len(rel.parts) != 3:
            continue
        st, kern, inst = rel.parts
        if suite and st.lower() != suite.lower():
            continue
        mod_prefix = ".".join(rel.parts)
        entry_stem = "Goal" if (pdir / "Goal.lean").is_file() else "BugDisproof"
        entry_olean = root / ".lake" / "build" / "lib" / "lean" / st / kern / inst / f"{entry_stem}.olean"
        out.append(
            OfficialProofInfo(
                suite=st,
                kernel=kern,
                instance=inst,
                proof_dir=pdir,
                module_prefix=mod_prefix,
                goal_checks=_parse_goal_checks(pdir / "Goal.lean"),
                has_bug_disproof=(pdir / "BugDisproof.lean").is_file(),
                built_olean=entry_olean.is_file(),
            )
        )
    return out


def _static_audit_official_lean(lean_file: Path) -> list[str]:
    """Check a single official Lean proof file for forbidden `sorry`/`native_decide`/custom `axiom`."""
    issues: list[str] = []
    in_block_comment = False
    for lineno, raw in enumerate(lean_file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw
        if in_block_comment:
            if "-/" in line:
                line = line.split("-/", 1)[1]
                in_block_comment = False
            else:
                continue
        while "/-" in line:
            before, after = line.split("/-", 1)
            if "-/" in after:
                line = before + " " + after.split("-/", 1)[1]
            else:
                line = before
                in_block_comment = True
                break
        if "--" in line:
            line = line.split("--", 1)[0]
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("axiom "):
            issues.append(f"L{lineno}: custom axiom declaration `{stripped[:60]}`")
        for tok in OFFICIAL_FORBIDDEN_SOURCE_TOKENS:
            if tok == "sorry":
                # Match standalone `sorry` / `sorryAx` token (avoid identifiers like `sorry_free`)
                for word in stripped.replace("(", " ").replace(")", " ").replace(",", " ").replace(":", " ").split():
                    if word in ("sorry", "sorryAx"):
                        issues.append(f"L{lineno}: forbidden `{word}`")
            elif tok in stripped:
                issues.append(f"L{lineno}: forbidden `{tok}`")
    return issues


def verify_official_proof_dir(
    proof_dir: Path,
    timeout_s: int = 600,
) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Directly verify an official `proofs/<Suite>/<Kernel>/<Hash>/` package using Lean 4's kernel:
    1. Verifies all required top-level files (`DataRaceFree`, `Termination`, `Functional`, `Tolerance`, `Goal`) exist.
    2. Audits EVERY `.lean` file in the package (including `Internal/**/*.lean`) for zero `sorry`,
       zero `native_decide`, and zero custom `axiom` declarations.
    3. Runs `lake build <Suite>.<Kernel>.<Hash>.Goal` in `proofs/` (kernel-checking the full transitive
       proof closure including all `Internal/` files and `#print axioms` / `#check` outputs) and audits
       the Lean build log for any forbidden axioms (`sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`)."""
    results: list[tuple[str, bool, str]] = []
    all_ok = True
    has_goal = (proof_dir / "Goal.lean").is_file()
    has_bug = (proof_dir / "BugDisproof.lean").is_file()
    if has_goal:
        for name in OFFICIAL_TOP_FILES:
            if not (proof_dir / name).is_file():
                results.append((name, False, f"[AUDIT FAILED] Required official proof file missing: {proof_dir / name}"))
                all_ok = False
        if not all_ok:
            return False, results
    elif not has_bug:
        return False, [("<official>", False, f"[AUDIT FAILED] Neither Goal.lean nor BugDisproof.lean in {proof_dir}")]

    # Static source audit across ALL `.lean` files (top-level + Internal/**)
    lean_files = sorted(proof_dir.rglob("*.lean"))
    static_issues: list[str] = []
    for lf in lean_files:
        rel_name = str(lf.relative_to(proof_dir))
        for iss in _static_audit_official_lean(lf):
            static_issues.append(f"{rel_name}:{iss}")
    if static_issues:
        results.append(
            (
                f"StaticAudit ({len(lean_files)} files)",
                False,
                "\n".join(static_issues[:30]),
            )
        )
        return False, results
    results.append((f"StaticAudit ({len(lean_files)} files)", True, "0 sorry, 0 native_decide, 0 custom axioms"))

    # Kernel verification via `lake build` in `proofs/`
    mod_info = _official_module_prefix(proof_dir)
    if mod_info is None:
        results.append(("<lake-root>", False, f"[AUDIT FAILED] Could not locate proofs/ lakefile.toml for {proof_dir}"))
        return False, results
    proofs_root, mod_prefix = mod_info
    targets: list[str] = []
    if has_goal:
        targets.append(f"{mod_prefix}.Goal")
    else:
        for top in ("DataRaceFree", "Termination", "Functional", "Tolerance"):
            if (proof_dir / f"{top}.lean").is_file():
                targets.append(f"{mod_prefix}.{top}")
    if has_bug:
        targets.append(f"{mod_prefix}.BugDisproof")

    for tgt in targets:
        res = run_lake(["build", tgt], cwd=proofs_root, timeout_s=timeout_s)
        combined = (res.stdout + "\n" + res.stderr).strip()
        bad = [ax for ax in FORBIDDEN_AXIOMS if ax in combined]
        ok = res.returncode == 0 and not bad
        if bad:
            combined += f"\n[AUDIT FAILED] Forbidden axioms found: {', '.join(bad)}"
        if not ok:
            all_ok = False
        results.append((tgt, ok, combined))

    # Also verify primary entry file directly via `lake env lean` so `#check`/`#print axioms` are confirmed live
    entry_file = (proof_dir / "Goal.lean") if has_goal else (proof_dir / "BugDisproof.lean")
    entry_res = run_lake(["env", "lean", str(entry_file.resolve())], cwd=proofs_root, timeout_s=timeout_s)
    entry_out = (entry_res.stdout + "\n" + entry_res.stderr).strip()
    bad_entry = [ax for ax in FORBIDDEN_AXIOMS if ax in entry_out]
    entry_ok = entry_res.returncode == 0 and not bad_entry
    if bad_entry:
        entry_out += f"\n[AUDIT FAILED] Forbidden axioms found: {', '.join(bad_entry)}"
    if not entry_ok:
        all_ok = False
    results.append((f"{entry_file.name} (#check audit)", entry_ok, entry_out))
    return all_ok, results


def classify_proof_tier(out_dir: Path) -> str:
    """Classify the exact strength of the verified proof package (no conflated PASS)."""
    if is_official_proof_dir(out_dir):
        if (out_dir / "Goal.lean").is_file():
            checks = _parse_goal_checks(out_dir / "Goal.lean")
            return f"OFFICIAL PROOF PACKAGE ({len(checks)} Goal.lean ProofCore theorems)"
        return "OFFICIAL BUG-DISPROOF PACKAGE (BugDisproof.lean + Internal/)"
    func = out_dir / "Functional.lean"
    if not func.is_file():
        return "INCOMPLETE (missing Functional.lean)"
    txt = func.read_text(encoding="utf-8", errors="replace")
    tol = out_dir / "Tolerance.lean"
    tol_txt = tol.read_text(encoding="utf-8", errors="replace") if tol.is_file() else ""
    goal = out_dir / "Goal.lean"
    goal_txt = goal.read_text(encoding="utf-8", errors="replace") if goal.is_file() else ""

    def count(src: str, name: str) -> int | None:
        m = re.search(rf"^def {name} : Nat := (\d+)$", src, re.MULTILINE)
        return int(m[1]) if m else None

    # Joined rewrite plans and numerical checks can describe different sets of writes.
    n = count(goal_txt, "totalWriteCount")
    k = count(goal_txt, "certifiedWriteCount")
    if n and k and k <= n and txt.count("theorem milestone_kl_eq_rawS") == k:
        verified = count(tol_txt, "certifiedWriteCount")
        pending = count(tol_txt, "unverifiedWriteCount")
        if k == n and verified == n and pending == 0:
            return f"FULL REWRITE + NUMERICS ({k}/{n} RewriteCert + {verified} CheckTree sites, no PTX post)"
        if k == n:
            return f"FULL REWRITE ({k}/{n} joined, separate numerics: {verified} certified, {pending} pending)"
        return f"PARTIAL REWRITE ({k}/{n} RewriteCert joined)"
    has_total_macro = (
        "Fa4BatchIndex.TotalCorrectOfMemSpec" in txt
        or "TransposeVal.TotalCorrectOfMemSpec" in txt
    )
    has_sgrid = has_total_macro or "SGridStep" in txt or "Fa4BatchIndex.Correct" in txt
    has_post = has_total_macro or ".post " in txt or "Fa4BatchIndex.Correct" in txt
    has_term = (
        has_total_macro
        or "theorem functional_terminates" in txt
        or ("g_f.Finished" in txt and "∃ g_f" in txt)
    )
    if has_sgrid and has_post and has_term:
        return "REACHABILITY + POST (some run finishes, every finished run satisfies MemSpec.post under hypotheses)"
    if has_sgrid and has_post:
        return "PARTIAL END-TO-END (SGridStep* post-memory value correctness)"
    if "theorem mma_loop_induction" in txt and "theorem functional_holds" in txt:
        has_sm = "def hasOnlineSoftmaxCocycle : Bool := true" in txt
        has_layer1 = "namespace Write0_Site0" in txt and "milestone_kl_eq_rawS" in txt
        has_write_fits = "theorem write_fits : summary.WriteErrorsFit ℝ" in tol_txt
        has_exact_coupled = "theorem exact_and_error_coupled" in tol_txt
        has_hw_inner_prod = "theorem write_hw_inner_prod_fits_tol" in tol_txt
        has_gemm_replay = has_write_fits or "rule_shift_mmaAcc_dyMag" in tol_txt
        dlf = out_dir / "Termination.lean"
        has_pipe = dlf.is_file() and "conditionsHold_of_pipeBridge" in dlf.read_text(encoding="utf-8", errors="replace")
        drf = out_dir / "DataRaceFree.lean"
        has_pipe2d = drf.is_file() and "trackedSharedDRF_of_case2DFast" in drf.read_text(encoding="utf-8", errors="replace")
        conc = out_dir / "Concrete.lean"
        conc_txt = conc.read_text(encoding="utf-8", errors="replace") if conc.is_file() else ""
        has_sgrid_b64 = "sgrid_footprint_of_fpExecB64 " in conc_txt
        has_sgrid_b64_mixed = "def MixedAllowWrite" in conc_txt and "sgrid_footprint_of_fpExecB64_noPairStraddle" in conc_txt
        has_memspec_frame = "theorem sgrid_memSpec_frame" in conc_txt
        struct = out_dir / "Structural.lean"
        struct_txt = struct.read_text(encoding="utf-8", errors="replace") if struct.is_file() else ""
        has_tma_lift = "theorem tma_wgmma_swizzle_cancel" in struct_txt
        has_grid_bij = "theorem persistent_grid_element_bijection" in struct_txt
        has_view_forms = "theorem view_forms : HasViewFormsOfLayout" in struct_txt
        has_output_places = "theorem output_places : summary.BoxOutputPlaces" in struct_txt
        has_evalmod64 = "theorem tma_2d_u64_evalMod_sound" in struct_txt
        parts: list[str] = []
        if has_sgrid_b64 and has_memspec_frame:
            parts.append("fpExecB64 SGridStep* MemSpec.frame")
        elif has_sgrid_b64:
            parts.append("fpExecB64 SGridStep*")
        elif has_sgrid_b64_mixed and has_memspec_frame:
            parts.append("fpExecB64 Mixed SGridStep* MemSpec.frame")
        elif has_sgrid_b64_mixed:
            parts.append("fpExecB64 Mixed SGridStep*")
        if has_tma_lift and has_grid_bij and has_view_forms and has_output_places and has_evalmod64:
            parts.append("MemSpec ViewForms+OutputPlaces + TMA/WGMMA EvalMod64 + Grid Bijection")
        elif has_tma_lift and has_grid_bij and has_view_forms and has_evalmod64:
            parts.append("MemSpec ViewForms + TMA/WGMMA EvalMod64 + Grid Bijection")
        elif has_tma_lift and has_grid_bij:
            parts.append("TMA/WGMMA Swizzle + Grid Bijection")
        elif has_tma_lift:
            parts.append("TMA/WGMMA Swizzle Lift")
        if has_pipe2d:
            parts.append("PipeDrf2D")
        elif has_pipe:
            parts.append("PipeBridge DLF/DRF")
        if has_layer1:
            parts.append("MMA reduction identity")
        else:
            parts.append("MMA Induction")
        if has_sm:
            parts.append("Online-Softmax Cocycle")
        if "theorem online_projection_correct" in goal_txt:
            parts.append("PTX-derived delayed reduction (exact real)")
        if "theorem sm90_output_dataflow" in goal_txt:
            parts.append("SM90 output dataflow + real row identities")
        if has_write_fits:
            parts.append("local GEMM model")
        if has_write_fits and has_exact_coupled and has_hw_inner_prod:
            parts.append("ExactDefsRun + HwApproxInnerProd + WriteErrorsFit ℝ")
        elif has_write_fits and has_exact_coupled:
            parts.append("ExactDefsRun + WriteErrorsFit ℝ")
        elif has_write_fits:
            parts.append("WriteErrorsFit ℝ")
        elif has_gemm_replay:
            parts.append("single MMA step bound")
        return f"ASYNC TENSOR-CORE (no PTX post, {' + '.join(parts)})"
    return "SAFETY / FOOTPRINT ONLY (DRF + DLF + Concrete footprint; no end-to-end value proof)"


# Inspect the elaborated declarations, including private theorems and imported
# dependencies. The certificate need not contain any #print commands.
_AXIOM_AUDIT = """
open Lean in
run_cmd do
  let env ← getEnv
  for (n, ci) in env.constants.map₂.toList do
    if ci.isTheorem || ci matches .axiomInfo _ then
      let deps ← collectAxioms n
      for dep in deps do
        unless #[``propext, ``Classical.choice, ``Quot.sound].contains dep do
          throwError "Forbidden axiom {dep} in {n}"
  logInfo "TensorLean axiom audit completed"
"""


# Check the head of the elaborated conclusion. A frame theorem, a comment
# mentioning post, or a conjunction of local arithmetic lemmas cannot qualify.
_POST_AUDIT = """
open Lean in
run_cmd do
  let env ← getEnv
  for (n, ci) in env.constants.map₂.toList do
    if ci.isTheorem && n == n.getPrefix ++ `functional_holds then
      let head := ci.type.getForallBody.getAppFn.constName?
      let refs := ci.type.getUsedConstants
      let body := n.getPrefix ++ `body
      if refs.contains body then
        if head == some `TensorLean.Spec.Fa4BatchIndex.TotalCorrectOfMemSpec ||
           head == some `TensorLean.Spec.TransposeVal.TotalCorrectOfMemSpec ||
           (head == some `Spec.Lowering.MemSpec.post &&
            refs.contains `PtxSem.Semantics.SGridStep &&
            refs.contains `PtxSem.Semantics.SGridConfig.Finished) then
          return
  throwError "No supported PTX MemSpec.post theorem in Functional.lean"
"""


# Require an unconditional theorem about this package's actual body and
# extracted witness. A local implication or an example on another body fails.
_ONLINE_ROW_AUDIT = """
open Lean in
run_cmd do
  let env ← getEnv
  for (n, ci) in env.constants.map₂.toList do
    let ns := n.getPrefix
    if ci.isTheorem && n == ns ++ `online_projection_correct &&
        ns == ns.getPrefix ++ `Goal && ci.type.isAppOf ``TensorLean.Loop.OnlineRow.Solved then
      let #[body, loops] := ci.type.getAppArgs | continue
      let concrete := ns.getPrefix ++ `Concrete.body
      if body.isConstOf concrete && loops.isConstOf (ns ++ `inferredLoops) &&
          (env.getModuleIdxFor? concrete).isSome && env.constants.map₂.contains (ns ++ `inferredLoops) then
        return
  throwError "No unconditional online row proof for Concrete.body in Goal.lean"
"""


def audit_axioms(
    lean_file: Path,
    cwd: Path = ENGINE_DIR,
    extra_lean_path: Path | None = None,
    output_olean: Path | None = None,
    *,
    require_post: bool = False,
    require_online_row: bool = False,
) -> tuple[bool, str]:
    """Run Lean on an exported proof file and reject `sorryAx`, `native_decide`, or vacuous theorems."""
    if not lean_file.is_file():
        return False, f"[AUDIT FAILED] File does not exist: {lean_file}"
    vacuous = _check_vacuous_patterns(lean_file)
    with TemporaryDirectory(prefix="tensorlean-audit-") as tmp:
        source = Path(tmp) / lean_file.name
        imports = "import Lean\n" + ("import TensorLean.Loop.OnlineExtract\n" if require_online_row else "")
        checks = (_POST_AUDIT if require_post else "") + (_ONLINE_ROW_AUDIT if require_online_row else "") + _AXIOM_AUDIT
        source.write_text(imports + lean_file.read_text(encoding="utf-8") + checks, encoding="utf-8")
        lean_args = ["-DwarningAsError=true", "--root", tmp]
        if output_olean is not None:
            lean_args += ["-o", str(output_olean.resolve())]
        lean_args.append(str(source))
        if extra_lean_path is not None or output_olean is not None:
            res = run_lean_direct(lean_args, cwd=cwd, extra_lean_path=extra_lean_path)
        else:
            res = run_lake(["env", "lean", *lean_args], cwd=cwd)
        combined = (res.stdout + "\n" + res.stderr).strip().replace(str(source), str(lean_file))
    bad = [ax for ax in FORBIDDEN_AXIOMS if ax in combined]
    ok = res.returncode == 0 and not bad and not vacuous and "TensorLean axiom audit completed" in combined
    if bad:
        combined += f"\n[AUDIT FAILED] Forbidden axioms found: {', '.join(bad)}"
    if vacuous:
        combined += f"\n[AUDIT FAILED] Vacuous proof rejected: {'; '.join(vacuous)}"
    return ok, combined


def verify_proof_package(
    out_dir: Path, *, require_post: bool = False, require_online_row: bool = False
) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Kernel-check every `.lean` certificate file in `out_dir` and audit axioms.
    Supports BOTH official `proofs/<Suite>/<Kernel>/<Hash>/` directories AND generated proof packages.
    Never returns True on empty or incomplete directories: every required core certificate
    file must exist, compile with `-DwarningAsError=true`, use only standard axioms, and
    contain no vacuous `True := trivial` / `:= rfl` spec tautologies."""
    if not out_dir.is_dir():
        return False, [("<package>", False, f"[AUDIT FAILED] Output directory does not exist: {out_dir}")]
    if is_official_proof_dir(out_dir):
        if require_post or require_online_row:
            flag = "--require-post" if require_post else "--require-online-row"
            return False, [("<package>", False, f"{flag} supports generated packages only")]
        return verify_official_proof_dir(out_dir)
    results: list[tuple[str, bool, str]] = []
    all_ok = True
    extra_path: Path | None = out_dir.resolve()
    user_spec = out_dir / "UserSpec.lean"
    if user_spec.is_file():
        olean = out_dir / "UserSpec.olean"
        ok, log = audit_axioms(user_spec, output_olean=olean)
        results.append(("UserSpec.lean", ok, log))
        if not ok:
            all_ok = False
    structural = out_dir / "Structural.lean"
    if structural.is_file():
        olean = out_dir / "Structural.olean"
        ok, log = audit_axioms(structural, extra_lean_path=extra_path, output_olean=olean)
        results.append(("Structural.lean", ok, log))
        if not ok:
            all_ok = False
    for name in REQUIRED_CORE_FILES:
        path = out_dir / name
        if not path.is_file():
            results.append((name, False, f"[AUDIT FAILED] Required certificate file missing: {path}"))
            all_ok = False
            continue
        if name == "Goal.lean" and not all_ok:
            results.append((name, False, "[AUDIT FAILED] Skipped because a dependency failed verification"))
            continue
        # Emit `.olean` for leaf certificates so `Goal.lean` can import and `#check` them directly!
        olean = (out_dir / f"{path.stem}.olean") if name != "Goal.lean" else None
        ok, log = audit_axioms(
            path, extra_lean_path=extra_path, output_olean=olean,
            require_post=require_post and name == "Functional.lean",
            require_online_row=require_online_row and name == "Goal.lean",
        )
        results.append((name, ok, log))
        if not ok:
            all_ok = False
    for name in OPTIONAL_FILES:
        path = out_dir / name
        if not path.is_file():
            continue
        ok, log = audit_axioms(path, extra_lean_path=extra_path)
        results.append((name, ok, log))
        if not ok:
            all_ok = False
    if not results:
        return False, [("<package>", False, "[AUDIT FAILED] No certificate files verified")]
    return all_ok, results
