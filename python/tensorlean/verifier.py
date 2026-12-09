"""Orchestration driver bridging the Lean 4 reconstruction engine and ProofCore checking."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from tensorlean.toolchain import ENGINE_DIR, build_lean_env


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
    if exe.is_file():
        try:
            proc = subprocess.run(
                [str(exe), *args],
                cwd=ENGINE_DIR.parent,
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


def classify_proof_tier(out_dir: Path) -> str:
    """Classify the exact strength of the verified proof package (no conflated PASS)."""
    func = out_dir / "Functional.lean"
    if not func.is_file():
        return "INCOMPLETE (missing Functional.lean)"
    txt = func.read_text(encoding="utf-8", errors="replace")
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
        return "TOTAL END-TO-END (SGridStep* termination + post-memory MemSpec.post)"
    if has_sgrid and has_post:
        return "PARTIAL END-TO-END (SGridStep* post-memory value correctness)"
    return "SAFETY / FOOTPRINT ONLY (DRF + DLF + Concrete footprint; no end-to-end value proof)"


def audit_axioms(
    lean_file: Path,
    cwd: Path = ENGINE_DIR,
    extra_lean_path: Path | None = None,
    output_olean: Path | None = None,
) -> tuple[bool, str]:
    """Run Lean on an exported proof file and reject `sorryAx`, `native_decide`, or vacuous theorems."""
    if not lean_file.is_file():
        return False, f"[AUDIT FAILED] File does not exist: {lean_file}"
    vacuous = _check_vacuous_patterns(lean_file)
    lean_args = ["-DwarningAsError=true"]
    if output_olean is not None:
        lean_args += ["--root", str(lean_file.resolve().parent), "-o", str(output_olean.resolve())]
    lean_args.append(str(lean_file.resolve()))
    if extra_lean_path is not None or output_olean is not None:
        res = run_lean_direct(lean_args, cwd=cwd, extra_lean_path=extra_lean_path)
    else:
        res = run_lake(["env", "lean", *lean_args], cwd=cwd)
    combined = (res.stdout + "\n" + res.stderr).strip()
    bad = [ax for ax in FORBIDDEN_AXIOMS if ax in combined]
    ok = res.returncode == 0 and not bad and not vacuous
    if bad:
        combined += f"\n[AUDIT FAILED] Forbidden axioms found: {', '.join(bad)}"
    if vacuous:
        combined += f"\n[AUDIT FAILED] Vacuous proof rejected: {'; '.join(vacuous)}"
    return ok, combined


def verify_proof_package(out_dir: Path) -> tuple[bool, list[tuple[str, bool, str]]]:
    """Kernel-check every generated `.lean` certificate file in `out_dir` and audit axioms.
    Never returns True on empty or incomplete directories: every required core certificate
    file must exist, compile with `-DwarningAsError=true`, use only standard axioms, and
    contain no vacuous `True := trivial` / `:= rfl` spec tautologies."""
    if not out_dir.is_dir():
        return False, [("<package>", False, f"[AUDIT FAILED] Output directory does not exist: {out_dir}")]
    results: list[tuple[str, bool, str]] = []
    all_ok = True
    extra_path: Path | None = None
    user_spec = out_dir / "UserSpec.lean"
    if user_spec.is_file():
        olean = out_dir / "UserSpec.olean"
        ok, log = audit_axioms(user_spec, output_olean=olean)
        results.append(("UserSpec.lean", ok, log))
        if not ok:
            all_ok = False
        else:
            extra_path = out_dir.resolve()
    for name in REQUIRED_CORE_FILES:
        path = out_dir / name
        if not path.is_file():
            results.append((name, False, f"[AUDIT FAILED] Required certificate file missing: {path}"))
            all_ok = False
            continue
        ok, log = audit_axioms(path, extra_lean_path=extra_path)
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
