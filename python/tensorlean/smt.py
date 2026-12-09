"""SMT-LIB2 runner backed by Z3 (CLI or Python z3-solver bindings)."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SmtResult:
    status: str  # "unsat" | "sat" | "unknown" | "error"
    output: str


def solve_smt2(query: str, timeout_ms: int = 10_000) -> SmtResult:
    """Solve an SMT-LIB2 script using `z3` binary or `z3-solver` Python package."""
    z3_bin = shutil.which("z3")
    if z3_bin:
        proc = subprocess.run(
            [z3_bin, f"-T:{max(1, timeout_ms // 1000)}", "-in"],
            input=query,
            text=True,
            capture_output=True,
            check=False,
        )
        raw = (proc.stdout or proc.stderr).strip()
        first = raw.splitlines()[0].strip() if raw else "error"
        status = first if first in {"sat", "unsat", "unknown"} else "error"
        return SmtResult(status=status, output=raw)

    try:
        import z3  # type: ignore[import-not-found]
    except ImportError:
        return SmtResult(status="error", output="Neither `z3` executable nor `z3-solver` Python package found.")

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    try:
        solver.from_string(query)
        res = solver.check()
        if res == z3.unsat:
            return SmtResult(status="unsat", output="unsat")
        if res == z3.sat:
            return SmtResult(status="sat", output=f"sat\n{solver.model()}")
        return SmtResult(status="unknown", output=str(res))
    except Exception as exc:  # pragma: no cover - defensive
        return SmtResult(status="error", output=str(exc))


def solve_smt2_file(path: Path, timeout_ms: int = 10_000) -> SmtResult:
    return solve_smt2(path.read_text(encoding="utf-8"), timeout_ms=timeout_ms)
