"""Integration & framework smoke tests for the TensorLean reconstruction project."""

from __future__ import annotations

from pathlib import Path

from tensorlean.benchmark import DEFAULT_SUITE
from tensorlean.smt import solve_smt2
from tensorlean.toolchain import ENGINE_DIR, REPO_ROOT, UPSTREAM_LEAN_DIR, inspect_toolchain
from tensorlean.verifier import run_engine_cli


def test_workspace_layout() -> None:
    assert (REPO_ROOT / "pixi.toml").is_file()
    assert (ENGINE_DIR / "lakefile.toml").is_file()
    assert (ENGINE_DIR / "lean-toolchain").read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.34.1"
    assert (UPSTREAM_LEAN_DIR / "ProofCore.lean").is_file()
    assert len(DEFAULT_SUITE) >= 9
    for case in DEFAULT_SUITE:
        assert (REPO_ROOT / case.ptx_rel).is_file(), f"missing benchmark PTX: {case.ptx_rel}"


def test_toolchain_detection() -> None:
    info = inspect_toolchain()
    assert info.engine_ready
    assert info.upstream_ready


def test_smt_z3_roundtrip() -> None:
    query = "(set-logic QF_NIA)\n(declare-const x Int)\n(assert (> x 0))\n(assert (< x 0))\n(check-sat)\n"
    res = solve_smt2(query)
    assert res.status == "unsat", res.output


def test_engine_inspect_sample_ptx() -> None:
    info = inspect_toolchain()
    if info.lake_bin is None:
        return
    sample: Path = REPO_ROOT / "proofs/FA4/CuSeqlensToBlocksKernel/sm90_74e49652dd/kernel.ptx"
    if not sample.is_file():
        return
    res = run_engine_cli(["inspect", str(sample)])
    assert res.returncode == 0, res.stderr
    assert "Kernel" in res.stdout
    assert "Official Spec" in res.stdout
    assert "HB graph edges" in res.stdout
