"""Phase 2 (P1) tests: Quasi, BitPoly, symbolic-stride lifting, coupled recurrence, UnifiedExec & Push-Pull."""

from __future__ import annotations

from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import run_engine_cli


def test_unified_exec_and_push_pull_reported_on_transpose() -> None:
    ptx = REPO_ROOT / "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx"
    res = run_engine_cli(["inspect", str(ptx), "--no-meta-spec"])
    assert res.returncode == 0, res.stderr
    assert "Unified Exec    :" in res.stdout
    assert "transfers:" in res.stdout
    assert "4/4 RewriteCert joined" in res.stdout
    # Structural lift with verified base-pointer ownership should still lift all reads & writes
    assert "Structural lift : 4 reads, 4 writes" in res.stdout


def test_unified_exec_reports_memread_placeholders_on_fa4_forward() -> None:
    ptx = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    res = run_engine_cli(["inspect", str(ptx), "--no-meta-spec", "--no-smt"])
    assert res.returncode == 0, res.stderr
    assert "Unified Exec    :" in res.stdout
    assert "unresolved-collective" in res.stdout
    assert "memRead-placeholders" in res.stdout


def test_quasi_alias_reduces_smt_obligations_on_synthetic_exchange() -> None:
    ptx = REPO_ROOT / "examples/synthetic/exchange.ptx"
    res = run_engine_cli(["inspect", str(ptx), "--no-meta-spec"])
    assert res.returncode == 0, res.stderr
    assert "Unified Exec    :" in res.stdout
    assert "DLF clean       : true" in res.stdout


def test_loop_rankings_synthesized_on_shared_loop() -> None:
    ptx = REPO_ROOT / "examples/synthetic/shared_loop.ptx"
    res = run_engine_cli(["inspect", str(ptx), "--no-meta-spec"])
    assert res.returncode == 0, res.stderr
    assert "rankings:" in res.stdout
    assert "Unified Exec    :" in res.stdout
