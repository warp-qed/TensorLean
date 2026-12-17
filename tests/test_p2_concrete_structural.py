"""Phase 3 (P2) tests: FootprintCertT/FootprintCertExt, TMA alignment/bounds, and Structural AllStructural."""

from __future__ import annotations

from pathlib import Path

from tensorlean.contract_audit import audit_package_contract
from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import audit_axioms, run_engine_cli, run_lean_direct


def test_p2_fpExecStmtExt_eliminates_loop_concrete_fallbacks(tmp_path: Path) -> None:
    """Global-writing .doWhile kernels (previously Concrete FALLBACK) now emit O(log N) fpExecStmtExt certs."""
    ptx = REPO_ROOT / "proofs/FA4/CuSeqlensToBlocksKernel/sm100_b63bafea99/kernel.ptx"
    out = tmp_path / "cu_seqlens_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-meta-spec", "--no-smt"])
    assert res.returncode == 0, res.stderr

    concrete_src = (out / "Concrete.lean").read_text(encoding="utf-8")
    assert "Reconstruct.FootprintCertExt" in concrete_src
    assert "fpExecStmtExt" in concrete_src
    assert "loopHints" in concrete_src

    audit = audit_package_contract(out)
    assert audit.dimensions["Concrete"].grade in ("KERNEL_BOUND", "OFFICIAL_EQUIV")
    assert audit.dimensions["Structural"].grade != "FALLBACK_PLACEHOLDER"

    ok, log = audit_axioms(out / "Concrete.lean")
    assert ok, log


def test_p2_shfl_sites_recover_scheduler_addresses(tmp_path: Path) -> None:
    """Top-level shfl.sync.idx warp broadcasts are auto-tracked so scheduler store addresses resolve."""
    ptx = REPO_ROOT / "proofs/FA4/FlashPrepareScheduler/sm100_a9983ac072/kernel.ptx"
    out = tmp_path / "scheduler_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-meta-spec", "--no-smt"])
    assert res.returncode == 0, res.stderr

    concrete_src = (out / "Concrete.lean").read_text(encoding="utf-8")
    assert "fpExecStmtExt" in concrete_src
    assert "shflSites" in concrete_src
    assert "opAddr_1" in concrete_src
    # Store addresses must no longer collapse to SymTerm.unknown
    for line in concrete_src.splitlines():
        if line.strip().startswith("def opAddr_"):
            assert "SymTerm.unknown" not in line, f"Unexpected unknown store addr: {line}"

    ok, log = audit_axioms(out / "Concrete.lean")
    assert ok, log


def test_p2_tma_b64_proves_alignment_and_upper_bound(tmp_path: Path) -> None:
    """Pure-TMA ConcreteB64 certs prove alignment and far-witness bounds without unproved hStoreAlign."""
    ptx = REPO_ROOT / "proofs/DeepGEMM/sm100_bf16_gemm_impl/sm100_22ff7dab24/kernel.ptx"
    out = tmp_path / "deepgemm_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-meta-spec", "--no-smt"])
    assert res.returncode == 0, res.stderr

    concrete_src = (out / "Concrete.lean").read_text(encoding="utf-8")
    assert "(hStoreAlign :" not in concrete_src
    assert "ConcreteHelpers.tma_place_aligned" in concrete_src
    assert "ConcreteHelpers.tmaListUpperBound_ge" in concrete_src

    ok, log = audit_axioms(out / "Concrete.lean")
    assert ok, log


def test_p2_vec_add_concrete_and_structural_official_equiv_kernel_verified(tmp_path: Path) -> None:
    """External 1D affine spec synthesizes kernel-verified OFFICIAL_EQUIV Concrete + Structural certs."""
    ptx = REPO_ROOT / "examples/external_specs/vec_add.ptx"
    spec = REPO_ROOT / "examples/external_specs/vec_add_spec.lean"
    out = tmp_path / "vec_add_out"
    res = run_engine_cli(["verify", str(ptx), "--spec-file", str(spec), "--out", str(out)])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Concrete"].grade == "OFFICIAL_EQUIV", audit.dimensions["Concrete"].detail
    assert audit.dimensions["Structural"].grade == "OFFICIAL_EQUIV", audit.dimensions["Structural"].detail

    # Compile generated UserSpec.lean into .olean so Lean's kernel can check Concrete + Structural.
    user_spec = out / "UserSpec.lean"
    comp = run_lean_direct(["-R", str(out), str(user_spec), "-o", str(out / "UserSpec.olean")])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    for name in ("Concrete.lean", "Structural.lean"):
        chk = run_lean_direct([str(out / name)], extra_lean_path=out)
        assert chk.returncode == 0, f"{name} failed:\n{chk.stdout}\n{chk.stderr}"
        combined = chk.stdout + "\n" + chk.stderr
        assert "sorryAx" not in combined, f"{name} depends on sorryAx:\n{combined}"
        assert "Lean.ofReduceBool" not in combined, f"{name} depends on native_decide:\n{combined}"
