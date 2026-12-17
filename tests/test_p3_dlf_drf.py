"""Phase 4 (P3) tests: cp.async/mbar DLF, TrackedDRF/DataRaceFree, BarSyncLoopDrf, and real PTX-bound AsyncPipe."""

from __future__ import annotations

from pathlib import Path

from tensorlean.contract_audit import audit_package_contract
from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import audit_axioms, run_engine_cli, run_lean_direct


def test_p3_fa2_flash_fwd_bar_sync_cp_async_and_bar_loop_drf(tmp_path: Path) -> None:
    """FA2/flash_fwd_kernel upgrades DLF to OFFICIAL_EQUIV (checkBarSyncCpAsync) and DRF to KERNEL_BOUND."""
    ptx = REPO_ROOT / "proofs/FA2/flash_fwd_kernel/b211300add/kernel.ptx"
    out = tmp_path / "fa2_fwd_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["DLF"].grade == "OFFICIAL_EQUIV", audit.dimensions["DLF"].reason
    assert audit.dimensions["DRF"].grade in ("KERNEL_BOUND", "OFFICIAL_EQUIV"), audit.dimensions["DRF"].reason

    term_src = (out / "Termination.lean").read_text(encoding="utf-8")
    assert "checkBarSyncCpAsync" in term_src
    assert "allCtasDeadlockFree_of_barSyncCpAsync" in term_src

    drf_src = (out / "DataRaceFree.lean").read_text(encoding="utf-8")
    assert "cta_sync_deadlock_free" in drf_src
    assert "bar_loop_skel_valid" in drf_src

    for fn in ("Termination.lean", "DataRaceFree.lean"):
        ok, log = audit_axioms(out / fn)
        assert ok, f"{fn} failed Lean kernel check:\n{log}"


def test_p3_fa3_convert_dq_guarded_static_sync_dlf(tmp_path: Path) -> None:
    """FA3/FlashAttnBwdPostprocessConvertdQ unwraps mbar spin-wait and hits OFFICIAL_EQUIV guardedStaticSync."""
    ptx = REPO_ROOT / "proofs/FA3/FlashAttnBwdPostprocessConvertdQ/f3c61f769c/kernel.ptx"
    out = tmp_path / "fa3_convert_dq_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["DLF"].grade == "OFFICIAL_EQUIV", audit.dimensions["DLF"].reason
    assert audit.dimensions["DRF"].grade in ("KERNEL_BOUND", "OFFICIAL_EQUIV"), audit.dimensions["DRF"].reason

    term_src = (out / "Termination.lean").read_text(encoding="utf-8")
    assert "checkGuardedStaticSync" in term_src
    assert "allCtasDeadlockFree_of_guardedStaticSync" in term_src

    ok, log = audit_axioms(out / "Termination.lean")
    assert ok, log


def test_p3_deepgemm_sm100_async_pipe_real_ptx_bound(tmp_path: Path) -> None:
    """DeepGEMM/sm100_bf16_gemm_impl emits real PTX-bound DlfSummary/DrfSummary without fabricated 140/240 loops."""
    ptx = REPO_ROOT / "proofs/DeepGEMM/sm100_bf16_gemm_impl/sm100_22ff7dab24/kernel.ptx"
    out = tmp_path / "dg_sm100_out"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["DLF"].grade in ("KERNEL_BOUND", "OFFICIAL_EQUIV"), audit.dimensions["DLF"].reason
    assert audit.dimensions["DRF"].grade in ("KERNEL_BOUND", "OFFICIAL_EQUIV"), audit.dimensions["DRF"].reason

    for fn in ("Termination.lean", "DataRaceFree.lean"):
        src = (out / fn).read_text(encoding="utf-8")
        assert ".loop 0 140 " not in src
        assert ".loop 0 240 " not in src
        assert "summary_ntid_matches_spec" in src
        ok, log = audit_axioms(out / fn)
        assert ok, f"{fn} failed Lean kernel check:\n{log}"


def test_p3_vec_add_drf_official_equiv_kernel_verified(tmp_path: Path) -> None:
    """External vec_add spec now synthesizes Lean-kernel-verified OFFICIAL_EQUIV DataRaceFree."""
    ptx = REPO_ROOT / "examples/external_specs/vec_add.ptx"
    spec = REPO_ROOT / "examples/external_specs/vec_add_spec.lean"
    out = tmp_path / "vec_add_drf_out"
    res = run_engine_cli(["verify", str(ptx), "--spec-file", str(spec), "--out", str(out)])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["DLF"].grade == "OFFICIAL_EQUIV", audit.dimensions["DLF"].reason
    assert audit.dimensions["DRF"].grade == "OFFICIAL_EQUIV", audit.dimensions["DRF"].reason

    comp = run_lean_direct(["-R", str(out), str(out / "UserSpec.lean"), "-o", str(out / "UserSpec.olean")])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    for fn in ("Termination.lean", "DataRaceFree.lean"):
        chk = run_lean_direct([str(out / fn)], extra_lean_path=out)
        assert chk.returncode == 0, f"{fn} failed:\n{chk.stdout}\n{chk.stderr}"
        combined = chk.stdout + "\n" + chk.stderr
        assert "sorryAx" not in combined
        assert "Lean.ofReduceBool" not in combined
