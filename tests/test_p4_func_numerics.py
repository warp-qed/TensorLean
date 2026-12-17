"""Phase 5 (P4) tests: real PTX-bound WriteErrorsFit ℝ, GemmReplay/FwdReplay/Sm100Replay, and FinalValue Functional certs."""

from __future__ import annotations

from pathlib import Path

from tensorlean.contract_audit import audit_package_contract
from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import audit_axioms, run_engine_cli, run_lean_direct


def test_p4_vec_add_straightline_fp_dag_write_errors_fit(tmp_path: Path) -> None:
    """External vec_add synthesizes Lean-kernel-verified OFFICIAL_EQUIV WriteErrorsFit ℝ over real FP32 DAG."""
    ptx = REPO_ROOT / "examples/external_specs/vec_add.ptx"
    spec = REPO_ROOT / "examples/external_specs/vec_add_spec.lean"
    out = tmp_path / "vec_add_p4"
    res = run_engine_cli(["verify", str(ptx), "--spec-file", str(spec), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Functional"].grade == "OFFICIAL_EQUIV", audit.dimensions["Functional"].reason
    assert audit.dimensions["Numerics"].grade == "OFFICIAL_EQUIV", audit.dimensions["Numerics"].reason

    tol_src = (out / "Tolerance.lean").read_text(encoding="utf-8")
    assert "theorem write_fits : summary.WriteErrorsFit ℝ" in tol_src
    assert "rule_leafRead" in tol_src
    assert "rule_fbinArith" in tol_src
    assert "GemmReplay" not in tol_src

    ok, log = audit_axioms(out / "Tolerance.lean")
    assert ok, f"vec_add Tolerance.lean failed Lean kernel check:\n{log}"


def test_p4_zero_rounding_transpose_and_block_sparsity_write_errors_fit(tmp_path: Path) -> None:
    """Zero-rounding kernels prove OFFICIAL_EQUIV WriteErrorsFit ℝ and PTX-bound FinalValue Functional."""
    ptx_trans = REPO_ROOT / "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx"
    out_trans = tmp_path / "trans_p4"
    res = run_engine_cli(["verify", str(ptx_trans), "--out", str(out_trans), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit_t = audit_package_contract(out_trans)
    assert audit_t.dimensions["Numerics"].grade == "OFFICIAL_EQUIV", audit_t.dimensions["Numerics"].reason
    tol_t = (out_trans / "Tolerance.lean").read_text(encoding="utf-8")
    assert "theorem write_fits : summary.WriteErrorsFit ℝ" in tol_t
    assert "summary_ntid_matches_spec" in tol_t
    ok, log = audit_axioms(out_trans / "Tolerance.lean")
    assert ok, log

    ptx_bs = REPO_ROOT / "proofs/FA4/BlockSparsityKernel/b713d886ea/kernel.ptx"
    out_bs = tmp_path / "bspar_p4"
    res2 = run_engine_cli(["verify", str(ptx_bs), "--out", str(out_bs), "--no-smt"])
    assert res2.returncode == 0, res2.stderr

    audit_bs = audit_package_contract(out_bs)
    assert audit_bs.dimensions["Numerics"].grade == "OFFICIAL_EQUIV", audit_bs.dimensions["Numerics"].reason
    assert audit_bs.dimensions["Functional"].grade == "KERNEL_BOUND", audit_bs.dimensions["Functional"].reason

    for fn in ("Tolerance.lean", "Functional.lean"):
        ok, log = audit_axioms(out_bs / fn)
        assert ok, f"BlockSparsityKernel/{fn} failed:\n{log}"


def test_p4_sm100_gemm_and_fa2_fwd_ptx_bound_replay(tmp_path: Path) -> None:
    """SM100 tcgen05 GEMM and FA2 mma.sync Fwd replace synthetic MODEL_ONLY/FALLBACK with PTX-bound KERNEL_BOUND."""
    for name, rel_ptx, expected_import in [
        ("sm100_gemm", "proofs/DeepGEMM/sm100_bf16_gemm_impl/sm100_22ff7dab24/kernel.ptx", "Reconstruct.Numerics.Sm100Replay"),
        ("fa2_fwd", "proofs/FA2/flash_fwd_kernel/b211300add/kernel.ptx", "Reconstruct.Numerics.FwdReplay"),
    ]:
        out = tmp_path / name
        res = run_engine_cli(["verify", str(REPO_ROOT / rel_ptx), "--out", str(out), "--no-smt"])
        assert res.returncode == 0, res.stderr

        audit = audit_package_contract(out)
        assert audit.dimensions["Functional"].grade == "KERNEL_BOUND", f"{name} Functional: {audit.dimensions['Functional'].reason}"
        assert audit.dimensions["Numerics"].grade == "KERNEL_BOUND", f"{name} Numerics: {audit.dimensions['Numerics'].reason}"

        tol_src = (out / "Tolerance.lean").read_text(encoding="utf-8")
        assert expected_import in tol_src
        assert "without a proof that it represents the PTX output" not in tol_src
        assert "spec_ntid_matches" in tol_src

        func_src = (out / "Functional.lean").read_text(encoding="utf-8")
        assert "spec_ntid_matches" in func_src
        assert "ptx_bound_sites_ok" in func_src

        for fn in ("Tolerance.lean", "Functional.lean"):
            ok, log = audit_axioms(out / fn)
            assert ok, f"{name}/{fn} failed Lean kernel check:\n{log}"


def test_p4_fa4_fwd_combine_ptx_bound_functional_and_numerics(tmp_path: Path) -> None:
    """FA4/FlashAttentionForwardCombine upgrades both Functional and Numerics from FALLBACK to KERNEL_BOUND."""
    ptx = REPO_ROOT / "proofs/FA4/FlashAttentionForwardCombine/d99da0a181/kernel.ptx"
    out = tmp_path / "fa4_comb_p4"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Functional"].grade == "KERNEL_BOUND", audit.dimensions["Functional"].reason
    assert audit.dimensions["Numerics"].grade == "KERNEL_BOUND", audit.dimensions["Numerics"].reason

    for fn in ("Tolerance.lean", "Functional.lean"):
        chk = run_lean_direct([str(out / fn)])
        assert chk.returncode == 0, f"{fn} failed:\n{chk.stdout}\n{chk.stderr}"
        combined = chk.stdout + "\n" + chk.stderr
        assert "sorryAx" not in combined
        assert "Lean.ofReduceBool" not in combined
