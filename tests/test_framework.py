"""Integration, adversarial & end-to-end verification tests for TensorLean."""

from __future__ import annotations

import re
from pathlib import Path

from tensorlean.benchmark import DEFAULT_SUITE
from tensorlean.smt import solve_smt2
from tensorlean.toolchain import ENGINE_DIR, REPO_ROOT, UPSTREAM_LEAN_DIR, inspect_toolchain
from tensorlean.verifier import (
    audit_axioms,
    classify_proof_tier,
    run_engine_cli,
    verify_proof_package,
)


def _swap_regs(ptx: str, swaps: list[tuple[str, str]]) -> str:
    """Simultaneously swap pairs of PTX register names using word boundaries."""
    out = ptx
    for idx, (a, b) in enumerate(swaps):
        sentinel = f"__TL_SWAP_{idx}__"
        out = re.sub(rf"{re.escape(a)}\b", sentinel, out)
        out = re.sub(rf"{re.escape(b)}\b", a, out)
        out = out.replace(sentinel, b)
    return out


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


def test_verifier_honesty_rejects_empty_and_vacuous(tmp_path: Path) -> None:
    # 1. Empty directory MUST fail verify_proof_package (never return (True, [])).
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ok, results = verify_proof_package(empty_dir)
    assert not ok, "verify_proof_package must reject an empty directory"
    assert len(results) >= 6 and any("missing" in log for _, _, log in results)

    # 2. Missing directory MUST fail.
    ok_missing, _ = verify_proof_package(tmp_path / "nonexistent")
    assert not ok_missing

    # 3. Vacuous `theorem functional_holds : True := trivial` MUST be rejected by audit_axioms.
    vacuous_true = tmp_path / "VacuousTrue.lean"
    vacuous_true.write_text("theorem functional_holds : True := trivial\n", encoding="utf-8")
    ok_true, log_true = audit_axioms(vacuous_true)
    assert not ok_true and "Vacuous proof rejected" in log_true, log_true

    # 4. Tautological `spec_f_math_sound ... := rfl` MUST be rejected by audit_axioms.
    vacuous_rfl = tmp_path / "VacuousRfl.lean"
    vacuous_rfl.write_text("theorem spec_f_math_sound (x : Nat) : x = x := rfl\n", encoding="utf-8")
    ok_rfl, log_rfl = audit_axioms(vacuous_rfl)
    assert not ok_rfl and "Vacuous proof rejected" in log_rfl, log_rfl


def test_fa4_batch_index_total_end_to_end(tmp_path: Path) -> None:
    kernels = REPO_ROOT / "proofs/FA4/CuSeqlensToBlocksKernel"

    # 1. Original SM90 & SM100 CuBlocksToBatchKernel: full package + TOTAL END-TO-END tier.
    for instance in ("sm90_74e49652dd", "sm100_c7f79fcb39"):
        out = tmp_path / instance
        res = run_engine_cli(["verify", str(kernels / instance / "kernel.ptx"), "--out", str(out)])
        assert res.returncode == 0, res.stderr
        func_src = (out / "Functional.lean").read_text(encoding="utf-8")
        assert "Fa4BatchIndex.TotalCorrectOfMemSpec" in func_src
        assert classify_proof_tier(out).startswith("TOTAL END-TO-END")
        ok, results = verify_proof_package(out)
        assert ok, "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)

    # 2. Adversarial register-swapped SM90 PTX (%r16 <-> %r17, %rd1 <-> %rd2, %p1 <-> %p7) MUST PASS.
    original = (kernels / "sm90_74e49652dd/kernel.ptx").read_text(encoding="utf-8")
    swapped = tmp_path / "fa4_sm90_regswapped.ptx"
    swapped.write_text(
        _swap_regs(original, [("%r16", "%r17"), ("%rd1", "%rd2"), ("%p1", "%p7")]),
        encoding="utf-8",
    )
    out_swap = tmp_path / "fa4_swap_out"
    res_swap = run_engine_cli(["verify", str(swapped), "--out", str(out_swap)])
    assert res_swap.returncode == 0, res_swap.stderr
    assert "Fa4BatchIndex.TotalCorrectOfMemSpec" in (out_swap / "Functional.lean").read_text(encoding="utf-8")
    ok_swap, log_swap = audit_axioms(out_swap / "Functional.lean")
    assert ok_swap, log_swap

    # 3. Adversarial buggy mutant (store thread index %r1 instead of %r17) MUST FAIL kernel check.
    store = "[%rd6], %r17;"
    assert original.count(store) == 1
    mutant = tmp_path / "fa4_wrong_value.ptx"
    mutant.write_text(original.replace(store, "[%rd6], %r1;"), encoding="utf-8")
    out_mut = tmp_path / "fa4_wrong_value_out"
    res_mut = run_engine_cli(["verify", str(mutant), "--out", str(out_mut)])
    assert res_mut.returncode == 0, res_mut.stderr
    ok_mut, log_mut = audit_axioms(out_mut / "Functional.lean")
    assert not ok_mut and "checkFa4MemSpecTotal" in log_mut, log_mut


def test_deepgemm_transpose_fp32_sm100_total_end_to_end(tmp_path: Path) -> None:
    ptx_path = REPO_ROOT / "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx"

    # 1. Original SM100 DeepGEMM transpose_fp32: full package + TOTAL END-TO-END tier.
    out = tmp_path / "transpose_sm100"
    res = run_engine_cli(["verify", str(ptx_path), "--out", str(out)])
    assert res.returncode == 0, res.stderr
    func_src = (out / "Functional.lean").read_text(encoding="utf-8")
    assert "TransposeVal.TotalCorrectOfMemSpec" in func_src
    assert classify_proof_tier(out).startswith("TOTAL END-TO-END")
    ok, results = verify_proof_package(out)
    assert ok, "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)

    # 2. Adversarial register-swapped SM100 transpose_fp32 MUST PASS Lean kernel check.
    original = ptx_path.read_text(encoding="utf-8")
    swapped = tmp_path / "transpose_sm100_regswapped.ptx"
    swapped.write_text(
        _swap_regs(original, [("%r21", "%r19"), ("%rd12", "%rd11"), ("%rs3", "%rs4"), ("%f5", "%f6")]),
        encoding="utf-8",
    )
    out_swap = tmp_path / "transpose_swap_out"
    res_swap = run_engine_cli(["verify", str(swapped), "--out", str(out_swap)])
    assert res_swap.returncode == 0, res_swap.stderr
    assert "TransposeVal.TotalCorrectOfMemSpec" in (out_swap / "Functional.lean").read_text(encoding="utf-8")
    ok_swap, log_swap = audit_axioms(out_swap / "Functional.lean")
    assert ok_swap, log_swap

    # 3. Adversarial buggy mutant (wrong lane stored to shared memory) MUST FAIL kernel check.
    store = "st.shared.f32 \t[%r21], %f1;"
    assert original.count(store) == 1
    mutant = tmp_path / "transpose_wrong_lane.ptx"
    mutant.write_text(original.replace(store, "st.shared.f32 \t[%r21], %f2;"), encoding="utf-8")
    out_mut = tmp_path / "transpose_mut_out"
    res_mut = run_engine_cli(["verify", str(mutant), "--out", str(out_mut)])
    assert res_mut.returncode == 0, res_mut.stderr
    ok_mut, log_mut = audit_axioms(out_mut / "Functional.lean")
    assert not ok_mut and "checkTransposeFp32" in log_mut, log_mut


def test_external_fp32_specs_total_end_to_end(tmp_path: Path) -> None:
    ext_dir = REPO_ROOT / "examples/external_specs"
    cases = [
        ("vec_add", ext_dir / "vec_add.ptx", ext_dir / "vec_add_spec.lean"),
        ("scale_bias", ext_dir / "scale_bias.ptx", ext_dir / "scale_bias_spec.lean"),
        ("scalar_axpy", ext_dir / "scalar_axpy.ptx", ext_dir / "scalar_axpy_spec.lean"),
    ]
    for name, ptx, spec in cases:
        out = tmp_path / f"ext_{name}"
        res = run_engine_cli(["verify", str(ptx), "--spec-file", str(spec), "--out", str(out)])
        assert res.returncode == 0, f"{name} CLI failed: {res.stderr}"
        func_src = (out / "Functional.lean").read_text(encoding="utf-8")
        assert "theorem functional_holds" in func_src, name
        assert "theorem functional_terminates" in func_src, name
        assert "functional_holds : True" not in func_src, name
        assert classify_proof_tier(out).startswith("TOTAL END-TO-END"), name
        ok, results = verify_proof_package(out)
        assert ok, f"{name} failed:\n" + "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)
