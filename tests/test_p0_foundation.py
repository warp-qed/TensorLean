"""Phase 1 (P0) foundation tests: contract auditor, MetaM .olean spec extractor, and online Z3 SMT."""

from __future__ import annotations

from pathlib import Path

from tensorlean.contract_audit import (
    audit_package_contract,
    build_official_family_inventory,
    format_scoreboard_markdown,
)
from tensorlean.smt import solve_smt2
from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import run_engine_cli


def test_official_inventory_covers_all_36_families() -> None:
    families = build_official_family_inventory()
    assert len(families) == 36
    total_goal = sum(f.goal_instances for f in families)
    total_bug = sum(f.bug_disproof_instances for f in families)
    assert total_goal == 169
    assert total_bug == 32  # 32 with kernel.ptx (+1 FA2 sm90_27a4c5e5e2 without kernel.ptx)
    suites = {f.suite for f in families}
    assert suites == {"DeepGEMM", "FA2", "FA3", "FA4"}


def test_contract_auditor_rejects_fallbacks_and_synthetic_models(tmp_path: Path) -> None:
    (tmp_path / "Concrete.lean").write_text(
        "theorem fpExec_verified : (stmtAsyncDsts body).length = 4 := by rfl\n",
        encoding="utf-8",
    )
    (tmp_path / "Structural.lean").write_text(
        "theorem summary_writes_struct_wf : summary.writes.all (fun w => symTermEquivCheck summary.ntid w.addr w.addr) = true := by decide\n",
        encoding="utf-8",
    )
    (tmp_path / "Termination.lean").write_text(
        "private theorem dlf_vc_0 (n : Nat) : ¬ (n < n) := Nat.lt_irrefl n\n"
        "theorem dlf_holds : True := B.deadlockFree_of_conditions hE hN hG1 hG2 hO hW\n",
        encoding="utf-8",
    )
    (tmp_path / "DataRaceFree.lean").write_text(
        "theorem drf_holds : True := (G.spokernel_ptx_drf_sc_end_to_end hv E hO hsk).1\n",
        encoding="utf-8",
    )
    (tmp_path / "Functional.lean").write_text(
        'def functional_proof_status : String := "NOT_SYNTHESIZED"\n',
        encoding="utf-8",
    )
    (tmp_path / "Tolerance.lean").write_text(
        "def certifiedWriteCount : Nat := 0\ndef unverifiedWriteCount : Nat := 4\n"
        "theorem write_fits : checks.allTrue = true ∧ certifiedWriteCount = 0 := ⟨checks_ok, rfl⟩\n",
        encoding="utf-8",
    )
    (tmp_path / "Goal.lean").write_text('def kernelName : String := "dummy"\n', encoding="utf-8")

    audit = audit_package_contract(tmp_path)
    assert audit.overall_grade == "FALLBACK_PLACEHOLDER"
    for dim in ("Concrete", "Structural", "DLF", "DRF", "Functional", "Numerics"):
        assert audit.dimensions[dim].grade == "FALLBACK_PLACEHOLDER", f"{dim} should be FALLBACK_PLACEHOLDER"


def test_contract_auditor_flags_synthetic_models(tmp_path: Path) -> None:
    (tmp_path / "Concrete.lean").write_text(
        "theorem fpExec_verified : checkFp (fpExecB64 [] body) = true := by rfl\n"
        "theorem sgrid_memSpec_frame (hStoreAlign : True) (hTmaInOut : True) : True := trivial\n",
        encoding="utf-8",
    )
    (tmp_path / "Structural.lean").write_text(
        "theorem view_forms : HasViewFormsOfLayout S := by trivial\n"
        "theorem nested_box_all_structural_of_lands (hWritesLand : True) (hReadsLand : True) : True := trivial\n",
        encoding="utf-8",
    )
    (tmp_path / "Termination.lean").write_text(
        "def dlfSummary := [.loop 0 140 3 (.const 1) (.const 1) (.const 1) [.op 150 0 (.const 1) (.barSync 0 none) (.const 0)]]\n"
        "theorem dlf_holds : True := DlfSummary.conditionsHold_of_pipeBridge\n",
        encoding="utf-8",
    )
    (tmp_path / "DataRaceFree.lean").write_text(
        "def summary := [.loop 0 140 3]\n"
        "theorem shared_drf_2d : True := trackedSharedDRF_of_case2DFast\n",
        encoding="utf-8",
    )
    (tmp_path / "Functional.lean").write_text(
        "theorem mma_loop_induction : True := trivial\n",
        encoding="utf-8",
    )
    (tmp_path / "Tolerance.lean").write_text(
        "-- This bound applies only to the synthesized GEMM reduction, without a proof that it represents the PTX output.\n"
        "def w_0 : WriteSummary := sorry\n"
        "theorem write_fits : summary.WriteErrorsFit ℝ := trivial\n",
        encoding="utf-8",
    )
    (tmp_path / "Goal.lean").write_text('def kernelName : String := "synth_gemm"\n', encoding="utf-8")

    audit = audit_package_contract(tmp_path)
    assert audit.dimensions["Concrete"].grade == "KERNEL_BOUND"
    assert audit.dimensions["Structural"].grade == "KERNEL_BOUND"
    assert audit.dimensions["DLF"].grade == "MODEL_ONLY"
    assert audit.dimensions["DRF"].grade == "MODEL_ONLY"
    assert audit.dimensions["Functional"].grade == "MODEL_ONLY"
    assert audit.dimensions["Numerics"].grade == "MODEL_ONLY"
    assert audit.overall_grade == "MODEL_ONLY"


def test_z3_python_and_cli_available() -> None:
    res = solve_smt2(
        "(set-logic QF_BV)\n"
        "(declare-const x (_ BitVec 64))\n"
        "(assert (= (bvadd x (_ bv1 64)) (_ bv42 64)))\n"
        "(check-sat)\n"
        "(get-model)\n"
    )
    assert res.status == "sat"


def test_metam_spec_extractor_reads_official_oleans() -> None:
    mod_fa4 = (
        "Lowered.CuTe.flash_attention_4.src.flash_attn.cute.flash_fwd_sm90."
        "FlashAttentionForwardSm90.sm90.FlashAttentionForwardSm90"
    )
    res = run_engine_cli(["inspect-spec", mod_fa4])
    assert res.returncode == 0, res.stderr
    assert "Extracted 1 MemSpec declaration(s)" in res.stdout
    assert "Block / Cluster : (384, 1, 1)" in res.stdout
    assert "17 PTX params" in res.stdout
    assert "4 TMA maps" in res.stdout

    mod_tr = (
        "Lowered.CUDA.deepgemm.src.deep_gemm.include.deep_gemm.impls.smxx_layout."
        "transpose_fp32.sm100.transpose_fp32"
    )
    res2 = run_engine_cli(["inspect-spec", mod_tr])
    assert res2.returncode == 0, res2.stderr
    assert "Block / Cluster : (512, 1, 1)" in res2.stdout
    assert "3 PTX params" in res2.stdout
    assert "G: Nat" in res2.stdout and "MN: Nat" in res2.stdout and "SFK: Nat" in res2.stdout


def test_pipeline_online_smt_and_metam_integration() -> None:
    ptx = REPO_ROOT / "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx"
    res = run_engine_cli(["inspect", str(ptx)])
    assert res.returncode == 0, res.stderr
    assert "[MetaM .olean]" in res.stdout
    assert "SMT Online      :" in res.stdout
    assert "unavailable" not in res.stdout
    assert "disabled" not in res.stdout

    res_nosmt = run_engine_cli(["inspect", str(ptx), "--no-smt"])
    assert res_nosmt.returncode == 0, res_nosmt.stderr
    assert "SMT Online      : disabled (--no-smt)" in res_nosmt.stdout


def test_scoreboard_markdown_formatter_smoke() -> None:
    sample = {
        "total_families": 1,
        "check_lean": False,
        "use_smt": True,
        "summary_by_dimension": {
            dim: {
                "OFFICIAL_EQUIV": 1 if dim == "Concrete" else 0,
                "KERNEL_BOUND": 0,
                "MODEL_ONLY": 0,
                "FALLBACK_PLACEHOLDER": 0 if dim == "Concrete" else 1,
                "MISSING": 0,
            }
            for dim in ("Concrete", "Structural", "DLF", "DRF", "Functional", "Numerics")
        },
        "families": [],
    }
    md = format_scoreboard_markdown(sample)
    assert "# TensorLean 36-Family Contract Audit Scoreboard" in md
    assert "| Concrete | 1 | 0 | 0 | 0 | 0 |" in md
