"""Phase 6 (P5) tests: official Reconstruct.Disproof negations across all 5 bug classes."""

from __future__ import annotations

from pathlib import Path

from tensorlean.contract_audit import audit_package_contract
from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import audit_axioms, run_engine_cli

DIVERGENT_BAR_PTX = """\
.version 8.5
.target sm_90
.address_size 64

.visible .entry divergent_bar_kernel(
    .param .u64 out_ptr
)
.maxntid 32, 1, 1
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;

    mov.u32 %r1, %tid.x;
    setp.ge.u32 %p1, %r1, 16;
    @%p1 bra L_SKIP;
    bar.sync 0;
L_SKIP:
    ret;
}
"""

WW_RACE_PTX = """\
.version 8.5
.target sm_90
.address_size 64

.visible .entry ww_race_kernel(
    .param .u64 out_ptr
)
.maxntid 32, 1, 1
{
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;

    mov.u32 %r1, %tid.x;
    ld.param.u64 %rd1, [out_ptr];
    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra L_WR1;
    mov.u32 %r2, 2;
    st.global.u32 [%rd1], %r2;
    bra L_END;
L_WR1:
    mov.u32 %r3, 1;
    st.global.u32 [%rd1], %r3;
L_END:
    ret;
}
"""


def test_p5_deepgemm_overflow_and_align16_official_disproof(tmp_path: Path) -> None:
    """DeepGEMM #490 (32-bit wrap) & #518 (unaligned v4 load) emit OFFICIAL_EQUIV Reconstruct.Disproof certs."""
    cases = [
        (
            "transpose_fp32",
            "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx",
            ["not_no_wrap32_site_", "not_vector_aligned_16_site_"],
        ),
        (
            "pack_fp32",
            "proofs/DeepGEMM/pack_fp32_into_ue8m0/sm100_cfe0c7309e/kernel.ptx",
            ["not_vector_aligned_16_site_"],
        ),
        (
            "transpose_and_pack",
            "proofs/DeepGEMM/transpose_and_pack_fp32_into_ue8m0/sm100_5d5cd37333/kernel.ptx",
            ["not_vector_aligned_16_site_"],
        ),
    ]
    for name, rel_ptx, required_tokens in cases:
        out = tmp_path / name
        res = run_engine_cli(["verify", str(REPO_ROOT / rel_ptx), "--out", str(out), "--no-smt"])
        assert res.returncode == 0, res.stderr

        audit = audit_package_contract(out)
        assert audit.dimensions["Disproof"].grade == "OFFICIAL_EQUIV", (
            f"{name} Disproof: {audit.dimensions['Disproof'].reason}"
        )

        disproof_file = out / "BugDisproof.lean"
        src = disproof_file.read_text(encoding="utf-8")
        assert "import Reconstruct.Disproof" in src
        assert "writeParams" in src
        assert "evalInt_of_mkConcreteEnv" in src
        for tok in required_tokens:
            assert tok in src, f"{name}: missing {tok}"

        ok, log = audit_axioms(disproof_file)
        assert ok, f"{name}/BugDisproof.lean failed Lean kernel check:\n{log}"


def test_p5_fa3_div_by_zero_official_disproof(tmp_path: Path) -> None:
    """FA3 #3184 (div.s32 by 0) emits OFFICIAL_EQUIV not_div_defined_site_* with zero false-positive deadlocks."""
    ptx = REPO_ROOT / "proofs/FA3/prepare_varlen_num_blocks_kernel/a34b27026a/kernel.ptx"
    out = tmp_path / "fa3_varlen"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Disproof"].grade == "OFFICIAL_EQUIV", audit.dimensions["Disproof"].reason

    disproof_file = out / "BugDisproof.lean"
    src = disproof_file.read_text(encoding="utf-8")
    assert "import Reconstruct.Disproof" in src
    assert "not_div_defined_site_" in src
    assert "not_deadlockFree_and_not_terminates_" not in src

    ok, log = audit_axioms(disproof_file)
    assert ok, f"FA3 prepare_varlen BugDisproof.lean failed Lean kernel check:\n{log}"


def test_p5_synthetic_divergent_bar_sync_deadlock_disproof(tmp_path: Path) -> None:
    """Divergent all-CTA bar.sync kernel synthesizes OFFICIAL_EQUIV SyncModel deadlock refutation."""
    ptx = tmp_path / "divergent_bar.ptx"
    ptx.write_text(DIVERGENT_BAR_PTX, encoding="utf-8")
    out = tmp_path / "out_deadlock"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt", "--no-meta-spec"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Disproof"].grade == "OFFICIAL_EQUIV", audit.dimensions["Disproof"].reason

    disproof_file = out / "BugDisproof.lean"
    src = disproof_file.read_text(encoding="utf-8")
    assert "not_deadlockFree_and_not_terminates_0" in src
    assert "not_deadlockFree_and_not_terminates_of_stuck" in src
    assert "runGroupTrace_sound" in src
    assert "allGroupsBlocked_sound" in src

    ok, log = audit_axioms(disproof_file)
    assert ok, f"divergent_bar BugDisproof.lean failed Lean kernel check:\n{log}"


def test_p5_synthetic_data_race_drf_disproof(tmp_path: Path) -> None:
    """Two-group write-write data race synthesizes OFFICIAL_EQUIV DisjointMod negation."""
    ptx = tmp_path / "ww_race.ptx"
    ptx.write_text(WW_RACE_PTX, encoding="utf-8")
    out = tmp_path / "out_race"
    res = run_engine_cli(["verify", str(ptx), "--out", str(out), "--no-smt", "--no-meta-spec"])
    assert res.returncode == 0, res.stderr

    audit = audit_package_contract(out)
    assert audit.dimensions["Disproof"].grade == "OFFICIAL_EQUIV", audit.dimensions["Disproof"].reason

    disproof_file = out / "BugDisproof.lean"
    src = disproof_file.read_text(encoding="utf-8")
    assert "not_drf_disjoint_site_" in src
    assert "PtxSem.Symbolic.Reconstruct.DlfDrf.DisjointMod" in src
    assert "evalInt_of_mkConcreteEnv" in src

    ok, log = audit_axioms(disproof_file)
    assert ok, f"ww_race BugDisproof.lean failed Lean kernel check:\n{log}"
