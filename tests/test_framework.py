"""Integration, adversarial & end-to-end verification tests for TensorLean."""

from __future__ import annotations

import re
from pathlib import Path

from tensorlean.benchmark import DEFAULT_SUITE
from tensorlean.smt import solve_smt2
from tensorlean.toolchain import ENGINE_DIR, REPO_ROOT, UPSTREAM_LEAN_DIR, inspect_toolchain
from tensorlean.verifier import (
    _static_audit_official_lean,
    audit_axioms,
    classify_proof_tier,
    is_official_proof_dir,
    list_official_proofs,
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


def test_audit_rejects_unprinted_axioms(tmp_path: Path) -> None:
    source = tmp_path / "Hidden.lean"
    source.write_text("axiom arbitrary : False\nprivate theorem hidden : 1 = 2 := arbitrary.elim\n")
    ok, log = audit_axioms(source)
    assert not ok and "Forbidden axiom arbitrary" in log, log


def test_fa4_batch_index_total_end_to_end(tmp_path: Path) -> None:
    kernels = REPO_ROOT / "proofs/FA4/CuSeqlensToBlocksKernel"

    # 1. Original SM90 & SM100 CuBlocksToBatchKernel: full package + REACHABILITY + POST tier.
    for instance in ("sm90_74e49652dd", "sm100_c7f79fcb39"):
        out = tmp_path / instance
        res = run_engine_cli(["verify", str(kernels / instance / "kernel.ptx"), "--out", str(out)])
        assert res.returncode == 0, res.stderr
        func_src = (out / "Functional.lean").read_text(encoding="utf-8")
        assert "Fa4BatchIndex.TotalCorrectOfMemSpec" in func_src
        assert classify_proof_tier(out).startswith("REACHABILITY + POST")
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


def test_deepgemm_transpose_fp32_sm100_generic_rewrite_cert(tmp_path: Path) -> None:
    ptx_path = REPO_ROOT / "proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx"

    # 1. Original SM100 DeepGEMM transpose_fp32: 100% generic RewriteCert (4/4 writes + exact numerics).
    out = tmp_path / "transpose_sm100"
    res = run_engine_cli(["verify", str(ptx_path), "--out", str(out)])
    assert res.returncode == 0, res.stderr
    func_src = (out / "Functional.lean").read_text(encoding="utf-8")
    assert func_src.count("theorem milestone_kl_eq_rawS") == 4
    assert classify_proof_tier(out).startswith("FULL REWRITE + NUMERICS (4/4")
    ok, results = verify_proof_package(out)
    assert ok, "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)

    # 2. Adversarial register-swapped SM100 transpose_fp32 MUST PASS generic RewriteCert Lean kernel check.
    original = ptx_path.read_text(encoding="utf-8")
    swapped = tmp_path / "transpose_sm100_regswapped.ptx"
    swapped.write_text(
        _swap_regs(original, [("%r21", "%r19"), ("%rd12", "%rd11"), ("%rs3", "%rs4"), ("%f5", "%f6")]),
        encoding="utf-8",
    )
    out_swap = tmp_path / "transpose_swap_out"
    res_swap = run_engine_cli(["verify", str(swapped), "--out", str(out_swap)])
    assert res_swap.returncode == 0, res_swap.stderr
    assert (out_swap / "Functional.lean").read_text(encoding="utf-8").count("theorem milestone_kl_eq_rawS") == 4
    ok_swap, log_swap = audit_axioms(out_swap / "Functional.lean")
    assert ok_swap, log_swap

    # 3. Adversarial buggy mutant (wrong lane stored to shared memory) MUST NOT certify all 4 writes.
    store = "st.shared.f32 \t[%r21], %f1;"
    assert original.count(store) == 1
    mutant = tmp_path / "transpose_wrong_lane.ptx"
    mutant.write_text(original.replace(store, "st.shared.f32 \t[%r21], %f2;"), encoding="utf-8")
    out_mut = tmp_path / "transpose_mut_out"
    res_mut = run_engine_cli(["verify", str(mutant), "--out", str(out_mut)])
    assert res_mut.returncode == 0, res_mut.stderr
    mut_func = (out_mut / "Functional.lean").read_text(encoding="utf-8")
    assert mut_func.count("theorem milestone_kl_eq_rawS") < 4


def test_official_proof_packages_support(tmp_path: Path) -> None:
    # 1. Discover all official proof packages under proofs/{FA2,FA3,FA4,DeepGEMM}.
    all_official = list_official_proofs()
    assert len(all_official) == 185, f"expected 185 official proofs, got {len(all_official)}"
    suites = {p.suite for p in all_official}
    assert suites == {"FA2", "FA3", "FA4", "DeepGEMM"}

    fa4 = list_official_proofs(suite="FA4")
    assert len(fa4) == 17
    sample_dir = REPO_ROOT / "proofs/FA4/FlashAttentionBackwardPreprocess/d9fb1b0e62"
    assert is_official_proof_dir(sample_dir)
    assert classify_proof_tier(sample_dir).startswith("OFFICIAL PROOF PACKAGE")

    # 2. Static audit passes clean official files and rejects sorry / native_decide / custom axiom.
    assert _static_audit_official_lean(sample_dir / "Goal.lean") == []
    assert _static_audit_official_lean(sample_dir / "Internal/DRF/Certificate.lean") == []

    bad_sorry = tmp_path / "BadSorry.lean"
    bad_sorry.write_text("theorem bad : True := by sorry\n", encoding="utf-8")
    assert _static_audit_official_lean(bad_sorry)

    bad_nd = tmp_path / "BadND.lean"
    bad_nd.write_text("theorem bad : 1 = 1 := by native_decide\n", encoding="utf-8")
    assert _static_audit_official_lean(bad_nd)

    bad_ax = tmp_path / "BadAx.lean"
    bad_ax.write_text("axiom fake_soundness : False\n", encoding="utf-8")
    assert _static_audit_official_lean(bad_ax)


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
        struct_src = (out / "Structural.lean").read_text(encoding="utf-8")
        assert "theorem view_forms : HasViewFormsOfLayout" in struct_src, name
        assert "theorem output_places : summary.BoxOutputPlaces" in struct_src, name
        assert "theorem launch_fits_of_cuda" in struct_src, name
        assert "theorem box_one_writer_of_no_padding" in struct_src, name
        assert "theorem box_output_places_of_no_padding" in struct_src, name
        assert "theorem nested_box_all_structural_of_lands" in struct_src, name
        assert classify_proof_tier(out).startswith("REACHABILITY + POST"), name
        ok, results = verify_proof_package(out)
        assert ok, f"{name} failed:\n" + "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)


def test_async_tensor_core_main_kernels(tmp_path: Path) -> None:
    """Generic async Tensor-Core main kernels (Hopper GEMM + FA4 Forward online-softmax)
    must compile with their explicit model and footprint proof tiers."""
    cases = [
        (
            "sm90_gemm",
            REPO_ROOT / "proofs" / "DeepGEMM" / "sm90_bf16_gemm_impl" / "a3e3a5db20" / "kernel.ptx",
            "ASYNC TENSOR-CORE (no PTX post, fpExecB64 SGridStep* MemSpec.frame + MemSpec ViewForms+OutputPlaces + TMA/WGMMA EvalMod64 + Grid Bijection + PipeDrf2D + MMA reduction identity + local GEMM model + ExactDefsRun + HwApproxInnerProd + WriteErrorsFit ℝ)",
        ),
        (
            "fa4_fwd",
            REPO_ROOT / "proofs" / "FA4" / "FlashAttentionForwardSm90" / "sm90_19ccf74341" / "kernel.ptx",
            "ASYNC TENSOR-CORE (no PTX post, fpExecB64 Mixed SGridStep* MemSpec.frame + MemSpec ViewForms+OutputPlaces + TMA/WGMMA EvalMod64 + Grid Bijection + PipeDrf2D + MMA reduction identity + Online-Softmax Cocycle + PTX-derived delayed reduction (exact real) + SM90 output dataflow + real row identities + local GEMM model + ExactDefsRun + HwApproxInnerProd + WriteErrorsFit ℝ)",
        ),
    ]
    for name, ptx, expected_tier in cases:
        out = tmp_path / f"tc_{name}"
        res = run_engine_cli(["verify", str(ptx), "--out", str(out)])
        assert res.returncode == 0, f"{name} CLI failed: {res.stderr}"
        assert "AffSpec.checkAll=true, checkDlfMatchesAffSpec=true" in res.stdout, name
        tier = classify_proof_tier(out)
        assert tier == expected_tier, f"{name}: got tier {tier!r}, expected {expected_tier!r}"
        conc_txt = (out / "Concrete.lean").read_text(encoding="utf-8")
        assert "theorem sgrid_frame_and_footprint" in conc_txt, name
        assert "theorem sgrid_memSpec_frame" in conc_txt, name
        struct_txt = (out / "Structural.lean").read_text(encoding="utf-8")
        assert "theorem view_forms : HasViewFormsOfLayout" in struct_txt, name
        assert "theorem output_places : summary.BoxOutputPlaces" in struct_txt, name
        assert "theorem launch_fits_of_cuda" in struct_txt, name
        assert "theorem nested_box_all_structural_of_lands" in struct_txt, name
        assert "theorem tma_wgmma_swizzle_cancel" in struct_txt, name
        assert "theorem tma_2d_box_eval_sound" in struct_txt, name
        assert "theorem tma_2d_u64_evalMod_sound" in struct_txt, name
        assert "theorem box_one_writer_of_no_padding" in struct_txt, name
        assert "theorem box_output_places_of_no_padding" in struct_txt, name
        assert "theorem wgAccumAt_bijection" in struct_txt, name
        assert "theorem persistent_grid_element_bijection" in struct_txt, name
        assert "theorem all_grid_structural" in struct_txt, name
        func_txt = (out / "Functional.lean").read_text(encoding="utf-8")
        assert "theorem wgAccumAt_tile_sound" in func_txt, name
        tol_txt = (out / "Tolerance.lean").read_text(encoding="utf-8")
        assert "theorem exact_and_error_coupled" in tol_txt, name
        assert "theorem write_hw_inner_prod_fits_tol" in tol_txt, name
        assert "Tolerance source:" in tol_txt
        if name == "fa4_fwd":
            assert "parsed specification field mO" in tol_txt
            assert "N_max=8" in tol_txt
            goal = (out / "Goal.lean").read_text()
            assert "AttentionRow.epilogue_eq" in goal
            assert "theorem loop_extraction" in goal
            assert "theorem online_projection_correct" in goal
            assert "theorem first_lse_plan_extracted" in goal
            assert "theorem lowered_lse_math_eq" in goal
            assert "theorem initial_wgmma_box_geometry" in goal
            assert "32 initial operand/box checks" in res.stdout
            assert "Unresolved collective writes: [1714, 1716]" in res.stdout
            assert "theorem first_lse_projection_eq_batchForward" in goal
            assert "2 denominators, 64 PV lanes" in res.stdout
            assert not any("import FA4." in f.read_text() for f in out.glob("*.lean"))
        ok, results = verify_proof_package(out, require_online_row=name == "fa4_fwd")
        assert ok, f"{name} failed:\n" + "\n".join(f"{n}: {ok_}\n{l}" for n, ok_, l in results if not ok_)

        if name == "fa4_fwd":
            # Even a theorem with the right conclusion must not assume its own result.
            ns = re.search(r"^namespace (Generated\.\w+\.Goal)$", goal, re.MULTILINE)[1]
            fake = tmp_path / "Conditional.lean"
            fake.write_text(
                "import Concrete\nimport TensorLean.Loop.OnlineExtract\n"
                f"namespace {ns}\nopen TensorLean.Loop.OnlineRow\n"
                "def inferredLoops : List Witness := []\n"
                "theorem online_projection_correct (h : Solved Concrete.body inferredLoops) :\n"
                f"    Solved Concrete.body inferredLoops := h\nend {ns}\n"
            )
            ok, log = audit_axioms(fake, extra_lean_path=out, require_online_row=True)
            assert not ok and "No unconditional online row proof" in log, log


def test_fa4_sm90_output_producers(tmp_path: Path) -> None:
    path = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    src = path.read_text(encoding="utf-8")
    zero_lse, count = re.subn(r"(st\.global\.b32\s+\[[^]]+\], )%r\d+;", r"\g<1>0;", src)
    assert count == 2
    zero_o, count = re.subn(
        r"cvt\.rn\.bf16x2\.f32\s+(%r\d+), %r\d+, %r\d+;",
        lambda m: f"mov.b32 {m[1]}, 0;" if 1008 <= int(m[1][2:]) <= 1039 else m[0],
        src,
    )
    assert count >= 32 and zero_o.count("mov.b32 %r10") == 32
    cases = [
        (zero_lse, "LSE store"),
        (zero_o, "O stmatrix"),
        (src.replace("[%rd7+32], %r40;", "[%rd7+32], %r39;"), "same row"),
        (src.replace("lg2.approx.ftz.f32", "ex2.approx.ftz.f32"), "log-sum-exp"),
        (src.replace("%r1008, %r975, %r974;", "%r1008, %r975, %r973;"), "accumulator"),
        (src.replace("%r1008, %r975, %r974;", "%r1008, %r974, %r975;"), "accumulator"),
        (src.replace("%r927, %r1252, %r926;", "%r927, %r1253, %r926;"), "O stmatrix"),
        (src.replace("%rd75, %rd11;", "%rd75, %rd3;"), "mO"),
    ]
    for idx, (text, reason) in enumerate(cases):
        assert text != src
        mutant = tmp_path / f"mutant{idx}.ptx"
        mutant.write_text(text)
        out = tmp_path / f"rejected{idx}"
        res = run_engine_cli(["verify", str(mutant), "--out", str(out)])
        assert res.returncode != 0 and "unverified SM90 output dataflow" in res.stderr, res
        assert reason in res.stderr and not (out / "Goal.lean").exists(), res.stderr

    renamed = tmp_path / "renamed.ptx"
    renamed.write_text(_swap_regs(src, [("%r39", "%r40"), ("%r1009", "%r1011"), ("%p71", "%p72")]))
    out = tmp_path / "renamed"
    res = run_engine_cli(["verify", str(renamed), "--out", str(out)])
    assert res.returncode == 0, res.stderr
    goal = (out / "Goal.lean").read_text()
    assert "theorem sm90_output_dataflow" in goal
    assert "theorem first_lse_projection_eq_batchForward" in goal
    assert "def firstLseStore : TensorLean.Check.AttentionOutput.LseStore := { site := 1701" in goal
    assert "termNormSpec" not in (out / "Functional.lean").read_text()


def test_wgmma_box_geometry_requires_the_producer_address(tmp_path: Path) -> None:
    ptx = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    original = ptx.read_text()
    producer = "[%r8], [%rd78,"
    assert original.count(producer) == 1
    mutant = tmp_path / "misplaced_key_box.ptx"
    mutant.write_text(original.replace(producer, "[%r7], [%rd78,"))
    base = run_engine_cli(["verify", str(ptx), "--out", str(tmp_path / "base")])
    changed = run_engine_cli(["verify", str(mutant), "--out", str(tmp_path / "changed")])
    assert base.returncode == changed.returncode == 0, (base.stderr, changed.stderr)
    goal = (tmp_path / "base" / "Goal.lean").read_text()
    assert "theorem initial_wgmma_source_sites" in goal
    assert "theorem initial_wgmma_source_after_completion" in goal
    assert "theorem initial_tma_byte_budgets" in goal
    assert "theorem initial_tma_budget_releases_on_trace" in goal
    assert "theorem initial_tma_wait_on_cta_trace" in goal
    assert "theorem initial_wgmma_wait_control" in goal
    assert "theorem initial_tma_sibling_disjoint" in goal
    assert "theorem initial_wgmma_operand_eq_copied" in goal
    assert "Initial TMA budgets: 2 checked byte totals" in base.stdout
    assert "Initial WGMMA waits: 32 operand/wait witnesses" in base.stdout
    assert "Initial TMA destinations: 12 disjoint ordered copy pairs" in base.stdout
    assert "Initial TMA destinations: 6 disjoint ordered copy pairs" in changed.stdout
    assert "32 initial operand/box checks" in base.stdout
    assert "16 initial operand/box checks" in changed.stdout
    assert "Unresolved collective writes: [1714, 1716]" in changed.stdout
    assert "unverified=4" in changed.stdout


def test_initial_tma_budget_requires_all_transfer_bytes(tmp_path: Path) -> None:
    ptx = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    text = ptx.read_text()
    arrival_bytes = "mov.b32 	%r1053, 32768;"
    assert text.count(arrival_bytes) == 1
    mutant = tmp_path / "incompatible_phase_budget.ptx"
    mutant.write_text(text.replace(arrival_bytes, "mov.b32 	%r1053, 16384;"))
    out = tmp_path / "generated"
    result = run_engine_cli(["verify", str(mutant), "--out", str(out)])
    assert result.returncode == 0, result.stderr
    assert "32 initial operand/box checks" in result.stdout
    assert "Initial TMA budgets: 1 checked byte totals" in result.stdout


def test_initial_wgmma_wait_requires_successful_probe(tmp_path: Path) -> None:
    ptx = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    text = ptx.read_text()
    success = "@%p22 bra 	$L__BB0_59;"
    assert text.count(success) == 1
    mutant = tmp_path / "inverted_probe_branch.ptx"
    mutant.write_text(text.replace(success, "@!%p22 bra 	$L__BB0_59;"))
    result = run_engine_cli(["verify", str(mutant), "--out", str(tmp_path / "generated")])
    assert result.returncode == 0, result.stderr
    assert "Initial TMA budgets: 2 checked byte totals" in result.stdout
    assert "Initial WGMMA waits: 16 operand/wait witnesses" in result.stdout


def test_lse_generator_accepts_renamed_entry_and_spec(tmp_path: Path) -> None:
    kernel = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    ptx = kernel.read_text()
    entry = re.search(r"\.entry\s+(\w+)", ptx)[1]
    renamed_entry = "renamed_batched_attention_entry"
    source = REPO_ROOT / "specs/CuTe/flash_attention_4/src/flash_attn/cute/flash_fwd_sm90.lean"
    lowered, = (REPO_ROOT / "proofs/Lowered").rglob("FlashAttentionForwardSm90.lean")
    lowered_body = "\n".join(
        line for line in lowered.read_text().splitlines() if not line.startswith("import ")
    )
    spec = "import Spec.Lowering.MemSpec\n" + source.read_text() + "\n" + lowered_body
    fixture = tmp_path / "RenamedSpec.lean"
    fixture.write_text(
        spec.replace("FlashAttentionForwardSm90_spec", "RenamedBatchedMathSpec")
        .replace(entry, renamed_entry)
    )
    renamed_ptx = tmp_path / "renamed.ptx"
    renamed_ptx.write_text(ptx.replace(entry, renamed_entry))
    out = tmp_path / "generated"
    res = run_engine_cli(["verify", str(renamed_ptx), "--spec-file", str(fixture), "--out", str(out)])
    assert res.returncode == 0, res.stderr
    goal = (out / "Goal.lean").read_text()
    assert "theorem first_lse_plan_extracted" in goal
    assert "theorem lowered_lse_math_eq" in goal
    assert f"{renamed_entry}.memSpec" in goal


def test_fa4_scalar_scheduler_layout(tmp_path: Path) -> None:
    paths = sorted((REPO_ROOT / "proofs/FA4/FlashPrepareScheduler").glob("*/kernel.ptx"))
    assert len(paths) == 2
    for ptx in paths:
        out = tmp_path / ptx.parent.name
        res = run_engine_cli(["verify", str(ptx), "--out", str(out)])
        assert res.returncode == 0, res.stderr
        assert "theorem output_places" in (out / "Structural.lean").read_text()
        ok, log = audit_axioms(out / "Structural.lean")
        assert ok, log


def test_require_post_checks_theorem_type(tmp_path: Path) -> None:
    # A suggestive comment or #check is not a postcondition.
    local = tmp_path / "Model.lean"
    local.write_text(
        "-- SGridStep MemSpec.post Fa4BatchIndex.TotalCorrectOfMemSpec\n"
        "def body : Nat := 0\n"
        "theorem functional_holds : body + 1 = 1 := rfl\n"
    )
    ok, log = audit_axioms(local, require_post=True)
    assert not ok and "No supported PTX MemSpec.post" in log, log

    for name, rel, accepted in [
        ("batch", "CuSeqlensToBlocksKernel/sm90_74e49652dd", True),
        ("forward", "FlashAttentionForwardSm90/sm90_19ccf74341", False),
    ]:
        out = tmp_path / name
        ptx = REPO_ROOT / "proofs/FA4" / rel / "kernel.ptx"
        result = run_engine_cli(["verify", str(ptx), "--out", str(out)])
        assert result.returncode == 0, result.stderr
        ok, log = audit_axioms(out / "Functional.lean", require_post=True)
        assert ok == accepted, log
        if not accepted:
            assert "No supported PTX MemSpec.post" in log


def test_online_loop_synthesis(tmp_path: Path) -> None:
    """Exercise extraction on the production loop, including changes inside the backedge."""
    path = REPO_ROOT / "proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx"
    src = path.read_text()
    changes = [
        ("%r729, %r1252, %r34, %r1182;", "%r729, %r1252, %r35, %r1182;"),
        ("%r730, %r729, %r1183;", "%r730, %r729, %r1182;"),
        ("%r1186, %r34, %r1186;", "%r1186, %r35, %r1186;"),
        ("%r727, %r1185, %r661;", "%r727, %r661, %r1185;"),
        ("%r1256, %r1183, %r1182;", "%r1256, %r1182, %r1183;"),
        ("%r1290, 1;", "%r1290, 0;"),
        ("%r615, 1;", "%r615, 0;"),
        ("%r606, 1;", "%r606, 0;"),
        # Prologue, bypass path and drain must agree with the loop.
        ("%r406, %r374, 0f00000000;", "%r406, %r374, 0f3F800000;"),
        ("%r180, %r111, 0fFF800000,", "%r180, %r112, 0fFF800000,"),
        ("%r1256, %r375, %r374;", "%r1256, %r374, %r375;"),
        ("%r1290, %r1288;", "%r1290, 1;"),
        ("%r1290, 0;\n\tmov.b32 \t%r1184", "%r1290, 1;\n\tmov.b32 \t%r1184"),
        ("%r898, 1;", "%r898, 0;"),
        ("%r179, %r176, 1;", "%r179, %r176, 2;"),
        ("setp.ne.b32 \t%p24,", "setp.eq.b32 \t%p24,"),
        ("%p55, %r176, -1;", "%p55, %r176, 0;"),
        ("%r177, -1;", "%r177, -2;"),
    ]
    for idx, (before, after) in enumerate(changes):
        assert src.count(before) == 1
        mutant = tmp_path / f"loop_{idx}.ptx"
        mutant.write_text(src.replace(before, after))
        out = tmp_path / f"rejected_{idx}"
        res = run_engine_cli(["verify", str(mutant), "--out", str(out)])
        assert res.returncode != 0 and "unverified online recurrence" in res.stderr, res
        assert not (out / "Goal.lean").exists()

    # Interchanging two independent addends is legal in the exact-real
    # projection. The emitted proof must track the new order and registers.
    permuted = src.replace("%r730, %r729, %r1183;", "%r730, %r729, %r1178;")
    permuted = permuted.replace("%r731, %r730, %r1178;", "%r731, %r730, %r1183;")
    permuted = permuted.replace("%r406, %r374, 0f00000000;", "%r406, %r375, 0f00000000;")
    permuted = permuted.replace("%r407, %r406, %r375;", "%r407, %r406, %r374;")
    renamed = tmp_path / "permuted.ptx"
    renamed.write_text(_swap_regs(permuted, [("%r1252", "%r1253"), ("%r34", "%r35")]))
    out = tmp_path / "permuted"
    res = run_engine_cli(["verify", str(renamed), "--out", str(out)])
    assert res.returncode == 0, res.stderr
    goal = " ".join((out / "Goal.lean").read_text().split())
    assert "den := 1253" in goal and "ratio := 35" in goal
    assert "maskShift := 178" in goal
    assert "firstDenOrder := [1, 0, 2, 3" in goal
    first_lse_plan = goal.split("def firstLsePlan", 1)[1].split("set_option", 1)[0]
    assert "denOrder := [0, 2, 1, 3" in first_lse_plan
    assert "firstDenOrder := [1, 0, 2, 3" in first_lse_plan
    assert "denOrder := [0, 2, 1, 3" in goal
    assert "pvOrder := [0, 1, 2, 3" in goal
    assert "theorem online_projection_correct" in goal

    # No kernel-name match or spec metadata is needed for the row theorem.
    entry = re.search(r"\.entry\s+(\w+)", src)[1]
    bare = tmp_path / "unlabelled.ptx"
    bare.write_text(renamed.read_text().replace(entry, "projected_unlabelled_example"))
    out = tmp_path / "unlabelled"
    res = run_engine_cli(["verify", str(bare), "--out", str(out)])
    assert res.returncode == 0 and "standalone PTX mode" in res.stdout, res
    goal = (out / "Goal.lean").read_text()
    assert "theorem online_projection_correct" in goal
    assert "theorem sm90_output_dataflow" not in goal
