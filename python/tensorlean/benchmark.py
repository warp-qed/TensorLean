"""Automated multi-kernel verification benchmark runner with Lean kernel & axiom audit."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from tensorlean.toolchain import REPO_ROOT
from tensorlean.verifier import run_engine_cli, verify_proof_package


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    ptx_rel: str
    category: str
    entry: str | None = None


DEFAULT_SUITE: list[BenchmarkCase] = [
    # --- DeepGEMM (13/16 official families, 16 instances across SM90 + SM100) ---
    BenchmarkCase(
        name="deepgemm_transpose_fp32_sm100",
        ptx_rel="proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx",
        category="DeepGEMM (SM100)",
    ),
    BenchmarkCase(
        name="deepgemm_transpose_fp32_sm90",
        ptx_rel="proofs/DeepGEMM/transpose_fp32/sm90_46ff26940f/kernel.ptx",
        category="DeepGEMM (SM90)",
    ),
    BenchmarkCase(
        name="deepgemm_transpose_pack_sm90",
        ptx_rel="proofs/DeepGEMM/transpose_and_pack_fp32_into_ue8m0/sm90_1286628b11/kernel.ptx",
        category="DeepGEMM (SM90)",
    ),
    BenchmarkCase(
        name="deepgemm_transpose_pack_sm100",
        ptx_rel="proofs/DeepGEMM/transpose_and_pack_fp32_into_ue8m0/sm100_5d5cd37333/kernel.ptx",
        category="DeepGEMM (SM100)",
    ),
    BenchmarkCase(
        name="deepgemm_pack_ue8m0_sm100",
        ptx_rel="proofs/DeepGEMM/pack_fp32_into_ue8m0/sm100_cfe0c7309e/kernel.ptx",
        category="DeepGEMM (SM100)",
    ),
    BenchmarkCase(
        name="deepgemm_pack_ue8m0_sm90",
        ptx_rel="proofs/DeepGEMM/pack_fp32_into_ue8m0/sm90_572964f7c0/kernel.ptx",
        category="DeepGEMM (SM90)",
    ),
    BenchmarkCase(
        name="deepgemm_sm90_bf16_gemm",
        ptx_rel="proofs/DeepGEMM/sm90_bf16_gemm_impl/sm90_7b7d46b250/kernel.ptx",
        category="DeepGEMM (SM90 GEMM)",
        entry="_ZN9deep_gemm19sm90_bf16_gemm_implILN4cute4UMMA5MajorE0ELS3_0ELj0ELj4096ELj4096ELj1ELj128ELj128ELj64ELj128ELj128ELj128ELj6ELj128ELj256ELj1ELb0ELj132ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tEEEvPijjj14CUtensorMap_stS8_S8_",
    ),
    BenchmarkCase(
        name="deepgemm_sm90_fp8_1d1d_gemm",
        ptx_rel="proofs/DeepGEMM/sm90_fp8_gemm_1d1d_impl/sm90_58105840a4/kernel.ptx",
        category="DeepGEMM (SM90 GEMM)",
        entry="_ZN9deep_gemm23sm90_fp8_gemm_1d1d_implILj0ELj4096ELj4096ELj1ELj128ELj128ELj128ELj128ELj128ELj4ELj128ELj256ELj1ELb0ELj132ELNS_8GemmTypeE0EfEEvP13__nv_fp8_e4m3S3_PiP14CUtensorMap_stjjjS5_S5_S5_S5_S5_",
    ),
    BenchmarkCase(
        name="deepgemm_sm90_fp8_1d2d_gemm",
        ptx_rel="proofs/DeepGEMM/sm90_fp8_gemm_1d2d_impl/sm90_8ae5748611/kernel.ptx",
        category="DeepGEMM (SM90 GEMM)",
        entry="_ZN9deep_gemm23sm90_fp8_gemm_1d2d_implILN4cute4UMMA5MajorE0ELj0ELj4096ELj4096ELj1ELj128ELj128ELj128ELj128ELj128ELj128ELj6ELj128ELj256ELj1ELb0ELj132ELNS_8GemmTypeE0EN7cutlass10bfloat16_tEEEvPfPijjj14CUtensorMap_stS9_S9_S9_",
    ),
    BenchmarkCase(
        name="deepgemm_sm90_fp8_mqa",
        ptx_rel="proofs/DeepGEMM/sm90_fp8_mqa_logits/eaf9e9d8fe/kernel.ptx",
        category="DeepGEMM (SM90 MQA)",
        entry="_ZN9deep_gemm19sm90_fp8_mqa_logitsILj64ELj128ELj2ELj256ELj3ELj3ELj132ELj128ELj512EfEEvjjjPjS1_PT8_14CUtensorMap_stS4_S4_S4_",
    ),
    BenchmarkCase(
        name="deepgemm_sm90_fp8_paged_mqa",
        ptx_rel="proofs/DeepGEMM/sm90_fp8_paged_mqa_logits/sm90_0fe5864333/kernel.ptx",
        category="DeepGEMM (SM90 MQA)",
        entry="_ZN9deep_gemm25sm90_fp8_paged_mqa_logitsILj1ELj64ELj128ELj64ELb0ELb0ELj3ELj3ELj256ELj128ELj512EfEEvjjjPKjPT10_S2_S2_S2_14CUtensorMap_stS5_S5_S5_",
    ),
    BenchmarkCase(
        name="deepgemm_sm100_bmn_bnk_gemm",
        ptx_rel="proofs/DeepGEMM/sm100_bmn_bnk_mn_gemm_impl/sm100_8d39e869b6/kernel.ptx",
        category="DeepGEMM (SM100 GEMM)",
        entry="_ZN9deep_gemm26sm100_bmn_bnk_mn_gemm_implILj512ELj512ELj512ELj128ELj128ELj64ELj8ELj128ELj128ELj4ELj128EEEvj14CUtensorMap_stS1_S1_",
    ),
    BenchmarkCase(
        name="deepgemm_sm100_fp8_fp4_gemm",
        ptx_rel="proofs/DeepGEMM/sm100_fp8_fp4_gemm_1d1d_impl/sm100_fa29f25f61/kernel.ptx",
        category="DeepGEMM (SM100 GEMM)",
        entry="_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implILN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj0ELj4096ELj4096ELj128ELj256ELj128ELj1ELj128ELj128ELj128ELj3ELj2ELj128ELj128ELj1ELb0ELj148ELb0ELb0ELNS_8GemmTypeE0ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tENS_8epilogue9operators8IdentityEEEvPijjjT28_14CUtensorMap_stSD_SD_SD_SD_",
    ),
    BenchmarkCase(
        name="deepgemm_sm100_mqa_logits",
        ptx_rel="proofs/DeepGEMM/sm100_mqa_logits/sm100_9c944685cd/kernel.ptx",
        category="DeepGEMM (SM100 MQA)",
        entry="_ZN9deep_gemm16sm100_mqa_logitsILj64ELj128ELb1ELj2ELj384ELj128ELj3ELj3ELj3ELj148ELj128ELj384EN7cutlass12float_e4m3_tELj3EEEvjjjPKjS4_S4_P13__nv_bfloat1614CUtensorMap_stS7_S7_S7_S7_",
    ),
    BenchmarkCase(
        name="deepgemm_sm100_paged_mqa_logits",
        ptx_rel="proofs/DeepGEMM/sm100_paged_mqa_logits/sm100_b4030d98f3/kernel.ptx",
        category="DeepGEMM (SM100 MQA)",
        entry="_ZN9deep_gemm22sm100_paged_mqa_logitsILj64ELj128ELj64ELj2ELj128ELj3ELj3ELj3ELj384ELj8ELj128ELj384EN7cutlass12float_e4m3_tELj3EEEvjjjPKjP13__nv_bfloat16S4_S4_S4_14CUtensorMap_stS7_S7_S7_S7_",
    ),
    BenchmarkCase(
        name="deepgemm_sm100_tf32_gemm",
        ptx_rel="proofs/DeepGEMM/sm100_tf32_hc_prenorm_gemm_impl/sm100_45d9ef0842/kernel.ptx",
        category="DeepGEMM (SM100 GEMM)",
        entry="_ZN9deep_gemm31sm100_tf32_hc_prenorm_gemm_implILj24ELj4096ELj64ELj32ELj64ELj1ELj128ELj12ELj128ELj128EEEvj14CUtensorMap_stS1_S1_Pf",
    ),
    # --- FlashAttention-4 (8/8 official families — 100% coverage!) ---
    BenchmarkCase(
        name="fa4_cu_blocks_to_batch_sm90",
        ptx_rel="proofs/FA4/CuSeqlensToBlocksKernel/sm90_74e49652dd/kernel.ptx",
        category="FlashAttention-4 (SM90)",
    ),
    BenchmarkCase(
        name="fa4_prepare_scheduler_sm100",
        ptx_rel="proofs/FA4/FlashPrepareScheduler/sm100_a9983ac072/kernel.ptx",
        category="FlashAttention-4 (SM100)",
        entry="kernel_cutlass_kernel_flash_attncuteprepare_schedulerFlashPrepareScheduler_object_at_____tensorptri32_gmem_o_1_tensorptri32_gmem_o_1_None_None_None_None__70__FastDivmodDivisorV2divisor128_0",
    ),
    BenchmarkCase(
        name="fa4_bwd_preprocess_sm90",
        ptx_rel="proofs/FA4/FlashAttentionBackwardPreprocess/d9fb1b0e62/kernel.ptx",
        category="FlashAttention-4 (SM90)",
        entry="kernel_cutlass_kernel_flash_attncuteflash_bwd_preprocessFlashAttentionBackwardPreprocess_object_at__tensorptrbf16gmemalign16oi64div81i64div8i64div8_tensorptrbf16gmemalign16oi64div81i64div_0",
    ),
    BenchmarkCase(
        name="fa4_bwd_postprocess_sm100",
        ptx_rel="proofs/FA4/FlashAttentionBackwardPostprocess/sm100_13e7177d96/kernel.ptx",
        category="FlashAttention-4 (SM100)",
        entry="kernel_cutlass_kernel_flash_attncuteflash_bwd_postprocessFlashAttentionBackwardPostprocess_object_at__tensorptrf32gmemalign16oi64div4i64div41_tensorptrbf16gmemalign16oi64div8i64div8i64div_0",
    ),
    BenchmarkCase(
        name="fa4_fwd_combine_sm90",
        ptx_rel="proofs/FA4/FlashAttentionForwardCombine/d99da0a181/kernel.ptx",
        category="FlashAttention-4 (SM90)",
        entry="kernel_cutlass_kernel_flash_attncuteflash_fwd_combineFlashAttentionForwardCombine_object_at__tensorptrf32gmemalign16o128i64div41i64div4i64div4i64div4_tensorptrf32gmemo1i64i64i64_tensorptr_0",
    ),
    BenchmarkCase(
        name="fa4_block_sparsity_sm90",
        ptx_rel="proofs/FA4/BlockSparsityKernel/b713d886ea/kernel.ptx",
        category="FlashAttention-4 (SM90)",
        entry="kernel_cutlass_kernel_flash_attncutecompute_block_sparsityBlockSparsityKernel_object_at__BlockSparseTensorsmask_block_cnttensorptri32gmemoi64i641mask_block_idxtensorptri32gmemoi64i64i641f_0",
    ),
    BenchmarkCase(
        name="fa4_fwd_sm90",
        ptx_rel="proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx",
        category="FlashAttention-4 (SM90)",
        entry="kernel_cutlass_kernel_flash_attncuteflash_fwd_sm90FlashAttentionForwardSm90_object_at__tensor0000o11101213_tensor0000o11101213_tensor0000o11101213_tensor0000o11101213_tensorptrf32_gmem_o__0",
    ),
    BenchmarkCase(
        name="fa4_bwd_sm90",
        ptx_rel="proofs/FA4/FlashAttentionBackwardSm90/c5dd280e2d/kernel.ptx",
        category="FlashAttention-4 (SM90)",
        entry="kernel_cutlass_kernel_flash_attncuteflash_bwd_sm90FlashAttentionBackwardSm90_object_at__tensor0000o11101213_tensor0000o11101213_tensor0000o11101213_tensor0000o11101213_tensor0000o11101213_0",
    ),
    # --- FlashAttention-3 (4/6 official families) ---
    BenchmarkCase(
        name="fa3_bwd_convert_dq_sm90",
        ptx_rel="proofs/FA3/FlashAttnBwdPostprocessConvertdQ/sm90_10e19f702e/kernel.ptx",
        category="FlashAttention-3 (SM90)",
        entry="_ZN7cutlass13device_kernelIN5flash32FlashAttnBwdPostprocessConvertdQIN4cute5tupleIJNS3_1CILi64EEENS5_ILi128EEEEEENS_10bfloat16_tEfNS_4arch4Sm90ELi256ENS3_8TiledMMAINS3_8MMA_AtomIJNS3_4SM904GMMA27MMA_64x64x16_F32BF16BF16_SSILNSF_5MajorE0ELSH_1ELNSF_7ScaleInE1ELSI_1EEEEEENS3_6LayoutINS4_IJNS5_ILi1EEENS5_ILi2EEESM_EEENS4_IJNS5_ILi0EEESM_SP_EEEEENS4_IJNS3_10UnderscoreESS_SS_EEEEELb0EEEEEvNT_6ParamsE",
    ),
    BenchmarkCase(
        name="fa3_prepare_varlen_sm90",
        ptx_rel="proofs/FA3/prepare_varlen_num_blocks_kernel/sm90_0ff0e8b95b/kernel.ptx",
        category="FlashAttention-3 (SM90)",
        entry="_ZN5flash32prepare_varlen_num_blocks_kernelILi1ELb0EEEviiiPKiS2_S2_S2_S2_S2_iiiiiN7cutlass10FastDivmodES4_PiS5_S5_S5_S5_bbbi",
    ),
    BenchmarkCase(
        name="fa3_bwd_preprocess_sm90",
        ptx_rel="proofs/FA3/FlashAttnBwdPreprocess/e518ceb6a5/kernel.ptx",
        category="FlashAttention-3 (SM90)",
        entry="_ZN7cutlass13device_kernelIN5flash22FlashAttnBwdPreprocessIN4cute5tupleIJNS3_1CILi64EEENS5_ILi128EEEEEENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0EEEEEvNT_6ParamsE",
    ),
    BenchmarkCase(
        name="fa3_bwd_sm90",
        ptx_rel="proofs/FA3/FlashAttnBwdSm90/e671f468a0/kernel.ptx",
        category="FlashAttention-3 (SM90)",
        entry="_ZN7cutlass13device_kernelIN5flash11enable_sm90INS1_16FlashAttnBwdSm90INS1_25CollectiveMainloopBwdSm90ILi2ELi2ELi2EN4cute5tupleIJNS5_1CILi1EEES8_S8_EEENS6_IJNS7_ILi64EEENS7_ILi128EEESB_EEENS_10bfloat16_tEfNS_4arch4Sm90ELb1ELb0ELb0ELb0ELb1ELb1ELb0ELb0ELi2ELi1ELi2ELi1ELb0EEENS1_24CollectiveEpilogueBwdGQAISC_fSF_Li256ELb0ELb1EEENS1_25SingleTileBwdLPTSchedulerILb0ELi128ELb1EEEEEEEEEvNT_6ParamsE",
    ),
    # --- FlashAttention-2 (4/6 official families) ---
    BenchmarkCase(
        name="fa2_bwd_convert_dq_sm100",
        ptx_rel="proofs/FA2/flash_bwd_convert_dq_kernel/sm100_92dafa3090/kernel.ptx",
        category="FlashAttention-2 (SM100)",
        entry="_ZN5flash27flash_bwd_convert_dq_kernelI23Flash_bwd_kernel_traitsILi128ELi64ELi128ELi8ELi2ELi4ELi2ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi8ES3_EEEEvNS_16Flash_bwd_paramsEi",
    ),
    BenchmarkCase(
        name="fa2_bwd_dot_do_o_sm90",
        ptx_rel="proofs/FA2/flash_bwd_dot_do_o_kernel/d091f5de45/kernel.ptx",
        category="FlashAttention-2 (SM90)",
        entry="_ZN5flash25flash_bwd_dot_do_o_kernelILb0E23Flash_bwd_kernel_traitsILi128ELi64ELi128ELi8ELi2ELi4ELi2ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi8ES3_EEEEvNS_16Flash_bwd_paramsE",
    ),
    BenchmarkCase(
        name="fa2_fwd_splitkv_combine_sm90",
        ptx_rel="proofs/FA2/flash_fwd_splitkv_combine_kernel/a08a5c0632/kernel.ptx",
        category="FlashAttention-2 (SM90)",
        entry="_ZN5flash32flash_fwd_splitkv_combine_kernelI23Flash_fwd_kernel_traitsILi128ELi64ELi128ELi4ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi4ES3_EELi4ELi5ELb1EEEvNS_16Flash_fwd_paramsE",
    ),
    BenchmarkCase(
        name="fa2_bwd_dq_dk_dv_sm90",
        ptx_rel="proofs/FA2/flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel/sm100_f1c1de48c8/kernel.ptx",
        category="FlashAttention-2 (SM100)",
        entry="_ZN5flash44flash_bwd_dq_dk_dv_loop_seqk_parallel_kernelI23Flash_bwd_kernel_traitsILi128ELi64ELi128ELi8ELi2ELi4ELi2ELb0ELb0EN7cutlass10bfloat16_tE19Flash_kernel_traitsILi128ELi64ELi128ELi8ES3_EELb0ELb0ELb0ELb0ELb1ELb1ELb0EEEvNS_16Flash_bwd_paramsE",
    ),
    # --- Synthetic Model Kernels ---
    BenchmarkCase(
        name="model_exchange",
        ptx_rel="examples/synthetic/exchange.ptx",
        category="Model (CTA Sync)",
    ),
    BenchmarkCase(
        name="model_shared_loop",
        ptx_rel="examples/synthetic/shared_loop.ptx",
        category="Model (Barrier Loop)",
    ),
    BenchmarkCase(
        name="fresh_real_axpy",
        ptx_rel="examples/external_specs/scalar_axpy.ptx",
        category="Model (FP32 FMA)",
    ),
]


@dataclass
class CaseOutcome:
    case: BenchmarkCase
    generated: bool
    files_passed: int
    files_total: int
    elapsed_s: float
    error: str = ""


def run_benchmark(out_root: Path, cases: list[BenchmarkCase] | None = None) -> list[CaseOutcome]:
    suite = cases or DEFAULT_SUITE
    out_root.mkdir(parents=True, exist_ok=True)
    outcomes: list[CaseOutcome] = []

    for case in suite:
        ptx_path = REPO_ROOT / case.ptx_rel
        if not ptx_path.is_file():
            outcomes.append(CaseOutcome(case, False, 0, 0, 0.0, f"missing {case.ptx_rel}"))
            continue
        case_out = out_root / case.name
        t0 = time.monotonic()
        cli_args = ["verify", str(ptx_path.resolve()), "--out", str(case_out.resolve())]
        if case.entry:
            cli_args += ["--entry", case.entry]
        res = run_engine_cli(cli_args)
        if res.returncode != 0:
            elapsed = time.monotonic() - t0
            outcomes.append(CaseOutcome(case, False, 0, 0, elapsed, res.stderr.strip()[:200]))
            continue
        all_ok, file_results = verify_proof_package(case_out)
        elapsed = time.monotonic() - t0
        passed = sum(1 for _, ok, _ in file_results if ok)
        err = ""
        if not all_ok:
            failed_names = [nm for nm, ok, _ in file_results if not ok]
            first_fail_log = next((lg for _, ok, lg in file_results if not ok), "")
            err = f"failed {', '.join(failed_names)}: {first_fail_log[:180]}"
        outcomes.append(CaseOutcome(case, True, passed, len(file_results), elapsed, err))
    return outcomes
