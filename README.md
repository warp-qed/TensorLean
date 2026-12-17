<p align="center">
  <img alt="TensorLean: Formal Verification of Production GPU Kernels" src="assets/tensorlean-banner.png#gh-light-mode-only" width="71%">
  <img alt="TensorLean: Formal Verification of Production GPU Kernels" src="assets/tensorlean-banner-dark.png#gh-dark-mode-only" width="71%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.05654"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="https://tensorlean.ai"><b>Blog</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/TensorLean/TensorLean.proof"><b>Proofs</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/gxyang/TensorLean"><b>Hugging Face</b></a>
</p>

---

TensorLean is the first framework for formally verifying production GPU kernels. Developers write a kernel's tensor-level specification, and TensorLean proves that the kernel's PTX code is data-race free, terminates, and is functionally correct against the specification within floating-point tolerance, on every input that satisfies the specification's preconditions and in every execution.

## Release

This repository is a fork of [TensorLean/TensorLean](https://github.com/TensorLean/TensorLean) that preserves the upstream Lean 4 PTX semantics, kernel specifications, and exported proofs, and adds an open-source automated verification & proof-synthesis engine on top:

- [`lean/`](lean) — *(Upstream)* PTX operational semantics and proof-checking core (`ProofCore`).
- [`specs/`](specs) — *(Upstream)* Tensor-level kernel specifications (`DeepGEMM`, `FA2`, `FA3`, `FA4`).
- [`proofs/`](https://github.com/TensorLean/TensorLean.proof) — *(Upstream submodule)* Compiled PTX kernels, `Lowered.*` specs, and exported Lean 4 proofs.
- [`engine/`](engine) — *(Fork addition)* Lean 4 automated analysis, bug detection, and zero-`sorryAx` Lean 4 certificate synthesis engine (`DRF`, `DLF`, `Concrete` footprint + generic `SGridStep*` frame synthesizer, `Functional`, `Tolerance`, `SpecBinding`, `BugDisproof`).
- [`python/tensorlean/`](python/tensorlean) — *(Fork addition)* CLI driver, `-DwarningAsError=true` and Lean declaration dependency audit (including dynamic compilation of arbitrary external `--spec-file` specs), and multi-kernel benchmark suite.
- [`examples/external_specs/`](examples/external_specs) — *(Fork addition)* Self-contained external PTX + Lean 4 `Spec.lean` examples (`vec_add`, `scale_bias`, `scalar_axpy`).

### Quick Start (Automated Engine)

```bash
# 1. Build the Lean 4 automated engine
lake -d engine build TensorLean Tests.Smoke tensorlean

# 2. Verify an official kernel against its lowered spec (with Lean kernel + axiom audit)
PYTHONPATH=python python3 -m tensorlean verify \
  proofs/DeepGEMM/transpose_fp32/sm100_ef090e4942/kernel.ptx \
  --out output/transpose_fp32 --check

# 3. Check the external vector-add example
PYTHONPATH=python python3 -m tensorlean verify \
  examples/external_specs/vec_add.ptx \
  --spec-file examples/external_specs/vec_add_spec.lean \
  --out output/vec_add --check
```

### What the automated engine checks

`--check` compiles the generated certificates. For each local theorem and axiom
the Lean audit checks transitive dependencies against `propext`,
`Classical.choice` and `Quot.sound`. It also inspects declarations without
`#print axioms`. Only run trusted Lean sources, since elaboration executes code.

Use `--require-post` when an automation job needs a supported functional
postcondition. It implies `--check` and checks the elaborated conclusion of
`Functional.functional_holds`. It accepts the batch-index and transpose
`TotalCorrectOfMemSpec` contracts and the generated direct `MemSpec.post`
theorems over finished structured grid executions. Inspect the hypotheses of
each theorem. This option applies to generated packages. The tier printed by
the CLI summarizes the generated files.

```bash
# A finished execution exists and all finished executions satisfy the postcondition.
PYTHONPATH=python python3 -m tensorlean verify \
  proofs/FA4/CuSeqlensToBlocksKernel/sm90_74e49652dd/kernel.ptx \
  --out output/fa4_batch_index_sm90 --require-post

# The SM90 forward package has local certificates. --require-post fails here.
PYTHONPATH=python python3 -m tensorlean verify \
  proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/kernel.ptx \
  --out output/fa4_forward_sm90 --require-online-row
```

- **REACHABILITY + POST** covers both batch-index instances (`sm90_74e49652dd`, `sm100_c7f79fcb39`) and the three external FP32 examples. It leaves termination of every fair execution open.
- **Rewrite and numerics** report joined symbolic expressions and numeric sites separately. The two analyses can count different writes. The SM100 DeepGEMM transpose example currently uses the general rewrite path.
- **ASYNC TENSOR-CORE** reports local properties. A GEMM replay describes a synthesized reduction under its own input ranges. The certificate records whether its tolerance was parsed or derived. In particular, this does not bound the final attention output or LSE.

### SM90 forward proof generation

Use `--require-online-row` with `verify` or `check-proof` to require a generated exact-real row proof. It implies `--check` and inspects the Lean theorem type for an unconditional `Solved Concrete.body inferredLoops`. Use `--require-post` separately for the grid postcondition.

The forward command above generates three checks in `Goal.lean`. A standalone PTX entry with no matching specification can still generate the first two. The generator uses reusable Lean rules and the parsed PTX. It does not import the official per-kernel proof files.

| Generated theorem | What Lean checks |
| --- | --- |
| `loop_extraction` | [OnlineExtract.lean](engine/TensorLean/Loop/OnlineExtract.lean) recomputes the witness on `Concrete.body`. It checks each initial QK column against the mask bit and predicate polarity, then tracks the guarded loop, the delayed BF16 P×V fragments and the final accumulation. |
| `online_projection_correct` | [OnlineRow.lean](engine/TensorLean/Loop/OnlineRow.lean) instantiates an induction proof for every inferred row. The first and later denominator sums may visit the columns in different orders. Each order must be a permutation, and the packed P×V order must match the fragment layout. |
| `sm90_output_dataflow` | [AttentionOutput.lean](engine/TensorLean/Check/AttentionOutput.lean) checks the two LSE writes and the normalized BF16 fragments against the inferred rows. It uses the lowered offsets for `mLSE`, `mO` and `softmax_scale_log2`. |

On `sm90_19ccf74341` the witness records eight initial QK sites, eight loop QK sites, eight loop P×V sites and eight drain P×V sites. The two rows each use 32 accumulator registers. See [the mutation tests](tests/test_framework.py) for a renamed entry and independent changes to the first and later summation orders.

The induction uses exact real arithmetic. Its inputs are a masked score row, one column of V, finite shifts and a tile count covering the row. The invariant tracks the denominator and the sum of the scaled accumulator and pending contribution. After the last contribution, the projected outputs equal log-sum-exp and softmax-weighted V, including the fully masked case. The connection from grid execution to these inputs, the mask shift and tile bounds, shared-memory to TMA value transfer and floating-point error remain open. A different instruction schedule may require additional extraction rules.

### Upstream Build Commands

```bash
git clone --recurse-submodules https://github.com/TensorLean/TensorLean.git
cd TensorLean
lake -d lean exe cache get
python3 proofs/tools/verify.py --build
```

## Correctness Bugs Found by TensorLean

With TensorLean, we evaluated 2,078 open-source kernel instances across all 143 kernels of FlashAttention-2, -3, and -4, DeepSeek DeepGEMM, and LinkedIn Liger Kernel, proving 1,180 of them correct and finding 66 correctness bugs (in 888 instances), plus 6 additional bugs in Triton, TileLang, and TileOPs. Here, we share all 72 correctness bugs of various types found by TensorLean across these production kernel libraries and compilers. All have been reported to developers.

| Library | Issue / PR | Bug Type | Bug Description |
|---|---|---|---|
| [FlashAttention‑4](https://github.com/Dao-AILab/flash-attention) | [#3165](https://github.com/Dao-AILab/flash-attention/issues/3165) | Memory access error | `flash_attn_varlen_func` with a paged KV cache whose page table has no column crashes with an illegal memory access (SM90) |
|  | [#3166](https://github.com/Dao-AILab/flash-attention/issues/3166) | Numerical bug, Memory access error, Undefined behavior | Paged KV cache with `page_table.shape[1] * page_size >= 2**31` crashes with an illegal memory access (SM90): the forward kernel's key count overflows 32 bits |
|  | [#3195](https://github.com/Dao-AILab/flash-attention/issues/3195) / [#3196](https://github.com/Dao-AILab/flash-attention/pull/3196) | Data race | `compute_block_sparsity`: data race on `reduction_buffer` can drop blocks with unmasked keys |
|  | [#3197](https://github.com/Dao-AILab/flash-attention/issues/3197) | Undefined behavior | SM100 backward and MLA forward initialize mbarriers from every lane of a warp (`mbarrier_init` without `elect_one`) |
|  | [#3208](https://github.com/Dao-AILab/flash-attention/pull/3208) | Data race | Latent data race in the sparse MLA backward's `dKGemmKernel` (SM100): missing `tcgen05.wait::ld` before the accumulator is released to the MMA warp |
|  | [#3258](https://github.com/Dao-AILab/flash-attention/pull/3258) | Incorrect algorithm implementation | Dangling `mbarrier.arrive.expect_tx` on `pipeline_q` full barrier at load-warp exit in `FlashAttentionForwardSm100` |
|  | [#3260](https://github.com/Dao-AILab/flash-attention/issues/3260) | Memory access error | `dQdQvGemmKernelH64` (SM100): missing `fence.proxy.async.shared::cta` between `cp.async` loads of `sK`/`sV` and `tcgen05.mma` |
|  | [#3261](https://github.com/Dao-AILab/flash-attention/issues/3261) | Data race | Latent TMEM data race in `FlashAttentionForwardSm100`: epilogue releases TMEM `O` to the MMA warp without `tcgen05.wait::ld` |
|  | [#3262](https://github.com/Dao-AILab/flash-attention/issues/3262) | Data race | Latent TMEM data race in `FlashAttentionMLAForward1CtaSm100`: `correction_rescale` releases `O` after `tcgen05.st` without `tcgen05.wait::st` |
|  | [#3264](https://github.com/Dao-AILab/flash-attention/issues/3264) | Non-termination, Undefined behavior | Nested `barrier.cluster.arrive`/`wait` in 2-CTA `FlashAttentionMLAForwardSm100` and `FlashAttentionSparseMLABackwardSm100` |
| [FlashAttention‑3](https://github.com/Dao-AILab/flash-attention) | [#3014](https://github.com/Dao-AILab/flash-attention/issues/3014) / [#3015](https://github.com/Dao-AILab/flash-attention/pull/3015) | Memory access error | Silent data corruption of KV cache in `flash_attn_with_kvcache` with non-interleaved rotary (head dim not 64/96/128/192/256) |
|  | [#3104](https://github.com/Dao-AILab/flash-attention/issues/3104) / [#3105](https://github.com/Dao-AILab/flash-attention/pull/3105) | Uninitialized memory, Memory access error, Data race | Cross-CTA data race and incorrect output and `softmax_lse` in split-KV `flash_attn_varlen_func` with `seqused_q` but no `cu_seqlens_q` |
|  | [#3136](https://github.com/Dao-AILab/flash-attention/issues/3136) / [#3137](https://github.com/Dao-AILab/flash-attention/pull/3137) | Uninitialized memory | `flash_attn_with_kvcache` does not append the new keys that no query attends to |
|  | [#3138](https://github.com/Dao-AILab/flash-attention/issues/3138) | Memory access error | `flash_attn_combine` crashes with "misaligned address" on `out_partial` / `out` views that pass its checks |
|  | [#3142](https://github.com/Dao-AILab/flash-attention/issues/3142) | Memory access error | `flash_attn_with_kvcache` with an empty page table silently out-of-bound reads, and returns a wrong result |
|  | [#3151](https://github.com/Dao-AILab/flash-attention/issues/3151) / [#3152](https://github.com/Dao-AILab/flash-attention/pull/3152) | Memory access error, Undefined behavior | Backward: `int` overflow in the fp32 accumulators' strides, sizes and block offsets (illegal memory access at batch 2 × 32 heads × 512K tokens) |
|  | [#3184](https://github.com/Dao-AILab/flash-attention/issues/3184) | Undefined behavior | `prepare_varlen_num_blocks_kernel` divides by zero when no batch has a key |
|  | [#3192](https://github.com/Dao-AILab/flash-attention/issues/3192) | Undefined behavior | Combine: `int` overflow in `ceil_div(seqlen * num_heads, kBlockM)` leaves `out` and `softmax_lse` unwritten, with no error |
|  | [#3193](https://github.com/Dao-AILab/flash-attention/issues/3193) | Non-termination | Latent deadlock in the Hopper forward kernel: missing `__syncwarp()` after the producer warp's `barrier_O.wait` |
|  | [#3194](https://github.com/Dao-AILab/flash-attention/issues/3194) | Uninitialized memory, Undefined behavior | `flash_attn_combine` silently returns without writing `out` or `softmax_lse` when its kernel fails to launch (e.g. batch size > 65535) |
|  | [#3236](https://github.com/Dao-AILab/flash-attention/issues/3236) / [#3237](https://github.com/Dao-AILab/flash-attention/pull/3237) | Incorrect algorithm implementation, Uninitialized memory | Backward ignores `seqused_q` and `seqused_k` when `cu_seqlens_q` and `cu_seqlens_k` are not given: wrong `dQ`, NaN `dK` and `dV` |
|  | [#3243](https://github.com/Dao-AILab/flash-attention/issues/3243) | Uninitialized memory | Standalone `flash_attn_combine` returns immediately without writing `out` or `softmax_lse` when `num_splits == 1` |
|  | [#3269](https://github.com/Dao-AILab/flash-attention/issues/3269) | Numerical bug, Memory access error, Undefined behavior | Paged KV cache signed 32-bit `int` overflow in `seqlen_k` and `ceil_div(seqlen_k, kBlockN)` near 2^31 tokens |
|  | [#3270](https://github.com/Dao-AILab/flash-attention/pull/3270) | Memory access error, Undefined behavior | 32-bit `int` overflow in `stride_LSE`, `stride_LSE_log2`, and `stride_dPsum` batch strides (`h * seqlen_q >= 2^31`) causes out-of-bounds reads and writes |
| [FlashAttention‑2](https://github.com/Dao-AILab/flash-attention) | [#3001](https://github.com/Dao-AILab/flash-attention/pull/3001) | Incorrect algorithm implementation, Numerical bug | Incorrect `softmax_lse` of causal ALiBi attention in `flash_fwd_kernel` and `flash_fwd_splitkv_kernel` |
|  | [#3004](https://github.com/Dao-AILab/flash-attention/pull/3004) | Uninitialized memory, Memory access error | Memory corruption and incorrect `softmax_lse` when `flash_fwd_splitkv_kernel` early returns |
|  | [#3039](https://github.com/Dao-AILab/flash-attention/issues/3039) / [#3040](https://github.com/Dao-AILab/flash-attention/pull/3040) | Memory access error | Incorrect `softmax_lse` from `flash_attn_varlen_func` in GQA decoding with paged KV |
|  | [#3075](https://github.com/Dao-AILab/flash-attention/issues/3075) | Memory access error | `flash_attn_with_kvcache`: wrong output with `cache_leftpad` and no `cache_seqlens` (even-MN kernels attend past each sequence's end) |
|  | [#3096](https://github.com/Dao-AILab/flash-attention/issues/3096) | Numerical bug, Memory access error | 32-bit offsets overflow: the LSE, the split-KV accumulators, the split-KV key/value step, the combine kernel's rows |
|  | [#3097](https://github.com/Dao-AILab/flash-attention/issues/3097) | Memory access error | `flash_attn_with_kvcache`: the length of `cache_batch_idx` is not checked |
|  | [#3162](https://github.com/Dao-AILab/flash-attention/issues/3162) | Numerical bug, Memory access error | 32-bit offsets of `softmax_d` and `softmax_lse` overflow in the backward kernels and the forward kernel |
|  | [#3190](https://github.com/Dao-AILab/flash-attention/issues/3190) | Memory access error | The split-KV combine kernel stores `softmax_lse` past its end when `b * h * seqlen_q` is not a multiple of its block size |
|  | [#3191](https://github.com/Dao-AILab/flash-attention/issues/3191) | Numerical bug | `out` is NaN and `softmax_lse` is `inf` in rows with a masked key when `softmax_scale` is not positive or is below ~8.15e-39 |
|  | [#3238](https://github.com/Dao-AILab/flash-attention/issues/3238) | Memory access error, Undefined behavior | 32-bit `int` row-stride backward steps and `dQaccum` / `dKVaccum` strides overflow in `flash_bwd_kernel.h` and `flash_bwd_preprocess_kernel.h` |
|  | [#3239](https://github.com/Dao-AILab/flash-attention/issues/3239) | Uninitialized memory | `flash_attn_with_kvcache` silently fails to append new K/V rows outside the query attention window |
|  | [#3245](https://github.com/Dao-AILab/flash-attention/issues/3245) | Uninitialized memory, Memory access error, Undefined behavior | 32-bit `int` row offsets, copy/write bounds, LSE strides, and launch grid overflow in `flash_fwd_splitkv_combine_kernel` |
|  | [#3246](https://github.com/Dao-AILab/flash-attention/issues/3246) | Memory access error | `flash_attn_varlen_func` reads `block_table` out of bounds and falls back to unpaged mode on a 0-column `block_table` |
|  | [#3257](https://github.com/Dao-AILab/flash-attention/issues/3257) | Incorrect algorithm implementation, Memory access error | `flash_attn_with_kvcache` checks `seqlen_q <= seqlen_k` instead of `seqlen_knew <= seqlen_k`, rejecting valid GQA decode and missing oversized `k_new` |
|  | [#3259](https://github.com/Dao-AILab/flash-attention/issues/3259) | Memory access error | Unpaged `flash_attn_with_kvcache` accesses out of bounds when `cache_seqlens` exceeds the KV-cache length |
|  | [#3266](https://github.com/Dao-AILab/flash-attention/issues/3266) | Numerical bug, Memory access error, Undefined behavior | Paged KV cache signed 32-bit `int` overflow in `seqlen_k` and `ceil_div` |
|  | [#3267](https://github.com/Dao-AILab/flash-attention/issues/3267) | Incorrect algorithm implementation | Forward attention launches an invalid `grid.x == 0` kernel instead of returning an empty tensor when `seqlen_q == 0` |
|  | [#3278](https://github.com/Dao-AILab/flash-attention/issues/3278) | Incorrect algorithm implementation, Uninitialized memory | Backward attention fails to handle `seqlen_k == 0` when `seqlen_q > 0` |
|  | [#3279](https://github.com/Dao-AILab/flash-attention/issues/3279) | Memory access error, Undefined behavior | `head_dim == 0` bypasses host checks and crashes the backward kernel with an illegal memory access |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | [#476](https://github.com/deepseek-ai/DeepGEMM/issues/476) / [#477](https://github.com/deepseek-ai/DeepGEMM/pull/477) | Incorrect algorithm implementation | SM90 `fp8_einsum("bhr,hdr->bhd", a, b, d, c)` silently drops `c` and returns `a @ b.T` |
|  | [#490](https://github.com/deepseek-ai/DeepGEMM/issues/490) | Numerical bug, Memory access error | 32-bit scale indices wrap in `pack_fp32_into_ue8m0` (reads) and `transpose_fp32` (writes) |
|  | [#514](https://github.com/deepseek-ai/DeepGEMM/issues/514) / [#515](https://github.com/deepseek-ai/DeepGEMM/pull/515) | Memory access error, Data race | SM90 masked grouped GEMMs write a group's partial last M block into the next group's rows, racing with that group's stores (wrong `d` when `M` is not a multiple of `BLOCK_M`) |
|  | [#518](https://github.com/deepseek-ai/DeepGEMM/issues/518) | Memory access error | `smxx_layout` kernels (`transpose_fp32`, `transpose_and_pack_fp32_into_ue8m0`, `pack_fp32_into_ue8m0`) crash with `CUDA_ERROR_MISALIGNED_ADDRESS` on valid contiguous scale-factor slices whose `data_ptr()` is not 16-byte aligned |
|  | [#524](https://github.com/deepseek-ai/DeepGEMM/issues/524) | Memory access error | SM90 `fp8_fp4_mqa_logits` reads up to 12 bytes past `kv_sf` when `seq_len_kv % 4 != 0` |
|  | [#528](https://github.com/deepseek-ai/DeepGEMM/issues/528) | Data race | Latent data race in SM100 MQA logits: zero-split tasks issue `tcgen05.cp` without `tcgen05.commit` |
|  | [#530](https://github.com/deepseek-ai/DeepGEMM/issues/530) | Memory access error | SM90 `fp8_fp4_paged_mqa_logits` and metadata kernels read out of bounds when all `context_lens == 0` |
|  | [#532](https://github.com/deepseek-ai/DeepGEMM/pull/532) | Numerical bug, Memory access error, Data race | 32-bit unsigned index overflow on `sqr_sum` in SM90/SM100 `tf32_hc_prenorm_gemm` when `num_splits * m > 2^32` |
| [Triton](https://github.com/triton-lang/triton) | [#12226](https://github.com/triton-lang/triton/pull/12226) | Numerical bug | FP16 underflow and overflow of E8M0 scales in `_upcast_from_mxfp` |
| [TileLang](https://github.com/tile-ai/tilelang) | [#2699](https://github.com/tile-ai/tilelang/issues/2699) / [#2700](https://github.com/tile-ai/tilelang/pull/2700) | Data race, Miscompilation | `ThreadSync` missed `st.bulk`, causing a data race and wrong result in `chunk_intra_token_parallel` kernel on Blackwell (`sm_120`) |
|  | [#2703](https://github.com/tile-ai/tilelang/issues/2703) | Data race, Miscompilation | `ThreadSync` missed `st.bulk`, causing a data race and wrong result in `deepseek_nsa_mean_pooling_fwd` kernel from `TileOPs` on Blackwell (`sm_120`) |
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) | [#1525](https://github.com/linkedin/Liger-Kernel/pull/1525) | Incorrect algorithm implementation, Numerical bug | RuntimeError on rows wider than 65536 and NaN in `_softmax_multi_block_forward_kernel` |
|  | [#1570](https://github.com/linkedin/Liger-Kernel/issues/1570) | Numerical bug, Memory access error | Experimental embedding kernels overflow int32 row offsets (illegal memory access past 2^31 output elements) |
|  | [#1573](https://github.com/linkedin/Liger-Kernel/issues/1573) | Numerical bug, Memory access error, Non-termination | Row loops `for i in range(0, n_cols, BLOCK_SIZE)` wrap their int32 counter when `n_cols` is just below 2^31 (non-terminating loop and illegal memory access) |
|  | [#1658](https://github.com/linkedin/Liger-Kernel/issues/1658) | Numerical bug, Uninitialized memory, Memory access error | `_l2_swizzle` in `mlp.py` counts tiles in int32 (wrong tile mapping when `S` or `hidden_dim` is within a block of 2^31) |
|  | [#1659](https://github.com/linkedin/Liger-Kernel/issues/1659) | Numerical bug, Memory access error | Multi-token attention mask kernels overflow int32 batch offsets (`batch_id * stride_b`) past 2^31 |
|  | [#1660](https://github.com/linkedin/Liger-Kernel/issues/1660) | Numerical bug | Cross entropy, fused CE+TVD and GRPO's log-softmax return NaN when a row's first block of logits is all `-inf` |
|  | [#1661](https://github.com/linkedin/Liger-Kernel/issues/1661) | Numerical bug | Vocab-parallel CE treats every target of the rank whose shard crosses 2^31 as off-rank (`vocab_start + n_cols` wraps in int32) |
|  | [#1692](https://github.com/linkedin/Liger-Kernel/issues/1692) | Numerical bug, Memory access error | GroupNorm kernels overflow int32 sample offsets (`batch_idx * X_row_stride`) past 2^31 elements |
|  | [#1693](https://github.com/linkedin/Liger-Kernel/issues/1693) | Numerical bug, Memory access error | Qwen2-VL M-RoPE kernel overflows int32 cos/sin section offset (`bs * sl * hd`) at 2^31 elements |
|  | [#1727](https://github.com/linkedin/Liger-Kernel/issues/1727) | Numerical bug, Memory access error | Experimental `mm_int8int2` matmul kernel overflows int32 row offsets past 2^31 elements |
|  | [#1728](https://github.com/linkedin/Liger-Kernel/issues/1728) | Memory access error | Fused neighborhood attention and mask kernels overflow int32 batch, head, and row offsets past 2^31 |
|  | [#1729](https://github.com/linkedin/Liger-Kernel/issues/1729) | Memory access error | mHC Sinkhorn forward and backward kernels overflow int32 `pid * stride_hn` offsets past 2^31 |
|  | [#1730](https://github.com/linkedin/Liger-Kernel/issues/1730) | Numerical bug, Memory access error | `_triton_rope` overflows int32 batch offset (`sl * cos_row_stride`) when `cos_bs > 1` |
|  | [#1731](https://github.com/linkedin/Liger-Kernel/issues/1731) | Numerical bug, Memory access error, Non-termination | Fused MoE kernels overflow int32 token/expert strides and loop bounds in `fused_moe_kernels.py` |
|  | [#1733](https://github.com/linkedin/Liger-Kernel/issues/1733) | Numerical bug, Memory access error | `_attn_res_fwd_kernel` and `_attn_res_bwd_kernel` overflow int32 block offsets (`i * n_tokens`) past 2^31 |
| [TileOPs](https://github.com/tile-ai/TileOPs) | [#1584](https://github.com/tile-ai/TileOPs/issues/1584) | Data race | `MHCPostKernel`: shared-memory write-write race due to wrong stride in `x_out_shared` indexing |
|  | [#1727](https://github.com/tile-ai/TileOPs/issues/1727) / [#1728](https://github.com/tile-ai/TileOPs/pull/1728) | Data race | `BatchNormFwdTrainKernel`: intra-block global memory read-write race caused by missing barrier |
|  | [#1729](https://github.com/tile-ai/TileOPs/issues/1729) / [#1730](https://github.com/tile-ai/TileOPs/pull/1730) | Data race | `EngramGateConvBwdKernel`: inter-block global memory read-write race |

## Citation

```bibtex
@misc{qiang2026tensorleanformalverificationproduction,
  title={TensorLean: Formal Verification of Production GPU Kernels},
  author={Wei Qiang and Ganxiang Yang and Yi Rong and Ronghui Gu},
  year={2026},
  eprint={2612.05654},
  archivePrefix={arXiv},
  primaryClass={cs.PL},
  url={https://arxiv.org/abs/2612.05654},
}
```

## Contact

contact@tensorlean.ai
