# TensorLean 重构建项目架构文档

本项目基于 TensorLean 论文（[arXiv:2612.05654](https://arxiv.org/pdf/2612.05654)）与官方已开源代码（[lean/](../lean)），提前复现并补全尚未开源的自动化验证引擎，同时通过 `pixi` 统一管理 Python、SMT（Z3）及任务流水线。

## 1. 总体分层：官方开源 ProofCore vs 重构引擎

官方仓库 `lean` 已完整开源了**语义与证书校验核心（`ProofCore`）**，而未开源的是**自动化分析、不变量推导与证书合成引擎**（在 `ProofCore.lean` 注释中明确列出的 `Check.*`、`HB`/`DLF`/`DRF`/`Alias`/`ErrorBound`、`GroupRun`、`Loop`、`AddrInverse`、`Rewrite.*` 等）。

本框架将 Lean 4 重构引擎放在 [engine/](../engine/) 中，通过 [engine/lakefile.toml](../engine/lakefile.toml) 直接复用 `lean` 的预编译 `.olean` 与 `packagesDir`，零冗余地衔接官方类型系统与校验器：

```mermaid
flowchart TD
    PTX["PTX 源码 (.ptx)"] --> FE["官方 Frontend\nparseEntry + translateE\n(lean/Frontend)"]
    SPEC["Tensor 规格\nSpec + spec_layout\n(lean/Spec)"] --> LIFT

    FE --> IR["TensorLean.IR\nContext / Events"]
    IR --> GR["TensorLean.Exec.GroupRun\nThread Group 分裂与结构化符号执行"]
    GR --> LOOP["TensorLean.Loop\nSemiring / Recurrence / Ranking"]
    GR --> OCC["TensorLean.Concurrency.Occ\nocc_arrive / occ_wait / occ_tma / occ_mma / occ_wg"]
    LOOP --> OCC
    OCC --> HB["TensorLean.Concurrency.HB\nHappens-Before 图 + 迭代匹配 + hb_fence"]

    HB --> DLF["TensorLean.Concurrency.DLF\nFed / NoCycle / Rank (Theorem 3)"]
    HB --> DRF["TensorLean.Concurrency.DRF + Alias\n地址不交 + Unordered Cell 豁免"]
    SMT["TensorLean.SMT\nEncoder / Solver (Z3)"] <--> DLF
    SMT <--> DRF
    SMT <--> LOOP

    HB --> PP["TensorLean.Exec.PushPull + RelyGuarantee\nLocal Memory View + Release/Acquire + Theorem 4"]
    DRF --> PP

    PP --> LIFT["TensorLean.Lift\nAddrInverse + Structural (WritesLand / OneWriter / Frame)"]
    LIFT --> RW["TensorLean.Rewrite\nEGraph + Fig.14 Rules + ProofTrace"]
    LIFT --> NUM["TensorLean.Numerics\nErrorBound (lo/hi/rtol/atol) + CertEmit (CheckTree)"]

    DLF --> EXP["TensorLean.Check\nPipeline + Exporter"]
    DRF --> EXP
    RW --> EXP
    NUM --> EXP

    EXP --> OUT["导出 Lean 4 证明包\nGoal / DataRaceFree / Termination / Functional / Tolerance"]
    OUT --> PC["官方 ProofCore 独立核验\nSyncModel / DrfModel / Summary / Numerics.Replay\n(零 sorryAx)"]
```

## 2. 目录与模块职责映射

### 2.1 依赖与任务管理（Pixi）

- [pixi.toml](../pixi.toml)：使用 `pixi` 管理 Python 3.11+、`z3-solver`、`pytest`、`ruff`，并提供统一任务入口：
  - `pixi run doctor`：检查 Lean 4.34.1、`lake`、Z3、官方 `ProofCore.olean` 与 `engine/` 状态
  - `pixi run engine-build`：编译 Lean 4 重构引擎（`TensorLean` 库与 `tensorlean` 可执行文件）
  - `pixi run engine-test`：编译并核验 Lean 4 内核级冒烟测试 [engine/Tests/Smoke.lean](../engine/Tests/Smoke.lean)
  - `pixi run inspect-ptx <kernel.ptx>`：调用官方 Frontend 解析 PTX 并输出重构管线的分析摘要
  - `pixi run verify <kernel.ptx> --out <dir>`：运行管线并导出 Lean 证明包框架
  - `pixi run test`：运行 `pytest` 集成测试

### 2.2 Lean 4 验证引擎（`engine/TensorLean/`）

| 论文核心内容 | 本项目模块 | 衔接的官方 `ProofCore` 模块 |
|---|---|---|
| PTX 解析与结构化 CFG 重建 | 复用 `Frontend.parseEntry` / `Kernel.translatedE` | `Frontend.Kernel`, `Frontend.Translate`, `PtxSem.Semantics.Structured.Syntax` |
| 节点 `op@⟨cta,tid,iters⟩` 与分析上下文 | [IR/Context.lean](../engine/TensorLean/IR/Context.lean), [IR/Events.lean](../engine/TensorLean/IR/Events.lean) | `PtxSem.Symbolic.SymTerm`, `PtxSem.Symbolic.SymRegs`, `PtxSem.Semantics.Launch` |
| Thread Group 分裂与符号执行 | [Exec/GroupRun.lean](../engine/TensorLean/Exec/GroupRun.lean) | `SymRegs.step`, `SymRegs.merge`, `PtxSem.Symbolic.byValue` |
| Push-Pull 异步内存模型与 Rely-Guarantee 组合（Theorem 4） | [Exec/PushPull.lean](../engine/TensorLean/Exec/PushPull.lean), [Exec/RelyGuarantee.lean](../engine/TensorLean/Exec/RelyGuarantee.lean) | `Reconstruct.DlfDrf.DrfModel` |
| 半环递推循环不变量（`(+,×)`, `(max,+)`, `(overwrite,_)`, online softmax 耦合递推）与 Ranking 函数 | [Loop/Semiring.lean](../engine/TensorLean/Loop/Semiring.lean), [Loop/Recurrence.lean](../engine/TensorLean/Loop/Recurrence.lean), [Loop/Ranking.lean](../engine/TensorLean/Loop/Ranking.lean) | `PtxSem.Symbolic.SymTerm` (`Fn3.reduce`, `Fn2.carried`) |
| Happens-Before 图构建、`occ` 计数与 `hb_fence`（Theorem 1 & 2） | [Concurrency/Occ.lean](../engine/TensorLean/Concurrency/Occ.lean), [Concurrency/HB.lean](../engine/TensorLean/Concurrency/HB.lean) | `Reconstruct.DlfDrf.SyncModel`, `Reconstruct.DlfDrf.DrfModel` |
| Termination / DLF（`Fed`, `NoCycle`, Rank — Theorem 3） | [Concurrency/DLF.lean](../engine/TensorLean/Concurrency/DLF.lean) | `Reconstruct.DlfDrf.SyncModel.Terminates` |
| DRF、地址不交分析与 Unordered Cell 豁免 | [Concurrency/Alias.lean](../engine/TensorLean/Concurrency/Alias.lean), [Concurrency/DRF.lean](../engine/TensorLean/Concurrency/DRF.lean) | `Reconstruct.DlfDrf.DrfModel`, `Reconstruct.DlfDrf.CertCore` |
| Event 到 Tensor Space 提升与结构化证明义务 | [Lift/AddrInverse.lean](../engine/TensorLean/Lift/AddrInverse.lean), [Lift/Structural.lean](../engine/TensorLean/Lift/Structural.lean) | `Spec.Lowering.MemSpec`, `Reconstruct.Summary`, `Reconstruct.StructuralCert` |
| E-Graph 等价饱和与 Figure 14 规则（`R₁–R₉`） | [Rewrite/EGraph.lean](../engine/TensorLean/Rewrite/EGraph.lean), [Rewrite/Rules.lean](../engine/TensorLean/Rewrite/Rules.lean), [Rewrite/ProofTrace.lean](../engine/TensorLean/Rewrite/ProofTrace.lean) | `PtxSem.Symbolic.Simplify.Engine`, `Reconstruct.TermEquiv` |
| 舍入误差传播（`lo, hi, rtol, atol`）与 `CheckTree` 证书合成 | [Numerics/ErrorBound.lean](../engine/TensorLean/Numerics/ErrorBound.lean), [Numerics/CertEmit.lean](../engine/TensorLean/Numerics/CertEmit.lean) | `Reconstruct.Numerics.Core`, `Reconstruct.Numerics.Dyadic`, `Reconstruct.Numerics.Replay` |
| 自动 Lean 证书生成器（零 `sorryAx` / 零 `native_decide`） | [Cert/TermEmit.lean](../engine/TensorLean/Cert/TermEmit.lean), [Cert/DrfEmit.lean](../engine/TensorLean/Cert/DrfEmit.lean), [Cert/DlfEmit.lean](../engine/TensorLean/Cert/DlfEmit.lean), [Cert/FootprintEmit.lean](../engine/TensorLean/Cert/FootprintEmit.lean), [Cert/NumericsEmit.lean](../engine/TensorLean/Cert/NumericsEmit.lean), [Cert/FunctionalEmit.lean](../engine/TensorLean/Cert/FunctionalEmit.lean), [Cert/SpecBindEmit.lean](../engine/TensorLean/Cert/SpecBindEmit.lean) | `Reconstruct.DlfDrf.CertCore`, `Reconstruct.FootprintCert`, `Reconstruct.StmtElab`, `Reconstruct.Numerics.Replay`, `Reconstruct.StructuralCert` |
| 官方 `specs/` & `Lowered.*` 自动发现与 `MemSpec` 绑定 | [Spec/Discovery.lean](../engine/TensorLean/Spec/Discovery.lean), [Spec/ConcreteHelpers.lean](../engine/TensorLean/Spec/ConcreteHelpers.lean) | `specs/`, `proofs/Lowered/`, `Spec.Lowering.MemSpec` |
| 二分查找循环自动检测与计数规格证明 | [Loop/BinarySearch.lean](../engine/TensorLean/Loop/BinarySearch.lean) | `Mathlib.Data.Finset.Card` |
| SMT-LIB2 编码与 Z3/cvc5 调用 | [SMT/Encoder.lean](../engine/TensorLean/SMT/Encoder.lean), [SMT/Solver.lean](../engine/TensorLean/SMT/Solver.lean) | — |
| 自动反例与 Bug 证伪（Issue #490 / #518 / #3184） | [Check/BugDetect.lean](../engine/TensorLean/Check/BugDetect.lean), [Cert/DisproofEmit.lean](../engine/TensorLean/Cert/DisproofEmit.lean) | `PtxSem.Symbolic.SymTerm.eval`, `Reconstruct.StructuralCert` |
| 端到端流水线与证明包导出 | [Check/Pipeline.lean](../engine/TensorLean/Check/Pipeline.lean), [Check/Exporter.lean](../engine/TensorLean/Check/Exporter.lean), [Main.lean](../engine/Main.lean) | `ProofCore` |

### 2.3 Python 驱动与测试层（`python/tensorlean/` & `tests/`）

- [python/tensorlean/toolchain.py](../python/tensorlean/toolchain.py)：自动定位 Lean 4.34.1、Z3 以及官方 `lean/`、`specs/`、`proofs/` 构建产物
- [python/tensorlean/smt.py](../python/tensorlean/smt.py)：Z3 CLI / `z3-solver` Python 后端封装
- [python/tensorlean/verifier.py](../python/tensorlean/verifier.py)：调用 `lake build` / `lake env lean -DwarningAsError=true` 以及 `#print axioms` 无 `sorryAx` / 无 `Lean.ofReduceBool` 审计
- [python/tensorlean/benchmark.py](../python/tensorlean/benchmark.py)：多算子全自动验证基准测试集（DeepGEMM SM90/SM100、FA4、FA2、模型 PTX）
- [python/tensorlean/cli.py](../python/tensorlean/cli.py)：CLI 入口（`doctor`、`build-engine`、`test-engine`、`inspect`、`verify --check`、`benchmark`）
- [tests/test_framework.py](../tests/test_framework.py)：框架与端到端冒烟测试

## 3. 已完成进度与后续补全路线图

当前已打通**官方 Frontend → 官方 `specs/` & `Lowered.*` 自动发现与绑定（全部 49 个 `Lowered` 文件 / 159 个入口）→ GroupRun → Loop（含二分查找与耦合半环递推）→ Occ/HB（含循环 `occ` 与迭代匹配 `k'=f(k)`）→ DLF/DRF（含 512 线程 `sideTable` + `disjoint_of_sideTables`）→ Push-Pull（含循环 ownership-only 边分类）→ Rewrite（E-Graph + Fig.14 `R₁–R₉`）→ Numerics（含 `cvt`/BF16/FP8/`mmaSum`/`rcp` + `CheckTree`）→ 7 文件全自动 Lean 证明包导出与零 `sorryAx` / 零 `native_decide` 内核核验（含 `FA4/CuBlocksToBatchKernel` 与 `DeepGEMM/transpose_fp32` 的端到端 `Concrete.sgrid_frame_and_footprint` 及 `Functional.spec_f_math_sound`）**。

接下来可按以下方向继续向完整论文规模推进：

1. **阶段 A（自动绑定官方 `specs/` 的 `MemSpec` 与 `Lowered`）**：直接读取 `specs/` 的张量布局，自动合成 `Structural/Summary.lean`、`ElementsWritten`、`OneWriter` 及 `Concrete.sgrid_frame_and_footprint` 的端到端连接（含自动反例 `BugDisproof` 合成，如 DeepGEMM Issue #490/#518）。
2. **阶段 B（在线 SMT 闭环 + E-Graph Proof Replay）**：在 `Pipeline` 中自动调用 Z3/cvc5 求解一般非线性地址不交与循环不变量，并将 E-Graph `MergeReason` 翻译为 `Reconstruct.Replay` / `TermEquiv` 的 Lean 证明项。
3. **阶段 C（TMA / WGMMA / tcgen05 异步流水线证书）**：补全 `tmaLoad`/`wgmma`/`tcgen05` 的循环体双缓冲 Push-Pull 替换与 `Reconstruct.Numerics.Gemm` 累加误差界，覆盖 DeepGEMM SM100 BF16/FP8 GEMM 与 FA3/FA4 主循环算子。
