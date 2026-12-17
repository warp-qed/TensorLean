# FA4 证书缺口与项目结构

本报告核对当前重建引擎为 `FlashAttentionForwardSm90/sm90_19ccf74341` 生成的证书。目标是独立生成并复现官方结论。其余 FA4 实例需要分别核对，本文的结果只用于该前向实例。当前工作区用本地二进制重新导出 8 个文件。原版和规格改名版的生成目标此前通过 Lean 检查。这里的现场重跑检查了导出及符号分析结果。

## 1. 哪一层承担什么工作

| 位置 | 职责 | 数据交给谁 |
| --- | --- | --- |
| `lean/Frontend`、`lean/PtxSem` | PTX 解析及结构化，指令、线程、warp、内存和网格执行语义，提供 `Stmt`、`SymTerm`、`SymRegs` 等公共表示 | 符号分析和 Lean 复核共享 |
| `specs/`、`proofs/Lowered/` | 定义数学算子、布局、容差，并把规格与 PTX 参数和内存视图绑定 | 分析时恢复索引，复核时提供正式结论 |
| `engine/TensorLean/Exec`、`Loop` | 分线程执行、发现循环、闭合递推、构造读写表达式 | `Concurrency`、`Lift`、`Rewrite`、`Numerics` 和生成器 |
| `engine/TensorLean/Concurrency`、`Lift` | 分析 happens-before、DRF/DLF、张量视图、TMA 布局和地址归属 | 结构、并发和值来源的证据 |
| `engine/TensorLean/Rewrite`、`Numerics`、`Cert` | 构造重写计划、误差界和证书输入，渲染 Lean 模块 | `Reconstruct` |
| `lean/Reconstruct` | 用规则、检查器和健全性引理回放提供给它的证据 | Lean 内核 |
| `proofs/FA4`、`python/tensorlean/verifier.py` | 前者是官方逐实例对照，后者负责导出包的构建、审计和证明级别报告 | 独立验证与比较 |

实际入口沿 `Main.verify → runPipeline → renderProofPackage`。分析不是单线运行。 `GroupRun` 产出线程组、事件和循环快照，供 HB、同步分析、TMA 布局及结构提升使用。 `ClosedExec` 再走一遍 `Stmt`，维护自己的寄存器、epoch、读写表和闭合结果。逐写入重写取的是后者的 `ClosedGlobalWrite.liftedVal`。源树里有两条执行和内存分析路线，现阶段缺少它们共享的值来源证明。 [执行入口](../engine/Main.lean) · [流水线](../engine/TensorLean/Check/Pipeline.lean) · [依赖配置](../engine/lakefile.toml)

## 2. 第一个断点在写入值合成

### LSE 的站点 1701

当前可以从结构化 PTX 核对这个 store 的分母寄存器和归约计划，也有 Lean 定理将单块实数模型接到实际 `batchForward.mLSE`。缺少的等式是**该 store 的内核值等于这个投影的值**。

- `SymRegs.step` 把每条 WGMMA 的点积结果记录成 `Var.memRead site lane`，累加器表示为 `mmaAcc`。这是符号记号，后续需要把它解释成该指令的操作数点积。未来的值来源证明必须恢复 descriptor、布局、lane、当前迭代及已完成的 producer。
- `ClosedExec.liftTermGlobalLoads` 对 `memRead` 查自己的普通全局读取表，查不到就保留原变量。它的 `tmaLoad` 分支记录地址、map 和坐标，并未生成 WGMMA 操作数等式。TMA 布局已经被另一条线路识别，当前还没把结果送到该值的生成路径。
- 控制条件也未闭合。当前执行器会合并分支寄存器值，再做通用循环闭合。官方首条 LSE 证书有 `tid = 128`、`param[16] ≤ 128`、输出边界和最后写入等条件。现有 `searchRewriteCert` 调用传入空初始 obligations 和默认上下文，官方这组条件没有成为逐写入化简的输入。
- 数学规格曾被解析成单一 O 表达式。现在站点 1701、1704 已退出这条通用 O 比较，并有独立的 LSE 规格投影。下一步需要输出带实际写入条件的 LSE 等式证书。通用搜索目前只收到 1714 和 1716 两个 O 候选。

对当前流水线的写入表达式做变量检查，1701、1704 各有 516 个 `memRead` 候选变量，包括首块 QK 站点 402、406 等，也包括循环 QK 站点 957 等。说明写入表达式仍同时带有首块和循环的符号依赖。该数量是 `SymTerm.vars` 的结果，不能解释为实际运行中的访问次数。

源代码位置为 [WGMMA 符号占位](../lean/PtxSem/Symbolic/SymRegs.lean#L664)、[全局读取提升](../engine/TensorLean/Exec/ClosedExec.lean#L854)、[PTX 输出检查](../engine/TensorLean/Check/AttentionOutput.lean)、[规格投影](../engine/TensorLean/Spec/AttentionBatchLse.lean)、[重写调用](../engine/TensorLean/Check/Pipeline.lean#L198)。

### O 的站点 1714 和 1716

这里还缺从 `stmatrix` 到 TMA 读取的逐元素对应关系。实际 stmatrix 由 warp 中的指定 lane 提供行地址，位置与寄存器半字、lane 和转置有关。TMA 从 swizzle 后的共享内存位置读取并按 TensorMap 决定全局位置。现有 `ClosedExec` 把 stmatrix 近似记成按寄存器连续的写入，TMA store 优先查共享地址相等。如果匹配失败，会回退到最近共享写入、最后 TMEM 值或源地址本身。最后还用坐标之和构造候选地址。**这些回退可以产出一个日志里的写入记录，却没有证明它是实际值或实际地址。** 两个 O 候选各保留了 550 个 `memRead` 变量。两份重写计划都标记为 `term_too_large`，在 4096 的表达式预算处返回，尚未进入正规化或等价搜索。调高预算只能越过这一关，值来源和 guard 的缺口仍需解决。

`resolveBarrierEpochs` 当前对标量共享读寻找先前共享写，TMA load 记录的值是 map 描述符。它没有穷尽 warp collective 的读写语义，`applyEpochResolutions` 也未接入逐写入重写。将它直接接进去仍不充分，还需用正确的 buffer 代次、guard、元素坐标和无中间覆盖证据约束 read-from。 [候选 TMA store](../engine/TensorLean/Exec/ClosedExec.lean#L1148) · [WarpStep](../lean/PtxSem/Semantics/WarpStep.lean#L182) · [TensorMap.store](../lean/PtxSem/Semantics/Tma.lean#L129) · [epoch 分析](../engine/TensorLean/Exec/EpochPushPull.lean#L398)

## 3. 为什么证明包通过仍然缺证书

回放器验证的是**具体 Lean 定理和输入摘要**。目前导出器允许在逐写入证书失败时生成较局部的合同。结果不是同一个官方目标的不同版本，验收须按实际类型和覆盖范围核对。

| 类别 | 现场观测与现有输出 | 对官方还差什么 |
| --- | --- | --- |
| 功能 | 4 个闭合写入候选，2 个进入通用重写，0/2 汇合。 `Functional.lean` 转为 MMA 循环与 Softmax 代数证明。 `Goal.lean` 有 LSE 站点及投影证明。 | 缺 28 个官方条件实例的逐写入等式回放。泛化的定理可覆盖多个实例，只要证明条件覆盖与等式相同。 |
| 数值 | 分析报告 4 个未验证写入。 `Tolerance.lean` 另用 `GemmReplay` 构造只有 `w_0` 的局部摘要，能证明对这个摘要的 `WriteErrorsFit`。 | 缺完整 O/LSE 的定义 DAG 与 16 条官方数值记录的误差证明。最终误差预算依赖多块缩放、指数近似、分母和输出变换。 |
| 结构 | 通用提升报告 0 读、8 写。张量核专用提升另识别 10 个 TMA load、2 个 TMA store。现有 `all_grid_structural` 包含布局、位置、索引和 swizzle 等结论。 | 两个分析的计数来自不同层级。官方合同要求实际读写落到规格视图，并有写入覆盖、唯一性与 cuts 条件。现有同名或相近定理需要逐项比较。 |
| 足迹 | 对 `Concrete.body` 有足迹和 frame 定理。当前定理接收写入有效性、边界和对齐等前提。 | 核对当前前提是否可由官方的 launch、绑定和布局条件推出，核对足迹和准许的实际操作集合。 |
| DLF | 通用 HB 检查报告 24 个未匹配等待。仿射 PipeBridge 的独立模型检查成功，生成定理针对模型及桥接条件。 | 这是两种分析结论。需要把合法启动里的每个 CTA、实际同步对象和事件对应到官方 `AllCtasDeadlockFree` 的前提。24 个未匹配等待没有建立真实死锁反例。 |
| DRF | 通用分析检查 32 对，未发现确定竞态，另有 12 个 SMT 义务。生成包有 2D 流水线 DRF 和条件式图证明。 | 官方为 348 条共享访问和 16 条全局写入。访问数与配对数的单位不同。需要证明生成摘要覆盖官方访问域，并从实际执行得到事件图及跨 CTA 唯一写入条件。 |

官方清单见 [六类证书的逐项对照](fa4-reconstruct-certificates.md)。功能导出分支见 [FunctionalEmit](../engine/TensorLean/Cert/FunctionalEmit.lean#L199)，数值分支见 [NumericsEmit](../engine/TensorLean/Cert/NumericsEmit.lean#L115)。当前首个问题出现在输入表达式和侧条件的合成端。证据尚未生成到可检查的完整程度，因而没有观察到 `Reconstruct` 拒绝了某份已完整生成的官方同等证书。

## 首轮修复结果

符号引擎保留具体 WGMMA 操作数及对应的 PTX 站点、warpgroup 代表线程和候选 TMA 站点。候选 box 必须覆盖该操作数全部共享地址，出现多个匹配就不输出配对。首块 FA4 导出了 32 项检查，由 Lean 复核。 `bf16_operand_from_copy` 进一步证明，当共享内存来自指定 TMA 拷贝时，PTX 的 BF16 操作数读取与该拷贝在全局内存取到的值一致。对齐的 16 位 box 需要的共享地址分离也已证明。

原 PTX 将两个 O 写入保留为未解析，因此没有把猜测的最近写值送去做功能或误差证明。变更首个 K 生产地址的 PTX 可以汇编，但该检查从 32 项减到 16 项。当前结果的下一步是用同步与缓冲区代次证明真实执行中可观察到的就是已配对的拷贝，然后将这个值来源送入 `ClosedExec` 消解 WGMMA `memRead` 占位符。首个官方 LSE 的逐写入重放仍待完成。

异步值传递现已接到 `performAsync`。对于给定的普通 TMA 完成操作，Lean 检查载入值、越界零填充以及不重叠的后续拷贝对目标单元的保留。生成器从 `arrive.expect_tx` 和 tensor map 恢复首批 Q/K 的字节预算。两个 barrier 各对应两笔 16,384 字节的拷贝。若执行轨迹证明这两笔属于等待的同一个代次，Lean 可用完整字节计数证明该代次只在最后一笔完成时释放。当前还需要从原 PTX 轨迹建立这组运行时前提，以及从通过等待到 WGMMA 异步完成期间的缓冲区保留证据。

当前生成器还检查 Q 的轮询及 K 的快速试等／轮询分支，校验通往首批 WGMMA 指令的路径经过成功等待。首批四个 TMA box 给出了 12 对互不覆盖的有序目标区间。运行时回放规则使用 `SCTAStep` 的异步队列并保留实际 tensor map、坐标与目的地址，因而同样大小的两笔拷贝仍可区分。给定已验证的等待代次及共享内存保留前提，`readCopiedBf16` 直接从生产者的全局内存快照重放操作数。把原 PTX 执行自动投影到这些运行时前提仍是下一条缺失的证明。

相关实现见 [地址和拷贝定理](../engine/TensorLean/Spec/WgmmaTmaSource.lean) 与 [见证生成器](../engine/TensorLean/Lift/WgmmaSource.lean)。

## 4. 按根因排序的修复点

1. **明确每个写入是否有可验证的来源。** 生成器携带站点、线程域、路径条件、迭代、输出视图、元素坐标及内存版本。查不到来源的候选保持未解析。完整统计的分母来自应覆盖的写入域。被跳过或仅有局部模型的两条 LSE 应明确显示。
2. **先给一个 WGMMA 点积生成操作数来源证书。** 对首块短序列 LSE，复用 TMA 映射和 WGMMA 描述符。内核检查从 Q/K 的 TMA 元素、共享坐标、消费者阶段到每个点积 lane 的对应。随后复用同一规则闭合首块的 QK 归约。
3. **把 guard 与端点一起送入功能证书生成。** 用当前写入的线程域和短序列条件消除无关分支，并把四线程归约和 epilogue 接上已证明的 LSE 模型。首个验收单位是站点 1701、写入 0、短序列条件，对照官方四条 milestone。失败时输出可复查的缺失条件或反例。
4. **推广到 O 和长序列。** 补齐循环 buffer 的版本关系、P×V 值、stmatrix→TMA 的每元素转发，消除全局输出中的候选回退。结构证明和数值分析使用同一套有来源的写入表达式。
5. **强化证书验收。** 每项检查标明 `site × thread domain × case × element`、需保留的前提和当前 Lean 定理。构建是否成功、对应的官方目标覆盖率、端到端语义仍开放的部分分开记录。最终按官方类型和前提核对，通用规则针对 PTX 指令及数学操作，避免按算子名选择定理。

推进时不需要为每个算子新增一个生成器。当前最有复用价值的接口是 **TMA 布局与同步 → WGMMA 操作数 → 符号写入表达式 → 条件化重放**。现有通用解析器、Lean 语义及回放规则可沿着这个接口继续复用。
