# FA4 SM90 前向的 Reconstruct 证书清单

基准为 `FlashAttentionForwardSm90/sm90_19ccf74341`。本阶段完成标准是从原始 PTX 和 Lowered 规格独立生成证据，经 Lean 推出与官方同等或更强的结论。官方实例证明只在对照时读取。完整 `MemSpec.post` 是后续目标。

官方包的 38 个 `Internal/*.lean` 文件归入六类。其中功能目录的 29 个文件包括 28 个逐写入证明和一个导入入口。表中的记录数用于追踪覆盖范围，同一源指令可因线程、路径或分片产生多条记录。可以用通用证书压缩这些记录，验收时需要证明覆盖了相同的写入域及前提。

## 六类证书

| 类别 | 官方输入与规模 | 接收入口与验收 | 当前缺口 |
| --- | --- | --- | --- |
| 1. 实际足迹 | PTX 解码、前缀同步、循环提示、地址与 guard。官方 `checkOps` 期望外层 2 条 LSE store、2 条 TMA store、6 条 TMA load，另有 1 条循环 VC，VC 里的操作继续检查。 | `StmtElab`、`FootprintCert`。复核重算出的足迹、循环 VC 和写入许可，再对照 `sgrid_frame_and_footprint` 的前提与结论。 | 已有同名结论和 frame。待对照官方覆盖及地址合法性前提，尤其是现有结果接收的 store validity。 |
| 2. 结构 | `StructuralSummary` 有 10 条读取、16 条写入。需要提供张量视图、guard、地址、box 坐标及读写归属。该参考摘要的 cut 列表为空。 | `StructuralCert`、`SummaryTactic`。按官方组装 `view_forms`、`output_places`、`cuts_hold`、`writes_land`、`read_events_land`、`one_writer`、`elements_written`，验收 `BoxAllStructural`。 | 已有部分布局、索引和结构回放。待用同一写入清单证明读取落点、逐元素覆盖和唯一性。 |
| 3. 死锁自由 | `DlfSummary` 有 9 个线程组、786 条同步操作记录、8 个循环节点、43 个同步对象。需提供 phase、到达量、等待奇偶位、参与线程、循环迭代和同步对象编号。 | `DlfDrf.Summary`。证六个条件 `Exact`、`Enough`、`NoEarlyArrival`、`NoLapping`、`NoCircularWait`、`WellNumbered`，推出 `AllCtasDeadlockFree`。 | 已有仿射模型及 PipeBridge。需自动将启动条件、参数和 TMA 规模接到每个合法 CTA 的同步模型，达到官方 `SafeTmaLaunch` 合同。 |
| 4. 数据竞争自由 | `DrfSummary` 有 348 条共享访问和 16 条全局写入记录，并引用同一同步摘要。共享访问需带线程域、地址、字节数、读写类型、迭代、异步引擎及 epoch。 | `DlfDrf.Summary`、`ProofTrack`。证 CTA 同步安全、`shared_drf` 和 `global_one_writer`，组成 `DataRaceFreeUnder`。 | 已有共享访问检查和条件式事件图推导。待覆盖官方全部访问域、跨 CTA 写入和事件图对应条件。可用参数化规则覆盖成组访问。 |
| 5. 逐写入功能 | 四个站点、16 个写入 ID、28 个条件实例。每项输入为内核及规格的符号表达式、写入域、`CertHyps`、重写路径和侧条件证据。 | `CertTactic`。每组检查四个 milestone，另有 4 条解释等式，总计 116 条公开定理。 | 原核有 4 个闭合写入记录，0/4 直接重写汇合。生成器已能自动关联第一个 LSE 站点与归约计划，并导出该单块实数投影等于实际 `batchForward.mLSE` 的定理。仍需把该站点的实际写入值及官方写入条件接到同一个重放。 |
| 6. 数值 | `KernelNumericsSummary` 含 16 条 WriteSummary、126 个 `familyDefs`、240 个 `wgDefs`、102 个 fold、4 个 shift、384 个 average、24 个 zero-or-at-least 条目。另需范围、格式、容差、dyadic 估计及检查树。 | `Numerics.FwdReplay`。重放定义及误差关系，对每条写入证明估计有效且满足原容差，组成同等覆盖范围的 `WriteErrorsFit`。 | 当前生成包只有一个局部 MMA 摘要的 `GemmReplay`。官方 O/LSE 的定义 DAG 及 16 条误差记录待生成。 |

对应官方源码为 [Concrete](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/Concrete/Concrete.lean)、[Structural](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/Structural/Structural.lean)、[DLF](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/DLF/Certificate.lean)、[DRF](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/DRF/Certificate.lean)、[Functional](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/Functional/Functional.lean)、[Numerics](../proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341/Internal/Numerics/Summary.lean)。

## 生成器如何复用

PTX 侧依据指令结构、归约依赖和输出寄存器提取见证。规格侧根据 `f_math` 声明的数学操作和尺寸接口选择通用规则，再验证 Lowered 规格的实际 LSE 函数与规则使用的参考函数定义相等。生成器由此可以跨规格名复用规则。新指令形式可能需要通用的解释规则，新数学运算可能需要通用的变换定理。验收使用改名、合法指令重排和错误规格绑定。当前单块 LSE 的规格规则覆盖单分片且无 learnable sink 的数学子问题，运行时写入值的重放另行验证。

## 先做的写入清单

| 站点 | 写入 ID | 功能条件数 | 数值记录数 |
| --- | --- | ---: | ---: |
| 1701 · LSE 第一组行 | 0、2、4、6、8、10 | 12 | 6 |
| 1704 · LSE 偏移八行 | 1、3、5、7、9、11 | 12 | 6 |
| 1714 · O 前半列 | 12、14 | 2 | 2 |
| 1716 · O 后半列 | 13、15 | 2 | 2 |

所有 LSE 写入 ID 均对应 `param[16] ≤ 128` 和 `128 < param[16]` 两个功能分支。O 的 4 条功能证明各带一条值解释等式。按官方文件头汇总，功能证书报告 4,621 个内核重写步、574 个规格重写步、72 个汇合步和 2,181 个回放义务。这些是源码清单中的统计，存在重复项，不作为生成器必须逐步照搬的指标。

### 实施顺序

1. **先恢复统一的事件与写入条件。** 从 PTX 给每条发现的事件标记站点、线程和 CTA 域、guard、循环代次、访存位置和读值来源。把当前引擎的 4 个闭合写入与官方 16 个写入 ID 作覆盖对照。每项标记 `covered`、`missing` 或 `unproved`，有差异时输出具体线程、路径和地址。这份清单由结构、功能、数值和 DRF 共用。
2. **验证第一条真实重写。** 从站点 1701、写入 0、短序列分支开始。生成独立的 PTX 值、规格 LSE、写入域和重写证据，经 Lean 对齐 `Write0_Site1701_C0` 的结论及前提。改错地址、掩码或加数时必须拒绝。然后进到剩余短序列分支，再扩到 12 个多块分支。
3. **完成 O 的 4 条功能证据。** 从 `stmatrix` 和 TMA 恢复 boxElem 到 FP/BF16 输出片段的关系，证明 guard 与最后写入条件，再将现有行递推用于两个 O 站点。并行利用同一地址与线程证据补足结构及足迹合同。
4. **将现有流水线检查提升到官方同步及 DRF 合同。** 第一个子目标由真实参数推出一个 mbarrier 的到达与等待条件；接着推广到所有对象、共享访问、全局唯一写入以及 CTA 范围。复用同一同步摘要。
5. **按写入重建 `FwdReplay`。** 先生成一条 LSE 数值记录的范围、定义和误差证明，然后扩大到 12 条，再补 4 条 O。验收是同等输入域、适用条件与容差下的 16 条记录全覆盖。可在 5 类证明的相应值表达式稳定后并行推进。
6. **最后对照全部六类。** 在没有官方逐实例证明及缓存的生成环境导出，在 Lean 中检查；由独立参考工具对照定理类型、前提和覆盖域，保留等价改写与变异测试结果。官方顶层的 5 个检查和全部功能分支均进入对照。

## 重跑统计

在 TensorLean 仓库根目录执行。模块输出 JSON，含 PTX 摘要、逐写入文件、分支、定理名和源码统计。

```bash
PYTHONPATH=python python3 -m tensorlean.reconstruct_inventory \
  proofs/FA4/FlashAttentionForwardSm90/sm90_19ccf74341
```

该工具针对这一版 FA4 SM90 参考包的源码格式。其输出用于工作量统计和实例索引，完全复现仍需核对 Lean 展开后的类型及前提。
