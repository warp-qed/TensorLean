# 早期 TensorLean 实验

以下命令均从项目根目录运行。



| 目录 | 内容 |
|---|---|
| [cuda/](../cuda/) | CUDA kernel 源码。大规模向量、归约和 GEMM 在 kernels.cu。 |
| [ptx/](../ptx/) | 由 nvcc 生成并用于核对的 PTX，与 CUDA 文件同名。 |
| [translators/](../translators/) | lift 脚本生成 Lean 模型；其余脚本从 PTX 构造 SMT 或 Gappa 验证条件。 |
| [lean/spec/](../lean/spec/) | 整数加法、归约、softmax 和矩阵乘法的数学规格。 |
| [lean/model/](../lean/model/) | 手写 PTX 模型和由翻译器生成的 Lean 模型。 |
| [lean/proof/](../lean/proof/) | 模型满足规格的 Lean 定理、循环归纳和浮点误差证明。 |

生产尺寸 GEMM 的阅读顺序为 [CUDA](../cuda/kernels.cu) → [PTX](../ptx/kernels.ptx) → [翻译器](../translators/lift_scaled.py) → [Lean 模型](../lean/model/ScaledKernel.lean)。[数学规格](../lean/spec/MathSpec.lean) 和 [证明](../lean/proof/ScaledProof.lean) 分开存放。

运行生产尺寸实验使用 [scale/verify.sh](../scale/verify.sh)，环境与 GPU 校验方法见 [scale/README.md](../scale/README.md)。小规模 lean-smt 实验和依赖安装见 [lean_smt/README.md](../lean_smt/README.md)。早期 add/reduce 实验入口为 `verify_legacy.sh`，矩阵和 softmax 实验保留原入口。

要从规格生成新的 Lean 证明，使用 [autoprove/run.sh](../autoprove/run.sh)。[自动生成的证明](../lean/proof/generated/) 与以上手工证明分目录保存。输入格式、支持的 PTX 范围和失败对照见 [自动证明说明](../autoprove/README.md)。

### 从原始 PTX 自动验证逐元素向量循环

通用入口 `cfg_auto/prove.py` 接受 nvcc 的 PTX 文本和独立 JSON 规格。下面的命令需要 Lean 4.19.0 在 PATH 中。规格中的 x、y 分别是两个输入数组在当前下标处的 32 位字。

```bash
work=$(mktemp -d)
nvcc -arch=sm_80 -ptx cuda/fresh/vector_delta.cu -o "$work/kernel.ptx"
python cfg_auto/prove.py "$work/kernel.ptx" lean/spec/fresh/vector_delta.json "$work/Checked.lean"
```

证书内嵌输入 PTX。Lean 首先计算 `assemble raw`，检查 Python 提议的指令列表，再基于 `VectorMachine.tick` 的逐指令语义证明每轮访存合法、计数和指针更新正确。最终定理量化整个输出内存和全部 UInt32 长度，包含零长度和输出区间外的值。独立重查已保存的证书：

```bash
work=$(mktemp -d)
export LEAN_PATH="$work"
lean -o "$work/VectorPTX.olean" lean/model/fresh/VectorPTX.lean
lean -o "$work/VectorMachine.olean" lean/model/fresh/VectorMachine.lean
lean lean/proof/fresh/vector_delta.lean
```

当前前端接受有效、单入口、每行一条指令的 PTX，参数按两个输入指针、输出指针、u32 长度排列，循环采用入口判零和单回边倒计数。内存模型为单线程、三个互不重叠且按字对齐的有效缓冲区，地址为对象内字节偏移。模型及指令语义位于 `lean/model/fresh/`，CUDA、PTX、规格和证书分别保存在各自的 `fresh/` 目录。

### 自动证明 warp shuffle reduce sum

输入是一个实际 nvcc PTX 文件和独立的 `lean/spec/fresh/warp_reduce.json`。三个示例共用该规格。用新目录可避免读取旧证书：

```bash
work=$(mktemp -d)
nvcc -arch=sm_80 -ptx cuda/fresh/warp_reduce.cu -o "$work/kernel.ptx"
python cfg_auto/prove.py "$work/kernel.ptx" lean/spec/fresh/warp_reduce.json "$work/Checked.lean" --timeout 90
```

Lean 从证书内嵌的文本解释寄存器、地址、谓词、shuffle 和终端存储。每个 lane 的数据表示为若干输入下标对应的 UInt32 和。加法拼接下标序列；shuffle 从指定源 lane 的上一条指令结束状态取值。检查器要求唯一写者是 lane 0，输出地址是 out[blockIdx.x]，且来源下标恰好是 0 到 31 的一个排列。加法结合律、交换律和排列保持和的引理将实际规约顺序联系到独立顺序求和规格。

`verified` 证明单个 block 对任意输入和旧输出的效果。`reduceAll` 证明从 32^k 个字开始，把每轮输出传给下一轮后得到全部输入的模 2^32 总和（32^k ≤ 2^32）。启动约定为一维网格，每个 block 一个完整 warp，每轮输入和输出缓冲区分离且有效。此模型支持 full mask、clamp=31、分支前的 down/bfly shuffle 和 lane 条件控制的尾部写回。部分 warp、共享内存块间/warp 间通信、原子加及浮点舍入需要另外建模。

在 GPU 上加载同一份 PTX，将 1,048,576 个输入分四轮规约，逐轮对照 CPU：

```bash
g++ -std=c++17 -O2 -I/usr/local/cuda-12.8/include cfg_auto/tests/run_reduce.cpp -lcuda -o "$work/run_reduce"
"$work/run_reduce" "$work/kernel.ptx" warp_reduce
```

### 通过独立表达式规格验证新的 warp 算子

`warp_output` 入口直接比较 PTX 的符号执行结果和独立规格。它使用 WarpCore 指令解码与 WarpExpr 字表达式语义。每份证书内的 `decoded` 检查整段 PTX 对应的写者及表达式，`equivalent` 对任意输入证明与规格等价，`verified` 描述整个输出内存。生成器使用定义化简和 Lean 的 `ac_rfl`，后者利用基础运算已有的结合律、交换律。没有按 kernel 名称选择证明，也无需为新组合编写 Lean 引理。

```bash
work=$(mktemp -d)
python cfg_auto/prove.py ptx/fresh/warp_energy.ptx lean/spec/fresh/warp_energy.json "$work/Checked.lean" --timeout 90
```

例如 `["fold","add",["mul","x","x"]]` 表示对 32 个输入的平方从左到右求和；`["at",3]` 取当前组内第 4 个字。基础运算包括 32 位加、减、乘、异或、与、或。可组合表达式的验证范围是每个 block 一个完整 warp、读取连续的一组 32 个字、lane 0 写回一个字。无法通过现有化简或结合交换律闭合的目标会返回失败。这个入口证明单次 kernel 的效果；旧的 `operation: reduce_sum` 入口另有专用的多轮规约定理。

### 用 lean-smt 搜索逐程序表达式证明

`--lean-smt` 对 `warp_output` 规格启用 SMT 搜索。需要本项目的 Lean 工具链、Lake 和已经构建的 `lean_smt` 依赖（在 `lean_smt/` 中运行 `lake build Smt`）。在仓库根目录执行：

```bash
work=$(mktemp -d)
python cfg_auto/prove.py ptx/fresh/warp_three_mix.ptx \
  lean/spec/fresh/warp_three_mix.json "$work/Checked.lean" --lean-smt --timeout 120
```

搜索器分别尝试逐比特的布尔抽象和保持加减关系的整数抽象，将子表达式定义标记后交给 cvc5。若等式的否定不可满足，使用返回的 unsat core 生成具体程序所需的中间命题。单个理论不足时，搜索同一外层运算的操作数配对，并可在可交换运算下交换配对。证书中的 discovery 定理由 lean-smt 调用 cvc5 并重建证明；逐比特外延性、整数到 32 位字的映射和同余性把结果联系到原目标。只有整个证书通过 Lean 内核检查和公理审计，才写出文件。此模式使用通用的抽象及组合规则；不合适的抽象可能无法为一个正确等式生成证明。

`warp_pair_absorption.json` 对原有混合算子使用了位运算吸收律的等价规格；旧的 `rfl/ac_rfl` 无法闭合这个目标。`warp_three_mix.json` 同时需要位分配律和加减抵消。`warp_energy.json` 将平方项作为符号量，用整数加法证明求和顺序等价，再映射回模 2^32 的求和。

### 两个独立 Lean 模块的等价性搜索

输入是两个 Lean 文件及其导出的函数。搜索器默认比较两个模块的 `run`，也可以用 `--lhs` 和 `--rhs` 指定声明全名。两个函数需要有相同的 Lean 类型。以下命令从仓库根目录运行，需要当前项目的 Lean 4.19.0、Lake 和已构建的 `lean_smt` 依赖。

```bash
work=$(mktemp -d)
python cfg_auto/lean_search.py lean/model/independent/SumPtx.lean \
  lean/spec/independent/SumIntent.lean "$work/SumProof.lean" -I lean/model/fresh
```

`SumPtx.lean` 通过 `include_str` 读取实际 PTX。模型前端计算候选符号表达式，用 Lean 的 `decide` 重查解码，然后导出执行函数和该函数的化简等式。`SumIntent.lean` 只导入 Init，用顺序 fold 定义预期输出。两侧都包含原输出内存，因此函数相等也要求目标地址以外的内容相等。

搜索器让 Lean 解析模块依赖，并将 `SumPtx.run = SumIntent.run` 交给 Aesop。它可使用已导入的化简规则、函数外延、分支拆分、同余、代数和 lean-smt。在一个全新的 Lean 进程中复查 Aesop 建议的具体脚本，通过公理审计后才保存。这里的通用性指搜索端以 Lean 声明作为接口；搜索有预算，失败只表示未找到证明。PTX 前端继续使用已有的单 warp、双指针缓冲区、lane 0 写回模型。

相同命令可用于 `PairPtx.lean` / `PairIntent.lean`。不依赖 GPU 模型的算术回归样例位于 `cfg_auto/tests/lean_modules/`，可把其中的 `WindowA.lean` 和 `WindowB.lean` 直接交给搜索器，无需传入 `-I`。
