# 预训练与微调 · 实战代码

> 状态：✅ 已完成，5 个脚本全部**零依赖**（只用 NumPy 与标准库），无需 GPU、无需 API Key、无需 `torch`/`transformers`。

这里的脚本不是「调库跑一遍」，而是把每个概念的可验证部分**从零写出来**：手写前向与反向、手写掩码、手写量化格点，让文档里的每个公式都能被实际数字验证。

## 脚本清单

| 脚本 | 演示什么 | 关键输出 |
|---|---|---|
| [`mlm_pretrain_demo.py`](mlm_pretrain_demo.py) | tiny MLM 预训练：80/10/10 vs 纯 `[MASK]` | 「输入=真词」列 **77.8% → 100.0%** |
| [`scaling_law_fit.py`](scaling_law_fit.py) | 12 个观测点拟合 Chinchilla 形式，反解最优配比 | α/β 拟合误差 < 0.005；暴露「20 tokens/param」不是公式解 |
| [`lora_from_scratch.py`](lora_from_scratch.py) | LoRA 前向/反向/合并 + 全参微调对照 | 零初始化误差 **0.00e+00**；合并误差 **2.66e-15** |
| [`qlora_quantization_demo.py`](qlora_quantization_demo.py) | NF4 格点构造、INT4 对比、双重量化 | NF4 比 INT4 均匀量化 MSE 低 **16.8%** |
| [`sft_loss_masking_demo.py`](sft_loss_masking_demo.py) | mask vs 不 mask 指令段的后果 | 指令段 top-1 **0.0% → 67.8%** |

## 各脚本要点

### mlm_pretrain_demo.py

用「固定窗口上下文 → 两层 MLP → 词表分布」代替 Transformer 编码器（为了能纯 NumPy 手写反向），语义上是感受野受限的双向编码器。

两项对照实验：
- 掩码策略：`纯 [MASK]` vs `80/10/10`（80% 遮、10% 随机词、10% 保持原词）
- 输入分布：中心填 `[MASK]`（训练一致）vs 中心填真词（模拟下游微调，**没有 `[MASK]`**）

核心结论：两种策略在 `[MASK]` 输入下几乎相同（都是 78.2%），但在真词输入下 **77.8% vs 100.0%** —— 纯 `[MASK]` 训练时中心位置的非 MASK one-hot 行从未被更新，真词输入反而成了噪声。这就是「预训练-微调不一致」，也是 BERT 保留 10% 原词的原因。

### scaling_law_fit.py

从 12 个模拟观测点（N 跨 5 个数量级）在对数空间网格搜索 + 线性最小二乘，拟合 $\mathcal{L}=E+A/N^\alpha+B/D^\beta$，复原出 $\alpha=0.340$、$\beta=0.280$（真值 0.34 / 0.28）。

顺带校正一个流传很广的说法：「20 tokens/param」**不是这个公式的解**。用论文 Table A3 的参数外推，同算力（$5.9\times10^{23}$ FLOPs）下公式给出约 33B + 3T（$D/N\approx89$），而 Chinchilla 实际训的是 70B + 1.4T（$D/N=20$）。脚本里附了敏感性表：$\alpha,\beta$ 各差 0.05，$D/N$ 能从 1 变到 4000+。

### lora_from_scratch.py

手写 LoRA 的前向与反向（$h=W_0x+\frac{\alpha}{r}B(Ax)$），验证四件事：

1. **$B$ 零初始化** ⇒ 训练开始时输出与基座逐位相同（误差 `0.00e+00`）
2. 参数量：$r(d+k)$ vs $dk$，打印 $r\in\{1,2,4,8\}$ 的占比
3. **低秩假设的边界**：增量是秩 2 时 `r=2` 追平全参微调（MSE `0.00011`）；增量满秩时 `r=4` 仍差一个数量级（`0.117` vs `0.00011`）
4. 合并等价：$W'=W_0+\frac{\alpha}{r}BA$ 与分离计算误差 `2.66e-15`

### qlora_quantization_demo.py

用 `statistics.NormalDist().inv_cdf` 取标准正态的 16 个等概率箱中心，构造 NF4 格点（中间密、两端疏，与论文 Table 2 偏差 < 0.05）。然后：

- 同一批正态权重下 NF4 / INT4 均匀 / INT8 的量化 MSE（NF4 低 16.8%）
- 分块常数开销：`block=64` 时单重量化 0.500 → 双重量化 0.127 bit/param（省 0.373，与论文一致）
- 显存表：7B/13B/65B 在 fp16 / INT8 / NF4 下的权重大小（NF4 约为 fp16 的 25.8%）

### sft_loss_masking_demo.py

固定窗口 next-token 预测器，同一份 24 条「指令 → 回答」数据训两个模型：一个只在回答段算 loss，一个对整段算。

词表刻意设计成**指令词与回答词不相交**，这样「模型是否在预测用户的话」可以被干净测量：

| 指标 | mask | full |
|---|---|---|
| 指令段 NLL | 6.170 | **0.681** |
| 指令段 top-1 | 0.0% | **67.8%** |
| 回答段 top-1 | 100% | 100% |

指令段 top-1 从 0% 到 67.8% 是「模型学会了生成用户提问」的直接证据。回答段两者都是 100%，因为玩具模型容量远超任务——脚本里明确说明了这个局限，没有硬凑差异。

## 运行方式

```bash
# 只依赖 numpy（大多数环境已有）
pip install "numpy>=1.24,<3.0.0"

cd code/04-pretrain-finetune
python mlm_pretrain_demo.py
python scaling_law_fit.py
python lora_from_scratch.py
python qlora_quantization_demo.py
python sft_loss_masking_demo.py
```

也可以从仓库根目录直接跑（脚本不依赖当前工作目录）：

```bash
python code/04-pretrain-finetune/lora_from_scratch.py
```

## 测试

```bash
python -m pytest tests/test_pretrain_finetune.py -q
```

38 项断言，覆盖：词表与输入构造、掩码策略分布、softmax 归一化、训练有效性、损失曲面单调性、参数拟合复原、算力约束、LoRA 零初始化与**梯度对数值校验**、合并等价、低秩/满秩的行为差异、NF4 格点性质、量化误差排序、双重量化开销、SFT 数据集结构与掩码边界。

训练类断言只验证方向性（优于随机、两者差异显著），不绑定具体数值。
