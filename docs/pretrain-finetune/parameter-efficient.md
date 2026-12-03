# 参数高效微调（PEFT：LoRA / QLoRA / Adapter）

## 1. 核心概念

参数高效微调（Parameter-Efficient Fine-Tuning）的共同假设是：**下游适配所需的变化量，远小于模型本身的参数量**。

于是不去改动原始权重 $W$，而是学一个**小的增量** $\Delta W$，让有效权重变成 $W+\Delta W$。区别只在于 $\Delta W$ 怎么参数化：

| 方法 | $\Delta W$ 的形式 | 可训练参数 | 推理额外延迟 | 可合并 |
|---|---|---|---|---|
| **LoRA** | $BA$（低秩分解） | $r(d+k)$ | 0（可合并） | ✅ |
| **QLoRA** | 量化 $W$ + $BA$ | 同 LoRA | 反量化开销 | ✅（需先反量化） |
| **Adapter** | 插入瓶颈 MLP | $\approx 2dr$ / 层 | 有（串行） | ❌ |
| **Prefix / P-Tuning** | 前置虚拟 token | $l\times d$ | 有（占序列位） | ❌ |
| **IA³** | 逐通道缩放向量 | $3d$ / 层 | 0（可合并） | ✅ |

工业界事实标准是 **LoRA**（及其量化版 QLoRA），原因是它同时满足：参数少、**推理零延迟**（合并后与基座完全同构）、实现简单、生态成熟。

## 2. 数学原理

### 2.1 LoRA：低秩分解

对原始权重 $W_0\in\mathbb{R}^{d\times k}$，LoRA 冻结它，另学两个小矩阵：

$$W=W_0+\Delta W=W_0+\frac{\alpha}{r}BA,\qquad B\in\mathbb{R}^{d\times r},\ A\in\mathbb{R}^{r\times k},\ r\ll\min(d,k)$$

前向：

$$h=W_0x+\frac{\alpha}{r}BAx$$

**参数量对比**（$d=k=4096$，$r=8$）：

- 全参：$4096\times4096=16{,}777{,}216$
- LoRA：$8\times(4096+4096)=65{,}536$ → **0.39%**

**初始化**：$A\sim\mathcal{N}(0,\sigma^2)$，$B=\mathbf{0}$。这样训练开始时 $\Delta W=0$，模型行为与基座**完全一致**——这是 LoRA 能稳定训练的关键（随机初始化 $\Delta W$ 会在第一步就破坏预训练表示）。

**为什么用 $\alpha/r$ 缩放**：把 $r$ 从 8 调到 16 时，$BA$ 的元素量级会变，若不加缩放就要重调学习率。乘上 $\alpha/r$ 后，$\Delta W$ 的有效幅度与 $r$ 解耦。$\alpha$ 常取 $r$ 或 $2r$（如 $r=8,\alpha=16$），等价于固定缩放系数 2。

**为什么低秩就够了**：Aghajanyan et al. (2020) 测过微调时权重更新的**内在维度**（intrinsic dimension）——把 $\Delta W$ 投影到 $m$ 维随机子空间后仍能保持 90% 的微调效果时，$m$ 往往只有几百甚至几十。也就是说微调解的**有效自由度**本来就低，$r=8\sim64$ 已经覆盖了大部分场景。

另一个佐证：对微调后的 $\Delta W$ 做 SVD，奇异值衰减极快（前 10 个奇异值占 90%+ 能量）。这不是巧合，是 LoRA 有效性的经验基础。

**推理合并**：

$$W'=W_0+\frac{\alpha}{r}BA$$

合并后结构、参数量、推理速度与基座完全相同，**零额外延迟**。这是 LoRA 相对 Adapter 的决定性优势（Adapter 的串行结构永远多一层计算）。

**该加在哪些层**：原论文最小配置是只加 $W_q,W_v$。实践结论是**加得越广越好**：$W_q,W_k,W_v,W_o$ + MLP 的 `gate/up/down` 全加，效果明显优于只加 q,v，代价是参数量翻几倍（仍然只有 1%~2%）。经验：预算有限时优先保证**覆盖所有层**，而不是在某几层用大 $r$。

### 2.2 QLoRA：把基座压到 4 bit

QLoRA 解决的是「65B 模型怎么在 48GB 单卡上微调」。三招：

**① NF4（4-bit NormalFloat）量化。**
神经网络权重近似服从零均值正态分布。既然分布已知，就可以设计**信息论最优**的量化格点：把正态分布的**分位数**作为量化值，使每个桶里的概率质量相等（等概率分箱）。

标准 4-bit 均匀量化是等间隔分箱，正态分布中间密、两端疏，结果中间严重欠采样、两端浪费格点。NF4 的 16 个格点大致是：

$$\{-1.0,\,-0.696,\,-0.525,\,-0.395,\,-0.284,\,-0.185,\,-0.091,\,0.0,\,0.079,\,0.161,\,0.246,\,0.338,\,0.444,\,0.568,\,0.723,\,1.0\}$$

注意中间间隔小、两端间隔大——正是正态分布的密度形状。量化误差用 MSE 衡量时，NF4 显著优于 INT4 均匀量化（对正态权重，约低 10%~20%）。

**② 双重量化（Double Quantization）。**
分块量化需要为每块存一个缩放常数（如 block size=64，fp32 常数 4 字节 → 每参数额外 $4/64=0.0625$ 字节，即 0.5 bit/param）。双重量化把这个常数本身再用 8-bit 量化、每 256 个常数共享一个二级缩放，把开销压到 $\approx0.127$ bit/param，**省下约 0.37 bit/param**。65B 模型上约省 3 GB。

**③ Paged Optimizer。**
优化器状态用 NVIDIA 统一内存（unified memory），显存峰值时自动换出到 CPU 内存，避免长序列样本导致的 OOM 崩溃。

**关键的精度补偿**：量化只作用于**基座权重**，LoRA 分支始终是 bf16。前向时把 NF4 权重**临时反量化**成 bf16 参与计算（`W_deq = dequant(W_nf4)`），梯度只流向 LoRA 分支。所以 QLoRA 的精度损失主要来自基座表示的量化误差，而适配部分是全精度的。

显存账（65B）：bf16 全参微调 ≈ 780 GB（16 B/param + 激活）→ QLoRA ≈ 48 GB（0.5 B/param 权重 + 少量 LoRA 状态）。**约 16 倍压缩**。

### 2.3 秩怎么选

| $r$ | 场景 | 可训练参数（7B，全模块） |
|---|---|---|
| 4~8 | 简单分类、风格适配 | ~20M（0.3%） |
| 16~32 | 通用指令微调（默认） | ~80M~160M |
| 64~128 | 领域继续学习、复杂推理 | ~320M~640M |
| 256+ | 接近全参微调，收益递减 | >1B |

规律：**任务与预训练分布差得越远，需要越大的 $r$**。但超过 64 后增益迅速饱和，这时更该做的是加数据或换全参微调。

## 3. 伪代码实现

- [`pseudocode/pretrain-finetune/lora.md`](../../pseudocode/pretrain-finetune/lora.md) — 前向、反向、合并与秩选择
- [`pseudocode/pretrain-finetune/qlora_quantization.md`](../../pseudocode/pretrain-finetune/qlora_quantization.md) — NF4 分位格点构造、分块量化、双重量化

实战代码：
- [`code/04-pretrain-finetune/lora_from_scratch.py`](../../code/04-pretrain-finetune/lora_from_scratch.py) — NumPy 实现 LoRA 层（含梯度、合并、参数量统计），对比全参微调
- [`code/04-pretrain-finetune/qlora_quantization_demo.py`](../../code/04-pretrain-finetune/qlora_quantization_demo.py) — 构造 NF4 格点、对比 INT4 均匀量化的 MSE、实测双重量化的节省

## 4. 关键细节与调优

- **$B$ 必须零初始化**，否则第一步就破坏基座。有些实现把 $A$ 零初始化、$B$ 随机，效果等价，但不要两个都随机。
- **LoRA 的学习率可以比全参微调大 10 倍**（1e-4 ~ 3e-4），因为可训练参数少、单步扰动小。用小 lr 训 LoRA 是最常见的「效果不好」原因。
- **dropout 加在 LoRA 分支上**（`lora_dropout=0.05`），不要加到主干；小数据集上能明显抑制过拟合。
- **合并前要确保没有未保存的 adapter**：合并是原地改权重，合并后原 adapter 就"融进去"了，想切换任务必须保留合并前的基座。
- **多 adapter 不能简单相加**：$W+\Delta W_1+\Delta W_2$ 不等于两个任务的能力叠加，通常互相干扰。要切换就换 adapter（或用 TIES / DARE 之类的合并算法）。
- **量化基座 + LoRA 时不要在 LoRA 分支上量化**：`bnb_4bit_quant_storage` 要与计算 dtype 一致，否则会出现精度异常。
- **QLoRA 的吞吐比 bf16 LoRA 低 20%~40%**：反量化要算力，省的是显存不是时间。显存够就别 QLoRA。
- **评测必须和基座对比**：LoRA 有时会让通用能力轻微退化（虽然远小于全参微调），要在目标任务 + 一个小型通用集上双向看。
- **保存的应该只是 adapter**：一个 7B 的 LoRA（r=16）只有几十 MB，这是 PEFT 最大的工程红利（一个基座挂 N 个 adapter 做多租户）。

## 5. 实战案例

- [`lora_from_scratch.py`](../../code/04-pretrain-finetune/lora_from_scratch.py)：
  - 打印 $r\in\{1,2,4,8\}$ 下可训练参数占比；
  - 验证 $B=0$ 时 LoRA 输出与基座**逐位相同**（最大绝对误差 0.0）；
  - 同一份数据分别做全参微调与 LoRA，对比测试指标与 $\|\Delta W\|_F$；
  - 演示合并后输出与"分离计算"一致（误差 < 1e-12）。
- [`qlora_quantization_demo.py`](../../code/04-pretrain-finetune/qlora_quantization_demo.py)：
  - 用正态分位数构造 NF4 的 16 个格点，打印出来与上表对照；
  - 对同一批正态权重，比较 NF4 / INT4 均匀 / INT8 的量化 MSE；
  - 实测 block size 从 64 → 256 时「常数开销」的 bit/param 变化，以及双重量化后的节省。

## 6. 扩展阅读

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021) — 原始论文，含 $\alpha/r$ 缩放与合并推导。
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023) — NF4 / 双重量化 / paged optimizer 三件套。
- Aghajanyan et al., *Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning* (2020) — 低秩假设的理论与实证基础。
- Houlsby et al., *Parameter-Efficient Transfer Learning for NLP* (2019) — Adapter 的原始设计。
- Liu et al., *Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning* (IA³, 2022) — 最轻量的 PEFT 方案。
