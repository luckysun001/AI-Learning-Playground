# 预训练目标函数（Pre-training Objectives）

## 1. 核心概念

预训练解决的是「**没有标注数据，但有海量文本**」这个问题。做法是：把文本自己拆成「输入」和「要预测的标签」，让监督信号从数据内部长出来——这就是**自监督**（self-supervised）。

同一个语料可以切出完全不同的学习任务：

| 目标 | 怎么造标签 | 看过多少上下文 | 典型模型 |
|---|---|---|---|
| **MLM**（掩码语言模型） | 随机遮住 15% 的 token，让模型填 | 双向（左右都能看） | BERT、RoBERTa |
| **CLM**（因果语言模型） | 用前 $t-1$ 个 token 预测第 $t$ 个 | 单向（只看左边） | GPT、LLaMA、Qwen |
| **Span Corruption** | 遮住连续片段，让模型生成整段 | 双向编码 + 单向解码 | T5、mT5 |
| **PrefixLM** | 前半段双向、后半段单向 | 混合 | GLM、UniLM |
| **电鱼式混训**（UL2） | 多种目标按比例混合 | 混合 | UL2、Flan-T5 |

一句话概括差别：**MLM 擅长「理解」，CLM 擅长「生成」，而今天的通用大模型几乎都选 CLM**——因为生成能力可以向下兼容理解（把任务改写成续写），反过来不行。

## 2. 数学原理

### 2.1 因果语言模型（CLM）

对长度为 $T$ 的序列 $x=(x_1,\dots,x_T)$，用链式法则分解联合概率：

$$p(x)=\prod_{t=1}^{T}p(x_t\mid x_{<t})$$

损失是负对数似然（等价于逐 token 交叉熵）：

$$\mathcal{L}_{\text{CLM}}=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})$$

关键约束靠**因果掩码**实现：注意力矩阵 $A_{ij}$ 在 $j>i$ 的位置置为 $-\infty$，保证位置 $t$ 只能看到 $\le t$ 的信息。没有这个掩码，模型会直接抄答案，loss 会秒降到 0 而毫无学习发生。

**token 效率是 CLM 最大的优势**：一个长度 $T$ 的序列产生 $T$ 个监督信号（每个位置都是一次预测）。

### 2.2 掩码语言模型（MLM）

随机选一个位置集合 $\mathcal{M}$（$|\mathcal{M}|/T\approx 15\%$），只对被遮住的位置算损失：

$$\mathcal{L}_{\text{MLM}}=-\frac{1}{|\mathcal{M}|}\sum_{t\in\mathcal{M}}\log p_\theta(x_t\mid x_{\notin\mathcal{M}})$$

条件是**双向**的（$\notin\mathcal{M}$ 意味着左右都能看），所以 BERT 用的是 Transformer **编码器**而不是解码器。

两个容易被忽略的工程细节：

**① 80/10/10 替换策略。** 选中的 15% 里，80% 换成 `[MASK]`、10% 换成随机词、10% 保持不变。原因：如果永远只用 `[MASK]`，模型会学到「只有看到 `[MASK]` 才需要预测」，而下游微调时根本没有 `[MASK]`——这个**预训练-微调不一致**（pre-train/fine-tune mismatch）会让微调效果打折。10% 随机替换则强迫模型不能盲目信任输入。

**② 15% 不是随便定的。** 掩码比例 $r$ 同时影响两件事：

- 监督信号数量 $\propto r$（越大越好）
- 可用上下文 $\propto 1-r$（越大越好）

这两者此消彼长，15% 是 BERT 论文实测的平衡点。极端情况：$r=100\%$ 退化成无条件语言模型，$r\to0$ 则几乎没有梯度。

**③ 独立性假设的偏差。** MLM 假设被遮位置**条件独立**：

$$p(x_{\mathcal{M}}\mid x_{\notin\mathcal{M}})\approx\prod_{t\in\mathcal{M}}p(x_t\mid x_{\notin\mathcal{M}})$$

但真实文本里相邻的被遮 token 是强相关的（"北`[MASK]` `[MASK]`" 应该是"北京" "时间"）。所以 MLM 永远学不会生成连贯长文本——这是结构性的，不是训练不够。

### 2.3 困惑度与压缩率

困惑度（perplexity）是语言模型最常用的内在指标：

$$\text{PPL}=\exp\left(-\frac{1}{T}\sum_t \log p_\theta(x_t\mid x_{<t})\right)=\exp(\mathcal{L}_{\text{CLM}})$$

它可以直接读成「模型平均在多少个词里犹豫」。换算成信息量（bits per token）：

$$\text{bits/token}=\log_2 \text{PPL}$$

| PPL | bits/token | 直观含义 |
|---|---|---|
| 100 | 6.64 | 早期模型 / 小语料 |
| 20 | 4.32 | 不错的 1B 级模型 |
| 10 | 3.32 | 很强的 7B+ 模型 |
| 5 | 2.32 | 接近数据本身的熵 |

注意 PPL **只在同一分词器、同一数据集上可比**。换分词器后词表变了，"每 token" 的分母就变了——比较不同模型时要换算成 bits per **byte**（BPB）：

$$\text{BPB}=\frac{\text{总 NLL (nats)}}{\ln 2\times\text{字节数}}$$

BPB 与分词方式无关，是跨模型比较的正确口径。

## 3. 伪代码实现

参见 [`pseudocode/pretrain-finetune/mlm_pretraining.md`](../../pseudocode/pretrain-finetune/mlm_pretraining.md)（含 80/10/10 替换、只对被遮位置计损、动态掩码）。

实战代码：[`code/04-pretrain-finetune/mlm_pretrain_demo.py`](../../code/04-pretrain-finetune/mlm_pretrain_demo.py)（NumPy 从零实现 tiny MLM，在 40 句小语料上把 PPL 从 200+ 降到个位数，并对比 80/10/10 与「纯 `[MASK]`」的差异）。

## 4. 关键细节与调优

- **因果掩码必须在 softmax 之前加 $-\infty$**，不是之后乘 0。乘 0 会破坏 softmax 的归一化（分母仍包含被屏蔽项，但分子为 0，结果虽然也对，但要用 `-1e9` 而不是 `-inf` 才能避免 NaN）。
- **logits 缩放**：注意力里 $QK^\top/\sqrt{d_k}$ 的 $\sqrt{d_k}$ 不能省；输出层若做大规模词表 softmax，还要考虑 **z-loss** $10^{-4}\cdot\log^2 Z$ 抑制 logit 漂移（PaLM 的做法，对 bf16 训练稳定性帮助明显）。
- **动态掩码 vs 静态掩码**：每个 epoch 重新采样掩码位置（RoBERTa）比一次性固定（原始 BERT）效果好，相当于免费的数据增强。
- **不要 masking 特殊 token**：`[CLS]`、`[SEP]`、`<|endoftext|>` 被遮住会破坏序列结构，采样时要排除。
- **整词掩码（WWM）**：中文按字遮会让任务过于简单（"机`[MASK]`学习" 一眼能猜），按词遮（"`[MASK]`学习"）难度更真实，通常能提升 1~2 个点。
- **CLM 的首 token 损失要跳过**：$x_1$ 没有上文，$p(x_1\mid\varnothing)$ 没有信息量，标准实现里 `shift_labels` 会把第一位丢掉。
- **训练 loss 的解读要小心**：CLM 的 loss 天然比 MLM 高（预测更难），不能跨目标函数直接比数值。

## 5. 实战案例

- [`mlm_pretrain_demo.py`](../../code/04-pretrain-finetune/mlm_pretrain_demo.py)：40 句中文小语料、词表 60 左右，手写 embedding + 单层自注意力 + MLM head。训练 200 步后能正确填出「今天天气真`[MASK]`」→「好」，并打印 80/10/10 与纯 `[MASK]` 策略在下游完形填空上的准确率差异。

## 6. 扩展阅读

- Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers* (2019) — MLM + NSP，15% / 80-10-10 的出处。
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2, 2019) — CLM 路线的奠基作。
- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5, 2020) — span corruption 与系统性消融。
- Liu et al., *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (2019) — 动态掩码、去掉 NSP、更大 batch 的收益。
- Tay et al., *UL2: Unifying Language Learning Paradigms* (2022) — 多目标混训（Mixture-of-Denoisers）。
