# 数据工程与缩放定律（Data & Scaling Laws）

## 1. 核心概念

预训练的效果排序，粗略地说是：**数据质量 > 数据数量 > 模型规模 > 超参**。

这有点反直觉——大家习惯讨论「多少 B 参数」，但同规模模型换个数据配方，下游能力可以差出一代。这一篇讲三件事：

1. **数据怎么洗**：过滤、去重、配比；
2. **算力怎么分**：给定 FLOPs 预算，模型多大、数据多少；
3. **收益怎么估**：scaling law 的形式与外推边界。

## 2. 数学原理

### 2.1 训练算力估算

对参数量 $N$（不含 embedding）、训练 token 数 $D$，前向 FLOPs ≈ $2ND$（每个参数每个 token 一次乘加），反向 ≈ 2 倍前向，合计：

$$C\approx 6ND$$

这个公式好用到离谱。举例：7B 模型训 2T token → $6\times7\times10^9\times2\times10^{12}\approx8.4\times10^{22}$ FLOPs。按 A100 实测 300 TFLOPS（bf16，MFU≈40%）算，约需 $2.8\times10^{8}$ 秒·卡 ≈ **3200 A100-天**。

反过来也能做容量规划：你有 8 张卡跑 30 天 → $8\times30\times86400\times3\times10^{14}\approx6\times10^{21}$ FLOPs → 用 $N=D/20$ 反解，大约能训 1.7B 参数 / 34B token。

### 2.2 Chinchilla 计算最优

给定固定 $C$，最小化损失 $\mathcal{L}(N,D)$ 的分配问题。Chinchilla（Hoffmann et al., 2022）拟合出的经验形式是：

$$\mathcal{L}(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}$$

其中 $E$ 是数据本身的熵（不可约损失），$A/N^\alpha$ 是不可约的**模型容量**项，$B/D^\beta$ 是**数据不足**项。Chinchilla 拟合值：$E\approx1.69$、$A\approx406.4$、$B\approx410.7$、$\alpha\approx0.34$、$\beta\approx0.28$。

把 $D=C/(6N)$ 代入并对 $N$ 求极值，得到：

$$N_{\text{opt}}\propto C^{\frac{\beta}{\alpha+\beta}},\qquad D_{\text{opt}}\propto C^{\frac{\alpha}{\alpha+\beta}}$$

$\alpha\approx0.34,\ \beta\approx0.28$ 时指数约 0.45 / 0.55——**两者几乎同速增长**，所以最优配比落在同一个量级，且随算力缓慢上升：

$$\frac{D_{\text{opt}}}{N_{\text{opt}}}\propto C^{\frac{\alpha-\beta}{\alpha+\beta}}=C^{0.097}$$

代入 Chinchilla 的拟合参数，$C=10^{23}$ 时 $D/N\approx76$；到 $10^{24}$ 约 96。

> **一个常被误传的点：「20 tokens/param」不是这个公式的解。**
>
> 用论文 Table A3 的参数外推，在与 Chinchilla 相同的算力（$5.9\times10^{23}$ FLOPs）下，公式给出的最优是**约 33B 模型 + 3T token**（$D/N\approx89$）；而论文实际训练的是 **70B + 1.4T**（$D/N=20$）——模型比公式解大三倍。两者不一致是真实存在的：
>
> - **20 是「论文实际训出来的那个点」，是工程取值**，叠加了数据可得量、推理成本、训练稳定性等公式没建模的因素；
> - 公式解对 $\alpha,\beta$ 极端敏感：$\alpha=0.34,\beta=0.34$ 时 $D/N\to1$，$\alpha=0.38,\beta=0.26$ 时 $D/N>4000$；
> - 所以它的正确用法是**做相对比较**（这个预算下该偏大还是偏小），而不是背一个常数。
>
> 详见 [`scaling_law_fit.py`](../../code/04-pretrain-finetune/scaling_law_fit.py) 的敏感性实验。

不过无论取哪个数，GPT-3（175B / 300B token，1.7 tokens/param）在这把尺子下都是**严重训练不足**的。

### 2.3 为什么实践中远超 20

Chinchilla 优化的是「**训练算力**固定时的最优」。但真实部署里，推理成本会随模型规模线性增长、随调用量无限累积，而训练是一次性的。于是优化目标变成了「**总拥有成本**」：

$$\min_N\ \underbrace{C_{\text{train}}(N)}_{\propto ND}+\underbrace{C_{\text{infer}}(N)\cdot Q}_{\text{调用量 }Q\text{ 次}}$$

$Q$ 很大时，宁可用小模型 + 训更多 token。LLaMA 系列就是这个思路：7B 训 1T（143 tokens/param）、13B 训 1T，Llama-2 7B 训 2T（**285 tokens/param**），远超 Chinchilla 最优点。代价是训练更贵，收益是推理便宜且同参数量下更强。

一句话记法：**Chinchilla 是「训练预算固定」的答案，不是「效果最好」的答案。**

### 2.4 数据重复的收益递减

同一份数据训多个 epoch，第 $k$ 个 epoch 的有效数据量近似按幂律衰减。Muennighoff et al. (2023) 给出的修正：重复 $R$ 次后的等效数据量

$$D_{\text{eff}}\approx D\left(1+\frac{R-1}{1+\gamma R}\right)^{-1}$$

实践结论：**最多 4 个 epoch**，再往后边际收益接近于零，而且会加剧记忆化（模型开始逐字复述训练集，评测集上出现污染）。

### 2.5 数据配比：温度采样

多来源数据（网页 / 代码 / 论文 / 百科）不能按自然比例混——网页占 90%，但代码和数学的token 效率高得多。

常用做法是**温度采样**：设来源 $i$ 的自然占比 $p_i$，采样概率

$$q_i=\frac{p_i^{1/T}}{\sum_j p_j^{1/T}}$$

- $T=1$：按自然比例（不重采样）
- $T>1$：**上采样**低占比高质量源（代码、数学）
- $T\to\infty$：均匀

$T\approx2$ 是常见取值。注意上采样会导致小语料被重复多轮，所以配比和 epoch 数要一起算。

## 3. 伪代码实现

参见 [`pseudocode/pretrain-finetune/data_pipeline.md`](../../pseudocode/pretrain-finetune/data_pipeline.md)（质量过滤 → 精确/近似去重 → 温度配比 → 分词打包）。

实战代码：[`code/04-pretrain-finetune/scaling_law_fit.py`](../../code/04-pretrain-finetune/scaling_law_fit.py)（用合成 loss 曲面拟合 Chinchilla 形式，反解最优 $N,D$，并验证「固定 $C$ 时 $D/N\approx20$」，再演示推理成本主导时最优配比如何偏移）。

## 4. 关键细节与调优

- **去重的收益常被低估**：重复样本会让模型把「记住」当成「学会」。精确去重（哈希整段）+ 近似去重（MinHash-LSH，Jaccard > 0.8）都要做；跨数据集去重还能减少评测污染。
- **质量过滤宁严勿宽**：长度 < 50 token、符号/数字占比过高、重复 n-gram 比例 > 30%、语言置信度低的文档直接丢。丢掉 70% 的原始网页是正常操作。
- **分类器过滤要用小模型**：训一个轻量分类器（正例=维基/书籍，负例=随机网页）打质量分，比手写规则泛化好得多，但注意别把特定风格（如口语化技术博客）全滤掉，会造成分布偏斜。
- **PII 与合规**：邮箱、电话、身份证号必须清洗，这既是合规要求，也能减少模型复述隐私。
- **不要用评测集做去重之外的任何事**：哪怕只是「看一眼」测试集样本，也容易在配比上产生无意识泄漏。
- **分词器要和数据一起定**：词表在目标语言/领域上训练，压缩率（bytes/token）差 20% 就意味着同样的算力少训 20% 的有效内容。中文场景尤其要注意词表里中文字符的覆盖。
- **loss 突刺（spike）多半是数据问题**：训练中 loss 突然飙升，先查那批数据有没有乱码/超长重复，再考虑调小 lr 或加梯度裁剪。
- **scaling law 的外推有边界**：拟合参数是在特定数据分布、特定架构上得到的，跨分布（比如加了大量代码）后指数会变。用它做**相对**规划可以，做**绝对**承诺不行。

## 5. 实战案例

- [`scaling_law_fit.py`](../../code/04-pretrain-finetune/scaling_law_fit.py)：
  1. 用 Chinchilla 参数生成「(N, D) → loss」的观测点；
  2. 只给 12 个观测点，用对数空间最小二乘拟合出 $\alpha,\beta$；
  3. 在固定 $C=6ND$ 下网格搜索最优 $N$，验证 $D/N\approx20$；
  4. 加入推理成本项后重算，展示最优配比向右（更多 token、更小模型）偏移。

## 6. 扩展阅读

- Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla, 2022) — 三个估计方法 + 400+ 模型实证。
- Kaplan et al., *Scaling Laws for Neural Language Models* (2020) — 最早的幂律形式（配比结论后被 Chinchilla 修正）。
- Muennighoff et al., *Scaling Data-Constrained Language Models* (2023) — 重复 epoch 的收益衰减公式。
- Lee et al., *Deduplicating Training Data Makes Language Models Better* (2021) — 去重与记忆化的因果证据。
- Touvron et al., *LLaMA 2* (2023) — 2T token 训练 7B 的工程取舍。
