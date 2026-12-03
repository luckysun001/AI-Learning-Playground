# 小样本学习

## 1. 核心概念

**$N$-way $K$-shot**：从 $N$ 个类别各取 $K$ 个带标签样本（support set），让模型对同批类别的新样本（query set）分类。$K$ 通常是 1 或 5，$N$ 是 5 或 20。

人类看一眼就能认出新类别，模型不行——因为它不是「不会分类」，而是**没见过这个类别的特征分布**。所以小样本学习的核心不是「少数据也能训练」，而是**把一个任务拆成很多个小任务，学会「怎么从几个样本里快速学会一个类别」**。

三条主要路线：

| 路线 | 代表 | 核心思想 |
|---|---|---|
| **度量学习** | 匹配网络、原型网络、关系网络 | 学一个好的嵌入空间，分类 = 找最近的类中心 |
| **优化式元学习** | MAML、Reptile | 学一个「几步梯度就能适配新任务」的初始化 |
| **数据增强 / 生成** | 特征幻化、扩散生成 | 用先验补出更多样本 |

## 2. 数学原理

**原型网络（Prototypical Network）**。每个类别的原型是 support 样本嵌入的均值：

$$c_k=\frac{1}{|S_k|}\sum_{(x_i,y_i)\in S_k}f_\phi(x_i)$$

query 的分类概率是「到各原型的负距离」的 softmax：

$$p(y=k\mid x)=\frac{\exp\big(-d\big(f_\phi(x),c_k\big)\big)}{\sum_{k'}\exp\big(-d\big(f_\phi(x),c_{k'}\big)\big)}$$

训练目标是最小化 query 上的负对数似然。这个式子有个漂亮的性质：**当距离取欧氏距离平方且各类方差相同时，它等价于一个各向同性的高斯判别模型**——所以「取均值当原型」不是拍脑袋，而是有生成式解释的。

$K=1$ 时原型就是那唯一的样本，$K$ 增大时原型估计的方差按 $1/K$ 下降。这解释了为什么 1-shot 到 5-shot 提升巨大（49%→68%），而 5-shot 到 10-shot 提升就很小。

**MAML（Model-Agnostic Meta-Learning）**。学一个初始化 $\theta$，使得「在任务 $\mathcal{T}_i$ 上走 $k$ 步梯度」之后表现最好：

$$\theta_i'=\theta-\alpha\nabla_\theta\mathcal{L}_{\mathcal{T}_i}^{\text{support}}(f_\theta)$$

$$\theta\leftarrow\theta-\beta\nabla_\theta\sum_i\mathcal{L}_{\mathcal{T}_i}^{\text{query}}\big(f_{\theta_i'}\big)$$

注意外层梯度要**穿过内层的更新步骤**（二阶导）。这很贵，所以实践中常用**一阶近似（FOMAML）**：把 $\theta_i'$ 处的梯度直接当作对 $\theta$ 的梯度，忽略 $\partial\theta_i'/\partial\theta$ 中的二阶项。原论文报告两者效果接近，但 FOMAML 省掉 Hessian-向量积。

**元训练 vs 元测试必须一致（episodic training）**。训练时也按「$N$-way $K$-shot 采样一个 episode → 用 support 适配 → 在 query 上算损失」的方式做，而不是普通的分批分类。原因是：普通训练的模型优化的是「一次性分对所有类」，而元测试要求「看过 5 个样本后立刻分对新类」，两者目标函数根本不同。**这是小样本学习里最容易做错的一点。**

## 3. 伪代码实现

参见 [`pseudocode/transfer-learning/few_shot.md`](../../pseudocode/transfer-learning/few_shot.md)。

## 4. 关键细节与调优

**先问「特征从哪来」。** Chen 等人 2019 年的「closer look」给整个领域泼了冷水：用**预训练特征 + 简单的线性分类 / 余弦最近邻**，在很多 benchmark 上就能打到甚至超过复杂元学习方法。所以正确顺序是：

1. 有预训练模型 → 先试「冻结特征 + 原型 / 逻辑回归」；
2. 特征不行 → 在**基类**上做自监督或监督预训练，再冻结；
3. 还不够 → 才上元学习。

**类别划分必须严格。** 元训练类与元测试类不能重叠（否则就是普通分类，不是小样本）。常见错误是划分时泄漏：同一张图的不同增强版本分到了两个集合里。

**$K$ 的收益递减，$N$ 的难度递增。** 5-way 比 20-way 容易得多；1→5 shot 提升显著，5→20 shot 提升有限。做对比实验时要固定 $N,K$，并报告**多个 episode 的均值与 95% 置信区间**（通常是 600~10000 个 episode），单次结果噪声极大。

**原型法隐含「各类同方差」假设**，类别内方差差异大时会失效（细粒度识别常见）。改进：换成马氏距离（估计类内协方差）、或 TADAM 那种「任务条件化的度量缩放」。

**跨域小样本（cross-domain few-shot）才是真实场景。** 元训练用 ImageNet 类、元测试用医学影像类——这时预训练特征的优势会大幅缩水，元学习方法的脆弱性暴露无遗。benchmark 上的高分很大程度来自「元测试类和元训练类同域」这个不真实假设。

**别忘了简单而强的 baseline**：把 support + query 特征一起做**转导式**推理（如 Sinkhorn 做最优传输、或简单的标签传播），往往能白捡几个点，因为 query 的分布信息被用上了。

## 5. 实战案例

- [`prototypical_network.py`](../../code/05-transfer-learning/prototypical_network.py)：20 类，15 类元训练 / 5 类元测试（严格不相交）。特征前 3 维是真信号、后 5 维是 σ=2.0 的纯噪声，所以原始欧氏距离被噪声主导。
- [`maml_from_scratch.py`](../../code/05-transfer-learning/maml_from_scratch.py)：正弦函数任务族（$y=a\sin(x+b)$），实现一阶 MAML，与「从零训练」「多任务预训练」对比。

**原型网络（300 个 episode，5-way，±95% 置信区间）**：

| 设定 | 原始特征 + 原型 | 学习嵌入 + 原型 | 岭回归 |
|---|---|---|---|
| 1-shot | 0.275 | **0.476** | 0.276 |
| 5-shot | 0.343 | **0.524** | 0.509 |
| 10-shot | 0.367 | 0.528 | **0.539** |

- 原始特征上的原型法几乎等于瞎猜（0.275 vs 0.20），因为 5 个噪声维度的方差（4.0）压过了 3 个信号维度。episodic 训练学到的本质是**维度加权**。
- 1→5 shot 提升 +0.048，5→10 只 +0.004：原型估计的方差按 $1/K$ 下降，收益递减。
- 岭回归到 10-shot 反超原型（0.539 vs 0.528）——「小样本要用度量而不是分类器」只在 $K$ 很小时成立。

**MAML（40 个新任务，10 个 support 点，内层 5 步 SGD）**：

| 初始化 | 适配前 MSE | 5 步后 MSE |
|---|---|---|
| 随机 | 5.52 | 3.86 |
| 多任务预训练 | 4.12 | 3.99 |
| FOMAML | 4.17 | **1.73** |

三者的**适配前**误差几乎一样（4.12 / 4.17），但 5 步之后差一倍——这正是元学习与外层预训练的本质区别：MAML 的目标函数里包含了「内层更新」这一步，它优化的不是「平均表现」，而是「几步梯度内能达到多好」。

## 6. 扩展阅读

- Snell et al., *Prototypical Networks for Few-shot Learning* (2017) — 原型网络，本文公式出处。
- Finn et al., *Model-Agnostic Meta-Learning* (2017) — MAML 与一阶近似。
- Vinyals et al., *Matching Networks for One Shot Learning* (2016) — 首次把 episodic 训练讲清楚。
- Chen et al., *A Closer Look at Few-shot Classification* (2019) — 揭露 baseline 被低估，跨域设定。
- Nichol et al., *On First-Order Meta-Learning Algorithms* (2018) — Reptile，以及 FOMAML 与二阶 MAML 的关系分析。
