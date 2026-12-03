# 正则化与泛化（Regularization）

## 1. 核心概念

深度网络参数量往往远超样本量，理论上可以完全记住训练集（Zhang et al. 2017 用随机标签也能训练到 100% 训练精度）。所以「训练集表现好」不代表学到了规律，**泛化间隙**（train − test）才是要盯的指标。

正则化的本质是**给模型加约束，让它倾向于更简单/更平滑的解**。常见手段与其真正作用：

| 手段 | 做法 | 作用机制 |
|---|---|---|
| L2 / weight decay | 损失加 $\frac{\lambda}{2}\|w\|^2$ | 参数向 0 收缩，限制有效容量 |
| Dropout | 训练时随机置零神经元 | 类似集成指数级子网络，防共适应 |
| BatchNorm | 按 batch 归一化激活 | 平滑损失面，允许更大 lr |
| 早停 | 验证集不再改善就停 | 在过拟合前截断训练（隐式正则） |
| 数据增强 | 翻转/裁剪/加噪 | 扩大有效数据分布 |
| 标签平滑 | 目标从 1 改为 $1-\epsilon$ | 抑制过度自信，改善校准 |

注意：**BN 严格说不是正则化**，它的主要收益是优化稳定性；把它当正则用，往往在小 batch 上适得其反。

## 2. 数学原理

**L2 = 高斯先验的 MAP**。设 $w\sim\mathcal{N}(0,\tau^2)$，最大后验：

$$\arg\max_w \log p(y\mid x,w)+\log p(w)=\arg\min_w \underbrace{\text{CE}(w)}_{\text{数据项}}+\underbrace{\frac{1}{2\tau^2}\|w\|^2}_{\lambda/2\,\|w\|^2}$$

所以 L2 不是「防止参数大」这么模糊，它等价于**相信参数应当接近 0**。这也解释了为什么它抑制过拟合但会引入偏差。

**Dropout 是子网络集成**。每步随机保留概率 $p$ 的神经元，共 $2^n$ 种子网络；推理时用全部神经元，权重按 $p$ 缩放（inverted dropout：训练时除以 $p$，推理时不动）：

$$\mathbb{E}[\text{out}]_{\text{train}}=\frac{1}{p}\cdot p\cdot w x=wx=\text{out}_{\text{test}}$$

期望一致是它不改推理代码的前提。

**BatchNorm** 对每个通道在 batch 维归一化再仿射：

$$\hat z=\frac{z-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y=\gamma\hat z+\beta$$

它把每层输入分布固定在稳定区间，使损失面对参数尺度不敏感 → 可用更大 lr、对初始化更宽容。

**早停的隐式正则**：训练步数 $t$ 越小，模型离初始化越近，有效假设空间越小。这与 L2 在二次近似下有对应关系（$t$ 类比 $1/\lambda$）。

## 3. 伪代码实现

参见 [`pseudocode/deep-learning/regularization.md`](../../pseudocode/deep-learning/regularization.md)。

实战代码：[`code/02-deep-learning/regularization_demo.py`](../../code/02-deep-learning/regularization_demo.py)（小样本过拟合 → 分别用 L2 / Dropout / 早停，对比泛化间隙）。

## 4. 关键细节与调优

- **先增大数据/增强，再调正则**：数据是最有效的正则。样本量翻倍通常胜过任何超参调优。
- **看验证集，不看训练集**：训练 loss 降、验证 loss 升 = 过拟合开始的信号；早停 `patience` 取 5~20 个 epoch。
- **Dropout 只在训练时开**：推理忘记关会让结果随机且偏低。手写实现必须显式 `training` 开关。
- **Dropout 与 BN 一起用要小心**：BN 的方差估计会被 dropout 的随机性污染，常见做法是把 dropout 放在 BN 之后、或改用其他正则。
- **小 batch 慎用 BN**：batch 太小统计量噪声大，改用 GroupNorm / LayerNorm（Transformer 用 LN）。
- **weight decay 不要加到 bias 和 norm 参数上**：这些参数维度低、约束它们只会增加偏差。
- **标签平滑会降低置信度**：对需要精确概率输出的场景（校准、风控打分）要重新校准。
- **正则过强也是病**：训练精度上不去（欠拟合）时先降正则，别急着加容量。
- **别用测试集调参**：反复看测试集等于把测试集变成验证集，最终指标会乐观偏差。

## 5. 实战案例

- [`regularization_demo.py`](../../code/02-deep-learning/regularization_demo.py)：60 个训练样本 vs 400 个测试样本的双月数据，四组对照（无正则 / L2 / Dropout / 早停）打印 train-test 间隙，直观看到正则把间隙从 20+ 点压到个位数。

## 6. 扩展阅读

- Srivastava et al., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (2014) — inverted dropout 与集成视角。
- Ioffe & Szegedy, *Batch Normalization* (2015) — 归一化层与更大学习率。
- Zhang et al., *Understanding Deep Learning Requires Rethinking Generalization* (2017) — 随机标签也能拟合，说明容量不是泛化的全部解释。
- Goodfellow et al., *Deep Learning* 第 7 章 — 正则化的统一框架（含噪声、半监督、多任务视角）。
