# 优化器与学习率（Optimizers）

## 1. 核心概念

反向传播给出梯度，优化器决定**怎么用这个梯度走一步**。所有优化器都在解同一个问题：

$$\theta_{t+1}=\theta_t-\eta\cdot u_t$$

差别只在「更新方向 $u_t$ 怎么算」：

| 优化器 | $u_t$ 的思想 | 一句话 |
|---|---|---|
| SGD | $u_t=g_t$ | 老老实实沿梯度走 |
| Momentum | 累积历史梯度 | 有惯性，能冲过小坑、抑制震荡 |
| RMSProp | 按各维梯度历史幅度缩放 | 陡的方向走小步，平的方向走大步 |
| Adam | Momentum + RMSProp + 偏差修正 | 目前最常用的默认选择 |
| AdamW | Adam + **解耦**权重衰减 | 修正 Adam 与 L2 不等价的问题 |

要点：**优化器不改变模型表达能力，只改变收敛路径**。同一模型换优化器，最终精度可能差几个点，但更多时候差的是「能不能训起来」。

## 2. 数学原理

**SGD with Momentum**（$\beta\approx0.9$）：

$$m_t=\beta m_{t-1}+g_t,\qquad \theta_{t+1}=\theta_t-\eta\,m_t$$

$m_t$ 是梯度的指数滑动平均，等效于对噪声做低通滤波；在「峡谷形」损失面上，垂直于峡谷方向的分量因符号交替而相互抵消，沿峡谷方向的分量被累积 → 收敛更快。

**RMSProp**（$\beta_2\approx0.999$）：

$$v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,\qquad \theta_{t+1}=\theta_t-\eta\frac{g_t}{\sqrt{v_t}+\epsilon}$$

逐维缩放后，各维的**有效步长**约为 $\eta$，与梯度量级无关——这就是它对尺度差异大的参数（embedding vs bias）特别友好的原因。

**Adam** 把两者合并，并修正零初始化带来的偏差：

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$
$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t},\quad \theta_{t+1}=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

偏差修正的重要性：$t=1$ 时 $m_1=(1-\beta_1)g=0.1g$、$v_1=(1-\beta_2)g^2=10^{-3}g^2$。若直接相除，第一步是 $\eta\cdot\frac{0.1g}{\sqrt{10^{-3}}\,|g|}\approx3.16\,\eta$ ——**方向对但步子大了 3 倍多**（因为 $\beta_2$ 更接近 1，$v$ 被低估得更严重）。修正后第一步恰好是 $\eta\cdot\text{sign}(g)$，与梯度量级无关。这也是 Adam 前期需要 warmup 配合的原因之一。

**AdamW 的关键差异**：L2 正则加在梯度上是 $g+\lambda\theta$，经 Adam 的自适应缩放后，衰减强度被 $1/\sqrt{\hat v}$ 调制，**不再等价于权重衰减**。AdamW 把衰减从梯度里拿出来直接作用在参数上：

$$\theta_{t+1}=\theta_t-\eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_t\right)$$

这才是「权重衰减」的原意，也是 Transformer 类模型普遍用 AdamW 的原因。

## 3. 伪代码实现

参见 [`pseudocode/deep-learning/optimizers.md`](../../pseudocode/deep-learning/optimizers.md)。

实战代码：[`code/02-deep-learning/optimizers_demo.py`](../../code/02-deep-learning/optimizers_demo.py)（五个优化器同一初始化对比收敛，含 warmup + cosine 调度）。

## 4. 关键细节与调优

- **默认超参够用**：$\beta_1=0.9$、$\beta_2=0.999$、$\epsilon=10^{-8}$。真正要调的是学习率。
- **学习率是最重要的超参**：太大发散（loss 震荡/NaN），太小收敛慢且易陷平台。先用 lr range test 扫一遍，再取峰值前 1/10 左右。
- **warmup 对 Transformer 几乎是必需**：前几百/几千步线性升温，避免早期梯度噪声把参数带偏（尤其配合 Adam 的二阶估计尚未稳定时）。
- **调度策略**：cosine 退火（平滑收尾）、step decay（阶梯下降）、plateau（按验证集不动就降）。cosine + warmup 是当前默认组合。
- **大批量要调大 lr**：linear scaling rule（batch ×k → lr ×k）+ 短 warmup，否则大 batch 收敛反而更慢。
- **Adam 的泛化争议**：部分视觉任务上 SGD+Momentum 的最终精度略高，Adam 收敛快但可能落在更尖的极小值。工程折中：Adam 快速起步，后期切 SGD 或加大 weight decay。
- **weight decay 与 lr 耦合**：调 lr 时衰减强度随之变化；需要解耦就用 AdamW 或显式设 `weight_decay / lr`。
- **梯度裁剪放在优化器之前**：先裁剪再更新，顺序反了等于没裁。

## 5. 实战案例

- [`optimizers_demo.py`](../../code/02-deep-learning/optimizers_demo.py)：同一 MLP、同一初始化、同一数据，分别用 SGD / Momentum / RMSProp / Adam / AdamW 训练，打印最终 loss 与测试准确率；另附 `cosine_with_warmup()` 调度曲线数值。

## 6. 扩展阅读

- Kingma & Ba, *Adam: A Method for Stochastic Optimization* (2014) — 原始论文，偏差修正的推导。
- Loshchilov & Hutter, *Decoupled Weight Decay Regularization* (2017/2019) — AdamW 与「L2≠weight decay」的证明。
- Ruder, *An overview of gradient descent optimization algorithms* — 各种变体的统一视角。
- Loshchilov & Hutter, *SGDR: Cosine Annealing with Warm Restarts* (2016) — cosine 调度。
