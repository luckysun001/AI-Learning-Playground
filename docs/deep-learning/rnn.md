# 循环神经网络（RNN）

## 1. 核心概念

前面的 MLP、CNN 都假设样本之间独立。但文本、语音、时序数据的每个位置都与上下文相关，且**长度可变**。RNN 的做法是加一个在时间上传递的**隐状态** $h_t$：

$$h_t=f(h_{t-1}, x_t)$$

同一个 $f$（同一组参数）在每个时间步复用，于是：
- 参数量与序列长度无关（处理 10 个词和 1000 个词用同一套权重）；
- 隐状态是「到目前为止读到的东西」的压缩表示；
- 天然支持变长输入。

代价是**必须串行计算**（$h_t$ 依赖 $h_{t-1}$），无法像卷积那样并行整段——这正是 Transformer 取代 RNN 成为主流的核心原因，不是因为 RNN 表达力不够。

## 2. 数学原理

最朴素的 Elman RNN：

$$h_t=\tanh\!\left(W_{hh}h_{t-1}+W_{xh}x_t+b_h\right),\qquad y_t=W_{hy}h_t+b_y$$

**BPTT（沿时间反向传播）** 对损失 $L=\sum_t L_t$ 求 $\partial L/\partial W_{hh}$，需要连乘每个时间步的隐状态雅可比：

$$\frac{\partial L}{\partial W_{hh}}=\sum_{t}\sum_{k\le t}\delta_t\,h_{k-1}^{\top},\qquad \delta_k=\left(\delta_{k+1}W_{hh}^{\top}\right)\odot\tanh'(\cdot)$$

关键在于这条连乘链：

$$\frac{\partial h_t}{\partial h_k}=\prod_{i=k+1}^{t}\frac{\partial h_i}{\partial h_{i-1}}\approx\prod W_{hh}^{\top}\text{diag}\big(\tanh'\big)$$

- 若谱半径 $\rho(W_{hh})<1$，连乘指数衰减 → **梯度消失**，长距离依赖学不到；
- 若 $\rho>1$，连乘指数爆炸 → **梯度爆炸**，训练发散（表现为 loss 变 NaN）。

LSTM 用**门控 + 加法路径**破解这个连乘：细胞状态

$$c_t=f_t\odot c_{t-1}+i_t\odot \tilde c_t$$

对 $c_{t-1}$ 的偏导是 $f_t$（一个逐元素的门），而不是矩阵连乘；$f_t\approx1$ 时梯度可以近乎无损地穿过很多步。这就是 LSTM 能记住几百步而朴素 RNN 只能记住十几步的数学原因。GRU 把三门简化为两门（重置/更新），效果接近、参数更少。

## 3. 伪代码实现

参见 [`pseudocode/deep-learning/rnn.md`](../../pseudocode/deep-learning/rnn.md)。

实战代码：[`code/02-deep-learning/rnn_from_scratch.py`](../../code/02-deep-learning/rnn_from_scratch.py)（NumPy 实现 forward + BPTT + 梯度裁剪，含梯度校验与「梯度范数随序列长度衰减」实测）。

## 4. 关键细节与调优

- **梯度裁剪是必需品**：按全局范数裁剪（$\|g\|\le c$，常用 $c=1\sim5$），比逐元素裁剪更能保持方向。这是防 NaN 最便宜的一招。
- **正交初始化**：$W_{hh}$ 用正交矩阵初始化（谱半径为 1），显著延缓梯度消失；全零/高斯初始化在长序列上几乎学不动。
- **truncated BPTT**：序列太长时按窗口截断回传（如每 64 步），牺牲超长依赖换取显存与稳定。
- **padding 与 packing**：batch 内变长序列要按长度排序 + `pack_padded_sequence`，否则 pad 位置会污染隐状态（尤其影响最后一步的汇总）。
- **双向只在「整段可见」时可用**：分类/标注可以用 BiRNN，自回归生成不行（会看到未来）。
- **`tanh` 而非 ReLU**：隐状态需要 bounded，ReLU 会让 $h_t$ 无界增长导致数值爆炸。
- **推理与训练不一致**：训练时用 teacher forcing（喂真实上一 token），推理时喂自己的预测，误差会累积 → scheduled sampling 或直接用更稳的架构。
- **别忘了基线**：短序列上，池化 + MLP 或简单统计特征常常不输 RNN，先跑基线再上复杂模型。

## 5. 实战案例

- [`rnn_from_scratch.py`](../../code/02-deep-learning/rnn_from_scratch.py)：`VanillaRNN` 手写 forward/BPTT，在「记住序列第一个 token」任务上训练；同时打印不同序列长度下的梯度范数，直观看到 $\rho^T$ 式衰减，并用 `clip_grads` 抑制爆炸。

## 6. 扩展阅读

- Elman, *Finding Structure in Time* (1990) — 简单循环网络的原型。
- Hochreiter & Schmidhuber, *Long Short-Term Memory* (1997) — 门控与常数误差流。
- Cho et al., *GRU* (2014) — 简化门控，性价比之选。
- Pascanu, Mikolov & Bengio, *On the Difficulty of Training Recurrent Neural Networks* (2013) — 梯度消失/爆炸的分析与裁剪方案。
