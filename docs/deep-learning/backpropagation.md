# 反向传播（Backpropagation）

## 1. 核心概念

神经网络训练只有两步：**前向**算出预测与损失，**反向**算出「每个参数该往哪调、调多少」。反向传播不是新算法，它就是**链式法则在大规模计算图上的高效实现**。

关键在于「高效」二字。若用数值差分逐参数试探，参数量 $P$ 的网络每步需要 $2P$ 次前向，百万参数就是两百万次；反向传播只需**约一次前向的代价**（精确说是 $\approx 2\times$）就能拿到全部 $P$ 个梯度。这是深度学习能落地的根本原因。

```
前向：x ──W1──▶ z1 ──ReLU──▶ a1 ──W2──▶ logits ──softmax/CE──▶ loss
反向：∂loss/∂W2 ◀── ∂loss/∂z1 ◀── ∂loss/∂a1 ◀── ∂loss/∂logits ◀── 1
```

要点：**前向时必须把中间值（$z_1, a_1$）存下来**，反向要用它们算局部导数。因此显存占用 ≈ 激活值总量，这是训练比推理吃显存的主要原因。

## 2. 数学原理

链式法则对复合函数 $\mathcal{L}=f_n(f_{n-1}(\cdots f_1(x)))$：

$$\frac{\partial \mathcal{L}}{\partial x}=\frac{\partial f_n}{\partial f_{n-1}}\cdot\frac{\partial f_{n-1}}{\partial f_{n-2}}\cdots\frac{\partial f_1}{\partial x}$$

反向传播按**从后往前**的顺序计算，每步只算「局部雅可比 × 上游梯度」——这叫向量-雅可比积（VJP），避免显式构造巨大的雅可比矩阵：

$$\delta^{(l)}=\underbrace{\frac{\partial \mathcal{L}}{\partial z^{(l)}}}_{\text{上游}}=\left(\delta^{(l+1)}{W^{(l+1)}}^{\top}\right)\odot \sigma'\!\left(z^{(l)}\right),\qquad \frac{\partial \mathcal{L}}{\partial W^{(l)}}=a^{(l-1)\top}\delta^{(l)}$$

以两层 MLP + softmax 交叉熵为例，整套公式只有三行：

1. $\delta^{out}=\hat y-y$（softmax 与交叉熵的导数恰好抵消，这是工程上偏爱这对组合的原因）
2. $\delta^{hid}=\left(\delta^{out}W_2^\top\right)\odot\mathbb{1}[z_1>0]$
3. $\nabla W_1=a_0^\top\delta^{hid},\quad \nabla b_l=\sum_i\delta^{(l)}_i$

复杂度：前向 $O(\text{FLOPs})$，反向 $\approx 2\times$ 前向；显存 $O(\sum_l \text{batch}\cdot n_l)$。

## 3. 伪代码实现

参见 [`pseudocode/deep-learning/backpropagation.md`](../../pseudocode/deep-learning/backpropagation.md)。

实战代码：[`code/02-deep-learning/mlp_from_scratch.py`](../../code/02-deep-learning/mlp_from_scratch.py)（NumPy 手写前向/反向 + 有限差分梯度校验）。

## 4. 关键细节与调优

- **梯度检查（gradient check）是必做项**：用中心差分 $(\mathcal{L}(\theta+\epsilon)-\mathcal{L}(\theta-\epsilon))/2\epsilon$ 对比解析梯度，指标用**相对误差** $\frac{|g_a-g_n|}{\max(1,|g_a|+|g_n|)}$，阈值 $10^{-7}$（float64）。用 float32 做检查会因精度噪声误报。
- **数值稳定靠合并算子**：`softmax → log → NLL` 分开实现会在 $\hat y\to0$ 时溢出/下溢；合并成 `logsumexp` 形式（先减行最大值）即可稳定。
- **ReLU 死亡**：学习率过大时大量神经元恒为负、梯度永久为 0。缓解：He 初始化、减小 lr、换 LeakyReLU/GELU。
- **初始化决定能否训练**：全零初始化会让同层神经元完全对称（永远学出相同特征）。用 Xavier（tanh）或 He（ReLU）：$W\sim\mathcal{N}(0, 2/n_{in})$。
- **批大小与梯度噪声**：小批量梯度是真实梯度的有噪估计，噪声本身有正则作用；batch 增大时通常要按比例提高学习率。
- **原地操作（in-place）会破坏反向所需的值**：`relu(x, inplace=True)` 后再用 `x` 算梯度就错了；框架里靠 autograd 图保护，手写时必须自己留副本。
- **不要手推全部公式**：现代做法是写前向 + 用自动微分；但至少要能手推一层，否则无法定位「损失不降」是公式错还是超参错。

## 5. 实战案例

- [`mlp_from_scratch.py`](../../code/02-deep-learning/mlp_from_scratch.py)：`MLP` 类实现 Linear/ReLU/Softmax-CE 的前向与反向，`gradient_check()` 用中心差分校验每一层，再在双月数据上训练到 95%+ 准确率。
- [`optimizers_demo.py`](../../code/02-deep-learning/optimizers_demo.py)：同一份梯度，换不同优化器看收敛差异。

## 6. 扩展阅读

- Rumelhart, Hinton & Williams, *Learning representations by back-propagating errors* (1986) — 反向传播的奠基论文。
- Goodfellow, Bengio & Courville, *Deep Learning* 第 6 章 — 计算图与前向/反向的严格表述。
- CS231n, *Backpropagation, Intuitions* — 用「梯度是上游传回的值乘局部导数」的直觉讲法，最适合入门。
