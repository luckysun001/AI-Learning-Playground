# 卷积神经网络（CNN）

## 1. 核心概念

全连接层处理图像有两个致命问题：参数爆炸（$224\times224\times3$ 的图接 1000 维隐层就是 1.5 亿参数）、以及**丢掉了空间结构**（把像素拉平后，相邻关系没了）。

CNN 用两个先验把参数量压下来：

- **局部连接**：一个神经元只看输入的一小块（感受野），因为图像的有用模式（边缘、角点）本身就是局部的；
- **权值共享**：同一个卷积核滑过整张图，同一模式出现在哪里都用同一组参数检测 → **平移等变**（translation equivariance）。

于是「检测竖边缘」这个能力只学一次、全图复用。这就是 CNN 比 MLP 更适合图像的核心理由，而不是「卷积更高级」。

一个卷积层的输出通道数 = 卷积核个数，每个通道对应一种被检测的模式；层数越深，感受野越大，模式越抽象（边缘 → 纹理 → 部件 → 物体）。

## 2. 数学原理

二维离散卷积（深度学习里实际是互相关）：

$$y_{i,j}=\sum_{c=0}^{C_{in}-1}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} x_{c,\,i\cdot s+u-p,\,j\cdot s+v-p}\cdot w_{c,u,v}+b$$

输出空间尺寸：

$$H_{out}=\left\lfloor\frac{H+2p-k}{s}\right\rfloor+1$$

参数量与计算量（单层）：

$$\#\text{params}=k^2\cdot C_{in}\cdot C_{out}+C_{out},\qquad \text{FLOPs}\approx 2\cdot H_{out}W_{out}\cdot\#\text{params}$$

**感受野**递推：第 $l$ 层的有效感受野

$$r_l=r_{l-1}+(k_l-1)\prod_{i<l}s_i$$

这说明堆两个 $3\times3$（stride 1）等价于一个 $5\times5$ 的感受野，但参数是 $2\times9=18$ vs $25$，且多了两次非线性——VGG 用这个观察把大核全换成了 $3\times3$。

**im2col 技巧**：把每个滑动窗口拉成列，卷积就变成一次矩阵乘法 $(C_{out}\times k^2C_{in})\cdot(k^2C_{in}\times N H_{out}W_{out})$，直接吃 GPU 的 GEMM 性能。代价是额外的内存复制（约 $k^2$ 倍），所以工业实现会用 Winograd/FFT 或隐式 GEMM 来折中。

## 3. 伪代码实现

参见 [`pseudocode/deep-learning/cnn.md`](../../pseudocode/deep-learning/cnn.md)。

实战代码：[`code/02-deep-learning/cnn_from_scratch.py`](../../code/02-deep-learning/cnn_from_scratch.py)（`im2col` 实现卷积 + 反向 + 最大池化，含逐层梯度校验）。

## 4. 关键细节与调优

- **padding 决定边界信息**：`same` 卷积（$p=(k-1)/2$）保持尺寸，`valid` 每层缩 $k-1$；深层网络若全用 valid，几百层后特征图就没了。
- **stride 与混叠（aliasing）**：stride>1 直接下采样会丢高频信息，可能让网络对微小位移敏感。现代设计倾向「stride 1 卷积 + 池化」或 antialiased downsampling。
- **1×1 卷积是降维工具**：把 $C_{in}\to C_{out}$ 的通道混合做成逐像素线性层，参数只有 $C_{in}C_{out}$，ResNet 的 bottleneck 靠它省算力。
- **深度可分离卷积**（depthwise + pointwise）把标准卷积的 $k^2C_{in}C_{out}$ 降到 $k^2C_{in}+C_{in}C_{out}$，$3\times3$ 时约省 8~9 倍，MobileNet 系列的基础。
- **BN 放在卷积之后、激活之前**（原论文顺序），且 `bias` 可以省掉——BN 的 $\beta$ 已经承担了偏置。
- **池化的作用在退化**：最大池化提供局部平移不变性与降维，但现代网络常用 stride 卷积替代；全局平均池化（GAP）则几乎完全取代了「大 FC 层」，大幅减参。
- **残差连接解决的是退化而非过拟合**：深层网络训练误差反而更高时，是优化问题；$y=x+F(x)$ 让恒等映射易学，梯度也能沿捷径直传。
- **数据布局与内存**：`NCHW` vs `NHWC` 在不同硬件上性能差异显著，手写实现要固定一种并全程一致。

## 5. 实战案例

- [`cnn_from_scratch.py`](../../code/02-deep-learning/cnn_from_scratch.py)：NumPy 实现 `im2col` 卷积、最大池化（含 argmax 反向）、一个 `conv→relu→pool→fc` 的 TinyCNN，在 8×8 合成「竖条/横条」图像上训练到 100%，并打印各层参数量与感受野。

## 6. 扩展阅读

- LeCun et al., *Gradient-Based Learning Applied to Document Recognition* (1998) — LeNet，CNN 的起点。
- Krizhevsky et al., *AlexNet* (2012) — 深度 CNN + ReLU + Dropout + GPU 训练的分水岭。
- Simonyan & Zisserman, *VGG* (2014) — 全 $3\times3$ 堆叠与感受野分析。
- He et al., *Deep Residual Learning* (2015) — 残差连接，让百层网络可训练。
- CS231n, *Convolutional Networks* — im2col、感受野与参数量的清晰推导。
