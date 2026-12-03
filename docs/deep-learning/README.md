# 深度学习基础

> 状态：✅ 已完成（反向传播 / CNN / RNN / 优化器 / 正则化 五篇 + 配套伪代码与 NumPy 实战）

本模块只用 NumPy 讲透深度学习的五个承重件：梯度怎么来、卷积怎么省参数、循环怎么记历史、优化器怎么走、正则怎么防过拟合。全部代码不依赖 PyTorch/TensorFlow，每层梯度都用中心差分校验过。

## 文档索引

| 文档 | 核心内容 | 对应伪代码 / 实战 |
|---|---|---|
| [backpropagation.md](backpropagation.md) | 计算图、链式法则、VJP、softmax-CE 合并求导、梯度检查 | [伪代码](../../pseudocode/deep-learning/backpropagation.md) · [实战](../../code/02-deep-learning/mlp_from_scratch.py) |
| [cnn.md](cnn.md) | 局部连接与权值共享、输出尺寸、参数量、感受野递推、im2col | [伪代码](../../pseudocode/deep-learning/cnn.md) · [实战](../../code/02-deep-learning/cnn_from_scratch.py) |
| [rnn.md](rnn.md) | 隐状态、BPTT、$\rho^T$ 梯度消失/爆炸、LSTM 加法路径 | [伪代码](../../pseudocode/deep-learning/rnn.md) · [实战](../../code/02-deep-learning/rnn_from_scratch.py) |
| [optimizers.md](optimizers.md) | SGD / Momentum / RMSProp / Adam 偏差修正 / AdamW 解耦衰减、warmup+cosine | [伪代码](../../pseudocode/deep-learning/optimizers.md) · [实战](../../code/02-deep-learning/optimizers_demo.py) |
| [regularization.md](regularization.md) | L2=高斯 MAP、Dropout 期望一致、BN、早停、泛化间隙 | [伪代码](../../pseudocode/deep-learning/regularization.md) · [实战](../../code/02-deep-learning/regularization_demo.py) |

## 推荐阅读顺序

1. 反向传播（一切训练的地基，务必能手推一层）
2. 优化器与正则化（让训练真正收敛、真正泛化）
3. CNN（空间结构的先验）
4. RNN（序列结构的先验，以及它为什么难训）

## 实战脚本

| 脚本 | 内容 | 关键验证 |
|---|---|---|
| [`mlp_from_scratch.py`](../../code/02-deep-learning/mlp_from_scratch.py) | `MLP` 前向/反向、He 初始化、L2、Dropout | 逐层梯度相对误差 ~1e-10 |
| [`optimizers_demo.py`](../../code/02-deep-learning/optimizers_demo.py) | 五种优化器 + warmup/cosine 调度 | Adam 首步 ≈ lr（偏差修正） |
| [`cnn_from_scratch.py`](../../code/02-deep-learning/cnn_from_scratch.py) | im2col 卷积 + 反向、最大池化、TinyCNN | 卷积梯度校验、竖条/横条 100% |
| [`rnn_from_scratch.py`](../../code/02-deep-learning/rnn_from_scratch.py) | Vanilla RNN、BPTT、梯度裁剪 | $\|\partial h_T/\partial h_0\|$ 随 T 衰减 |
| [`regularization_demo.py`](../../code/02-deep-learning/regularization_demo.py) | L2 / Dropout / 早停 对照 | 间隙 0.32 → 0.19 |

## 尚未覆盖（后续扩展）

- BatchNorm / LayerNorm 的手写实现与反向
- LSTM / GRU 门控的完整推导与实现
- 残差网络、注意力与深度网络的初始化理论

> 前置：[传统机器学习](../traditional-ml/) · 后续：[Transformer 架构](../transformer/) · [预训练与微调](../pretrain-finetune/)

每篇请遵循 [`../traditional-ml/_template.md`](../traditional-ml/_template.md) 六段模板。
