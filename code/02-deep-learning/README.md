# 深度学习基础 · 实战代码

> 状态：✅ 已完成（五个 NumPy 脚本 + 29 项离线测试，零框架依赖）

本目录不引入 PyTorch/TensorFlow，用 NumPy 手写全部前向与反向，目的是让「梯度从哪来、参数为什么这么更新」不再被框架藏起来。

| 脚本 | 内容 | 对应文档 |
|---|---|---|
| [mlp_from_scratch.py](mlp_from_scratch.py) | `MLP`：Linear / ReLU / Softmax-CE 前向+反向、He 初始化、L2、Dropout、`gradient_check`、`train` | [backpropagation.md](../../docs/deep-learning/backpropagation.md) |
| [optimizers_demo.py](optimizers_demo.py) | `SGD` / `Momentum` / `RMSProp` / `Adam` / `AdamW`、`cosine_with_warmup` | [optimizers.md](../../docs/deep-learning/optimizers.md) |
| [cnn_from_scratch.py](cnn_from_scratch.py) | `im2col` 卷积、`conv_backward`、`maxpool_forward/backward`、`TinyCNN` | [cnn.md](../../docs/deep-learning/cnn.md) |
| [rnn_from_scratch.py](rnn_from_scratch.py) | `VanillaRNN`、BPTT、`clip_grads`、`bptt_jacobian_norm` | [rnn.md](../../docs/deep-learning/rnn.md) |
| [regularization_demo.py](regularization_demo.py) | 小样本 + 噪声特征下的 L2 / Dropout / 早停 对照 | [regularization.md](../../docs/deep-learning/regularization.md) |

## 运行

```bash
cd code/02-deep-learning

python mlp_from_scratch.py        # 梯度检查 + 双月分类（测试准确率 98%）
python optimizers_demo.py         # 五种优化器对比 + Adam 偏差修正验证
python cnn_from_scratch.py        # 卷积梯度检查 + 竖条/横条分类
python rnn_from_scratch.py        # BPTT 梯度检查 + 梯度随长度衰减
python regularization_demo.py     # 过拟合场景下的正则化对照
```

## 依赖

只需 `numpy`（已在 `requirements-base.txt` 中）。绘图脚本会调用 matplotlib，但这五个脚本**不画图**，纯数值输出，方便在 CI 与无显示器环境运行。

## 设计要点（也是测试覆盖点）

- **梯度检查是硬门槛**：所有反向实现都与中心差分对比，阈值 1e-6，实际约 1e-10；ReLU 网络会跳过落在不可导点附近的抽样（否则会得到假阳性）。
- **数值稳定**：`softmax` 先减行最大值；交叉熵梯度直接写成 `probs - onehot`。
- **im2col 列序**：列顺序必须与 `dout.transpose(1,0,2,3).reshape` 一致，否则梯度对了但结果错位——用「朴素四重循环」对照实现兜底验证。
- **池化反向只回传 argmax**：`maxpool_backward` 把梯度散射到最大值位置，其余位置为 0。
- **梯度裁剪按全局范数**：`clip_grads` 缩放所有梯度，保住方向（逐元素裁剪会改方向）。
- **Dropout 只在训练时开**：inverted 形式（训练时除以 $1-p$），推理时不做任何缩放；测试验证推理两次结果完全一致。
- **小样本过拟合演示**：40 条训练样本 + 16 维纯噪声特征，让 train 100% / test 68% 的间隙真实出现，再看 L2 与 Dropout 如何把它压到 19%/23%。
