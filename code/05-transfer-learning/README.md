# 迁移学习 · 实战代码

> 状态：✅ 已完成（5 个纯 NumPy 脚本 + 32 项测试，零 GPU / 零 API Key）

## 脚本一览

| 脚本 | 演示什么 | 关键数字 |
|---|---|---|
| [`finetune_vs_linear_probe.py`](finetune_vs_linear_probe.py) | 从零训练 / 线性探针 / 部分解冻 / 全参微调 / 随机标签负对照 | 40 条时 0.609 → 0.726；负对照 0.187 |
| [`domain_shift_demo.py`](domain_shift_demo.py) | MMD / CORAL 诊断 + whiten-recolor + 重要性加权 + 自训练 | 逐维偏移 0.683 → 0.970；旋转偏移全部失效 |
| [`dann_from_scratch.py`](dann_from_scratch.py) | 手写梯度反转层，压制 shortcut 维度 | 捷径梯度 76% → 46%，目标域 0.269 → 0.417 |
| [`prototypical_network.py`](prototypical_network.py) | episodic 训练原型网络，对比原始特征 / 岭回归 | 1-shot 0.275 → 0.476 |
| [`maml_from_scratch.py`](maml_from_scratch.py) | 一阶 MAML vs 多任务预训练 vs 随机初始化 | 5 步适配后 MSE 1.73 vs 3.99 vs 3.86 |

## 运行方式

```bash
cd code/05-transfer-learning
python finetune_vs_linear_probe.py   # 约 5 秒
python domain_shift_demo.py          # 约 1 秒
python dann_from_scratch.py          # 约 3 秒
python prototypical_network.py       # 约 2 秒
python maml_from_scratch.py          # 约 8 秒
```

只依赖 NumPy（`requirements-base.txt` 里的 `numpy`），无需 `torch`、无需 GPU、无需网络。

也可以从仓库根目录直接跑：`python code/05-transfer-learning/dann_from_scratch.py`。

## 几个刻意保留的"负面结果"

这些不是 bug，而是教学重点：

1. **线性探针在 16 条样本时只比从零训练好 0.064** —— 样本太少时，冻结的特征再好也救不了分类头自己的估计误差。迁移的收益在 24~40 条时才最大。
2. **CORAL 把 MMD² 压到 0.0002，准确率却只有 0.367** —— 二阶统计量对齐不等于标签对应；白化空间里剩下的旋转自由度没有被约束。脚本里给了 oracle 上界（0.977）作对照。
3. **重要性加权在所有场景都低于不处理** —— 支撑不重叠时密度比无定义，权重集中到少数样本，ESS 只剩 15%~18%。
4. **DANN 只把目标域从 0.269 提到 0.417**，离「目标域有监督」的 0.765 还很远 —— 对抗式对齐是「有效但不彻底」，域判别准确率停在 0.64 就是证据。
5. **岭回归在 10-shot 反超原型网络**（0.539 vs 0.528）—— 「小样本必须用度量学习」这个说法只在 K 很小时成立。

## 目录约定

- 所有脚本自带 `main()`，可直接运行并打印结论；
- 关键中间量（原型、协方差、梯度）都以函数形式暴露，便于测试直接调用；
- 梯度实现均在 `tests/test_transfer_learning.py` 里对中心差分校验过（MLP / 原型损失 / MAML 三处）。
