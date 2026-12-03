# 迁移学习

> 状态：✅ 已完成（原理 / 伪代码 / NumPy 零依赖实战 / 测试齐备）

「在一个任务上学到的东西，怎么用到另一个任务上」——这是让有限数据发挥最大价值的核心技术，也是预训练时代一切工程实践的基础。

```
源域（数据多 / 有标签 / 域不同）
        │
        ├─ 任务不同 ──→ 归纳迁移（冻结 + 线性探针 → 逐层解冻 → 全参微调）
        │
        ├─ 域不同 ────→ 域适应 ┬ 距离对齐（MMD / CORAL）
        │                       ├ 对抗对齐（DANN + 梯度反转）
        │                       └ 重要性加权（密度比 + ESS 检查）
        │
        └─ 目标样本极少 ─→ 小样本（原型网络 / MAML / 先预训练再冻结）
```

## 文档索引

| 文档 | 核心问题 | 关键结论 |
|---|---|---|
| [`transfer-learning-basics.md`](transfer-learning-basics.md) | 什么能迁、什么时候会变负迁移？ | 风险上界三项；对齐边缘分布救不了 $\lambda^*$ 大的情形；必须做随机源任务负对照 |
| [`finetuning-strategies.md`](finetuning-strategies.md) | 冻结多少层、用多大学习率？ | 小数据优先线性探针；差分学习率 $\gamma^{L-l}$；BN 统计量是隐形陷阱 |
| [`domain-adaptation.md`](domain-adaptation.md) | 输入分布变了怎么办？ | 重要性加权是理论起点但方差大；CORAL 的 whiten-recolor 有闭式解 |
| [`domain-adversarial.md`](domain-adversarial.md) | 怎么让特征「分不出域」？ | GRL 一行实现对抗；$\lambda$ 要从 0 爬升；域准确率掉到 50% 是坍塌不是成功 |
| [`few-shot-learning.md`](few-shot-learning.md) | 每类只有 1~5 个样本怎么分？ | episodic 训练必须与测试一致；预训练特征 + 最近邻常打败元学习 |

## 学习路径建议

1. 先读 `transfer-learning-basics`，把「域 / 任务」四分法和风险上界建立起来——后面的每种方法都只是在压这个界里的某一项；
2. `finetuning-strategies` 是最日常的部分，重点理解「为什么小数据下线性探针可能优于全参微调」；
3. `domain-adaptation` 讲偏移的三种类型，**先把偏移类型分对，再选方法**，这是最容易搞错的地方；
4. `domain-adversarial` 是理论最漂亮、实践最挑剔的一篇，注意它的失效条件；
5. `few-shot-learning` 放在最后，因为它大量依赖前四篇的结论（特征质量 > 元学习技巧）。

## 实战代码

| 脚本 | 演示什么 | 零依赖 |
|---|---|---|
| [`finetune_vs_linear_probe.py`](../../code/05-transfer-learning/finetune_vs_linear_probe.py) | 四种微调策略 + 随机标签负对照，量化负迁移 | ✅ NumPy |
| [`domain_shift_demo.py`](../../code/05-transfer-learning/domain_shift_demo.py) | MMD / CORAL 诊断 + whiten-recolor 对齐 + 重要性加权与 ESS | ✅ NumPy |
| [`dann_from_scratch.py`](../../code/05-transfer-learning/dann_from_scratch.py) | 手写梯度反转层，观察 shortcut 维度被压制 | ✅ NumPy |
| [`prototypical_network.py`](../../code/05-transfer-learning/prototypical_network.py) | episodic 元训练原型网络，对比原始特征 / 学习嵌入 / 逻辑回归 | ✅ NumPy |
| [`maml_from_scratch.py`](../../code/05-transfer-learning/maml_from_scratch.py) | 一阶 MAML 与「多任务预训练 + 微调」的适配效率对比 | ✅ NumPy |

全部脚本无需 GPU、无需 API Key、无需 `torch`/`transformers`，纯 NumPy 即可复现文档中的每个结论。

## 常见误区速查

- ❌ 「迁移一定有用」→ 源任务与目标冲突时会负迁移；不做随机标签负对照就无法排除「只是多训了参数」。
- ❌ 「冻结层越多越安全」→ 域差异大时冻结层输出分布已偏，冻得越死越难救；此时该做对齐而不是死冻。
- ❌ 「微调 lr 和预训练一样」→ 大 1~2 个量级就会把预训练特征推坏，前 100 步就能看出来。
- ❌ 「BN 冻结了就是冻了」→ 只冻结 $\gamma,\beta$ 而让 running stats 更新，等于让统计量偷偷适配新数据。
- ❌ 「域判别器准确率掉到 50% 说明对齐成功」→ 也可能是特征坍塌，必须同时看任务准确率。
- ❌ 「MMD 越小说明域越像」→ 核带宽没调好时 MMD 数值没有可比性；带宽用中位数启发式。
- ❌ 「小样本就该用 MAML」→ 先用预训练特征 + 原型/最近邻，很多情况下它已经够好。
- ❌ 「episode 训练和普通训练等价」→ 目标函数不同；训练/测试的 $N$-way $K$-shot 设定必须一致。
- ❌ 「对齐了 $P(X)$ 就万事大吉」→ 标签偏移（$P(Y)$ 变）和概念漂移（$P(Y\mid X)$ 变）都救不了。
