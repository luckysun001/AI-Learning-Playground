# 预训练与微调

> 状态：✅ 已完成（原理 / 伪代码 / NumPy 零依赖实战 / 测试齐备）

从「拿海量文本训出一个基座」到「让基座听话地执行任务」，中间是一条完整的流水线：

```
数据工程  →  预训练（MLM / CLM）  →  微调（全参 / PEFT）  →  指令微调（SFT）  →  偏好对齐（DPO/RLHF）
   ↑                                    ↑                      ↑
去重/过滤/配比                    显存 16 B/param        loss masking + packing
scaling law                       LoRA 0.4% 参数         数据质量 > 数量
```

## 文档索引

| 文档 | 核心问题 | 关键结论 |
|---|---|---|
| [`pretraining-objectives.md`](pretraining-objectives.md) | 没有标签怎么训？ | CLM 每 token 都是监督信号，MLM 只有 15%；PPL 换算 bits/token |
| [`data-and-scaling.md`](data-and-scaling.md) | 算力怎么分？数据怎么洗？ | $C\approx6ND$；Chinchilla 公式解在几十 token/param 量级；推理主导时更偏小模型 |
| [`full-finetuning.md`](full-finetuning.md) | 全参微调贵在哪？ | 16 B/param；灾难性遗忘；分层学习率 |
| [`parameter-efficient.md`](parameter-efficient.md) | 怎么用 0.4% 参数达到全参效果？ | LoRA $W_0+\frac{\alpha}{r}BA$；QLoRA 的 NF4 + 双重量化 |
| [`instruction-tuning.md`](instruction-tuning.md) | 怎么让模型"听话"？ | 只在回答上算 loss；packing 提升 2~3 倍吞吐；1000 条好数据够用 |

## 学习路径建议

1. 先读 `pretraining-objectives`，搞清楚 BERT 和 GPT 的分野在哪（这是后面一切的前提）；
2. 再读 `data-and-scaling`，建立「算力—模型—数据」的定量直觉（$6ND$ 这个公式要能心算）；
3. `full-finetuning` 讲清显存账，理解为什么必须 PEFT；
4. `parameter-efficient` 是工程重点，LoRA 的公式要能手推、$B=0$ 初始化的原因要能解释；
5. `instruction-tuning` 是落地最后一公里，**mask 写错是最高频的 bug**。

## 实战代码

| 脚本 | 演示什么 | 零依赖 |
|---|---|---|
| [`mlm_pretrain_demo.py`](../../code/04-pretrain-finetune/mlm_pretrain_demo.py) | tiny MLM 预训练，80/10/10 掩码策略对比 | ✅ NumPy |
| [`scaling_law_fit.py`](../../code/04-pretrain-finetune/scaling_law_fit.py) | 12 个观测点拟合 Chinchilla 形式，反解最优配比 | ✅ NumPy |
| [`lora_from_scratch.py`](../../code/04-pretrain-finetune/lora_from_scratch.py) | LoRA 前向/反向/合并，对比全参微调 | ✅ NumPy |
| [`qlora_quantization_demo.py`](../../code/04-pretrain-finetune/qlora_quantization_demo.py) | NF4 格点构造、INT4 对比、双重量化节省 | ✅ NumPy |
| [`sft_loss_masking_demo.py`](../../code/04-pretrain-finetune/sft_loss_masking_demo.py) | mask vs 不 mask 的指令跟随差异 | ✅ NumPy |

全部脚本无需 GPU、无需 API Key、无需 `transformers`/`torch`，纯 NumPy 即可复现文档中的每个结论。

## 常见误区速查

- ❌ 「参数量越大越好」→ 固定算力下最优配比在几十 token/param 量级；推理主导时反而要更小的模型 + 更多 token。
- ❌ 「20 tokens/param 是 Chinchilla 公式的解」→ 那是论文实际训练的取值，公式解在同算力下偏向更小的模型（见 `scaling_law_fit.py`）。
- ❌ 「LoRA 的 $B$ 可以随机初始化」→ 必须零初始化，否则第一步就破坏基座。
- ❌ 「SFT 对整段算 loss 也行」→ 会教模型生成提问，指令跟随能力下降。
- ❌ 「微调 lr 越大收敛越快」→ 微调 lr 要比预训练小 1~2 个量级。
- ❌ 「QLoRA 更快」→ 只省显存，吞吐反而低 20%~40%。
- ❌ 「MLM 和 CLM 的 loss 可以直接比」→ 任务难度不同，不可比；跨模型比要用 bits/byte。
