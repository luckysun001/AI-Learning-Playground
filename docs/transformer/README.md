# Transformer 架构

> 状态：✅ 已完成（自注意力 / 多头注意力 / 位置编码三篇 + 配套伪代码与 numpy 实战）

## 文档索引

| 文档 | 核心内容 | 对应伪代码 / 实战 |
|---|---|---|
| [self-attention.md](self-attention.md) | Q/K/V、缩放点积、softmax 权重、因果掩码 | [伪代码](../../pseudocode/transformer/self_attention.md) · [实战](../../code/03-transformer/attention_from_scratch.py) |
| [multi-head-attention.md](multi-head-attention.md) | 多头切分、拼接融合、$W_O$ 的作用 | [伪代码](../../pseudocode/transformer/multi_head_attention.md) · [实战](../../code/03-transformer/attention_from_scratch.py) |
| [positional-encoding.md](positional-encoding.md) | 正弦编码、相对位置线性性、可学习嵌入与 RoPE | [伪代码](../../pseudocode/transformer/positional_encoding.md) · [实战](../../code/03-transformer/positional_encoding_demo.py) |

## 推荐阅读顺序

1. 自注意力（理解 Q/K/V 与注意力权重）
2. 位置编码（理解顺序信息如何注入）
3. 多头注意力（理解表达力如何从单头扩展）

## 尚未覆盖（后续扩展）

- 编码器 / 解码器层结构（LayerNorm、残差、FFN）
- BERT / GPT / T5 的差异与适用任务
