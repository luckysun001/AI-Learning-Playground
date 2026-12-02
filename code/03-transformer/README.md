# Transformer 架构 · 实战代码

> 状态：✅ 已完成（2 个 NumPy 从零实现案例；仅依赖 numpy，无需 PyTorch）

## 已实现案例

| 脚本 | 内容 | 对应文档 |
|---|---|---|
| `attention_from_scratch.py` | 缩放点积注意力、多头注意力、因果掩码；含语义权重演示 | [self-attention](../../docs/transformer/self-attention.md) · [multi-head](../../docs/transformer/multi-head-attention.md) |
| `positional_encoding_demo.py` | 正弦位置编码生成、相对位置线性关系数值验证 | [positional-encoding](../../docs/transformer/positional-encoding.md) |

## 运行方式

```bash
cd code/03-transformer
pip install -r ../../requirements-base.txt   # 只需 numpy
python attention_from_scratch.py
python positional_encoding_demo.py
```

## 后续扩展（规划中）

- 从零最小 Transformer Block（LayerNorm + FFN + 残差，PyTorch）
- 机器翻译（英-法）/ 文本分类（BERT）/ 文本生成（小 GPT）
