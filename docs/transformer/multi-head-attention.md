# 多头注意力（Multi-Head Attention）

## 1. 核心概念

单头注意力只能学一种「关注模式」。多头注意力把 $d_{model}$ 维空间切成 $h$ 个子空间，每个头独立做注意力，再把结果拼接、线性融合。不同头会自发学到不同关系——有的盯语法主谓，有的盯指代，有的盯相邻位置。

```
输入 X ─┬→ head_1 (Q,K,V 投影到 d_k 维) → Attention → (n, d_k) ─┐
        ├→ head_2 ...                                          ├→ Concat → W_O → 输出
        └→ head_h ...                                          ─┘
```

## 2. 数学原理

$$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1,\ldots,\text{head}_h)W_O$$
$$\text{head}_i = \text{Attention}(XW_Q^i,\ XW_K^i,\ XW_V^i)$$

- $W_Q^i, W_K^i \in \mathbb{R}^{d_{model}\times d_k}$，$W_V^i\in\mathbb{R}^{d_{model}\times d_v}$
- 通常 $d_k = d_v = d_{model}/h$（保证拼接后维度回到 $d_{model}$）
- $W_O\in\mathbb{R}^{hd_v\times d_{model}}$

总计算量与单头（用全维度）近似，但表达力显著提升。

## 3. 伪代码实现

参见 [`pseudocode/transformer/multi_head_attention.md`](../../pseudocode/transformer/multi_head_attention.md)。

实战代码：[`code/03-transformer/attention_from_scratch.py`](../../code/03-transformer/attention_from_scratch.py) 中的 `MultiHeadAttention` 类。

## 4. 关键细节与调优

- **$h$ 必须整除 $d_{model}$**：不能整除时要么调整头数，要么 padding 维度。
- **头数不是越多越好**：过多会让每头维度 $d_k$ 太小（如 8 维），表达能力反而下降；常见 $d_k=64$。
- **头会冗余**：实践中部分头学到相似模式，有研究做 head pruning 压缩模型。
- **输出投影 $W_O$ 不能省**：它负责把各头信息混合回统一空间，去掉会明显掉点。

## 5. 实战案例

- [`attention_from_scratch.py`](../../code/03-transformer/attention_from_scratch.py)：4 头注意力的完整 numpy 实现与形状断言。

## 6. 扩展阅读

- *Attention Is All You Need* 第 3.2.2 节。
- *Are Sixteen Heads Really Better than One?* (Michel et al., 2019) — 头冗余与剪枝。
