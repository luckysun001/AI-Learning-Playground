# 自注意力（Self-Attention）

## 1. 核心概念

RNN 逐个词处理序列，长距离依赖要靠隐状态一步步传递，既慢又容易丢失信息。自注意力让序列中**每个位置直接与所有位置交互**，一步就能建立任意两词之间的联系。

它给每个词算一份「我该关注谁」的权重：把输入映射成 Query（我在找什么）、Key（我能提供什么）、Value（我提供的内容），用 Q 与所有 K 的相似度做权重，对 V 加权求和得到输出。

```
输入:  "银 行 审 计 报 告"
位置1 "银" → 关注 [报告, 审计] 高权重 → 输出 = 加权汇总各位置的 Value
位置2 "行" → 关注 [银] 高权重（"银行"搭配）
...
```

## 2. 数学原理

单个注意力头：

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- $Q = XW_Q,\ K = XW_K,\ V = XW_V$，$X\in\mathbb{R}^{n\times d_{model}}$
- $\sqrt{d_k}$ 是缩放因子：$d_k$ 大时点积方差变大，softmax 易饱和、梯度消失
- softmax 按行归一化，权重和为 1

**因果掩码（decoder）**：把未来位置的分数置为 $-\infty$，使 softmax 后权重为 0，保证生成第 $i$ 个词时看不到后面。

## 3. 伪代码实现

参见 [`pseudocode/transformer/self_attention.md`](../../pseudocode/transformer/self_attention.md)。

实战代码：[`code/03-transformer/attention_from_scratch.py`](../../code/03-transformer/attention_from_scratch.py)（numpy 从零实现）。

## 4. 关键细节与调优

- **复杂度是 $O(n^2)$**：序列长度翻倍，注意力计算量变四倍——这是长文本场景的核心瓶颈，催生了稀疏注意力、FlashAttention、线性注意力等优化。
- **位置信息要额外注入**：自注意力本身对顺序不敏感（置换等变），必须加位置编码，否则「银行审计」和「审计银行」的表示接近。
- **多头更划算**：单头只能学一种关系；多头注意力总计算量近似不变，却能并行学多种关系（见同目录 multi-head 文档）。
- **数值稳定**：softmax 前建议减去行最大值，避免 `exp` 溢出。
- **mask 用 $-\infty$ 而非 0**：0 会让该位置分到正权重。

## 5. 实战案例

- [`attention_from_scratch.py`](../../code/03-transformer/attention_from_scratch.py)：numpy 实现缩放点积注意力、多头注意力、因果掩码，附可运行的语义演示。

## 6. 扩展阅读

- Vaswani et al., *Attention Is All You Need* (2017) — Transformer 原始论文，第 3.2 节。
-Jay Alammar, *The Illustrated Transformer* — 图解，适合建立直觉。
