# 位置编码（Positional Encoding）

## 1. 核心概念

自注意力对输入顺序不敏感：把句子词序打乱，注意力计算本身不变（只跟着输入走）。但语言是有序的，必须显式告诉模型「每个词在第几位」。位置编码就是把位置信息注入词向量的手段——最朴素的做法是**直接加到词向量上**。

三类主流方案：
- **正弦/余弦固定编码**：Transformer 原论文方案，无需学习、可外推到更长序列；
- **可学习位置嵌入**：BERT/GPT 用，为每个位置学一个向量，简单但受训练长度限制；
- **RoPE（旋转位置编码）**：LLaMA/Qwen 等现代 LLM 用，通过旋转 Q/K 注入相对位置，外推性好。

## 2. 数学原理

正弦位置编码（$pos$ 为位置，$i$ 为维度索引）：

$$PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

不同 $i$ 对应不同波长（从 $2\pi$ 到 $10000\cdot2\pi$），构成多尺度位置信号。

**为什么能表达相对位置**：对任意固定偏移 $k$，$PE_{pos+k}$ 可以表示成 $PE_{pos}$ 的线性变换（正弦函数和角公式），所以模型容易学到「相隔 k 个词」这类相对关系。

## 3. 伪代码实现

参见 [`pseudocode/transformer/positional_encoding.md`](../../pseudocode/transformer/positional_encoding.md)。

实战代码：[`code/03-transformer/positional_encoding_demo.py`](../../code/03-transformer/positional_encoding_demo.py)。

## 4. 关键细节与调优

- **是相加不是拼接**：$X_{pos} \leftarrow X_{pos} + PE_{pos}$，不增加维度。
- **偶数/奇数维分别用 sin/cos**：交替安排，保证任意偏移可线性表示。
- **可学习嵌入的外推短板**：训练用 512 长度，推理 1024 时没有对应位置向量；正弦编码没有这个问题。
- **RoPE 是当前主流**：现代开源 LLM 大多用 RoPE，它对长上下文更友好。
- **缩放**：有的实现会把词向量乘 $\sqrt{d_{model}}$ 再加 PE，使两者量级匹配。

## 5. 实战案例

- [`positional_encoding_demo.py`](../../code/03-transformer/positional_encoding_demo.py)：生成 PE 矩阵、验证相对位置线性关系、可视化热力图。

## 6. 扩展阅读

- *Attention Is All You Need* 第 3.5 节。
- *RoFormer: Enhanced Transformer with Rotary Position Embedding* (Su et al., 2021) — RoPE 原论文。
