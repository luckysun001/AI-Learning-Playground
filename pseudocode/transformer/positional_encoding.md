# 正弦位置编码（Sinusoidal Positional Encoding）

## 输入
- pos：词在序列中的位置（0..n-1）
- i：维度索引（0..d_model-1）
- d_model：编码维度

## 输出
- PE(pos)，形状 (d_model,)，加到词向量上

## 伪代码
1. FOR pos = 0 TO n-1:
2.     FOR i = 0 TO d_model-1:
3.         IF i 为偶数:
4.             PE(pos, i) = sin(pos / 10000^(2i/d_model))
5.         ELSE:
6.             PE(pos, i) = cos(pos / 10000^(2(i-1)/d_model))
7.     X[pos] = X[pos] + PE(pos)    # 直接相加，不是拼接

## 说明
- 不同频率的正弦波让模型能学到「相对位置」：对任意固定偏移 k，PE(pos+k) 可表示为 PE(pos) 的线性变换；
- 可外推到训练时未见过的序列长度；
- 替代方案：可学习位置嵌入（BERT/GPT）、RoPE（旋转位置编码，LLaMA 等）。
