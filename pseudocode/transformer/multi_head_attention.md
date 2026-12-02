# 多头注意力（Multi-Head Attention）

## 输入
- X：输入序列 (n, d_model)
- h：头数（需整除 d_model）
- W_Qⁱ, W_Kⁱ, W_Vⁱ (i=1..h)：每头独立的投影矩阵
- W_O：输出投影矩阵

## 输出
- 多头融合输出 Z，形状 (n, d_model)

## 伪代码
1. d_k = d_model / h
2. FOR i = 1 TO h:
3.     head_i = ScaledDotProductAttention(
4.         Q = X·W_Qⁱ, K = X·W_Kⁱ, V = X·W_Vⁱ
5.     )    # 形状 (n, d_k)
6. concat = Concat(head_1, ..., head_h)    # 形状 (n, d_model)
7. Z = concat · W_O    # 线性融合各头信息

## 复杂度分析
- 计算量与原单点积注意力近似（每头维度降为 1/h，多头并行）；
- 表达能力更强：不同头可关注不同关系（语法、指代、位置等）。

## 说明
- 每个头的 Q/K/V 投影是独立的，训练后各头会自发分工；
- 实践中 h 取 8/12/16，需保证 d_model % h == 0。
