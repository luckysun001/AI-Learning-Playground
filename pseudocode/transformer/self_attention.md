# 缩放点积自注意力（Scaled Dot-Product Attention）

## 输入
- X：输入序列矩阵，形状 (n, d_model)，n 为序列长度
- W_Q, W_K, W_V：可学习的投影矩阵，形状 (d_model, d_k)

## 输出
- 注意力输出 Z，形状 (n, d_v)

## 伪代码
1. Q = X · W_Q    # Query：我在找什么
2. K = X · W_K    # Key：我能提供什么
3. V = X · W_V    # Value：我提供的内容
4. S = Q · Kᵀ / √d_k    # 缩放点积分数，形状 (n, n)
5. IF 需要因果掩码（decoder）:
6.     S[i][j] = -∞  FOR ALL j > i    # 不能看未来
7. P = softmax(S, axis=-1)    # 每行归一化成注意力权重
8. Z = P · V    # 加权求和得到输出

## 复杂度分析
- 计算：O(n² · d_k)（n 为序列长度，长序列时二次开销是主要瓶颈）
- 内存：O(n²) 存注意力矩阵

## 说明
- 除以 √d_k 是为防止 d_k 大时点积数值过大、softmax 梯度消失；
- 自注意力的「自」指 Q/K/V 都来自同一个序列；交叉注意力则是 Q 来自解码器、K/V 来自编码器。
