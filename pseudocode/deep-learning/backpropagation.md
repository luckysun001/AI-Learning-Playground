# 前向与反向传播（MLP 反向传播）

## 输入
- X：输入批次，形状 (m, n0)
- y：类别标签，形状 (m,)，取值 0..K-1
- 参数：{W_l, b_l}，l = 1..L，W_l 形状 (n_{l-1}, n_l)

## 输出
- loss：标量（softmax 交叉熵，可选 + L2）
- grads：{dW_l, db_l}，与参数同形

## 伪代码
1. # ---------- 前向（保存中间值，反向要用）----------
2. a_0 = X
3. FOR l = 1 TO L-1:
4.     z_l = a_{l-1} · W_l + b_l
5.     a_l = ReLU(z_l)
6.     cache[l] = (a_{l-1}, z_l)
7. logits = a_{L-1} · W_L + b_L
8.
9. # ---------- 损失（softmax + 交叉熵，数值稳定）----------
10. z_shift = logits - max(logits, axis=1, keepdims=True)
11. probs = exp(z_shift) / sum(exp(z_shift), axis=1, keepdims=True)
12. loss = -mean(log(probs[i, y[i]]))
13. dlogits = probs;  dlogits[i, y[i]] -= 1;  dlogits /= m
14.
15. # ---------- 反向 ----------
16. delta = dlogits
17. FOR l = L DOWNTO 1:
18.     dW_l = a_{l-1}ᵀ · delta
19.     db_l = sum(delta, axis=0)
20.     IF l > 1 THEN
21.         da = delta · W_lᵀ
22.         delta = da * (z_{l-1} > 0)          # ReLU 导数（0/1 掩码）
23. IF 使用 L2: loss += λ/2 · Σ‖W_l‖²;  dW_l += λ·W_l

## 复杂度分析
- 时间：前向 O(Σ m·n_{l-1}·n_l)，反向约 2 倍前向
- 空间：O(Σ m·n_l) 存激活值（训练比推理吃显存的主因）

## 说明
- softmax 与交叉熵的导数合并后恰好是 probs − onehot，省一次矩阵求逆式推导，也避免数值问题；
- 梯度检查用中心差分，float64 下相对误差应 < 1e-7；float32 会因精度噪声误报；
- ReLU 在 z=0 处不可导，工程上取次梯度（>0 为 1，否则 0），不影响训练。
