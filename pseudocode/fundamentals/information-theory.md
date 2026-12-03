# 信息论：熵 / 交叉熵 / KL / 温度 / 标签平滑 / log-sum-exp

## 输入
- $p$：真实分布（标签、经验频率、参考分布）
- $q$：模型分布（softmax 输出），$q\in\Delta^{K-1}$
- $z\in\mathbb{R}^{K}$：logits
- $T>0$：温度
- $\varepsilon$：标签平滑系数
- $\beta$：温度缩放 / 校准参数

## 输出
- $H(p)$：香农熵（nat）
- $H(p,q)$：交叉熵，即训练损失
- $D_{\mathrm{KL}}(p\|q)$：相对熵
- $q_T=\mathrm{softmax}(z/T)$：温度缩放后的分布
- $\mathrm{ppl}=e^{H}$：困惑度

## 伪代码
```
1. // ============ 三个基本量 ============
2. FUNCTION entropy(p):
3.     RETURN -Σ_k p_k · ln p_k              // 约定 0·ln0 = 0
4.
5. FUNCTION cross_entropy(p, q):
6.     RETURN -Σ_k p_k · ln q_k              // q_k=0 且 p_k>0 时返回 +∞
7.
8. FUNCTION kl(p, q):
9.     RETURN cross_entropy(p, q) - entropy(p)   // = Σ p ln(p/q)，恒 ≥ 0
10. // 恒等式：H(p,q) = H(p) + KL(p‖q)。交叉熵永远 ≥ 熵，差额就是「模型不对」的代价。
11. // 注意：KL 不对称、不满足三角不等式，不是距离。
12.
13. // ============ 最大似然 = 最小交叉熵 ============
14. FUNCTION mle_via_cross_entropy(D, model):
15.     // argmin_θ  -Σ_i ln model_θ(x_i)  ≡  argmin_θ  H(p̂, model_θ)
16.     // 其中 p̂ 是经验分布；H(p̂) 与 θ 无关，所以两者等价
17.     θ = argmin_θ -Σ_i log model_θ(x_i)
18.     RETURN θ
19. // 有限样本的代价：E[KL(p̂‖p)] ≈ (K-1)/(2n)
20. // → 训练集交叉熵天然比真实熵高 (K-1)/(2n)，K 越大、n 越小越明显
21.
22. // ============ 温度缩放与困惑度 ============
23. FUNCTION softmax_with_temperature(z, T):
24.     z' = z / T
25.     m  = max(z')                          // 必须减，否则 exp 上溢
26.     e  = exp(z' - m)
27.     RETURN e / Σ e
28. // T→0：趋于 one-hot，H→0，ppl→1；T→∞：趋于均匀，H→log K，ppl→K
29. // argmax 恒定不变：温度只改熵，不改排序
30.
31. FUNCTION perplexity(logits, targets):
32.     nll = -Σ_t log softmax(logits_t)[target_t]
33.     RETURN exp(nll / T_len)               // 每 token 平均后再 exp，不要 exp 总和
34.
35. // ============ 标签平滑 ============
36. FUNCTION smooth_targets(y, K, ε):
37.     t = ε / K · ones(K)
38.     t[y] += 1 - ε
39.     RETURN t                              // Σ t = 1
40.
41. FUNCTION smoothed_loss(z, y, K, ε):
42.     RETURN -Σ_k [(1-ε)·1{k=y} + ε/K] · log softmax(z)_k
43. // 等价写法：(1-ε)·CE(z,y) + ε·mean_k(-log softmax(z)_k)
44.
45. // 最优解（对 q 在单纯形上求导置零）：
46. //   q*_y = 1 - ε + ε/K,   q*_k = ε/K  (k≠y)
47. //   L*   = H(q*)  —— 最优损失不是 0！
48. // 置信度上限：p_y ≤ 1-ε+ε/K，对应 logit gap = ln((1-ε+ε/K)/(ε/K))
49.
50. // ============ 数值稳定：log-sum-exp ============
51. FUNCTION logsumexp(z):
52.     m = max(z)
53.     RETURN m + ln Σ exp(z - m)            // 直接 ln Σ exp(z) 在 z>709.8 时上溢
54.
55. FUNCTION log_softmax(z):
56.     RETURN z - logsumexp(z)               // 永远不要写 log(softmax(z))
57.
58. // ============ KL 的两个方向（变分推断相关）============
59. FUNCTION fit_q_forward_kl(p, family):
60.     // argmin_q KL(p‖q) = E_p[ln p - ln q]：p 有密度的地方 q 必须有
61.     // → 覆盖式（mass-covering）；单高斯拟合多峰时，方差被拉大、均值居中
62.     RETURN argmin_q KL(p‖q)
63.
64. FUNCTION fit_q_reverse_kl(p, family):
65.     // argmin_q KL(q‖p) = E_q[ln q - ln p]：q 有密度的地方 p 必须有
66.     // → 寻模式（mode-seeking）；单高斯拟合多峰时，塌到其中一个峰
67.     RETURN argmin_q KL(q‖p)
68. // VAE / 变分推断最小化的是 KL(q_φ‖p)，所以后验容易「塌」到单个模式。
```

## 复杂度分析
- 熵 / 交叉熵 / KL：$\mathcal{O}(K)$
- softmax + log-sum-exp：$\mathcal{O}(K)$，两次遍历（求 max、求和）
- 标签平滑：$\mathcal{O}(K)$，可合并进交叉熵，不增加显存
- 序列困惑度：$\mathcal{O}(T\cdot K)$，与逐 token 计算相同

## 实现要点
1. **永远不要先 `softmax` 再 `log`**：小概率下溢成 0，`log(0) = -inf`。用 `z - logsumexp(z)`。
2. **困惑度是「每 token 平均」再 `exp`**：`exp(总 NLL)` 在几百个 token 后就溢出成 `inf`。
3. **交叉熵不能拿来比较不同词表的模型**：词表不同，$H$ 的下界不同。要比就比 bits/byte 或同一词表。
4. **训练集与验证集的交叉熵差里含 $(K-1)/(2n)$ 的估计偏差**：验证集小的时候，这部分不是过拟合。
5. **标签平滑会给损失设一个正的下界**：$L^*=H(q^*)$，$\varepsilon=0.1,K=10$ 时约为 0.50。看到 loss 卡在 0.5 不降，先确认是否开了平滑。
6. **温度缩放不改变 argmax**，所以对 accuracy 无影响，只影响校准（ECE / NLL）。
7. **KL 的两个方向会给出完全不同的解**：做变分推断时先想清楚要「覆盖」还是「寻模式」。
8. **熵的单位**：自然对数 → nat，困惑度 $=e^H$；以 2 为底 → bit，困惑度 $=2^H$。混用会让数值差 1.44 倍。
