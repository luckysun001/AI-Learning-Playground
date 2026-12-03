# 域适应：MMD / CORAL 对齐与重要性加权

## 输入
- $X_S\in\mathbb{R}^{n_S\times d}$：源域特征（有标签 $y_S$）
- $X_T\in\mathbb{R}^{n_T\times d}$：目标域特征（无标签）
- $\sigma$：RBF 核带宽（默认取成对距离中位数）
- $w_{\max}$：重要性权重裁剪上界（默认 10）
- $\lambda$：对齐项权重

## 输出
- $X_S^{\text{aligned}}$：对齐后的源域特征（CORAL）
- $\{w_i\}$：源域样本的重要性权重
- 诊断指标：$\text{MMD}^2$、$\mathcal{L}_{\text{CORAL}}$、ESS

## 伪代码
```
1. // ============ 诊断：两域差多少、差在哪 ============
2. FUNCTION mmd2(X_S, X_T, σ):
3.     K_SS = rbf(X_S, X_S, σ)；K_TT = rbf(X_T, X_T, σ)；K_ST = rbf(X_S, X_T, σ)
4.     RETURN mean(K_SS) + mean(K_TT) - 2 · mean(K_ST)
5. // 带宽用中位数启发式：σ = median(pairwise_distance(all))
6.
7. FUNCTION coral_distance(X_S, X_T):
8.     C_S = cov(X_S)；C_T = cov(X_T)
9.     RETURN ‖C_S - C_T‖_F² / (4 · d²)
10.
11. // ============ 路线 1：CORAL 闭式对齐 ============
12. FUNCTION coral_align(X_S, X_T):
13.     μ_S = mean(X_S)；μ_T = mean(X_T)
14.     C_S = cov(X_S)；C_T = cov(X_T)
15.     // 白化源域 → 用目标协方差重新着色
16.     W = C_S^(-1/2) · C_T^(1/2)
17.     X_S' = (X_S - μ_S) · W + μ_T
18.     RETURN X_S'
19. // 数值稳定：C_S^(-1/2) 用特征分解 U Λ^(-1/2) Uᵀ，Λ 加 ε=1e-5 防止除零
20.
21. // ============ 路线 2：重要性加权 ============
22. FUNCTION estimate_density_ratio(X_S, X_T):
23.     // 训练域分类器 d(x) = P(target | x)
24.     d = train_logistic(concat(X_S 标 0, X_T 标 1))
25.     p = clip(d.predict(X_S), 1e-3, 1 - 1e-3)
26.     w = p / (1 - p) · (n_S / n_T)        // 密度比 = 后验比 × 先验比
27.     RETURN clip(w, 0, w_max)
28.
29. FUNCTION effective_sample_size(w):
30.     RETURN (Σ w)² / Σ w²                 // ESS：加权后的等效样本量
31.
32. // ============ 路线 3：对齐项作为训练正则 ============
33. FOR step IN 训练循环:
34.     f_S = encoder(x_S)；f_T = encoder(x_T)
35.     loss = CE(classifier(f_S), y_S)
36.     IF 用 MMD THEN loss += λ · mmd2(f_S, f_T, σ)
37.     IF 用 CORAL THEN loss += λ · coral_distance(f_S, f_T)
38.     update(encoder, classifier)
39.
40. // ============ 评估 ============
41. acc_T = evaluate(classifier, X_T^val, y_T^val)   // 必须有目标域标注才能真评估
42. IF ESS < 0.1 · n_S THEN WARN "权重退化，加权结果不可信"
```

## 复杂度分析
- MMD：$\mathcal{O}((n_S+n_T)^2 d)$，大样本需用线性时间无偏估计或分块
- CORAL：协方差 $\mathcal{O}(nd^2)$，特征分解 $\mathcal{O}(d^3)$——$d$ 大时用 Cholesky 或只对齐对角
- 重要性加权：一次逻辑回归训练，$\mathcal{O}(\text{iter}\cdot nd)$
- 显存：训练时的对齐项需要同时持有两域一个 batch 的特征

## 实现要点
1. **先诊断再选方法**：MMD 小但 CORAL 大 → 差异在二阶统计；两者都大 → 可能支撑不重叠，任何对齐都危险。
2. **RBF 带宽必须按中位数设**：固定 $\sigma=1$ 时 MMD 的绝对值没有跨数据集可比性，只能同数据内比较。
3. **白化前加 $\varepsilon$**：$C_S$ 奇异或接近奇异时 $C_S^{-1/2}$ 会爆炸，$\Lambda+\varepsilon I$ 是必需的正则。
4. **权重必须裁剪且报 ESS**：不裁剪时单个样本的权重可能上千，训练会被少数点主导。
5. **无条件对齐会抹平类别结构**：类别先验不同时，应按伪标签做类条件对齐（CDAN / 类条件 MMD）。
6. **自训练是最便宜的强 baseline**：伪标签 + 高置信筛选，往往与复杂方法持平，应先进 baseline 表。
