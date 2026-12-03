# 矩阵分解：特征分解 / SVD / 低秩近似 / 幂迭代

## 输入
- $A\in\mathbb{R}^{m\times n}$：待分解矩阵（不要求方阵、不要求对称）
- $k$：目标秩（低秩近似 / 截断 SVD）
- $\text{tol}$：收敛阈值
- $\text{max\_iter}$：幂迭代最大步数

## 输出
- $\Sigma,\ V$：特征值对角阵与特征向量矩阵（仅可对角化时存在）
- $U,\ \Sigma,\ V^\top$：奇异值分解
- $A_k$：最优 rank-$k$ 近似
- $\kappa(A)$：条件数

## 伪代码
```
1. // ============ 路线 1：特征分解（只对方阵、且可对角化）============
2. FUNCTION eigendecompose(A):
3.     IF A 不是方阵 THEN FAIL "特征值只对方阵有定义"
4.     solve det(A - λI) = 0 得 λ_1..λ_n
5.     FOR each λ_i:
6.         solve (A - λ_i I) v_i = 0 得特征向量 v_i
7.     IF 特征向量数 < n THEN WARN "缺陷矩阵，不可对角化"
8.     RETURN Λ, V                            // A = V Λ V⁻¹
9.
10. // 实对称矩阵的特例：谱定理保证 V 正交、λ 全实
11. FUNCTION eigendecompose_symmetric(C):
12.     λ, V = eigh(C)                          // 升序返回，VᵀV = I
13.     RETURN λ（降序）, V
14.
15. // ============ 路线 2：SVD（对任意矩阵都成立）============
16. FUNCTION svd(A):
17.     U, s, Vᵀ = LAPACK_gesdd(A)              // 不要自己算 AᵀA 再开方
18.     // s 降序；关系：s_i² = eig(AᵀA)_i = eig(AAᵀ)_i
19.     // 几何含义：先旋转 Vᵀ → 沿坐标轴拉伸 s → 再旋转 U
20.     RETURN U, diag(s), Vᵀ
21.
22. // ============ 路线 3：截断 SVD / 最优低秩近似 ============
23. FUNCTION best_rank_k(A, k):
24.     U, s, Vᵀ = svd(A)
25.     RETURN U[:, :k] · diag(s[:k]) · Vᵀ[:k]  // Eckart-Young：Frobenius 意义下最优
26.
27. // 选择 k 的闭式判据（不需要试错）
28. FUNCTION choose_k_by_energy(A, target=0.95):
29.     s = svd(A).s
30.     k = 最小的 k 使 Σ_{i≤k} s_i² / Σ s_i² ≥ target
31.     // 对应的重建误差就是 sqrt(Σ_{i>k} s_i²) / ‖A‖_F
32.     RETURN k
33.
34. // ============ 路线 4：幂迭代求主特征向量 ============
35. FUNCTION power_iteration(A, v0, tol, max_iter):
36.     v = v0 / ‖v0‖
37.     λ_old = vᵀ A v
38.     FOR t IN 1..max_iter:
39.         w = A v
40.         v = w / ‖w‖
41.         λ = vᵀ A v                          // Rayleigh 商
42.         IF ‖A v - λ v‖ < tol THEN BREAK      // 看向量残差，不看 |λ - λ_old|
43.         λ_old = λ
44.     RETURN λ, v
45. // 收敛速度 = (|λ₂| / |λ₁|)^t，每步一次矩阵-向量乘 O(nnz(A))
46.
47. FUNCTION top_k_eigen(A, k):
48.     FOR i IN 1..k:
49.         λ_i, v_i = power_iteration(A, random_v)
50.         A = A - λ_i v_i v_iᵀ                // deflation：压掉已求出的方向
51.     RETURN {λ_i, v_i}
52.
53. // ============ 诊断：这个矩阵好不好解 ============
54. FUNCTION condition_number(A):
55.     s = svd(A).s
56.     RETURN s[0] / s[-1]                     // 线性方程组的误差放大倍数
57. // 正规方程法会把 κ 平方：solve(XᵀX, Xᵀy) 的 κ = κ(X)²
```

## 复杂度分析
- 特征分解：$\mathcal{O}(n^3)$，常数项远大于 SVD 的对称版本
- SVD（Golub-Kahan）：$\mathcal{O}(mn\min(m,n))$
- 截断 SVD：仍需一次完整 SVD，$\mathcal{O}(mnk)$ 的随机化算法（Halko）适合超大矩阵
- 幂迭代：每步 $\mathcal{O}(\text{nnz}(A))$，总代价 $\mathcal{O}(\text{nnz}(A)\cdot t)$，$t\approx\log(\text{tol})/\log(|\lambda_2/\lambda_1|)$
- Gram 路线（$n\ll m$）：构造 $\mathcal{O}(n^2m)$，特征分解 $\mathcal{O}(n^3)$，内存 $\mathcal{O}(n^2)$ 而非 $\mathcal{O}(m^2)$

## 实现要点
1. **能用 SVD 就别用 `eig`**：`eig` 对非对称矩阵返回复数、对缺陷矩阵返回病态特征向量；SVD 永远存在且数值稳定。
2. **不要显式构造 $A^\top A$**：条件数会被平方，float32 下 $\kappa(A)>10^4$ 就基本不可用。
3. **`eigh` 返回升序**：想拿主成分必须自己翻转，且要同时翻转向量列，否则值和对不上。
4. **奇异值不会是精确 0**：判断数值秩要用相对阈值（如 $\sigma_i < \sigma_1\cdot n\cdot\varepsilon_{\text{mach}}$），不要写 `s == 0`。
5. **幂迭代的收敛判据是残差**：Rayleigh 商在谱间隔小时看起来「早就收敛」，实际上向量还没转过去。
6. **符号是不确定的**：$u_i$ 与 $v_i$ 同时取负不改变 $A$，比较两次分解结果前必须先对齐符号。
7. **deflation 会累积误差**：求超过 3~4 个特征对时改用子空间迭代（QR 迭代）或直接调 LAPACK。
