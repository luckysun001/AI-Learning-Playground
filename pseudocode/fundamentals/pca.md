# 主成分分析（PCA）：由特征分解 / SVD 实现

## 输入
- $X\in\mathbb{R}^{n\times d}$：样本矩阵（$n$ 个样本，$d$ 个特征）
- $k$：保留的主成分个数
- $\text{standardize}$：是否先做 z-score 标准化（默认 True）

## 输出
- $V_k\in\mathbb{R}^{d\times k}$：前 $k$ 个主成分方向（载荷）
- $Z\in\mathbb{R}^{n\times k}$：降维后的得分
- $\text{evr}\in\mathbb{R}^k$：各主成分的解释方差比
- $\mu,\ \sigma$：中心化 / 标准化用的统计量

## 伪代码
```
1. // ============ 路线 1：协方差矩阵特征分解（教科书定义）============
2. FUNCTION pca_cov(X, k):
3.     μ = mean(X, axis=0)
4.     Xc = X - μ                              // 必须中心化，否则 PC1 ≈ 均值方向
5.     C = Xcᵀ · Xc / (n - 1)                  // d×d 协方差
6.     λ, V = eigh(C)                          // 实对称 → 实数、正交
7.     按 λ 降序重排 λ 和 V 的列
8.     Z = Xc · V[:, :k]
9.     RETURN V[:, :k], Z, λ[:k]/Σλ
10.
11. // ============ 路线 2：SVD（推荐，不平方条件数）============
12. FUNCTION pca_svd(X, k):
13.     Xc = X - mean(X)
14.     U, s, Vᵀ = svd(Xc)                      // 只需右奇异向量
15.     λ = s² / (n - 1)                        // 与路线 1 的特征值完全一致
16.     Z = U[:, :k] · diag(s[:k])              // 等价于 Xc · V[:, :k]
17.     RETURN Vᵀ[:k]ᵀ, Z, λ[:k]/Σλ
18.
19. // ============ 路线 3：Gram 矩阵（n ≪ d 时省内存）============
20. FUNCTION pca_gram(X, k):
21.     Xc = X - mean(X)
22.     G = Xc · Xcᵀ                            // n×n，而不是 d×d
23.     λ, A = eigh(G)
24.     取最大的 k 个 λ 及对应列 A
25.     V = Xcᵀ · A / sqrt(λ)                   // 由 Gram 特征向量还原右奇异向量
26.     RETURN V, A · sqrt(λ), λ[:k]/Σλ
27.
28. // ============ 预处理：标准化 ============
29. FUNCTION maybe_standardize(X):
30.     IF 各特征量纲不同 THEN
31.         X = (X - mean(X)) / std(X)          // 否则量纲大的列独占 PC1
32.     RETURN X
33.
34. // ============ 白化（PCA whitening）============
35. FUNCTION whiten(X, eps=1e-8):
36.     Xc = X - mean(X)
37.     λ, V = eigh(cov(Xc))
38.     Z = Xc · V                              // 旋转到主成分坐标
39.     Z = Z / sqrt(max(λ, eps))               // 缩放回单位方差
40.     RETURN Z · Vᵀ                           // 转回原坐标系：cov = I
41.
42. // ============ 选 k ============
43. FUNCTION choose_k(evr, target=0.95):
44.     RETURN 最小的 k 使 cumsum(evr)[k] ≥ target
45. // 但必须对照谱间隔：若 λ_k 与 λ_{k+1} 之差小于采样噪声 √(d/n)·λ_1，
46. // 这个 k 是不可信、不可解释的
```

## 复杂度分析
- 路线 1：协方差 $\mathcal{O}(nd^2)$ + 特征分解 $\mathcal{O}(d^3)$，内存 $\mathcal{O}(d^2)$
- 路线 2：SVD $\mathcal{O}(nd\min(n,d))$，内存 $\mathcal{O}(nd)$，数值最稳
- 路线 3：Gram $\mathcal{O}(n^2d)$ + 特征分解 $\mathcal{O}(n^3)$，内存 $\mathcal{O}(n^2)$
- 白化：与路线 1 同阶，额外一次 $d\times d$ 矩阵乘

## 实现要点
1. **中心化是定义的一部分**，不是可选优化：不中心化时第一主成分指向样本均值方向，解释的是「数据在哪」而不是「数据怎么变」。
2. **标准化取决于量纲**：像素、金额、时长混在一起时必须标准化；同一物理量的不同维度（如都是像素）则不必，标准化反而会放大噪声维度。
3. **样本量不足时白化会过度校正**：$n/d$ 小于 10 时样本协方差本身就病态（Marchenko-Pastur），白化会把噪声方向放大到与信号同权。
4. **主成分的符号任意**：不同库、不同运行可能给出相反的载荷，比较前先对齐符号。
5. **重根 / 近重根时不要解释单个主成分**：只能解释整个子空间；判断标准是谱间隔是否大于采样噪声 $\sqrt{d/n}$。
6. **PCA 是线性方法**：数据在流形上弯曲时（如 Swiss roll），PCA 给出的是投影而不是展开，需要 Isomap / UMAP / autoencoder。
7. **增量场景用 IPCA / 随机化 SVD**：不要为了省内存去采样后重跑，增量更新有专门的秩一更新公式。
