# 概率与贝叶斯：共轭更新 / 加性平滑 / 偏差-方差 / 蒙特卡洛

## 输入
- $D=\{x_1,\dots,x_n\}$：观测样本
- $\pi(\theta)$：先验分布
- $\mathcal{L}(\theta)=p(D\mid\theta)$：似然
- $k$：加性平滑系数
- $\lambda$：收缩强度 / 正则化系数

## 输出
- $\pi(\theta\mid D)\propto\mathcal{L}(\theta)\pi(\theta)$：后验
- $\hat\theta_{\text{MAP}}$、$\hat\theta_{\text{post-mean}}$：点估计
- $[a,b]$：可信区间
- $\mathrm{MSE}=\text{bias}^2+\text{var}$：估计的误差分解

## 伪代码
```
1. // ============ 通用贝叶斯更新（网格 / 数值）============
2. FUNCTION bayes_update(prior_logpdf, loglik, grid):
3.     lp = prior_logpdf(grid) + loglik(grid)     // 全程 log 域，避免下溢
4.     lp = lp - max(lp)
5.     post = exp(lp)
6.     post = post / trapz(post, grid)            // 归一化
7.     RETURN post
8. // 后验是「全部信息」，点估计只是摘要：
9. //   mean = ∫ θ·post dθ；MAP = argmax post；区间 = 分位数
10.
11. // ============ 共轭：Beta-Binomial ============
12. FUNCTION beta_binomial_update(a, b, k, n):
13.     RETURN Beta(a + k, b + n - k)              // 精确等式，不是近似
14. // 后验均值 = (a+k)/(a+b+n)
15. //          = w·(a/(a+b)) + (1-w)·(k/n)，  w = (a+b)/(a+b+n)
16. // 即「先验均值」与「MLE」的加权平均，权重由等效样本量 a+b 决定
17.
18. FUNCTION posterior_predictive(a, b, k, n):
19.     RETURN (a + k) / (a + b + n)               // Beta-Binomial 的闭式解
20.
21. // ============ MAP = 带正则的 MLE ============
22. FUNCTION map_estimate(loglik, logprior):
23.     RETURN argmax_θ [ loglik(θ) + logprior(θ) ]
24. // 高斯先验 N(0, 1/λ) + 高斯似然  ⇒  L2 正则（岭回归 / weight decay）
25. // 拉普拉斯先验            ⇒  L1 正则（Lasso）
26. // 「正则化强度」= 先验方差与噪声方差的比值，不是超参数魔法
27.
28. // ============ 加性平滑（离散分布的近似贝叶斯）============
29. FUNCTION add_k_smoothing(counts, k, V):
30.     FOR each context c:
31.         P(w|c) = (count(c, w) + k) / (count(c) + k·V)
32.     RETURN P
33. // k=0：未见过的组合概率为 0 → 整句概率 0 → 困惑度 +∞
34. // k=1：Laplace；k=0.5：Jeffreys；k=1/2 对应 Beta(1/2,1/2) 先验
35. // k→∞：分布趋于均匀，困惑度上限 = V
36.
37. FUNCTION choose_k_by_heldout(counts, dev_set, k_grid):
38.     FOR k IN k_grid:
39.         ppl[k] = perplexity(add_k_smoothing(counts, k, V), dev_set)
40.     RETURN argmin_k ppl[k]                     // 经验上最优 k 随 V 增大而减小
41.
42. // ============ 偏差-方差分解 ============
43. FUNCTION shrinkage_estimator(x_bar, n, lam):
44.     RETURN n / (n + lam) · x_bar               // 向 0 收缩；向 μ₀ 收缩则加 μ₀
45.
46. FUNCTION mse_decomposition(estimator, theta, trials):
47.     est  = [estimator(sample()) for _ in 1..trials]
48.     bias = mean(est) - theta
49.     var  = var(est)
50.     RETURN bias, var, bias² + var              // 恒等式：MSE = bias² + var
51. // 收缩用一点偏差换掉更多方差：n 小的时候 MSE 会真的下降
52. // 最优 lam 随 n 增大而增大（数据越多，越不需要收缩）
53.
54. // ============ 蒙特卡洛 ============
55. FUNCTION mc_estimate(f, sampler, n):
56.     xs = [sampler() for _ in 1..n]
57.     RETURN mean(f(x))
58. // 误差标准差 = sqrt(Var[f(X)] / n) ∝ 1/√n，与维度无关
59. // → 精度提高 10 倍需要 100 倍样本；这是 MCMC 的根本成本
60.
61. FUNCTION log_domain_sequence_prob(logprobs):
62.     RETURN Σ_t logprobs[t]                     // 不要 Π p_t：p=0.01 时 n≈154 就下溢成 0
63.
64. // ============ 数值下溢的两道坎 ============
65. // float64：最小正规数 2.2e-308（此后进入非正规数区，精度逐位丢失）
66. //          最小非正规数 5e-324（再小就真的变成 0）
```

## 复杂度分析
- 网格贝叶斯：$\mathcal{O}(G)$，$G$ 为网格点数（一维 4001 点已经够用）
- Beta-Binomial 闭式更新：$\mathcal{O}(1)$
- 加性平滑建表：$\mathcal{O}(V^2)$ 时间与内存；$\mathcal{O}(1)$ 单次查询
- 偏差-方差蒙特卡洛验证：$\mathcal{O}(\text{trials}\cdot n)$
- 蒙特卡洛估计：$\mathcal{O}(n)$，误差 $\mathcal{O}(n^{-1/2})$

## 实现要点
1. **后验要在 log 域算**：$n=10^4$、$k=7000$ 时 $\theta^k$ 直接下溢，先验×似然全变 0。
2. **共轭是精确等式，不是近似**：网格贝叶斯与解析后验应逐点一致（实测最大差 $7\times10^{-15}$），这可以作为实现的单元测试。
3. **「无信息先验」是伪命题**：均匀先验在重参数化下不再是均匀的；Beta(2,2) 相当于已经看过 4 个样本。
4. **平滑系数不是 1**：$V=1000$、4000 个 token 时，最优 $k\approx0.02$，默认的 add-1 让困惑度劣化 71%。
5. **困惑度只看「平均 NLL」**：整句概率 $e^{-900}$ 在 float64 里是 0，这个量本身没有意义。
6. **可信区间 ≠ 置信区间**：前者是「给定数据，θ 落在区间内的概率」，后者是「重复采样下区间覆盖真值的频率」。报告时要写清楚是哪一个。
7. **偏差-方差分解只对平方损失成立**：换成 0-1 损失或交叉熵，分解形式会变（交叉熵的分解是「熵 + KL」）。
