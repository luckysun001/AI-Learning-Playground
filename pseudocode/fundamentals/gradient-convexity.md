# 梯度与凸性：数值微分 / Jacobian·Hessian / 凸性判据 / 鞍点判定

## 输入
- $f:\mathbb{R}^n\to\mathbb{R}$：目标函数（可微，最好二阶可微）
- $\nabla f$、$H=\nabla^2f$：解析梯度与 Hessian（若可得）
- $h$：差分步长
- $\epsilon_{\text{mach}}$：机器精度（float64 约 $2.2\times10^{-16}$）
- $\mathcal{X}$：待检验的区域（有界闭集）

## 输出
- $\hat g,\hat J,\hat H$：数值梯度 / Jacobian / Hessian
- $\mathbb{1}[\text{convex}]$：凸性判定及其依据
- 驻点类型：局部极小 / 局部极大 / 鞍点 / 退化

## 伪代码
```
1. // ============ 数值微分：步长有最优值，不是越小越好 ============
2. FUNCTION forward_diff(f, x, h):
3.     FOR i IN 1..n:
4.         g[i] = (f(x + h·e_i) - f(x)) / h
5.     RETURN g
6. // 误差 = h/2·|f''| + 2ε|f|/h  → 最优 h* = 2·sqrt(ε|f|/|f''|)，误差 O(√ε)
7.
8. FUNCTION central_diff(f, x, h):
9.     FOR i IN 1..n:
10.        g[i] = (f(x + h·e_i) - f(x - h·e_i)) / (2h)
11.    RETURN g
12. // 误差 = h²/6·|f'''| + 2ε|f|/h → 最优 h* = (3ε|f|/|f'''|)^(1/3)，误差 O(ε^(2/3))
13. // 中心差一步就把误差从 1e-8 压到 1e-11，代价只是多一次函数求值
14.
15. // ============ Jacobian 与 Hessian ============
16. FUNCTION numerical_jacobian(F, x, h):
17.     FOR j IN 1..n:
18.         J[:, j] = (F(x + h·e_j) - F(x - h·e_j)) / (2h)   // 逐列
19.     RETURN J                                        // shape: (m, n)
20.
21. FUNCTION numerical_hessian(grad_fn, x, h):
22.     FOR j IN 1..n:
23.         H[:, j] = (grad_fn(x + h·e_j) - grad_fn(x - h·e_j)) / (2h)
24.     RETURN (H + Hᵀ) / 2                              // 强制对称，消掉舍入差
25. // 二阶偏导可交换 ⇒ H 必须对称；不对称说明步长太大或实现有 bug
26.
27. // ============ 方向导数 = 梯度投影 ============
28. FUNCTION directional_derivative(f, grad, x, d, h):
29.     d = d / ||d||                                     // 必须是单位向量
30.     RETURN (f(x + h·d) - f(x)) / h                    // 数值
31. // 解析值 = ∇f(x)·d
32. // max_{||d||=1} ∇f·d = ||∇f||  （d 与 ∇f 同向）
33. // min_{||d||=1} ∇f·d = -||∇f|| （d = -∇f/||∇f||，即最速下降方向）
34.
35. // ============ 凸性的三个等价判据（可微时）============
36. FUNCTION is_convex(f, grad, hess, domain, trials):
37.     // 判据 1：定义（Jensen）——对任意 x, y, t∈[0,1]
38.     //   f(t·x + (1-t)·y) ≤ t·f(x) + (1-t)·f(y)
39.     FOR sample (x, y, t) IN domain:
40.         IF f(t·x + (1-t)·y) > t·f(x) + (1-t)·f(y) + tol:
41.             RETURN FALSE
42.
43.     // 判据 2：一阶条件——凸 ⟺ 函数总在切平面之上
44.     //   f(y) ≥ f(x) + ∇f(x)·(y-x)   ∀x,y
45.     FOR sample (x, y) IN domain:
46.         IF f(y) < f(x) + grad(x)·(y-x) - tol:
47.             RETURN FALSE
48.
49.     // 判据 3：二阶条件（最灵敏，一步搞定）
50.     FOR sample x IN domain:
51.         IF min(eigvalsh(hess(x))) < -tol:
52.             RETURN FALSE
53.     RETURN TRUE
54. // 注意：判据 1、2 靠采样只能「否证」；判据 3 直接看局部曲率，是可靠判据
55. // 陷阱：随机线段采样抓不到所有非凸方向，检出率 ≈ 负曲率方向所占比例
56.
57. // ============ 驻点分类 ============
58. FUNCTION classify_stationary(f, grad, hess, x):
59.     IF ||grad(x)|| > tol:
60.         RETURN "非驻点"
61.     w = eigvalsh(hess(x))
62.     IF all(w > 0):  RETURN "局部极小"
63.     IF all(w < 0):  RETURN "局部极大"
64.     IF any(w > 0) AND any(w < 0):  RETURN "鞍点"
65.     // 有零特征值：二阶信息不足，要看更高阶项
66.     // 例：f=x³ 在 0 处 f'=f''=0，符号由三阶项决定 → 拐点，既非极小也非极大
67.     RETURN "退化，需高阶判据"
68.
69. // ============ 高维为什么罕见「真极小」============
70. // 若驻点处 Hessian 的 n 个特征值近似独立、正负各半，则
71. //   P(全为正) ≈ 2^(-n)
72. // n=64 时约 5e-20。所以高维非凸优化的主要障碍是鞍点，不是局部极小。
73. // 实测：随机对称矩阵（GOE）负特征值占比稳定在 0.5，最小特征值随 n 变负。
74.
75. // ============ 梯度消失的连乘模型 ============
76. FUNCTION backprop_grad_scale(depth, act):
77.     ratio = 1
78.     FOR layer IN 1..depth:
79.         ratio = ratio * act'(z_layer) * ||W_layer||
80.     RETURN ratio
81. // sigmoid：act' ≤ 1/4 ⇒ 20 层就是 (1/4)^20 ≈ 9e-13
82. // ReLU + He 初始化（W ~ N(0, 2/fan_in)）：||W||·act' 的期望 ≈ 1，尺度得以保持
```

## 复杂度
- 数值梯度：$n$ 次函数求值（前向）或 $2n$ 次（中心）
- 数值 Jacobian：$2n$ 次 $F$ 求值，输出 $m\times n$
- 数值 Hessian：$2n$ 次梯度求值；若用差分梯度则是 $4n^2$ 次函数求值
- 凸性判据 3：每个采样点一次 `eigvalsh`，$O(n^3)$

## 备注
- 反向传播就是「反向模式自动微分」：一次前向 + 一次反向，拿到全部 $n$ 个偏导，代价 $O(1)$ 倍前向。这是它比数值微分（$2n$ 次前向）快 $n$ 倍的根本原因。
- Hessian 在深度学习里几乎不显式构造（$n^2$ 内存）。实际用 Hessian-vector product $Hv=\nabla(\nabla f\cdot v)$，代价约 2 倍反向传播。
