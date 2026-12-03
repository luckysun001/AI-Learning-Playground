# Python 工程化：向量化、视图与拷贝、浮点累加

## 输入
- $X$：待处理的数据（ndarray 或可转成 ndarray 的序列）
- $n$：元素个数；$d$：维度；$\varepsilon_{\text{mach}}$：浮点机器精度
- `dtype`：存储精度（float16 / bfloat16 / float32 / float64）
- `dtype_acc`：累加精度（通常应高于 `dtype`）

## 输出
- 与逐元素实现**数值等价**（在容差内）的结果
- 可预测的峰值内存 $M_{\text{peak}}$
- 可复现的累加误差上界

## 伪代码

```
 1. // ============ 一、向量化决策 ============
 2. FUNCTION vectorize(op, X):
 3.     // 判断值不值得向量化：先估「每元素 Python 开销」与「内存搬运」谁大
 4.     cost_python = n * C_LOOP          // C_LOOP ≈ 100~200 ns（解释器开销）
 5.     cost_numpy  = n * C_ELEM + C_CALL // C_ELEM ≈ 0.3~1 ns；C_CALL ≈ 0.5~1 μs
 6.     IF n < C_CALL / C_LOOP:           // 约 n < 10 时向量化反而更慢
 7.         RETURN loop(op, X)
 8.     RETURN np_op(op, X)
 9. // 拐点随机器变化，但「小数组有固定开销」这条永远成立
10.
11. // ============ 二、避免 O(n²) 的累积拼接 ============
12. FUNCTION collect(items, transform):
13.     // 反例（O(n²) 拷贝：总拷贝量 = n(n+1)/2 个元素）
14.     //   out = empty()
15.     //   FOR x IN items: out = append(out, transform(x))
16.
17.     // 正例：先收集，一次性分配
18.     buf = []
19.     FOR x IN items:
20.         buf.APPEND(transform(x))       // list.append 是均摊 O(1)
21.     RETURN stack(buf)                  // 只分配一次、只拷贝一次
22.
23. // ============ 三、视图 / 拷贝判定 ============
24. FUNCTION shares_memory(A, B):
25.     RETURN A.base IS NOT NULL AND memory_overlap(A, B)
26.
27. // 视图（零拷贝，改它等于改原数组）：
28. //   基本切片 A[i]、A[i:j]、A[::k]；A.T；A.reshape(...)；A.ravel()；A.view(...)
29. // 拷贝（独立内存）：
30. //   A.copy()；A.flatten()；A.astype(...)；布尔索引 A[mask]；花式索引 A[[i,j]]
31.
32. FUNCTION safe_slice(A, sl):
33.     // 只想读局部、又要防止下游误改上游
34.     v = A[sl]
35.     IF downstream_may_mutate:
36.         RETURN v.copy()                // 主动付一次拷贝
37.     v.setflags(write=False)            // 或者声明只读，误改会立刻报错
38.     RETURN v
39.
40. // ============ 四、广播的显式内存预算 ============
41. FUNCTION planned_broadcast(shapes, itemsize):
42.     out_shape = broadcast_shapes(shapes)
43.     elements  = prod(out_shape)
44.     M = elements * itemsize
45.     IF M > MEMORY_BUDGET:
46.         RAISE MemoryError WITH hint="改用分块 / einsum / 代数恒等式"
47.     RETURN M
48. // 典型陷阱：(n,1) 与 (1,n) 运算 ⇒ 中间结果 n×n
49. //   n=1e4 → 763 MB；n=1e5 → 76 GB（必然崩）
50. // 规避手段，按成本从低到高：
51. //   1) 代数变形：Σ|xᵢ-xⱼ| 在排序后可写成 Σ(2k-n+1)xₖ，O(n) 内存
52. //   2) einsum：让库内部按块累加，不落中间数组
53. //   3) 手写分块：每次只处理 B 行，累加到标量/小数组
54.
55. // ============ 五、数值稳定的累加 ============
56. FUNCTION stable_sum(A, dtype_acc):
57.     // 顺序累加：误差随 n 线性增长 ⇒ 相对误差 ≈ n·ε/2
58.     // pairwise：分块递归，误差 ≈ log₂(n)·ε ⇒ 好一个数量级
59.     // Kahan / Neumaier：带补偿项，误差与 n 无关
60.
61.     s = 0; c = 0                          // c 是补偿项
62.     FOR a IN A:
63.         y = a - c
64.         t = s + y
65.         c = (t - s) - y                   // 这次加法丢掉的部分
66.         s = t
67.     RETURN s
68.
69. // 关键：先加小数、后加大数，误差最小
70. //   升序累加 ≈ 1.5e-6，降序累加 ≈ 4.0e-5（差 27 倍，float32，n=2e4）
71. //   混合精度：bf16 存、fp32 累加，是「省显存但不丢精度」的标准做法
72.
73. // ============ 六、向量化会改变末位 ============
74. FUNCTION assert_numerically_equivalent(f_ref, f_new, rtol, atol):
75.     // 累加顺序变了，结果就不可能逐位相等
76.     //   循环  vs np.dot：float32 相对差 ≈ 1e-5，float64 ≈ 1e-15
77.     ok = all(|f_new(x) - f_ref(x)| <= atol + rtol * |f_ref(x)|)
78.     // 想验证「确实走了同一条路径」，反而要断言逐位相等
79.     same_path = all(f_new(x) == f_ref(x))
80.     RETURN ok, same_path
81.```

## 复杂度与误差备忘

| 写法 | 时间 | 峰值内存 | 相对误差（float32） |
|---|---|---|---|
| Python 循环逐元素 | $O(n)$ × 200 ns | $O(1)$ | $O(n\varepsilon)$ |
| 向量化单趟 | $O(n)$ × 0.3 ns | $O(n)$ | 取决于归约顺序 |
| 循环 `append` | $O(n^2)$ | $O(n)$ | — |
| 广播成 $n\times n$ | $O(n^2)$ | $O(n^2)$ | — |
| 顺序累加 | $O(n)$ | $O(1)$ | $1.9\times10^{-5}$（$n=2\times10^4$） |
| pairwise（`np.sum`） | $O(n)$ | $O(\log n)$ | $3.3\times10^{-9}$ |
| Kahan / `fsum` | $O(n)$ | $O(1)$ | 0（精确） |
