# Python 工程化：浮点断言、随机种子、类型标注与可复现性

## 输入
- `actual` / `desired`：被测值与参考值（标量或数组）
- `rtol` / `atol`：相对 / 绝对容差
- `seed`：随机种子（整数或 `SeedSequence`）
- `fn`：待检查的实验函数

## 输出
- 判定结果（PASS / FAIL）与「这条断言能捕捉多大的 bug」
- 逐位可复现的随机流
- 结构化类型契约（而不是绑死具体类）

## 伪代码

```
 1. // ============ 一、浮点比较的唯一正确写法 ============
 2. FUNCTION allclose(actual, desired, rtol, atol):
 3.     // 判据（numpy / pytest 同构）：
 4.     //   |actual - desired| <= atol + rtol * |desired|
 5.     RETURN all(abs(actual - desired) <= atol + rtol * abs(desired))
 6.
 7. FUNCTION choose_tolerance(scale, eps, n_ops):
 8.     // rtol 的最小合理值：误差是累积出来的，不是凭空出现的
 9.     IF scale == 0:
10.         RETURN atol = n_ops * eps        // 比较接近 0 的量，rtol 完全失效
11.     RETURN rtol = max(DEFAULT_RTOL, n_ops * eps)
12. // 经验法则：
13. //   float64 + 百次运算  ⇒ rtol = 1e-12
14. //   float32 + 百次运算  ⇒ rtol = 1e-5
15. //   bf16   + 百次运算  ⇒ rtol = 1e-2
16. //   任何精度，比较「应为 0」的量 ⇒ 必须显式给 atol
17.
18. // ============ 二、容差 = 承认的误差预算 ============
19. FUNCTION detectability(delta, rtol):
20.     // 若实现有相对偏差 delta，则 |a-d| = delta·|d|
21.     // 判据退化为 delta·|d| <= rtol·|d|  ⇒ delta <= rtol
22.     RETURN (delta <= rtol)               // 能过 ≡ 抓不到
23. // 结论：临界 rtol 精确等于 delta。
24. //   rtol=1e-2 的测试 = 声明「1% 以内的错都算对」
25. //   rtol=1e-5 的测试抓不到 1e-6 的 bug
26. // 如果测试必须放宽到 1e-2 才绿，先怀疑实现，而不是调容差
27.
28. // ============ 三、随机流：作用域就是隔离边界 ============
29. FUNCTION bad_seed(seed):
30.     global_rng.seed(seed)
31.     // 问题：任何 import 的库都可能消耗这个全局流
32.     //       调用顺序一变，结果就变，且无法定位
33.     RETURN global_rng.normal()
34.
35. FUNCTION good_seed(seed):
36.     rng = new_rng(seed)                  // 局部对象，不进全局状态
37.     RETURN rng.normal()
38.
39. FUNCTION reproducible_parallel(seed, n_workers):
40.     // 反例：seed + i —— 相邻种子不保证独立
41.     // 正例：spawn 出 n 个统计独立的子流
42.     children = SeedSequence(seed).spawn(n_workers)
43.     FOR i IN 0..n_workers-1:
44.         worker[i].rng = new_rng(children[i])
45.     // 关键性质：再多 spawn 几个，已有子流的值逐位不变
46.
47. // ============ 四、结构化的类型标注 ============
48. PROTOCOL ArrayLike:
49.     shape: tuple
50.     __array__(dtype) -> ndarray
51.
52. FUNCTION summarize(x: ArrayLike) -> str:
53.     // 只依赖协议声明的能力 ⇒ ndarray / torch.Tensor / 稀疏矩阵 / 自定义类都能进
54.     arr = asarray(x, dtype=float)
55.     RETURN f"shape={x.shape} mean={arr.mean()}"
56.
57. // 反例：FUNCTION f(x: ndarray)
58. //   运行时完全能接受 torch.Tensor，但注解制造了一个不存在的约束，
59. //   IDE 与类型检查器会对正确用法报错
60.
61. // ============ 五、可复现性的自动检查 ============
62. FUNCTION check_reproducible(fn, args, kwargs):
63.     a = fn(args, kwargs)
64.     b = fn(args, kwargs)
65.     RETURN bit_identical(a, b), max_abs_diff(a, b)
66.
67. // 加进测试能抓住三类问题：
68. //   1) 忘了把 seed 传下去（内部用了默认随机）
69. //   2) 用了全局随机（顺序一变就漂）
70. //   3) 依赖 set / dict 的迭代顺序（哈希随机化下每次不同）
71.
72. // ============ 六、一次实验的最小记录 ============
73. FUNCTION record_experiment(fn, config):
74.     RETURN {
75.         "code":    git_commit_hash(),
76.         "env":     {python, numpy, blas, device},
77.         "seed":    config.seed,
78.         "config":  config,
79.         "metrics": fn(config),
80.     }
81. // 只记 metrics 不记 code + env 的日志，三个月后无法复现
82.```

## 容差速查

| 场景 | 推荐写法 |
|---|---|
| float64、几十次运算 | `rtol=1e-12, atol=0` |
| float32 输出 vs float64 参考 | `rtol=1e-5, atol=0` |
| bf16 输出 vs float32 参考 | `rtol=1e-2, atol=0` |
| 理论值为 0（如梯度、残差） | `atol=<量级>, rtol=0` |
| 验证「走的是同一条代码路径」 | `assert a == b`（逐位相等） |
| 概率/分布比较 | 用 KL 或 TV 距离，不要逐元素比 |
