# Python 工程化（下）：浮点断言、随机种子与可复现性

## 1. 核心概念

一个测试「通过」有三种失效方式，而且都不报错：

| 失效方式 | 表现 | 后果 |
|---|---|---|
| 断言太松 | 实现有 bug 仍然绿 | 测试给你虚假的安全感 |
| 断言太紧 | 换机器/换版本就红 | 团队学会「忽略这个红」 |
| 根本没测到 | 覆盖率不包含出错路径 | 与没写测试等价 |

这三件事看起来是「测试技巧」，其实都是**可计算的**：

- **太松**有精确的量化标准：`rtol` 就是你能放过的最小相对偏差。`rtol=1e-2` 的测试等于声明「1% 以内的错误算对」；`rtol=1e-5` 抓不到 `1e-6` 的 bug。这不是比喻，是判据的直接推论（§2.2）。
- **太紧**有明确的物理来源：浮点误差。float32 的机器精度 $\varepsilon=1.2\times10^{-7}$ 已经大于 `assert_allclose` 的默认 `rtol=1e-7`，所以拿 float32 的输出跑默认容差的测试，结果取决于运气。
- **没测到**可以部分自动化：把「同一输入跑两次，逐位比较」加进测试，能抓住「忘了传 seed」「用了全局随机」「依赖字典顺序」三类问题。

这一篇的核心是两句话：

> **断言的容差 = 你承认的误差预算。**
> **种子的作用域 = 实验的隔离边界。**

两者都必须显式写出来。写不出来，说明你还没想清楚这个实验到底在保证什么。

## 2. 数学原理

### 2.1 `assert_allclose` 的判据是一条直线

NumPy（以及 pytest、`math.isclose`）用的是同一条判据：

$$|\text{actual}-\text{desired}|\le\text{atol}+\text{rtol}\cdot|\text{desired}|.$$

把它看成 $|\text{desired}|$ 的函数，右边是一条**截距为 atol、斜率为 rtol 的直线**。这条直线决定了「多大的误差还算对」：

```
允许的误差
    │            ╱ 斜率 = rtol
    │          ╱
    │        ╱
    │──────╱───────────  ← atol（desired=0 时的容差）
    └────────────────── |desired|
```

两个参数各管一段:

- **`rtol` 管大数**：$|\text{desired}|\gg\text{atol}/\text{rtol}$ 时，容差近似为 $\text{rtol}\cdot|\text{desired}|$，是相对的；
- **`atol` 管接近 0 的数**：$|\text{desired}|\to0$ 时，相对容差趋于 0，只有 `atol` 兜底。

默认值是 `rtol=1e-7, atol=0`——**没有兜底**。所以任何「理论值应该是 0」的比较（梯度、残差、正则项）都会在默认参数下失败，哪怕偏差只有 $10^{-20}$。

> 实测：
>
> | 比较 | 相对误差 | 默认参数 | 加 atol |
> |---|---|---|---|
> | $10^{-9}$ vs $10^{-8}$ | 0.90 | FAIL（超出 $9\times10^6$ 倍） | `atol=1e-8` → PASS |
> | $10^{-20}$ vs $0$ | $\infty$ | FAIL | `atol=1e-19` → PASS |
> | $0$ vs $0$ | 未定义 | PASS（$0\le0$） | — |

### 2.2 `rtol` 精确等于灵敏度下限

设被测实现有一个**相对偏差** $\delta$，即 $\text{actual}=\text{desired}(1+\delta)$。代入判据：

$$|\text{desired}\cdot\delta|\le\text{atol}+\text{rtol}\cdot|\text{desired}|.$$

取 $\text{atol}=0$，两边除以 $|\text{desired}|$：

$$|\delta|\le\text{rtol}.$$

**所以「能通过」等价于「偏差不超过 rtol」**。临界值精确等于 $\delta$，没有常数因子。

> 实测：注入偏差 $\delta$ 后二分搜索临界 rtol，比值 $\text{critical\_rtol}/\delta$ 在 $\delta=10^{-1},10^{-2},10^{-3},10^{-6},10^{-9}$ 时都是 **1.0000**（$\delta=10^{-12}$ 时为 1.0002，是二分到机器精度边缘的残差）。

这个等式给出三条立即可用的结论：

1. **`rtol` 是「我打算放过多大的错误」的精确声明**。把它当成格式参数随手填 `1e-2`，等于声明「1% 的偏差无所谓」——那就不该写这个断言。
2. **测试的灵敏度下限可以反推**：想抓住 $10^{-6}$ 的实现 bug，`rtol` 必须 $<10^{-6}$。
3. **测试反复放宽容差才变绿，是危险信号**。那不是「数值不稳定」，是断言在迁就实现。

### 2.3 为什么接近 0 必须用 `atol`

相对误差 $\delta_{\text{rel}}=|a-d|/|d|$ 在 $d\to0$ 时**发散**。同样 $10^{-9}$ 的绝对扰动：

| desired | 相对误差 | 默认 rtol=1e-7 的判定 |
|---|---|---|
| $1$ | $10^{-9}$ | PASS |
| $10^{-3}$ | $10^{-6}$ | FAIL |
| $10^{-8}$ | $10^{-1}$ | FAIL |
| $0$ | $\infty$ | FAIL |

所以**「误差小」和「误差相对小」是两件事**。当参考值的量级跨好几个数量级（比如一批不同 scale 的损失、混合精度的中间量），用相对容差会让小量级的那部分永远失败。正确做法是按量级分组，或者用「相对 + 绝对」的混合容差：

$$|a-d|\le\text{atol}+\text{rtol}\cdot|d|,\qquad\text{atol}\approx\text{数据噪声本底}.$$

### 2.4 float32 的输出不能用 float64 的容差

float32 的机器精度是

$$\varepsilon_{32}=2^{-23}\approx1.19\times10^{-7}.$$

而 `assert_allclose` 的默认 `rtol=1e-7` 比它还小。也就是说，**一个 float32 结果与「精确值」的偏差，在默认参数下必然被判为不等**——不管你的实现多正确。

> 实测：1000 个标准正态样本，float32 求和 $-48.02827072$，float64 求和 $-48.02827719$，相对差 $1.35\times10^{-7}$。默认 `rtol=1e-7` → FAIL。

合理容差应按「运算次数 × 精度」估：

$$\text{rtol}\gtrsim\sqrt{n_{\text{ops}}}\cdot\varepsilon_{\text{dtype}}.$$

$n_{\text{ops}}=100$ 时：float64 给 $10^{-15}$，float32 给 $10^{-6}$，bf16 给 $10^{-2}$。注意这个估计用的是 $\sqrt{n}$ 而不是 $n$：误差累积有随机抵消，最坏情况界 $n\varepsilon$ 过于悲观，实践中按 $\sqrt n$ 估更接近实测（这也是「标准误差」的做法）。

### 2.5 结合律失效：求和结果本身就是顺序的函数

浮点加法不满足结合律。三个最小的反例：

| 表达式 | $(a+b)+c$ | $a+(b+c)$ |
|---|---|---|
| $0.1+0.2+0.3$ | `0.6000000000000001` | `0.6` |
| $10^{16}-10^{16}+1$ | `1.0` | `0.0` |
| $10^{-16}+1-1$ | `0.0` | `1e-16` |

第二行最刺眼：**差 1.0**，不是「末位不同」，是量级完全不同。原因是 $10^{16}$ 与 $10^{16}-1$ 在 float64 下是同一个数（ulp 为 2），所以 $-10^{16}+1$ 先算就丢了 1。

这意味着「求和」不是数学上的求和，而是「按某个顺序做了一串舍入加法」。顺序由内存布局、分块大小、线程数决定（见[上一篇 §2.5](python-vectorization-and-floating-point.md)）。所以：

- **不能对求和结果断言逐位相等**；
- **可以对齐的只有「误差界」**，也就是容差。

### 2.6 随机流：`SeedSequence` 为什么能保证独立

朴素做法 `np.random.seed(s)` 用的是梅森旋转（MT19937），它的状态是一个 624 个 32 位整数的大数组。「种子 $s$」只是把状态初始化成某个点。两个相邻种子初始化出的状态**在统计上没有独立性保证**——它们只是同一台确定性机器的两个相邻入口。

`SeedSequence` 的思路不同：它把一个整数种子**扩展成一个高熵的初始状态池**，并用一个可证明分布良好的哈希（`SeedSequence` 的混合函数）来做扩展。`spawn(k)` 从这个池里切出 $k$ 个**互不重叠**的子序列：

$$\text{entropy}\longrightarrow\underbrace{\text{pool}}_{\text{128 bit}\times n}\longrightarrow\{c_0,c_1,\dots,c_{k-1}\}.$$

关键性质：**子流的值只取决于它自己的序号，与 `spawn(k)` 里的 $k$ 无关**。所以「原来 spawn 4 个，后来改成 spawn 6 个」，前 4 个子流的值逐位不变——这让「加一个并行 worker」不影响已有实验。

> 实测：`SeedSequence(42).spawn(4)` 得 4 条子流；再 `spawn(6)` 取前 4 条，与之前**逐位相同**，且 4 条彼此不同。

对比 `seed+i` 的做法：种子变成 $s,s+1,s+2,\dots$，没有任何独立性保证，而且「多加一个 worker」会让原本的 $s+2$ 变成别人的种子。**这是并行实验不可复现的常见根因。**

## 3. 伪代码实现

参见 [`pseudocode/fundamentals/testing-reproducibility.md`](../../pseudocode/fundamentals/testing-reproducibility.md)。

核心是三段：容差选取规则、`spawn` 的并行随机流、可复现性的自动检查。

## 4. 关键细节与调优

### 4.1 容差速查表

| 场景 | 推荐写法 |
|---|---|
| float64，几十次运算 | `rtol=1e-12, atol=0` |
| float64，$10^6$ 次以上运算 | `rtol=1e-9, atol=0` |
| float32 输出 vs float64 参考 | `rtol=1e-5, atol=0` |
| bf16 输出 vs float32 参考 | `rtol=1e-2, atol=0` |
| 理论值为 0（梯度、残差、正则项） | `atol=<量级>, rtol=0` |
| 概率分布比较 | 用 KL / TV 距离，不要逐元素比 |
| 验证「走的是同一条代码路径」 | `assert a == b`（逐位相等） |

最后一行值得强调：**大部分时候你要的是「接近」，但有时你要的恰恰是「完全相同」**。比如验证「我的向量化实现确实是按原来的累加顺序算的」，逐位相等才是正确断言——一旦不相等，说明顺序变了，性能特性也跟着变了。

### 4.2 不要混用三套比较 API

`np.testing.assert_allclose`、`pytest.approx`、`math.isclose` 的默认参数**都不一样**：

| API | 默认 `rel` | 默认 `abs` |
|---|---|---|
| `np.testing.assert_allclose` | `1e-7` | `0` |
| `pytest.approx` | `1e-6` | `1e-12` |
| `math.isclose` | `1e-9` | `0.0` |

同一个断言换个 API 就从绿变红，而没人知道为什么。**一个项目里只选一套，并把它包成有语义名字的辅助函数**：

```python
def assert_close_f32(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)
```

函数名就说明了容差来源，比在每个测试里手写 `rtol=...` 可维护得多。

### 4.3 `np.random.seed` 是全局可变状态

```python
np.random.seed(0)
x = np.random.random(3)      # 你以为这 3 个数只取决于 seed=0
```

实际上它们取决于「在 `seed(0)` 之后全局流被消耗了多少次」。任何一行 import 的库代码、任何一次数据加载，都可能消耗全局流。于是：

- 测试单独跑通过，整个套件跑失败（前面的测试消耗了全局流）；
- 加一个无关的测试，另一个测试就红了。

正确写法是把随机流变成**显式参数**：

```python
def make_data(n, seed=0):
    rng = np.random.default_rng(seed)   # 局部对象，不碰全局状态
    return rng.normal(size=n)
```

`default_rng` 返回的 `Generator` 是普通对象，生命周期清晰、可传递、可丢弃。

### 4.4 抽样是流式的：多加一次调用，后面全部错位

> 实测：`default_rng(0).normal(size=4)` 得 `[0.12573, -0.132105, 0.640423, 0.1049]`；如果在中间多抽一个数，同一位置得到的是 `[-0.132105, 0.640423, 0.1049, -0.535669]`——**整体左移一位**。

这解释了一类最常见的困惑：「我只加了一行数据增强，为什么结果全变了？」

因为它改变了抽样次数，后面所有数都错位了。这不是 bug，是流式 PRNG 的定义。**推论**：

- 想「加东西不影响已有结果」，必须用独立的 `Generator` 实例（每个模块一个）；
- 想让实验结果可比，必须**同时固定代码版本**——只固定 seed 不够。

### 4.5 用 `Protocol` 标注行为，而不是类型

```python
def summarize(x: np.ndarray) -> str:   # ❌ 太窄
    ...
```

这个注解在运行时什么都不做，但会给类型检查器和 IDE 一个错误信号：`torch.Tensor`、`scipy.sparse` 矩阵、pandas 的 `Series` 都能被 `np.asarray` 接受，却都会被标红。

正确做法是声明**需要的能力**：

```python
@runtime_checkable
class ArrayLike(Protocol):
    shape: tuple
    def __array__(self, dtype=None): ...

def summarize(x: ArrayLike) -> str:
    arr = np.asarray(x, dtype=float)
    return f"shape={x.shape} mean={arr.mean()}"
```

`Protocol` 是结构化类型：只要对象有 `shape` 和 `__array__`，就满足契约，与它的类继承关系无关。`@runtime_checkable` 还允许 `isinstance(x, ArrayLike)`，代价是只检查方法存在性、不检查签名。

> 实测：`np.ndarray` 与一个手写的 `FakeTensor`（只有 `shape` 和 `__array__`）都满足协议，`summarize` 对两者输出完全一致。

### 4.6 把「可复现」变成一条断言

最直接的操作化定义：

```python
def assert_reproducible(fn, *args, **kwargs):
    a = np.asarray(fn(*args, **kwargs), dtype=float)
    b = np.asarray(fn(*args, **kwargs), dtype=float)
    assert np.array_equal(a, b), f"max diff = {np.abs(a - b).max()}"
```

> 实测：有 seed 的 workload 两次结果逐位相同、最大差 0.0；无 seed 的 workload 两次差 2.5。

这一条断言能抓住三类问题：

1. **忘了把 seed 传下去**（函数内部用了 `default_rng()` 无参构造）；
2. **用了全局随机**（被其他调用污染）；
3. **依赖 `set` / `dict` 的迭代顺序**（Python 3.7+ 的 dict 有序，但 `set` 无序，且字符串哈希有随机化）。

代价几乎为零（跑两遍），收益是「可复现」从口头承诺变成 CI 里的一条红线。

### 4.7 实验记录要包含 code + env，不只是 metrics

只记指标的日志，三个月后无法复现。最小可用集合：

```python
{
    "code":   git_commit_hash(),          # 含 dirty 标记
    "env":    {"python": ..., "numpy": ..., "blas": ..., "device": ...},
    "seed":   config.seed,
    "config": config,
    "metrics": ...,
}
```

缺 code 就无法知道跑的是哪版实现；缺 env 就无法知道 BLAS/驱动版本（它们直接影响浮点结果，见 §2.5）。

## 5. 实战案例

- [`testing_reproducibility_demo.py`](../../code/00-fundamentals/testing_reproducibility_demo.py)：容差判据的临界值、结合律反例、rtol 扫描、种子污染与 `spawn`、Protocol 与可复现检查。
- [`python_engineering_demo.py`](../../code/00-fundamentals/python_engineering_demo.py)：这一篇所有浮点结论的上游——误差从哪来（见[上一篇](python-vectorization-and-floating-point.md)）。

## 6. 扩展阅读

- **NumPy 官方文档 · `numpy.testing.assert_allclose`**：判据公式与默认参数的权威说明。
- **NumPy 官方文档 · Parallel Random Number Generation**：`SeedSequence` 与 `spawn` 的设计动机，含「为什么 `seed+i` 不够」的讨论。
- **pytest 文档 · `approx`**：另一套容差语义，注意它与 NumPy 默认值的差异。
- **PEP 544 — Protocols: Structural subtyping**：`Protocol` 的规范，§「Runtime checkable」说明 `@runtime_checkable` 的局限。
- **John D. Cook, *Random number generator seed mistakes***：种子管理的常见错误清单，短小实用。
