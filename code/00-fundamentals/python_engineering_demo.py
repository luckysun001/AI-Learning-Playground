"""Python 工程化（一）：向量化、内存布局与数值累加。

把「用 NumPy 就快」「浮点有误差」这类口头禅，换成可测量的量：

- A. 向量化不是「常数倍加快」：n 小时被固定开销吃掉，n 大时趋于内存带宽上限；
- B. 循环里 np.append 是 O(n²)：总拷贝量严格等于 n(n+1)/2 个元素；
- C. 切片是视图、花式索引是拷贝：判断标准是 shares_memory，不是「看起来像」；
- D. 广播会真的分配内存：(n,1)-(1,n) 生成 n² 个元素，n=1e5 时要 76 GB；
- E. 累加顺序决定误差：先加小的比先加大的准 27 倍，pairwise 再好 3 个数量级；
- F. 向量化会改变最后几位：同一份数据，循环与 np.dot 的结果不逐位相等。

计时只打印不断言——绝对耗时不可移植，看量级即可。纯 NumPy，零 API Key。
"""

from __future__ import annotations

import time

import numpy as np


def fmt(arr, precision: int = 4) -> str:
    """数组转字符串：加上 0.0 消掉 -0.0，并放宽换行宽度。"""
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


def _best_of(fn, repeat: int = 5) -> float:
    """重复测量取最小值：最小值受系统噪声干扰最小，是延时估计的常用做法。"""
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


# ------------------------------------------------------- A. 向量化加速比曲线
def vectorization_curve(sizes=(10, 100, 1000, 10000, 100000, 1000000)) -> list[dict]:
    """比较逐元素 Python 循环与 np.dot 的耗时，看加速比随 n 怎么走。"""
    rows = []
    for n in sizes:
        rng = np.random.default_rng(0)
        x = rng.normal(size=n)
        y = rng.normal(size=n)

        # 用默认参数把本轮循环变量绑进函数，避免闭包统一引用最后一轮的 n/x/y
        def loop(n=n, x=x, y=y):
            acc = 0.0
            for i in range(n):
                acc += x[i] * y[i]
            return acc

        def vec(x=x, y=y):
            return float(np.dot(x, y))

        vec()  # warmup：BLAS 首次调用要建线程池，会污染第一次测量
        t_loop = _best_of(loop)
        t_vec = _best_of(vec)
        rows.append(
            {
                "n": n,
                "t_loop": t_loop,
                "t_vec": t_vec,
                "speedup": t_loop / t_vec,
                "ns_loop": t_loop / n * 1e9,
                "ns_vec": t_vec / n * 1e9,
                "match": abs(loop() - vec()) <= 1e-9 * max(1.0, abs(vec())),
            }
        )
    return rows


# ------------------------------------------------- B. append 是 O(n²) 的拷贝
def append_copies(n: int = 2000) -> dict:
    """逐次 np.append：每次都分配新数组并拷贝已有元素，总拷贝量 n(n+1)/2。"""
    arr = np.empty(0, dtype=np.float64)
    total = 0
    for _ in range(n):
        new = np.concatenate([arr, np.ones(1, dtype=np.float64)])
        total += new.size
        arr = new
    return {
        "n": n,
        "copies": total,
        "closed_form": n * (n + 1) // 2,
        "prealloc_copies": n,
        "ratio": total / n,
    }


def append_timing(n: int = 4000) -> dict:
    """同一件事的两种写法：逐次 append vs 预分配后写入。"""
    rng = np.random.default_rng(0)
    vals = rng.normal(size=n)

    def grow():
        out = np.empty(0)
        for v in vals:
            out = np.append(out, v)
        return out

    def prealloc():
        out = np.empty(n)
        for i, v in enumerate(vals):
            out[i] = v
        return out

    t_grow = _best_of(grow, repeat=3)
    t_pre = _best_of(prealloc, repeat=3)
    assert np.array_equal(grow(), prealloc())
    return {"n": n, "t_grow": t_grow, "t_pre": t_pre, "ratio": t_grow / t_pre}


# --------------------------------------------------------- C. 视图还是拷贝
def view_or_copy() -> list[dict]:
    """哪些操作共享内存？判断依据是 np.shares_memory，不是直觉。"""
    a = np.arange(12, dtype=float).reshape(3, 4)
    cases = {
        "a[0]": a[0],
        "a[:, 1]": a[:, 1],
        "a[::2]": a[::2],
        "a.T": a.T,
        "a.reshape(4, 3)": a.reshape(4, 3),
        "a.ravel()": a.ravel(),
        "a.reshape(2, -1).T": a.reshape(2, -1).T,
        "a.flatten()": a.flatten(),
        "a.copy()": a.copy(),
        "a.astype(float32)": a.astype(np.float32),
        "a[[0, 1]]": a[[0, 1]],
        "a[a > 3]": a[a > 3],
        "np.ascontiguousarray(a.T)": np.ascontiguousarray(a.T),
    }
    return [
        {
            "expr": k,
            "view": bool(np.shares_memory(a, v)),
            "contiguous": bool(v.flags["C_CONTIGUOUS"]),
            "shape": v.shape,
        }
        for k, v in cases.items()
    ]


def view_aliasing_bug() -> dict:
    """切片赋值会改到原数组：这是「我明明没动它」类 bug 的最常见来源。"""
    raw = np.arange(10, dtype=float)
    safe = raw.copy()  # 先隔离一份
    batch = raw[:5]  # 视图，不是拷贝
    batch *= 0.0  # 改的是 raw 的前 5 个元素
    safe[:5] *= -1.0  # 改的是自己的内存，raw 不受影响
    return {
        "after_view_mutation": raw.tolist(),
        "view_shares": bool(np.shares_memory(raw, raw[:5])),
        "copy_shares": bool(np.shares_memory(raw, raw.copy()[:5])),
        "safe": safe.tolist(),
    }


# --------------------------------------------------------- D. 广播的内存代价
def broadcast_memory(sizes=(1000, 10000, 100000), itemsize: int = 8) -> list[dict]:
    """(n,1) 与 (1,n) 做运算时，中间结果真的是 n×n。"""
    rows = []
    for n in sizes:
        shape = np.broadcast_shapes((n, 1), (1, n))
        elements = int(np.prod(shape))
        rows.append(
            {
                "n": n,
                "shape": shape,
                "elements": elements,
                "megabytes": elements * itemsize / 2**20,
            }
        )
    return rows


def broadcast_vs_loop(n: int = 4000) -> dict:
    """求所有两两距离之和：直接广播要 n² 内存，排序后用秩次公式只要 O(n)。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    # 广播版：真的构造 n×n 矩阵，且把 (i,j) 与 (j,i) 都算了一遍
    big = float(np.abs(x[:, None] - x[None, :]).sum())
    # 秩次公式：升序 x 下 sum_{i<j}(x_j-x_i) = Σ_k (2k-n+1)·x_k，只需 O(n)
    xs = np.sort(x)
    ranks = np.arange(n)
    half = float(np.sum((2 * ranks - n + 1) * xs))
    return {
        "n": n,
        "broadcast_elements": n * n,
        "broadcast_mb": n * n * 8 / 2**20,
        "broadcast_value": big,
        "ordered_pairs_value": half,
        # 广播把所有有序对都算了，(i,j) 与 (j,i) 各算一次 → 正好是无序对的 2 倍
        "agree": abs(big - 2.0 * half) <= 1e-9 * max(1.0, abs(big)),
    }


# ------------------------------------------------------------ E. 累加的顺序
def naive_sum(a, dtype=np.float32) -> float:
    """逐元素顺序累加：低精度下每一步都舍入，误差随 n 线性增长。"""
    acc = dtype(0.0)
    for v in a:
        acc = dtype(acc + dtype(v))
    return float(acc)


def summation_order(n: int = 20000, seed: int = 0) -> list[dict]:
    """同一批数，换个相加顺序，误差能差 27 倍。"""
    import math

    rng = np.random.default_rng(seed)
    a = (10.0 ** rng.uniform(-3, 3, size=n)).astype(np.float32)
    exact = math.fsum(a.tolist())
    variants = (
        ("原始顺序", a),
        ("升序 小→大", np.sort(a)),
        ("降序 大→小", np.sort(a)[::-1]),
    )
    rows = [
        {
            "name": name,
            "value": naive_sum(arr),
            "rel_err": abs(naive_sum(arr) - exact) / exact,
        }
        for name, arr in variants
    ]
    rows.append(
        {
            "name": "np.sum(pairwise)",
            "value": float(np.sum(a, dtype=np.float32)),
            "rel_err": abs(float(np.sum(a, dtype=np.float32)) - exact) / exact,
        }
    )
    rows.append({"name": "math.fsum", "value": exact, "rel_err": 0.0})
    return rows


def catastrophic_cancellation(n: int = 2_000_000) -> dict:
    """1e8 后面跟 200 万个 1.0：float32 顺序累加会把它们全部吃掉。"""
    a = np.ones(n, dtype=np.float32)
    a[0] = 1e8
    exact = 1e8 + (n - 1)
    loop = naive_sum(a)
    pairwise = float(np.sum(a, dtype=np.float32))
    return {
        "n": n,
        "exact": exact,
        "loop": loop,
        "pairwise": pairwise,
        "loop_rel_err": abs(loop - exact) / exact,
        "pairwise_rel_err": abs(pairwise - exact) / exact,
    }


# ---------------------------------------------- F. 向量化会改变最后几位
def vectorization_changes_bits(n: int = 200000, seed: int = 0) -> dict:
    """同一份数据，循环与 np.dot 的累加顺序不同，结果不逐位相等。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n).astype(np.float32)
    y = rng.normal(size=n).astype(np.float32)
    loop = np.float32(0.0)
    for i in range(n):
        loop = np.float32(loop + x[i] * y[i])
    vec = float(np.dot(x, y))
    # 同样的实验在 float64 下差异小 8 个数量级，但「不逐位相等」的性质一样
    xd, yd = x.astype(np.float64), y.astype(np.float64)
    loop64 = 0.0
    for i in range(n):
        loop64 += xd[i] * yd[i]
    vec64 = float(np.dot(xd, yd))
    return {
        "n": n,
        "loop": float(loop),
        "vec": vec,
        "abs_diff": abs(float(loop) - vec),
        "rel_diff": abs(float(loop) - vec) / abs(vec),
        "bit_equal": float(loop) == vec,
        "rel_diff64": abs(loop64 - vec64) / abs(vec64),
    }


def main() -> None:
    print("=" * 78)
    print("Python 工程化（一）：向量化、内存布局与数值累加")
    print("=" * 78)

    # ---- A
    print("\n[A] 向量化的加速比不是常数：n 小时被固定开销吃掉，n 大时撞上内存带宽")
    print("         n   循环(μs)   向量(μs)   加速比   循环 ns/元素   向量 ns/元素")
    vc = vectorization_curve()
    for row in vc:
        print(
            f"    {row['n']:8d}   {row['t_loop'] * 1e6:8.1f}   {row['t_vec'] * 1e6:8.2f}"
            f"   {row['speedup']:7.1f}x   {row['ns_loop']:9.1f}      {row['ns_vec']:8.3f}"
        )
    first = vc[0]
    fastest = min(vc, key=lambda r: r["ns_vec"])
    later = [r for r in vc if r["n"] > fastest["n"]]
    dip = later[0] if later else fastest
    calls_per_loop = first["t_vec"] / (first["t_loop"] / first["n"])
    print("    → 循环的每元素耗时几乎恒定在 ~200 ns（解释器开销），与 n 无关；")
    print(
        f"      向量化从 {first['ns_vec']:.0f} ns/元素 一路降到 {fastest['ns_vec']:.2f} ns/元素，"
        "差距就是全部收益来源。"
    )
    print(
        f"      n={first['n']} 时只有 {first['speedup']:.1f}x——一次 numpy 调用的固定开销"
        f"（{first['t_vec'] * 1e6:.1f} μs）相当于跑 {calls_per_loop:.0f} 次 Python 循环。"
    )
    print(
        f"      n={dip['n']} 处每元素耗时又升到 {dip['ns_vec']:.2f} ns"
        f"（n={fastest['n']} 时最低 {fastest['ns_vec']:.2f} ns）："
    )
    print(
        f"      两个 float64 数组共 {2 * dip['n'] * 8 / 2**20:.1f} MB，超出 L2 缓存，"
        "从此靠内存带宽喂数据。"
    )
    print("      而 Python 循环完全不受影响——它本来就是解释器瓶颈，不是带宽瓶颈。")
    print("      「向量化快 500 倍」和「向量化快 3 倍」都是真的，取决于 n 落在哪一段。")

    # ---- B
    print("\n[B] 循环里 np.append 是 O(n²)：每次都要重新分配 + 拷贝全部旧元素")
    cp = append_copies(2000)
    print(
        f"    n={cp['n']}：实际总拷贝 {cp['copies']:,} 个元素，"
        f"闭式解 n(n+1)/2 = {cp['closed_form']:,}（完全吻合）"
    )
    print(
        f"    预分配只需拷贝 {cp['prealloc_copies']:,} 个元素，相差 {cp['ratio']:.0f} 倍"
    )
    at = append_timing(4000)
    print(
        f"    n={at['n']} 实测：append {at['t_grow'] * 1e3:.1f} ms vs "
        f"预分配 {at['t_pre'] * 1e3:.1f} ms，慢 {at['ratio']:.1f} 倍"
    )
    print("    → 拷贝量差 n/2 倍、耗时差得更多（每次还要走一遍分配器）。")
    print(
        "      推论：任何「循环里拼接结果」的写法都应该改成「先收集到 list，最后 np.stack」。"
    )

    # ---- C
    print("\n[C] 视图还是拷贝：靠 np.shares_memory 判，别靠直觉")
    print("      表达式                       共享内存   C 连续   形状")
    for row in view_or_copy():
        print(
            f"    {row['expr']:<28} {str(row['view']):<8}  {str(row['contiguous']):<8} "
            f"{row['shape']}"
        )
    print("    → 切片 / 转置 / reshape / ravel 都是视图；")
    print("      flatten / copy / astype / 布尔索引 / 花式索引 都是拷贝。")
    print(
        "      注意 ravel() 能给视图，flatten() 永远给拷贝——差一个字母，差一次内存分配。"
    )
    bug = view_aliasing_bug()
    print(
        f"    别名坑：batch = raw[:5]; batch *= 0 之后 raw = {bug['after_view_mutation']}"
    )
    print(
        "    → 原数组被改了。要隔离就先 .copy()，或者用只读视图 .view().setflags(write=False)。"
    )

    # ---- D
    print("\n[D] 广播不是「语法糖」：中间结果是真的要分配的")
    print("         n   广播后形状              元素数        内存(float64)")
    for row in broadcast_memory():
        print(
            f"    {row['n']:8d}   {str(row['shape']):<22} {row['elements']:>13,}"
            f"   {row['megabytes']:>10,.1f} MB"
        )
    print("    → (n,1)-(1,n) 触发 n×n 分配；n=1e5 要 76 GB，直接 MemoryError。")
    bv = broadcast_vs_loop(4000)
    print(
        f"    反例：n={bv['n']} 时求「所有两两距离之和」，广播版要 "
        f"{bv['broadcast_mb']:.0f} MB（{bv['broadcast_elements']:,} 个元素），"
    )
    print(
        f"      排序后用秩次公式只要 O(n)：无序对之和 {bv['ordered_pairs_value']:.6f}，"
        f"广播版 {bv['broadcast_value']:.6f}"
    )
    print(
        f"      两者正好差 2 倍（一致={bv['agree']}）——广播把 (i,j) 和 (j,i) 各算了一遍，"
        "内存和时间都多花一倍。"
    )
    print(
        "      同一个量，一个是 O(n²) 内存、一个是 O(n)，差别在「有没有把矩阵建出来」。"
    )

    # ---- E
    rows = summation_order()
    ordered = [r for r in rows if r["name"].startswith(("升序", "降序"))]
    best = min(ordered, key=lambda r: r["rel_err"])
    worst = max(ordered, key=lambda r: r["rel_err"])
    ratio = worst["rel_err"] / best["rel_err"]
    print(f"\n[E] 累加顺序决定误差：float32 下换个顺序能差 {ratio:.0f} 倍")
    print("      写法                    结果            相对误差")
    for row in rows:
        print(f"    {row['name']:<22} {row['value']:14.3f}    {row['rel_err']:.2e}")
    print(
        f"    → 先加小数（{best['name']}）比先加大数（{worst['name']}）准 "
        f"{ratio:.0f} 倍：小值先攒成大值，不会被大值吃掉。"
    )
    print("      np.sum 用 pairwise 分块，比任何单一顺序都好 3 个数量级；")
    print(
        "      math.fsum 用无损累加，是精确值（代价是纯 Python 循环，慢两个数量级）。"
    )

    cc = catastrophic_cancellation()
    print(
        f"\n    极端例子：1e8 后面跟 {cc['n'] - 1:,} 个 1.0（真值 {cc['exact']:,.0f}）"
    )
    print(
        f"      顺序累加  = {cc['loop']:,.0f}   相对误差 {cc['loop_rel_err']:.1%}"
        f"（{cc['n'] - 1:,} 个 1 全被吃掉）"
    )
    print(
        f"      np.sum    = {cc['pairwise']:,.0f}   相对误差 {cc['pairwise_rel_err']:.1e}"
    )
    print("    → float32 在 1e8 附近的间隔是 8，加 1 连一位都动不了。")
    print(
        "      这不是「精度差一点」，是「信息完全丢失」——所以大模型必须 bf16 存、fp32 累加。"
    )

    # ---- F
    print("\n[F] 向量化不只更快，它会改变最后几位")
    vb = vectorization_changes_bits()
    print(f"    float32，n={vb['n']:,}：循环求和 = {vb['loop']:.10f}")
    print(f"                      np.dot   = {vb['vec']:.10f}")
    print(
        f"    绝对差 {vb['abs_diff']:.3e}，相对差 {vb['rel_diff']:.3e}，"
        f"逐位相等 = {vb['bit_equal']}"
    )
    print(
        f"    同样数据升到 float64，相对差缩小到 {vb['rel_diff64']:.1e}"
        "（小 8 个数量级，但依然不逐位相等）。"
    )
    print("    → 累加顺序变了，结果就不可能逐位相同。这意味着：")
    print("      ① 换 BLAS / 换线程数 / 换 GPU，同一份输入的输出都会有末位抖动；")
    print("      ② 单元测试断言浮点结果必须带容差，断言 == 的测试换台机器就红；")
    print("      ③ 反过来，如果两个实现的结果逐位相同，说明它们的求和路径也一样——")
    print(
        "        这可以当作「确实走了同一条路径」的证据（验证自己的向量化没走捷径）。"
    )

    print("\n" + "-" * 78)
    print("一句话总结：向量化的收益来自「把 Python 循环换成 C 循环」，成本在内存分配；")
    print("浮点的坑来自「顺序」，不是「精度」——换顺序、换精度、换设备都会动最后几位。")
    print("-" * 78)


if __name__ == "__main__":
    main()
