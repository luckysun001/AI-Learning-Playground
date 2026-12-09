"""Python 工程化（二）：浮点比较、断言强度、随机种子与类型标注。

把「测试要加容差」「固定随机种子」这类口头禅，换成可计算的关系：

- A. assert_allclose 的判据是 |a-d| <= atol + rtol|d|：rtol 管大数、atol 管接近 0；
- B. 浮点加法不满足结合律：换个括号，1.0 变成 0.0；
- C. rtol 就是测试的灵敏度下限：rtol=1e-2 的测试等于声明「1% 的偏差无所谓」；
- D. 种子不是「设一次就完」：抽样顺序一变，后面的数全变；spawn 才是独立子流；
- E. Protocol 标注让函数同时收 ndarray 与自定义张量，运行时零开销；
- F. 可复现性可以自动检查：同一输入跑两次，逐位比较即可。

纯 NumPy + 标准库，零 API Key。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


def fmt(arr, precision: int = 6) -> str:
    """数组转字符串：加上 0.0 消掉 -0.0，并放宽换行宽度。"""
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


# ------------------------------------------------- A. assert_allclose 的语义
def allclose_threshold(actual: float, desired: float, rtol: float = 1e-7) -> dict:
    """找出让 assert_allclose 通过所需的最小 atol，并与判据公式对照。"""
    abs_err = abs(actual - desired)
    # 判据：|a-d| <= atol + rtol*|d| ⇒ atol >= |a-d| - rtol*|d|
    needed = abs_err - rtol * abs(desired)
    return {
        "actual": actual,
        "desired": desired,
        "abs_err": abs_err,
        "rel_err": abs_err / abs(desired) if desired else float("inf"),
        "rtol_allowance": rtol * abs(desired),
        "needed_atol": max(needed, 0.0),
    }


def allclose_verdicts(cases) -> list[dict]:
    """同一组数，在不同参数下的判定结果。"""
    out = []
    for name, a, d, kwargs in cases:
        try:
            np.testing.assert_allclose(a, d, **kwargs)
            ok = True
        except AssertionError:
            ok = False
        out.append(
            {"name": name, "actual": a, "desired": d, "kwargs": kwargs, "pass": ok}
        )
    return out


def float32_trap() -> dict:
    """float32 的结果拿去和 float64 的「真值」比，默认 rtol 会挂。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000).astype(np.float32)
    got = float(np.sum(x, dtype=np.float32))
    # 用 float64 累加作为参考解
    want = float(np.sum(x.astype(np.float64)))
    rel = abs(got - want) / abs(want)
    return {
        "got": got,
        "want": want,
        "rel": rel,
        # 默认 rtol=1e-7 远小于 float32 的实际偏差
        "default_pass": rel <= 1e-7,
        # float32 的机器精度
        "eps32": float(np.finfo(np.float32).eps),
        "needed_rtol": rel,
    }


def atol_vs_rtol(desired_values=(1.0, 1e-3, 1e-8, 0.0)) -> list[dict]:
    """同样加 1e-9 的绝对扰动：大数靠 rtol 放过，接近 0 只能靠 atol。"""
    delta = 1e-9
    rows = []
    for d in desired_values:
        a = d + delta
        try:
            np.testing.assert_allclose(a, d)
            verdict = "PASS"
        except AssertionError:
            verdict = "FAIL"
        rows.append(
            {
                "desired": d,
                "actual": a,
                "rel_err": delta / d if d else float("inf"),
                "verdict": verdict,
            }
        )
    return rows


# ------------------------------------------------------ B. 结合律与结合顺序
def associativity_counterexamples() -> list[dict]:
    """浮点加法不满足结合律：(a+b)+c 与 a+(b+c) 可以差很多。"""
    cases = [
        ("0.1 + 0.2 + 0.3", (0.1 + 0.2) + 0.3, 0.1 + (0.2 + 0.3)),
        ("1e16 - 1e16 + 1", (1e16 + -1e16) + 1.0, 1e16 + (-1e16 + 1.0)),
        ("1e-16 + 1 - 1", (1e-16 + 1.0) - 1.0, 1e-16 + (1.0 - 1.0)),
    ]
    return [
        {"expr": name, "left": left, "right": right, "equal": left == right}
        for name, left, right in cases
    ]


# ------------------------------------------------ C. rtol 就是灵敏度的下限
def injected_bug(x: np.ndarray, w: np.ndarray, delta: float) -> np.ndarray:
    """一个「只差一点点」的实现：整体缩放 1+delta。"""
    return (x @ w) * (1.0 + delta)


def detectability(deltas=(1e-1, 1e-2, 1e-3, 1e-6, 1e-9, 1e-12)) -> list[dict]:
    """给定注入的偏差 delta，多大的 rtol 还能抓住它？理论临界值恰好是 delta。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 20))
    w = rng.normal(size=20)
    want = x @ w
    rows = []
    for delta in deltas:
        got = injected_bug(x, w, delta)
        # 二分找出「刚好通过」的 rtol：它应该等于 delta
        lo, hi = 1e-17, 1.0
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            try:
                np.testing.assert_allclose(got, want, rtol=mid, atol=0.0)
                hi = mid  # 通过说明 rtol 太大，往下压
            except AssertionError:
                lo = mid  # 没通过说明 rtol 太小，往上放
        rows.append({"delta": delta, "critical_rtol": hi, "ratio": hi / delta})
    return rows


# ------------------------------------------------------ D. 随机种子的管理
def seed_determinism(seed: int = 0, draws: int = 5) -> dict:
    """同一个 seed 两次生成完全相同的序列。"""
    a = np.random.default_rng(seed).normal(size=draws)
    b = np.random.default_rng(seed).normal(size=draws)
    return {"a": a, "b": b, "identical": bool(np.array_equal(a, b))}


def order_sensitivity(seed: int = 0) -> dict:
    """中间插入一次抽样，后面的数全变——这是「改了一行代码，结果全变」的根源。"""
    rng_a = np.random.default_rng(seed)
    straight = rng_a.normal(size=4)
    rng_b = np.random.default_rng(seed)
    rng_b.normal(size=1)  # 多抽了一次（比如新加一行数据增强）
    shifted = rng_b.normal(size=4)
    return {
        "straight": straight,
        "shifted": shifted,
        "identical": bool(np.array_equal(straight, shifted)),
    }


def global_seed_leak() -> dict:
    """全局 np.random.seed 会被任何一次第三方调用污染，无法局部隔离。"""
    np.random.seed(0)
    first = np.random.random(3)
    np.random.seed(0)
    np.random.random(2)  # 任意一段「别人」的代码
    second = np.random.random(3)
    np.random.seed(0)
    third = np.random.random(3)
    return {
        "first": first,
        "after_other_draw": second,
        "clean": third,
        "polluted": not bool(np.array_equal(first, second)),
    }


def spawn_streams(seed: int = 42, n_streams: int = 4, draws: int = 3) -> dict:
    """SeedSequence.spawn 给出互相独立的子流：加一个不会影响已有的。"""
    children = np.random.SeedSequence(seed).spawn(n_streams)
    values = [np.random.default_rng(c).integers(0, 1000, draws) for c in children]
    # 再 spawn 一次，多加一个子流：前 n_streams 个必须逐位不变
    more = np.random.SeedSequence(seed).spawn(n_streams + 2)
    values2 = [
        np.random.default_rng(c).integers(0, 1000, draws) for c in more[:n_streams]
    ]
    return {
        "values": values,
        "stable": all(
            np.array_equal(a, b) for a, b in zip(values, values2, strict=True)
        ),
        "distinct": len({tuple(v.tolist()) for v in values}) == n_streams,
    }


# ------------------------------------------------ E. 结构化类型：Protocol
@runtime_checkable
class ArrayLike(Protocol):
    """只要求「有 shape、能转成浮点数组」——ndarray、torch.Tensor、稀疏矩阵都能满足。"""

    shape: tuple

    def __array__(self, dtype=None):  # noqa: D105 - 协议只需要声明
        ...


class FakeTensor:
    """一个非 NumPy 的最小张量：用来证明标注不绑死具体类型。"""

    def __init__(self, data):
        self._data = np.asarray(data, dtype=float)
        self.shape = self._data.shape

    def __array__(self, dtype=None):
        return self._data.astype(dtype) if dtype else self._data


def summarize(t: ArrayLike) -> str:
    """只依赖协议里声明的东西：shape 与 __array__。"""
    arr = np.asarray(t, dtype=float)
    return f"shape={t.shape} mean={arr.mean():.4f} dtype={arr.dtype}"


def protocol_check() -> dict:
    """运行时 isinstance 也能认（@runtime_checkable 只检查方法是否存在）。"""
    nd = np.arange(6, dtype=float).reshape(2, 3)
    fake = FakeTensor(np.arange(6).reshape(2, 3))
    return {
        "ndarray_ok": isinstance(nd, ArrayLike),
        "fake_ok": isinstance(fake, ArrayLike),
        "ndarray_summary": summarize(nd),
        "fake_summary": summarize(fake),
        "same_result": bool(np.allclose(np.asarray(nd), np.asarray(fake))),
    }


# --------------------------------------------- F. 可复现性可以自动检查
def reproducibility_report(fn, *args, **kwargs) -> dict:
    """跑两次，逐位比较——这是「实验可复现」最直接的操作化定义。"""
    a = np.asarray(fn(*args, **kwargs), dtype=float)
    b = np.asarray(fn(*args, **kwargs), dtype=float)
    return {
        "bit_identical": bool(np.array_equal(a, b)),
        "max_abs_diff": float(np.max(np.abs(a - b))) if a.size else 0.0,
        "shape": a.shape,
    }


def unseeded_workload(n: int = 5) -> np.ndarray:
    """反面教材：内部自己取系统熵，没有可传的种子。"""
    return np.random.default_rng().normal(size=n)


def seeded_workload(n: int = 5, seed: int = 0) -> np.ndarray:
    """正面写法：种子是显式参数，默认值固定。"""
    return np.random.default_rng(seed).normal(size=n)


def main() -> None:
    print("=" * 78)
    print("Python 工程化（二）：浮点比较、断言强度、随机种子与类型标注")
    print("=" * 78)

    # ---- A
    print("\n[A] assert_allclose 的判据是 |a-d| <= atol + rtol·|d|")
    th = allclose_threshold(1e-9, 1e-8)
    print(
        f"    比较 1e-9 与 1e-8：绝对误差 {th['abs_err']:.1e}，相对误差 {th['rel_err']:.2f}"
    )
    print(
        f"    默认 rtol=1e-7 只允许 {th['rtol_allowance']:.1e} 的偏差 → "
        f"实际超出 {th['abs_err'] / th['rtol_allowance']:.1e} 倍，判 FAIL"
    )
    print(f"    要让判据成立，至少要给 atol = {th['needed_atol']:.1e}")
    print("\n    同一份数据，不同参数下的判定：")
    cases = [
        ("默认 rtol=1e-7", 1e-9, 1e-8, {}),
        ("加 atol=1e-8", 1e-9, 1e-8, {"atol": 1e-8}),
        ("只加 rtol=1.0", 1e-9, 1e-8, {"rtol": 1.0}),
        ("0 vs 0", 0.0, 0.0, {}),
        ("1e-20 vs 0（默认）", 1e-20, 0.0, {}),
        ("1e-20 vs 0（atol=1e-19）", 1e-20, 0.0, {"atol": 1e-19}),
    ]
    for row in allclose_verdicts(cases):
        print(f"      {row['name']:<24} {'PASS' if row['pass'] else 'FAIL'}")
    print("    → rtol 是「相对」的，遇到 0 就完全失效（分母为 0），必须配 atol。")

    ft = float32_trap()
    print(
        f"\n    float32 求和 {ft['got']:.8f} vs float64 参考 {ft['want']:.8f}："
        f"相对差 {ft['rel']:.2e}"
    )
    print(
        f"    float32 的机器精度 eps={ft['eps32']:.2e}，是默认 rtol=1e-7 的 "
        f"{ft['eps32'] / 1e-7:.1f} 倍 → 用 float32 的结果跑默认容差的测试，"
    )
    print("      在 CI 上过了、换台机器就红。要么提升精度，要么把 rtol 设到 eps 量级。")

    print("\n    同样加 1e-9 的绝对扰动，结果完全不同：")
    for row in atol_vs_rtol():
        print(
            f"      desired={row['desired']:<8.0e} 相对误差 {row['rel_err']:.0e}   {row['verdict']}"
        )
    print("    → desired 越小，同样的绝对偏差被放大得越厉害；到 0 时相对误差无穷大。")

    # ---- B
    print("\n[B] 浮点加法不满足结合律：换个括号，结果就变")
    print("      表达式                    (a+b)+c              a+(b+c)           相等")
    for row in associativity_counterexamples():
        print(
            f"    {row['expr']:<24} {row['left']!r:<20} {row['right']!r:<18} {row['equal']}"
        )
    print("    → 所以「求和结果」本身就是顺序的函数：a.sum() 依赖数组的内存顺序，")
    print("      换一次 transpose、换一次分块大小、换一个 BLAS，末位都会动。")
    print("      这不是 bug，是可交换性在浮点上的必然代价——测试必须为此留容差。")

    # ---- C
    print("\n[C] rtol 就是测试的灵敏度下限：rtol=1e-2 等于声明「1% 的偏差无所谓」")
    print("      注入偏差 δ     临界 rtol      临界值/δ")
    for row in detectability():
        print(
            f"    {row['delta']:>10.0e}   {row['critical_rtol']:>10.2e}   {row['ratio']:8.4f}"
        )
    print("    → 临界 rtol 精确等于注入的 δ（比值 1.0000）：判据两边都是相对量，")
    print("      所以「rtol 设多少」直接等于「我打算放过多大的错误」。")
    worst = max(detectability(), key=lambda r: abs(r["ratio"] - 1.0))
    print(
        f"      （δ={worst['delta']:.0e} 那行比值 {worst['ratio']:.4f}，"
        "是二分到机器精度边缘的残差，不是规律偏差。）"
    )
    print("      推论：rtol=1e-5 的测试抓不到 1e-6 的实现 bug；反过来，")
    print("      如果测试总在 rtol=1e-2 附近徘徊，那不是「数值不稳定」，是断言写松了。")

    # ---- D
    print("\n[D] 随机种子：设一次不够，顺序一变全变")
    sd = seed_determinism()
    print(
        f"    同 seed 两次：{fmt(sd['a'], 6)} vs {fmt(sd['b'], 6)}  相同={sd['identical']}"
    )
    os_ = order_sensitivity()
    print(f"    原样抽样    ：{fmt(os_['straight'], 6)}")
    print(f"    中间多抽一次：{fmt(os_['shifted'], 6)}   相同={os_['identical']}")
    print("    → 抽样是流式的：前面少一次/多一次，后面全部错位。")
    print("      这就是「只在中间加了个数据增强，结果全变了」的机制，不是玄学。")

    gl = global_seed_leak()
    print(f"\n    全局 seed 的污染：干净序列 {fmt(gl['first'], 4)}")
    print(f"                     被别人抽走 2 个数后 {fmt(gl['after_other_draw'], 4)}")
    print(
        f"                     污染={gl['polluted']}——任何 import 的库都可能消耗全局流。"
    )

    sp = spawn_streams()
    print("\n    SeedSequence.spawn 的独立子流：")
    for i, v in enumerate(sp["values"]):
        print(f"      子流 {i}: {v.tolist()}")
    print(
        f"    两条性质：彼此不同={sp['distinct']}；多 spawn 两个，已有子流不变={sp['stable']}"
    )
    print(
        "    → 并行实验 / 数据并行分片应该用 spawn，不要用 seed+i（那种做法不保证独立）。"
    )

    # ---- E
    print("\n[E] Protocol：标注「行为」而不是「类型」")
    pc = protocol_check()
    print(
        f"    ndarray 满足协议 = {pc['ndarray_ok']}；自定义 FakeTensor 也满足 = {pc['fake_ok']}"
    )
    print(f"    summarize(ndarray)   → {pc['ndarray_summary']}")
    print(f"    summarize(FakeTensor)→ {pc['fake_summary']}")
    print(f"    两者结果一致 = {pc['same_result']}")
    print(
        "    → 如果签名写成 `def f(x: np.ndarray)`，torch.Tensor 与稀疏矩阵都会被标红，"
    )
    print("      虽然它们运行时完全能跑。Protocol 描述的是「需要什么能力」，")
    print("      所以「接受任何能 np.asarray 的东西」应该写成协议，而不是联合类型。")

    # ---- F
    print("\n[F] 可复现性可以自动检查：跑两次，逐位比")
    r1 = reproducibility_report(seeded_workload, 5, 0)
    r2 = reproducibility_report(unseeded_workload, 5)
    print(
        f"    有种子：逐位相同={r1['bit_identical']}  最大差={r1['max_abs_diff']:.1e}"
    )
    print(
        f"    无种子：逐位相同={r2['bit_identical']}  最大差={r2['max_abs_diff']:.1e}"
    )
    print(
        "    → 把这条检查加进测试，能抓住「忘了传 seed」「用了全局随机」「依赖字典顺序」三类问题。"
    )
    print("      它比「我记得设了 seed」可靠得多，也比「结果看起来差不多」严格得多。")

    print("\n" + "-" * 78)
    print(
        "一句话总结：断言的容差就是你承认的误差预算；种子的作用域就是实验的隔离边界。"
    )
    print("两件事都必须显式写出来，否则「能跑通」和「可复现」之间会有一道看不见的缝。")
    print("-" * 78)


if __name__ == "__main__":
    main()
