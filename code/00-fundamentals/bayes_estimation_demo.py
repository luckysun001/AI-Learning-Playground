"""概率与贝叶斯：共轭更新、加性平滑、偏差-方差、蒙特卡洛、数值下溢。

每个结论都用数值实验验一遍：

- A. Beta-Binomial 共轭：网格贝叶斯与解析后验逐点一致；先验强度决定它被数据冲淡的速度；
- B. 加性平滑：MLE 遇到未登录 n-gram 直接给出概率 0，整句概率归零；平滑系数 k 有内部最优；
- C. 偏差-方差分解：收缩估计用一点偏差换掉更多方差，MSE 真的会下降；
- D. 蒙特卡洛误差按 1/√n 衰减（log-log 斜率 -0.5），与维度无关；
- E. 概率连乘下溢：0.01^162 在 float64 里就是 0，对数域才安全。

纯 NumPy，零 API Key，约 3 秒跑完。
"""

from __future__ import annotations

import math

import numpy as np

try:  # NumPy 2.x 把 trapz 改名成 trapezoid
    _trapz = np.trapezoid
except AttributeError:  # pragma: no cover - 老版本 NumPy
    # NumPy 2.x 的存根已删除 trapz，直接写 np.trapz 会被 mypy 判为 attr-defined；
    # 这里必须动态取值，故豁免 B009
    _trapz = getattr(np, "trapz")  # noqa: B009


def fmt(arr, precision: int = 4) -> str:
    """数组转字符串：加上 0.0 消掉 -0.0，并放宽换行宽度。"""
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


# ------------------------------------------------------- A. Beta-Binomial 共轭
def beta_density(theta, a: float, b: float) -> np.ndarray:
    """Beta(a,b) 密度，在 log 域算，避免 Gamma 函数溢出。"""
    theta = np.asarray(theta, dtype=float)
    log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return np.exp((a - 1) * np.log(theta) + (b - 1) * np.log(1 - theta) - log_norm)


def grid_posterior(k: int, n: int, a: float, b: float, grid: int = 4001):
    """纯网格贝叶斯：后验 ∝ 先验 × 似然，归一化。全程 log 域。"""
    theta = np.linspace(1e-9, 1 - 1e-9, grid)
    log_post = (
        (a - 1) * np.log(theta)
        + (b - 1) * np.log(1 - theta)
        + k * np.log(theta)
        + (n - k) * np.log(1 - theta)
    )
    log_post -= log_post.max()
    post = np.exp(log_post)
    post /= _trapz(post, theta)
    return theta, post


def posterior_quantile(theta, post, q: float) -> float:
    """从网格后验反解分位数（不用 scipy）。"""
    cdf = np.cumsum(post) * (theta[1] - theta[0])
    cdf /= cdf[-1]
    return float(np.interp(q, cdf, theta))


def conjugate_check(k: int = 7, n: int = 10, a: float = 2.0, b: float = 2.0) -> dict:
    """网格贝叶斯得到的结果，应当与 Beta(a+k, b+n-k) 一模一样。"""
    theta, post = grid_posterior(k, n, a, b)
    analytic = beta_density(theta, a + k, b + n - k)
    return {
        "max_abs_diff": float(np.max(np.abs(post - analytic))),
        "grid_mean": float(_trapz(theta * post, theta)),
        "analytic_mean": (a + k) / (a + b + n),
    }


def prior_shrinkage(
    a: float = 2.0,
    b: float = 2.0,
    theta_true: float = 0.7,
    n_list: tuple[int, ...] = (0, 5, 20, 100, 1000, 10000),
    seed: int = 0,
) -> list[dict]:
    """后验均值 = 先验均值与 MLE 的加权平均；样本量一大，先验就被冲淡。"""
    rng = np.random.default_rng(seed)
    rows = []
    for n in n_list:
        k = int(rng.binomial(n, theta_true)) if n > 0 else 0
        post_mean = (a + k) / (a + b + n)
        theta, post = grid_posterior(k, n, a, b)
        lo = posterior_quantile(theta, post, 0.025)
        hi = posterior_quantile(theta, post, 0.975)
        rows.append(
            {
                "n": n,
                "k": k,
                "mle": k / n if n else float("nan"),
                "post_mean": post_mean,
                "lo": lo,
                "hi": hi,
                "width": hi - lo,
                # 先验的等效样本量 = a+b，权重 = (a+b)/(a+b+n)
                "prior_weight": (a + b) / (a + b + n),
            }
        )
    return rows


def prior_strength(theta_true: float = 0.7, n: int = 10, seed: int = 1) -> list[dict]:
    """同样均值 0.5、不同强度的先验，在 10 个样本后给出完全不同的结论。"""
    rng = np.random.default_rng(seed)
    k = int(rng.binomial(n, theta_true))
    rows = []
    for a, label in ((2.0, "Beta(2,2) 弱"), (20.0, "Beta(20,20) 强")):
        rows.append(
            {
                "prior": label,
                "strength": 2 * a,
                "post_mean": (a + k) / (2 * a + n),
                "mle": k / n,
            }
        )
    return rows


# ------------------------------------------------------- B. 加性平滑与零概率
def make_bigram_corpus(
    V: int = 50, n_train: int = 4000, n_test: int = 2000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用 Zipf 式转移矩阵生成（训练集, 测试集, 转移矩阵）。"""
    rng = np.random.default_rng(seed)
    base = 1.0 / np.arange(1, V + 1) ** 1.2
    trans = np.stack([rng.permutation(base) for _ in range(V)])
    trans /= trans.sum(axis=1, keepdims=True)
    cdf = np.cumsum(trans, axis=1)

    def sample(n: int) -> np.ndarray:
        seq = np.empty(n, dtype=int)
        cur = 0
        u = rng.random(n)
        for i in range(n):
            cur = int(np.searchsorted(cdf[cur], u[i]))
            seq[i] = cur
        return seq

    return sample(n_train), sample(n_test), trans


def bigram_counts(seq: np.ndarray, V: int) -> tuple[np.ndarray, np.ndarray]:
    """统计 bigram 频次与每个前词的总频次。"""
    counts = np.zeros((V, V))
    np.add.at(counts, (seq[:-1], seq[1:]), 1.0)
    return counts, counts.sum(axis=1)


def bigram_perplexity(
    counts: np.ndarray, row: np.ndarray, test: np.ndarray, k: float
) -> float:
    """加 k 平滑下的测试集困惑度。k=0 且遇到未见过的 bigram 时返回 inf。"""
    V = counts.shape[0]
    a, b = test[:-1], test[1:]
    num = counts[a, b] + k
    den = row[a] + k * V
    if np.any(num <= 0) or np.any(den <= 0):
        return float("inf")
    return float(np.exp(-np.mean(np.log(num / den))))


def smoothing_sweep(
    V: int = 200,
    ks: tuple[float, ...] = (0.0, 0.001, 0.01, 0.05, 0.1, 0.2, 1.0, 5.0, 500.0),
    seed: int = 0,
) -> list[dict]:
    train, test, _ = make_bigram_corpus(V=V, seed=seed)
    counts, row = bigram_counts(train, V)
    seen = np.count_nonzero(counts)
    rows = []
    for k in ks:
        rows.append(
            {
                "V": V,
                "k": k,
                "ppl": bigram_perplexity(counts, row, test, k),
                "seen_cells": seen,
                "total_cells": V * V,
            }
        )
    return rows


def smoothing_vs_vocab(
    vs: tuple[int, ...] = (50, 200, 1000),
    ks: tuple[float, ...] = (
        0.001,
        0.005,
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.5,
        1.0,
        2.0,
        5.0,
    ),
    seed: int = 0,
) -> list[dict]:
    """数据量固定（4000 token）时，词表越大、最优平滑系数越小。"""
    rows = []
    for V in vs:
        train, test, _ = make_bigram_corpus(V=V, seed=seed)
        counts, row = bigram_counts(train, V)
        ppls = {k: bigram_perplexity(counts, row, test, k) for k in ks}
        best_k = min(ppls, key=lambda kk: ppls[kk])
        rows.append(
            {
                "V": V,
                "best_k": best_k,
                "best_ppl": ppls[best_k],
                "ppl_k1": ppls[1.0],
                "degradation": ppls[1.0] / ppls[best_k] - 1.0,
                "seen_ratio": np.count_nonzero(counts) / (V * V),
                "uniform_ppl": float(V),
            }
        )
    return rows


# ------------------------------------------------------- C. 偏差-方差分解
def shrinkage_mse(lam: float, n: int = 5, theta: float = 1.0, sigma2: float = 1.0):
    """收缩估计 θ̂ = n/(n+λ)·x̄ 的理论 MSE = 偏差² + 方差。"""
    shrink = n / (n + lam)
    bias = (shrink - 1.0) * theta
    var = shrink**2 * sigma2 / n
    return {"bias": bias, "var": var, "mse": bias**2 + var}


def shrinkage_experiment(
    n: int = 5,
    theta: float = 1.0,
    lams: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    trials: int = 4000,
    seed: int = 0,
) -> list[dict]:
    """真值 θ=1、每次抽 n 个 N(θ,1) 样本：不收缩有方差、过度收缩有偏差。"""
    rng = np.random.default_rng(seed)
    xbar = rng.normal(theta, 1.0, size=(trials, n)).mean(axis=1)
    rows = []
    for lam in lams:
        est = n / (n + lam) * xbar
        theory = shrinkage_mse(lam, n, theta)
        rows.append(
            {
                "lam": lam,
                "bias": float(est.mean() - theta),
                "var": float(est.var(ddof=0)),
                "mse": float(np.mean((est - theta) ** 2)),
                "mse_theory": theory["mse"],
                "var_theory": theory["var"],
            }
        )
    return rows


# ------------------------------------------------------- D. 蒙特卡洛收敛率
def mc_convergence(
    n_list: tuple[int, ...] = (100, 1000, 10000, 100000),
    trials: int = 400,
    seed: int = 0,
) -> list[dict]:
    """估计 E[exp(U)]，U~Uniform(0,1)。估计误差的标准差应当 ∝ 1/√n。"""
    rng = np.random.default_rng(seed)
    true_value = math.e - 1.0
    var_f = (math.e**2 - 1) / 2 - (math.e - 1) ** 2  # Var[exp(U)]
    rows = []
    for n in n_list:
        est = np.array([np.exp(rng.random(n)).mean() for _ in range(trials)])
        rows.append(
            {
                "n": n,
                "bias": float(est.mean() - true_value),
                "std": float(est.std(ddof=1)),
                "theory": float(np.sqrt(var_f / n)),
            }
        )
    return rows


def mc_slope(rows: list[dict]) -> float:
    """log(std) 对 log(n) 的斜率，理论值 -0.5。"""
    ns = np.log([r["n"] for r in rows])
    stds = np.log([r["std"] for r in rows])
    return float(np.polyfit(ns, stds, 1)[0])


# ------------------------------------------------------- E. 概率连乘下溢
def underflow_threshold(p: float = 0.01, limit: int = 400) -> dict:
    """找出 p^n 在 float64 里第一次变成 0 的 n。

    注意有两道坎：低于 2.2e-308 只掉进「非正规数」区（精度开始丢失），
    一直要掉到 5e-324 才真正变成 0。
    """
    n_zero = None
    for n in range(1, limit):
        if p**n == 0.0:
            n_zero = n
            break
    tiny = float(np.finfo(np.float64).tiny)  # 最小正规数 2.2e-308
    smallest = float(np.nextafter(0.0, 1.0))  # 最小非正规数 5e-324
    return {
        "p": p,
        "n_zero": n_zero,
        "log_tiny": float(np.log(tiny)),
        "n_tiny": float(np.log(tiny) / np.log(p)),
        "log_smallest": float(np.log(smallest)),
        "theory_n": float(np.log(smallest) / np.log(p)),
    }


def underflow_demo(p: float = 0.01, n: int = 200) -> dict:
    """同一段 200 词的句子：连乘得 0，取对数相加得有限值。"""
    prod_naive = p**n
    log_sum = n * math.log(p)
    return {
        "n": n,
        "prod": prod_naive,
        "log_sum": log_sum,
        "avg_nll": -log_sum / n,
        "perplexity_log": float(np.exp(-log_sum / n)),
        "total_perplexity": float(np.exp(-log_sum)) if -log_sum < 700 else float("inf"),
    }


# ------------------------------------------------------------------------ main
def main() -> None:
    print("=" * 72)
    print("概率与贝叶斯：共轭 / 平滑 / 偏差-方差 / 蒙特卡洛 / 下溢")
    print("=" * 72)

    # ---- A
    print("\n[A] Beta-Binomial：网格贝叶斯 == 解析后验")
    chk = conjugate_check()
    print(
        f"    先验 Beta(2,2) + 观测 7/10 → 网格后验与 Beta(9,5) 的最大逐点差 "
        f"{chk['max_abs_diff']:.2e}"
    )
    print(
        f"    网格后验均值 {chk['grid_mean']:.6f}，解析值 {chk['analytic_mean']:.6f}；"
        f"→ 共轭不是近似，是精确等式。"
    )
    print("\n    真实 θ=0.7，先验 Beta(2,2)（等效 4 个样本）：")
    print("        n    观测 k    MLE    后验均值   95% 可信区间        先验权重")
    for row in prior_shrinkage():
        mle = "  —  " if row["n"] == 0 else f"{row['mle']:.4f}"
        print(
            f"    {row['n']:6d}   {row['k']:6d}   {mle}   {row['post_mean']:.4f}"
            f"     [{row['lo']:.4f}, {row['hi']:.4f}]   {row['prior_weight']:.4f}"
        )
    print("    → 区间宽度按 1/√n 收缩；n=10000 时先验权重只剩 0.0004，后验≈MLE。")
    print("\n    先验强度的影响（n=10、观测到 7 次成功）：")
    for row in prior_strength():
        print(
            f"    {row['prior']:<16} 等效样本 {row['strength']:>3} → "
            f"后验均值 {row['post_mean']:.4f}（MLE 是 {row['mle']:.4f}）"
        )
    print("    → 「先验无信息」是伪命题：只要先验不是均匀的，它就带着等效样本量。")

    # ---- B
    print("\n[B] 加性平滑：MLE 的零概率会毁掉整句")
    sweep = smoothing_sweep()
    seen, total = sweep[0]["seen_cells"], sweep[0]["total_cells"]
    print(
        f"    语料：V=200 词表、4000 个训练 token，只填满 {seen}/{total} 格（{seen / total:.1%}）"
    )
    print("        k       困惑度")
    for row in sweep:
        ppl = "  inf" if math.isinf(row["ppl"]) else f"{row['ppl']:7.2f}"
        print(f"    {row['k']:7.3f}   {ppl}")
    print(
        "    → k=0 时测试集必然撞上未登录 bigram，一个 0 就让整句概率归零、困惑度 inf。"
    )
    print(
        "      k 大了会把概率推向均匀，困惑度上限就是词表大小 V（k=500 时已逼近 200）。"
    )
    print("\n    数据量固定（4000 token），词表越大的情形：")
    print("        V    填充率     最优 k    最优困惑度   k=1 的困惑度   劣化")
    for row in smoothing_vs_vocab():
        print(
            f"    {row['V']:6d}   {row['seen_ratio']:7.1%}   {row['best_k']:8.3f}"
            f"     {row['best_ppl']:9.2f}      {row['ppl_k1']:9.2f}"
            f"     {row['degradation']:+.1%}"
        )
    print("    → 最优 k 与词表大小成反比：V=1000 时默认的 add-1 让困惑度劣化七成。")
    print("      「加 1 平滑」只是教科书上的演示值，真实语料上要按数据稀疏程度调。")

    # ---- C
    print("\n[C] 偏差-方差：收缩是用偏差换方差，MSE 有内部极小点")
    print("       λ     偏差        方差      实测 MSE    理论 MSE")
    for row in shrinkage_experiment():
        print(
            f"    {row['lam']:6.2f}   {row['bias']:+.4f}   {row['var']:.4f}"
            f"    {row['mse']:.4f}     {row['mse_theory']:.4f}"
        )
    best = min(shrinkage_experiment(), key=lambda r: r["mse_theory"])
    print(
        f"    → 最优 λ={best['lam']:.2f}（n=5 时理论最优恰为 1），"
        f"MSE 从 {shrinkage_mse(0.0)['mse']:.4f} 降到 {best['mse_theory']:.4f}"
    )
    print("      这就是岭回归 / 高斯先验 MAP / 权重衰减在做的事：")
    print("      λ 就是「先验方差与噪声方差的比值」，不是拍脑袋的正则化强度。")

    # ---- D
    print("\n[D] 蒙特卡洛误差 ∝ 1/√n，与维度无关")
    rows = mc_convergence()
    print("         n       偏差        实测 std     理论 √(Var/n)")
    for row in rows:
        print(
            f"    {row['n']:8d}   {row['bias']:+.5f}   {row['std']:.5f}"
            f"       {row['theory']:.5f}"
        )
    print(f"    → log-log 斜率 {mc_slope(rows):.4f}（理论 -0.5）。")
    print("      注意偏差比标准差小一个量级：估计是无偏的，误差只来自方差。")
    print("      样本量翻 100 倍才把误差压到 1/10——这是 MCMC / 重要性采样的根本成本。")

    # ---- E
    print("\n[E] 概率连乘下溢：200 词的句子在 float64 里概率就是 0")
    th = underflow_threshold()
    print(
        f"    p=0.01 时，p^n 在 n={th['n_zero']} 处才真正变成 0"
        f"（对应最小非正规数 5e-324，理论 n≈{th['theory_n']:.1f}）"
    )
    print(
        f"    但在 n≈{th['n_tiny']:.0f} 时就已经跌破最小正规数 2.2e-308，"
        "此后进入非正规数区，有效位数一路减少——精度早就烂了，只是还没变成 0。"
    )
    uf = underflow_demo()
    print(f"    n=200：连乘 = {uf['prod']:.1e}；对数相加 = {uf['log_sum']:.2f}")
    print(
        f"    平均 NLL = {uf['avg_nll']:.4f} nat/token → 困惑度 {uf['perplexity_log']:.4f}"
        f"（正常）；而 exp(总 NLL) = {uf['total_perplexity']}"
    )
    print("    → 「句子概率」这个量本身没有数值意义，只有平均 NLL / 困惑度有。")
    print("      logits 用 log-sum-exp、序列概率用 log 域相加，都是同一个理由。")

    print("\n" + "-" * 72)
    print("一句话总结：贝叶斯给的是「带不确定性的估计」，点估计只是后验的一个摘要；")
    print("而所有「先验」「平滑」「正则化」，本质都是同一件事——往估计里加先验信息。")
    print("-" * 72)


if __name__ == "__main__":
    main()
