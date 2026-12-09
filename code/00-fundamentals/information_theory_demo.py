"""信息论：熵、交叉熵、KL 散度、温度、标签平滑、log-sum-exp。

每个结论都用数值实验验一遍，而不是只抄公式：

- A. 熵：均匀分布取到最大值 log K，确定分布为 0，H(p,q) = H(p) + KL(p‖q) 恒等；
- B. 最大似然 == 最小交叉熵，且 E[KL(经验‖真实)] ≈ (K-1)/(2n)（有限样本的正偏差）；
- C. 温度：T→0 时熵→0、T→∞ 时熵→log K，但 argmax 从头到尾不变；
- D. 标签平滑：最优置信度被硬性封顶在 1-ε+ε/K，最优损失不等于 0；
- E. KL 不对称：前向 KL 覆盖所有峰（方差被拉大），反向 KL 只锁一个峰；
- F. log-sum-exp：朴素 exp 上溢成 inf，减最大值后一切正常。

纯 NumPy，零 API Key，约 2 秒跑完。
"""

from __future__ import annotations

import numpy as np

TINY = 1e-300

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


def softmax(z) -> np.ndarray:
    """数值稳定的 softmax：先减去最大值，避免 exp 上溢。"""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


# ------------------------------------------------------------ 信息量的三个基本量
def entropy(p) -> float:
    """香农熵 H(p) = -Σ p log p（自然对数，单位 nat）。"""
    p = np.asarray(p, dtype=float).ravel()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def cross_entropy(p, q) -> float:
    """交叉熵 H(p,q) = -Σ p log q。q 在某处为 0 而 p 不为 0 时返回 inf。"""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float("inf")
    return float(-np.sum(p[mask] * np.log(q[mask])))


def kl_divergence(p, q) -> float:
    """KL(p‖q) = H(p,q) - H(p)，恒非负（Gibbs 不等式）。"""
    return cross_entropy(p, q) - entropy(p)


# ---------------------------------------------------------------- A. 熵的基本性质
def entropy_of_uniform() -> list[dict]:
    """均匀分布的熵恰好是 log K；K 到 65536 也不会有浮点问题。"""
    rows = []
    for K in (2, 4, 8, 16, 256, 65536):
        p = np.full(K, 1.0 / K)
        rows.append({"K": K, "H": entropy(p), "log_K": float(np.log(K))})
    return rows


def bernoulli_curve() -> tuple[np.ndarray, np.ndarray]:
    """Bernoulli(p) 的熵在 p=0.5 取到 ln 2，两端趋于 0。"""
    ps = np.array([1e-3, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999])
    H = np.array([entropy([p, 1.0 - p]) for p in ps])
    return ps, H


def ce_identity(trials: int = 5, seed: int = 0) -> float:
    """验证 H(p,q) = H(p) + KL(p‖q) 的残差（应当只剩浮点误差）。"""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        p = rng.dirichlet(np.ones(6))
        q = rng.dirichlet(np.ones(6))
        worst = max(worst, abs(cross_entropy(p, q) - entropy(p) - kl_divergence(p, q)))
    return worst


# ------------------------------------------- B. 最大似然 == 最小交叉熵，及估计偏差
def mle_gap(
    K: int = 8,
    n_list: tuple[int, ...] = (10, 100, 1000, 10000),
    trials: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """从真实分布采样，用经验频率当模型：交叉熵比真实熵高出的部分就是 KL。

    经典结果：E[KL(p̂‖p)] ≈ (K-1)/(2n)。这说明「交叉熵降不下去」有两层原因——
    模型不好，和样本不够。只看训练集上的交叉熵，永远分不清这两者。
    """
    rng = np.random.default_rng(seed)
    p_true = rng.dirichlet(np.ones(K) * 2.0)
    rows = []
    for n in n_list:
        gaps = []
        for _ in range(trials):
            p_hat = rng.multinomial(n, p_true) / n
            gaps.append(kl_divergence(p_hat, p_true))
        mean_gap = float(np.mean(gaps))
        theory = (K - 1) / (2.0 * n)
        rows.append(
            {
                "K": K,
                "n": n,
                "mean_kl": mean_gap,
                "theory": theory,
                "ratio": mean_gap / theory,
            }
        )
    return rows


# ------------------------------------------------------------ C. 温度与困惑度
def temperature_sweep(
    logits=None,
    temps: tuple[float, ...] = (0.1, 0.3, 0.5, 1.0, 2.0, 4.0, 20.0, 200.0),
) -> list[dict]:
    """温度缩放不改变 argmax，只改变分布的「软硬」。

    T→0：分布塌成一个 one-hot，熵→0，困惑度→1；
    T→∞：分布趋于均匀，熵→log K，困惑度→K。
    """
    if logits is None:
        logits = np.array([4.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
    rows = []
    for T in temps:
        p = softmax(logits / T)
        H = entropy(p)
        rows.append(
            {
                "T": T,
                "H": H,
                "ppl": float(np.exp(H)),
                "p_max": float(p.max()),
                "argmax": int(np.argmax(p)),
            }
        )
    return rows


# ------------------------------------------------------------ D. 标签平滑的边界
def smoothed_loss(logits, y: int = 0, eps: float = 0.1) -> float:
    """L = -(1-ε) log q_y - ε Σ_k (1/K) log q_k。"""
    q = softmax(logits)
    return float(-(1 - eps) * np.log(q[y]) - eps * np.mean(np.log(q)))


def label_smoothing_optimum(
    K: int = 10, eps: float = 0.1, steps: int = 400, lr: float = 1.0
) -> dict:
    """在单纯形上最小化平滑交叉熵，解析解是 q*_y = 1-ε+ε/K，q*_k = ε/K。

    梯度恰好是 (q - target)，所以「梯度下降」在这里是精确的不动点迭代。
    """
    z = np.zeros(K)
    target = np.full(K, eps / K)
    target[0] = 1 - eps + eps / K
    for _ in range(steps):
        q = softmax(z)
        z -= lr * (q - target)
    q = softmax(z)

    # 最优点的损失：q=q* 时损失恰好等于 q* 的熵（代入即得，不用再优化）
    opt_logits = np.log(target)
    opt_logits -= opt_logits.max()
    return {
        "eps": eps,
        "K": K,
        "q_opt": q,
        "target": target,
        "max_dev": float(np.max(np.abs(q - target))),
        "p_correct": float(target[0]),
        "logit_gap": float(np.log(target[0] / target[1])),
        "loss_star": entropy(target),
        "loss_at_uniform": float(np.log(K)),
        "loss_formula_check": smoothed_loss(opt_logits, 0, eps),
        # 沿「正确类 vs 其余均分」这条射线，最优 logit 缩放恰好落在 q* 上
        "opt_scale": float(np.log(target[0] / target[1]) / (1 + 1 / (K - 1))),
    }


def smoothing_tradeoff(eps: float = 0.1, K: int = 10) -> list[dict]:
    """沿一个固定方向放大 logit，平滑损失先降后升——存在内部极小点。"""
    direction = np.zeros(K)
    direction[0] = 1.0
    direction[1:] = -1.0 / (K - 1)
    opt_scale = float(np.log((1 - eps + eps / K) / (eps / K)) / (1 + 1 / (K - 1)))
    rows = []
    for scale in (0.0, 2.0, opt_scale, 6.0, 12.0, 30.0, 80.0):
        z = scale * direction
        q = softmax(z)
        rows.append(
            {
                "scale": scale,
                "p_correct": float(q[0]),
                "loss": smoothed_loss(z, 0, eps),
                "loss_unsmoothed": float(-np.log(q[0])),
            }
        )
    return rows


# ------------------------------------------------------------ E. 前向 KL vs 反向 KL
def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def mixture_pdf(x) -> np.ndarray:
    """双峰目标分布：0.5·N(-2, 0.5²) + 0.5·N(2, 0.5²)。"""
    return 0.5 * _gauss(x, -2.0, 0.5) + 0.5 * _gauss(x, 2.0, 0.5)


def kl_to_mixture(mu: float, sigma: float, x, p) -> tuple[float, float]:
    """分别算 KL(p‖q) 与 KL(q‖p)，q = N(mu, sigma²)。"""
    p_safe = np.maximum(p, TINY)
    # q 在远离 mu 处会下溢到 0，log 会变成 -inf；截断到 TINY 对积分值没有可见影响
    q = np.maximum(_gauss(x, mu, sigma), TINY)
    forward = float(_trapz(p * (np.log(p_safe) - np.log(q)), x))
    reverse = float(_trapz(q * (np.log(q) - np.log(p_safe)), x))
    return forward, reverse


def fit_single_gaussian(n_x: int = 2001, n_mu: int = 121, n_sigma: int = 61) -> dict:
    """在 (mu, sigma) 网格上分别最小化前向 / 反向 KL。

    前向 KL(p‖q) 只依赖 q 的一二阶矩，最优解就是「矩匹配」：mu=0, sigma²=4.25。
    反向 KL(q‖p) 是 mode-seeking：最优解塌到其中一个峰上，另一个峰直接不管。
    """
    x = np.linspace(-8.0, 8.0, n_x)
    p = mixture_pdf(x)
    mus = np.linspace(-3.0, 3.0, n_mu)
    sigmas = np.geomspace(0.2, 3.0, n_sigma)

    best_f = (np.inf, 0.0, 0.0)
    best_r = (np.inf, 0.0, 0.0)
    for sigma in sigmas:
        for mu in mus:
            f, r = kl_to_mixture(mu, sigma, x, p)
            if f < best_f[0]:
                best_f = (f, mu, sigma)
            if r < best_r[0]:
                best_r = (r, mu, sigma)

    # 局部细化：在最优点附近再扫一遍
    def refine(center_mu, center_sigma, which):
        best = (np.inf, center_mu, center_sigma)
        for sigma in np.linspace(center_sigma * 0.8, center_sigma * 1.25, 41):
            for mu in np.linspace(center_mu - 0.6, center_mu + 0.6, 61):
                f, r = kl_to_mixture(mu, sigma, x, p)
                val = f if which == "forward" else r
                if val < best[0]:
                    best = (val, mu, sigma)
        return best

    bf = refine(best_f[1], best_f[2], "forward")
    br = refine(best_r[1], best_r[2], "reverse")
    return {
        "forward": {"kl": bf[0], "mu": bf[1], "sigma": bf[2]},
        "reverse": {"kl": br[0], "mu": br[1], "sigma": br[2]},
        "moment_match": {"mu": 0.0, "sigma": float(np.sqrt(4.25))},
    }


# ------------------------------------------------------------ F. log-sum-exp
def logsumexp_stability() -> dict:
    """logits 大到 1000 时，朴素 exp 直接上溢；减最大值后毫无问题。"""
    z = np.array([1000.0, 1001.0, 999.0])
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(z)
        naive_p = naive / naive.sum()
    stable = z - z.max()
    stable_p = np.exp(stable) / np.exp(stable).sum()
    # exp 的溢出阈值：log(float64 最大值) ≈ 709.78
    return {
        "z": z,
        "naive_exp_max": float(naive.max()),
        "naive_p": naive_p,
        "stable_p": stable_p,
        "overflow_at": float(np.log(np.finfo(np.float64).max)),
    }


# ------------------------------------------------------------------------ main
def main() -> None:
    print("=" * 72)
    print("信息论：熵 / 交叉熵 / KL / 温度 / 标签平滑 / log-sum-exp")
    print("=" * 72)

    # ---- A
    print("\n[A] 熵：均匀分布取到 log K，确定分布为 0")
    print("        K        H(p)      log K     差值")
    for row in entropy_of_uniform():
        print(
            f"    {row['K']:6d}   {row['H']:9.6f}  {row['log_K']:9.6f}"
            f"   {row['H'] - row['log_K']:+.2e}"
        )
    ps, H = bernoulli_curve()
    print(
        "    Bernoulli(p) 的熵："
        + "  ".join(f"p={p:.3g}→{h:.4f}" for p, h in zip(ps, H, strict=True))
    )
    print(f"    → 最大值在 p=0.5，等于 ln2 = {np.log(2):.6f}；两端趋于 0。")
    print(f"    H(p,q) - H(p) - KL(p‖q) 的最大残差 = {ce_identity():.2e}（恒等式成立）")

    # ---- B
    print("\n[B] 最大似然 == 最小交叉熵；但有限样本会让交叉熵「虚高」")
    print("      K    n        实测 E[KL]    (K-1)/(2n)    比值")
    for row in mle_gap():
        print(
            f"    {row['K']:4d}  {row['n']:6d}   {row['mean_kl']:11.3e}"
            f"   {row['theory']:11.3e}   {row['ratio']:.3f}"
        )
    print("    → 偏差随 1/n 衰减，且与类别数 K 成正比：词表越大，交叉熵越「虚高」。")
    print(
        "      所以训练集 loss 和验证集 loss 的差里，有一半只是估计偏差，不是过拟合。"
    )

    # ---- C
    print("\n[C] 温度缩放：argmax 不变，熵和困惑度可以差两个数量级")
    print("          T        熵 H      困惑度 e^H    最大概率    argmax")
    for row in temperature_sweep():
        print(
            f"    {row['T']:7.1f}   {row['H']:9.6f}   {row['ppl']:9.4f}"
            f"     {row['p_max']:.4f}      {row['argmax']}"
        )
    print("    → T=0.1 时分布已是浮点意义上的 one-hot，困惑度 1.0000（= 完全不困惑）；")
    print(f"      T=200 时熵从下方逼近 ln8 = {np.log(8):.6f}，困惑度逼近词表大小 8。")
    print("      这是「采样温度」的全部作用机制：不改变排序，只改变熵。")

    # ---- D
    print("\n[D] 标签平滑：最优置信度被封顶，最优损失不等于 0")
    ls = label_smoothing_optimum()
    print(f"    ε=0.1, K=10 → 最优点 q* = {fmt(ls['q_opt'], 4)}")
    print(
        f"    梯度下降与解析解的最大偏差 {ls['max_dev']:.2e}；"
        f"正确类置信度上限 {ls['p_correct']:.4f}"
    )
    print(f"    对应 logit gap = {ls['logit_gap']:.4f}（模型再自信也压不过这个值）")
    print(
        f"    最优损失 = {ls['loss_star']:.6f}（恰好等于 H(q*)，"
        f"校验 {ls['loss_formula_check']:.6f}），均匀分布时是 {ls['loss_at_uniform']:.4f}"
    )
    print("    沿「正确类 vs 其余均分」方向放大 logit：")
    print("      scale   正确类概率   平滑损失   未平滑损失")
    for row in smoothing_tradeoff():
        print(
            f"    {row['scale']:7.2f}   {row['p_correct']:10.4f}   {row['loss']:9.6f}"
            f"   {row['loss_unsmoothed']:10.4f}"
        )
    print(
        f"    → 未平滑损失单调下降到 0；平滑损失在 scale={ls['opt_scale']:.2f} 触底后回升。"
    )
    print(
        "      所以「loss 降到 0.5 以下」在有标签平滑的任务里是做不到的，别拿 0 当基准。"
    )

    # ---- E
    print("\n[E] 前向 KL 与反向 KL：一个覆盖所有峰，一个只锁一个峰")
    fit = fit_single_gaussian()
    fw, rv, mm = fit["forward"], fit["reverse"], fit["moment_match"]
    print("    目标 p = 0.5·N(-2, 0.25) + 0.5·N(2, 0.25)")
    print(
        f"    forward KL(p‖q)：mu={fw['mu']:+.2f}  sigma={fw['sigma']:.2f}  "
        f"KL={fw['kl']:.4f}"
    )
    print(
        f"    reverse KL(q‖p)：mu={rv['mu']:+.2f}  sigma={rv['sigma']:.2f}  "
        f"KL={rv['kl']:.4f}   （理论下界 ln2 = {np.log(2):.4f}）"
    )
    print(f"    矩匹配解析解：mu={mm['mu']:+.2f}  sigma={mm['sigma']:.2f}")
    print("    → 前向 KL 把 sigma 拉到 2.07（矩匹配：均值 0、方差 0.25+4=4.25），")
    print("      均值落在两峰正中间——那里 p 的密度几乎为 0，它也不在乎；")
    print("      反向 KL 直接放弃另一个峰，锁死在单峰上（mode-seeking）。")
    print("      变分推断、VAE 用反向 KL，所以后验容易「塌」到单个模式。")

    # ---- F
    print("\n[F] log-sum-exp：朴素实现上溢，减最大值后正确")
    ls2 = logsumexp_stability()
    print(f"    logits = {fmt(ls2['z'], 1)}")
    print(
        f"    exp(logits) 最大值 = {ls2['naive_exp_max']}（float64 在 {ls2['overflow_at']:.2f} 处上溢）"
    )
    print(f"    朴素概率 = {fmt(ls2['naive_p'], 4)}  ← inf/inf = nan")
    print(f"    稳定概率 = {fmt(ls2['stable_p'], 4)}  ← 正确")

    print("\n" + "-" * 72)
    print("一句话总结：熵衡量「不确定性」，交叉熵衡量「用 q 描述 p 的代价」，")
    print("KL 是这个代价里超出自身熵的那部分——它不对称，也不满足三角不等式。")
    print("-" * 72)


if __name__ == "__main__":
    main()
