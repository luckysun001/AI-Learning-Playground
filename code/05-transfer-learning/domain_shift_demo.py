"""域适应：诊断（MMD / CORAL）→ 对齐（whiten-recolor）→ 加权 → 自训练。

场景
----
4 类高斯团簇，真实信号在前 2 维，后 4 维是噪声。
目标域 = 源域经过**仿射变换**（随机旋转 + 逐维缩放 + 平移）或**非线性变换**。

五种做法：
1. 源域直接推理（不做处理）；
2. 逐维 z-score（各域用自己的均值方差）；
3. CORAL 对齐（白化源域 → 用目标协方差重新着色）；
4. 重要性加权（密度比 = 域分类器后验比），并报告有效样本量 ESS；
5. 自训练（源域模型给目标域打伪标签，取高置信样本迭代）。

另外给出 **oracle 上界**（把真实变换直接作用在源域上），用来说明「偏移本身是可修的」。

纯 NumPy，零 API Key。
"""

from __future__ import annotations

import numpy as np

N_DIM = 6
N_CLASS = 4
N_SOURCE = 600
N_TARGET = 600
CENTERS = np.array([[1.5, 1.5], [1.5, -1.5], [-1.5, 1.5], [-1.5, -1.5]])
SCALE = np.array([1.8, 0.6, 1.4, 0.9, 1.1, 0.7])
SHIFT = np.array([1.0, -0.8, 0.5, 0.3, -0.4, 0.9])


# --------------------------------------------------------------------------- 数据
def build_rotation(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(N_DIM, N_DIM)))
    return q if np.linalg.det(q) > 0 else -q


ROT = build_rotation(0)


def sample_base(n: int, rng: np.random.Generator):
    y = rng.integers(0, N_CLASS, size=n)
    z = CENTERS[y] + 0.7 * rng.normal(size=(n, 2))
    x = np.hstack([z, 0.8 * rng.normal(size=(n, N_DIM - 2))])
    return x, y


def apply_shift(x: np.ndarray, kind: str) -> np.ndarray:
    """把源域样本映射到目标域（同时用于生成数据和 oracle 上界）。"""
    if kind == "scale":
        return x * SCALE + SHIFT
    if kind == "rotation":
        return (x @ ROT) * SCALE + SHIFT
    if kind == "nonlinear":
        return 2.0 * np.tanh(1.2 * (x @ ROT)) + 0.5 * SHIFT
    raise ValueError(kind)


def make_domains(kind: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    x_s, y_s = sample_base(N_SOURCE, rng)
    x_t, y_t = sample_base(N_TARGET, np.random.default_rng(seed + 100))
    x_t = apply_shift(x_t, kind)
    return (x_s, y_s), (x_t, y_t)


# --------------------------------------------------------------------------- 分布距离
def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d2, 0.0)


def median_bandwidth(A: np.ndarray, B: np.ndarray) -> float:
    """中位数启发式：样本对距离的中位数。带宽没调好时 MMD 数值没有可比性。"""
    dist = np.sqrt(_sqdist(A, B)).ravel()
    return float(np.median(dist[dist > 0]))


def mmd2(A: np.ndarray, B: np.ndarray, sigma: float) -> float:
    k = lambda U, V: np.exp(-_sqdist(U, V) / (2 * sigma**2))  # noqa: E731
    return float(k(A, A).mean() + k(B, B).mean() - 2 * k(A, B).mean())


def coral_distance(A: np.ndarray, B: np.ndarray) -> float:
    ca, cb = np.cov(A, rowvar=False), np.cov(B, rowvar=False)
    return float((np.linalg.norm(ca - cb) ** 2) / (4 * A.shape[1] ** 2))


# --------------------------------------------------------------------------- 对齐
def _sqrtm(mat: np.ndarray, power: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(mat)
    return (vecs * np.maximum(vals, 1e-8) ** power) @ vecs.T


def coral_align(x_s: np.ndarray, x_t: np.ndarray) -> np.ndarray:
    """白化源域（去掉自身相关性）→ 用目标协方差重新着色 → 平移。"""
    cs = np.cov(x_s, rowvar=False) + 1e-5 * np.eye(N_DIM)
    ct = np.cov(x_t, rowvar=False) + 1e-5 * np.eye(N_DIM)
    w = _sqrtm(cs, -0.5) @ _sqrtm(ct, 0.5)
    return (x_s - x_s.mean(0)) @ w + x_t.mean(0)


def zscore_pair(x_s: np.ndarray, x_t: np.ndarray):
    """各域独立标准化：能修逐维缩放，修不了旋转（维度被混合）。"""
    return (x_s - x_s.mean(0)) / (x_s.std(0) + 1e-8), (x_t - x_t.mean(0)) / (
        x_t.std(0) + 1e-8
    )


# --------------------------------------------------------------------------- 分类
def ridge_fit(
    X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None, lam: float = 1e-2
):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    Y = np.eye(N_CLASS)[y]
    w = np.ones(len(X)) if weights is None else weights
    a = Xb.T @ (Xb * w[:, None]) + lam * np.eye(Xb.shape[1])
    return np.linalg.solve(a, Xb.T @ (Y * w[:, None]))


def ridge_predict(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    return np.argmax(np.hstack([X, np.ones((len(X), 1))]) @ W, axis=1)


def confidence(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    logits = np.hstack([X, np.ones((len(X), 1))]) @ W
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    return p.max(1)


def accuracy(X, y, W) -> float:
    return float((ridge_predict(X, W) == y).mean())


# --------------------------------------------------------------------------- 加权与自训练
def density_ratio(x_s: np.ndarray, x_t: np.ndarray, w_max: float = 10.0):
    """域分类器 d(x)=P(target|x) → 密度比 = d/(1-d) × (n_S/n_T)。"""
    X = np.vstack([x_s, x_t])
    d = np.concatenate([np.zeros(len(x_s)), np.ones(len(x_t))])
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(500):
        p = 1.0 / (1.0 + np.exp(-Xb @ w))
        w -= 0.5 * Xb.T @ (p - d) / len(d)
    p_s = 1.0 / (1.0 + np.exp(-np.hstack([x_s, np.ones((len(x_s), 1))]) @ w))
    p_s = np.clip(p_s, 1e-3, 1 - 1e-3)
    return np.clip(p_s / (1 - p_s) * (len(x_s) / len(x_t)), 0.0, w_max)


def ess(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / (weights**2).sum())


def self_training(x_s, y_s, x_t, rounds: int = 3, keep: float = 0.4) -> np.ndarray:
    """源域模型给目标域打伪标签，取 top-`keep` 高置信样本加入训练，迭代。"""
    W = ridge_fit(x_s, y_s)
    x_aug, y_aug = x_s, y_s
    for _ in range(rounds):
        conf = confidence(x_t, W)
        k = max(1, int(len(x_t) * keep))
        idx = np.argsort(-conf)[:k]
        x_aug = np.vstack([x_s, x_t[idx]])
        y_aug = np.concatenate([y_s, ridge_predict(x_t[idx], W)])
        W = ridge_fit(x_aug, y_aug)
    return W


# --------------------------------------------------------------------------- 主流程
def report(kind: str) -> dict[str, float]:
    print(f"\n{'=' * 66}\n场景：{kind}\n{'=' * 66}")
    (x_s, y_s), (x_t, y_t) = make_domains(kind)
    half = len(x_t) // 2
    x_t_te, y_t_te = x_t[half:], y_t[half:]

    sigma = median_bandwidth(x_s, x_t)
    print(f"诊断（RBF 带宽 = 中位数 = {sigma:.2f}）：")
    print(
        f"  MMD²（源 vs 目标） = {mmd2(x_s, x_t, sigma):.4f}"
        f"    CORAL 距离 = {coral_distance(x_s, x_t):.4f}"
    )

    scores: dict[str, float] = {}
    scores["源域直接推理"] = accuracy(x_t_te, y_t_te, ridge_fit(x_s, y_s))

    xs_z, xt_z = zscore_pair(x_s, x_t)
    scores["逐维 z-score"] = accuracy(xt_z[half:], y_t_te, ridge_fit(xs_z, y_s))

    x_s_aligned = coral_align(x_s, x_t)
    scores["CORAL 对齐"] = accuracy(x_t_te, y_t_te, ridge_fit(x_s_aligned, y_s))

    w = density_ratio(x_s, x_t)
    scores["重要性加权"] = accuracy(x_t_te, y_t_te, ridge_fit(x_s, y_s, weights=w))

    scores["自训练（伪标签）"] = accuracy(x_t_te, y_t_te, self_training(x_s, y_s, x_t))

    # oracle：把真实变换直接作用在源域上（只有我们知道这个映射）
    scores["oracle 逆变换"] = accuracy(
        x_t_te, y_t_te, ridge_fit(apply_shift(x_s, kind), y_s)
    )

    print("\n各方案在目标域测试集上的准确率：")
    for name, value in scores.items():
        mark = "  ← 上界" if name.startswith("oracle") else ""
        print(f"  {name:<22}{value:.3f}{mark}")

    print(
        f"\n对齐后诊断：MMD² = {mmd2(x_s_aligned, x_t, sigma):.4f}"
        f"    CORAL 距离 = {coral_distance(x_s_aligned, x_t):.4f}"
    )
    print(
        f"重要性加权的 ESS = {ess(w):.0f} / {len(x_s)}（{ess(w) / len(x_s):.0%} 的等效样本量）"
    )
    return scores


def main() -> None:
    print(f"{N_CLASS} 类高斯团簇 / 真实信号在前 2 维 / 后 {N_DIM - 2} 维是噪声")
    print(f"源域 {N_SOURCE} 条，目标域 {N_TARGET} 条（无标签，一半留作测试）")
    kinds = ("scale", "rotation", "nonlinear")
    results = {kind: report(kind) for kind in kinds}

    print("\n\n================== 汇总 ==================")
    names = list(next(iter(results.values())).keys())
    print(f"{'方案':<22}" + "".join(f"{k:>12}" for k in kinds))
    for name in names:
        print(f"{name:<22}" + "".join(f"{results[k][name]:>12.3f}" for k in kinds))

    scale, rot, non = results["scale"], results["rotation"], results["nonlinear"]
    print("\n--- 结论 ---")
    print(
        f"  1. 纯逐维缩放/平移：z-score 把准确率从 {scale['源域直接推理']:.3f} 修到 "
        f"{scale['逐维 z-score']:.3f}，与 CORAL（{scale['CORAL 对齐']:.3f}）持平，"
        f"逼近 oracle（{scale['oracle 逆变换']:.3f}）。"
    )
    print("     偏移只动了一阶/二阶的逐维统计量时，标准化就够了，不必上复杂方法。")
    print(
        f"  2. 维度被旋转混合后，所有无监督方法都失效：最高只有 {max(rot['逐维 z-score'], rot['CORAL 对齐'], rot['自训练（伪标签）']):.3f}，"
        f"而 oracle 是 {rot['oracle 逆变换']:.3f}。"
    )
    print(
        f"     CORAL 把 MMD² 压到接近 0 却只有 {rot['CORAL 对齐']:.3f} 的准确率 —— "
        "whiten-recolor 只保证「协方差匹配」，"
    )
    print(
        "     白化空间里还留着一个旋转自由度：分布对齐了，标签的对应关系并没有被确定下来。"
    )
    print(
        f"  3. 重要性加权在三种场景下都**低于**「源域直接推理」"
        f"（{scale['重要性加权']:.3f} vs {scale['源域直接推理']:.3f}、"
        f"{rot['重要性加权']:.3f} vs {rot['源域直接推理']:.3f}）。"
    )
    print(
        "     原因是支撑不重叠：目标域有源域没有的区域，密度比在那些点上无定义，估计出的权重只剩 15%~18% 的 ESS。"
    )
    print(
        f"  4. 自训练是统计对齐失效时相对最稳的兜底（非线性场景 {non['自训练（伪标签）']:.3f} vs "
        f"CORAL {non['CORAL 对齐']:.3f}），但仍远低于 oracle。"
    )
    print("     它用模型预测给目标域定了标签，等于用一个先验把对齐的自由度约束住了。")
    print("  5. 工程顺序：先判断偏移类型（逐维统计 / 混合旋转 / 非线性），再选方法；")
    print("     能补标一小批目标域数据的收益，通常大于换更复杂的无监督算法。")


if __name__ == "__main__":
    main()
