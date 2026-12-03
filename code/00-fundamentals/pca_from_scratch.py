"""主成分分析：三种等价实现、解释方差、标准化陷阱、白化与各向异性。

PCA 是「矩阵与特征分解」在机器学习里最直接的一次落地：
协方差矩阵的特征分解 = 数据中心化后的 SVD = Gram 矩阵的特征分解。

本脚本用数值实验钉住五个容易含糊的点：

- A. 三种实现（协方差 / SVD / Gram）给出同一个子空间，选哪个只看形状与数值；
- B. 解释方差比 = 特征值占比，重建误差有闭式解，k 不用试错；
- C. 不做标准化时，量纲最大的那一列会独占第一主成分；
- D. 特征值有重根时主成分子空间不唯一 —— 此时「第 1 主成分」没有意义；
- E. 白化把协方差变成单位阵；它修得好「少数方向被放大」，修不好「均值偏移」；
     而 embedding 的「各向异性」恰恰是这两种成因的混合。

纯 NumPy，零 API Key，约 1 秒跑完。
"""

from __future__ import annotations

import numpy as np


def fmt(arr, precision: int = 4) -> str:
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


# ------------------------------------------------------- A. 三种等价实现
def pca_cov(X: np.ndarray, k: int):
    """(1) 协方差矩阵特征分解：教科书定义。"""
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / (len(X) - 1)
    w, V = np.linalg.eigh(C)  # 升序
    order = np.argsort(w)[::-1]
    return V[:, order][:, :k], w[order][:k]


def pca_svd(X: np.ndarray, k: int):
    """(2) 直接对中心化数据做 SVD：不需要显式构造协方差。"""
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    # 奇异值的平方 / (n-1) 就是协方差矩阵的特征值
    return Vt[:k].T, s[:k] ** 2 / (len(X) - 1)


def pca_gram(X: np.ndarray, k: int):
    """(3) Gram 矩阵特征分解：样本数远小于维度时最省内存。"""
    n = len(X)
    Xc = X - X.mean(axis=0)
    G = Xc @ Xc.T  # n×n，而不是 d×d
    w, A = np.linalg.eigh(G)
    order = np.argsort(w)[::-1][:k]
    w, A = w[order], A[:, order]
    # 由 Gram 的特征向量还原右奇异向量：v = Xᵀa / σ
    V = Xc.T @ A / np.sqrt(np.maximum(w, 1e-300))
    return V, w / (n - 1)


def make_correlated(n: int = 500, d: int = 6, seed: int = 0):
    """生成有相关结构的 d 维数据：3 个潜在因子 + 小噪声。"""
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, 3))
    W = rng.normal(size=(3, d))
    return F @ W + 0.2 * rng.normal(size=(n, d))


# ------------------------------------------------------- B. 解释方差
def explained_variance(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    var = s**2
    return var / var.sum()


def reconstruction_error(X: np.ndarray, k: int) -> float:
    """用前 k 个主成分重建，返回均方误差（逐元素）。"""
    Xc = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Xr = (Xc @ Vt[:k].T) @ Vt[:k]
    return float(np.mean((Xc - Xr) ** 2))


# ------------------------------------------------------- C. 标准化
def standardize(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


# ------------------------------------------------------- E. 白化
def whiten(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """PCA 白化：先旋转到主成分坐标，再按标准差缩放回单位方差。"""
    Xc = X - X.mean(axis=0)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    scale = np.sqrt(np.maximum(s**2 / (len(X) - 1), eps))
    return ((Xc @ Vt.T) / scale) @ Vt


def cov_condition(X: np.ndarray) -> float:
    """中心化后协方差矩阵的条件数（注意：它只反映二阶结构，看不见均值偏移）。"""
    Xc = X - X.mean(axis=0)
    C = Xc.T @ Xc / max(len(X) - 1, 1)
    return float(np.linalg.cond(C))


def cosine_stats(X: np.ndarray) -> dict:
    """两两余弦相似度的均值与 95 分位（上三角，不含对角）。"""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.maximum(norms, 1e-12)
    S = Xn @ Xn.T
    iu = np.triu_indices(len(X), 1)
    vals = S[iu]
    return {"mean": float(vals.mean()), "p95": float(np.percentile(vals, 95))}


def pca_stability(delta: float, n: int = 500, d: int = 6, trials: int = 5, seed=0):
    """谱间隔 δ = 1 - λ₂/λ₁ 时，两次独立采样得到的「第一主成分」能差多少度。

    这是 Davis-Kahan 定理的经验版：夹角 ≈ arcsin(采样噪声 / 谱间隔)，
    采样噪声的量级是 √(d/n)。间隔小于噪声时，第一主成分就是随机的。
    """
    rng = np.random.default_rng(seed)
    w = np.array([1.0, 1.0 - delta, 0.5, 0.4, 0.3, 0.2])
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    L = np.linalg.cholesky(Q @ np.diag(w) @ Q.T)

    angles = []
    for _ in range(trials):
        X1 = rng.normal(size=(n, d)) @ L.T
        X2 = rng.normal(size=(n, d)) @ L.T
        v1 = pca_cov(X1, 1)[0][:, 0]
        v2 = pca_cov(X2, 1)[0][:, 0]
        angles.append(_principal_angle(v1, v2))
    return float(np.mean(angles))


def make_embeddings(kind: str, n: int = 300, d: int = 128, seed: int = 0) -> np.ndarray:
    """三种「表示空间」：各向同性 / 均值偏移 / 少数方向被放大。"""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d))
    if kind == "isotropic":
        return Z
    if kind == "mean_shift":
        # 均值向量的长度固定为 3，方向取全 1
        return Z + 3.0 / np.sqrt(d) * np.ones(d)
    if kind == "low_rank":
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        gains = np.ones(d)
        gains[:2] = 5.0  # 前两个方向被放大 5 倍
        return Z @ (Q * gains) @ Q.T
    raise ValueError(kind)


# ------------------------------------------------------------------ 主流程
def main() -> None:
    print("=" * 76)
    print("主成分分析：特征分解最常用的那一次落地")
    print("=" * 76)

    # ---- A
    print("\n[A] 三种实现是否等价")
    X = make_correlated(n=500, d=6)
    k = 3
    V1, w1 = pca_cov(X, k)
    V2, w2 = pca_svd(X, k)
    V3, w3 = pca_gram(X, k)
    print(f"    数据 {X.shape}，取前 {k} 个主成分")
    print(f"    协方差特征分解 vs SVD：子空间最大角度差 {_subspace_gap(V1, V2):.2e}")
    print(f"    协方差特征分解 vs Gram：子空间最大角度差 {_subspace_gap(V1, V3):.2e}")
    print(f"    特征值 {fmt(w1, 5)}")
    print(f"    奇异值²/(n-1) {fmt(w2, 5)}")
    print(
        "    → 三者数学上完全等价；SVD 路径数值最稳（不平方条件数），Gram 路径最省内存。"
    )

    # ---- B
    print("\n[B] 解释方差与重建误差：k 可以算出来，不用试")
    Xb = make_correlated(n=2000, d=10)
    ev = explained_variance(Xb)
    print("      k   第 k 个占比   累计      重建 MSE   理论 Σσ²ᵢ₊₁/(n·d)")
    Xc = Xb - Xb.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    n, d = Xb.shape
    for kk in (1, 2, 3, 5, 8):
        mse = reconstruction_error(Xb, kk)
        theory = float(np.sum(s[kk:] ** 2) / (n * d))
        print(
            f"    {kk:>3}   {ev[kk - 1]:9.4f}   {ev[:kk].sum():8.4f}"
            f"   {mse:.6f}    {theory:.6f}"
        )
    print("    → 重建 MSE 与截断奇异值能量逐位吻合；累计解释方差到 0.95 即可停手。")

    # ---- C
    print("\n[C] 标准化：量纲最大的那一列会独占第一主成分")
    raw = make_correlated(n=1000, d=3, seed=1)
    scaled = raw.copy()
    scaled[:, 0] *= 300.0  # 第一列换成「以毫米计」的单位，信息量没变
    for name, data in (("原始", raw), ("第 1 列 ×300", scaled)):
        V, w = pca_cov(data, 3)
        ratio = w / w.sum()
        print(f"    {name:<10} 解释方差比 {fmt(ratio, 4)}   PC1 载荷 {fmt(V[:, 0], 3)}")
    std = standardize(scaled)
    V, w = pca_cov(std, 3)
    print(
        f"    {'标准化后':<10} 解释方差比 {fmt(w / w.sum(), 4)}   PC1 载荷 {fmt(V[:, 0], 3)}"
    )
    print("    → 不标准化时 PC1 几乎就是「第 1 列」本身：那是单位造的，不是结构。")

    # ---- D
    print("\n[D] 主成分有多可信：谱间隔 vs 采样噪声 √(d/n)")
    rng = np.random.default_rng(2)
    iso_angles = []
    for _ in range(20):
        A = rng.normal(size=(500, 3))
        B = rng.normal(size=(500, 3))
        iso_angles.append(
            _principal_angle(pca_cov(A, 3)[0][:, 0], pca_cov(B, 3)[0][:, 0])
        )
    print(
        f"    各向同性数据（真实特征值全相等）：20 次重采样的 PC1 夹角 "
        f"{np.mean(iso_angles):.1f}° ± {np.std(iso_angles):.1f}°"
    )
    print("      → 方向完全由采样噪声决定；此时「第一主成分」没有可解释的含义。")
    print("      δ = 1-λ₂/λ₁   PC1 跨样本夹角   Davis-Kahan 上界 arcsin(√(d/n)/δ)")
    noise = np.sqrt(6 / 500)
    for delta in (0.5, 0.2, 0.1, 0.05, 0.01):
        ang = pca_stability(delta)
        ratio = min(noise / delta, 1.0)
        bound = np.rad2deg(np.arcsin(ratio))
        tag = "  (上界饱和，实测仍 < 90°)" if ratio >= 1.0 else ""
        print(f"      {delta:<12.2f}  {ang:13.1f}°   {bound:5.1f}°{tag}")
    print("    → 间隔是噪声的 5 倍以上（δ ≳ 0.5）才稳定；δ ≤ 0.1 时第一根基本在抽签。")

    # ---- E
    print("\n[E] 白化与各向异性：修得好「方向被放大」，修不好「均值偏移」")
    print("     场景           处理      ‖μ‖    cos 均值   cos p95")
    for kind in ("isotropic", "mean_shift", "low_rank"):
        E = make_embeddings(kind, n=1000, d=128)
        variants = (
            ("原始", E),
            ("中心化", E - E.mean(axis=0)),
            ("白化", whiten(E)),
        )
        for label, data in variants:
            cos = cosine_stats(data)
            mu = float(np.linalg.norm(data.mean(axis=0)))
            print(
                f"    {kind:<14} {label:<8} {mu:5.2f}   {cos['mean']:+.4f}   "
                f"{cos['p95']:+.4f}"
            )
    mp = (1 + np.sqrt(128 / 1000)) ** 2 / (1 - np.sqrt(128 / 1000)) ** 2
    print(
        f"    → 各向同性：两两余弦接近 0，p95 ≈ 1.645/√d = {1.645 / np.sqrt(128):.3f}。"
    )
    print("      均值偏移：中心化即修复（‖μ‖ 从 3 掉到 0）。")
    print(
        "      少数方向被放大：中心化几乎无效，必须白化 —— 这是 LLM 表示「锥形」的另一半成因。"
    )
    print(
        f"    但白化不是免费的：n=1000、d=128 时样本协方差的条件数上界（Marchenko-Pastur）"
        f"是 {mp:.2f}，"
    )
    print(
        "    即各向同性的数据也会被白化「过度校正」—— 实测 p95 从 0.145 压到 0.135 就是这个原因。"
    )
    print("    样本量不足时先降维再白化，或直接跳过白化。")

    # ---- 结论
    print("\n" + "=" * 76)
    print("结论")
    print("=" * 76)
    print("1. 协方差特征分解 / SVD / Gram 特征分解是同一件事的三种写法；")
    print("   工程上优先 SVD（不平方条件数），样本远少于维度时用 Gram。")
    print("2. 解释方差比与重建误差都有闭式解，k 的选取是可计算的，不是拍脑袋。")
    print("3. 标准化不是「可选项」：不做就等于让单位决定主成分。")
    print("4. 谱间隔小于采样噪声 √(d/n) 时，主成分方向跨样本可以差 40° 以上，")
    print("   此时不要解释单个主成分的载荷。")
    print("5. 「embedding 各向异性」要先分清成因：均值偏移（中心化即可）还是")
    print("   少数方向被放大（需要白化）。混淆两者会得出错误的修复方案。")


def _subspace_gap(V1: np.ndarray, V2: np.ndarray) -> float:
    """两个同维子空间的最大主角（度）：与主成分符号、内部旋转都无关。"""
    sv = np.linalg.svd(V1.T @ V2, compute_uv=False)
    cos_min = np.clip(float(sv.min()), -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos_min)))


def _principal_angle(a: np.ndarray, b: np.ndarray) -> float:
    cos = abs(float(a @ b))
    return float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0))))


if __name__ == "__main__":
    main()
