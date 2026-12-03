"""矩阵与特征分解：谱分解、SVD、低秩近似、条件数、幂迭代。

所有结论都用数值实验「验一遍」，而不是只写公式：

- A. SVD 的几何含义：单位球被映射成椭球，半轴长恰好是奇异值；
- B. 对称矩阵可正交对角化，而旋转矩阵连实特征值都没有；
- C. 幂迭代：向量按 (λ₂/λ₁)^k 收敛、Rayleigh 商按平方收敛，
     谱间隔小时 Rayleigh 商看起来「收敛了」其实是假象；
- D. Eckart-Young：截断 SVD 是所有 rank-k 矩阵里 Frobenius 误差最小的；
- E. 条件数放大误差；显式算 XᵀX 会把条件数平方、白丢一半有效位；
- F. LoRA 的低秩增量在奇异值谱上是硬截断（只有 r 个非零值）。

纯 NumPy，零 API Key，约 1 秒跑完。
"""

from __future__ import annotations

import numpy as np


def fmt(arr, precision: int = 4) -> str:
    """数组转字符串：加上 0.0 消掉 -0.0，并放宽换行宽度。"""
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


# --------------------------------------------------------------------- A. SVD 几何
def svd_geometry() -> dict:
    """验证：单位球在任意方向上的最大拉伸 == 最大奇异值。"""
    # 先沿坐标轴分别拉伸 3 倍和 0.5 倍，再整体旋转 30°：非对称，特征分解不好解释
    t = np.deg2rad(30)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    A = R @ np.diag([3.0, 0.5])

    U, s, Vt = np.linalg.svd(A)

    # 暴力法：在单位圆上密采样，找 ||Ax|| 的最大 / 最小值
    theta = np.linspace(0, 2 * np.pi, 200_001)
    X = np.stack([np.cos(theta), np.sin(theta)])
    norms = np.linalg.norm(A @ X, axis=0)

    # 解析法：||Ax||² 的极值就是 AᵀA 的特征值，即奇异值的平方
    eigvals = np.linalg.eigvalsh(A.T @ A)

    return {
        "A": A,
        "sigma": s,
        "brute_max": float(norms.max()),
        "brute_min": float(norms.min()),
        "eig_sqrt": np.sqrt(np.sort(eigvals)[::-1]),
        "left_dir": U[:, 0],  # 输出空间里最拉伸的方向
        "right_dir": Vt[0],  # 对应的输入方向
        "orthogonality": bool(np.allclose(U.T @ U, np.eye(2))),
    }


# ------------------------------------------------------- B. 对称 vs 非对称矩阵
def symmetric_spectrum(n: int = 2000, seed: int = 0) -> dict:
    """协方差矩阵：实对称半正定，一定能正交对角化。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)) @ np.array(
        [[1.0, 0.8, 0.2], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]
    )
    C = X.T @ X / len(X)
    w, V = np.linalg.eigh(C)  # eigh：升序、返回实特征值、向量正交
    return {
        "eigvals": w,
        "max_residual": float(np.abs(C @ V - V * w).max()),
        "orthonormal": bool(np.allclose(V.T @ V, np.eye(3))),
        "min_eigval": float(w.min()),
    }


def rotation_spectrum(deg: float = 45.0) -> dict:
    """旋转矩阵：作用是把平面转一圈，不存在被「保持方向」的实向量。"""
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    w, V = np.linalg.eig(R)
    return {
        "eigvals": w,
        "max_imag": float(np.abs(w.imag).max()),
        # 但 SVD 一定存在：旋转是等距变换，两个奇异值都是 1
        "singular_values": np.linalg.svd(R, compute_uv=False),
    }


def defective_matrix() -> dict:
    """Jordan 块 [[1,1],[0,1]]：特征值重根，但只有 1 个线性无关的特征向量。"""
    J = np.array([[1.0, 1.0], [0.0, 1.0]])
    w, V = np.linalg.eig(J)
    return {
        "eigvals": w,
        "eigvec_cond": float(np.linalg.cond(V)),
        "singular_values": np.linalg.svd(J, compute_uv=False),
    }


# ---------------------------------------------------------------- C. 幂迭代
def build_symmetric(lambdas, seed: int = 0):
    """用随机正交基 + 指定特征值构造对称矩阵，返回 (A, Q)。

    Q 的列是特征向量；返回它才能构造「系数已知」的初始向量。
    """
    n = len(lambdas)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q @ np.diag(lambdas) @ Q.T, Q


def power_iteration(A: np.ndarray, v0: np.ndarray, steps: int = 20) -> list:
    """幂迭代，返回每步的 Rayleigh 商、与真主特征向量的夹角（度）。"""
    w, V = np.linalg.eigh(A)
    lam = w[-1]
    v_true = V[:, -1]

    v = v0 / np.linalg.norm(v0)
    history = []
    for k in range(1, steps + 1):
        Av = A @ v
        v = Av / np.linalg.norm(Av)
        rq = float(v @ A @ v)
        cos = abs(float(v @ v_true))
        history.append(
            {
                "step": k,
                "rayleigh": rq,
                # Rayleigh 商的误差是 O(角度²)，比向量本身收敛快一档
                "gap": abs(rq - lam),
                "angle_deg": float(np.rad2deg(np.arccos(np.clip(cos, -1.0, 1.0)))),
            }
        )
    return history


# ------------------------------------------------------------- D. 低秩近似
def make_low_rank(m: int = 50, n: int = 40, rank: int = 5, noise: float = 0.3, seed=0):
    """真实秩 rank 的信号 + 满秩噪声。"""
    rng = np.random.default_rng(seed)
    B = rng.normal(size=(m, rank))
    C = rng.normal(size=(rank, n))
    return B @ C + noise * rng.normal(size=(m, n))


def truncate_svd(A: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]


def random_subspace_rank_k(
    A: np.ndarray, k: int, trials: int = 5, seed: int = 0
) -> list:
    """Eckart-Young 的「对手」：同样是 rank ≤ k，但子空间靠随机正交基投影得到。

    投影 P PᵀA 一定 rank ≤ k，且是「在这个子空间里」的最优逼近——
    真正的对手不是它「没拟合好」，而是「子空间选错了」。
    """
    rng = np.random.default_rng(seed)
    m = A.shape[0]
    errs = []
    for _ in range(trials):
        P, _ = np.linalg.qr(rng.normal(size=(m, k)))
        errs.append(float(np.linalg.norm(A - P @ (P.T @ A))))
    return errs


def low_rank_curve(A: np.ndarray, kmax: int = 10) -> list:
    s = np.linalg.svd(A, compute_uv=False)
    total = np.linalg.norm(A)
    rows = []
    for k in range(1, kmax + 1):
        err = np.linalg.norm(A - truncate_svd(A, k)) / total
        # Eckart-Young：最优 rank-k 的 Frobenius 误差就是尾部奇异值的能量
        theory = np.sqrt(np.sum(s[k:] ** 2)) / total
        rows.append(
            {
                "k": k,
                "err": float(err),
                "theory": float(theory),
                "energy": float(np.sum(s[:k] ** 2) / np.sum(s**2)),
            }
        )
    return rows


# ------------------------------------------------------------- E. 条件数
def build_collinear(eps: float, n: int = 200, d: int = 4, seed: int = 0):
    """第 3 列 = 第 1 列 + ε·噪声：ε 越小，两列越接近线性相关。

    注意不能写成 col2 = col0 + ε·col1 —— 那在浮点意义上对任意 ε 都是精确秩亏，
    条件数恒为无穷。必须用独立噪声，才能扫出有限的条件数。
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    X[:, 2] = X[:, 0] + eps * rng.normal(size=n)
    true_theta = np.array([1.0, -2.0, 0.5, 3.0])
    y = X @ true_theta + 1e-6 * rng.normal(size=n)
    return X, y, true_theta


def normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """教科书解法 (XᵀX)⁻¹Xᵀy —— 显式构造正规方程。"""
    return np.linalg.solve(X.T @ X, X.T @ y)


def condition_experiment(eps_list=(1.0, 1e-2, 1e-4, 1e-6, 1e-8)) -> list:
    rows = []
    for eps in eps_list:
        X, y, true_theta = build_collinear(eps)
        scale = np.linalg.norm(true_theta)
        theta_ne = normal_equation(X, y)
        theta_ls = np.linalg.lstsq(X, y, rcond=None)[0]
        rows.append(
            {
                "eps": eps,
                "kappa": float(np.linalg.cond(X)),
                "kappa_sq": float(np.linalg.cond(X.T @ X)),
                "err_normal": float(np.linalg.norm(theta_ne - true_theta) / scale),
                "err_lstsq": float(np.linalg.norm(theta_ls - true_theta) / scale),
            }
        )
    return rows


def float32_experiment(eps: float = 1e-4) -> dict:
    """同一份数据降到 float32：正规方程与 SVD 解法（lstsq）差多远？"""
    X, y, true_theta = build_collinear(eps)
    scale = np.linalg.norm(true_theta)
    X32, y32 = X.astype(np.float32), y.astype(np.float32)

    theta_ne32 = normal_equation(X32, y32)
    theta_ls32 = np.linalg.lstsq(X32, y32, rcond=None)[0]
    theta_ne64 = normal_equation(X, y)
    theta_ls64 = np.linalg.lstsq(X, y, rcond=None)[0]

    def rel(t):
        return float(np.linalg.norm(np.asarray(t, dtype=float) - true_theta) / scale)

    return {
        "dtype": str(theta_ne32.dtype),
        "kappa": float(np.linalg.cond(X)),
        # 正规方程实际求解的矩阵是 XᵀX：它的条件数是 κ(X)²
        "kappa_sq": float(np.linalg.cond(X.T @ X)),
        "err_ne64": rel(theta_ne64),
        "err_ls64": rel(theta_ls64),
        "err_ne32": rel(theta_ne32),
        "err_ls32": rel(theta_ls32),
    }


def hilbert_experiment(sizes=(5, 8, 10, 12)) -> list:
    """Hilbert 矩阵是经典的病态矩阵：κ 随 n 指数增长。"""
    rows = []
    for n in sizes:
        H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
        rows.append({"n": n, "kappa": float(np.linalg.cond(H))})
    return rows


# ------------------------------------------------------------- F. LoRA 的秩
def lora_spectrum(d: int = 64, r: int = 4, scale: float = 0.02, seed: int = 0) -> dict:
    """LoRA 的低秩增量 ΔW = B·A：奇异值谱只有 r 个非零值。"""
    rng = np.random.default_rng(seed)
    A = rng.normal(0, scale, size=(r, d))
    B = rng.normal(0, scale, size=(d, r))
    s = np.linalg.svd(B @ A, compute_uv=False)
    tol = 1e-12 * s[0]
    return {
        "rank": int(np.sum(s > tol)),
        "top": s[: r + 2],
        "fro": float(np.linalg.norm(B @ A)),
    }


def dense_spectrum(d: int = 64, seed: int = 0) -> dict:
    """同样形状的稠密矩阵作对照：满秩，奇异值缓慢衰减。"""
    rng = np.random.default_rng(seed)
    s = np.linalg.svd(rng.normal(0, 0.02, size=(d, d)), compute_uv=False)
    tol = 1e-12 * s[0]
    return {"rank": int(np.sum(s > tol)), "top": s[:6]}


# ------------------------------------------------------------------ 主流程
def main() -> None:
    print("=" * 76)
    print("矩阵与特征分解：六个必须「亲眼看到」的事实")
    print("=" * 76)

    # ---- A
    print("\n[A] SVD 的几何含义：单位圆 → 椭圆，半轴长 == 奇异值")
    g = svd_geometry()
    print("    A = 旋转(30°) · diag(3.0, 0.5)")
    print(f"    σ = {fmt(g['sigma'], 6)}")
    print(f"    密采样 max‖Ax‖ = {g['brute_max']:.6f}   → σ₁ = {g['sigma'][0]:.6f}")
    print(f"    密采样 min‖Ax‖ = {g['brute_min']:.6f}   → σ₂ = {g['sigma'][1]:.6f}")
    print(f"    √eig(AᵀA)      = {fmt(g['eig_sqrt'], 6)}")
    # SVD 的符号是任意的（u、v 同时取负不改变 A），这里取绝对值只表示「方向」
    print(
        f"    输入方向 v₁ = {fmt(np.abs(g['right_dir']), 3)}（x 轴）"
        f" → 输出方向 u₁ = {fmt(np.abs(g['left_dir']), 3)}"
    )
    print(
        "    → 特征向量是「不变方向」（A x = λx），奇异向量是「最省秩的输入/输出坐标轴」。"
    )

    # ---- B
    print("\n[B] 对称矩阵 vs 旋转矩阵 vs Jordan 块")
    sym = symmetric_spectrum()
    print(f"    协方差矩阵（实对称）：λ = {fmt(sym['eigvals'], 4)}")
    print(f"      ‖Cv-λv‖∞ = {sym['max_residual']:.2e}，VᵀV = I ？{sym['orthonormal']}")
    print("      → 谱定理：实对称矩阵一定可被正交矩阵对角化，特征值全为实数。")

    rot = rotation_spectrum()
    print(f"    旋转 45°：λ = {fmt(rot['eigvals'].real, 4)} ± {rot['max_imag']:.4f}i")
    print(
        f"      没有实特征值（虚部 {rot['max_imag']:.3f}），"
        f"而奇异值 {fmt(rot['singular_values'], 4)} 依然漂亮"
    )
    print("      → 特征分解只在可对角化时成立；SVD 对任意矩阵都存在。")

    jor = defective_matrix()
    print(f"    Jordan 块 [[1,1],[0,1]]：λ = {fmt(jor['eigvals'].real, 4)}（重根）")
    print(f"      特征向量矩阵条件数 = {jor['eigvec_cond']:.1e} → 实际不可对角化")
    print(f"      奇异值 {fmt(jor['singular_values'], 4)} 依然良好（黄金比）")

    # ---- C
    print("\n[C] 幂迭代：向量按 (λ₂/λ₁)^k 收敛，Rayleigh 商按平方收敛")
    print("      λ₂/λ₁   20 步夹角(°)   理论 (λ₂/λ₁)²⁰ (rad)   Rayleigh gap")
    for lam2 in (0.5, 0.9, 0.99, 0.999):
        A, Q = build_symmetric([1.0, lam2, 0.3, 0.1])
        # v0 在特征基下系数全为 1：这样 v_k 只剩「主分量 + (λ₂/λ₁)^k 的第二分量」，
        # 夹角精确等于 atan((λ₂/λ₁)^k)，可与理论直接对照
        v0 = Q @ np.ones(4)
        hist = power_iteration(A, v0, steps=20)
        print(
            f"      {lam2:<6.3f}  {hist[-1]['angle_deg']:11.4f}   "
            f"{lam2**20:<20.2e}  {hist[-1]['gap']:.2e}"
        )
    print("      → 夹角 = atan((λ₂/λ₁)^20)：谱间隔 1e-3 时 20 步几乎没动。")

    lam2 = 0.999
    A, Q = build_symmetric([1.0, lam2, 0.3, 0.1])
    hist = power_iteration(A, Q @ np.ones(4), steps=20)
    print(
        f"    注意 gap 只有 {hist[-1]['gap']:.2e}，看似收敛，实际夹角还有 "
        f"{hist[-1]['angle_deg']:.1f}°："
    )
    print(
        "      Rayleigh 商的误差是 O(夹角²)≈O((λ₂/λ₁)^2k)，谱间隔小时它会骗人 ——"
        " 判断收敛要看向量残差 ‖Av-λv‖，不是 |λ̂-λ|。"
    )
    need = int(np.ceil(np.log(1e-6) / np.log(lam2)))
    print(f"      要把夹角压到 1e-6 弧度，需要约 {need} 步（而不是 20 步）。")

    # ---- D
    print("\n[D] Eckart-Young：截断 SVD 是最优 rank-k 近似")
    A = make_low_rank(rank=5, noise=0.3)
    curve = low_rank_curve(A, kmax=10)
    print(f"    A: {A.shape[0]}×{A.shape[1]}，真实秩 5 + 噪声")
    print("      k   相对误差     √(Σσ²ᵢ₊₁)/‖A‖   累计能量")
    for row in curve:
        print(
            f"    {row['k']:>3}   {row['err']:.6f}     {row['theory']:.6f}"
            f"      {row['energy'] * 100:5.1f}%"
        )
    print("      → 实测误差与尾部奇异值能量逐位吻合，这就是 Eckart-Young 定理。")
    errs = random_subspace_rank_k(A, 3, trials=5)
    svd_err = float(np.linalg.norm(A - truncate_svd(A, 3)))
    print(
        f"    rank-3 对比：截断 SVD {svd_err:.4f}"
        f"  vs 5 个随机子空间投影 {min(errs):.4f} ~ {max(errs):.4f}"
    )
    print("      → 同样秩、同样「子空间内最优」，差距全在子空间选得对不对。")

    # ---- E
    print("\n[E] 条件数：显式算 XᵀX 会把条件数平方")
    print("      ε       κ(X)       κ(XᵀX)    正规方程误差  lstsq 误差")
    for row in condition_experiment():
        print(
            f"    {row['eps']:.0e}   {row['kappa']:9.2e}  {row['kappa_sq']:9.2e}"
            f"    {row['err_normal']:.2e}      {row['err_lstsq']:.2e}"
        )
    print(
        "      → float64（16 位）下两者几乎相同：κ(XᵀX) 到 1e8 也只是吃掉 8 位，还剩 8 位。"
    )
    print(
        "        教科书说「绝不要用正规方程」，在双精度 + κ<1e8 时被夸大了；"
        "κ 到 1e8 后两者都已经算错，换解法救不了。"
    )
    f32 = float32_experiment(eps=1e-4)
    print(f"    ε=1e-4，κ(X)={f32['kappa']:.1e}，κ(XᵀX)={f32['kappa_sq']:.1e}：")
    print(f"      float64：正规方程 {f32['err_ne64']:.2e}，lstsq {f32['err_ls64']:.2e}")
    print(
        f"      float32：正规方程 {f32['err_ne32']:.2%}，lstsq {f32['err_ls32']:.2%}"
        f"  ← 只有 7 位有效数字，装不下被平方后的 κ"
    )
    print("      → 「别用正规方程」的真实边界是浮点精度：半精度/float32 下它必然崩。")
    print("    Hilbert 矩阵（经典病态例，κ 随 n 指数增长）：")
    for row in hilbert_experiment():
        print(f"      n={row['n']:>2}   κ = {row['kappa']:.3e}")

    # ---- F
    print("\n[F] 低秩结构在谱上的样子：LoRA 的 ΔW = B·A")
    lora = lora_spectrum(d=64, r=4)
    print(f"    64×64，r=4：数值秩 = {lora['rank']}，前 6 个奇异值")
    print(f"      {fmt(lora['top'], 6)}")
    dense = dense_spectrum(d=64)
    print(f"    同尺寸稠密矩阵：数值秩 = {dense['rank']}，前 6 个奇异值")
    print(f"      {fmt(dense['top'], 6)}")
    print("    → 「低秩」不是「数值小」，而是「谱上只有少数非零值」。")

    # ---- 结论
    print("\n" + "=" * 76)
    print("结论")
    print("=" * 76)
    print("1. 特征分解回答「哪些方向只被拉伸不被转向」，要求矩阵可对角化；")
    print(
        "   SVD 回答「最省秩的坐标系是什么」，对任意矩阵都成立 —— 所以工程上默认用 SVD。"
    )
    print("2. 幂迭代每步只要一次矩阵乘法，真正的代价是迭代次数：")
    print("   谱间隔 1e-3 时需要上万步；判断收敛要看向量残差，不是 Rayleigh 商。")
    print("3. 低秩近似的误差有闭式解（尾部奇异值能量），k 的最优值可以算，不用试。")
    print("4. κ 每翻 10 倍就少一位有效数字；显式 XᵀX 让这件事提前一倍发生。")
    print("5. 深度学习里的「低秩」（LoRA / embedding 压缩 / 剪枝）判据都是奇异值谱，")
    print("   不是参数量多少。")


if __name__ == "__main__":
    main()
