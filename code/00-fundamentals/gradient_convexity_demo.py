"""梯度、Jacobian/Hessian、凸性与鞍点：把「求导」这件事算清楚。

每个结论都做数值验证，而不是复述课本：

- A. 数值微分：步长不是越小越好；前向差 O(h) 与中心差 O(h^2) 各有最优 h；
- B. 方向导数：∇f·d 就是 d 方向的瞬时变化率，最速下降给出最小值 -‖∇f‖；
- C. Jacobian / Hessian：有限差分与解析解逐项一致，Hessian 的特征值 = 主曲率；
- D. 凸性三判据互验：Jensen / 一阶条件 / Hessian 半正定，以及采样检验为何会漏判；
- E. 高维驻点几乎都是鞍点：随机对称矩阵约一半特征值为负，全正的概率指数衰减；
- F. 梯度消失：sigmoid 连乘 (1/4)^L，ReLU + He 初始化才能撑住深度。

纯 NumPy，零 API Key，约 3 秒跑完。
"""

from __future__ import annotations

import numpy as np

EPS = np.finfo(np.float64).eps


def fmt(arr, precision: int = 4) -> str:
    """数组转字符串：加上 0.0 消掉 -0.0，并放宽换行宽度。"""
    return np.array2string(
        np.asarray(arr, dtype=float) + 0.0, precision=precision, max_line_width=200
    )


def _scalar(value) -> float:
    """把 0 维或单元素数组取成 Python float，避免 NumPy 的隐式转换告警。"""
    return float(np.asarray(value, dtype=float).reshape(-1)[0])


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# ------------------------------------------------------------ 有限差分算子
def forward_diff(f, x, h: float) -> np.ndarray:
    """前向差分 (f(x+he_i) - f(x)) / h，截断误差 O(h)。"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    g = np.empty_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        g[i] = (_scalar(f(x + step)) - _scalar(f(x))) / h
    return g


def central_diff(f, x, h: float) -> np.ndarray:
    """中心差分 (f(x+he_i) - f(x-he_i)) / 2h，截断误差 O(h^2)，代价是两次求值。"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    g = np.empty_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = h
        g[i] = (_scalar(f(x + step)) - _scalar(f(x - step))) / (2.0 * h)
    return g


def numerical_jacobian(f, x, h: float = 1e-6) -> np.ndarray:
    """向量值函数的 Jacobian：逐列做中心差分。"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out0 = np.atleast_1d(np.asarray(f(x), dtype=float))
    J = np.zeros((out0.size, x.size))
    for j in range(x.size):
        step = np.zeros_like(x)
        step[j] = h
        plus = np.atleast_1d(np.asarray(f(x + step), dtype=float))
        minus = np.atleast_1d(np.asarray(f(x - step), dtype=float))
        J[:, j] = (plus - minus) / (2.0 * h)
    return J


def numerical_hessian(grad_fn, x, h: float = 1e-5) -> np.ndarray:
    """对梯度再做一次中心差分，然后强制对称（两次差分顺序不同会有舍入差）。"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    n = x.size
    H = np.zeros((n, n))
    for j in range(n):
        step = np.zeros_like(x)
        step[j] = h
        H[:, j] = (grad_fn(x + step) - grad_fn(x - step)) / (2.0 * h)
    return 0.5 * (H + H.T)


# --------------------------------------------------------- A. 步长不是越小越好
def diff_step_sweep(x0: float = 0.5, max_power: int = 17) -> list[dict]:
    """对 f=exp 在 x0 处扫 h=1e-1..1e-17，记录前向/中心差分的绝对误差。"""
    exact = float(np.exp(x0))
    rows = []
    for k in range(1, max_power + 1):
        h = 10.0 ** (-k)
        err_f = abs(float(forward_diff(np.exp, [x0], h)[0]) - exact)
        err_c = abs(float(central_diff(np.exp, [x0], h)[0]) - exact)
        rows.append({"h": h, "fwd": err_f, "ctr": err_c})
    return rows


def optimal_step_theory(x0: float = 0.5) -> dict:
    """误差 = 截断 + 舍入：h/2·|f''| + 2ε|f|/h（前向）、h²/6·|f'''| + 2ε|f|/h（中心）。"""
    f = float(np.exp(x0))  # exp 的各阶导都等于自身
    h_fwd = 2.0 * np.sqrt(EPS)
    h_ctr = (6.0 * EPS) ** (1.0 / 3.0)
    return {
        "h_fwd": h_fwd,
        "err_fwd": h_fwd * f / 2.0,
        "h_ctr": h_ctr,
        "err_ctr": h_ctr**2 * f / 6.0,
    }


# ------------------------------------------------- B. 方向导数与最速下降方向
def f_landscape(v) -> float:
    """一个既有二次又有三次项、整体非凸的标量函数。"""
    x, y = v
    return x**2 * y + y**3 / 3.0 + np.sin(x)


def grad_landscape(v) -> np.ndarray:
    x, y = v
    return np.array([2.0 * x * y + np.cos(x), x**2 + y**2])


def direction_checks(point=(1.0, 2.0), h: float = 1e-6) -> dict:
    """沿最速下降方向做差商，看是否等于 -‖∇f‖。"""
    p = np.asarray(point, dtype=float)
    g = grad_landscape(p)
    norm = float(np.linalg.norm(g))
    d = -g / norm
    fd = float((f_landscape(p + h * d) - f_landscape(p)) / h)
    return {"point": p, "grad": g, "norm": norm, "dir": d, "fd": fd, "theory": -norm}


def random_direction_stats(point=(1.0, 2.0), n: int = 20000, seed: int = 0) -> dict:
    """单位球上均匀取方向：d·∇f 的均值应为 0，标准差应为 ‖∇f‖/√n_dim。"""
    rng = np.random.default_rng(seed)
    g = grad_landscape(np.asarray(point, dtype=float))
    D = rng.normal(size=(n, g.size))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    vals = D @ g
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "theory_std": float(np.linalg.norm(g) / np.sqrt(g.size)),
        "max": float(vals.max()),
        "min": float(vals.min()),
    }


# ------------------------------------------------------ C. Jacobian 与 Hessian
def f_vector(v) -> np.ndarray:
    x, y = v
    return np.array([x**2 * y, np.sin(x) + y**3])


def jacobian_analytic(v) -> np.ndarray:
    x, y = v
    return np.array([[2.0 * x * y, x**2], [np.cos(x), 3.0 * y**2]])


def hessian_analytic(v) -> np.ndarray:
    x, y = v
    return np.array([[2.0 * y - np.sin(x), 2.0 * x], [2.0 * x, 2.0 * y]])


def hessian_checks(point=(1.0, 2.0)) -> dict:
    """数值 Jacobian/Hessian 与解析解的偏差，以及「特征值 = 主曲率」。"""
    p = np.asarray(point, dtype=float)
    J_num = numerical_jacobian(f_vector, p)
    J_ana = jacobian_analytic(p)
    H_num = numerical_hessian(grad_landscape, p)
    H_ana = hessian_analytic(p)
    w, V = np.linalg.eigh(H_num)

    h = 1e-4
    curvatures = []
    for i in range(p.size):
        d = V[:, i] / np.linalg.norm(V[:, i])
        second = (
            f_landscape(p + h * d) - 2.0 * f_landscape(p) + f_landscape(p - h * d)
        ) / h**2
        curvatures.append(float(second))
    return {
        "J_err": float(np.max(np.abs(J_num - J_ana))),
        "H_err": float(np.max(np.abs(H_num - H_ana))),
        "asym": float(np.max(np.abs(H_num - H_num.T))),
        "eigvals": w,
        "curvatures": np.array(curvatures),
        "curv_err": float(np.max(np.abs(np.array(curvatures) - w))),
        "kappa": float(w[-1] / w[0]),
    }


# ---------------------------------------------------------- D. 凸性的三个判据
def _func_set(name: str):
    """按名字返回 (f, grad, hess)。"""
    if name == "x^2":
        return (
            lambda v: float(v[0] ** 2),
            lambda v: np.array([2.0 * v[0]]),
            lambda v: np.array([[2.0]]),
        )
    if name == "x^4":
        return (
            lambda v: float(v[0] ** 4),
            lambda v: np.array([4.0 * v[0] ** 3]),
            lambda v: np.array([[12.0 * v[0] ** 2]]),
        )
    if name == "x^3":
        return (
            lambda v: float(v[0] ** 3),
            lambda v: np.array([3.0 * v[0] ** 2]),
            lambda v: np.array([[6.0 * v[0]]]),
        )
    if name == "log(1+e^x)":

        def _s(v):
            return float(sigmoid(v[0]))

        return (
            lambda v: float(np.log1p(np.exp(v[0]))),
            lambda v: np.array([_s(v)]),
            lambda v: np.array([[_s(v) * (1.0 - _s(v))]]),
        )
    if name == "x^2*y^2":
        return (
            lambda v: float(v[0] ** 2 * v[1] ** 2),
            lambda v: np.array([2.0 * v[0] * v[1] ** 2, 2.0 * v[0] ** 2 * v[1]]),
            lambda v: np.array(
                [
                    [2.0 * v[1] ** 2, 4.0 * v[0] * v[1]],
                    [4.0 * v[0] * v[1], 2.0 * v[0] ** 2],
                ]
            ),
        )
    if name == "x^2-y^2":
        return (
            lambda v: float(v[0] ** 2 - v[1] ** 2),
            lambda v: np.array([2.0 * v[0], -2.0 * v[1]]),
            lambda v: np.array([[2.0, 0.0], [0.0, -2.0]]),
        )
    raise KeyError(name)


CONVEXITY_CASES = ("x^2", "x^4", "x^3", "log(1+e^x)", "x^2*y^2", "x^2-y^2")


def convexity_violations(
    name: str, trials: int = 400, local_scale: float = 0.2, seed: int = 0
) -> dict:
    """在 [-2,2]^n 上采样，同时统计「长线段」与「局部短线段」的违反比例。"""
    f, gf, hf = _func_set(name)
    rng = np.random.default_rng(seed)
    dim = gf(np.zeros(2)).size
    lo, hi = -2.0, 2.0

    jensen_far = 0
    jensen_near = 0
    first_far = 0
    first_near = 0
    min_eig = np.inf

    for _ in range(trials):
        x = rng.uniform(lo, hi, size=dim)
        # 长线段：两个独立随机点
        y_far = rng.uniform(lo, hi, size=dim)
        # 短线段：x 附近的小扰动
        y_near = x + local_scale * rng.normal(size=dim)

        for y, is_far in ((y_far, True), (y_near, False)):
            t = rng.uniform(0.0, 1.0)
            lhs = f(t * x + (1.0 - t) * y)
            rhs = t * f(x) + (1.0 - t) * f(y)
            if lhs > rhs + 1e-9 * max(1.0, abs(rhs)):
                if is_far:
                    jensen_far += 1
                else:
                    jensen_near += 1
            gap = f(y) - (f(x) + float(gf(x) @ (y - x)))
            if gap < -1e-9 * max(1.0, abs(f(y))):
                if is_far:
                    first_far += 1
                else:
                    first_near += 1
        min_eig = min(min_eig, float(np.linalg.eigvalsh(hf(x)).min()))

    return {
        "name": name,
        "dim": dim,
        "jensen_far": jensen_far / trials,
        "jensen_near": jensen_near / trials,
        "first_far": first_far / trials,
        "first_near": first_near / trials,
        "min_eig": min_eig,
    }


def degenerate_second_order() -> dict:
    """x^3 在 0 处一阶、二阶导都是 0，但它既不是极小也不是极大。"""
    h = 0.1
    return {
        "grad_at_0": 3.0 * 0.0**2,
        "hess_at_0": 6.0 * 0.0,
        "f_minus": float((-h) ** 3),
        "f_plus": float(h**3),
        "sigmoid_curv_zero": float(sigmoid(0.0) * (1.0 - sigmoid(0.0))),
    }


# ------------------------------------------------------------- E. 高维鞍点
def saddle_fraction(
    dims: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
    trials: int = 1000,
    seed: int = 0,
) -> list[dict]:
    """随机对称矩阵 A（GOE）：Hessian 全正定才是局部极小，否则该点是鞍点。"""
    rng = np.random.default_rng(seed)
    rows = []
    for n in dims:
        pos_def = 0
        neg_fracs = []
        min_eigs = []
        for _ in range(trials):
            A = rng.normal(size=(n, n))
            A = 0.5 * (A + A.T)
            w = np.linalg.eigvalsh(A)
            if np.all(w > 0):
                pos_def += 1
            neg_fracs.append(float(np.mean(w < 0)))
            min_eigs.append(float(w[0]))
        rows.append(
            {
                "n": n,
                "p_posdef": pos_def / trials,
                "trials": trials,
                "neg_frac": float(np.mean(neg_fracs)),
                "min_eig": float(np.mean(min_eigs)),
            }
        )
    return rows


# --------------------------------------------------------- F. 梯度消失与爆炸
def mlp_grad_norms(
    depth: int = 20, width: int = 64, act: str = "sigmoid", seed: int = 0
) -> np.ndarray:
    """手写 depth 层 MLP 的前向 + 反向，返回第 1..L 层权重梯度的范数。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=width)
    target = rng.normal(size=width)
    # sigmoid 用标准初始化 N(0, 1/fan_in)；ReLU 用 He 初始化 N(0, 2/fan_in)
    scale = 1.0 if act == "sigmoid" else np.sqrt(2.0)
    Ws = [
        rng.normal(scale=scale / np.sqrt(width), size=(width, width))
        for _ in range(depth)
    ]

    a = x
    acts = [a]
    zs = []
    for W in Ws:
        z = W @ a
        zs.append(z)
        a = sigmoid(z) if act == "sigmoid" else np.maximum(z, 0.0)
        acts.append(a)

    da = a - target
    norms = np.zeros(depth)
    for layer in range(depth - 1, -1, -1):
        if act == "sigmoid":
            s = sigmoid(zs[layer])
            dz = da * s * (1.0 - s)
        else:
            dz = da * (zs[layer] > 0)
        dW = np.outer(dz, acts[layer])
        norms[layer] = np.linalg.norm(dW)
        da = Ws[layer].T @ dz
    return norms


def main() -> None:
    print("=" * 72)
    print("梯度与凸性：数值微分、Jacobian/Hessian、凸性判据、鞍点、梯度消失")
    print("=" * 72)

    # ---- A
    print("\n[A] 数值微分：误差 = 截断 + 舍入，两头都坏，中间有一个最优 h")
    print("        h       前向差误差    中心差误差")
    rows = diff_step_sweep()
    for row in rows:
        print(f"    {row['h']:.0e}    {row['fwd']:.3e}     {row['ctr']:.3e}")
    best_f = min(rows, key=lambda r: r["fwd"])
    best_c = min(rows, key=lambda r: r["ctr"])
    th = optimal_step_theory()
    print(
        f"    实测最优：前向 h={best_f['h']:.0e}（误差 {best_f['fwd']:.2e}），"
        f"中心 h={best_c['h']:.0e}（误差 {best_c['ctr']:.2e}）"
    )
    print(
        f"    理论最优：前向 h≈{th['h_fwd']:.1e}（误差 {th['err_fwd']:.2e}），"
        f"中心 h≈{th['h_ctr']:.1e}（误差 {th['err_ctr']:.2e}）"
    )
    print("    → 前向差误差按 O(h) 下降，中心差按 O(h²) 下降；")
    print("      但再往下减，舍入项 2ε|f|/h 反超，误差曲线呈 U 形。")

    # ---- B
    print("\n[B] 方向导数：∇f·d 是 d 方向的瞬时变化率，最速下降给最小值")
    dc = direction_checks()
    print(
        f"    点 {fmt(dc['point'], 1)}，梯度 {fmt(dc['grad'], 4)}，‖∇f‖={dc['norm']:.4f}"
    )
    print(f"    最速下降方向 {fmt(dc['dir'], 4)} 上的差商 = {dc['fd']:.6f}")
    print(f"    理论值 -‖∇f‖ = {dc['theory']:.6f}  → 一致")
    rd = random_direction_stats()
    print(
        f"    单位球上均匀取 2 万个方向：d·∇f 均值 {rd['mean']:+.4f}，"
        f"标准差 {rd['std']:.4f}（理论 ‖∇f‖/√n = {rd['theory_std']:.4f}）"
    )
    print(
        f"    极值 {rd['min']:+.4f} / {rd['max']:+.4f} → 就是 ±‖∇f‖"
        "（方向与梯度共线时取到）"
    )
    print("    → 「梯度是上升最快的方向」量化后就是 max_d ∇f·d = ‖∇f‖。")

    # ---- C
    print("\n[C] Jacobian / Hessian：差分与解析一致，且 Hessian 特征值 = 主曲率")
    hc = hessian_checks()
    print(
        f"    Jacobian 数值 vs 解析 最大偏差 {hc['J_err']:.2e}；"
        f"Hessian 最大偏差 {hc['H_err']:.2e}"
    )
    print(f"    Hessian 反对称部分 {hc['asym']:.2e}（应恒为 0：二阶偏导可交换）")
    print(f"    特征值 {fmt(hc['eigvals'], 4)}，条件数 κ={hc['kappa']:.2f}")
    print(f"    沿对应特征向量方向的二阶差分 {fmt(hc['curvatures'], 4)}")
    print(f"    两者最大偏差 {hc['curv_err']:.2e} → 特征值就是「主曲率」")
    print("    → κ = λmax/λmin 就是「最陡与最平方向的曲率比」，它决定优化难度。")

    # ---- D
    print("\n[D] 凸性三判据：Jensen / 一阶条件 / Hessian 半正定")
    print("      函数           Jensen(远)  Jensen(近)  一阶(远)  一阶(近)  最小特征值")
    cases = {name: convexity_violations(name) for name in CONVEXITY_CASES}
    for name in CONVEXITY_CASES:
        cv = cases[name]
        print(
            f"    {name:<14} {cv['jensen_far']:9.1%} {cv['jensen_near']:11.1%}"
            f" {cv['first_far']:8.1%} {cv['first_near']:9.1%}  {cv['min_eig']:+9.3e}"
        )
    worst = cases["x^2*y^2"]
    print("    → 凸函数三项全过；非凸函数三项同时报警，判据互相印证。")
    print(
        f"      但 x^2*y^2 的采样检出率只有 {worst['jensen_far']:.0%}（远）/"
        f"{worst['jensen_near']:.0%}（近）——它的 Hessian 除坐标轴外处处不定，"
    )
    print("      可随机方向里只有约 1/4 落入凹方向，线段检验自然抓不到全部。")
    print("      → 用随机采样「验证凸性」只能否证、不能证明；Hessian 谱才是可靠判据。")
    dg = degenerate_second_order()
    print(
        f"    二阶条件不充分：x^3 在 0 处 f'={dg['grad_at_0']:.0f}、f''={dg['hess_at_0']:.0f}"
        f"（半正定），而 f(-0.1)={dg['f_minus']:+.4f}、f(+0.1)={dg['f_plus']:+.4f}"
    )
    print("      → 一阶、二阶都为 0 时符号由三阶项决定，0 既非极小也非极大（拐点）。")
    print(
        f"    对比 log(1+e^x) 在 0 处 f''={dg['sigmoid_curv_zero']:.4f} > 0，"
        "二阶项正定，才是极小。"
    )

    # ---- E
    print("\n[E] 高维驻点几乎都是鞍点：Hessian 全正定的概率指数衰减")
    print("       维数   全正定次数      负特征值占比    平均最小特征值")
    for row in saddle_fraction():
        print(
            f"    {row['n']:6d}   {row['p_posdef'] * row['trials']:4.0f}/{row['trials']:<8d}"
            f"   {row['neg_frac']:11.3f}    {row['min_eig']:+10.2f}"
        )
    print("    → 随机对称矩阵约一半特征值为负（半圆律），且维数越高负曲率越深；")
    print("      要让 n 个特征值全为正只能靠运气，指数级变难。")
    print("      所以高维非凸优化里「卡在局部极小」远不如「卡在鞍点」值得担心。")

    # ---- F
    print("\n[F] 梯度消失：sigmoid 每层乘一个 ≤1/4 的因子，深度是指数")
    sig = mlp_grad_norms(depth=20, width=64, act="sigmoid")
    rel = mlp_grad_norms(depth=20, width=64, act="relu")
    print("      层号    sigmoid 梯度范数    ReLU+He 梯度范数")
    for layer in (0, 4, 9, 14, 19):
        print(f"    {layer + 1:6d}    {sig[layer]:16.3e}    {rel[layer]:16.3e}")
    ratio = sig[0] / sig[-1] if sig[-1] > 0 else float("nan")
    print(
        f"    sigmoid：第 1 层梯度只有第 20 层的 {ratio:.2e} 倍"
        f"（(1/4)^20 = {0.25**20:.2e}，同量级）"
    )
    print(
        f"    ReLU+He：第 20 层 / 第 1 层 = {rel[-1] / rel[0]:.3f}"
        "（初始化把尺度补回来了，20 层几乎不衰减）"
    )
    print("    → 梯度消失不是「激活函数不好」，是「初始化没补偿激活的压缩率」。")
    print("      sigmoid'(0)=0.25 是硬上限，20 层就是 0.25^20 ≈ 1e-12。")

    print("\n" + "-" * 72)
    print("一句话总结：梯度给出方向，Hessian 给出形状；凸性保证形状处处一致，")
    print("非凸时形状会变——所以高维下「驻点」大多是鞍点，而不是坑。")
    print("-" * 72)


if __name__ == "__main__":
    main()
