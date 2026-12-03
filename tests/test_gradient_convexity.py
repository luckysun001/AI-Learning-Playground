"""数学基础（梯度与凸性 + 优化动力学）的等式级测试。

重点校验**闭式解、收敛阶、极值性质**，而不是「函数不报错」。
"""

from __future__ import annotations

import gradient_convexity_demo as gc
import numpy as np
import optimization_dynamics_demo as od
import pytest


# ------------------------------------------------- A. 数值微分的阶与最优步长
@pytest.mark.parametrize("h", [1e-3, 1e-4, 1e-5])
def test_central_diff_is_more_accurate_than_forward(h):
    """同一 h 下，中心差的误差应比前向差小至少 3 个量级。"""
    exact = float(np.exp(0.5))
    ef = abs(float(gc.forward_diff(np.exp, [0.5], h)[0]) - exact)
    ec = abs(float(gc.central_diff(np.exp, [0.5], h)[0]) - exact)
    assert ec < ef / 1e3


def test_forward_diff_truncation_is_first_order():
    """h 缩小 10 倍，前向差误差也缩小约 10 倍（O(h)）。"""
    e1 = abs(float(gc.forward_diff(np.exp, [0.5], 1e-3)[0]) - np.exp(0.5))
    e2 = abs(float(gc.forward_diff(np.exp, [0.5], 1e-4)[0]) - np.exp(0.5))
    assert e1 / e2 == pytest.approx(10.0, rel=0.02)


def test_central_diff_truncation_is_second_order():
    """h 缩小 10 倍，中心差误差缩小约 100 倍（O(h²)）。"""
    e1 = abs(float(gc.central_diff(np.exp, [0.5], 1e-3)[0]) - np.exp(0.5))
    e2 = abs(float(gc.central_diff(np.exp, [0.5], 1e-4)[0]) - np.exp(0.5))
    assert e1 / e2 == pytest.approx(100.0, rel=0.02)


def test_error_curve_is_u_shaped():
    """步长过小会因舍入误差反弹：U 形曲线两端都必须变差。"""
    rows = gc.diff_step_sweep()
    errs = [r["ctr"] for r in rows]
    best = int(np.argmin(errs))
    assert 0 < best < len(errs) - 1  # 最小值不在端点
    assert errs[-1] > errs[best] * 1e6  # 末端（h=1e-17）彻底崩坏


def test_optimal_step_matches_theory_order():
    """实测最优 h 应与理论 h* 同量级（10 倍以内）。"""
    rows = gc.diff_step_sweep()
    th = gc.optimal_step_theory()
    best_f = min(rows, key=lambda r: r["fwd"])["h"]
    best_c = min(rows, key=lambda r: r["ctr"])["h"]
    assert 0.1 * th["h_fwd"] < best_f < 10 * th["h_fwd"]
    assert 0.1 * th["h_ctr"] < best_c < 10 * th["h_ctr"]


def test_central_diff_optimal_error_is_smaller():
    th = gc.optimal_step_theory()
    assert th["err_ctr"] < th["err_fwd"] / 1e2


# ------------------------------------------------------- B. 方向导数与最速下降
def test_directional_derivative_equals_gradient_dot():
    dc = gc.direction_checks()
    assert dc["fd"] == pytest.approx(dc["theory"], rel=1e-5)


def test_steepest_direction_achieves_minus_gradient_norm():
    dc = gc.direction_checks()
    assert dc["fd"] == pytest.approx(-dc["norm"], rel=1e-5)
    assert np.linalg.norm(dc["dir"]) == pytest.approx(1.0)


def test_random_direction_projection_stats():
    """单位球上 d·∇f 应为零均值，标准差 = ‖∇f‖/√n。"""
    rd = gc.random_direction_stats(n=20000)
    assert abs(rd["mean"]) < 0.02 * rd["theory_std"]
    assert rd["std"] == pytest.approx(rd["theory_std"], rel=0.02)
    assert rd["max"] == pytest.approx(rd["theory_std"] * np.sqrt(2), rel=0.03)
    assert rd["min"] == pytest.approx(-rd["theory_std"] * np.sqrt(2), rel=0.03)


# ------------------------------------------------------ C. Jacobian 与 Hessian
def test_numerical_jacobian_matches_analytic():
    hc = gc.hessian_checks()
    assert hc["J_err"] < 1e-8


def test_numerical_hessian_matches_analytic():
    hc = gc.hessian_checks()
    assert hc["H_err"] < 1e-9


def test_hessian_is_symmetric():
    hc = gc.hessian_checks()
    assert hc["asym"] == pytest.approx(0.0, abs=1e-15)


def test_hessian_eigenvalues_are_principal_curvatures():
    """沿特征向量方向的二阶差分应等于对应特征值。"""
    hc = gc.hessian_checks()
    assert hc["curv_err"] < 1e-5


def test_condition_number_is_curvature_ratio():
    hc = gc.hessian_checks()
    assert hc["kappa"] == pytest.approx(hc["eigvals"][-1] / hc["eigvals"][0])


# ---------------------------------------------------------- D. 凸性的三个判据
@pytest.mark.parametrize("name", ["x^2", "x^4", "log(1+e^x)"])
def test_convex_functions_pass_all_criteria(name):
    cv = gc.convexity_violations(name)
    assert cv["jensen_far"] == 0.0
    assert cv["jensen_near"] == 0.0
    assert cv["first_far"] == 0.0
    assert cv["first_near"] == 0.0
    assert cv["min_eig"] >= -1e-12


@pytest.mark.parametrize("name", ["x^3", "x^2-y^2"])
def test_nonconvex_functions_flag_all_criteria(name):
    cv = gc.convexity_violations(name)
    assert cv["jensen_far"] > 0.4
    assert cv["first_far"] > 0.4
    assert cv["min_eig"] < -1.0


def test_x2y2_is_indefinite_but_weakly_detected_by_sampling():
    """Hessian 处处不定，但随机线段只能抓到一小部分 —— 采样检验的功效有限。"""
    cv = gc.convexity_violations("x^2*y^2")
    assert cv["min_eig"] < -1.0  # 谱判据一步抓到
    assert 0.0 < cv["jensen_far"] < 0.5  # 采样判据只抓到一部分
    assert cv["jensen_near"] > cv["jensen_far"]  # 局部扰动更容易抓到


def test_degenerate_case_second_order_is_insufficient():
    """x^3 在 0 处 f'=f''=0，但两侧函数值异号 → 拐点，不是极值。"""
    dg = gc.degenerate_second_order()
    assert dg["grad_at_0"] == 0.0
    assert dg["hess_at_0"] == 0.0
    assert dg["f_plus"] > 0.0 > dg["f_minus"]


def test_logistic_curvature_at_zero_is_quarter():
    """σ'(0)=0.25 是 sigmoid 的最大斜率，也是梯度消失的根源。"""
    dg = gc.degenerate_second_order()
    assert dg["sigmoid_curv_zero"] == pytest.approx(0.25, abs=1e-12)


# ------------------------------------------------------------- E. 高维鞍点
def test_saddle_fraction_decays_with_dimension():
    rows = gc.saddle_fraction(dims=(2, 4, 8), trials=600)
    p = [r["p_posdef"] for r in rows]
    assert p[0] > 0.1
    assert p[0] > p[1] >= p[2]
    assert p[2] == 0.0


def test_negative_eigenvalue_fraction_is_half():
    rows = gc.saddle_fraction(dims=(8, 32), trials=400)
    for r in rows:
        assert 0.45 < r["neg_frac"] < 0.55


def test_min_eigenvalue_grows_more_negative_with_dimension():
    rows = gc.saddle_fraction(dims=(4, 16, 64), trials=300)
    mins = [r["min_eig"] for r in rows]
    assert mins[0] > mins[1] > mins[2]
    assert mins[2] < -5.0


# -------------------------------------------------- F. 梯度消失与 ReLU 初始化
def test_sigmoid_gradient_vanishes_exponentially():
    norms = gc.mlp_grad_norms(depth=15, width=32, act="sigmoid")
    assert norms[0] < norms[-1] / 1e4
    assert norms[0] > 0.0  # 不是下溢成 0


def test_relu_with_he_init_preserves_scale():
    norms = gc.mlp_grad_norms(depth=15, width=32, act="relu")
    ratio = norms[-1] / norms[0]
    assert 0.05 < ratio < 20.0  # 数量级保持，没有指数衰减


def test_sigmoid_share_of_relu_gradient_at_first_layer():
    """第一层梯度：sigmoid 版本应比 ReLU 版本小若干量级。"""
    sig = gc.mlp_grad_norms(depth=15, width=32, act="sigmoid")
    rel = gc.mlp_grad_norms(depth=15, width=32, act="relu")
    assert sig[0] < rel[0] / 1e3


# ======================================================= 优化动力学
@pytest.fixture(scope="module")
def quad100():
    return od.quadratic(100.0)


# --------------------------------------------------------------- A. 收敛率
@pytest.mark.parametrize("kappa", [10, 100])
def test_gd_rate_matches_one_minus_inv_kappa(kappa):
    q = od.quadratic(kappa)
    errs = od.gd_trajectory(q["A"], q["b"], q["x_star"], 1.0 / q["L"], 3000)
    rate = od.fit_rate(errs)
    assert rate == pytest.approx(1.0 - 1.0 / kappa, rel=0.01)


@pytest.mark.parametrize("kappa", [10, 100])
def test_gd_optimal_rate_matches_kappa_minus_one(kappa):
    q = od.quadratic(kappa)
    lr = 2.0 / (q["L"] + q["mu"])
    errs = od.gd_trajectory(q["A"], q["b"], q["x_star"], lr, 3000)
    rate = od.fit_rate(errs)
    assert rate == pytest.approx((kappa - 1) / (kappa + 1), rel=0.01)


def test_optimal_step_beats_one_over_l():
    q = od.quadratic(100.0)
    r1 = od.fit_rate(od.gd_trajectory(q["A"], q["b"], q["x_star"], 1.0 / q["L"], 3000))
    r2 = od.fit_rate(
        od.gd_trajectory(q["A"], q["b"], q["x_star"], 2.0 / (q["L"] + q["mu"]), 3000)
    )
    assert r2 < r1


# ---------------------------------------------------------- B. 临界步长 2/L
def test_below_critical_step_converges():
    for row in od.critical_lr_sweep():
        if row["c"] < 2.0:
            assert abs(row["traj"][-1]) < 1.0


def test_at_critical_step_oscillates_without_decay():
    row = next(r for r in od.critical_lr_sweep() if r["c"] == 2.0)
    assert np.allclose(np.abs(row["traj"]), 1.0)


def test_above_critical_step_diverges():
    row = next(r for r in od.critical_lr_sweep() if r["c"] == 2.01)
    assert np.all(np.diff(np.abs(row["traj"])) > 0)  # 绝对值单调增大
    assert abs(row["traj"][-1]) > 1.0


def test_divergence_alternates_sign():
    row = next(r for r in od.critical_lr_sweep() if r["c"] == 2.5)
    signs = np.sign(row["traj"])
    assert np.all(signs[1:] * signs[:-1] < 0)  # 每步翻符号


# ------------------------------------------------------- C. 条件数决定步数
def test_steps_scale_linearly_with_condition_number():
    steps = {}
    for kappa in (10, 100):
        q = od.quadratic(kappa)
        lr = 2.0 / (q["L"] + q["mu"])
        errs = od.gd_trajectory(q["A"], q["b"], q["x_star"], lr, 20000)
        steps[kappa] = od.steps_to_tolerance(errs)
    assert steps[100] / steps[10] == pytest.approx(10.0, rel=0.2)


def test_theoretical_step_count_is_close_to_measured():
    q = od.quadratic(100.0)
    lr = 2.0 / (q["L"] + q["mu"])
    errs = od.gd_trajectory(q["A"], q["b"], q["x_star"], lr, 20000)
    measured = od.steps_to_tolerance(errs)
    theory = np.log(1e-6) / np.log((100 - 1) / (100 + 1))
    assert measured == pytest.approx(theory, rel=0.1)


# --------------------------------------------------------------- D. 动量
def test_momentum_rate_matches_sqrt_kappa(quad100):
    q = quad100
    sq = np.sqrt(100.0)
    beta = ((sq - 1) / (sq + 1)) ** 2
    lr = 4.0 / (np.sqrt(q["L"]) + np.sqrt(q["mu"])) ** 2
    errs = od.heavy_ball_trajectory(q["A"], q["b"], q["x_star"], lr, beta, 3000)
    rate = od.fit_rate(errs, lo=1e-10)
    assert rate == pytest.approx((sq - 1) / (sq + 1), rel=0.05)


def test_momentum_needs_far_fewer_steps(quad100):
    q = quad100
    sq = np.sqrt(100.0)
    beta = ((sq - 1) / (sq + 1)) ** 2
    lr = 4.0 / (np.sqrt(q["L"]) + np.sqrt(q["mu"])) ** 2
    errs_m = od.heavy_ball_trajectory(q["A"], q["b"], q["x_star"], lr, beta, 3000)
    errs_g = od.gd_trajectory(
        q["A"], q["b"], q["x_star"], 2.0 / (q["L"] + q["mu"]), 3000
    )
    assert od.steps_to_tolerance(errs_m) * 5 < od.steps_to_tolerance(errs_g)


# --------------------------------------------------------------- E. Newton
def test_newton_solves_quadratic_in_one_step(quad100):
    q = quad100
    res = od.newton_quadratic_steps(q["A"], q["b"], q["x_star"])
    assert res["errs"][1] < 1e-12
    assert res["errs"][0] > 1.0


def test_newton_scalar_error_digits_double_each_step():
    """二次收敛：log10 误差的相邻差每次约翻倍（只看还没碰到机器精度的段）。"""
    res = od.newton_scalar(steps=5)
    logs = np.log10(np.maximum(res["errs"], 1e-17))
    diffs = np.diff(logs)
    ratios = diffs[1:] / diffs[:-1]
    valid = logs[2:] > -13  # 末尾已到 1e-16，位数不再翻倍
    assert valid.sum() >= 2
    assert np.all(ratios[valid] > 1.7)
    assert logs[-1] < -10


def test_newton_explodes_near_singular_hessian():
    """λ=0 且 H≈0.08 时，Newton 步把函数值推向 +198。"""
    row = od.damped_newton_table(x0=0.6)[0]
    assert row["lam"] == 0.0
    assert row["step"] > 4.0
    assert row["f1"] > 100.0


def test_damping_fixes_direction_but_not_step():
    """λ=0.1 时方向已下降，但整步仍让函数值上升 —— 必须靠线搜索。"""
    row = next(r for r in od.damped_newton_table(x0=0.6) if r["lam"] == 0.1)
    assert row["curv"] > 0.0
    assert row["step"] > 0.0  # 与 -g 同向
    assert row["f1"] > row["f0"]


def test_line_search_guarantees_decrease():
    g0 = od.g_double_well(0.6)
    h0 = od.h_double_well(0.6)
    for lam in (0.1, 1.0, 10.0):
        step = -g0 / (h0 + lam)
        bt = od.backtrack_line_search(0.6, step)
        assert bt["f1"] < od.f_double_well(0.6)


def test_large_damping_takes_full_newton_step():
    """λ=1 时整步已满足 Armijo，不需要回溯。"""
    g0 = od.g_double_well(0.6)
    h0 = od.h_double_well(0.6)
    bt = od.backtrack_line_search(0.6, -g0 / (h0 + 1.0))
    assert bt["t"] == pytest.approx(1.0)


# ----------------------------------------------------------- F. SGD 稳态噪声
@pytest.fixture(scope="module")
def sgd_rows():
    return od.sgd_steady_state()


def test_sgd_variance_decreases_with_curvature(sgd_rows):
    vars_ = [r["var"] for r in sgd_rows]
    assert np.all(np.diff(vars_) < 0)


def test_sgd_variance_grows_two_orders_over_hundredfold_lambda(sgd_rows):
    ratio = sgd_rows[0]["var"] / sgd_rows[-1]["var"]
    assert 50.0 < ratio < 200.0  # 理论 ≈ 95


def test_sgd_variance_matches_theory(sgd_rows):
    for r in sgd_rows:
        assert r["ratio_to_theory"] == pytest.approx(1.0, abs=0.15)


def test_sgd_variance_is_inverse_lambda_after_removing_eta_term(sgd_rows):
    """把分母的 ηλ² 校正掉后，Var·λ 应基本恒定。"""
    products = [r["var"] * r["lam"] for r in sgd_rows]
    assert max(products) / min(products) < 1.5
