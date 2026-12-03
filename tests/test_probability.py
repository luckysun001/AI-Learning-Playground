"""数学基础（概率与信息论）的等式级测试。

重点校验脚本里用到的**等式与极值性质**（恒等式、闭式最优解、收敛率），
而不只是「函数不报错」。
"""

from __future__ import annotations

import math

import bayes_estimation_demo as be
import information_theory_demo as it
import numpy as np
import pytest


# ------------------------------------------------------- A. 熵 / 交叉熵 / KL
@pytest.mark.parametrize("K", [2, 4, 8, 16, 256, 65536])
def test_uniform_entropy_equals_log_k(K):
    p = np.full(K, 1.0 / K)
    assert it.entropy(p) == pytest.approx(np.log(K), abs=1e-12)


def test_deterministic_distribution_has_zero_entropy():
    assert it.entropy([1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-15)


def test_bernoulli_entropy_peaks_at_half():
    ps, H = it.bernoulli_curve()
    assert H[np.argmax(H)] == pytest.approx(np.log(2), abs=1e-12)
    # 对称：p 与 1-p 的熵相同
    assert H[0] == pytest.approx(H[-1], rel=1e-12)


def test_cross_entropy_identity_holds():
    """H(p,q) = H(p) + KL(p‖q) 是恒等式，残差应只剩浮点误差。"""
    assert it.ce_identity(trials=20) < 1e-12


def test_kl_is_nonnegative_and_zero_only_on_equality():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(5))
        q = rng.dirichlet(np.ones(5))
        assert it.kl_divergence(p, q) >= -1e-12
        assert it.kl_divergence(p, p) == pytest.approx(0.0, abs=1e-12)


def test_kl_is_asymmetric():
    """KL 不是距离：两个方向可以差很多，不能互相替代。"""
    p = np.array([0.9, 0.1])
    q = np.array([0.5, 0.5])
    forward = it.kl_divergence(p, q)
    reverse = it.kl_divergence(q, p)
    assert forward > 0 and reverse > 0
    assert forward != pytest.approx(reverse, rel=1e-3)


def test_cross_entropy_is_infinite_when_q_has_zero_but_p_does_not():
    """这就是「未登录 n-gram 让整句概率归零」在损失层面的表现。"""
    assert it.cross_entropy([0.5, 0.5], [1.0, 0.0]) == float("inf")


# ------------------------------------------------------- B. 有限样本偏差
def test_finite_sample_bias_matches_leading_order():
    """E[KL(经验‖真实)] ≈ (K-1)/(2n)，比值应落在 1 附近。"""
    rows = it.mle_gap(K=8, n_list=(100, 1000, 10000), trials=600, seed=0)
    for row in rows:
        assert 0.9 < row["ratio"] < 1.15


def test_finite_sample_bias_decreases_with_n():
    rows = it.mle_gap(K=8, n_list=(100, 1000, 10000), trials=400, seed=0)
    gaps = [r["mean_kl"] for r in rows]
    assert np.all(np.diff(gaps) < 0)


# ------------------------------------------------------- C. 温度与困惑度
def test_temperature_preserves_argmax():
    """温度只改变熵，不改变排序 —— 所以温度缩放不影响 accuracy。"""
    rows = it.temperature_sweep()
    assert len({r["argmax"] for r in rows}) == 1


def test_temperature_entropy_is_monotone_and_bounded():
    rows = it.temperature_sweep()
    H = [r["H"] for r in rows]  # temps 是升序的
    assert np.all(np.diff(H) > 0)
    assert H[0] == pytest.approx(0.0, abs=1e-6)
    assert H[-1] < np.log(8)
    assert H[-1] == pytest.approx(np.log(8), abs=1e-3)


def test_perplexity_is_exp_of_entropy():
    for row in it.temperature_sweep():
        assert row["ppl"] == pytest.approx(np.exp(row["H"]), rel=1e-12)


# ------------------------------------------------------- D. 标签平滑
def test_label_smoothing_optimum_matches_closed_form():
    """梯度下降得到的 q* 必须与 1-ε+ε/K、ε/K 的解析解一致。"""
    res = it.label_smoothing_optimum(K=10, eps=0.1)
    assert res["max_dev"] < 1e-10
    assert res["p_correct"] == pytest.approx(0.91, abs=1e-12)
    assert np.allclose(res["q_opt"][1:], 0.01, atol=1e-12)


def test_label_smoothing_optimal_loss_is_entropy_of_target():
    """最优损失 = H(q*) ≠ 0，这是「loss 卡在 0.5」的解释。"""
    res = it.label_smoothing_optimum(K=10, eps=0.1)
    assert res["loss_star"] == pytest.approx(it.entropy(res["target"]), rel=1e-12)
    assert res["loss_star"] == pytest.approx(res["loss_formula_check"], rel=1e-12)
    assert res["loss_star"] > 0.4


def test_label_smoothing_confidence_cap_and_logit_gap():
    res = it.label_smoothing_optimum(K=10, eps=0.1)
    eps, K = res["eps"], res["K"]
    cap = 1 - eps + eps / K
    assert res["logit_gap"] == pytest.approx(np.log(cap / (eps / K)), rel=1e-12)


def test_smoothing_tradeoff_bottom_is_at_optimal_scale():
    """沿固定方向放大 logit，平滑损失在解析最优 scale 处触底。"""
    rows = it.smoothing_tradeoff()
    losses = [r["loss"] for r in rows]
    best = rows[int(np.argmin(losses))]
    assert best["p_correct"] == pytest.approx(0.91, abs=2e-3)
    # 未平滑损失则单调下降
    assert np.all(np.diff([r["loss_unsmoothed"] for r in rows]) < 0)


# ------------------------------------------------------- E. KL 的两个方向
@pytest.fixture(scope="module")
def gaussian_fit():
    return it.fit_single_gaussian()


def test_forward_kl_recovers_moment_matching(gaussian_fit):
    """前向 KL 的最优解就是矩匹配：mu=0，sigma²=0.25+4=4.25。"""
    fw = gaussian_fit["forward"]
    assert fw["mu"] == pytest.approx(0.0, abs=0.05)
    assert fw["sigma"] == pytest.approx(np.sqrt(4.25), abs=0.05)


def test_reverse_kl_collapses_onto_one_mode(gaussian_fit):
    """反向 KL 是 mode-seeking：锁在一个峰上，代价恰好是 ln2。"""
    rv = gaussian_fit["reverse"]
    assert abs(rv["mu"]) == pytest.approx(2.0, abs=0.06)
    assert rv["sigma"] == pytest.approx(0.5, abs=0.03)
    assert rv["kl"] == pytest.approx(np.log(2), abs=0.01)


def test_forward_and_reverse_kl_differ_qualitatively(gaussian_fit):
    fw, rv = gaussian_fit["forward"], gaussian_fit["reverse"]
    assert fw["sigma"] > 2.5 * rv["sigma"]


# ------------------------------------------------------- F. log-sum-exp
def test_logsumexp_matches_naive_when_safe():
    z = np.array([0.3, -1.2, 2.0, 0.0])
    naive = np.log(np.exp(z).sum())
    stable = z.max() + np.log(np.exp(z - z.max()).sum())
    assert stable == pytest.approx(naive, rel=1e-12)


def test_logsumexp_avoids_overflow():
    res = it.logsumexp_stability()
    assert not np.all(np.isfinite(res["naive_p"]))  # 朴素版给出 nan
    assert np.all(np.isfinite(res["stable_p"]))
    assert res["stable_p"].sum() == pytest.approx(1.0, rel=1e-12)
    # [0,1,2] 相对差距下解析值
    ref = np.exp([-1.0, 0.0, -2.0])
    assert np.allclose(res["stable_p"], ref / ref.sum(), atol=1e-12)


def test_softmax_is_shift_invariant():
    z = np.array([500.0, 501.0, 499.0])
    z2 = z - 500.0
    assert np.allclose(it.softmax(z), it.softmax(z2), atol=1e-12)


# ------------------------------------------------------- 贝叶斯：共轭
def test_grid_posterior_matches_conjugate_closed_form():
    """网格贝叶斯与 Beta(a+k, b+n-k) 逐点一致 —— 共轭是精确等式。"""
    chk = be.conjugate_check(k=7, n=10, a=2.0, b=2.0)
    assert chk["max_abs_diff"] < 1e-10
    assert chk["grid_mean"] == pytest.approx(chk["analytic_mean"], rel=1e-6)


def test_posterior_mean_is_weighted_average_of_prior_and_mle():
    a, b, k, n = 2.0, 2.0, 7, 10
    prior_mean = a / (a + b)
    mle = k / n
    w = (a + b) / (a + b + n)
    assert be.prior_shrinkage  # 函数存在
    post_mean = (a + k) / (a + b + n)
    assert post_mean == pytest.approx(w * prior_mean + (1 - w) * mle, rel=1e-12)


def test_prior_weight_and_interval_width_decay_with_n():
    rows = be.prior_shrinkage()
    weights = [r["prior_weight"] for r in rows]
    widths = [r["width"] for r in rows]
    assert np.all(np.diff(weights) < 0)
    assert np.all(np.diff(widths) < 0)
    assert weights[-1] < 1e-3
    assert rows[-1]["post_mean"] == pytest.approx(rows[-1]["mle"], abs=0.01)


def test_stronger_prior_pulls_further_from_mle():
    rows = be.prior_strength()  # n=10，观测到 7 次成功
    weak, strong = rows
    assert weak["post_mean"] > strong["post_mean"]
    assert abs(strong["post_mean"] - strong["mle"]) > abs(
        weak["post_mean"] - weak["mle"]
    )


# ------------------------------------------------------- 贝叶斯：平滑
def test_unsmoothed_bigram_perplexity_is_infinite():
    rows = be.smoothing_sweep(V=200)
    assert math.isinf(rows[0]["ppl"])  # k=0
    assert np.all(np.isfinite([r["ppl"] for r in rows[1:]]))


def test_smoothing_has_interior_optimum():
    rows = be.smoothing_sweep(V=200)
    finite = [r for r in rows if np.isfinite(r["ppl"])]
    best = min(finite, key=lambda r: r["ppl"])
    assert best["k"] not in (finite[0]["k"], finite[-1]["k"])


def test_strong_smoothing_approaches_uniform_perplexity():
    """k→∞ 时模型退化成均匀分布，困惑度上限就是词表大小 V。"""
    rows = be.smoothing_sweep(V=200)
    assert rows[-1]["ppl"] == pytest.approx(200.0, rel=0.01)


def test_optimal_k_shrinks_as_vocabulary_grows():
    rows = be.smoothing_vs_vocab()
    best_ks = [r["best_k"] for r in rows]
    assert np.all(np.diff(best_ks) < 0)
    # 大词表上默认 add-1 的劣化必须显著
    assert rows[-1]["degradation"] > 0.5


# ------------------------------------------------------- 贝叶斯：偏差-方差
def test_shrinkage_mse_decomposition_identity():
    for lam in (0.0, 0.5, 1.0, 4.0):
        d = be.shrinkage_mse(lam, n=5)
        assert d["mse"] == pytest.approx(d["bias"] ** 2 + d["var"], rel=1e-12)


def test_optimal_shrinkage_is_sigma2_over_theta2():
    """dMSE/dλ=0 解出 λ* = σ²/θ²，与样本量 n 无关。"""
    n, theta, sigma2 = 5, 1.0, 1.0
    lam_star = sigma2 / theta**2
    grid = np.linspace(0.01, 10.0, 2001)
    mses = np.array([be.shrinkage_mse(l, n, theta, sigma2)["mse"] for l in grid])
    assert grid[int(np.argmin(mses))] == pytest.approx(lam_star, abs=0.02)


def test_shrinkage_gain_formula():
    """λ=σ²/θ²、θ=1 时，MSE 从 σ²/n 降到 σ²/(n+σ²)。"""
    n, sigma2 = 5, 1.0
    before = be.shrinkage_mse(0.0, n, 1.0, sigma2)["mse"]
    after = be.shrinkage_mse(sigma2, n, 1.0, sigma2)["mse"]
    assert before == pytest.approx(sigma2 / n, rel=1e-12)
    assert after == pytest.approx(sigma2 / (n + sigma2), rel=1e-12)
    assert after < before


def test_measured_shrinkage_matches_theory():
    rows = be.shrinkage_experiment(trials=2000)
    for row in rows:
        assert row["mse"] == pytest.approx(row["mse_theory"], rel=0.06)
        assert row["var"] == pytest.approx(row["var_theory"], rel=0.06)


# ------------------------------------------------------- 蒙特卡洛
def test_monte_carlo_error_is_inverse_sqrt_n():
    rows = be.mc_convergence(n_list=(100, 1000, 10000), trials=200)
    assert be.mc_slope(rows) == pytest.approx(-0.5, abs=0.06)
    for row in rows:
        assert row["std"] == pytest.approx(row["theory"], rel=0.12)


# ------------------------------------------------------- 数值下溢
def test_probability_product_underflows_to_zero():
    th = be.underflow_threshold(p=0.01)
    n = th["n_zero"]
    assert 0.01**n == 0.0
    assert 0.01 ** (n - 1) > 0.0
    assert th["n_tiny"] < n  # 先跌破正规数下界，再变成 0


def test_log_domain_survives_where_product_dies():
    d = be.underflow_demo(p=0.01, n=200)
    assert d["prod"] == 0.0
    assert np.isfinite(d["log_sum"])
    assert d["avg_nll"] == pytest.approx(-math.log(0.01), rel=1e-12)
    assert d["perplexity_log"] == pytest.approx(100.0, rel=1e-9)
