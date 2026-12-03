"""数学基础模块测试：矩阵分解与 PCA。

测试重点不是「函数能跑」，而是钉住脚本里用来教学的那些等式：

- SVD 的几何含义（半轴长 = 奇异值）、Eckart-Young 的最优性；
- 特征分解与 SVD 的等价关系、κ(XᵀX) = κ(X)²；
- 幂迭代的收敛速度与「Rayleigh 商会骗人」；
- PCA 三种实现等价、白化的协方差为单位阵。
"""

from __future__ import annotations

import matrix_decomposition_demo as md
import numpy as np
import pca_from_scratch as pca
import pytest


# ------------------------------------------------------------------ SVD 几何
def test_svd_singular_values_equal_extremes_of_unit_ball():
    g = md.svd_geometry()
    assert g["brute_max"] == pytest.approx(g["sigma"][0], rel=1e-5)
    assert g["brute_min"] == pytest.approx(g["sigma"][1], rel=1e-5)


def test_svd_matches_sqrt_eigenvalues_of_gram():
    g = md.svd_geometry()
    # sigma 与 eig_sqrt 都是降序，直接比较
    assert np.allclose(g["sigma"], g["eig_sqrt"], atol=1e-10)


def test_svd_left_and_right_vectors_differ_for_asymmetric_matrix():
    g = md.svd_geometry()
    # A = R·diag(3, 0.5)：输入方向是坐标轴，输出方向被旋转了 30°，两者不可能相同
    assert not np.allclose(np.abs(g["right_dir"]), np.abs(g["left_dir"]), atol=1e-3)
    assert g["orthogonality"]


def test_singular_values_are_nonnegative_and_sorted():
    A = np.random.default_rng(0).normal(size=(9, 4))
    s = np.linalg.svd(A, compute_uv=False)
    assert np.all(s >= 0)
    assert np.all(np.diff(s) <= 1e-12)


# ------------------------------------------------------------ 对称 / 非对称
def test_symmetric_matrix_is_orthogonally_diagonalizable():
    out = md.symmetric_spectrum()
    assert out["max_residual"] < 1e-12
    assert out["orthonormal"]
    assert out["min_eigval"] >= -1e-10  # 协方差矩阵半正定


def test_symmetric_covariance_eigenvalues_match_squared_singular_values():
    out = md.symmetric_spectrum()
    # eigh 升序，这里只校验非负，具体关系由下面的显式数据验证
    X = np.random.default_rng(3).normal(size=(100, 3))
    C = X.T @ X / 99
    w = np.sort(np.linalg.eigvalsh(C))
    s2 = np.sort(np.linalg.svd(X / np.sqrt(99), compute_uv=False) ** 2)
    assert np.allclose(w, s2, rtol=1e-10)
    assert np.all(out["eigvals"] > 0)


def test_rotation_has_complex_eigenvalues_but_unit_singular_values():
    out = md.rotation_spectrum(45.0)
    assert out["max_imag"] > 0.5  # 没有实特征值
    assert np.allclose(out["singular_values"], 1.0)  # 等距变换长度不变


def test_rotation_preserves_norm():
    t = np.deg2rad(37.0)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    x = np.array([0.6, 0.8])
    assert np.linalg.norm(R @ x) == pytest.approx(np.linalg.norm(x))


def test_defective_matrix_has_bad_eigenvectors_but_good_svd():
    out = md.defective_matrix()
    assert out["eigvec_cond"] > 1e10  # 特征向量矩阵接近奇异
    assert np.allclose(out["eigvals"], 1.0)
    assert np.all(out["singular_values"] > 0.5)  # SVD 完全正常


# ---------------------------------------------------------------- 幂迭代
def test_power_iteration_converges_to_dominant_eigenvector():
    A, Q = md.build_symmetric([5.0, 1.0, 0.5])
    hist = md.power_iteration(A, Q @ np.ones(3), steps=50)
    assert hist[-1]["angle_deg"] < 1e-3
    assert hist[-1]["rayleigh"] == pytest.approx(5.0, rel=1e-10)


def test_power_iteration_angle_is_monotone_nonincreasing():
    """每步误差按 λ₂/λ₁ 的比例缩小 —— 这就是「收敛速度 = 谱间隔」的直接证据。"""
    A, Q = md.build_symmetric([3.0, 0.4, 0.1])
    angles = [h["angle_deg"] for h in md.power_iteration(A, Q @ np.ones(3), steps=25)]
    assert np.all(np.diff(angles[:8]) < 0)
    assert angles[-1] < 1e-5
    ratios = [angles[i + 1] / angles[i] for i in range(5)]
    assert all(0.10 < r < 0.18 for r in ratios)  # 理论值 0.4/3 = 0.133


def test_power_iteration_convergence_rate_follows_spectral_gap():
    """λ₂/λ₁ = 0.5 时 20 步后的夹角明显小于 λ₂/λ₁ = 0.9 时。"""
    A1, Q1 = md.build_symmetric([1.0, 0.5, 0.2])
    A2, Q2 = md.build_symmetric([1.0, 0.9, 0.2])
    ang1 = md.power_iteration(A1, Q1 @ np.ones(3), steps=20)[-1]["angle_deg"]
    ang2 = md.power_iteration(A2, Q2 @ np.ones(3), steps=20)[-1]["angle_deg"]
    assert ang1 < 1e-2
    assert ang2 > 5.0


def test_rayleigh_gap_understates_error_when_gap_is_small():
    """谱间隔小时，|λ̂-λ| 很小但向量其实没收敛 —— 收敛判据要用残差。"""
    A, Q = md.build_symmetric([1.0, 0.999, 0.2])
    hist = md.power_iteration(A, Q @ np.ones(3), steps=20)
    last = hist[-1]
    assert last["gap"] < 1e-3  # 看起来收敛了
    assert last["angle_deg"] > 20.0  # 实际上还差很远
    # 而针对真特征向量的残差判据可以精确到机器精度
    w, V = np.linalg.eigh(A)
    residual = np.linalg.norm(A @ V[:, -1] - w[-1] * V[:, -1])
    assert residual < 1e-12


def test_build_symmetric_produces_requested_spectrum():
    lambdas = [2.0, 0.7, 0.1]
    A, Q = md.build_symmetric(lambdas)
    assert np.allclose(A, A.T)
    assert np.allclose(np.linalg.eigvalsh(A), sorted(lambdas))
    assert np.allclose(Q.T @ Q, np.eye(3))


# ------------------------------------------------------------- 低秩近似
def test_truncate_svd_rank_and_reconstruction():
    A = md.make_low_rank(rank=3, noise=0.1)
    Ak = md.truncate_svd(A, 4)
    assert np.linalg.matrix_rank(Ak) <= 4
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    assert np.allclose(Ak, (U[:, :4] * s[:4]) @ Vt[:4])


def test_low_rank_curve_matches_eckart_young_theory():
    A = md.make_low_rank(rank=5, noise=0.3)
    for row in md.low_rank_curve(A, kmax=6):
        assert row["err"] == pytest.approx(row["theory"], rel=1e-10)


def test_low_rank_curve_is_monotone():
    A = md.make_low_rank(rank=5, noise=0.3)
    rows = md.low_rank_curve(A, kmax=8)
    errs = [r["err"] for r in rows]
    energies = [r["energy"] for r in rows]
    assert np.all(np.diff(errs) < 0)
    assert np.all(np.diff(energies) > 0)
    assert 0.0 < energies[-1] <= 1.0


def test_svd_beats_random_subspace_with_same_rank():
    """Eckart-Young：同样秩，截断 SVD 的误差不会比任何其他子空间更大。"""
    A = md.make_low_rank(rank=5, noise=0.3, seed=7)
    svd_err = np.linalg.norm(A - md.truncate_svd(A, 3))
    for err in md.random_subspace_rank_k(A, 3, trials=6, seed=7):
        assert err >= svd_err - 1e-9


def test_truncated_error_equals_tail_energy_in_frobenius_norm():
    A = md.make_low_rank(rank=4, noise=0.2, seed=1)
    s = np.linalg.svd(A, compute_uv=False)
    for k in (1, 2, 3):
        err = np.linalg.norm(A - md.truncate_svd(A, k))
        assert err == pytest.approx(np.sqrt(np.sum(s[k:] ** 2)), rel=1e-10)


# --------------------------------------------------------------- 条件数
def test_condition_number_grows_as_columns_collide():
    kappas = [np.linalg.cond(md.build_collinear(eps)[0]) for eps in (1.0, 1e-2, 1e-4)]
    assert kappas[0] < kappas[1] < kappas[2]


def test_cond_of_normal_equation_is_squared():
    X, _, _ = md.build_collinear(1e-3)
    kx = np.linalg.cond(X)
    kxtx = np.linalg.cond(X.T @ X)
    assert kxtx == pytest.approx(kx**2, rel=1e-6)


def test_normal_equation_matches_lstsq_when_well_conditioned():
    X, y, _ = md.build_collinear(1.0)
    theta_ne = md.normal_equation(X, y)
    theta_ls = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.allclose(theta_ne, theta_ls, rtol=1e-8, atol=1e-10)


def test_float32_normal_equation_loses_precision():
    out = md.float32_experiment(eps=1e-4)
    # float64 下两种解法都很好；float32 下正规方程被平方后的 κ 压垮
    assert out["err_ne64"] < 1e-3
    assert out["err_ne32"] > 100 * out["err_ne64"]


def test_hilbert_matrix_condition_grows_exponentially():
    rows = md.hilbert_experiment((4, 6, 10))
    kappas = [r["kappa"] for r in rows]
    assert np.all(np.diff(kappas) > 0)
    assert kappas[-1] / kappas[0] > 1e6


# ------------------------------------------------------------ 低秩结构
def test_lora_delta_weight_is_low_rank():
    out = md.lora_spectrum(d=32, r=4)
    assert out["rank"] == 4
    assert out["fro"] > 0


def test_dense_matrix_of_same_shape_is_full_rank():
    assert md.dense_spectrum(d=32)["rank"] == 32


def test_lora_rank_holds_after_scaling():
    """ΔW = B·A 的秩由 r 决定，与 B、A 的尺度无关。"""
    for scale in (1e-3, 1.0, 1e2):
        assert md.lora_spectrum(d=16, r=3, scale=scale)["rank"] == 3


# ------------------------------------------------------------------ PCA
def test_pca_three_implementations_agree_on_subspace():
    X = pca.make_correlated(n=300, d=6)
    V1, w1 = pca.pca_cov(X, 3)
    V2, w2 = pca.pca_svd(X, 3)
    V3, w3 = pca.pca_gram(X, 3)
    assert pca._subspace_gap(V1, V2) < 1e-3
    assert pca._subspace_gap(V1, V3) < 1e-3
    assert np.allclose(w1, w2, rtol=1e-8)
    assert np.allclose(w1, w3, rtol=1e-6)


def test_pca_gram_works_when_samples_fewer_than_dims():
    X = pca.make_correlated(n=20, d=50)
    V, w = pca.pca_gram(X, 5)
    assert V.shape == (50, 5)
    # 投影到前 5 个方向应保留绝大部分能量（3 个潜在因子 + 噪声）
    Z = (X - X.mean(axis=0)) @ V
    total = np.sum((X - X.mean(axis=0)) ** 2)
    assert np.sum(Z**2) / total > 0.5
    assert np.all(w > 0)


def test_explained_variance_is_sorted_and_sums_to_one():
    ev = pca.explained_variance(pca.make_correlated(n=200, d=5))
    assert np.all(np.diff(ev) <= 1e-12)
    assert ev.sum() == pytest.approx(1.0, rel=1e-10)


def test_reconstruction_error_matches_truncated_energy():
    X = pca.make_correlated(n=300, d=6)
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    n, d = X.shape
    for k in (1, 2, 4):
        theory = float(np.sum(s[k:] ** 2) / (n * d))
        assert pca.reconstruction_error(X, k) == pytest.approx(theory, rel=1e-10)


def test_reconstruction_error_decreases_to_zero():
    X = pca.make_correlated(n=100, d=4)
    errs = [pca.reconstruction_error(X, k) for k in (1, 2, 3, 4)]
    assert np.all(np.diff(errs) < 0)
    assert errs[-1] == pytest.approx(0.0, abs=1e-12)


def test_standardize_yields_zero_mean_unit_variance():
    X = pca.standardize(pca.make_correlated(n=100, d=3))
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(X.std(axis=0, ddof=1), 1.0, atol=1e-12)


def test_pca_without_standardization_is_dominated_by_largest_unit():
    raw = pca.make_correlated(n=500, d=3, seed=1)
    scaled = raw.copy()
    scaled[:, 0] *= 300.0
    V_raw, w_raw = pca.pca_cov(scaled, 3)
    assert abs(V_raw[0, 0]) > 0.99  # PC1 几乎就是第 1 列
    assert w_raw[0] / w_raw.sum() > 0.99

    V_std, w_std = pca.pca_cov(pca.standardize(scaled), 3)
    assert abs(V_std[0, 0]) < 0.9  # 标准化后 PC1 混入其他列
    assert w_std[0] / w_std.sum() < 0.95


def test_whiten_produces_identity_covariance():
    X = pca.make_correlated(n=400, d=5)
    Z = pca.whiten(X)
    C = np.cov(Z, rowvar=False)
    assert np.allclose(C, np.eye(5), atol=1e-8)


def test_whiten_preserves_mean_direction_of_centered_data():
    """白化是线性变换，不改变样本点的相对位置关系（只是旋转 + 缩放）。"""
    X = pca.make_correlated(n=50, d=3)
    Z = pca.whiten(X)
    # 白化后的两两距离与马氏距离一致
    Xc = X - X.mean(axis=0)
    C = np.cov(Xc, rowvar=False)
    d_maha = np.sqrt(np.einsum("ij,jk,ik->i", Xc, np.linalg.inv(C), Xc))
    d_white = np.linalg.norm(Z - Z.mean(axis=0), axis=1)
    assert np.allclose(d_maha, d_white, rtol=1e-6)


# ------------------------------------------------------------ 各向异性
def test_isotropic_embeddings_have_near_zero_cosine():
    E = pca.make_embeddings("isotropic", n=200, d=64)
    stats = pca.cosine_stats(E)
    assert abs(stats["mean"]) < 0.05


def test_mean_shift_raises_cosine_and_centering_fixes_it():
    E = pca.make_embeddings("mean_shift", n=200, d=64)
    raw = pca.cosine_stats(E)["mean"]
    centered = pca.cosine_stats(E - E.mean(axis=0))["mean"]
    assert raw > 0.02
    assert abs(centered) < 0.05
    assert raw > centered


def test_low_rank_anisotropy_survives_centering_but_not_whitening():
    E = pca.make_embeddings("low_rank", n=200, d=64)
    raw = pca.cosine_stats(E)["p95"]
    centered = pca.cosine_stats(E - E.mean(axis=0))["p95"]
    whited = pca.cosine_stats(pca.whiten(E))["p95"]
    assert centered > raw * 0.8  # 中心化几乎无效
    assert whited < centered * 0.8  # 白化才压得住


def test_principal_component_stability_follows_spectral_gap():
    """谱间隔越大，两次独立采样得到的第一主成分越一致。"""
    wide = pca.pca_stability(delta=0.5, trials=3)
    narrow = pca.pca_stability(delta=0.02, trials=3)
    assert wide < 20.0
    assert narrow > wide


def test_principal_angle_is_sign_invariant():
    a = np.array([1.0, 0.0, 0.0])
    assert pca._principal_angle(a, -a) == pytest.approx(0.0, abs=1e-9)
    b = np.array([0.0, 1.0, 0.0])
    assert pca._principal_angle(a, b) == pytest.approx(90.0, rel=1e-9)
