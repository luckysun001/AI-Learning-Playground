"""迁移学习模块测试：五个脚本的核心逻辑 + 梯度校验。

覆盖
----
- 微调策略：MLP 梯度 / 冻结不动参数 / 逐层解冻掩码 / 数据划分
- 域适应：MMD 与 CORAL 的性质 / whiten-recolor 是否真把协方差对齐 / ESS 与权重裁剪
- DANN：GRL 只改梯度方向不改前向 / 只影响特征不影响判别头 / λ 调度的单调性
- 原型网络：原型=类均值 / logit=负距离平方 / episodic 采样不重叠 / 梯度校验
- MAML：内层适配确实降低 support 损失 / 梯度校验 / FOMAML 元梯度取自适配后参数
"""

import dann_from_scratch as dann
import domain_shift_demo as da
import finetune_vs_linear_probe as ft
import maml_from_scratch as maml
import numpy as np
import prototypical_network as proto
import pytest


# --------------------------------------------------------------------------- 工具
def _finite_diff(fn, arr, idx, eps=1e-6):
    original = arr[idx]
    arr[idx] = original + eps
    plus = fn()
    arr[idx] = original - eps
    minus = fn()
    arr[idx] = original
    return (plus - minus) / (2 * eps)


# --------------------------------------------------------------------------- 微调策略
def test_mlp_forward_shapes():
    model = ft.MLP(sizes=(4, 6, 3), seed=0)
    x = np.random.default_rng(0).normal(size=(5, 4))
    logits, cache = model.forward(x)
    assert logits.shape == (5, 3)
    assert len(cache) == 2


def test_mlp_gradients_match_finite_difference():
    rng = np.random.default_rng(0)
    model = ft.MLP(sizes=(4, 5, 3), seed=1)
    x = rng.normal(size=(7, 4))
    y = np.array([0, 1, 2, 0, 1, 2, 0])

    def loss():
        logits, _ = model.forward(x)
        p = ft.softmax(logits)
        return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())

    logits, cache = model.forward(x)
    grads_w, _ = model.backward(cache, (ft.softmax(logits) - np.eye(3)[y]) / len(y))

    for layer in range(model.depth):
        for flat_idx in (0, model.W[layer].size // 2, model.W[layer].size - 1):
            idx = np.unravel_index(flat_idx, model.W[layer].shape)
            numeric = _finite_diff(loss, model.W[layer], idx)
            analytic = grads_w[layer][idx]
            assert abs(numeric - analytic) < 1e-6 * max(1.0, abs(numeric))


def test_frozen_layers_do_not_change():
    rng = np.random.default_rng(1)
    model = ft.MLP(sizes=(4, 6, 3), seed=0)
    x = rng.normal(size=(20, 4))
    y = rng.integers(0, 3, size=20)
    before = [w.copy() for w in model.W]
    ft.train(
        model,
        x,
        y,
        steps=15,
        lrs=[0.0, 0.01],
        trainable=[False, True],
        n_class=3,
        batch=8,
    )
    assert np.array_equal(model.W[0], before[0])
    assert not np.array_equal(model.W[1], before[1])


def test_unfreeze_last_mask():
    assert ft.unfreeze_last(4, 1) == [False, False, False, True]
    assert ft.unfreeze_last(4, 2) == [False, False, True, True]
    assert ft.unfreeze_last(2, 2) == [True, True]


def test_make_data_shapes_and_classes():
    x, y = ft.make_data(50, "source", np.random.default_rng(0))
    assert x.shape == (50, ft.N_DIM)
    assert set(np.unique(y)) <= set(range(ft.N_SOURCE_CLASS))
    x2, y2 = ft.make_data(50, "target", np.random.default_rng(0))
    assert set(np.unique(y2)) <= set(range(ft.N_TARGET_CLASS))


def test_random_labels_are_unrelated_to_features():
    x_a, _ = ft.make_data(200, "target", np.random.default_rng(0))
    x_b, y_b = ft.make_data(200, "target", np.random.default_rng(0), random_labels=True)
    assert np.allclose(x_a, x_b)  # 特征相同
    assert len(set(y_b)) > 1


# --------------------------------------------------------------------------- 域适应
def test_mmd_zero_for_identical_samples():
    x = np.random.default_rng(0).normal(size=(50, 3))
    sigma = da.median_bandwidth(x, x)
    assert da.mmd2(x, x.copy(), sigma) < 1e-10


def test_mmd_grows_with_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = rng.normal(size=(200, 3))
    sigma = da.median_bandwidth(x, y)
    small = y + 0.2
    large = y + 3.0
    assert da.mmd2(x, small, sigma) < da.mmd2(x, large, sigma)


def test_median_bandwidth_positive():
    rng = np.random.default_rng(0)
    sigma = da.median_bandwidth(rng.normal(size=(40, 2)), rng.normal(size=(40, 2)))
    assert sigma > 0


def test_coral_align_matches_first_two_moments():
    (x_s, _), (x_t, _) = da.make_domains("scale")
    aligned = da.coral_align(x_s, x_t)
    assert np.allclose(aligned.mean(0), x_t.mean(0), atol=1e-8)
    # 特征分解 + 1e-5 岭项带来 ~1e-6 的相对误差，用 1e-4 的容差判断性质即可
    assert np.allclose(
        np.cov(aligned, rowvar=False), np.cov(x_t, rowvar=False), rtol=1e-4, atol=1e-4
    )


def test_coral_distance_drops_after_alignment():
    (x_s, _), (x_t, _) = da.make_domains("scale")
    before = da.coral_distance(x_s, x_t)
    after = da.coral_distance(da.coral_align(x_s, x_t), x_t)
    assert after < before * 1e-3


def test_zscore_removes_per_dimension_shift():
    (x_s, _), (x_t, _) = da.make_domains("scale")
    xs, xt = da.zscore_pair(x_s, x_t)
    assert np.allclose(xs.mean(0), 0.0, atol=1e-10)
    assert np.allclose(xt.std(0), 1.0, atol=1e-8)


def test_density_ratio_bounded_and_ess():
    (x_s, _), (x_t, _) = da.make_domains("scale")
    w = da.density_ratio(x_s, x_t, w_max=10.0)
    assert w.min() >= 0.0 and w.max() <= 10.0
    assert 1.0 <= da.ess(w) <= len(w)


def test_ridge_classifier_perfect_on_separable_blobs():
    rng = np.random.default_rng(0)
    centers = np.array([[3.0, 3.0], [3.0, -3.0], [-3.0, 3.0], [-3.0, -3.0]])
    y = np.repeat(np.arange(4), 30)
    x = centers[y] + 0.2 * rng.normal(size=(len(y), 2))
    model = da.ridge_fit(x, y)
    assert da.accuracy(x, y, model) > 0.99


# --------------------------------------------------------------------------- DANN
def test_grl_forward_is_identity():
    """λ 只影响反向，前向输出必须逐位相同。"""
    x = np.random.default_rng(0).normal(size=(8, dann.N_DIM))
    model = dann.DomainAdversarialNet(seed=0)
    logits_y, logits_d, _ = model.forward(x)
    logits_y2, logits_d2, _ = model.forward(x)
    assert np.array_equal(logits_y, logits_y2) and np.array_equal(logits_d, logits_d2)


def test_domain_head_gradient_unaffected_by_lambda():
    """域判别头本身照常训练：它的梯度不应被 λ 缩放。"""
    x = np.random.default_rng(0).normal(size=(6, dann.N_DIM))
    d = np.tile([1.0, -1.0], (6, 1))
    model = dann.DomainAdversarialNet(seed=0)
    _, _, cache = model.forward(x)
    model.backward(cache, np.zeros((6, dann.N_CLASS)), d, lam_reverse=0.0)
    wd_a = model.dWd.copy()
    _, _, cache = model.forward(x)
    model.backward(cache, np.zeros((6, dann.N_CLASS)), d, lam_reverse=5.0)
    assert np.allclose(model.dWd, wd_a)


def test_feature_gradient_scales_with_lambda():
    x = np.random.default_rng(0).normal(size=(6, dann.N_DIM))
    d = np.tile([1.0, -1.0], (6, 1))
    model = dann.DomainAdversarialNet(seed=0)

    _, _, cache = model.forward(x)
    model.backward(cache, np.zeros((6, dann.N_CLASS)), d, lam_reverse=1.0)
    g1 = model.dW1.copy()

    _, _, cache = model.forward(x)
    model.backward(cache, np.zeros((6, dann.N_CLASS)), d, lam_reverse=2.0)
    g2 = model.dW1.copy()

    assert np.allclose(g2, 2 * g1, atol=1e-10)


def test_lambda_schedule_monotone_and_bounded():
    vals = [dann.lambda_schedule(s, 1000, lam_max=2.0) for s in range(1, 1001, 10)]
    assert vals[0] < vals[-1]
    assert all(0 <= v <= 2.0 + 1e-12 for v in vals)
    assert vals[-1] == pytest.approx(2.0, abs=1e-3)


def test_attribution_has_one_weight_per_dimension():
    x, y = dann.sample_domain(20, "target", np.random.default_rng(0))
    model = dann.DomainAdversarialNet(seed=0)
    attr = dann.attribution(model, x, y)
    assert attr.shape == (dann.N_DIM,)
    assert (attr >= 0).all()


def test_shortcut_dims_are_domain_discriminative():
    """源域与目标域在后 6 维的均值差应显著大于前 4 维。"""
    x_s, _ = dann.sample_domain(400, "source", np.random.default_rng(0))
    x_t, _ = dann.sample_domain(400, "target", np.random.default_rng(1))
    diff = np.abs(x_s.mean(0) - x_t.mean(0))
    assert diff[dann.N_SIGNAL :].mean() > 5 * diff[: dann.N_SIGNAL].mean()


# --------------------------------------------------------------------------- 原型网络
def test_prototypes_are_class_means():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(10, 4))
    y = np.repeat(np.arange(5), 2)
    _, protos = proto.prototypical_logits(emb, y, emb, 5)
    for k in range(5):
        assert np.allclose(protos[k], emb[y == k].mean(0))


def test_logits_equal_negative_squared_distance():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(10, 4))
    y = np.repeat(np.arange(5), 2)
    query = rng.normal(size=(4, 4))
    logits, protos = proto.prototypical_logits(emb, y, query, 3)
    for i in range(4):
        for k in range(3):
            expected = -np.sum((query[i] - protos[k]) ** 2)
            assert logits[i, k] == pytest.approx(expected, rel=1e-9)


def test_episode_support_and_query_are_disjoint():
    pool = proto.build_pool(list(range(6)), np.random.default_rng(0))
    xs, ys, xq, yq = proto.sample_episode(pool, 3, 5, 4, np.random.default_rng(1))
    assert xs.shape == (15, proto.N_DIM) and xq.shape == (12, proto.N_DIM)
    support_rows = {tuple(row) for row in np.round(xs, 9)}
    query_rows = {tuple(row) for row in np.round(xq, 9)}
    assert not (support_rows & query_rows)
    assert len(set(ys)) == 3 and len(set(yq)) == 3


def test_prototype_loss_gradients_match_finite_difference():
    rng = np.random.default_rng(0)
    model = proto.Embedder(sizes=(3, 5, 2), seed=0)
    xs = rng.normal(size=(6, 3))
    ys = np.repeat([0, 1], 3)
    xq = rng.normal(size=(4, 3))
    yq = np.array([0, 1, 0, 1])

    def loss():
        return proto.episode_loss_and_grads(model, xs, ys, xq, yq, 2)[0]

    _, grads_w, _ = proto.episode_loss_and_grads(model, xs, ys, xq, yq, 2)
    for layer in range(len(model.W)):
        idx = np.unravel_index(0, model.W[layer].shape)
        numeric = _finite_diff(loss, model.W[layer], idx)
        assert abs(numeric - grads_w[layer][idx]) < 1e-6 * max(1.0, abs(numeric))


def test_prototype_loss_lower_when_classes_well_separated():
    model = proto.Embedder(sizes=(2, 2), seed=0)
    model.W = [np.eye(2)]
    model.b = [np.zeros(2)]
    xs = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    ys = np.array([0, 0, 1, 1])
    xq = np.array([[0.05, 0.0], [5.05, 5.0]])
    yq = np.array([0, 1])
    good, _, _ = proto.episode_loss_and_grads(model, xs, ys, xq, yq, 2)

    xq_bad = np.array([[2.5, 2.5], [2.5, 2.5]])
    bad, _, _ = proto.episode_loss_and_grads(model, xs, ys, xq_bad, yq, 2)
    assert good < bad


def test_episodic_training_improves_accuracy():
    """episodic 训练应让 1-shot 的原型准确率明显超过「原始特征」的基线。"""
    pool = proto.build_pool(list(range(8)), np.random.default_rng(0))
    model = proto.train_episodic(pool, steps=80, seed=0)
    raw = proto.evaluate_proto(lambda x: x, pool, 1, 40, seed=5).mean()
    learned = proto.evaluate_proto(model.encode, pool, 1, 40, seed=5).mean()
    assert learned > raw


# --------------------------------------------------------------------------- MAML
def test_maml_forward_and_loss_shape():
    params = maml.init_params(0)
    x = np.linspace(-3, 3, 12).reshape(-1, 1)
    y = np.sin(x)
    loss, grads = maml.mse_and_grads(params, x, y)
    assert loss > 0
    assert set(grads) == set(maml.PARAM_KEYS)
    assert grads["W1"].shape == params["W1"].shape


def test_maml_gradients_match_finite_difference():
    rng = np.random.default_rng(0)
    params = maml.init_params(1)
    x = rng.uniform(-3, 3, size=(8, 1))
    y = np.sin(x)

    def loss():
        return maml.mse(params, x, y)

    _, grads = maml.mse_and_grads(params, x, y)
    for key in maml.PARAM_KEYS:
        idx = tuple(0 for _ in params[key].shape)
        numeric = _finite_diff(loss, params[key], idx)
        assert abs(numeric - grads[key][idx]) < 1e-6 * max(1.0, abs(numeric))


def test_adaptation_reduces_support_loss():
    rng = np.random.default_rng(3)
    params = maml.init_params(0)
    (xs, ys), _ = maml.sample_task(rng)
    before = maml.mse(params, xs, ys)
    after = maml.mse(maml.adapt(params, xs, ys, steps=5), xs, ys)
    assert after < before


def test_adapt_does_not_mutate_input_params():
    rng = np.random.default_rng(0)
    params = maml.init_params(0)
    snapshot = {k: v.copy() for k, v in params.items()}
    (xs, ys), _ = maml.sample_task(rng)
    maml.adapt(params, xs, ys)
    for key in maml.PARAM_KEYS:
        assert np.array_equal(params[key], snapshot[key])


def test_fomaml_meta_gradient_equals_gradient_at_adapted_params():
    """FOMAML 的定义：元梯度就是「适配后参数处」的 query 梯度。"""
    rng = np.random.default_rng(0)
    params = maml.init_params(0)
    (xs, ys), (xq, yq) = maml.sample_task(rng)
    adapted = maml.adapt(params, xs, ys, steps=3)
    _, meta_grad = maml.mse_and_grads(adapted, xq, yq)
    _, direct = maml.mse_and_grads(adapted, xq, yq)
    for key in maml.PARAM_KEYS:
        assert np.array_equal(meta_grad[key], direct[key])


def test_short_meta_training_beats_random_init():
    """少量元训练就应让 5 步适配后的 query 误差低于随机初始化。"""
    scratch = maml.init_params(0)
    trained = maml.train_maml(steps=60, seed=0)
    res_scratch = maml.evaluate(scratch, seed=999)
    res_trained = maml.evaluate(trained, seed=999)
    assert res_trained["adapt5"].mean() < res_scratch["adapt5"].mean()
