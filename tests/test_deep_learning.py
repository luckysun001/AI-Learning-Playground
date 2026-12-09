"""深度学习基础模块测试：MLP 反向 / 优化器 / CNN / RNN / 正则化。

覆盖 code/02-deep-learning/ 下的五个脚本，全部用 NumPy，无需深度学习框架。
梯度正确性统一用「中心差分」校验，阈值 1e-6（float64 下正常实现约 1e-10）。
"""

import numpy as np
import pytest
from cnn_from_scratch import (
    TinyCNN,
    conv_forward,
    conv_output_size,
    conv_param_count,
    gradient_check_conv,
    im2col,
    make_bar_dataset,
    maxpool_backward,
    maxpool_forward,
    receptive_field,
    train_cnn,
)
from mlp_from_scratch import (
    MLP,
    gradient_check,
    make_moons,
    relu,
    relu_grad,
    softmax,
    softmax_cross_entropy,
    split_and_standardize,
    train,
)
from optimizers_demo import (
    SGD,
    Adam,
    AdamW,
    Momentum,
    RMSProp,
    cosine_with_warmup,
    train_with,
)
from rnn_from_scratch import (
    VanillaRNN,
    bptt_jacobian_norm,
    clip_grads,
    make_sequence_task,
    orthogonal,
)

GRAD_TOL = 1e-6

# ---------------------------------------------------------------------------
# 基础算子与反向传播
# ---------------------------------------------------------------------------


def test_softmax_is_stable_and_normalized():
    logits = np.array([[1000.0, 1001.0, 1002.0], [0.0, 0.0, 0.0]])
    probs = softmax(logits)

    assert np.all(np.isfinite(probs))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[1], 1 / 3)


def test_softmax_cross_entropy_gradient_is_prob_minus_onehot():
    logits = np.array([[2.0, 0.0], [0.0, 1.0]])
    y = np.array([0, 1])
    loss, dlogits = softmax_cross_entropy(logits, y)

    probs = softmax(logits)
    expected = -np.log(probs[np.arange(2), y]).mean()
    assert loss == pytest.approx(expected)
    # dlogits = (probs - onehot) / n，逐行求和应为 0
    assert np.allclose(dlogits.sum(axis=1), 0.0)


def test_relu_and_grad():
    z = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(relu(z), [0.0, 0.0, 2.0])
    assert np.allclose(relu_grad(z), [0.0, 0.0, 1.0])


def test_mlp_gradient_matches_finite_difference():
    X, y = make_moons(60, noise=0.1, seed=3)
    model = MLP([2, 8, 8, 2], seed=0)

    for name, err in gradient_check(model, X, y, samples_per_param=3):
        assert err < GRAD_TOL, f"{name} 相对误差 {err}"


def test_mlp_training_reduces_loss_and_generalizes():
    X, y = make_moons(400, noise=0.15, seed=0)
    X_train, y_train, X_test, y_test = split_and_standardize(X, y, seed=0)
    model = MLP([2, 32, 32, 2], seed=0)

    history = train(model, X_train, y_train, epochs=150, lr=0.1, batch_size=32)

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert model.accuracy(X_test, y_test) > 0.9


def test_standardize_uses_train_statistics():
    X = np.array([[0.0, 10.0], [2.0, 20.0], [4.0, 30.0], [6.0, 40.0]])
    y = np.zeros(4, dtype=int)
    X_train, _, X_test, _ = split_and_standardize(X, y, test_ratio=0.5, seed=0)

    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-6)
    assert not np.allclose(
        X_test.mean(axis=0), 0.0
    )  # 测试集按训练集统计量变换，均值不必然为 0


def test_dropout_only_active_in_training():
    model = MLP([4, 8, 2], seed=0)
    X = np.random.default_rng(0).normal(size=(5, 4))

    eval_first = model.forward(X)
    eval_second = model.forward(X)
    assert np.allclose(eval_first, eval_second)

    train_first = model.forward(
        X, training=True, dropout=0.5, rng=np.random.default_rng(1)
    )
    train_second = model.forward(
        X, training=True, dropout=0.5, rng=np.random.default_rng(2)
    )
    assert not np.allclose(train_first, train_second)


def test_l2_penalty_enters_loss():
    X, y = make_moons(20, seed=0)
    plain = MLP([2, 4, 2], seed=0, l2=0.0)
    regularized = MLP([2, 4, 2], seed=0, l2=0.1)
    regularized.W = [w.copy() for w in plain.W]
    regularized.b = [b.copy() for b in plain.b]

    loss_plain, _ = plain.loss_and_grads(X, y)
    loss_reg, _ = regularized.loss_and_grads(X, y)
    expected = 0.5 * 0.1 * sum(float((w**2).sum()) for w in plain.W)

    assert loss_reg - loss_plain == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 优化器
# ---------------------------------------------------------------------------


def test_sgd_step_formula():
    param = np.array([1.0, -2.0])
    SGD(lr=0.1).step([param], [np.array([0.5, 1.0])])
    assert np.allclose(param, [0.95, -2.1])


def test_momentum_first_step_equals_lr_times_grad():
    param = np.array([0.0])
    Momentum(lr=0.1, beta=0.9).step([param], [np.array([2.0])])
    assert param[0] == pytest.approx(-0.2)


def test_rmsprop_normalizes_gradient_scale():
    small = np.array([0.0])
    large = np.array([0.0])
    RMSProp(lr=0.1).step([small], [np.array([0.001])])
    RMSProp(lr=0.1).step([large], [np.array([1000.0])])
    # 逐维缩放后，不同量级的梯度走出的距离相近（不像 SGD 差百万倍）
    assert abs(large[0]) / abs(small[0]) < 100


def test_adam_bias_correction_gives_lr_sized_first_step():
    param = np.array([0.0])
    Adam(lr=0.1).step([param], [np.array([1.0])])
    assert param[0] == pytest.approx(-0.1, rel=1e-4)


def test_adamw_decays_params_without_gradient():
    param = np.array([1.0])
    AdamW(lr=0.1, weight_decay=0.1).step([param], [np.array([0.0])])
    assert param[0] == pytest.approx(1.0 * (1 - 0.1 * 0.1), rel=1e-6)


def test_cosine_with_warmup_shape():
    total, lr_max, warmup = 100, 0.1, 10
    assert cosine_with_warmup(0, total, lr_max, warmup) == pytest.approx(0.01)
    assert cosine_with_warmup(9, total, lr_max, warmup) == pytest.approx(0.1)
    assert cosine_with_warmup(total - 1, total, lr_max, warmup) == pytest.approx(
        0.0, abs=1e-3
    )

    values = [
        cosine_with_warmup(s, total, lr_max, warmup) for s in range(warmup, total)
    ]
    assert all(
        a >= b - 1e-9 for a, b in zip(values, values[1:], strict=False)
    )  # 退火段单调不增


def test_adam_training_converges():
    X, y = make_moons(200, noise=0.15, seed=2)
    X_train, y_train, X_test, y_test = split_and_standardize(X, y, seed=2)
    model = MLP([2, 16, 2], seed=0)

    loss_start, loss_end, _ = train_with(
        model, Adam(lr=0.05), X_train, y_train, epochs=60, batch_size=32
    )
    assert loss_end < loss_start
    assert model.accuracy(X_test, y_test) > 0.85


# ---------------------------------------------------------------------------
# CNN
# ---------------------------------------------------------------------------


def test_conv_output_size_and_params():
    assert conv_output_size(8, 3, 1, 1) == 8
    assert conv_output_size(8, 3, 2, 0) == 3
    assert conv_param_count(3, 64, 3) == 3 * 3 * 3 * 64 + 64


def test_receptive_field_accumulates():
    assert receptive_field([3, 3]) == 5
    assert receptive_field([3, 3, 3]) == 7
    assert receptive_field([3, 3], [2, 1]) == 7  # stride 2 后跳过一格


def test_im2col_shape_and_values():
    x = np.arange(16, dtype=float).reshape(1, 1, 4, 4)
    cols, out_h, out_w = im2col(x, 2, 2, 1)

    assert out_h == out_w == 3
    assert cols.shape == (4, 9)
    # 第一个窗口是左上角 2×2，按 N→H→W 顺序展开
    assert np.allclose(cols[:, 0], [0.0, 1.0, 4.0, 5.0])


def test_conv_matches_direct_loop():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 2, 5, 5))
    w = rng.normal(size=(3, 2, 3, 3))
    b = rng.normal(size=3)

    out, _ = conv_forward(x, w, b, stride=1, pad=0)

    # 朴素实现：逐个位置手算，验证 im2col 的列顺序正确
    expected = np.zeros_like(out)
    for n in range(2):
        for f in range(3):
            for i in range(3):
                for j in range(3):
                    patch = x[n, :, i : i + 3, j : j + 3]
                    expected[n, f, i, j] = float((patch * w[f]).sum() + b[f])
    assert np.allclose(out, expected)


def test_conv_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 2, 5, 5))
    w = rng.normal(0, 0.5, size=(3, 2, 3, 3))
    b = np.zeros(3)

    for name, err in gradient_check_conv(x, w, b, n_checks=4):
        assert err < GRAD_TOL, f"{name} 相对误差 {err}"


def test_maxpool_forward_and_backward():
    x = np.array([[[[1.0, 2.0], [3.0, 4.0]]]])
    out, cache = maxpool_forward(x, size=2)
    assert out[0, 0, 0, 0] == 4.0

    dx = maxpool_backward(np.ones_like(out), cache)
    assert dx[0, 0, 1, 1] == 1.0  # 只回传给最大值位置
    assert dx.sum() == 1.0


def test_tiny_cnn_learns_bar_patterns():
    x, y = make_bar_dataset(120, seed=0)
    x_test, y_test = make_bar_dataset(40, seed=1)
    model = TinyCNN(in_shape=(1, 8, 8), n_filters=4, kernel=3, seed=0)

    history = train_cnn(model, x, y, epochs=6, lr=0.1, batch_size=20)

    assert history[-1] < history[0]
    assert model.accuracy(x, y) > 0.85
    assert model.accuracy(x_test, y_test) > 0.85


# ---------------------------------------------------------------------------
# RNN
# ---------------------------------------------------------------------------


def test_orthogonal_initialization_is_orthogonal():
    rng = np.random.default_rng(0)
    q = orthogonal((6, 6), rng)
    assert np.allclose(q.T @ q, np.eye(6), atol=1e-10)


def test_rnn_forward_shapes():
    model = VanillaRNN(d_in=2, hidden=5, n_classes=2, seed=0)
    X, _ = make_sequence_task(n=7, T=4, seed=0)
    logits, (_, hidden_states) = model.forward(X)

    assert logits.shape == (7, 2)
    assert len(hidden_states) == 4
    assert hidden_states[0].shape == (7, 5)


def test_sequence_task_label_is_first_token():
    X, y = make_sequence_task(n=10, T=5, seed=0)
    assert X.shape == (5, 10, 2)
    assert np.allclose(X[0].argmax(axis=1), y)


def test_rnn_bptt_gradient_matches_finite_difference():
    model = VanillaRNN(d_in=2, hidden=4, n_classes=2, seed=0)
    X, y = make_sequence_task(n=6, T=3, seed=1)

    from rnn_from_scratch import gradient_check as rnn_gradient_check

    for name, err in rnn_gradient_check(model, X, y, n_checks=3):
        assert err < GRAD_TOL, f"{name} 相对误差 {err}"


def test_clip_grads_scales_global_norm_and_keeps_direction():
    grads = {"a": np.array([3.0, 0.0]), "b": np.array([0.0, 4.0])}
    clipped, total = clip_grads(grads, max_norm=1.0)

    assert total == pytest.approx(5.0)
    norm = np.sqrt(sum(float((g**2).sum()) for g in clipped.values()))
    assert norm == pytest.approx(1.0)
    # 方向不变：a 与 b 的比例仍为 3:4
    assert clipped["a"][0] / clipped["b"][1] == pytest.approx(0.75)


def test_gradient_decays_with_sequence_length():
    model = VanillaRNN(d_in=2, hidden=8, n_classes=2, seed=0)
    norms = [bptt_jacobian_norm(model, T) for T in (2, 4, 8, 16)]

    assert all(a > b for a, b in zip(norms, norms[1:], strict=False)), norms


def test_rnn_learns_first_token_task():
    X_train, y_train = make_sequence_task(n=128, T=6, seed=1)
    X_test, y_test = make_sequence_task(n=64, T=6, seed=2)
    model = VanillaRNN(d_in=2, hidden=16, n_classes=2, seed=1)

    from rnn_from_scratch import train as rnn_train

    history = rnn_train(model, X_train, y_train, steps=250, lr=0.2)
    assert history[-1][1] < history[0][1]
    assert model.accuracy(X_test, y_test) > 0.85
