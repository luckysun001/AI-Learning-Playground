"""
NumPy 从零实现 Vanilla RNN：前向 + BPTT + 梯度裁剪
------------------------------------------------
对应文档：docs/deep-learning/rnn.md
对应伪代码：pseudocode/deep-learning/rnn.md

运行：python rnn_from_scratch.py
依赖：numpy（复用同目录 mlp_from_scratch 的 softmax_cross_entropy）

说明：手写 BPTT，并把「梯度为什么随序列长度指数衰减」直接量出来——
      计算 ∂h_T/∂h_0 的雅可比连乘范数，比任何文字描述都直观。
"""

from __future__ import annotations

import numpy as np
from mlp_from_scratch import softmax_cross_entropy


def orthogonal(shape, rng) -> np.ndarray:
    """正交初始化：谱半径≈1，显著延缓梯度消失。"""
    a = rng.normal(0.0, 1.0, shape)
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


class VanillaRNN:
    """many-to-one：读完整段序列后，用最后隐状态做分类。"""

    def __init__(self, d_in: int, hidden: int, n_classes: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.d_in = d_in
        self.hidden = hidden
        self.n_classes = n_classes
        self.W_xh = rng.normal(0.0, 1.0 / np.sqrt(d_in), (d_in, hidden))
        self.W_hh = orthogonal((hidden, hidden), rng)
        self.b_h = np.zeros(hidden)
        self.W_hy = rng.normal(0.0, 1.0 / np.sqrt(hidden), (hidden, n_classes))
        self.b_y = np.zeros(n_classes)

    def params(self):
        return {
            "W_xh": self.W_xh,
            "W_hh": self.W_hh,
            "b_h": self.b_h,
            "W_hy": self.W_hy,
            "b_y": self.b_y,
        }

    def forward(self, X):
        """X: (T, batch, d_in)。返回 logits 与缓存（含所有隐状态）。"""
        steps, batch, _ = X.shape
        h = np.zeros((batch, self.hidden))
        hidden_states = []

        for t in range(steps):
            z = X[t] @ self.W_xh + h @ self.W_hh + self.b_h
            h = np.tanh(z)
            hidden_states.append(h)

        logits = h @ self.W_hy + self.b_y
        return logits, (X, hidden_states)

    def loss_and_grads(self, X, y):
        logits, (X, hidden_states) = self.forward(X)
        loss, dlogits = softmax_cross_entropy(logits, y)

        grads = {
            "W_hy": hidden_states[-1].T @ dlogits,
            "b_y": dlogits.sum(axis=0),
        }
        dh = dlogits @ self.W_hy.T
        grads["W_xh"] = np.zeros_like(self.W_xh)
        grads["W_hh"] = np.zeros_like(self.W_hh)
        grads["b_h"] = np.zeros_like(self.b_h)

        # 沿时间反向：dh 每回传一步就乘一次 W_hh，梯度消失/爆炸的根源
        for t in range(len(hidden_states) - 1, -1, -1):
            h_prev = hidden_states[t - 1] if t > 0 else np.zeros_like(hidden_states[0])
            dz = dh * (1.0 - hidden_states[t] ** 2)  # tanh 导数
            grads["W_xh"] += X[t].T @ dz
            grads["W_hh"] += h_prev.T @ dz
            grads["b_h"] += dz.sum(axis=0)
            dh = dz @ self.W_hh.T

        return loss, grads

    def predict(self, X):
        return self.forward(X)[0].argmax(axis=1)

    def accuracy(self, X, y) -> float:
        return float((self.predict(X) == y).mean())


def clip_grads(grads, max_norm: float = 5.0):
    """按全局范数裁剪（保住方向），返回 (裁剪后梯度, 原范数)。"""
    total = float(np.sqrt(sum(float((g**2).sum()) for g in grads.values())))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        return {name: g * scale for name, g in grads.items()}, total
    return grads, total


def bptt_jacobian_norm(model: VanillaRNN, T: int, seed: int = 0) -> float:
    """计算 ‖∂h_T/∂h_0‖：随 T 指数衰减的直接证据。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, (T, 1, model.d_in))
    h = np.zeros((1, model.hidden))
    jac = np.eye(model.hidden)

    for t in range(T):
        z = X[t] @ model.W_xh + h @ model.W_hh + model.b_h
        h = np.tanh(z)
        jac = (np.diag(1.0 - h[0] ** 2) @ model.W_hh) @ jac

    return float(np.linalg.norm(jac))


def make_sequence_task(n: int = 256, T: int = 6, seed: int = 0):
    """任务：记住序列的第一个 token（需要跨越 T-1 步的记忆）。"""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, 2, (n, T))
    X = np.eye(2)[tokens].transpose(1, 0, 2)  # (T, n, 2)
    y = tokens[:, 0]
    return X, y


def gradient_check(model: VanillaRNN, X, y, eps: float = 1e-5, n_checks: int = 5):
    _, grads = model.loss_and_grads(X, y)
    rng = np.random.default_rng(0)
    results = []

    for name, param in model.params().items():
        flat_p = param.reshape(-1)
        flat_g = grads[name].reshape(-1)
        idxs = rng.choice(flat_p.size, size=min(n_checks, flat_p.size), replace=False)
        worst = 0.0
        for idx in idxs:
            original = flat_p[idx]
            flat_p[idx] = original + eps
            loss_plus, _ = model.loss_and_grads(X, y)
            flat_p[idx] = original - eps
            loss_minus, _ = model.loss_and_grads(X, y)
            flat_p[idx] = original

            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = flat_g[idx]
            worst = max(
                worst, abs(numeric - analytic) / max(1.0, abs(numeric) + abs(analytic))
            )
        results.append((name, worst))
    return results


def train(
    model: VanillaRNN,
    X,
    y,
    steps: int = 400,
    lr: float = 0.2,
    max_norm: float = 5.0,
    seed: int = 0,
):
    history = []
    for step in range(steps):
        loss, grads = model.loss_and_grads(X, y)
        grads, total_norm = clip_grads(grads, max_norm)
        for name, param in model.params().items():
            param -= lr * grads[name]
        if step % 50 == 0 or step == steps - 1:
            history.append((step, loss, total_norm))
    return history


def demo() -> None:
    print("--- BPTT 梯度检查（T=3, hidden=6）---")
    X_small, y_small = make_sequence_task(n=8, T=3, seed=0)
    model = VanillaRNN(d_in=2, hidden=6, n_classes=2, seed=0)
    for name, err in gradient_check(model, X_small, y_small):
        print(f"  {name}: 最大相对误差 {err:.3e}")

    print("\n--- ‖∂h_T/∂h_0‖ 随序列长度衰减 ---")
    for length in (1, 3, 6, 12, 24):
        print(f"  T={length:2d}: {bptt_jacobian_norm(model, length):.3e}")

    print("\n--- 训练「记住第一个 token」---")
    X_train, y_train = make_sequence_task(n=256, T=6, seed=1)
    X_test, y_test = make_sequence_task(n=128, T=6, seed=2)
    net = VanillaRNN(d_in=2, hidden=16, n_classes=2, seed=1)
    history = train(net, X_train, y_train, steps=400, lr=0.2, max_norm=5.0)
    print(f"  初始 loss {history[0][1]:.4f}（梯度范数 {history[0][2]:.2f}）")
    print(f"  最终 loss {history[-1][1]:.4f}（梯度范数 {history[-1][2]:.2f}）")
    print(
        f"  训练准确率 {net.accuracy(X_train, y_train):.3f}，测试 {net.accuracy(X_test, y_test):.3f}"
    )

    print("\n--- 梯度裁剪效果（把 max_norm 调到很小）---")
    chosen, _ = make_sequence_task(n=64, T=6, seed=3)
    loss, grads = net.loss_and_grads(chosen, np.zeros(len(chosen), dtype=int))
    clipped, norm = clip_grads(grads, max_norm=0.01)
    clipped_norm = float(np.sqrt(sum(float((g**2).sum()) for g in clipped.values())))
    print(f"  裁剪前范数 {norm:.3f} → 裁剪后 {clipped_norm:.4f}（上限 0.01）")


if __name__ == "__main__":
    demo()
