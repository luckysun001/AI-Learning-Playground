"""
NumPy 从零实现 MLP：前向 / 反向 / 梯度检查 / 训练
------------------------------------------------
对应文档：docs/deep-learning/backpropagation.md、regularization.md
对应伪代码：pseudocode/deep-learning/backpropagation.md

运行：python mlp_from_scratch.py
依赖：numpy（requirements-base.txt，仓库内其他模块已依赖）

说明：不依赖任何深度学习框架，手写 Linear / ReLU / Softmax-CE 的前向与反向，
      并用「中心差分」校验解析梯度——这是手写网络时唯一可靠的正确性证据。
"""

from __future__ import annotations

from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 1. 数据与基础算子
# ---------------------------------------------------------------------------


def make_moons(n_samples: int = 400, noise: float = 0.15, seed: int = 0):
    """生成双月数据（避免依赖 sklearn.datasets）。"""
    rng = np.random.default_rng(seed)
    n_out = n_samples // 2
    n_in = n_samples - n_out

    theta = np.linspace(0, np.pi, n_out)
    outer = np.c_[np.cos(theta), np.sin(theta)]
    inner = np.c_[1 - np.cos(theta), 0.5 - np.sin(theta)]

    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n_out, dtype=int), np.ones(n_in, dtype=int)])
    X = X + rng.normal(0, noise, X.shape)

    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def split_and_standardize(X, y, test_ratio: float = 0.3, seed: int = 0):
    """切分训练/测试集，并用训练集统计量标准化（避免测试集信息泄漏）。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_test = int(len(X) * test_ratio)
    test_idx, train_idx = perm[:n_test], perm[n_test:]

    X_train, X_test = X[train_idx], X[test_idx]
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-8
    return (X_train - mu) / sigma, y[train_idx], (X_test - mu) / sigma, y[test_idx]


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    """ReLU 导数：z>0 为 1，否则 0（z=0 处取次梯度 0）。"""
    return (z > 0).astype(float)


def softmax(logits):
    """数值稳定实现：先减行最大值，防止 exp 溢出。"""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def softmax_cross_entropy(logits, y):
    """返回 (loss, dlogits)。dlogits 已除以 batch，可直接回传。"""
    probs = softmax(logits)
    n = len(y)
    loss = float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


# ---------------------------------------------------------------------------
# 2. MLP
# ---------------------------------------------------------------------------


class MLP:
    """全连接网络：Linear → ReLU × (L-1) → Linear → Softmax。

    l2：L2 正则系数；dropout 通过 forward(training=True, dropout=p) 动态启用。
    """

    def __init__(self, sizes, seed: int = 0, l2: float = 0.0) -> None:
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.l2 = float(l2)
        self.W = []
        self.b = []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:], strict=True):
            # He 初始化：适配 ReLU，方差 2/fan_in
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)))
            self.b.append(np.zeros(fan_out))
        self.cache: list = []

    def forward(self, X, training: bool = False, dropout: float = 0.0, rng=None):
        """前向并缓存中间值（反向要用）。dropout 用 inverted 形式（训练时除以 p）。"""
        self.cache = []
        a = np.asarray(X, dtype=float)
        n_layers = len(self.W)

        for i in range(n_layers - 1):
            z = a @ self.W[i] + self.b[i]
            act = relu(z)
            mask = None
            if training and dropout > 0.0:
                if rng is None:
                    rng = np.random.default_rng()
                keep = (rng.random(act.shape) >= dropout).astype(float)
                mask = keep / (1.0 - dropout)
                act = act * mask
            self.cache.append((a, z, mask))
            a = act

        logits = a @ self.W[-1] + self.b[-1]
        self.cache.append((a, None, None))
        return logits

    def backward(self, dlogits):
        """按链式法则回传，返回 (dW, db)。"""
        n_layers = len(self.W)
        dW = [None] * n_layers
        db = [None] * n_layers
        delta = dlogits

        for i in range(n_layers - 1, -1, -1):
            a_in = self.cache[i][0]
            dW[i] = a_in.T @ delta
            db[i] = delta.sum(axis=0)
            if i == 0:
                break

            da = delta @ self.W[i].T
            z_prev = self.cache[i - 1][1]
            mask_prev = self.cache[i - 1][2]
            delta = da * relu_grad(z_prev)
            if mask_prev is not None:
                delta = delta * mask_prev

        return dW, db

    def loss_and_grads(
        self, X, y, training: bool = False, dropout: float = 0.0, rng=None
    ):
        logits = self.forward(X, training=training, dropout=dropout, rng=rng)
        loss, dlogits = softmax_cross_entropy(logits, y)
        dW, db = self.backward(dlogits)

        if self.l2:
            for i in range(len(self.W)):
                loss += 0.5 * self.l2 * float((self.W[i] ** 2).sum())
                dW[i] = dW[i] + self.l2 * self.W[i]
        return loss, (dW, db)

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def accuracy(self, X, y) -> float:
        return float((self.predict(X) == y).mean())


# ---------------------------------------------------------------------------
# 3. 梯度检查（中心差分）
# ---------------------------------------------------------------------------


def _near_relu_kink(model: "MLP", eps: float) -> bool:
    """扰动后是否有预激活值落在 ReLU 不可导点附近。

    跨过 kink 时中心差分会给出错误的「数值梯度」——这是 ReLU 网络梯度检查的
    经典假阳性来源，正确做法是跳过该参数的这次抽样，而不是放宽阈值。
    """
    for _, z, _ in model.cache[:-1]:
        if z is not None and np.any(np.abs(z) < 10 * eps):
            return True
    return False


def gradient_check(model: MLP, X, y, eps: float = 1e-5, samples_per_param: int = 5):
    """对每个参数矩阵做中心差分校验，返回 [(参数名, 最大相对误差)]。

    相对误差定义：|g_analytic - g_numeric| / max(1, |g_a| + |g_n|)。
    float64 下正常实现应 < 1e-7；落在 ReLU kink 附近的抽样会跳过。
    """
    _, (dW, db) = model.loss_and_grads(X, y)
    rng = np.random.default_rng(0)
    results = []

    for name, params, grads in (("W", model.W, dW), ("b", model.b, db)):
        for layer, (param, grad) in enumerate(zip(params, grads, strict=True)):
            flat_param = param.reshape(-1)
            flat_grad = grad.reshape(-1)
            count = min(samples_per_param, flat_param.size)
            indices = rng.choice(flat_param.size, size=count, replace=False)

            worst = 0.0
            for idx in indices:
                original = flat_param[idx]

                flat_param[idx] = original + eps
                loss_plus, _ = model.loss_and_grads(X, y)
                kink_plus = _near_relu_kink(model, eps)

                flat_param[idx] = original - eps
                loss_minus, _ = model.loss_and_grads(X, y)
                kink_minus = _near_relu_kink(model, eps)

                flat_param[idx] = original

                if kink_plus or kink_minus:
                    continue  # 跨过不可导点，数值梯度不可信

                numeric = (loss_plus - loss_minus) / (2 * eps)
                analytic = flat_grad[idx]
                denom = max(1.0, abs(numeric) + abs(analytic))
                worst = max(worst, abs(numeric - analytic) / denom)

            results.append((f"{name}[{layer}]", worst))

    return results


# ---------------------------------------------------------------------------
# 4. 训练循环
# ---------------------------------------------------------------------------


def train(
    model: MLP,
    X,
    y,
    epochs: int = 300,
    lr: float = 0.1,
    batch_size: int = 32,
    dropout: float = 0.0,
    seed: int = 0,
    X_val=None,
    y_val=None,
    patience=None,
    min_delta: float = 1e-4,
):
    """小批量 SGD 训练；给定验证集时记录最优参数，支持早停并回滚。"""
    rng = np.random.default_rng(seed)
    history: dict[str, Any] = {
        "train_loss": [],
        "val_loss": [],
        "best_epoch": 0,
        "best_val": float("inf"),
        "stopped_early": False,
    }
    best_params = None
    wait = 0
    n = len(X)

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            _, (dW, db) = model.loss_and_grads(
                X[batch],
                y[batch],
                training=dropout > 0.0,
                dropout=dropout,
                rng=rng,
            )
            for i in range(len(model.W)):
                model.W[i] -= lr * dW[i]
                model.b[i] -= lr * db[i]

        train_loss = model.loss_and_grads(X, y)[0]
        history["train_loss"].append(train_loss)

        if X_val is not None:
            val_loss = model.loss_and_grads(X_val, y_val)[0]
            history["val_loss"].append(val_loss)
            if val_loss < history["best_val"] - min_delta:
                history["best_val"] = val_loss
                history["best_epoch"] = epoch
                best_params = (
                    [w.copy() for w in model.W],
                    [b.copy() for b in model.b],
                )
                wait = 0
            else:
                wait += 1
                if patience is not None and wait >= patience:
                    history["stopped_early"] = True
                    break

    if best_params is not None:
        model.W, model.b = best_params
    return history


# ---------------------------------------------------------------------------
# 5. 演示
# ---------------------------------------------------------------------------


def demo() -> None:
    X, y = make_moons(n_samples=400, noise=0.15, seed=0)
    X_train, y_train, X_test, y_test = split_and_standardize(X, y, seed=0)
    print(f"训练集 {len(X_train)} 条，测试集 {len(X_test)} 条，特征维度 {X.shape[1]}")

    model = MLP([2, 32, 32, 2], seed=0)
    print("\n--- 梯度检查（中心差分）---")
    for name, err in gradient_check(model, X_train[:16], y_train[:16]):
        print(f"  {name}: 最大相对误差 {err:.3e}")

    print("\n--- 训练 ---")
    history = train(model, X_train, y_train, epochs=300, lr=0.1, batch_size=32)
    print(
        f"  初始 loss {history['train_loss'][0]:.4f} → 最终 {history['train_loss'][-1]:.4f}"
    )
    print(f"  测试准确率 {model.accuracy(X_test, y_test):.3f}")
    print("\n（小样本过拟合与正则化对照见 regularization_demo.py）")


if __name__ == "__main__":
    demo()
