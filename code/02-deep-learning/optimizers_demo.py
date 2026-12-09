"""
优化器与学习率调度：SGD / Momentum / RMSProp / Adam / AdamW
----------------------------------------------------------
对应文档：docs/deep-learning/optimizers.md
对应伪代码：pseudocode/deep-learning/optimizers.md

运行：python optimizers_demo.py
依赖：numpy（复用同目录 mlp_from_scratch 的 MLP 与数据）

说明：同一模型、同一初始化、同一数据，只换优化器，观察收敛差异；
      并演示 Adam 的偏差修正与 AdamW 的解耦权重衰减到底差在哪。
"""

from __future__ import annotations

import math

import numpy as np
from mlp_from_scratch import MLP, make_moons, split_and_standardize

# ---------------------------------------------------------------------------
# 1. 优化器
# ---------------------------------------------------------------------------


class Optimizer:
    """统一接口：接收参数列表与梯度列表，原地更新参数。"""

    name = "base"

    def __init__(self, lr: float = 0.1) -> None:
        self.lr = float(lr)
        self.steps = 0

    def step(self, params, grads) -> None:  # pragma: no cover - 抽象
        raise NotImplementedError


class SGD(Optimizer):
    name = "SGD"

    def step(self, params, grads) -> None:
        for param, grad in zip(params, grads, strict=True):
            param -= self.lr * grad
        self.steps += 1


class Momentum(Optimizer):
    name = "Momentum"

    def __init__(self, lr: float = 0.05, beta: float = 0.9) -> None:
        super().__init__(lr)
        self.beta = beta
        self.m = None

    def step(self, params, grads) -> None:
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
        for i, (param, grad) in enumerate(zip(params, grads, strict=True)):
            self.m[i] = self.beta * self.m[i] + grad
            param -= self.lr * self.m[i]
        self.steps += 1


class RMSProp(Optimizer):
    name = "RMSProp"

    def __init__(self, lr: float = 1e-2, beta: float = 0.9, eps: float = 1e-8) -> None:
        super().__init__(lr)
        self.beta = beta
        self.eps = eps
        self.v = None

    def step(self, params, grads) -> None:
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for i, (param, grad) in enumerate(zip(params, grads, strict=True)):
            self.v[i] = self.beta * self.v[i] + (1 - self.beta) * grad * grad
            param -= self.lr * grad / (np.sqrt(self.v[i]) + self.eps)
        self.steps += 1


class Adam(Optimizer):
    name = "Adam"

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def step(self, params, grads) -> None:
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.steps += 1

        for i, (param, grad) in enumerate(zip(params, grads, strict=True)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad * grad
            # 偏差修正：解决 m、v 零初始化导致前几步更新偏小
            m_hat = self.m[i] / (1 - self.beta1**self.steps)
            v_hat = self.v[i] / (1 - self.beta2**self.steps)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class AdamW(Adam):
    name = "AdamW"

    def __init__(self, lr: float = 1e-2, weight_decay: float = 1e-2, **kwargs) -> None:
        super().__init__(lr=lr, **kwargs)
        self.weight_decay = weight_decay

    def step(self, params, grads) -> None:
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.steps += 1

        for i, (param, grad) in enumerate(zip(params, grads, strict=True)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * grad * grad
            m_hat = self.m[i] / (1 - self.beta1**self.steps)
            v_hat = self.v[i] / (1 - self.beta2**self.steps)
            # 解耦衰减：直接作用在参数上，而不是加进梯度被 1/√v̂ 缩放
            param -= self.lr * (
                m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * param
            )


# ---------------------------------------------------------------------------
# 2. 学习率调度
# ---------------------------------------------------------------------------


def cosine_with_warmup(
    step: int, total: int, lr_max: float, warmup: int = 10, lr_min: float = 0.0
) -> float:
    """前 warmup 步线性升温，之后余弦退火到 lr_min。"""
    if warmup > 0 and step < warmup:
        return lr_max * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# 3. 训练与对比
# ---------------------------------------------------------------------------


def train_with(
    model: MLP,
    optimizer: Optimizer,
    X,
    y,
    epochs: int = 150,
    batch_size: int = 32,
    seed: int = 0,
    schedule=None,
):
    """小批量训练，返回 (loss_start, loss_end, 每 10 轮采样曲线)。"""
    rng = np.random.default_rng(seed)
    n = len(X)
    steps_per_epoch = math.ceil(n / batch_size)
    total = epochs * steps_per_epoch
    step = 0
    curve = []
    loss_start = model.loss_and_grads(X, y)[0]

    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            _, (dW, db) = model.loss_and_grads(X[batch], y[batch])
            if schedule is not None:
                optimizer.lr = schedule(step, total)
            optimizer.step(model.W + model.b, dW + db)
            step += 1
        if epoch % 10 == 0 or epoch == epochs - 1:
            curve.append(model.loss_and_grads(X, y)[0])

    return loss_start, model.loss_and_grads(X, y)[0], curve


def demo_adam_math() -> None:
    """用常数梯度验证 Adam 的两件事：偏差修正、AdamW 的解耦衰减。"""
    print("--- Adam 单步验证（g=1，lr=0.1，β1=0.9）---")
    param = np.array([0.0])
    plain = Adam(lr=0.1, beta1=0.9, beta2=0.999)
    plain.step([param], [np.array([1.0])])
    print(f"  带偏差修正后一步: {param[0]:.6f}（≈ -lr，即 -0.1）")

    no_fix = 0.1 * (0.1 * 1.0) / (np.sqrt(0.001 * 1.0) + 1e-8)  # 不修正的朴素写法
    print(f"  若不修正偏差:     {-no_fix:.6f}（v 被低估得更狠 → 步长放大 3.16 倍）")

    param3 = np.array([1.0])
    AdamW(lr=0.1, weight_decay=0.1).step([param3], [np.array([0.0])])
    print(f"  AdamW 解耦衰减一步: {param3[0]:.6f}（≈ 1 - lr·λ = 0.99）")


def demo_compare() -> None:
    X, y = make_moons(n_samples=400, noise=0.2, seed=1)
    X_train, y_train, X_test, y_test = split_and_standardize(X, y, seed=1)

    configs = [
        ("SGD", lambda: SGD(lr=0.5)),
        ("Momentum", lambda: Momentum(lr=0.05, beta=0.9)),
        ("RMSProp", lambda: RMSProp(lr=0.01, beta=0.9)),
        ("Adam", lambda: Adam(lr=0.01)),
        ("AdamW", lambda: AdamW(lr=0.01, weight_decay=1e-2)),
    ]

    print("\n--- 同一模型/初始化/数据，只换优化器（150 轮）---")
    print(f"{'优化器':<10}{'初始loss':>10}{'最终loss':>10}{'测试准确率':>12}")
    for name, factory in configs:
        model = MLP([2, 32, 32, 2], seed=0)
        loss_start, loss_end, _ = train_with(
            model, factory(), X_train, y_train, epochs=150, batch_size=32
        )
        print(
            f"{name:<10}{loss_start:>10.4f}{loss_end:>10.4f}"
            f"{model.accuracy(X_test, y_test):>12.3f}"
        )

    print("\n--- warmup + cosine 调度曲线（共 100 步，峰值 lr=0.1）---")
    marks = [0, 5, 10, 25, 50, 75, 99]
    values = [cosine_with_warmup(s, 100, 0.1, warmup=10) for s in marks]
    print(
        "  " + "  ".join(f"step{m}={v:.4f}" for m, v in zip(marks, values, strict=True))
    )


if __name__ == "__main__":
    demo_adam_math()
    demo_compare()
