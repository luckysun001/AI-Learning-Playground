"""LoRA 从零实现：前向、反向、合并，并与全参微调对照（纯 NumPy，零依赖）。

演示五件事：
1. B 零初始化 → 训练开始时 LoRA 输出与基座**逐位相同**；
2. 可训练参数量：r(d+k) 相对 dk 的占比；
3. 增量本身低秩时，LoRA（r=2）能追平全参微调；
4. 增量满秩时，LoRA 明显欠拟合——低秩假设不成立就会失效；
5. 合并后 W' = W0 + (α/r)BA 与「分离计算」结果一致，推理零额外开销。

运行：python lora_from_scratch.py
"""

from __future__ import annotations

import math

import numpy as np


def make_task(rank: int | None, d: int = 24, k: int = 24, seed: int = 0):
    """构造任务：真实权重 W* = W0 + ΔW，ΔW 为秩 rank 的低秩矩阵（None 表示满秩）。"""
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0.0, 0.3, (d, k))  # 「预训练」权重
    if rank is None:
        delta = rng.normal(0.0, 0.10, (d, k))  # 满秩增量
    else:
        u = rng.normal(0.0, 1.0, (d, rank))
        v = rng.normal(0.0, 1.0, (rank, k))
        delta = 0.35 * (u @ v) / math.sqrt(rank)  # 秩 rank 的增量
    w_star = W0 + delta

    x = rng.normal(0.0, 1.0, (256, k))
    y = x @ w_star.T + rng.normal(0.0, 0.01, (256, d))  # 轻微噪声
    return W0, delta, x[:192], y[:192], x[192:], y[192:]


class LoRALinear:
    """W = W0 + (α/r)·B·A，W0 冻结，只训练 A、B。"""

    def __init__(
        self, w0: np.ndarray, r: int, alpha: float | None = None, seed: int = 0
    ):
        rng = np.random.default_rng(seed)
        self.w0 = w0.copy()
        self.d, self.k = w0.shape
        self.r = r
        self.scale = (alpha if alpha is not None else 2 * r) / r
        # A 随机小值；B 必须零初始化 → 训练起点 ΔW = 0
        self.A = rng.normal(0.0, 1.0 / math.sqrt(self.k), (r, self.k))
        self.B = np.zeros((self.d, r))

    def forward(self, x: np.ndarray) -> np.ndarray:
        u = x @ self.A.T  # (B, r) 先降到 r 维
        return x @ self.w0.T + self.scale * (u @ self.B.T)

    def backward(self, x: np.ndarray, grad_out: np.ndarray) -> dict:
        """grad_out = ∂L/∂H，形状 (B, d)。返回 dA、dB（W0 无梯度）。"""
        u = x @ self.A.T
        # H = X·W0ᵀ + scale·U·Bᵀ  (U = X·Aᵀ)
        dB = self.scale * (grad_out.T @ u)  # (d,B)·(B,r) → (d,r)
        du = self.scale * (grad_out @ self.B)  # (B,d)·(d,r) → (B,r)
        dA = du.T @ x  # (r,B)·(B,k) → (r,k)
        return {"A": dA, "B": dB}

    def delta(self) -> np.ndarray:
        return self.scale * (self.B @ self.A)

    def effective_weight(self) -> np.ndarray:
        return self.w0 + self.delta()

    def n_trainable(self) -> int:
        return self.A.size + self.B.size


def _adam_step(params: dict, grads: dict, state: dict, step: int, lr: float):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for name, param in params.items():
        g = grads[name]
        m, v = state[name]
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        state[name] = (m, v)
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        params[name][...] = param - lr * m_hat / (np.sqrt(v_hat) + eps)


def train_full(w0: np.ndarray, x, y, steps: int = 500, lr: float = 0.05):
    """全参微调基线：W 直接训练。"""
    w = w0.copy()
    state = {"W": (np.zeros_like(w), np.zeros_like(w))}
    for step in range(1, steps + 1):
        pred = x @ w.T
        diff = pred - y
        loss = float((diff**2).mean())
        grad = 2.0 * diff.T @ x / diff.size
        _adam_step({"W": w}, {"W": grad}, state, step, lr)
    return w, loss


def train_lora(w0: np.ndarray, x, y, r: int, steps: int = 500, lr: float = 0.05):
    layer = LoRALinear(w0, r, seed=1)
    state = {
        "A": (np.zeros_like(layer.A), np.zeros_like(layer.A)),
        "B": (np.zeros_like(layer.B), np.zeros_like(layer.B)),
    }
    loss = float("nan")
    for step in range(1, steps + 1):
        pred = layer.forward(x)
        diff = pred - y
        loss = float((diff**2).mean())
        grads = layer.backward(x, 2.0 * diff / diff.size)
        _adam_step({"A": layer.A, "B": layer.B}, grads, state, step, lr)
    return layer, loss


def mse(w: np.ndarray, x, y) -> float:
    return float(((x @ w.T - y) ** 2).mean())


def main() -> None:
    print("=== 1. 零初始化验证：训练开始前 LoRA 与基座是否完全一致 ===")
    w0, _, x_tr, y_tr, _, _ = make_task(rank=2)
    layer = LoRALinear(w0, r=2)
    base = x_tr @ w0.T
    lora_out = layer.forward(x_tr)
    print(
        f"  基座输出 vs LoRA 输出：最大绝对误差 = {np.abs(base - lora_out).max():.2e}"
    )
    print("  （B 零初始化 ⇒ ΔW ≡ 0，这是 LoRA 稳定训练的前提）")

    print("\n=== 2. 参数量对比（d=k=24）===")
    print(f"{'r':>4}{'LoRA 可训练':>14}{'全参可训练':>14}{'占比':>10}")
    for r in (1, 2, 4, 8):
        n_lora = r * (24 + 24)
        print(f"{r:>4}{n_lora:>14}{24 * 24:>14}{n_lora / (24 * 24) * 100:>9.1f}%")

    for rank, title in (
        (2, "增量本身是秩 2（低秩假设成立）"),
        (None, "增量是满秩（低秩假设不成立）"),
    ):
        print(f"\n=== 3. 任务：{title} ===")
        w0, delta, x_tr, y_tr, x_te, y_te = make_task(rank=rank)
        print(f"  基座在测试集上的 MSE        {mse(w0, x_te, y_te):>10.5f}")
        print(f"  真实权重 W* 的 MSE（下限）    {mse(w0 + delta, x_te, y_te):>10.5f}")

        w_full, _ = train_full(w0, x_tr, y_tr)
        print(
            f"  全参微调   trainable=100%   test MSE {mse(w_full, x_te, y_te):>8.5f}"
            f"   ‖ΔW‖_F {np.linalg.norm(w_full - w0):>7.3f}"
        )
        for r in (1, 2, 4):
            layer, _ = train_lora(w0, x_tr, y_tr, r)
            n = layer.n_trainable()
            print(
                f"  LoRA r={r}   trainable={n / (24 * 24) * 100:>5.1f}%   "
                f"test MSE {mse(layer.effective_weight(), x_te, y_te):>8.5f}"
                f"   ‖ΔW‖_F {np.linalg.norm(layer.delta()):>7.3f}"
            )

    print("\n=== 4. 合并等价性验证 ===")
    w0, _, x_tr, y_tr, x_te, _ = make_task(rank=2)
    layer, _ = train_lora(w0, x_tr, y_tr, r=2)
    merged = layer.effective_weight()
    sep = layer.forward(x_te)
    comb = x_te @ merged.T
    print(f"  分离计算 vs 合并后 W'：最大绝对误差 = {np.abs(sep - comb).max():.2e}")
    print("  ⇒ 合并后结构与基座同构，推理零额外延迟（Adapter 做不到这点）")

    print("\n=== 结论 ===")
    print(
        "  1. 增量低秩时 r=2 的 LoRA 已追平全参微调，参数量只有 "
        f"{2 * 48 / (24 * 24) * 100:.1f}%；"
    )
    print(
        "     增量满秩时同样的 r 明显欠拟合——低秩假设是 LoRA 有效的前提，不是无条件成立。"
    )
    print("  2. B 零初始化让训练起点与基座逐位一致；合并后与分离计算完全相同。")
    print("  3. 真实模型里 ΔW 的奇异值衰减很快（内在维度假说），所以 r=8~64 就够用。")


if __name__ == "__main__":
    main()
