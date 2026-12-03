"""域对抗适应（DANN）：手写梯度反转层，让特征「分不出域」。

数据构造
--------
10 维输入：
- 前 4 维是**真实信号**，两个域的分布完全一致（类别由 (z0,z1) 的象限决定）；
- 后 6 维是**捷径（shortcut）**：源域里它们与类别强相关（2.5×one-hot），
  目标域里这种相关性被打散并整体平移 +3。

于是源域模型会走捷径拿到接近 100% 的源域准确率，但在目标域上暴跌到随机水平。
DANN 用一个域判别器 + 梯度反转层迫使特征忽略这 6 维，被迫改用前 4 维。

对照：
1. 只训练分类器（源域监督）；
2. DANN（分类 + 对抗）；
3. 消融：把后 6 维置零后再测 —— 直接看出模型有多依赖捷径。

纯 NumPy，零 API Key。
"""

from __future__ import annotations

import numpy as np

N_DIM = 10
N_SIGNAL = 4
N_CLASS = 4
N_SOURCE = 2000
N_TARGET = 2000
HIDDEN = (32, 16)


# --------------------------------------------------------------------------- 数据
def sample_domain(n: int, domain: str, rng: np.random.Generator):
    z = rng.normal(size=(n, 2))
    x = np.zeros((n, N_DIM))
    x[:, 0:2] = z + 0.35 * rng.normal(size=(n, 2))
    x[:, 2:4] = 0.8 * rng.normal(size=(n, 2))  # 与标签无关的噪声维
    y = 2 * (z[:, 0] > 0).astype(int) + (z[:, 1] > 0).astype(int)

    onehot = np.eye(N_CLASS)[y]
    shortcut = np.zeros((n, N_DIM - N_SIGNAL))
    if domain == "source":
        shortcut[:, 0:4] = 2.5 * onehot + 0.3 * rng.normal(size=(n, 4))
        shortcut[:, 4:6] = 0.5 * rng.normal(size=(n, 2))
    else:
        # 相关性被打散：标签换成与 y 无关的随机类别，且整体平移
        fake = np.eye(N_CLASS)[rng.integers(0, N_CLASS, size=n)]
        shortcut[:, 0:4] = 2.5 * fake + 3.0 + 0.3 * rng.normal(size=(n, 4))
        shortcut[:, 4:6] = 3.0 + 0.5 * rng.normal(size=(n, 2))
    x[:, N_SIGNAL:] = shortcut
    return x, y


# --------------------------------------------------------------------------- 模型
class DomainAdversarialNet:
    """x → 32 → 16 → {4 类标签头, 2 类域判别头}，手写反向（含 GRL）。"""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        h1, h2 = HIDDEN
        self.W1 = rng.normal(0, np.sqrt(2 / N_DIM), size=(N_DIM, h1))
        self.b1 = np.zeros(h1)
        self.W2 = rng.normal(0, np.sqrt(2 / h1), size=(h1, h2))
        self.b2 = np.zeros(h2)
        self.Wy = rng.normal(0, np.sqrt(2 / h2), size=(h2, N_CLASS))
        self.by = np.zeros(N_CLASS)
        self.Wd = rng.normal(0, np.sqrt(2 / h2), size=(h2, 2))
        self.bd = np.zeros(2)

    # ---- 前向 ----
    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        h1 = np.maximum(z1, 0)
        z2 = h1 @ self.W2 + self.b2
        h2 = np.maximum(z2, 0)
        logits_y = h2 @ self.Wy + self.by
        logits_d = h2 @ self.Wd + self.bd
        cache = (x, z1, h1, z2, h2)
        return logits_y, logits_d, cache

    # ---- 反向 ----
    def backward(self, cache, d_logits_y, d_logits_d, lam_reverse: float = 0.0):
        """lam_reverse>0 时启用 GRL：域判别头照常更新，只有流向特征的梯度取负。"""
        x, z1, h1, z2, h2 = cache
        self.dWy = h2.T @ d_logits_y
        self.dby = d_logits_y.sum(0)
        self.dWd = h2.T @ d_logits_d
        self.dbd = d_logits_d.sum(0)

        dh2 = d_logits_y @ self.Wy.T - lam_reverse * (d_logits_d @ self.Wd.T)
        dz2 = dh2 * (z2 > 0)
        self.dW2 = h1.T @ dz2
        self.db2 = dz2.sum(0)

        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (z1 > 0)
        self.dW1 = x.T @ dz1
        self.db1 = dz1.sum(0)

        self.dx = dz1 @ self.W1.T
        return self.dx

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits_y, _, _ = self.forward(x)
        return logits_y.argmax(1)

    def accuracy(self, x, y) -> float:
        return float((self.predict(x) == y).mean())


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def lambda_schedule(
    step: int, total: int, lam_max: float = 2.0, ramp_frac: float = 0.15
) -> float:
    """从 0 缓慢升到 lam_max：先让分类学好，再加大对抗压力。

    ramp_frac 控制爬升占总步数的比例：0.15 表示前 15% 的步数完成爬升，
    之后维持在 lam_max —— 爬升太快会让分类器还没学好特征就被压平。
    """
    p = min(1.0, step / max(1.0, total * ramp_frac))
    return lam_max * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)


# --------------------------------------------------------------------------- 训练
def train(
    model,
    x_s,
    y_s,
    x_t,
    use_dann: bool,
    steps: int = 4000,
    lr: float = 3e-3,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    params = ("W1", "b1", "W2", "b2", "Wy", "by", "Wd", "bd")
    m = {p: np.zeros_like(getattr(model, p)) for p in params}
    v = {p: np.zeros_like(getattr(model, p)) for p in params}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        idx_s = rng.integers(0, len(y_s), size=64)
        idx_t = rng.integers(0, len(x_t), size=64)
        xb = np.vstack([x_s[idx_s], x_t[idx_t]])
        yb = y_s[idx_s]
        domain = np.concatenate([np.zeros(len(idx_s)), np.ones(len(idx_t))]).astype(int)

        logits_y, logits_d, cache = model.forward(xb)
        n_s = len(idx_s)
        d_y = np.zeros_like(logits_y)
        d_y[:n_s] = (softmax(logits_y[:n_s]) - np.eye(N_CLASS)[yb]) / n_s

        if use_dann:
            d_d = (softmax(logits_d) - np.eye(2)[domain]) / len(domain)
            lam = lambda_schedule(step, steps)
        else:
            d_d = np.zeros_like(logits_d)  # 不训练域判别头时直接切断
            lam = 0.0

        model.backward(cache, d_y, d_d, lam_reverse=lam)
        grads = {p: getattr(model, f"d{p}") for p in params}

        for p in params:
            m[p] = beta1 * m[p] + (1 - beta1) * grads[p]
            v[p] = beta2 * v[p] + (1 - beta2) * grads[p] ** 2
            setattr(
                model,
                p,
                getattr(model, p)
                - lr
                * (m[p] / (1 - beta1**step))
                / (np.sqrt(v[p] / (1 - beta2**step)) + eps),
            )
    return model


# --------------------------------------------------------------------------- 诊断
def attribution(
    model: DomainAdversarialNet, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """按「真实类别」的损失对输入求梯度，看模型眼里的每个维度有多重要。"""
    logits_y, logits_d, cache = model.forward(x)
    d_y = (softmax(logits_y) - np.eye(N_CLASS)[y]) / len(y)
    dx = model.backward(cache, d_y, np.zeros_like(logits_d))
    return np.abs(dx).mean(0)


def main() -> None:
    x_s, y_s = sample_domain(N_SOURCE, "source", np.random.default_rng(0))
    x_t, y_t = sample_domain(N_TARGET, "target", np.random.default_rng(1))
    half = len(x_t) // 2
    x_tt, y_tt = x_t[half:], y_t[half:]
    x_tt_abl = x_tt.copy()
    x_tt_abl[:, N_SIGNAL:] = 0.0  # 把捷径维度置零

    print(
        f"{N_DIM} 维输入：前 {N_SIGNAL} 维真实信号（两域同分布），后 {N_DIM - N_SIGNAL} 维捷径（源域与类别强相关）"
    )
    print(f"源域 {N_SOURCE} 条有标签，目标域 {N_TARGET} 条无标签（一半留作测试）\n")

    results = {}
    for name, use_dann in (("仅分类器（无对抗）", False), ("DANN（GRL 对抗）", True)):
        model = DomainAdversarialNet(seed=0)
        train(model, x_s, y_s, x_t[:half], use_dann=use_dann)
        attr = attribution(model, x_tt, y_tt)
        share = attr[N_SIGNAL:].sum() / attr.sum()
        results[name] = {
            "源域": model.accuracy(x_s, y_s),
            "目标域": model.accuracy(x_tt, y_tt),
            "目标域（捷径置零）": model.accuracy(x_tt_abl, y_tt),
            "捷径维度梯度占比": share,
            "域判别准确率": _domain_acc(model, x_s, x_t[:half]),
        }

    # 上界：如果目标域有标签（监督域适应），同样的架构能到多少
    oracle = DomainAdversarialNet(seed=0)
    train(oracle, x_t[:half], y_t[:half], x_t[:half], use_dann=False, steps=2000)
    oracle_acc = oracle.accuracy(x_tt, y_tt)

    print(
        f"{'方案':<22}{'源域':>10}{'目标域':>10}{'捷径置零后':>12}{'捷径梯度占比':>14}{'域判别':>10}"
    )
    for name, r in results.items():
        print(
            f"{name:<22}{r['源域']:>10.3f}{r['目标域']:>10.3f}{r['目标域（捷径置零）']:>12.3f}"
            f"{r['捷径维度梯度占比']:>13.1%}{r['域判别准确率']:>10.3f}"
        )
    print(f"{'上界：目标域有监督':<22}{'—':>10}{oracle_acc:>10.3f}")

    plain, dann = results["仅分类器（无对抗）"], results["DANN（GRL 对抗）"]
    print("\n--- 结论 ---")
    print(
        f"  1. 源域模型在源域 {plain['源域']:.3f}，到目标域只剩 {plain['目标域']:.3f}"
        f"（随机水平 {1 / N_CLASS:.2f}）：它学的是捷径，不是类别本身。"
    )
    print(
        f"     把捷径维度置零后回到 {plain['目标域（捷径置零）']:.3f} —— 说明真实信号它其实也学到了一部分。"
    )
    print(
        f"  2. DANN 把捷径维度的梯度占比从 {plain['捷径维度梯度占比']:.0%} 压到 "
        f"{dann['捷径维度梯度占比']:.0%}，目标域准确率提到 {dann['目标域']:.3f}，"
    )
    print(
        f"     但离「目标域有监督」的 {oracle_acc:.3f} 还差得远 —— 对抗只做到了**部分**域不变。"
    )
    print(
        f"     域判别准确率停在 {dann['域判别准确率']:.2f}（不是 0.5），正是「只对齐了一半」的直接读数。"
    )
    print(
        "  3. 机制：域判别器发现后 6 维在目标域整体平移，于是「分不出域」的唯一出路是弱化它们；"
    )
    print(
        "     GRL 在反向时把流向特征的域梯度乘 -λ，特征提取器因此是在「最小化」域可分性。"
    )
    print("  4. 两个必须同时看的指标：域判别准确率掉到 0.5 且任务准确率也好才是成功；")
    print(
        "     域判别 0.5 而任务准确率也崩，是特征坍塌（λ 太大），这时要把 λ 调小或给判别器降容量。"
    )
    print("  5. 现实预期：DANN 在一篇论文里的典型增益是几个点，不是「一用就解决」。")
    print("     能补标一小批目标域数据，收益通常大得多（见上界那一行）。")


def _domain_acc(model: DomainAdversarialNet, x_s, x_t) -> float:
    _, logits_d, _ = model.forward(np.vstack([x_s, x_t]))
    pred = logits_d.argmax(1)
    truth = np.concatenate([np.zeros(len(x_s)), np.ones(len(x_t))]).astype(int)
    return float((pred == truth).mean())


if __name__ == "__main__":
    main()
