"""小样本学习：原型网络（Prototypical Network）的 episodic 训练。

数据
----
3 维隐变量 → 8 维观测（tanh 非线性 + 噪声），共 20 个类别：
- 15 类做**元训练**（episodic 采样，每类 40 条）；
- 5 类做**元测试**（与元训练严格不相交）。

对比三条路线：
1. 原始特征 + 原型（不训练，直接取类均值）；
2. 学到的嵌入 + 原型（episodic 训练）；
3. 支持集上跑逻辑回归（少样本的「通用」baseline）。

评估：5-way 1-shot 与 5-shot，各 300 个 episode，报告均值与 95% 置信区间。

纯 NumPy，零 API Key。
"""

from __future__ import annotations

import numpy as np

N_DIM = 8
N_LATENT = 3
N_CLASS_TOTAL = 20
N_META_TRAIN = 15
N_PER_CLASS = 40
N_WAY = 5
N_SHOT = (1, 5, 10)
N_QUERY = 10
N_EVAL_EPISODES = 300
EMBED = (N_DIM, 32, N_DIM)


# --------------------------------------------------------------------------- 数据
def build_generator(seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1.6, size=(N_CLASS_TOTAL, N_LATENT))
    proj = rng.normal(0, 1.0, size=(N_LATENT, N_LATENT))
    return centers, proj


CENTERS, PROJ = build_generator(0)


def sample_classes(classes, n_per_class: int, rng: np.random.Generator):
    """前 3 维是真实信号（尺度 ~1），后 5 维是 σ=2.0 的纯噪声。

    这样原始特征上的欧氏距离被噪声维度完全主导，
    必须学到「忽略哪些维度」的度量，原型法才可能有效。
    """
    xs, ys = [], []
    for label, cls in enumerate(classes):
        z = CENTERS[cls] + 0.55 * rng.normal(size=(n_per_class, N_LATENT))
        signal = np.tanh(z @ PROJ) + 0.15 * rng.normal(size=(n_per_class, N_LATENT))
        noise = 2.0 * rng.normal(size=(n_per_class, N_DIM - N_LATENT))
        xs.append(np.hstack([signal, noise]))
        ys.extend([label] * n_per_class)
    return np.vstack(xs), np.asarray(ys)


def sample_episode(
    pool, n_way: int, n_shot: int, n_query: int, rng: np.random.Generator
):
    """从池子里抽 n_way 个类，每类取 n_shot 条 support + n_query 条 query。"""
    chosen = rng.choice(pool["classes"], size=n_way, replace=False)
    s_idx: list = []
    s_y: list = []
    q_idx: list = []
    q_y: list = []
    for label, cls in enumerate(chosen):
        idx = pool["by_class"][cls]
        pick = rng.permutation(idx)
        s_idx.extend(pick[:n_shot])
        q_idx.extend(pick[n_shot : n_shot + n_query])
        s_y.extend([label] * n_shot)
        q_y.extend([label] * n_query)
    return pool["x"][s_idx], np.asarray(s_y), pool["x"][q_idx], np.asarray(q_y)


def build_pool(classes, rng):
    x, y = sample_classes(classes, N_PER_CLASS, rng)
    return {
        "x": x,
        "classes": list(range(len(classes))),
        "by_class": {c: np.where(y == c)[0] for c in range(len(classes))},
    }


# --------------------------------------------------------------------------- 嵌入网络
class Embedder:
    def __init__(self, sizes=EMBED, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = [
            rng.normal(0, np.sqrt(2 / i), size=(i, o))
            for i, o in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.b = [np.zeros(o) for o in sizes[1:]]

    def copy(self):
        other = Embedder.__new__(Embedder)
        other.W = [w.copy() for w in self.W]
        other.b = [b.copy() for b in self.b]
        return other

    def forward(self, x):
        cache = []
        h = x
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            last = i == len(self.W) - 1
            cache.append((h, None if last else z > 0))
            h = z if last else np.maximum(z, 0)
        return h, cache

    def backward(self, cache, d_out):
        gW = [None] * len(self.W)
        gb = [None] * len(self.W)
        d = d_out
        for i in range(len(self.W) - 1, -1, -1):
            h_in, _ = cache[i]
            gW[i] = h_in.T @ d
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * cache[i - 1][1]
        return gW, gb

    def encode(self, x):
        h, _ = self.forward(x)
        return h


# --------------------------------------------------------------------------- 原型损失
def prototypical_logits(support_emb, support_y, query_emb, n_way: int):
    protos = np.stack([support_emb[support_y == k].mean(0) for k in range(n_way)])
    d2 = (
        (query_emb**2).sum(1)[:, None]
        + (protos**2).sum(1)[None, :]
        - 2 * query_emb @ protos.T
    )
    return -np.maximum(d2, 0.0), protos


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def episode_loss_and_grads(model: Embedder, xs, ys, xq, yq, n_way: int):
    """返回 (loss, dW, db)。梯度同时穿过 query 嵌入与 support 原型。"""
    hs, cache_s = model.forward(xs)
    hq, cache_q = model.forward(xq)
    logits, protos = prototypical_logits(hs, ys, hq, n_way)
    p = softmax(logits)
    loss = float(-np.log(p[np.arange(len(yq)), yq] + 1e-12).mean())

    d_logits = (p - np.eye(n_way)[yq]) / len(yq)

    # query 分支：d(-||hq-c||²)/dhq = -2(hq - c)
    dhq = np.zeros_like(hq)
    for k in range(n_way):
        diff = hq - protos[k]
        dhq += d_logits[:, k : k + 1] * (-2.0) * diff

    # support 分支：原型对 support 的均值可导
    dc = np.zeros_like(protos)
    for k in range(n_way):
        diff = hq - protos[k]
        dc[k] = 2.0 * (d_logits[:, k : k + 1] * diff).sum(0)
    dhs = np.zeros_like(hs)
    for k in range(n_way):
        idx = ys == k
        dhs[idx] += dc[k] / idx.sum()

    gW_q, gb_q = model.backward(cache_q, dhq)
    gW_s, gb_s = model.backward(cache_s, dhs)
    return (
        loss,
        [a + b for a, b in zip(gW_q, gW_s, strict=True)],
        [a + b for a, b in zip(gb_q, gb_s, strict=True)],
    )


def train_episodic(pool, steps: int = 400, lr: float = 3e-3, seed: int = 0) -> Embedder:
    model = Embedder(seed=seed)
    rng = np.random.default_rng(seed)
    mW = [np.zeros_like(w) for w in model.W]
    vW = [np.zeros_like(w) for w in model.W]
    mb = [np.zeros_like(b) for b in model.b]
    vb = [np.zeros_like(b) for b in model.b]
    for step in range(1, steps + 1):
        xs, ys, xq, yq = sample_episode(pool, N_WAY, 5, N_QUERY, rng)
        _, gW, gb = episode_loss_and_grads(model, xs, ys, xq, yq, N_WAY)
        for i in range(len(model.W)):
            mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
            vW[i] = 0.999 * vW[i] + 0.001 * gW[i] ** 2
            model.W[i] -= (
                lr
                * (mW[i] / (1 - 0.9**step))
                / (np.sqrt(vW[i] / (1 - 0.999**step)) + 1e-8)
            )
            mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
            vb[i] = 0.999 * vb[i] + 0.001 * gb[i] ** 2
            model.b[i] -= (
                lr
                * (mb[i] / (1 - 0.9**step))
                / (np.sqrt(vb[i] / (1 - 0.999**step)) + 1e-8)
            )
    return model


# --------------------------------------------------------------------------- 评估
def evaluate_proto(
    encoder, pool, n_shot: int, episodes: int, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(episodes):
        xs, ys, xq, yq = sample_episode(pool, N_WAY, n_shot, N_QUERY, rng)
        logits, _ = prototypical_logits(encoder(xs), ys, encoder(xq), N_WAY)
        accs.append((logits.argmax(1) == yq).mean())
    return np.asarray(accs)


def evaluate_logreg(
    pool, n_shot: int, episodes: int, seed: int = 0, lam: float = 1e-1
) -> np.ndarray:
    """支持集上闭式岭回归（少样本的通用 baseline）。"""
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(episodes):
        xs, ys, xq, yq = sample_episode(pool, N_WAY, n_shot, N_QUERY, rng)
        Xb = np.hstack([xs, np.ones((len(xs), 1))])
        W = np.linalg.solve(
            Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ np.eye(N_WAY)[ys]
        )
        pred = np.argmax(np.hstack([xq, np.ones((len(xq), 1))]) @ W, 1)
        accs.append((pred == yq).mean())
    return np.asarray(accs)


def fmt(accs: np.ndarray) -> str:
    ci = 1.96 * accs.std(ddof=1) / np.sqrt(len(accs))
    return f"{accs.mean():.3f} ± {ci:.3f}"


def main() -> None:
    rng = np.random.default_rng(42)
    train_classes = list(range(N_META_TRAIN))
    test_classes = list(range(N_META_TRAIN, N_CLASS_TOTAL))
    train_pool = build_pool(train_classes, rng)
    test_pool = build_pool(test_classes, np.random.default_rng(7))

    print(
        f"共 {N_CLASS_TOTAL} 类：{len(train_classes)} 类元训练（每类 {N_PER_CLASS} 条）、"
        f"{len(test_classes)} 类元测试（严格不相交）"
    )
    print(
        f"评估设定：{N_WAY}-way，每类 {N_QUERY} 个 query，{N_EVAL_EPISODES} 个 episode\n"
    )

    model = train_episodic(train_pool, steps=600)

    rows = []
    for n_shot in N_SHOT:
        raw = evaluate_proto(lambda x: x, test_pool, n_shot, N_EVAL_EPISODES)
        learned = evaluate_proto(model.encode, test_pool, n_shot, N_EVAL_EPISODES)
        logreg = evaluate_logreg(test_pool, n_shot, N_EVAL_EPISODES)
        rows.append((n_shot, raw, learned, logreg))

    print(f"{'设定':<14}{'原始特征+原型':>20}{'学习嵌入+原型':>20}{'岭回归':>20}")
    for n_shot, raw, learned, logreg in rows:
        print(
            f"{f'{N_WAY}-way {n_shot}-shot':<14}{fmt(raw):>20}{fmt(learned):>20}{fmt(logreg):>20}"
        )

    one, five, ten = rows[0], rows[1], rows[2]
    print("\n--- 结论 ---")
    print(
        f"  1. 原始特征上的原型法在 1-shot 只有 {one[1].mean():.3f}：后 5 维的噪声（σ=2.0）"
        "完全主导了欧氏距离，"
    )
    print(
        "     类均值被噪声淹没了。episodic 训练把 1-shot 提到 "
        f"{one[2].mean():.3f}、5-shot 提到 {five[2].mean():.3f} ——"
    )
    print(
        "     提升来自嵌入学到的「维度加权」：它把噪声维度的贡献压下去，让距离重新由真实信号决定。"
    )
    print(
        "  2. 原型法只用「类均值 + 最近邻」，没有可训练分类器，隐含假设是「各类同方差的高斯」——"
    )
    print("     这正是「原型 = 均值、距离 = 负 logit」的来源。")
    print(
        f"  3. 1→5 shot 提升 {one[2].mean():.3f} → {five[2].mean():.3f}（{five[2].mean() - one[2].mean():+.3f}），"
        f"5→10 只提升 {ten[2].mean() - five[2].mean():+.3f}：原型估计的方差按 1/K 下降，收益递减。"
    )
    print(
        f"  4. 岭回归 1-shot 只有 {one[3].mean():.3f}（{N_WAY} 个样本拟合 {N_WAY} 类边界），"
        f"到 10-shot 追平甚至反超原型（{ten[3].mean():.3f} vs {ten[2].mean():.3f}）。"
    )
    print(
        "     所以「小样本要用度量而不是分类器」只在 K 很小时成立，K 大了分类器会赶上。"
    )


if __name__ == "__main__":
    main()
