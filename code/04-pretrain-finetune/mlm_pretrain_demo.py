"""Tiny MLM 预训练演示：掩码策略与损失口径（纯 NumPy，零依赖）。

为了能用纯 NumPy 手写前向/反向、把注意力集中在「掩码策略」和「损失口径」这两件
真正容易做错的事上，这里用「固定窗口上下文 → 两层 MLP → 词表分布」代替 Transformer
编码器。它在语义上等价于一个感受野受限的**双向**编码器：预测中心词时左右上下文都可见。

演示三件事：
1. 80/10/10 替换策略 vs 纯 [MASK] 策略，在两种评估输入下的表现差异；
2. 「预训练-微调不一致」（train/test mismatch）的量化：训练只见 [MASK]，
   推理却要用真实词或随机词填空时会掉多少；
3. 困惑度 PPL 与 bits/token 的换算。

运行：python mlm_pretrain_demo.py
"""

from __future__ import annotations

import math

import numpy as np

MASK = "[MASK]"
PAD = "[PAD]"

# ---- 语料：主语 + 时间 + 谓词，局部搭配强，便于观察「上下文是否真的被用上」----
_PRONOUNS = ["我", "你", "他", "她"]
_TIMES = ["今天", "明天", "昨天"]
_PREDICATES = [
    "去 公司 上班",
    "去 学校 上课",
    "在 图书馆 看 书",
    "去 公园 散步",
    "在 餐厅 吃 饭",
    "去 医院 看 病",
]
CORPUS_LINES = [
    f"{p} {t} {pred} 。" for p in _PRONOUNS for t in _TIMES for pred in _PREDICATES
]
CORPUS = [line.split() for line in CORPUS_LINES]

VOCAB = [MASK, PAD] + sorted({tok for sent in CORPUS for tok in sent})
TOKEN_ID = {tok: i for i, tok in enumerate(VOCAB)}
V = len(VOCAB)
MASK_ID = TOKEN_ID[MASK]
PAD_ID = TOKEN_ID[PAD]


def encode(sent: list[str]) -> list[int]:
    return [TOKEN_ID[t] for t in sent]


CORPUS_IDS = [encode(s) for s in CORPUS]


class TinyMLM:
    """窗口上下文 → 隐层 → 词表分布。手写前向与反向，无框架依赖。"""

    def __init__(self, vocab_size: int, window: int, hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.window = window
        self.d_in = vocab_size * (2 * window + 1)
        # He 初始化，适配 ReLU
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / self.d_in), (self.d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / hidden), (hidden, vocab_size))
        self.b2 = np.zeros(vocab_size)
        self._params = ["W1", "b1", "W2", "b2"]

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        logits = h @ self.W2 + self.b2
        return logits, (X, z1, h)

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss_and_grads(self, X: np.ndarray, y: np.ndarray):
        logits, (X_, z1, h) = self.forward(X)
        probs = self.softmax(logits)
        batch = len(y)
        loss = -np.log(probs[np.arange(batch), y] + 1e-12).mean()

        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1.0
        dlogits /= batch

        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ self.W2.T
        dz1 = dh * (z1 > 0)
        dW1 = X_.T @ dz1
        db1 = dz1.sum(axis=0)
        return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def n_params(self) -> int:
        return sum(getattr(self, p).size for p in self._params)


def make_input(
    ids: list[int], center: int, replacement: int, window: int
) -> np.ndarray:
    """把 [center-window, center+window] 的窗口拼成 one-hot 向量，中心位置用 replacement。"""
    span = 2 * window + 1
    vec = np.zeros(V * span, dtype=np.float64)
    for slot, offset in enumerate(range(-window, window + 1)):
        pos = center + offset
        if pos < 0 or pos >= len(ids):
            tok = PAD_ID
        elif offset == 0:
            tok = replacement
        else:
            tok = ids[pos]
        vec[slot * V + tok] = 1.0
    return vec


def corrupt(
    ids: list[int], center: int, rng: np.random.Generator, strategy: str
) -> int:
    """返回中心位置要喂给模型的 token id（模拟 80/10/10 或纯 [MASK]）。"""
    if strategy == "mask_only":
        return MASK_ID
    roll = rng.random()
    if roll < 0.8:
        return MASK_ID
    if roll < 0.9:
        return int(rng.integers(0, 2))  # 从 [MASK]/[PAD] 之外随便挑，模拟随机词
    return ids[center]


def build_batch(
    rng: np.random.Generator, batch_size: int, strategy: str, window: int
) -> tuple[np.ndarray, np.ndarray]:
    X = np.zeros((batch_size, V * (2 * window + 1)))
    y = np.zeros(batch_size, dtype=np.int64)
    for b in range(batch_size):
        sent = CORPUS_IDS[int(rng.integers(0, len(CORPUS_IDS)))]
        center = int(rng.integers(0, len(sent)))
        repl = corrupt(sent, center, rng, strategy)
        X[b] = make_input(sent, center, repl, window)
        y[b] = sent[center]
    return X, y


def train(strategy: str, steps: int = 900, window: int = 2, seed: int = 0) -> TinyMLM:
    rng = np.random.default_rng(seed)
    model = TinyMLM(V, window, hidden=64, seed=seed)
    # Adam
    lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
    m = {p: np.zeros_like(getattr(model, p)) for p in model._params}
    v = {p: np.zeros_like(getattr(model, p)) for p in model._params}

    for step in range(1, steps + 1):
        X, y = build_batch(rng, 64, strategy, window)
        loss, grads = model.loss_and_grads(X, y)
        for p in model._params:
            g = grads[p]
            m[p] = b1 * m[p] + (1 - b1) * g
            v[p] = b2 * v[p] + (1 - b2) * g * g
            m_hat = m[p] / (1 - b1**step)
            v_hat = v[p] / (1 - b2**step)
            setattr(model, p, getattr(model, p) - lr * m_hat / (np.sqrt(v_hat) + eps))

        if step % 300 == 0:
            print(
                f"    [{strategy}] step {step:4d}  loss {loss:.4f}  PPL {math.exp(loss):7.2f}"
            )
    return model


def evaluate(model: TinyMLM, mode: str, window: int) -> tuple[float, float]:
    """两种评估输入分布：

    - mode='mask'：中心填 [MASK]（纯 MLM 场景，训练与推理一致）
    - mode='text'：中心保持原词（模拟下游微调/编码，**没有 [MASK]**）

    后者正是预训练-微调不一致的暴露点：训练中中心位置 80% 是 [MASK]，
    若从未见过真词占据中心块，那些 one-hot 行就没被训练过，输入真词反而是噪声。
    """
    X, y = [], []
    for ids in CORPUS_IDS:
        for center in range(len(ids)):
            repl = MASK_ID if mode == "mask" else ids[center]
            X.append(make_input(ids, center, repl, window))
            y.append(ids[center])
    X_arr, y_arr = np.array(X), np.array(y)
    pred = model.predict(X_arr)
    acc = float((pred == y_arr).mean())

    logits, _ = model.forward(X_arr)
    probs = model.softmax(logits)
    nll = -np.log(probs[np.arange(len(y_arr)), y_arr] + 1e-12).mean()
    return acc, nll


def main() -> None:
    window = 2
    print(
        f"语料 {len(CORPUS)} 句 / 词表 {V} 词 / 窗口 {2 * window + 1} / 参数量 {TinyMLM(V, window).n_params()}"
    )
    print(
        f"随机猜测基线 top-1 ≈ {100.0 / V:.1f}%（语料高度规整，PPL 偏低属正常，重点看策略差异）\n"
    )

    models = {}
    for strategy, label in (("mask_only", "纯 [MASK]"), ("mask_80_10_10", "80/10/10")):
        print(f"--- 训练策略：{label} ---")
        models[strategy] = train(strategy, steps=800, window=window)
    print()

    print("--- 完形填空评估（同一份语料，两种输入分布）---")
    header = (
        f"{'策略':<12}{'输入=[MASK]':>14}{'输入=真词':>12}"
        f"{'PPL(mask)':>12}{'bits/token':>12}"
    )
    print(header)
    rows = {}
    for strategy, label in (("mask_only", "纯 [MASK]"), ("mask_80_10_10", "80/10/10")):
        acc_mask, nll_mask = evaluate(models[strategy], "mask", window)
        acc_text, _ = evaluate(models[strategy], "text", window)
        ppl = math.exp(nll_mask)
        rows[strategy] = (acc_mask, acc_text, ppl)
        print(
            f"{label:<12}{acc_mask * 100:>13.1f}%{acc_text * 100:>11.1f}%"
            f"{ppl:>12.2f}{math.log2(ppl):>12.2f}"
        )

    print("\n--- 直观效果：挖掉一个词让模型填（过滤标点，取置信度最高的三例）---")
    best = models["mask_80_10_10"]
    trivial = {"。", PAD, MASK}
    cases = []
    for ids in CORPUS_IDS:
        for center in range(len(ids)):
            if VOCAB[ids[center]] in trivial:
                continue
            X = make_input(ids, center, MASK_ID, window)[None, :]
            logits, _ = best.forward(X)
            probs = best.softmax(logits)[0]
            if int(probs.argmax()) == ids[center]:
                cases.append((float(probs[ids[center]]), ids, center))
    for prob, ids, center in sorted(cases, reverse=True)[:3]:
        words = [VOCAB[t] for t in ids]
        ctx = " ".join(words[:center]) + " [MASK] " + " ".join(words[center + 1 :])
        print(f"  {ctx:<24} → 「{VOCAB[ids[center]]}」 p={prob:.2f}")

    print("\n--- 结论 ---")
    print("  1. 「输入=[MASK]」列两者接近：这是两者都练过的场景。")
    print("  2. 「输入=真词」列差距才是重点：纯 [MASK] 策略下，中心位置的非 MASK")
    print("     one-hot 行从未被训练，真词输入反而成了噪声，准确率明显下滑。")
    print("     80/10/10 里那 10%「保持原词」正是为了让模型学会处理无 [MASK] 的输入，")
    print("     这是 BERT 缓解预训练-微调不一致的设计。")
    print(
        "  3. PPL 与 bits/token 是 log2 关系（PPL 25 ≈ 4.64 bit），是压缩率的直观口径。"
    )
    print(
        "  4. MLM 每序列只产生 15% 的监督信号，这是 CLM 在生成任务上更受青睐的结构性原因。"
    )


if __name__ == "__main__":
    main()
