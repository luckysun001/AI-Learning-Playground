"""SFT 损失掩码实验：只在回答上算 loss vs 对整段算 loss（纯 NumPy，零依赖）。

模型是固定窗口（w=4）的 next-token 预测器：前 4 个 token 的 one-hot 拼接 → 隐层 → 词表分布。
规模很小，但足以复现 SFT 里那个最高频的实现错误带来的后果。

三个观测维度：
1. **指令段的预测概率**：不 mask 时模型被推着「学会生成用户提问」→ 指令段 NLL 明显更低；
2. **生成时的复述倾向**：给新指令，看第一个生成 token 是否落回指令词表；
3. **回答段的准确率**：mask 版本应当更好（梯度全用在要学的地方）。

运行：python sft_loss_masking_demo.py
"""

from __future__ import annotations

import math

import numpy as np

PAD, I_OPEN, I_CLOSE, R_OPEN, R_CLOSE, EOS = (
    "<PAD>",
    "<I>",
    "</I>",
    "<R>",
    "</R>",
    "<EOS>",
)
INSTR_WORDS = [
    "查询",
    "翻译",
    "总结",
    "计算",
    "天气",
    "英文",
    "中文",
    "文字",
    "结果",
    "温度",
    "明天",
    "一下",
    "帮我",
    "请",
]
RESP_WORDS = [
    "今天",
    "明早",
    "晴",
    "雨",
    "二十五",
    "十八",
    "度",
    "好的",
    "已完成",
    "摘要",
    "如下",
    "等于",
    "四十二",
    "简短",
]

VOCAB = [PAD, I_OPEN, I_CLOSE, R_OPEN, R_CLOSE, EOS] + INSTR_WORDS + RESP_WORDS
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}
V = len(VOCAB)
PAD_ID = TOKEN_ID[PAD]
EOS_ID = TOKEN_ID[EOS]

# 关键约束：回答只由 RESP_WORDS 组成，指令只由 INSTR_WORDS 组成，两张表不相交。
# 这样「生成的首 token 是否落在指令词表」才能干净地反映「模型在复述用户的话」。
RESPONSES = {
    "查询 天气": "今天 晴 二十五 度",
    "查询 天气 明天": "明早 雨 十八 度",
    "翻译 英文": "好的 已完成",
    "翻译 中文": "好的 已完成",
    "总结 文字": "摘要 如下 简短",
    "计算 结果": "等于 四十二",
    "查询 温度": "今天 二十五 度",
    "翻译 一下 英文": "好的 已完成",
}
PREFIXES = ["", "帮我 ", "请 "]
WINDOW = 4


def build_dataset():
    """返回 [(token_ids, 回答起始下标)]，模板为 <I> instr </I> <R> resp <EOS>。"""
    data = []
    for prefix in PREFIXES:
        for inst, resp in RESPONSES.items():
            tokens = (
                [I_OPEN]
                + (prefix.strip().split() if prefix else [])
                + inst.split()
                + [I_CLOSE, R_OPEN]
            )
            resp_start = len(tokens)
            tokens += resp.split() + [EOS]
            data.append(([TOKEN_ID[t] for t in tokens], resp_start))
    return data


DATASET = build_dataset()
TOTAL_POSITIONS = sum(
    len(ids) - 1 for ids, _ in DATASET
)  # 每个样本可产生 len-1 个预测位置


def encode_context(ids: list[int], end: int) -> np.ndarray:
    """取 [end-WINDOW, end) 的 token，左侧不足用 PAD 补齐，返回 one-hot 拼接向量。"""
    vec = np.zeros(V * WINDOW)
    for slot in range(WINDOW):
        pos = end - WINDOW + slot
        tok = ids[pos] if 0 <= pos < end else PAD_ID
        vec[slot * V + tok] = 1.0
    return vec


def build_pairs(mask_prompt: bool):
    """构造 (context, next_token) 对；mask_prompt=True 时丢掉指令段的位置。"""
    X, y = [], []
    for ids, resp_start in DATASET:
        for end in range(1, len(ids)):
            if mask_prompt and end < resp_start:
                continue
            X.append(encode_context(ids, end))
            y.append(ids[end])
    return np.array(X), np.array(y)


class NextTokenMLP:
    def __init__(self, hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.d_in = V * WINDOW
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / self.d_in), (self.d_in, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / hidden), (hidden, V))
        self.b2 = np.zeros(V)
        self._params = ["W1", "b1", "W2", "b2"]

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        return h @ self.W2 + self.b2, (X, z1, h)

    @staticmethod
    def softmax(logits):
        z = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss_and_grads(self, X, y):
        logits, (X_, z1, h) = self.forward(X)
        probs = self.softmax(logits)
        batch = len(y)
        loss = -np.log(probs[np.arange(batch), y] + 1e-12).mean()
        dlogits = probs.copy()
        dlogits[np.arange(batch), y] -= 1.0
        dlogits /= batch
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dz1 = (dlogits @ self.W2.T) * (z1 > 0)
        return loss, {"W1": X_.T @ dz1, "b1": dz1.sum(axis=0), "W2": dW2, "b2": db2}

    def probs(self, X):
        logits, _ = self.forward(X)
        return self.softmax(logits)


def train(mask_prompt: bool, steps: int = 300, seed: int = 0) -> NextTokenMLP:
    X, y = build_pairs(mask_prompt)
    rng = np.random.default_rng(seed)
    model = NextTokenMLP(seed=seed)
    lr, beta1, beta2, eps = 0.01, 0.9, 0.999, 1e-8
    m = {p: np.zeros_like(getattr(model, p)) for p in model._params}
    v = {p: np.zeros_like(getattr(model, p)) for p in model._params}

    for step in range(1, steps + 1):
        idx = rng.integers(0, len(y), 64)
        loss, grads = model.loss_and_grads(X[idx], y[idx])
        for p in model._params:
            g = grads[p]
            m[p] = beta1 * m[p] + (1 - beta1) * g
            v[p] = beta2 * v[p] + (1 - beta2) * g * g
            m_hat = m[p] / (1 - beta1**step)
            v_hat = v[p] / (1 - beta2**step)
            setattr(model, p, getattr(model, p) - lr * m_hat / (np.sqrt(v_hat) + eps))

    tag = "mask" if mask_prompt else "full"
    print(
        f"    [{tag}] 训练对 {len(y)} 个，占全部 {TOTAL_POSITIONS} 个位置的 "
        f"{len(y) / TOTAL_POSITIONS:.0%}"
    )
    return model


def prompt_nll(model: NextTokenMLP) -> float:
    """模型在指令段的平均负对数似然：越低说明它越会「预测指令」。"""
    vals = []
    for ids, resp_start in DATASET:
        for end in range(1, resp_start):
            p = model.probs(encode_context(ids, end)[None, :])[0]
            vals.append(-math.log(p[ids[end]] + 1e-12))
    return float(np.mean(vals))


def prompt_accuracy(model: NextTokenMLP) -> float:
    """指令段 top-1 准确率：模型能多准地「猜出用户下一句要说什么」。"""
    correct = total = 0
    for ids, resp_start in DATASET:
        for end in range(1, resp_start):
            p = model.probs(encode_context(ids, end)[None, :])[0]
            correct += int(p.argmax() == ids[end])
            total += 1
    return correct / total


def response_accuracy(model: NextTokenMLP) -> float:
    X, y = build_pairs(mask_prompt=True)
    return float((model.probs(X).argmax(axis=1) == y).mean())


def generate(model: NextTokenMLP, inst: str, max_new: int = 6) -> list[str]:
    tokens: list[str] = [I_OPEN] + inst.split() + [I_CLOSE, R_OPEN]
    ids: list[int] = [TOKEN_ID[t] for t in tokens]
    out: list[str] = []
    for _ in range(max_new):
        p = model.probs(encode_context(ids, len(ids))[None, :])[0]
        nxt = int(p.argmax())
        if nxt == EOS_ID:
            break
        out.append(VOCAB[nxt])
        ids.append(nxt)
    return out


def main() -> None:
    print(
        f"语料 {len(DATASET)} 条 / 词表 {V} / 窗口 {WINDOW} / 参数量 {NextTokenMLP().W1.size + V * 64 + V + 64}"
    )
    print(
        f"指令词 {len(INSTR_WORDS)} 个，回答词 {len(RESP_WORDS)} 个（词表不重叠，便于判断「复述」）\n"
    )

    models = {}
    for flag, label in (
        (True, "只在回答上算 loss（正确做法）"),
        (False, "对整段算 loss"),
    ):
        print(f"--- 训练：{label} ---")
        models[flag] = train(mask_prompt=flag)

    print("\n--- 最终对比 ---")
    print(f"{'配置':<24}{'指令段 NLL':>12}{'指令段 top-1':>14}{'回答段 top-1':>14}")
    for flag, label in ((True, "mask（只在回答上）"), (False, "full（对整段）")):
        m = models[flag]
        print(
            f"{label:<24}{prompt_nll(m):>12.3f}{prompt_accuracy(m) * 100:>13.1f}%"
            f"{response_accuracy(m) * 100:>13.1f}%"
        )

    print("\n--- 生成样例（提示词：<I> 查询 天气 </I> <R>）---")
    for flag, label in ((True, "mask"), (False, "full")):
        gen = generate(models[flag], "查询 天气")
        print(f"  {label:<6}→ {' '.join(gen) if gen else '(空)'}")

    print("\n--- 结论 ---")
    print(
        "  1. 指令段 top-1 是最直接的证据：full 版本能高准确率地预测用户接下来要打的字，"
    )
    print(
        "     说明它把「生成提问」也当成了学习目标——这正是 SFT 必须 mask 掉 prompt 的原因。"
    )
    print(
        "  2. 回答段 top-1 都是 100%：这个玩具模型的容量远超任务，两个目标能同时塞下。"
    )
    print("     真实场景里容量与数据受限，未 mask 的梯度会直接挤占回答段的学习预算。")
    print("  3. 这里不报「复述指令率」：本实验的词表刻意不相交（指令词 vs 回答词），")
    print("     模型不会跨表生成，所以行为层面的复述不会出现。真实模型的症状更微妙——")
    print("     自问自答、语气漂移、或先复述再回答，需要真实规模才能观察到。")
    print(
        "  4. 无论指标如何，自检口诀不变：第一个非 -100 的 label 必须是回答的第一个 token。"
    )


if __name__ == "__main__":
    main()
