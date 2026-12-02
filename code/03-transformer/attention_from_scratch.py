"""
自注意力 / 多头注意力：从零实现（NumPy）
---------------------------------------
对应文档：docs/transformer/self-attention.md、multi-head-attention.md
对应伪代码：pseudocode/transformer/self_attention.md、multi_head_attention.md

运行：python attention_from_scratch.py
依赖：numpy（requirements-base.txt）
说明：只用矩阵运算实现核心算法，帮助理解 Q/K/V 与 softmax 权重；不训练参数。
"""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """数值稳定softmax：减去行最大值防止 exp 溢出。"""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = False,
) -> tuple:
    """缩放点积注意力。

    Args:
        Q: (n, d_k), K: (n, d_k), V: (n, d_v)
        causal: True 时加因果掩码（decoder 用，不能看未来）

    Returns:
        (output (n, d_v), weights (n, n))
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)  # (n, n)
    if causal:
        n = scores.shape[0]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


class MultiHeadAttention:
    """多头注意力（NumPy 实现，权重随机初始化用于演示）。"""

    def __init__(self, d_model: int, n_heads: int, seed: int = 42):
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        rng = np.random.default_rng(seed)
        # 每头独立的 Q/K/V 投影
        self.W_Q = rng.normal(0, 0.02, (n_heads, d_model, self.d_k))
        self.W_K = rng.normal(0, 0.02, (n_heads, d_model, self.d_k))
        self.W_V = rng.normal(0, 0.02, (n_heads, d_model, self.d_k))
        self.W_O = rng.normal(0, 0.02, (d_model, d_model))

    def forward(self, X: np.ndarray, causal: bool = False) -> np.ndarray:
        """输入 X: (n, d_model)，输出 (n, d_model)。"""
        heads = []
        self.attention_weights = []
        for h in range(self.n_heads):
            Q = X @ self.W_Q[h]
            K = X @ self.W_K[h]
            V = X @ self.W_V[h]
            out, weights = scaled_dot_product_attention(Q, K, V, causal=causal)
            heads.append(out)
            self.attention_weights.append(weights)
        concat = np.concatenate(heads, axis=-1)  # (n, d_model)
        return concat @ self.W_O


def demo() -> None:
    """语义演示：构造 4 个词向量，观察注意力权重。"""
    X = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # 词1
            [0.9, 0.1, 0.0, 0.0],  # 词2（与词1相似）
            [0.0, 0.0, 1.0, 0.0],  # 词3
            [0.0, 0.0, 0.1, 0.9],  # 词4
        ]
    )
    # 令 Q=K=V=X，直接观察输入间的相互关注
    out, weights = scaled_dot_product_attention(X, X, X)
    print("输入 (4, 4):\n", X)
    print("\n注意力权重 (4, 4)，每行和为 1:\n", np.round(weights, 3))
    print("\n输出 (4, 4):\n", np.round(out, 3))

    mha = MultiHeadAttention(d_model=4, n_heads=2)
    mha_out = mha.forward(X)
    print("\n多头注意力输出形状:", mha_out.shape)
    print("多头输出:\n", np.round(mha_out, 3))

    # 因果掩码演示：上三角（未来位置）权重应为 0
    _, causal_weights = scaled_dot_product_attention(X, X, X, causal=True)
    print("\n因果掩码后的权重（上三角应为 0）:\n", np.round(causal_weights, 3))


if __name__ == "__main__":
    demo()
