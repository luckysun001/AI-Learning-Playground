"""
正弦位置编码：从零实现 + 相对位置线性关系验证
---------------------------------------------
对应文档：docs/transformer/positional-encoding.md
对应伪代码：pseudocode/transformer/positional_encoding.md

运行：python positional_encoding_demo.py
依赖：numpy
"""

import numpy as np


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """生成正弦位置编码矩阵，形状 (seq_len, d_model)。"""
    positions = np.arange(seq_len)[:, None]  # (n, 1)
    dims = np.arange(d_model)[None, :]  # (1, d)
    # 偶数维用 sin，奇数维用 cos；指数项 10000^(2i/d)
    angle_rates = 1.0 / np.power(10000.0, (2 * (dims // 2)) / d_model)
    angles = positions * angle_rates  # (n, d)
    pe = np.empty((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def relative_position_linearity(pe: np.ndarray, pos: int, offset: int) -> np.ndarray:
    """验证 PE(pos+offset) 可由 PE(pos) 线性变换得到（正弦编码的关键性质）。

    对每对 (sin, cos) 维度，存在 2x2 旋转矩阵 M 使 [sin(x+k), cos(x+k)] = M·[sin x, cos x]。
    """
    d_model = pe.shape[1]
    angle = 1.0 / np.power(10000.0, (2 * (np.arange(d_model) // 2)) / d_model)
    k_angle = offset * angle
    # 构造块对角旋转矩阵
    M = np.zeros((d_model, d_model))
    for i in range(d_model):
        if i % 2 == 0:  # sin 行
            M[i, i] = np.cos(k_angle[i])
            M[i, i + 1] = np.sin(k_angle[i])
        else:  # cos 行
            M[i, i - 1] = -np.sin(k_angle[i])
            M[i, i] = np.cos(k_angle[i])
    predicted = M @ pe[pos]
    actual = pe[pos + offset]
    return np.abs(predicted - actual)


def demo() -> None:
    seq_len, d_model = 8, 16
    pe = sinusoidal_positional_encoding(seq_len, d_model)
    print(f"位置编码矩阵形状: {pe.shape} (seq_len={seq_len}, d_model={d_model})")
    print("\n前 3 个位置的前 8 维:\n", np.round(pe[:3, :8], 3))

    print("\n不同位置的编码范数（应相近）:")
    print(np.round(np.linalg.norm(pe, axis=1), 4))

    err = relative_position_linearity(pe, pos=2, offset=3)
    print(f"\n相对位置线性关系验证（PE[5] vs 旋转 PE[2]）最大误差: {err.max():.2e}")
    print("→ 误差接近 0 说明模型容易学到相对位置信息。")


if __name__ == "__main__":
    demo()
