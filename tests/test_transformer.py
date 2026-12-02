"""Transformer 模块（自注意力 / 多头 / 位置编码）基线测试。"""

import attention_from_scratch as att
import numpy as np
import positional_encoding_demo as pe
import pytest


class TestSoftmax:
    def test_sums_to_one(self):
        x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        out = att.softmax(x)
        assert np.allclose(out.sum(axis=1), 1.0)

    def test_stable_no_nan(self):
        x = np.array([[1000.0, 1000.0]])
        assert np.all(np.isfinite(att.softmax(x)))


class TestAttention:
    def test_output_shape(self):
        Q = np.random.randn(4, 8)
        K = np.random.randn(4, 8)
        V = np.random.randn(4, 6)
        out, weights = att.scaled_dot_product_attention(Q, K, V)
        assert out.shape == (4, 6)
        assert weights.shape == (4, 4)
        assert np.allclose(weights.sum(axis=1), 1.0)

    def test_causal_mask_upper_triangle_is_zero(self):
        X = np.random.randn(5, 4)
        _, weights = att.scaled_dot_product_attention(X, X, X, causal=True)
        assert np.allclose(np.triu(weights, k=1), 0.0)

    def test_identical_inputs_attend_uniformly(self):
        # Q=K 全相同 → 分数相同 → 权重均匀
        X = np.ones((3, 4))
        _, weights = att.scaled_dot_product_attention(X, X, X)
        assert np.allclose(weights, 1 / 3)


class TestMultiHead:
    def test_shape(self):
        mha = att.MultiHeadAttention(d_model=8, n_heads=2)
        out = mha.forward(np.random.randn(3, 8))
        assert out.shape == (3, 8)
        assert len(mha.attention_weights) == 2

    def test_requires_divisible(self):
        with pytest.raises(AssertionError):
            att.MultiHeadAttention(d_model=10, n_heads=3)

    def test_causal_weights(self):
        mha = att.MultiHeadAttention(d_model=4, n_heads=2)
        mha.forward(np.random.randn(4, 4), causal=True)
        for w in mha.attention_weights:
            assert np.allclose(np.triu(w, k=1), 0.0)


class TestPositionalEncoding:
    def test_shape(self):
        matrix = pe.sinusoidal_positional_encoding(seq_len=6, d_model=8)
        assert matrix.shape == (6, 8)

    def test_even_odd_sin_cos(self):
        matrix = pe.sinusoidal_positional_encoding(seq_len=4, d_model=6)
        # 第 0 个位置的偶数维 sin(0)=0，奇数维 cos(0)=1
        assert np.allclose(matrix[0, 0::2], 0.0)
        assert np.allclose(matrix[0, 1::2], 1.0)

    def test_norms_equal(self):
        matrix = pe.sinusoidal_positional_encoding(seq_len=10, d_model=16)
        norms = np.linalg.norm(matrix, axis=1)
        assert np.allclose(norms, norms[0])

    def test_relative_position_linearity(self):
        matrix = pe.sinusoidal_positional_encoding(seq_len=12, d_model=16)
        error = pe.relative_position_linearity(matrix, pos=2, offset=3)
        assert np.max(error) < 1e-9
