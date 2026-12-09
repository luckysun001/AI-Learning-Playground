"""
NumPy 从零实现卷积网络：im2col / 卷积反向 / 最大池化 / TinyCNN
------------------------------------------------------------
对应文档：docs/deep-learning/cnn.md
对应伪代码：pseudocode/deep-learning/cnn.md

运行：python cnn_from_scratch.py
依赖：numpy（复用同目录 mlp_from_scratch 的 relu / softmax_cross_entropy）

说明：卷积用 im2col 转成矩阵乘，反向用 col2im 累加；池化记录 argmax 用于回传。
      目标是让「参数量为什么少」「梯度为什么要累加」这两件事变得可见、可测。
"""

from __future__ import annotations

import numpy as np
from mlp_from_scratch import relu, softmax_cross_entropy

# ---------------------------------------------------------------------------
# 1. 形状、参数量、感受野
# ---------------------------------------------------------------------------


def conv_output_size(size: int, kernel: int, stride: int = 1, pad: int = 0) -> int:
    return (size + 2 * pad - kernel) // stride + 1


def conv_param_count(c_in: int, c_out: int, kernel: int) -> int:
    return kernel * kernel * c_in * c_out + c_out


def receptive_field(kernels, strides=None) -> int:
    """逐层累加感受野：r_l = r_{l-1} + (k_l - 1) * ∏_{i<l} s_i。"""
    rf = 1
    jump = 1
    for kernel, stride in zip(kernels, strides or [1] * len(kernels), strict=True):
        rf += (kernel - 1) * jump
        jump *= stride
    return rf


# ---------------------------------------------------------------------------
# 2. im2col 与卷积
# ---------------------------------------------------------------------------


def im2col(x_pad, kh: int, kw: int, stride: int = 1):
    """把滑动窗口摊平成列：返回 (C*kh*kw, N*out_h*out_w) 与输出尺寸。"""
    n, c, h, w = x_pad.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    cols = np.empty((c * kh * kw, n * out_h * out_w))

    for ch in range(c):
        for i in range(kh):
            for j in range(kw):
                patch = x_pad[
                    :,
                    ch,
                    i : i + (out_h - 1) * stride + 1 : stride,
                    j : j + (out_w - 1) * stride + 1 : stride,
                ]
                # 列顺序必须与 dout.transpose(1,0,2,3).reshape 一致（N 为最外层）
                cols[ch * kh * kw + i * kw + j] = patch.reshape(-1)

    return cols, out_h, out_w


def conv_forward(x, w, b, stride: int = 1, pad: int = 0):
    n, c, h, wd = x.shape
    f, c_w, kh, kw = w.shape
    if c != c_w:
        raise ValueError(f"通道数不匹配：输入 {c}，卷积核 {c_w}")

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    cols, out_h, out_w = im2col(x_pad, kh, kw, stride)

    out = (w.reshape(f, -1) @ cols).reshape(f, n, out_h, out_w).transpose(1, 0, 2, 3)
    out = out + b.reshape(1, f, 1, 1)

    cache = (x.shape, w, cols, out_h, out_w, stride, pad, x_pad.shape)
    return out, cache


def conv_backward(dout, cache):
    """返回 (dx, dW, db)。dx 的「累加」是卷积转置的本质。"""
    x_shape, w, cols, out_h, out_w, stride, pad, pad_shape = cache
    n, c, h, wd = x_shape
    f, _, kh, kw = w.shape

    dout_flat = dout.transpose(1, 0, 2, 3).reshape(f, -1)
    d_w = (dout_flat @ cols.T).reshape(w.shape)
    d_b = dout.sum(axis=(0, 2, 3))

    d_cols = (w.reshape(f, -1).T @ dout_flat).reshape(c, kh * kw, n, out_h, out_w)
    dx_pad = np.zeros(pad_shape)
    for ch in range(c):
        for i in range(kh):
            for j in range(kw):
                dx_pad[
                    :,
                    ch,
                    i : i + (out_h - 1) * stride + 1 : stride,
                    j : j + (out_w - 1) * stride + 1 : stride,
                ] += d_cols[ch, i * kw + j]

    dx = dx_pad[:, :, pad : pad + h, pad : pad + wd] if pad else dx_pad
    return dx, d_w, d_b


# ---------------------------------------------------------------------------
# 3. 最大池化
# ---------------------------------------------------------------------------


def maxpool_forward(x, size: int = 2, stride: int = None):
    stride = stride or size
    n, c, h, w = x.shape
    out_h = (h - size) // stride + 1
    out_w = (w - size) // stride + 1
    out = np.empty((n, c, out_h, out_w))
    argmax = np.zeros((n, c, out_h, out_w), dtype=int)

    for i in range(out_h):
        for j in range(out_w):
            window = x[
                :, :, i * stride : i * stride + size, j * stride : j * stride + size
            ]
            window = window.reshape(n, c, -1)
            idx = window.argmax(axis=2)
            argmax[:, :, i, j] = idx
            out[:, :, i, j] = np.take_along_axis(window, idx[:, :, None], axis=2)[
                :, :, 0
            ]

    return out, (x.shape, size, stride, argmax)


def maxpool_backward(dout, cache):
    x_shape, size, stride, argmax = cache
    n, c, h, w = x_shape
    out_h, out_w = dout.shape[2], dout.shape[3]
    dx = np.zeros(x_shape)
    rows, cols = np.meshgrid(np.arange(n), np.arange(c), indexing="ij")

    for i in range(out_h):
        for j in range(out_w):
            idx = argmax[:, :, i, j]
            dh, dw = np.divmod(idx, size)
            dx[rows, cols, i * stride + dh, j * stride + dw] += dout[:, :, i, j]

    return dx


# ---------------------------------------------------------------------------
# 4. TinyCNN：conv → relu → pool → fc
# ---------------------------------------------------------------------------


class TinyCNN:
    """一个卷积层 + 全局展平 + 线性分类头，足够看清卷积网络的完整数据流。"""

    def __init__(
        self,
        in_shape=(1, 8, 8),
        n_filters: int = 4,
        kernel: int = 3,
        n_classes: int = 2,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        c, h, w = in_shape
        self.in_shape = in_shape
        self.kernel = kernel
        self.pad = 1  # same 卷积，保持尺寸

        self.conv_w = rng.normal(
            0.0, np.sqrt(2.0 / (c * kernel * kernel)), (n_filters, c, kernel, kernel)
        )
        self.conv_b = np.zeros(n_filters)

        flat = n_filters * (h // 2) * (w // 2)
        self.fc_w = rng.normal(0.0, np.sqrt(2.0 / flat), (flat, n_classes))
        self.fc_b = np.zeros(n_classes)

    def params(self):
        return {
            "conv_w": self.conv_w,
            "conv_b": self.conv_b,
            "fc_w": self.fc_w,
            "fc_b": self.fc_b,
        }

    def forward(self, x):
        conv_out, conv_cache = conv_forward(
            x, self.conv_w, self.conv_b, stride=1, pad=self.pad
        )
        act = relu(conv_out)
        pooled, pool_cache = maxpool_forward(act, size=2)
        flat = pooled.reshape(len(x), -1)
        logits = flat @ self.fc_w + self.fc_b
        cache = (conv_out, conv_cache, pooled.shape, pool_cache, flat)
        return logits, cache

    def backward(self, dlogits, cache):
        conv_out, conv_cache, pooled_shape, pool_cache, flat = cache

        grads = {
            "fc_w": flat.T @ dlogits,
            "fc_b": dlogits.sum(axis=0),
        }

        d_flat = dlogits @ self.fc_w.T
        d_pool = d_flat.reshape(pooled_shape)
        d_act = maxpool_backward(d_pool, pool_cache)
        d_conv = d_act * (conv_out > 0)  # ReLU 反向：只回传正值位置
        _, grads["conv_w"], grads["conv_b"] = conv_backward(d_conv, conv_cache)
        return grads

    def loss_and_grads(self, x, y):
        logits, cache = self.forward(x)
        loss, dlogits = softmax_cross_entropy(logits, y)
        return loss, self.backward(dlogits, cache)

    def predict(self, x):
        return self.forward(x)[0].argmax(axis=1)

    def accuracy(self, x, y) -> float:
        return float((self.predict(x) == y).mean())


# ---------------------------------------------------------------------------
# 5. 梯度检查与数据
# ---------------------------------------------------------------------------


def gradient_check_conv(x, w, b, seed: int = 0, eps: float = 1e-5, n_checks: int = 6):
    """对卷积核与偏置做中心差分校验。"""
    rng = np.random.default_rng(seed)
    out, cache = conv_forward(x, w, b, stride=1, pad=1)
    upstream = rng.normal(0.0, 1.0, out.shape)
    _, d_w, d_b = conv_backward(upstream, cache)

    def loss_of() -> float:
        current, _ = conv_forward(x, w, b, stride=1, pad=1)
        return float((current * upstream).sum())

    results = []
    for name, param, grad in (("W", w, d_w), ("b", b, d_b)):
        flat_p = param.reshape(-1)
        flat_g = grad.reshape(-1)
        idxs = rng.choice(flat_p.size, size=min(n_checks, flat_p.size), replace=False)

        worst = 0.0
        for idx in idxs:
            original = flat_p[idx]
            flat_p[idx] = original + eps
            loss_plus = loss_of()
            flat_p[idx] = original - eps
            loss_minus = loss_of()
            flat_p[idx] = original

            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = flat_g[idx]
            worst = max(
                worst, abs(numeric - analytic) / max(1.0, abs(numeric) + abs(analytic))
            )
        results.append((name, worst))
    return results


def make_bar_dataset(n: int = 200, seed: int = 0, noise: float = 0.1, size: int = 8):
    """合成数据：竖条（标签 1）vs 横条（标签 0），卷积核应各自学会检测。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, noise, (n, 1, size, size))
    y = rng.integers(0, 2, n)
    pos = rng.integers(1, size - 1, n)

    for i in range(n):
        if y[i] == 1:
            x[i, 0, :, pos[i]] += 1.0
        else:
            x[i, 0, pos[i], :] += 1.0
    return x, y


def train_cnn(
    model: TinyCNN,
    x,
    y,
    epochs: int = 12,
    lr: float = 0.1,
    batch_size: int = 20,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    history = []
    n = len(x)

    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            _, grads = model.loss_and_grads(x[batch], y[batch])
            for name, param in model.params().items():
                param -= lr * grads[name]
        history.append(model.loss_and_grads(x, y)[0])
    return history


# ---------------------------------------------------------------------------
# 6. 演示
# ---------------------------------------------------------------------------


def demo() -> None:
    print("--- 形状与参数量 ---")
    print(f"  8×8 + k3/pad1/stride1 → {conv_output_size(8, 3, 1, 1)}")
    print(f"  8×8 + k3/stride2      → {conv_output_size(8, 3, 2, 0)}")
    conv_params = conv_param_count(3, 64, 3)
    fc_params = (32 * 32 * 3) * 64
    print(f"  3→64 的 3×3 卷积参数量 {conv_params}，同样输入输出接全连接需 {fc_params}")
    print(f"  两个 3×3 堆叠的感受野 {receptive_field([3, 3])}，一个 5×5 为 5")

    print("\n--- 卷积梯度检查 ---")
    rng = np.random.default_rng(0)
    x_small = rng.normal(0, 1, (2, 2, 5, 5))
    w_small = rng.normal(0, 0.5, (3, 2, 3, 3))
    b_small = np.zeros(3)
    for name, err in gradient_check_conv(x_small, w_small, b_small):
        print(f"  {name}: 最大相对误差 {err:.3e}")

    print("\n--- TinyCNN 训练（竖条 vs 横条）---")
    x, y = make_bar_dataset(240, seed=0)
    x_test, y_test = make_bar_dataset(80, seed=1)
    model = TinyCNN(in_shape=(1, 8, 8), n_filters=4, kernel=3, seed=0)
    history = train_cnn(model, x, y, epochs=12, lr=0.1)

    print(f"  loss {history[0]:.4f} → {history[-1]:.4f}")
    print(
        f"  训练准确率 {model.accuracy(x, y):.3f}，测试准确率 {model.accuracy(x_test, y_test):.3f}"
    )
    print(
        f"  参数量：conv {model.conv_w.size + model.conv_b.size}，fc {model.fc_w.size + model.fc_b.size}"
    )


if __name__ == "__main__":
    demo()
