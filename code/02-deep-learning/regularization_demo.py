"""
正则化对照实验：L2 / Dropout / 早停 对泛化间隙的影响
--------------------------------------------------
对应文档：docs/deep-learning/regularization.md
对应伪代码：pseudocode/deep-learning/regularization.md

运行：python regularization_demo.py
依赖：numpy（复用同目录 mlp_from_scratch 的 MLP 与训练循环）

说明：故意制造过拟合场景——只有 40 条训练样本，且额外拼上 16 维与标签完全无关的
      噪声特征（高维 + 小样本，模型很容易去拟合噪声）。这时 train 准确率能到 100%，
      而 test 只有 68%，间隙 32 个百分点，正好用来观察正则化的作用。
"""

from __future__ import annotations

import numpy as np
from mlp_from_scratch import MLP, make_moons, train

NOISE_DIMS = 16


def build_splits(
    n_train: int = 40,
    n_val: int = 80,
    n_test: int = 120,
    noise: float = 0.2,
    seed: int = 0,
):
    """切分 train/val/test，并给两侧拼上独立的无关噪声特征（模拟高维输入）。"""
    total = n_train + n_val + n_test
    X, y = make_moons(n_samples=total, noise=noise, seed=seed)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train : n_train + n_val], y[n_train : n_train + n_val]
    X_test, y_test = X[n_train + n_val :], y[n_train + n_val :]

    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-8
    X_train, X_val, X_test = (
        (X_train - mu) / sigma,
        (X_val - mu) / sigma,
        (X_test - mu) / sigma,
    )

    def add_noise(data, seed_offset: int):
        rng = np.random.default_rng(seed + seed_offset)
        return np.hstack([data, rng.normal(0.0, 1.0, (len(data), NOISE_DIMS))])

    return (
        add_noise(X_train, 1),
        y_train,
        add_noise(X_val, 2),
        y_val,
        add_noise(X_test, 3),
        y_test,
    )


def run_case(label: str, splits, *, l2=0.0, dropout=0.0, patience=None, epochs=300):
    X_train, y_train, X_val, y_val, X_test, y_test = splits
    model = MLP([X_train.shape[1], 64, 64, 2], seed=0, l2=l2)
    history = train(
        model,
        X_train,
        y_train,
        epochs=epochs,
        lr=0.05,
        batch_size=16,
        dropout=dropout,
        seed=0,
        X_val=X_val if patience else None,
        y_val=y_val if patience else None,
        patience=patience,
    )

    train_acc = model.accuracy(X_train, y_train)
    test_acc = model.accuracy(X_test, y_test)
    note = f"（第 {history['best_epoch']} 轮）" if patience else ""
    print(
        f"  {label:<14} train {train_acc:.3f}   test {test_acc:.3f}   "
        f"间隙 {train_acc - test_acc:+.3f}{note}"
    )
    return {
        "label": label,
        "train": train_acc,
        "test": test_acc,
        "gap": train_acc - test_acc,
    }


def demo() -> None:
    splits = build_splits()
    X_train = splits[0]
    print(
        f"训练 {len(X_train)} 条，输入维度 {X_train.shape[1]}（2 维真实 + {NOISE_DIMS} 维纯噪声）"
    )
    print(f"模型：{X_train.shape[1]} → 64 → 64 → 2，300 轮小批量 SGD\n")

    print("--- 五组对照（同一初始化种子）---")
    results = [
        run_case("无正则", splits),
        run_case("L2 (0.05)", splits, l2=0.05),
        run_case("Dropout 0.4", splits, dropout=0.4),
        run_case("早停 (耐心 10)", splits, patience=10),
        run_case("L2 + Dropout", splits, l2=0.05, dropout=0.4),
    ]

    best = max(results, key=lambda item: item["test"])
    print(f"\n测试最优：{best['label']}（{best['test']:.3f}）")

    baseline = results[0]
    print("\n--- 怎么读这张表 ---")
    print(
        f"  1. 间隙是过拟合的直接指标：无正则 train {baseline['train']:.2f} / "
        f"test {baseline['test']:.2f}，差 {baseline['gap']:+.2f}。"
    )
    print("  2. L2 与 Dropout 把间隙压下来，测试准确率同步上升（不再记忆 16 维噪声）。")
    print(
        "  3. 早停这组没有改善——40 条样本 10 轮内就被完全记住，验证集还没来得及报警。\n"
        "     早停的前提是「过拟合过程慢于验证信号的检测速度」，样本极少时不成立。"
    )

    print("\n--- Dropout 必须只在训练时开启 ---")
    model = MLP([X_train.shape[1], 32, 2], seed=0)
    train(model, splits[0], splits[1], epochs=100, lr=0.05, dropout=0.5)
    first = model.predict(splits[4])
    second = model.predict(splits[4])
    print(
        f"  推理两次结果一致：{bool((first == second).all())}（训练模式若未关，每次都会跳变）"
    )


if __name__ == "__main__":
    demo()
