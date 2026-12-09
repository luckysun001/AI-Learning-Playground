"""小样本学习：一阶 MAML（FOMAML）与「多任务预训练 + 微调」的对比。

任务族
------
正弦回归 y = a·sin(x + b)，a ~ U[0.1, 5.0]，b ~ U[0, 2π]。
每个任务给 10 个 support 点（可看、可梯度更新），在 30 个 query 点上评估。

三条路线（都是 1→40→40→1 的 tanh 网络、内层同样走 5 步 SGD）：
1. 从零训练：随机初始化，直接在 support 上走 5 步；
2. 多任务预训练：在所有元训练任务上联合训练一个网络，再走 5 步适配；
3. FOMAML：学一个「5 步就能适配好」的初始化。

FOMAML 与完整 MAML 的唯一差别：外层梯度忽略内层更新对元参数的二阶项
（即把适配后参数处的梯度直接当作元梯度）。这正是本脚本 `meta_gradient` 里那行注释的位置。

纯 NumPy，零 API Key，约 3 秒跑完。
"""

from __future__ import annotations

import numpy as np

HIDDEN = 40
N_SUPPORT = 10
N_QUERY = 30
INNER_STEPS = 5
INNER_LR = 0.02
META_STEPS = 800
TASKS_PER_STEP = 4
N_EVAL_TASKS = 40
PARAM_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3")


# --------------------------------------------------------------------------- 任务
def sample_task(rng: np.random.Generator):
    a = rng.uniform(0.1, 5.0)
    b = rng.uniform(0, 2 * np.pi)

    def make(n):
        x = rng.uniform(-5.0, 5.0, size=(n, 1))
        return x, a * np.sin(x + b)

    return make(N_SUPPORT), make(N_QUERY)


# --------------------------------------------------------------------------- 网络
def init_params(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0, np.sqrt(2 / 1), (1, HIDDEN)),
        "b1": np.zeros(HIDDEN),
        "W2": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, HIDDEN)),
        "b2": np.zeros(HIDDEN),
        "W3": rng.normal(0, np.sqrt(2 / HIDDEN), (HIDDEN, 1)),
        "b3": np.zeros(1),
    }


def forward(params, x):
    z1 = x @ params["W1"] + params["b1"]
    h1 = np.tanh(z1)
    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.tanh(z2)
    pred = h2 @ params["W3"] + params["b3"]
    return pred, (x, z1, h1, z2, h2)


def mse_and_grads(params, x, y):
    pred, (x_in, z1, h1, z2, h2) = forward(params, x)
    diff = pred - y
    loss = float((diff**2).mean())

    d_pred = 2.0 * diff / len(x)
    grads = {"W3": h2.T @ d_pred, "b3": d_pred.sum(0)}
    dh2 = d_pred @ params["W3"].T
    dz2 = dh2 * (1 - h2**2)  # tanh'
    grads["W2"] = h1.T @ dz2
    grads["b2"] = dz2.sum(0)
    dh1 = dz2 @ params["W2"].T
    dz1 = dh1 * (1 - h1**2)
    grads["W1"] = x_in.T @ dz1
    grads["b1"] = dz1.sum(0)
    return loss, grads


def adapt(params, x, y, steps: int = INNER_STEPS, lr: float = INNER_LR) -> dict:
    """内层：在 support 上走几步 SGD（MAML 的「快速学习」就是这一段）。"""
    p = {k: v.copy() for k, v in params.items()}
    for _ in range(steps):
        _, g = mse_and_grads(p, x, y)
        p = {k: p[k] - lr * g[k] for k in PARAM_KEYS}
    return p


def mse(params, x, y) -> float:
    pred, _ = forward(params, x)
    return float(((pred - y) ** 2).mean())


# --------------------------------------------------------------------------- 训练
class Adam:
    def __init__(self, params, lr: float = 1e-3):
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in PARAM_KEYS:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            m_hat = self.m[k] / (1 - 0.9**self.t)
            v_hat = self.v[k] / (1 - 0.999**self.t)
            params[k] = params[k] - self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_maml(steps: int = META_STEPS, seed: int = 0):
    rng = np.random.default_rng(seed)
    params = init_params(seed)
    opt = Adam(params, lr=2e-3)
    for _ in range(steps):
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        for _ in range(TASKS_PER_STEP):
            (xs, ys), (xq, yq) = sample_task(rng)
            adapted = adapt(params, xs, ys)
            # ★ FOMAML：直接用「适配后参数处」的 query 梯度作为元梯度。
            #   完整 MAML 还要乘上 ∂θ'/∂θ（需要 Hessian-向量积），这里省掉了。
            _, g = mse_and_grads(adapted, xq, yq)
            for k in PARAM_KEYS:
                grads[k] += g[k] / TASKS_PER_STEP
        opt.step(params, grads)
    return params


def train_multitask(steps: int = META_STEPS, seed: int = 0):
    """多任务联合训练：在每个任务的全部数据（support + query）上做梯度下降。"""
    rng = np.random.default_rng(seed)
    params = init_params(seed)
    opt = Adam(params, lr=2e-3)
    for _ in range(steps):
        grads = {k: np.zeros_like(v) for k, v in params.items()}
        for _ in range(TASKS_PER_STEP):
            (xs, ys), (xq, yq) = sample_task(rng)
            x = np.vstack([xs, xq])
            y = np.vstack([ys, yq])
            _, g = mse_and_grads(params, x, y)
            for k in PARAM_KEYS:
                grads[k] += g[k] / TASKS_PER_STEP
        opt.step(params, grads)
    return params


# --------------------------------------------------------------------------- 评估
def evaluate(init, seed: int = 12345) -> dict[str, np.ndarray]:
    """在 N_EVAL_TASKS 个新任务上比较「适配前 / 适配后」的 query MSE。"""
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {"adapt5": [], "adapt0": [], "adapt1": []}
    for _ in range(N_EVAL_TASKS):
        (xs, ys), (xq, yq) = sample_task(rng)
        out["adapt0"].append(mse(init, xq, yq))
        out["adapt1"].append(mse(adapt(init, xs, ys, steps=1), xq, yq))
        out["adapt5"].append(mse(adapt(init, xs, ys, steps=INNER_STEPS), xq, yq))
    return {k: np.asarray(v) for k, v in out.items()}


def main() -> None:
    print(
        f"任务族 y = a·sin(x+b)；support {N_SUPPORT} 点，query {N_QUERY} 点，"
        f"内层 {INNER_STEPS} 步 SGD（lr={INNER_LR}）"
    )
    print(
        f"元训练 {META_STEPS} 步 × 每步 {TASKS_PER_STEP} 个任务，"
        f"评估用 {N_EVAL_TASKS} 个新任务\n"
    )

    scratch = init_params(seed=0)
    multi = train_multitask()
    maml = train_maml()

    res_scratch = evaluate(scratch)
    res_multi = evaluate(multi)
    res_maml = evaluate(maml)

    print(
        f"{'初始化方式':<20}{'适配前 MSE':>14}{'1 步后':>12}{'5 步后':>12}{'5 步下降':>12}"
    )
    for name, res in (
        ("随机初始化", res_scratch),
        ("多任务预训练", res_multi),
        ("FOMAML", res_maml),
    ):
        print(
            f"{name:<20}{res['adapt0'].mean():>14.3f}{res['adapt1'].mean():>12.3f}"
            f"{res['adapt5'].mean():>12.3f}{(1 - res['adapt5'].mean() / res['adapt0'].mean()):>11.0%}"
        )

    print("\n--- 结论 ---")
    print(
        f"  1. 从零训练：5 步适配后 MSE 仍有 {res_scratch['adapt5'].mean():.3f} —— "
        "10 个点的 5 步梯度不足以从随机初始化走到目标函数。"
    )
    print(
        f"  2. FOMAML 只需 {res_maml['adapt5'].mean():.3f}，是随机初始化的 "
        f"{res_scratch['adapt5'].mean() / res_maml['adapt5'].mean():.1f} 倍好；"
        f"即便与多任务预训练相比也低 "
        f"{1 - res_maml['adapt5'].mean() / res_multi['adapt5'].mean():.0%}。"
    )
    print(
        "     它学到的不是「某个任务的最优参数」，而是「离所有任务都只差几步」的那个点。"
    )
    print(
        f"  3. 多任务预训练（{res_multi['adapt5'].mean():.3f}）是强 baseline，但它优化的是"
        "「所有任务的平均表现」，"
    )
    print(
        "     而不是「几步梯度内能达到多好」—— 它的适配前 MSE 与 MAML 接近"
        f"（{res_multi['adapt0'].mean():.2f} vs {res_maml['adapt0'].mean():.2f}），"
    )
    print(
        f"     但 5 步之后差距就拉开了（{res_multi['adapt5'].mean():.2f} vs {res_maml['adapt5'].mean():.2f}）。"
    )
    print(
        "  4. 这就是元学习与外层预训练的本质区别：目标函数里包含了「内层更新」这一步。"
    )
    print(
        "     代价是外层要穿过内层求导 —— 本脚本用一阶近似（FOMAML）省掉了 Hessian-向量积。"
    )


if __name__ == "__main__":
    main()
