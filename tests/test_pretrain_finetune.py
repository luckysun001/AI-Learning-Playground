"""预训练与微调模块的基线测试。

覆盖五个脚本的核心断言：
- mlm_pretrain_demo：词表/输入构造/掩码策略/训练有效性
- scaling_law_fit：损失曲面单调性、参数拟合复原、算力约束
- lora_from_scratch：零初始化等价、参数量、梯度对数值校验、合并等价
- qlora_quantization_demo：NF4 格点性质、量化误差、双重量化开销
- sft_loss_masking_demo：数据集结构、掩码范围、两种目标的差异

训练类断言只验证**方向性**（loss 下降、优于随机、两者差异显著），不绑定具体数值，
以免因数值细节变化而误报失败。
"""

import math

import lora_from_scratch as lora
import mlm_pretrain_demo as mlm
import numpy as np
import pytest
import qlora_quantization_demo as qlora
import scaling_law_fit as scaling
import sft_loss_masking_demo as sft

# ---------------------------------------------------------------- MLM 预训练


def test_vocab_starts_with_special_tokens():
    assert mlm.VOCAB[:2] == [mlm.MASK, mlm.PAD]
    assert len(set(mlm.VOCAB)) == len(mlm.VOCAB)


def test_corpus_is_non_trivial():
    assert len(mlm.CORPUS) >= 20
    assert all(len(sent) >= 4 for sent in mlm.CORPUS)


def test_make_input_is_one_hot_per_slot():
    ids = mlm.CORPUS_IDS[0]
    vec = mlm.make_input(ids, center=2, replacement=mlm.MASK_ID, window=2)
    assert vec.shape == (mlm.V * 5,)
    assert vec.sum() == 5  # 5 个位置各激活一个 token
    # 中心槽位应是 [MASK]
    assert vec[2 * mlm.V + mlm.MASK_ID] == 1.0


def test_make_input_pads_out_of_range():
    ids = mlm.CORPUS_IDS[0]
    vec = mlm.make_input(ids, center=0, replacement=mlm.MASK_ID, window=2)
    # 左侧越界的两个槽位应为 PAD
    assert vec[0 * mlm.V + mlm.PAD_ID] == 1.0
    assert vec[1 * mlm.V + mlm.PAD_ID] == 1.0


def test_mask_only_strategy_always_masks():
    rng = np.random.default_rng(0)
    ids = mlm.CORPUS_IDS[0]
    for _ in range(50):
        assert mlm.corrupt(ids, 1, rng, "mask_only") == mlm.MASK_ID


def test_80_10_10_strategy_produces_non_mask_tokens():
    rng = np.random.default_rng(0)
    ids = mlm.CORPUS_IDS[0]
    produced = {mlm.corrupt(ids, 1, rng, "mask_80_10_10") for _ in range(300)}
    assert mlm.MASK_ID in produced
    assert len(produced) > 1, "80/10/10 必须产生非 [MASK] 的中心 token"


def test_softmax_normalizes():
    model = mlm.TinyMLM(mlm.V, window=2, hidden=8)
    logits, _ = model.forward(np.zeros((3, mlm.V * 5)))
    assert logits.shape == (3, mlm.V)
    probs = model.softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_mlm_training_beats_random_baseline():
    model = mlm.train("mask_80_10_10", steps=300, window=2)
    acc, nll = mlm.evaluate(model, "mask", 2)
    assert acc > 2.0 / mlm.V, "完形填空准确率应显著高于随机猜测"
    assert math.exp(nll) < mlm.V, "PPL 应优于均匀分布"


# ---------------------------------------------------------------- scaling law


@pytest.fixture(scope="module")
def fitted_params():
    obs, losses = scaling.make_observations()
    return scaling.fit(obs, losses)


def test_loss_decreases_with_model_size():
    losses = scaling.chinchilla_loss(np.array([1e9, 1e10]), np.array([1e11, 1e11]))
    assert losses[0] > losses[1]


def test_loss_decreases_with_data():
    losses = scaling.chinchilla_loss(np.array([1e10, 1e10]), np.array([1e11, 1e12]))
    assert losses[0] > losses[1]


def test_observations_are_positive():
    obs, losses = scaling.make_observations()
    assert obs.shape == (12, 2)
    assert np.all(obs > 0)
    assert len(losses) == 12


def test_fit_recovers_exponents(fitted_params):
    assert fitted_params["alpha"] == pytest.approx(0.34, abs=0.03)
    assert fitted_params["beta"] == pytest.approx(0.28, abs=0.03)
    assert fitted_params["sse"] < 0.05


def test_optimal_allocation_satisfies_compute_budget(fitted_params):
    budget = 1e22
    best = scaling.optimal_allocation(fitted_params, budget)
    assert 6.0 * best["N"] * best["D"] == pytest.approx(budget, rel=1e-3)
    assert best["ratio"] > 1.0


def test_compute_budget_shifts_towards_smaller_models(fitted_params):
    small = scaling.optimal_allocation(fitted_params, 1e21)
    large = scaling.optimal_allocation(fitted_params, 1e24)
    assert large["N"] > small["N"]
    assert large["loss"] < small["loss"]


def test_inference_cost_favors_smaller_model(fitted_params):
    train_only = scaling.optimal_allocation(fitted_params, 1e23)
    with_infer = scaling.optimal_allocation(fitted_params, 1e23, infer_tokens=1e13)
    assert with_infer["N"] < train_only["N"]
    assert with_infer["ratio"] > train_only["ratio"]


# ---------------------------------------------------------------- LoRA


def test_lora_zero_init_reproduces_base():
    w0, _, x, _, _, _ = lora.make_task(rank=2)
    layer = lora.LoRALinear(w0, r=2)
    assert np.allclose(layer.forward(x), x @ w0.T)
    assert np.allclose(layer.delta(), 0.0)


def test_lora_trainable_param_count():
    layer = lora.LoRALinear(np.zeros((8, 5)), r=3)
    assert layer.n_trainable() == 3 * (8 + 5)


@pytest.mark.parametrize("name", ["A", "B"])
def test_lora_gradients_match_numeric(name):
    w0, _, x, y, _, _ = lora.make_task(rank=2, d=6, k=5)
    layer = lora.LoRALinear(w0, r=2, seed=0)
    # 把 B 从零初始化移开，否则 dB 处的 loss 曲面对 B 是常数项主导
    layer.B = np.random.default_rng(0).normal(0.0, 0.1, layer.B.shape)

    def full_loss() -> float:
        return float(((layer.forward(x) - y) ** 2).mean())

    diff = layer.forward(x) - y
    grads = layer.backward(x, 2.0 * diff / diff.size)
    param = layer.A if name == "A" else layer.B
    eps = 1e-6

    for idx in [(0, 0), (0, 1), (1, min(2, param.shape[1] - 1))]:
        original = param[idx]
        param[idx] = original + eps
        loss_plus = full_loss()
        param[idx] = original - eps
        loss_minus = full_loss()
        param[idx] = original
        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = grads[name][idx]
        assert abs(numeric - analytic) < 1e-5 * max(1.0, abs(numeric)), f"{name}{idx}"


def test_lora_merge_matches_separate_computation():
    w0, _, x_tr, y_tr, x_te, _ = lora.make_task(rank=2)
    layer, _ = lora.train_lora(w0, x_tr, y_tr, r=2)
    merged = x_te @ layer.effective_weight().T
    assert np.allclose(merged, layer.forward(x_te), atol=1e-10)


def test_lora_matches_full_finetune_on_low_rank_delta():
    w0, _, x_tr, y_tr, x_te, y_te = lora.make_task(rank=2)
    layer, _ = lora.train_lora(w0, x_tr, y_tr, r=2)
    lora_mse = lora.mse(layer.effective_weight(), x_te, y_te)
    base_mse = lora.mse(w0, x_te, y_te)
    assert lora_mse < base_mse / 100, "低秩增量下 r=2 应几乎完全拟合"


def test_lora_underfits_when_delta_is_full_rank():
    w0, _, x_tr, y_tr, x_te, y_te = lora.make_task(rank=None)
    layer, _ = lora.train_lora(w0, x_tr, y_tr, r=1)
    w_full, _ = lora.train_full(w0, x_tr, y_tr)
    assert lora.mse(layer.effective_weight(), x_te, y_te) > lora.mse(w_full, x_te, y_te)


# ---------------------------------------------------------------- NF4 量化


def test_nf4_grid_shape_and_symmetry():
    grid = qlora.build_nf4_grid()
    assert grid.shape == (16,)
    assert np.all(np.diff(grid) > 0), "格点必须严格递增"
    assert grid[0] == pytest.approx(-1.0)
    assert grid[-1] == pytest.approx(1.0)
    assert np.allclose(grid, -grid[::-1])


def test_nf4_grid_is_denser_in_the_middle():
    grid = qlora.build_nf4_grid()
    assert (grid[8] - grid[7]) < (grid[1] - grid[0]), "中间间距应小于两端"


def test_nf4_beats_uniform_int4():
    weights = np.random.default_rng(0).normal(0.0, 0.02, 100_000)
    nf4_mse = qlora.mse_for(qlora.build_nf4_grid(), weights, 64)
    int4_mse = qlora.mse_for(qlora.build_uniform_grid(4), weights, 64)
    assert nf4_mse < int4_mse


def test_int8_roundtrip_is_accurate():
    weights = np.random.default_rng(0).normal(0.0, 1.0, 2000)
    grid = qlora.build_uniform_grid(8)
    idx, scales = qlora.quantize_absmax(weights, grid, 64)
    restored = qlora.dequantize(idx, scales, grid, weights.size)
    assert np.abs(restored - weights).max() < 0.05
    assert restored.shape == weights.shape


def test_quantization_preserves_block_scale():
    weights = np.random.default_rng(0).normal(0.0, 0.5, 128)
    idx, scales = qlora.quantize_absmax(weights, qlora.build_nf4_grid(), 64)
    assert scales.shape == (2,)
    assert np.all(scales > 0)


@pytest.mark.parametrize("block", [32, 64, 128, 256])
def test_double_quantization_saves_bits(block):
    single = qlora.constant_overhead_bits(block, double_quant=False)
    double = qlora.constant_overhead_bits(block, double_quant=True)
    assert double < single
    assert double > 0


def test_double_quant_saving_matches_paper_at_block_64():
    single = qlora.constant_overhead_bits(64, double_quant=False)
    double = qlora.constant_overhead_bits(64, double_quant=True)
    assert single - double == pytest.approx(0.373, abs=0.01)


# ---------------------------------------------------------------- SFT 掩码


def test_dataset_response_start_points_at_answer():
    resp_ids = {sft.TOKEN_ID[w] for w in sft.RESP_WORDS}
    for ids, resp_start in sft.DATASET:
        assert ids[resp_start] in resp_ids
        assert ids[-1] == sft.EOS_ID


def test_context_window_is_one_hot():
    ids, _ = sft.DATASET[0]
    vec = sft.encode_context(ids, 3)
    assert vec.shape == (sft.V * sft.WINDOW,)
    assert vec.sum() == sft.WINDOW


def test_masked_pairs_boundary():
    _, y_all = sft.build_pairs(mask_prompt=False)
    _, y_masked = sft.build_pairs(mask_prompt=True)
    assert len(y_masked) < len(y_all)
    expected = sum(len(ids) - resp_start for ids, resp_start in sft.DATASET)
    assert len(y_masked) == expected


@pytest.fixture(scope="module")
def sft_models():
    return {
        "mask": sft.train(True, steps=250),
        "full": sft.train(False, steps=250),
    }


def test_unmasked_training_learns_to_generate_prompts(sft_models):
    mask_acc = sft.prompt_accuracy(sft_models["mask"])
    full_acc = sft.prompt_accuracy(sft_models["full"])
    assert full_acc > mask_acc + 0.2, "对整段算 loss 会显著提高指令段的预测能力"
    assert sft.prompt_nll(sft_models["full"]) < sft.prompt_nll(sft_models["mask"])


def test_masked_model_still_answers(sft_models):
    assert sft.response_accuracy(sft_models["mask"]) > 0.8


def test_generation_returns_tokens(sft_models):
    gen = sft.generate(sft_models["mask"], "查询 天气")
    assert gen, "生成结果不应为空"
    assert all(tok in sft.TOKEN_ID for tok in gen)
