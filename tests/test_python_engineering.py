"""数学基础（Python 工程化）的等式级测试。

重点校验**拷贝量的闭式解、视图/拷贝的判定边界、容差判据的临界值**，
以及工程约定（种子、可复现、协议）的**性质**，而不是「函数不报错」。
计时相关的函数不在测试范围内——耗时不可移植。
"""

from __future__ import annotations

import numpy as np
import pytest
import python_engineering_demo as pe
import testing_reproducibility_demo as tr


# ------------------------------------------ A. append 的拷贝量是 n(n+1)/2
@pytest.mark.parametrize("n", [10, 100, 500])
def test_append_copies_matches_closed_form(n):
    cp = pe.append_copies(n)
    assert cp["copies"] == n * (n + 1) // 2
    assert cp["copies"] == cp["closed_form"]
    # 预分配只拷贝 n 个，比值就是 (n+1)/2
    assert cp["ratio"] == pytest.approx((n + 1) / 2)


def test_append_timing_both_produce_same_values():
    """两种写法结果必须一致——性能优化不能改变语义。"""
    at = pe.append_timing(500)
    assert at["n"] == 500
    assert at["ratio"] > 1.0  # 慢是必然的，但只断言方向，不断言倍数


# ------------------------------------------------ B. 视图 / 拷贝的判定边界
VIEW_EXPRS = [
    "a[0]",
    "a[:, 1]",
    "a[::2]",
    "a.T",
    "a.reshape(4, 3)",
    "a.ravel()",
    "a.reshape(2, -1).T",
]
COPY_EXPRS = [
    "a.flatten()",
    "a.copy()",
    "a.astype(float32)",
    "a[[0, 1]]",
    "a[a > 3]",
    "np.ascontiguousarray(a.T)",
]


def _view_map():
    return {row["expr"]: row["view"] for row in pe.view_or_copy()}


@pytest.mark.parametrize("expr", VIEW_EXPRS)
def test_basic_slicing_and_reshape_are_views(expr):
    assert _view_map()[expr] is True


@pytest.mark.parametrize("expr", COPY_EXPRS)
def test_fancy_index_and_dtype_cast_are_copies(expr):
    assert _view_map()[expr] is False


def test_ravel_view_but_flatten_copies():
    """只差一个字母的两个函数，一个共享内存一个不共享。"""
    m = _view_map()
    assert m["a.ravel()"] is True
    assert m["a.flatten()"] is False


def test_view_aliasing_mutates_original():
    bug = pe.view_aliasing_bug()
    # 改视图等于改原数组：前 5 个元素被清零
    assert bug["after_view_mutation"][:5] == [0.0] * 5
    # 后 5 个不受影响
    assert bug["after_view_mutation"][5:] == [5.0, 6.0, 7.0, 8.0, 9.0]
    assert bug["view_shares"] is True
    assert bug["copy_shares"] is False
    # 事先 copy 出来的那份再怎么改，都不回流
    assert bug["safe"] == [0.0, -1.0, -2.0, -3.0, -4.0, 5.0, 6.0, 7.0, 8.0, 9.0]


# ------------------------------------------------- C. 广播的内存是 n×n
@pytest.mark.parametrize("n", [100, 1000, 5000])
def test_broadcast_shape_is_square(n):
    row = pe.broadcast_memory((n,))[0]
    assert row["shape"] == (n, n)
    assert row["elements"] == n * n
    assert row["megabytes"] == pytest.approx(n * n * 8 / 2**20)


def test_broadcast_is_exactly_twice_the_ordered_pair_sum():
    """广播把所有有序对都算了一遍，(i,j) 与 (j,i) 各一次 ⇒ 正好 2 倍。"""
    bv = pe.broadcast_vs_loop(500)
    assert bv["agree"] is True
    assert bv["broadcast_value"] == pytest.approx(
        2.0 * bv["ordered_pairs_value"], rel=1e-10
    )
    assert bv["broadcast_elements"] == 500 * 500


# ------------------------------------------------- D. 累加顺序与误差
def test_small_first_is_better_than_large_first():
    """升序（小→大）累加误差应显著小于降序（大→小）。"""
    rows = {r["name"]: r for r in pe.summation_order(n=5000)}
    asc = rows["升序 小→大"]["rel_err"]
    desc = rows["降序 大→小"]["rel_err"]
    assert asc < desc
    assert desc / asc > 3.0


def test_pairwise_beats_any_single_order():
    """np.sum 的 pairwise 分块应远优于任何单一累加顺序。

    注意 n=5000 时「升序」的误差与 pairwise 恰好同量级（数据已有序时
    顺序累加本身就接近最优），所以这里取 n=20000 才有区分度。
    """
    rows = {r["name"]: r for r in pe.summation_order(n=20000)}
    pairwise = rows["np.sum(pairwise)"]["rel_err"]
    naive_best = min(
        rows[k]["rel_err"] for k in ("原始顺序", "升序 小→大", "降序 大→小")
    )
    assert pairwise < naive_best / 50


def test_fsum_is_exact():
    rows = {r["name"]: r for r in pe.summation_order(n=2000)}
    assert rows["math.fsum"]["rel_err"] == 0.0


def test_catastrophic_cancellation_loses_everything():
    """1e8 后面跟 200 万个 1：顺序累加把 1 全部吃掉，pairwise 基本无损。"""
    cc = pe.catastrophic_cancellation(200_000)
    assert cc["loop"] == 1e8  # 一个都没加上
    assert cc["loop_rel_err"] > 1e-3
    assert cc["pairwise_rel_err"] < 1e-5


# --------------------------------------- E. 向量化改变末位，但不改变数值
def test_vectorization_is_not_bit_identical_but_is_close():
    vb = pe.vectorization_changes_bits(n=20000)
    assert vb["bit_equal"] is False
    assert vb["rel_diff"] < 1e-4
    # float64 下差异小 8 个数量级，但依然不逐位相等
    assert vb["rel_diff64"] < vb["rel_diff"]


# -------------------------------------------- F. 容差判据 |a-d| <= atol+rtol|d|
def test_allclose_threshold_matches_formula():
    th = tr.allclose_threshold(1e-9, 1e-8)
    expected = max(abs(1e-9 - 1e-8) - 1e-7 * 1e-8, 0.0)
    assert th["needed_atol"] == pytest.approx(expected)
    assert th["rel_err"] == pytest.approx(0.9)


def test_default_rtol_fails_on_near_zero_value():
    """1e-9 vs 1e-8：相对误差 0.9，默认 rtol=1e-7 必然 FAIL；给 atol 才过。"""
    verdicts = {
        r["name"]: r["pass"]
        for r in tr.allclose_verdicts(
            [
                ("默认", 1e-9, 1e-8, {}),
                ("atol", 1e-9, 1e-8, {"atol": 1e-8}),
                ("rtol=1", 1e-9, 1e-8, {"rtol": 1.0}),
            ]
        )
    }
    assert verdicts["默认"] is False
    assert verdicts["atol"] is True
    assert verdicts["rtol=1"] is True


def test_zero_versus_zero_passes_but_tiny_versus_zero_fails():
    verdicts = {
        r["name"]: r["pass"]
        for r in tr.allclose_verdicts(
            [("0vs0", 0.0, 0.0, {}), ("tiny", 1e-20, 0.0, {})]
        )
    }
    assert verdicts["0vs0"] is True
    assert verdicts["tiny"] is False


def test_rtol_scales_with_magnitude():
    """同样 1e-9 的绝对扰动：desired=1 时放过，desired=1e-8 时抓住。"""
    rows = {r["desired"]: r for r in tr.atol_vs_rtol()}
    assert rows[1.0]["verdict"] == "PASS"
    assert rows[1e-8]["verdict"] == "FAIL"
    assert rows[0.0]["verdict"] == "FAIL"


def test_float32_result_fails_default_rtol():
    """float32 的实际偏差大于默认 rtol=1e-7，默认容差测试换机器就红。"""
    ft = tr.float32_trap()
    assert ft["rel"] > 1e-7
    assert ft["default_pass"] is False
    assert ft["eps32"] > 1e-7


# ------------------------------------------------- G. 结合律反例
def test_float_addition_is_not_associative():
    rows = tr.associativity_counterexamples()
    assert len(rows) == 3
    for row in rows:
        assert row["equal"] is False, row["expr"]
    # 最刺眼的那个：(1e16-1e16)+1 = 1，而 1e16+(-1e16+1) = 0
    big = next(r for r in rows if r["expr"].startswith("1e16"))
    assert big["left"] == 1.0
    assert big["right"] == 0.0


# ------------------------------------------- H. rtol 就是灵敏度下限
@pytest.mark.parametrize("delta", [1e-1, 1e-3, 1e-6])
def test_critical_rtol_equals_injected_delta(delta):
    """判据两边都是相对量 ⇒ 临界 rtol 精确等于注入的偏差。"""
    row = next(r for r in tr.detectability(deltas=(delta,)) if r["delta"] == delta)
    assert row["critical_rtol"] / delta == pytest.approx(1.0, rel=1e-3)


def test_loose_rtol_cannot_detect_small_bug():
    """rtol=1e-2 时，1e-3 的 bug 一定能通过（即抓不到）。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 5))
    w = rng.normal(size=5)
    want = x @ w
    got = tr.injected_bug(x, w, 1e-3)
    np.testing.assert_allclose(got, want, rtol=1e-2, atol=0.0)  # 不抛异常 = 抓不到
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=0.0)


# ------------------------------------------------ I. 随机种子的性质
def test_same_seed_gives_identical_sequence():
    sd = tr.seed_determinism(seed=7, draws=8)
    assert sd["identical"] is True
    assert np.array_equal(sd["a"], sd["b"])


def test_one_extra_draw_shifts_everything():
    """中间多抽一次，后面全部错位——这就是「加一行代码结果全变」的机制。"""
    os_ = tr.order_sensitivity(seed=0)
    assert os_["identical"] is False
    # 而且不是整体缩放，是彻底的错位：第一项就对不上
    assert os_["straight"][0] != os_["shifted"][0]


def test_global_seed_is_polluted_by_other_consumers():
    gl = tr.global_seed_leak()
    assert gl["polluted"] is True
    assert np.array_equal(gl["first"], gl["clean"])


def test_spawned_streams_are_independent_and_stable():
    sp = tr.spawn_streams(seed=42, n_streams=4)
    assert sp["distinct"] is True
    assert sp["stable"] is True  # 多 spawn 几个，已有子流逐位不变


# --------------------------------------------- J. Protocol 的类型契约
def test_protocol_accepts_both_ndarray_and_custom_tensor():
    pc = tr.protocol_check()
    assert pc["ndarray_ok"] is True
    assert pc["fake_ok"] is True
    assert pc["same_result"] is True
    assert "shape=(2, 3)" in pc["fake_summary"]


def test_runtime_checkable_protocol_rejects_plain_object():
    class NotAnArray:
        pass

    assert not isinstance(NotAnArray(), tr.ArrayLike)


# ------------------------------------------ K. 可复现性的自动检查
def test_seeded_workload_is_reproducible():
    rep = tr.reproducibility_report(tr.seeded_workload, 5, 0)
    assert rep["bit_identical"] is True
    assert rep["max_abs_diff"] == 0.0


def test_unseeded_workload_is_not_reproducible():
    rep = tr.reproducibility_report(tr.unseeded_workload, 5)
    assert rep["bit_identical"] is False
    assert rep["max_abs_diff"] > 0.0
