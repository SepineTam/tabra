#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_quantile_reference.py

"""Stata/MP 18 在 fixed_sample 上执行 qreg y x z, quantile(q) 的独立参考值。"""

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, load_data


def fixed_sample() -> pd.DataFrame:
    """用确定的序列生成 97 行：x 与 z 离散，响应的三角项产生连续误差。"""
    i = np.arange(1, 98)
    x = (i % 17 - 8) / 4
    z = (i % 7 - 3) / 3
    y = 1.1 + 0.7 * x - 0.21 * z + np.sin(i * 0.7) + 0.6 * np.cos(i * 1.4) + 0.01 * (i % 5)
    return pd.DataFrame({"x": x, "z": z, "y": y})


# 每项依次为 e(b)、e(V) 的上三角、带宽/稀疏度/原始分位数/两个损失/R²，
# 最后为 r(table) 中 x 的 t、p 和 95% 区间。各数值均由 Stata 写出。
REFERENCE = {
    0.1: (
        (0.7229608298727765, -0.2019414873694986, -0.302825842494681),
        (0.001568462213363662, 1.672260611954151e-05, 7.259131292800966e-05, 0.005084384871396846, -5.16405478748341e-05, 0.002233887860470834),
        (0.07530297044161675, 1.550300404615613, -0.6331489648835981, 14.33549902236034, 22.77328718280205, 0.3705125260447147),
        (18.25482767664744, 1.154520462699189e-32, 0.6443265255292717, 0.8015951342162814),
    ),
    0.25: (
        (0.9156362859683502, -0.2161990994919315, 0.6164035474243077),
        (0.03176260339244685, 0.0003386460326156094, 0.001470031641581394, 0.1029628248540351, -0.001045762038219226, 0.04523800033611993),
        (0.1464485250453369, 4.833452942802304, 0.218193500008597, 31.13744595249497, 40.32781248065746, 0.2278915210828876),
        (5.137655138818924, 1.503935175940785e-06, 0.5617749891527433, 1.269497582783957),
    ),
    0.5: (
        (0.7240474627735392, -0.2276558925302165, 1.51424618417461),
        (0.0098595261217526, 0.0001051201428090583, 0.0004563169835575016, 0.03196100296549379, -0.0003246181682768353, 0.01404246498622629),
        (0.2114520725066164, 2.332158707352194, 1.133180123975607, 32.29436146857573, 47.68574140167869, 0.3227669211107439),
        (7.291871638988025, 9.482806909216868e-11, 0.5268946217012556, 0.9212003038458227),
    ),
    0.75: (
        (0.7059037487298417, -0.2198430349237467, 1.815136357386503),
        (0.0003279573393356188, 3.496610478081543e-06, 1.51784682116722e-05, 0.001063118588624211, -1.07977715615757e-05, 0.0004670944016706689),
        (0.1464485250453369, 0.4911431893506727, 2.051837844785741, 18.09477437430025, 37.86468016704718, 0.5221199731657116),
        (38.97954909809503, 7.944066195844364e-60, 0.6699467283631513, 0.7418607690965322),
    ),
    0.9: (
        (0.7042483937448442, -0.1992590317162955, 1.870793307553783),
        (0.0002010547322134701, 2.143602228111951e-06, 9.305182399304162e-06, 0.0006517464240318911, -6.619589835107085e-06, 0.0002863529141825424),
        (0.07530297044161675, 0.5550549498830888, 2.638482691653596, 7.595520763988079, 18.16926266995061, 0.5819576775369099),
        (49.66708999699714, 2.919877880463807e-69, 0.6760949083129046, 0.7324018791767837),
    ),
}


@pytest.mark.parametrize("q", REFERENCE)
def test_qreg_full_inference_matches_stata(q: float) -> None:
    """在不同分位点比较所有系数和完整协方差，同时验证拟合损失和系数推断。"""
    tab = load_data(fixed_sample())
    result = tab.est.qreg("y", ["x", "z"], quantile=q)
    expected_beta, expected_v, diagnostics, inference = REFERENCE[q]
    assert result.n_obs == 97 and result.df_inference == 94
    assert result.coef.values.index.tolist() == ["x", "z", "_cons"]
    np.testing.assert_allclose(result.coef.values, expected_beta, rtol=1e-11, atol=1e-13)
    variance = result.vcov.to_pandas().to_numpy()
    np.testing.assert_allclose(variance[np.triu_indices(3)], expected_v, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(
        [result.bwidth, result.sparsity, result.q_v, result.sum_adev, result.sum_rdev, result.pseudo_r2],
        diagnostics, rtol=1e-11, atol=1e-13,
    )
    assert result.f_r == pytest.approx(1 / diagnostics[1], rel=1e-11)
    lower, upper = result.conf_int()
    actual = [result.statistic.values["x"], result.p_value.values["x"], lower.values["x"], upper.values["x"]]
    np.testing.assert_allclose(actual, inference, rtol=1e-10, atol=0)


@pytest.mark.parametrize("q", [0.005, 0.995])
def test_unestimable_density_does_not_replace_last_result(q: float) -> None:
    """带宽跨越端点时明确失败，保留上一次成功估计的结果。"""
    tab = load_data(fixed_sample())
    previous = tab.est.qreg("y", ["x", "z"])
    with pytest.raises(ValueError, match="bandwidth"):
        tab.est.qreg("y", ["x", "z"], quantile=q, condition=Condition("x > 0"))
    assert tab.result is previous


def test_rank_flat_loss_and_zero_density_are_diagnosed() -> None:
    """共线、目标分位点的非唯一解和精确拟合的零稀疏度均给出可解释的错误。"""
    frame = fixed_sample()
    with pytest.raises(ValueError, match="rank"):
        load_data(frame.assign(duplicate=frame.x)).est.qreg("y", ["x", "duplicate"])
    with pytest.raises(ValueError, match="density"):
        load_data(frame.assign(y=2 + 3 * frame.x)).est.qreg("y", "x")
    # 单一常数回归元、偶数个不同响应：两个中央顺序统计量间的任何值都最优。
    flat = load_data(pd.DataFrame({"ones": np.ones(100), "y": np.arange(100)}))
    with pytest.raises(ValueError, match="uniquely"):
        flat.est.qreg("y", "ones", is_con=False)


def test_origin_constrained_fit_and_auxiliary_density() -> None:
    """过原点拟合的单系数是 y/x 以 x 为权重的分位数，密度用可移动截距的辅助拟合。"""
    frame = fixed_sample()
    frame["x"] += 3.1
    tab = load_data(frame)
    q = 0.35
    result = tab.est.qreg("y", "x", quantile=q, is_con=False)
    free = tab.est.qreg("y", "x", quantile=q)
    ratio = frame.y / frame.x
    order = np.argsort(ratio)
    weights = frame.x.iloc[order].cumsum().to_numpy()
    expected = ratio.iloc[order[np.searchsorted(weights, weights[-1] * q)]]
    assert result.coef.values.index.tolist() == ["x"]
    assert result.coefficient("x") == pytest.approx(expected)
    assert result.sparsity == pytest.approx(free.sparsity)
    assert result.std_error.values["x"] == pytest.approx(
        result.sparsity * np.sqrt(q * (1 - q) / np.dot(frame.x, frame.x))
    )
