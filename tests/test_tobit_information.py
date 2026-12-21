#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_tobit_information.py

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tabra import load_data
from tabra.models.estimate.kernels.tobit import _likelihood


def test_censored_normal_scores_and_information_by_differentiation() -> None:
    """逐观测差分核对双边删失得分，再用得分差分核对观测信息。"""
    design = np.column_stack((np.array([-1.0, 0.0, 1.0, 2.0, 3.0]), np.ones(5)))
    y = np.array([-1.0, 0.0, 0.7, 1.0, 1.0])
    side = np.array([1, 0, 0, -1, -1])
    theta = np.array([0.4, -0.2, 0.3])

    def reference(params):
        """直接用普通正态密度、左尾和右尾概率计算每行似然。"""
        loc, scale = design @ params[:-1], np.exp(params[-1])
        ordinary = stats.norm.logpdf(y, loc, scale)
        ordinary[side == 1] = stats.norm.logcdf(y[side == 1], loc[side == 1], scale)
        ordinary[side == -1] = stats.norm.logsf(y[side == -1], loc[side == -1], scale)
        return ordinary

    _, scores, information = _likelihood(theta, design, y, side, information=True)
    for i, step in enumerate(np.eye(3) * 1e-5):
        score = (reference(theta + step) - reference(theta - step)) / (2e-5)
        np.testing.assert_allclose(score, scores[:, i], atol=1e-8)
        upper = _likelihood(theta + step, design, y, side)[1].sum(axis=0)
        lower = _likelihood(theta - step, design, y, side)[1].sum(axis=0)
        np.testing.assert_allclose(
            -(upper - lower) / (2e-5), information[:, i], atol=1e-7
        )


@pytest.mark.parametrize("bounds", [{}, {"ll": -10.0, "ul": 10.0}])
def test_uncensored_tobit_homoskedastic_and_sandwich(bounds: dict) -> None:
    """无实际删失时，回归、尺度和 sandwich 均可用普通高斯似然独立验证。"""
    x = np.array([-2.0, -1.0, 0.0, 1.0, 3.0, 4.0])
    y = np.array([-1.0, -0.4, 1.0, 0.8, 2.0, 6.0])
    X = np.column_stack((x, np.ones(len(x))))
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    errors = y - X @ beta
    sigma2 = errors @ errors / len(x)
    tab = load_data(pd.DataFrame({"x": x, "y": y}))
    for vce in ["unadjusted", "robust"]:
        r = tab.est.tobit("y", "x", vce=vce, **bounds)
        expected = (
            bread * sigma2
            if vce == "unadjusted"
            else (
                len(x)
                / (len(x) - 1)
                * bread
                @ ((X * errors[:, None]).T @ (X * errors[:, None]))
                @ bread
            )
        )
        np.testing.assert_allclose(r.coef.values, beta)
        np.testing.assert_allclose(r.vcov.to_pandas(), expected)
