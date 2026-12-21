#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/newey.py

"""Newey 两步最小距离 IV Tobit。参数和协方差在结构方程的原始尺度返回。"""

import numpy as np
import pandas as pd
from scipy import stats

from .tobit import TobitModel, _likelihood


def fit_ivtobit_twostep(df, y, exog, endog, instruments, *, is_con, ll, ul, vce):
    """用第一阶段、约化式删失模型和校正权重估计结构方程。"""
    n = len(df)
    included = df[exog].to_numpy(float)
    if is_con:
        included = np.column_stack([included, np.ones(n)])
    end = df[endog].to_numpy(float)
    z = np.column_stack([included, df[instruments].to_numpy(float)])
    p, q = end.shape[1], z.shape[1]
    if q < included.shape[1] + p or n <= q or np.linalg.matrix_rank(z) != q:
        raise ValueError("Insufficient independent instruments")
    ztz_inv = np.linalg.inv(z.T @ z)
    pi = np.linalg.lstsq(z, end, rcond=None)[0]
    residuals = end - z @ pi
    mapping = np.column_stack([pi, np.eye(q)[:, : included.shape[1]]])
    if np.linalg.matrix_rank(mapping) != mapping.shape[1]:
        raise ValueError("The instruments do not identify the structural equation")
    outcome = df[y].to_numpy(float)

    def auxiliary(matrix):
        """拟合辅助删失回归，列名按位置生成以避免方程之间的重名。"""
        names = [f"x{i}" for i in range(matrix.shape[1])]
        frame = pd.DataFrame(matrix, columns=names)
        frame["response"] = outcome
        return TobitModel().fit(frame, "response", names, ll=ll, ul=ul, is_con=False)

    rf = auxiliary(np.column_stack([z, residuals]))
    aug = np.column_stack([end, included, residuals])
    structural = auxiliary(aug)
    difference = structural["coef"][:p] - rf["coef"][q:]
    correction = residuals @ difference
    omega = rf["covariance"][:q, :q] + (correction @ correction) / (n - q) * ztz_inv
    if vce == "robust":
        # 约化式和第一阶段的观测影响共同决定异方差稳健的权重。
        design = np.column_stack([z, residuals])
        params = np.r_[rf["coef"], np.log(rf["sigma"])]
        side = np.zeros(n, dtype=int)
        observed = outcome.copy()
        if ll is not None:
            side[outcome <= ll] = 1
            observed[outcome <= ll] = ll
        if ul is not None:
            side[outcome >= ul] = -1
            observed[outcome >= ul] = ul
        _, scores, info = _likelihood(params, design, observed, side, information=True)
        covariance = np.linalg.inv(info)
        influence = scores @ covariance[:, :q] - (z @ ztz_inv) * correction[:, None]
        omega = influence.T @ influence
    weighted = np.linalg.solve(omega, mapping)
    variance = np.linalg.inv(mapping.T @ weighted)
    beta = variance @ weighted.T @ rf["coef"][:q]
    gamma = structural["coef"][-p:]
    wald = float(gamma @ np.linalg.solve(structural["covariance"][-p:, -p:], gamma))
    return dict(
        coef=beta,
        var_names=endog + exog + (["_cons"] if is_con else []),
        covariance=variance,
        n_obs=n,
        method="twostep",
        n_lc=rf["n_lc"],
        n_rc=rf["n_rc"],
        n_unc=rf["n_unc"],
        endog_test_stat=wald,
        endog_test_pval=stats.chi2.sf(wald, p),
        converged=rf["converged"] and structural["converged"],
    )
