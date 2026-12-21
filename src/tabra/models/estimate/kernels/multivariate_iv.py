#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/multivariate_iv.py

"""多个内生变量的联合正态三角方程。参考 Stata [R] ivprobit / ivtobit 的 Methods and formulas。"""

import numpy as np
from scipy import linalg, optimize, special, stats
from statsmodels.tools.numdiff import approx_fprime, approx_hess3


def multivariate_fit(
    df,
    y_name,
    exog,
    endog,
    instruments,
    *,
    probit,
    is_con,
    vce,
    ll=None,
    ul=None,
):
    """Cholesky 参数化保持第一阶段协方差正定；按观测得分计算稳健 VCE。"""
    y = df[y_name].to_numpy(float)
    d = df[endog].to_numpy(float)
    n, p = d.shape
    # 对因变量和各解释变量仅缩放单位，保持无截距模型的原点。
    yscale = 1.0 if probit else float(np.std(y)) or 1.0
    y = y / yscale
    ll = None if ll is None else ll / yscale
    ul = None if ul is None else ul / yscale
    dscale = np.max(np.abs(d), axis=0)
    if np.any(dscale == 0):
        raise ValueError("Endogenous variables must vary")
    d = d / dscale
    x = df[exog].to_numpy(float)
    z = df[exog + instruments].to_numpy(float)
    if is_con:
        x = np.column_stack([x, np.ones(n)])
        z = np.column_stack([z, np.ones(n)])
    xscale = np.max(np.abs(x), axis=0)
    zscale = np.max(np.abs(z), axis=0)
    if np.any(xscale == 0) or np.any(zscale == 0):
        raise ValueError("Exogenous variables and instruments must vary")
    x, z = x / xscale, z / zscale
    design = np.column_stack([d, x])
    units = yscale / np.r_[dscale, xscale]
    names = endog + exog + (["_cons"] if is_con else [])
    q, k = z.shape[1], design.shape[1]
    if len(instruments) < p or np.linalg.matrix_rank(z) != q:
        raise ValueError(
            "Independent excluded instruments are required for each endogenous variable"
        )
    pi0 = np.linalg.lstsq(z, d, rcond=None)[0]
    if np.linalg.matrix_rank(np.column_stack([z @ pi0, x])) != k:
        raise ValueError("Instruments do not identify the structural equation")
    resid0 = d - z @ pi0
    chol0 = np.linalg.cholesky(resid0.T @ resid0 / n)
    lower = np.tril_indices(p)
    diagonal = lower[0] == lower[1]
    packed = chol0[lower].copy()
    packed[diagonal] = np.log(packed[diagonal])
    k_main = k + p + int(not probit)
    first_offset = k_main + q * p
    left = y <= ll if ll is not None else np.zeros(n, bool)
    right = y >= ul if ul is not None else np.zeros(n, bool)
    uncensored = ~(left | right)
    if left.all() or right.all():
        raise ValueError(
            "IV Tobit cannot identify a model censored entirely on one side"
        )

    def unpack(theta):
        """从协方差的自由参数还原 Cholesky 三角阵和第一阶段残差。"""
        pi = theta[k_main:first_offset].reshape(q, p)
        entries = theta[first_offset:].copy()
        entries[diagonal] = np.exp(entries[diagonal])
        chol = np.zeros((p, p))
        chol[lower] = entries
        return d - z @ pi, chol

    def contributions(theta):
        """返回每个观测的条件结果方程与第一阶段的联合对数密度。"""
        errors, chol = unpack(theta)
        eta = design @ theta[:k] + errors @ theta[k : k + p]
        normalized = linalg.solve_triangular(
            chol, errors.T, lower=True, check_finite=False
        ).T
        reduced = (
            -0.5 * np.sum(normalized**2, axis=1)
            - np.log(np.diag(chol)).sum()
            - 0.5 * p * np.log(2 * np.pi)
        )
        if probit:
            outcome = special.log_ndtr(np.where(y == 1, eta, -eta))
        else:
            sigma = np.exp(theta[k + p])
            outcome = np.empty(n)
            outcome[uncensored] = (
                stats.norm.logpdf((y[uncensored] - eta[uncensored]) / sigma)
                - theta[k + p]
            )
            if left.any():
                outcome[left] = special.log_ndtr((ll - eta[left]) / sigma)
            if right.any():
                outcome[right] = special.log_ndtr((eta[right] - ul) / sigma)
        return outcome, reduced

    def objective(theta):
        """给优化器提供有限值域内的负对数似然。"""
        try:
            with np.errstate(all="ignore"):
                a, b = contributions(theta)
                value = -np.sum(a + b)
        except (ValueError, np.linalg.LinAlgError):
            return 1e100
        return value if np.isfinite(value) else 1e100

    def scores(theta):
        """按观测求联合似然得分，用于稳健三明治协方差。"""

        def joint(t):
            """每个观测的联合似然等于两个条件密度的对数和。"""
            outcome, reduced = contributions(t)
            return outcome + reduced

        return approx_fprime(theta, joint, centered=True)

    main0 = np.r_[
        np.linalg.lstsq(np.column_stack([design, resid0]), y, rcond=None)[0],
        [] if probit else [np.log(max(np.std(y), 1e-6))],
    ]
    nuisance = np.r_[pi0.ravel(), packed]
    initial = np.r_[main0, nuisance]
    opt = optimize.minimize(
        objective,
        initial,
        method="L-BFGS-B",
        options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-7},
    )
    theta = opt.x
    bread = np.linalg.inv(approx_hess3(theta, objective))
    if vce == "robust":
        score = scores(theta)
        covariance = bread @ (score.T @ score) @ bread.T * n / (n - 1)
    else:
        covariance = bread
    if not opt.success or not np.isfinite(theta).all():
        raise ValueError(f"Nonlinear IV optimization failed: {opt.message}")

    def structural(t):
        """probit 将斜率还原到结构误差方差为一的尺度；Tobit 直接使用原单位。"""
        if probit:
            _, chol = unpack(t)
            scale = np.sqrt(1 + np.sum((chol.T @ t[k : k + p]) ** 2))
            return t[:k] * units / scale
        return t[:k] * units

    coef = structural(theta)
    jac = np.atleast_2d(approx_fprime(theta, structural, centered=True))
    vbeta = jac @ covariance @ jac.T
    gamma = theta[k : k + p]
    wald = float(gamma @ np.linalg.solve(covariance[k : k + p, k : k + p], gamma))

    def auxiliary(t):
        """按无条件扰动尺度返回各内生变量的相关系数，或原始量纲的 Tobit 标准差。"""
        _, chol = unpack(t)
        vectors = t[k : k + p]
        vv = chol @ chol.T
        explained = np.sum((chol.T @ vectors) ** 2)
        if probit:
            return (vv @ vectors) / (np.sqrt(np.diag(vv)) * np.sqrt(1 + explained))
        return np.atleast_1d(yscale * np.sqrt(np.exp(2 * t[k + p]) + explained))

    components = auxiliary(theta)
    derivative = np.atleast_2d(approx_fprime(theta, auxiliary, centered=True))
    components_se = np.sqrt(np.diag(derivative @ covariance @ derivative.T))
    if probit:
        extra = dict(
            rho=components[0] if p == 1 else components,
            rho_se=components_se[0] if p == 1 else components_se,
        )
    else:
        extra = dict(
            sigma=components[0],
            sigma_se=components_se[0],
            n_lc=int(left.sum()),
            n_rc=int(right.sum()),
            n_unc=int(uncensored.sum()),
        )
    slopes = [i for i, term in enumerate(names) if term != "_cons"]
    chi2 = (
        float(
            coef[slopes] @ np.linalg.solve(vbeta[np.ix_(slopes, slopes)], coef[slopes])
        )
        if slopes
        else np.nan
    )
    extra.update(
        chi2=chi2, chi2_pval=stats.chi2.sf(chi2, len(slopes)), df_m=len(slopes)
    )
    return dict(
        coef=coef,
        var_names=names,
        covariance=vbeta,
        n_obs=n,
        converged=True,
        method="mle",
        ll=-objective(theta)
        - n * np.log(dscale).sum()
        - int(uncensored.sum()) * np.log(yscale),
        endog_test_stat=wald,
        endog_test_pval=stats.chi2.sf(wald, p),
        **extra,
    )
