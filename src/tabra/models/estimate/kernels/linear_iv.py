#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/linear_iv.py

"""线性 IV 的投影、矩条件和 Wald 诊断。矩阵大小按变量数而非样本量增长。"""

import numpy as np
from scipy import linalg, optimize

from .iv_diagnostics import _score_meat, diagnose_iv


def cluster_meat(scores, groups, *, dof=0):
    """按各聚类维度及其交集计算 Cameron–Gelbach–Miller 系数协方差的中间矩阵。"""
    count = int(groups.nunique().min())
    if count <= 1:
        raise ValueError("Cluster inference requires at least two distinct clusters")
    meat = _score_meat(scores, groups)
    if dof:
        n = len(scores)
        meat *= count / (count - 1) * (n - 1) / (n - dof)
    if len(groups.columns) > 1:
        # 多维聚类的包含排除估计可不半正定；按 CGM 特征值修正保留可用协方差。
        eigenvalues, eigenvectors = np.linalg.eigh((meat + meat.T) / 2)
        if eigenvalues[0] < 0:
            meat = (eigenvectors * eigenvalues.clip(min=0)) @ eigenvectors.T
    return meat


def residualize(values, controls):
    """减去对给定控制变量做最小二乘投影的拟合值。"""
    if controls.shape[1] == 0:
        return values
    return values - controls @ np.linalg.lstsq(controls, values, rcond=None)[0]


def iv_fit(
    y,
    included,
    endogenous,
    excluded,
    names,
    *,
    estimator,
    vce,
    clusters=None,
    fuller_alpha=1.0,
    kclass_k=None,
    absorbed_df=0,
    diagnostic_df=None,
):
    """用工具变量矩条件计算结构方程、协方差及可识别的辅助诊断。"""
    n = len(y)
    # 在共同数值尺度上判断秩与求解矩条件。倍乘一列不改变模型的识别或样本。
    scale_exog = np.max(np.abs(included), axis=0)
    scale_endog = np.max(np.abs(endogenous), axis=0)
    scale_iv = np.max(np.abs(excluded), axis=0)
    if any(np.any(scale == 0) for scale in (scale_exog, scale_endog, scale_iv)):
        raise ValueError("Zero-valued regressor or instrument")
    included = included / scale_exog
    endogenous = endogenous / scale_endog
    excluded = excluded / scale_iv
    units = np.r_[scale_endog, scale_exog]
    x = np.column_stack([endogenous, included])
    z = np.column_stack([included, excluded])
    k, num_instruments = x.shape[1], z.shape[1]
    df = n - k - absorbed_df
    if df <= 0 or np.linalg.matrix_rank(z) != num_instruments or num_instruments < k:
        raise ValueError(
            "IV requires positive residual degrees of freedom and independent instruments"
        )
    q = np.linalg.qr(z, mode="reduced")[0]
    xhat = q @ (q.T @ x)
    projection_tol = max(z.shape) * np.finfo(float).eps * np.linalg.norm(x, ord=2)
    if np.linalg.matrix_rank(xhat, tol=projection_tol) < k:
        raise ValueError("The structural equation is underidentified")
    if estimator not in {"2sls", "liml", "gmm", "cue", "fuller", "kclass"}:
        raise ValueError(f"Unsupported IV estimator {estimator!r}")
    if vce not in {"unadjusted", "robust", "cluster"}:
        raise ValueError(f"Unsupported IV covariance {vce!r}")
    kappa = 1.0
    if estimator in {"liml", "fuller"} or (estimator == "cue" and vce == "unadjusted"):
        joined = np.column_stack([y, endogenous])
        mz = joined - q @ (q.T @ joined)
        mw = residualize(joined, included)
        kappa = linalg.eigvalsh(mw.T @ mw, mz.T @ mz)[0] if k < num_instruments else 1.0
        if estimator == "fuller":
            if n <= num_instruments + absorbed_df:
                raise ValueError(
                    "Fuller correction requires more observations than instruments and absorbed effects"
                )
            kappa -= fuller_alpha / (n - num_instruments - absorbed_df)
    elif estimator == "kclass":
        kappa = kclass_k

    effective = x - kappa * (x - xhat)
    beta = np.linalg.solve(effective.T @ x, effective.T @ y)
    residual = y - x @ beta
    zx = z.T @ x

    def moments(errors):
        """返回当前权重选择下的工具变量矩条件协方差。"""
        scores = z * errors[:, None]
        if vce == "cluster":
            return cluster_meat(scores, clusters)
        return scores.T @ scores

    gmm_omega = None
    if estimator == "gmm" or (estimator == "cue" and vce != "unadjusted"):
        if estimator == "cue":

            def criterion(candidate):
                """以候选系数的残差同时更新矩条件和权重。"""
                errors = y - x @ candidate
                g = z.T @ errors
                return float(g @ np.linalg.solve(moments(errors), g))

            opt = optimize.minimize(
                criterion,
                beta,
                method="Nelder-Mead",
                options={"maxiter": 5000, "xatol": 1e-9, "fatol": 1e-9},
            )
            if not opt.success:
                raise ValueError(f"CUE failed to converge: {opt.message}")
            beta = opt.x
            residual = y - x @ beta
        gmm_omega = moments(residual)
        w = np.linalg.inv(gmm_omega)
        weight = z @ (w @ zx)
        if estimator == "gmm":
            beta = np.linalg.solve(weight.T @ x, weight.T @ y)
            residual = y - x @ beta
    else:
        weight = effective
    bread = np.linalg.inv(weight.T @ x)
    ssr = float(residual @ residual)
    if vce == "unadjusted" and estimator not in {"gmm"}:
        covariance = ssr / (df if absorbed_df else n) * bread
    else:
        scores = weight * residual[:, None]
        if vce == "cluster":
            meat = cluster_meat(
                scores, clusters,
                dof=k + (absorbed_df if diagnostic_df is None else diagnostic_df) if absorbed_df else 0,
            )
        elif vce == "unadjusted":
            meat = (ssr / n) * (weight.T @ weight)
        else:
            meat = scores.T @ scores * (n / df if absorbed_df else 1.0)
        covariance = bread @ meat @ bread.T
    centered = y - y.mean() if "_cons" in names else y
    sst = centered @ centered
    r2 = 1 - ssr / sst if sst else np.nan
    diagnostics = diagnose_iv(
        y, included, endogenous, excluded, names, residual, vce=vce,
        clusters=clusters, diagnostic_df=absorbed_df if diagnostic_df is None else diagnostic_df,
        gmm_omega=gmm_omega,
    )
    return dict(
        coef=beta / units,
        var_names=names,
        covariance=covariance / units[:, None] / units[None, :],
        n_obs=n,
        fitted=x @ beta,
        resid=residual,
        k_vars=k,
        df_r=df,
        df_a=absorbed_df,
        df_m=k - int("_cons" in names),
        SSR=ssr,
        SST=sst,
        SSE=sst - ssr,
        root_mse=np.sqrt(ssr / (df if absorbed_df else n)),
        r_squared=r2,
        r_squared_adj=1 - (1 - r2) * (n - int("_cons" in names)) / df,
        **diagnostics,
        kappa=kappa,
        estimator=estimator,
        score_weights=(weight @ bread.T) / units,
    )
