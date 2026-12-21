#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/absorbed.py

"""固定效应残差化与系数协方差。"""

import numpy as np
import pandas as pd
from scipy import linalg, stats

from .iv_diagnostics import _score_meat
from .linear_iv import cluster_meat, iv_fit
from .reghdfe import (
    _compute_df_a,
    _map_partial_out,
    _remove_singletons,
)


def _nonnested_effects(codes, groups):
    """按实际类别映射判断嵌套关系；换列名或合并几个企业为一个簇不应改变判断。"""
    return [
        code
        for code in codes
        if not any(
            len(
                pd.DataFrame(
                    {"effect": code, "cluster": group.to_numpy()}
                ).drop_duplicates()
            )
            == len(np.unique(code))
            for _, group in groups.items()
        )
    ]


def _psd_block(matrix):
    """对多向聚类协方差的负特征值进行 Cameron–Gelbach–Miller 修正。"""
    if matrix.size:
        eigenvalues, eigenvectors = np.linalg.eigh((matrix + matrix.T) / 2)
        if eigenvalues[0] < 0:
            return (eigenvectors * eigenvalues.clip(min=0)) @ eigenvectors.T
    return matrix


def absorb_fit(
    frame,
    y,
    x,
    absorb,
    *,
    vce,
    cluster,
    is_con,
    endog=None,
    instruments=None,
    estimator="2sls",
):
    """迭代删除单例，根据共同样本投影所有数值列，返回原始入样行号。"""
    codes = [pd.factorize(frame[key])[0] for key in absorb]
    mask = _remove_singletons(codes, len(frame))
    df = frame.loc[mask]
    if df.empty:
        raise ValueError("No observations after singleton removal")
    codes = [v[mask] for v in codes]
    n = len(df)
    df_a = _compute_df_a(codes)
    variables = x + (endog or []) + (instruments or [])
    design = df[variables].to_numpy(dtype=float)
    response = df[y].to_numpy(dtype=float)
    # 吸收、识别、求解及 Wald 检验均在同一组归一化单位进行，最后再恢复斜率与协方差的单位。
    magnitudes = np.max(np.abs(design), axis=0)
    magnitudes = np.where(magnitudes > 0, magnitudes, 1)
    spread = (design / magnitudes).std(axis=0, ddof=1)
    scales = magnitudes * np.where(spread > 0, np.minimum(spread, 1), 1)
    scales = np.where(scales > 0, scales, magnitudes)
    standardized = design / scales
    yscale = np.max(np.abs(response)) or 1.0
    transformed_y, scaled = _map_partial_out(
        response / yscale, standardized, codes, tolerance=1e-12
    )
    yt = transformed_y * yscale
    # 投影以绝对迭代误差收敛，接近这一精度的残留方向不能重标度成有效解释变量。
    rank_tolerance = max(n * np.finfo(float).eps * 10, 1e-11 * np.sqrt(n))
    groups = df[cluster] if cluster else None
    if endog:
        p, e = len(x), len(endog)
        instrument_matrix = np.column_stack([scaled[:, :p], scaled[:, p + e :]])
        structural_matrix = scaled[:, : p + e]
        if (
            np.linalg.matrix_rank(instrument_matrix, tol=rank_tolerance)
            < instrument_matrix.shape[1]
            or np.linalg.matrix_rank(structural_matrix, tol=rank_tolerance)
            < structural_matrix.shape[1]
        ):
            raise ValueError(
                "Fixed effects absorb an instrument or a regressor; the IV model is not identified"
            )
        xt = scaled * scales
        diagnostic_df = df_a
        if groups is not None:
            # ivreghdfe 的 sdofminus 排除嵌套于任一簇的效应；有嵌套时吸收共同常数，
            # 效应全部嵌套时至少保留常数的一自由度。
            nonnested = _nonnested_effects(codes, groups)
            diagnostic_df = max(
                1, _compute_df_a(nonnested) - int(len(nonnested) != len(codes))
            )
        raw = iv_fit(
            yt,
            xt[:, :p],
            xt[:, p : p + e],
            xt[:, p + e :],
            endog + x,
            estimator=estimator,
            vce=vce,
            clusters=groups,
            absorbed_df=df_a,
            diagnostic_df=diagnostic_df,
        )
        raw.update(used_rows=df.index, N_hdfe=len(absorb))
        if is_con:
            # 在吸收空间外恢复总体截距，其 VCE 由系数和样本均值影响联合给出。
            slopes = raw["coef"]
            means = df[endog + x].to_numpy(float).mean(axis=0)
            intercept = response.mean() - means @ slopes
            if vce != "unadjusted":
                # 常数的稳健得分通过工具变量权重得到，使用与斜率相同的小样本校正。
                score_weights = raw.pop("score_weights")
                influence = (
                    np.column_stack([score_weights, 1 / n - score_weights @ means])
                    * raw["resid"][:, None]
                )
                full = (
                    cluster_meat(influence, groups, dof=len(slopes) + diagnostic_df)
                    if groups is not None
                    else n / (n - len(slopes) - df_a) * (influence.T @ influence)
                )
                # 回补展示截距不改变原结构方程斜率的聚类推断。
                full[:-1, :-1] = raw["covariance"]
            else:
                cross = -raw["covariance"] @ means
                full = np.block(
                    [
                        [raw["covariance"], cross[:, None]],
                        [
                            cross[None, :],
                            np.array([[raw["root_mse"] ** 2 / n - means @ cross]]),
                        ],
                    ]
                )
            raw.update(
                coef=np.r_[slopes, intercept],
                covariance=full,
                var_names=[*raw["var_names"], "_cons"],
            )
        raw["df_resid"] = raw["df_r"]
        raw["df_inference"] = (
            int(groups.nunique().min()) - 1 if groups is not None else raw["df_r"]
        )
        raw.pop("score_weights", None)
        raw["fitted"] = response - raw["resid"]
        return raw
    _, r, piv = linalg.qr(scaled, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(r)) > rank_tolerance))
    active = np.sort(piv[:rank])
    slopes = scaled[:, active]
    df_r = n - df_a - rank
    if df_r <= 0:
        raise ValueError("No residual degrees of freedom after absorbing fixed effects")
    beta = np.linalg.lstsq(slopes, yt, rcond=None)[0]
    resid = yt - slopes @ beta
    sigma2 = float(resid @ resid) / df_r
    ssr = float(resid @ resid)
    sst = float(np.sum((response - response.mean()) ** 2))
    within_sst = float(yt @ yt)
    weights = np.linalg.pinv(slopes).T
    estimates = np.zeros(len(x) + int(is_con))
    estimates[active] = beta / scales[active]
    units = scales[active]
    positions = list(active)
    if is_con:
        means = standardized[:, active].mean(axis=0)
        estimates[-1] = response.mean() - means @ beta
        weights = np.column_stack([weights, 1 / n - weights @ means])
        positions.append(len(x))
        units = np.r_[units, 1.0]
    influence = weights * resid[:, None]
    if vce == "unadjusted":
        block = sigma2 * (weights.T @ weights)
    elif vce == "robust":
        block = n / df_r * (influence.T @ influence)
    else:
        nonnested = _nonnested_effects(codes, groups)
        nested = len(nonnested) < len(codes)
        counted_effects = max(0, _compute_df_a(nonnested) - int(nested))
        cluster_count = int(groups.nunique().min())
        if cluster_count <= 1:
            raise ValueError(
                "Cluster inference requires at least two distinct clusters"
            )
        correction = (
            (n - 1)
            / (n - rank - counted_effects - int(nested))
            * cluster_count
            / (cluster_count - 1)
        )
        block = _score_meat(influence, groups) * correction
        if len(cluster) > 1:
            joint = _psd_block(block)
            if is_con and joint is not block:
                joint[:rank, :rank] = _psd_block(block[:rank, :rank])
            block = joint
    covariance = np.zeros((len(estimates), len(estimates)))
    covariance[np.ix_(positions, positions)] = block / units[:, None] / units[None, :]
    df_test = (
        min(cluster_count - 1, n - rank - counted_effects)
        if groups is not None
        else df_r
    )
    f = (
        float(beta @ np.linalg.pinv(block[:rank, :rank]) @ beta / rank)
        if rank
        else np.nan
    )
    r2 = 1 - ssr / sst if sst else np.nan
    return dict(
        coef=estimates,
        var_names=x + (["_cons"] if is_con else []),
        covariance=covariance,
        used_rows=df.index,
        n_obs=n,
        k_vars=len(estimates),
        df_model=rank,
        df_resid=df_r,
        df_inference=df_test,
        df_a=df_a,
        n_hdfe=len(absorb),
        N_hdfe=len(absorb),
        resid=resid,
        fitted=response - resid,
        SSR=ssr,
        SSE=sst - ssr,
        SST=sst,
        mse=sigma2,
        root_mse=np.sqrt(sigma2),
        f_stat=f,
        f_pval=stats.f.sf(f, rank, df_test) if rank else np.nan,
        r_squared=r2,
        r_squared_adj=1 - (1 - r2) * (n - 1) / df_r,
        r2_within=1 - ssr / within_sst if within_sst else np.nan,
    )
