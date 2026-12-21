#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/iv_diagnostics.py

"""线性 IV 诊断。Kleibergen–Paap (2006) 的秩检验使用白化规范相关矩阵的最弱奇异方向。
独立参考是 Baum、Schaffer、Stillman 的 ivreg2 与 Kleibergen、Schaffer 的 ranktest。
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import linalg, stats


def _score_meat(scores: np.ndarray, clusters: pd.DataFrame | None) -> np.ndarray:
    """未做有限样本缩放的 HC0 或多维聚类矩阵，保留不可识别的非正定情形。"""
    if clusters is None:
        return scores.T @ scores
    output = np.zeros((scores.shape[1], scores.shape[1]))
    for size in range(1, len(clusters.columns) + 1):
        for keys in combinations(clusters.columns, size):
            groups = pd.MultiIndex.from_frame(clusters[list(keys)])
            ids, labels = pd.factorize(groups)
            sums = np.zeros((len(labels), scores.shape[1]))
            np.add.at(sums, ids, scores)
            output += (-1) ** (size + 1) * (sums.T @ sums)
    return output


def _whiten(matrix: np.ndarray, values: np.ndarray) -> np.ndarray | None:
    """先标准化各矩的单位，再用正定 Cholesky 因子白化；奇异时不生成检验统计量。"""
    matrix = (matrix + matrix.T) / 2
    diagonal = np.diag(matrix)
    if not np.isfinite(matrix).all() or np.any(diagonal <= 0):
        return None
    scale = np.sqrt(diagonal)
    normalized = matrix / scale[:, None] / scale
    if np.linalg.matrix_rank(normalized, hermitian=True) < len(matrix):
        return None
    try:
        root = linalg.cholesky(normalized, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return None
    scaled_values = values / (scale if values.ndim == 1 else scale[:, None])
    return linalg.solve_triangular(root, scaled_values, lower=True, check_finite=False)


def _quadratic(moment: np.ndarray, covariance: np.ndarray) -> float | None:
    """用相应的矩协方差计算标准化二次型。"""
    whitened = _whiten(covariance, moment)
    return None if whitened is None else float(whitened @ whitened)


def _wald(moment: np.ndarray, scores: np.ndarray, clusters: pd.DataFrame | None) -> float | None:
    """用相应的矩条件协方差计算 Wald/LM 二次型。"""
    return _quadratic(moment, _score_meat(scores, clusters))


def _efficient_j(z: np.ndarray, x: np.ndarray, y: np.ndarray, omega: np.ndarray) -> float | None:
    """在给定矩协方差下最小化 GMM 准则；通过白化和 QR 处理结构参数的估计误差。"""
    if z.shape[1] == x.shape[1]:
        return 0.0
    weighted = _whiten(omega, z.T @ np.column_stack([y, x]))
    if weighted is None:
        return None
    response, gram = weighted[:, 0], weighted[:, 1:]
    if np.linalg.matrix_rank(gram) < x.shape[1]:
        return None
    error = response - gram @ np.linalg.lstsq(gram, response, rcond=None)[0]
    return float(error @ error)


def _pvalue(statistic: float | None, df: int) -> float | None:
    """只为可识别且具有正自由度的统计量提供卡方尾概率。"""
    return float(stats.chi2.sf(statistic, df)) if statistic is not None and df > 0 else None


def diagnose_iv(
    y: np.ndarray, included: np.ndarray, endog: np.ndarray, excluded: np.ndarray, names: list,
    residual: np.ndarray, *, vce: str, clusters: pd.DataFrame | None,
    diagnostic_df: int, gmm_omega: np.ndarray | None,
) -> dict:
    """计算第一阶段、识别、过度识别、内生性检验；各统计量公开名称及其协方差约定。"""
    n, p = endog.shape
    q = excluded.shape[1]
    z = np.column_stack([included, excluded])
    x = np.column_stack([endog, included])
    df_first = n - z.shape[1] - diagnostic_df
    surplus = q - p
    groups = clusters if vce == "cluster" else None
    included_q = np.linalg.qr(included, mode="reduced")[0]
    instruments = excluded - included_q @ (included_q.T @ excluded)
    reduced = endog - included_q @ (included_q.T @ endog)
    z_basis = np.linalg.qr(instruments, mode="reduced")[0]
    coefficients = z_basis.T @ reduced
    reduced_errors = reduced - z_basis @ coefficients
    group_count = int(groups.nunique().min()) if groups is not None else None
    scale = df_first / n if groups is None else df_first / (n - 1) * (group_count - 1) / group_count
    first = {}
    for j, name in enumerate(names[:p]):
        if (df_first <= 0 or np.linalg.norm(reduced_errors[:, j])
                <= np.finfo(float).eps * max(n, q) * np.linalg.norm(reduced[:, j])):
            f = None
        elif vce == "unadjusted":
            ssr = reduced_errors[:, j] @ reduced_errors[:, j]
            f = float((coefficients[:, j] @ coefficients[:, j]) * df_first / (ssr * q)) if ssr > 0 else None
        else:
            wald = _wald(coefficients[:, j], z_basis * reduced_errors[:, [j]], groups)
            f = wald * scale / q if wald is not None else None
        first[name] = f

    endog_basis = np.linalg.qr(reduced, mode="reduced")[0]
    left, singular, right_t = np.linalg.svd(z_basis.T @ endog_basis, full_matrices=True)
    lm = weak = None
    if df_first > 0 and 1 - singular[0] > np.finfo(float).eps * max(n, q):
        if vce == "unadjusted":
            squared = singular[-1] ** 2
            lm = float(n * squared)
            weak = float(df_first / q * squared / (1 - squared))
        elif p == 1 or singular[-2] - singular[-1] > np.finfo(float).eps * max(n, q):
            # 若最弱奇异方向不唯一，稳健得分检验随所选基底改变，保留缺失。
            # 投影到秩 p−1 原假设的正交补，直接构造 q−p+1 维得分，
            # 从而无需显式构造 (q*p)² 的 Kronecker 协方差矩阵。
            weak_z = z_basis @ left[:, p - 1:]
            weak_y = endog_basis @ right_t[-1]
            moment = weak_z.T @ weak_y
            lm = _wald(moment, weak_z * weak_y[:, None], groups)
            weak_error = weak_y - z_basis @ (z_basis.T @ weak_y)
            wald = _wald(moment, weak_z * weak_error[:, None], groups)
            weak = wald * scale / q if wald is not None else None

    j = None
    use_homoskedastic_j = vce == "unadjusted" and gmm_omega is None
    if surplus > 0:
        if use_homoskedastic_j:
            ssr = residual @ residual
            moment = np.linalg.qr(z, mode="reduced")[0].T @ residual
            j = float(n * (moment @ moment) / ssr) if ssr > 0 else None
        elif gmm_omega is not None:
            # 二步 GMM 沿用第一步残差构造的权重，CUE 在最终估计处取自身的目标函数值。
            j = _quadratic(z.T @ residual, gmm_omega)
        else:
            omega = _score_meat(z * residual[:, None], groups)
            j = _efficient_j(z, x, y, omega)

    # 同一受限权重下比较额外内生性矩条件的增量 J（Hayashi, 2000, 第 220 页）。
    # 在全部内生变量外生的原假设下，用 OLS 的一致残差构造扩展矩协方差。
    z_extended = np.column_stack([z, endog])
    ols_error = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    if vce == "unadjusted":
        omega_full = (ols_error @ ols_error) / n * (z_extended.T @ z_extended)
    else:
        omega_full = _score_meat(z_extended * ols_error[:, None], groups)
    base_j = _efficient_j(z, x, y, omega_full[:z.shape[1], :z.shape[1]])
    extended_j = _efficient_j(z_extended, x, y, omega_full)
    c = max(0.0, extended_j - base_j) if extended_j is not None and base_j is not None else None

    rank_name = "Anderson canonical-correlation LM" if vce == "unadjusted" else "Kleibergen-Paap rk LM"
    weak_name = "Cragg-Donald Wald F" if vce == "unadjusted" else "Kleibergen-Paap rk Wald F"
    j_name = "Sargan" if use_homoskedastic_j else "Hansen J"
    c_name = "Difference-in-Sargan C" if vce == "unadjusted" else "Difference-in-Hansen C"
    return dict(
        first_stage_f=min(first.values()) if all(v is not None for v in first.values()) else None,
        first_stage_f_by_variable=first, first_stage_df_num=q, first_stage_df_denom=(
            group_count - 1 if group_count is not None else df_first
        ), idstat=lm, idpval=_pvalue(lm, surplus + 1), idstat_df=surplus + 1, idstat_name=rank_name, widstat=weak,
        widstat_name=weak_name, j_stat=j, j_pval=_pvalue(j, surplus), j_df=surplus,
        j_stat_name=j_name, endog_test_stat=c, endog_test_pval=_pvalue(c, p), endog_test_df=p, endog_test_name=c_name,
        diagnostic_vce=f"{vce} excluded-instrument F; {rank_name}; {weak_name}; {j_name}; {c_name}",
    )
