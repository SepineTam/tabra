#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/qreg.py

"""线性分位数回归，方差公式见 Stata [R] qreg「Standard errors when residuals are i.i.d.」。"""

import numpy as np
from scipy import optimize, sparse, stats as sp_stats

from .base import BaseModel


class QuantileRegression(BaseModel):
    """最小化分位数检查损失，并用相邻分位数拟合估计残差零点密度。"""

    def fit(self, df, y, x, quantile=0.5, is_con=True):
        """用完整样本拟合一个分位点，返回系数、协方差、拟合值和损失统计。"""
        if isinstance(quantile, (bool, np.bool_)) or not 0 < quantile < 1:
            raise ValueError("quantile must lie strictly between 0 and 1")
        frame = self._prepare_df(df, y, x)
        response = frame[y].to_numpy(dtype=float)
        design = frame[x].to_numpy(dtype=float)
        names = list(x)
        if is_con:
            design = np.column_stack([design, np.ones(len(frame))])
            names.append("_cons")
        n, k = design.shape
        if k == 0 or n <= k or n < 3 or not np.isfinite(response).all() or not np.isfinite(design).all():
            raise ValueError("qreg requires a finite sample with more observations than coefficients")

        # 缩放设计列与因变量，使线性规划的绝对可行性容差与实际量纲分开。
        x_scale = np.max(np.abs(design), axis=0)
        if np.any(x_scale == 0):
            raise ValueError("qreg: design matrix is rank deficient")
        scaled_x = design / x_scale
        if np.linalg.matrix_rank(scaled_x) < k:
            raise ValueError("qreg: design matrix is rank deficient")
        origin = response[0] if is_con else 0.0
        centered_y = response - origin
        y_scale = np.max(np.abs(centered_y))
        if not np.isfinite(y_scale) or y_scale == 0:
            raise ValueError("qreg: outcome has no identifiable finite scale")
        scaled_y = centered_y / y_scale

        h = self._bandwidth(n, quantile)
        beta_scaled = self._solve_lp(scaled_x, scaled_y, quantile)
        fitted = origin + y_scale * (scaled_x @ beta_scaled)
        resid = response - fitted
        beta = y_scale * beta_scaled / x_scale
        if is_con:
            beta[-1] += origin

        # 即使目标模型限制为过原点，相邻条件分位数也需要能自由平移。
        # Stata qreg 的默认模型自带截距；无截距选项是此接口的扩展。
        auxiliary = scaled_x
        if not is_con:
            candidate = np.column_stack([scaled_x, np.ones(n)])
            if np.linalg.matrix_rank(candidate) > k:
                auxiliary = candidate
        lower = self._solve_lp(auxiliary, scaled_y, quantile - h)
        upper = self._solve_lp(auxiliary, scaled_y, quantile + h)
        difference = float(np.mean(auxiliary @ (upper - lower)))
        if not np.isfinite(difference) or difference <= np.finfo(float).eps * max(1, auxiliary.shape[1]):
            raise ValueError("qreg: adjacent conditional quantiles do not identify a positive density")
        sparsity = y_scale * (difference / (2 * h))

        # X = Q R。在原参数量纲上计算 R^{-1} R^{-T}，避免直接对 X'X 求逆。
        r = np.linalg.qr(scaled_x, mode="r")
        inverse = np.linalg.solve(r, np.eye(k)) / x_scale[:, None]
        scores = (np.sqrt(quantile * (1 - quantile)) * sparsity) * inverse
        vce = scores @ scores.T
        if not np.isfinite(vce).all():
            raise ValueError("qreg: coefficient covariance is outside numeric range")
        std_err = np.sqrt(np.diag(vce))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_stat = np.divide(beta, std_err, out=np.full_like(beta, np.nan), where=std_err > 0)

        # Stata qreg 的原始损失基准取排序后第 floor((n+1)tau) 个次序统计量。
        raw_position = max(1, min(n, int(np.floor((n + 1) * quantile))))
        q_y = float(np.partition(response, raw_position - 1)[raw_position - 1])
        sum_adev = self._loss(resid, quantile)
        sum_rdev = self._loss(response - q_y, quantile)
        df_resid = n - k
        return dict(
            covariance=vce, coef=beta, std_err=std_err, t_stat=t_stat,
            p_value=2 * sp_stats.t.sf(np.abs(t_stat), df_resid), vce=vce,
            n_obs=n, k_vars=k, df_model=self._model_df(k, is_con=is_con),
            df_resid=df_resid, var_names=names, y_name=y, quantile=quantile, q_v=q_y,
            pseudo_r2=1 - sum_adev / sum_rdev if sum_rdev else np.nan,
            sum_adev=sum_adev, sum_rdev=sum_rdev,
            f_r=1 / sparsity, sparsity=sparsity, bwidth=h, resid=resid, fitted=fitted,
        )

    @staticmethod
    def _bandwidth(n: int, tau: float) -> float:
        """Hall–Sheather 概率带宽，采用 Stata qreg 默认的 95% 水平。"""
        z = sp_stats.norm.ppf(tau)
        curvature = 1.5 * sp_stats.norm.pdf(z) ** 2 / (2 * z ** 2 + 1)
        h = n ** (-1 / 3) * sp_stats.norm.ppf(0.975) ** (2 / 3) * np.cbrt(curvature)
        if h <= 0 or tau - h <= 0 or tau + h >= 1:
            raise ValueError("qreg: sample too small for the Hall-Sheather bandwidth at this quantile")
        return float(h)

    @staticmethod
    def _loss(residuals: np.ndarray, tau: float) -> float:
        """对正负残差分别赋予 tau 和 1−tau 的权重。"""
        return float(np.sum(np.where(residuals >= 0, tau * residuals, (tau - 1) * residuals)))

    @staticmethod
    def _solve_lp(design: np.ndarray, response: np.ndarray, tau: float) -> np.ndarray:
        """分解正负残差，用稀疏线性约束求全局最优分位数系数。"""
        n, k = design.shape
        identity = sparse.eye(n, format="csc")
        constraint = sparse.hstack([sparse.csc_matrix(design), identity, -identity], format="csc")
        costs = np.concatenate([np.zeros(k), np.full(n, tau), np.full(n, 1 - tau)])
        solution = optimize.linprog(costs, A_eq=constraint, b_eq=response, method="highs",
                                    bounds=[(None, None)] * k + [(0, None)] * (2 * n),
                                    options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        if not solution.success:
            raise ValueError(f"qreg: linear optimization failed at quantile {tau:g}: {solution.message}")
        beta = solution.x[:k]
        QuantileRegression._check_unique(design, response - design @ beta, solution.eqlin.marginals, tau)
        return beta

    @staticmethod
    def _check_unique(design: np.ndarray, residual: np.ndarray, dual: np.ndarray, tau: float) -> None:
        """用互补松弛检验最优系数的唯一性，避免将平坦损失区间中的任意端点当作唯一系数。"""
        # 严格位于对偶边界内部的观测对所有最优解都必须有零残差。
        interior = (dual > tau - 1 + 1e-8) & (dual < tau - 1e-8)
        equalities = design[interior]
        k = design.shape[1]
        if len(equalities) >= k and np.linalg.matrix_rank(equalities) == k:
            return
        # 对偶边界处的零残差仅限制系数能移动的方向。检验最优面是否存在非零可行方向。
        edge = ~interior & (np.abs(residual) <= 1e-9)
        inequalities = design[edge] * np.where(dual[edge] > tau - 0.5, 1., -1.)[:, None]
        for unit in np.eye(k):
            for direction in (unit, -unit):
                extent = optimize.linprog(
                    direction, A_ub=inequalities, b_ub=np.zeros(len(inequalities)),
                    A_eq=equalities, b_eq=np.zeros(len(equalities)), bounds=[(-1., 1.)] * k, method="highs",
                )
                if not extent.success or extent.fun < -1e-7:
                    raise ValueError(f"qreg: coefficients are not uniquely identified at quantile {tau:g}")
