#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/tobit.py

"""正态 Tobit 模型：左删失、右删失、双侧删失或普通高斯回归。"""

import numpy as np
from scipy import optimize, special, stats

from .base import BaseModel


def _likelihood(params, design, observed, side, *, information=False):
    """返回逐行对数似然、关于 beta/log(sigma) 的得分及可选的观测信息矩阵。"""
    log_sigma = params[-1]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        sigma = np.exp(log_sigma)
        z = (observed - design @ params[:-1]) / sigma
    if not np.isfinite(z).all() or not np.isfinite(sigma) or sigma == 0:
        raise FloatingPointError("Non-finite trial Tobit parameters")

    ll = -0.5 * z**2 - log_sigma - 0.5 * np.log(2 * np.pi)
    score_mean = z / sigma
    score_scale = z**2 - 1
    w_mm = np.full(len(z), 1 / sigma**2)
    w_ms = 2 * z / sigma
    w_ss = 2 * z**2
    censored = side != 0
    if censored.any():
        sign = side[censored]
        t = sign * z[censored]
        log_cdf = special.log_ndtr(t)
        mills = np.empty_like(t)
        left = t < 0
        mills[left] = np.sqrt(2 / np.pi) / special.erfcx(-t[left] / np.sqrt(2))
        mills[~left] = np.exp(stats.norm.logpdf(t[~left]) - log_cdf[~left])
        curvature = mills * (mills + t)
        ll[censored] = log_cdf
        score_mean[censored] = -sign * mills / sigma
        score_scale[censored] = -t * mills
        w_mm[censored] = curvature / sigma**2
        w_ms[censored] = sign * (t * curvature - mills) / sigma
        w_ss[censored] = t * (t * curvature - mills)
    scores = np.column_stack((design * score_mean[:, None], score_scale))
    if not information:
        return ll, scores, None
    size = len(params)
    info = np.empty((size, size))
    info[:-1, :-1] = design.T @ (w_mm[:, None] * design)
    info[:-1, -1] = info[-1, :-1] = design.T @ w_ms
    info[-1, -1] = w_ss.sum()
    return ll, scores, info


def _estimate(design, observed, side, max_iter, tol):
    """在已标准化的数据上求极大似然，无删失时使用精确的最小二乘解。"""
    beta = np.linalg.lstsq(design, observed, rcond=None)[0]
    residual = observed - design @ beta
    sigma = np.linalg.norm(residual) / np.sqrt(len(residual))
    if not (side != 0).any() and sigma <= np.finfo(float).eps * max(
        1.0, np.max(np.abs(observed))
    ):
        raise ValueError("Tobit requires positive residual variance")
    initial = np.append(beta, np.log(max(sigma, 0.1)))
    if not side.any():
        initial[-1] = np.log(sigma)
        return initial

    def objective(params):
        """给优化器同时提供负对数似然和解析梯度。"""
        try:
            ll, scores, _ = _likelihood(params, design, observed, side)
        except FloatingPointError:
            return np.inf, np.zeros_like(params)
        return -ll.sum(), -scores.sum(axis=0)

    fit = optimize.minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-13, "gtol": tol},
    )
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"Tobit failed to converge: {fit.message}")
    return fit.x


class TobitModel(BaseModel):
    """对潜在正态响应使用删失事件的概率拟合回归。"""

    def fit(
        self,
        df,
        y,
        x,
        ll=None,
        ul=None,
        vce="unadjusted",
        is_con=True,
        max_iter=200,
        tol=1e-8,
    ):
        """以原始系数量纲返回估计、协方差、似然和实际删失观测数。"""
        frame = self._prepare_df(df, y, x)
        values = frame[y].to_numpy(dtype=float)
        design = frame[x].to_numpy(dtype=float)
        names = list(x)
        if is_con:
            design = np.column_stack((design, np.ones(len(frame))))
            names.append("_cons")
        n, k = design.shape
        xscale = np.max(np.abs(design), axis=0) if n else np.ones(k)
        if (n <= k or not np.isfinite(values).all() or not np.isfinite(design).all()
                or np.any(xscale == 0) or (k and np.linalg.matrix_rank(design / xscale) < k)):
            raise ValueError(
                "Tobit requires independent regressors and positive residual degrees of freedom"
            )
        if any(bound is not None and not np.isfinite(bound) for bound in (ll, ul)):
            raise ValueError("Censoring bounds must be finite")
        if ll is not None and ul is not None and ll >= ul:
            raise ValueError("ll must be smaller than ul")
        side = np.zeros(n, dtype=int)
        observed = values.copy()
        if ll is not None:
            side[values <= ll] = 1
            observed[values <= ll] = ll
        if ul is not None:
            side[values >= ul] = -1
            observed[values >= ul] = ul
        if np.all(side == 1) or np.all(side == -1):
            raise ValueError(
                "A sample entirely censored on one side cannot identify the model"
            )
        yscale = np.std(observed) or 1.0
        X, response = design / xscale, observed / yscale
        theta = _estimate(X, response, side, max_iter, tol)
        terms, scores, info = _likelihood(theta, X, response, side, information=True)
        np.linalg.cholesky(info)
        variance = np.linalg.inv(info)
        if vce == "robust":
            variance = (n / (n - 1)) * variance @ (scores.T @ scores) @ variance.T
        elif vce != "unadjusted":
            raise ValueError("Tobit supports unadjusted and robust covariance")
        rescale = np.append(yscale / xscale, 1.0)
        variance *= np.outer(rescale, rescale)
        beta = theta[:-1] * rescale[:-1]
        sigma = yscale * np.exp(theta[-1])
        n_unc = int(np.sum(side == 0))
        loglik = float(terms.sum() - n_unc * np.log(yscale))
        null = np.ones((n, int(is_con)))
        null_params = _estimate(null, response, side, max_iter, tol)
        null_ll = float(
            _likelihood(null_params, null, response, side)[0].sum()
            - n_unc * np.log(yscale)
        )
        df_m = k - int(is_con)
        chi2 = 2 * (loglik - null_ll)
        if vce == "robust" and df_m:
            slopes = beta[:df_m]
            chi2 = float(slopes @ np.linalg.solve(variance[:df_m, :df_m], slopes))
        return dict(
            coef=beta,
            var_names=names,
            covariance=variance[:-1, :-1],
            vce=vce,
            # Tobit 按斜率个数计算系数 t 检验自由度，截距和尺度不计入 df_m。
            df_resid=n - df_m,
            n_obs=n,
            sigma=sigma,
            var_e=sigma**2,
            se_sigma=sigma * np.sqrt(variance[-1, -1]),
            ll=loglik,
            ll_0=null_ll,
            pseudo_r2=self._pseudo_r_squared(loglik, null_ll),
            chi2=chi2,
            chi2_pval=stats.chi2.sf(max(0.0, chi2), df_m) if df_m else 1.0,
            n_unc=n_unc,
            n_lc=int(np.sum(side == 1)),
            n_rc=int(np.sum(side == -1)),
            k_vars=k,
            df_m=df_m,
            ll_limit=ll,
            ul_limit=ul,
            converged=True,
            y_name=y,
        )
