#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/likelihood.py

"""基于 statsmodels 的广义线性、二元、有序与多项选择模型。"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels import api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel


def likelihood_fit(name, df, y, x, is_con, **opts):
    """拟合似然模型并返回参数、联合协方差和对应的参数名称。"""
    design = df[x].astype(float).copy()
    response = df[y]
    if name in {"oprobit", "ologit"}:
        # 潜变量的位置由阈值识别。显示截距时以首个阈值为零点重参数化。
        levels = (
            pd.Categorical(response, ordered=True)
            .remove_unused_categories()
            .remove_unused_categories()
        )
        if len(levels.categories) < 2:
            raise ValueError("Ordered response requires at least two categories")
        fitted = OrderedModel(
            levels.codes, design, distr="probit" if name == "oprobit" else "logit"
        ).fit(method="bfgs", disp=False, maxiter=300)
        ensure_convergence(fitted)
        params = np.asarray(fitted.params)
        cov = np.asarray(fitted.cov_params())
        k = len(x)
        cuts = np.asarray(fitted.model.transform_threshold_params(params))[1:-1]
        terms = list(x)
        coef = params[:k]
        transform = np.eye(len(params))[:k]
        if is_con:
            terms.append("_cons")
            coef = np.r_[coef, -cuts[0]]
            transform = np.vstack([transform, -np.eye(len(params))[k]])
        cuts_transform = np.zeros((len(cuts), len(params)))
        cuts_transform[:, k] = 1
        for j in range(1, len(cuts)):
            cuts_transform[j:, k + j] = np.exp(params[k + j])
        if is_con:
            cuts_transform[:, k] = 0
        cut_cov = cuts_transform @ cov @ cuts_transform.T
        return dict(
            coef=coef,
            var_names=terms,
            covariance=transform @ cov @ transform.T,
            cutpoints=cuts - cuts[0] if is_con else cuts,
            cutpoint_se=np.sqrt(np.diag(cut_cov)),
            categories=levels.categories.tolist(),
            n_obs=len(df),
            converged=True,
            ll=fitted.llf,
            ll_0=fitted.llnull,
            pseudo_r2=fitted.prsquared,
            chi2=fitted.llr,
            chi2_pval=fitted.llr_pvalue,
        )
    if is_con:
        design["_cons"] = 1.0
    if design.shape[1] == 0 or np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Design matrix must contain independent regressors")
    if name == "mlogit":
        categories = sorted(response.unique())
        base = opts.get("base_outcome")
        if base is None:
            base = categories[0]
        if base not in categories or len(categories) < 2:
            raise ValueError(
                "Multinomial model requires at least two categories and a valid base outcome"
            )
        categories = [base] + [key for key in categories if key != base]
        codes = pd.Categorical(response, categories=categories).codes
        fitted = sm.MNLogit(codes, design).fit(method="newton", maxiter=300, disp=False)
        ensure_convergence(fitted)
        terms = [(category, term) for category in categories[1:] for term in design]
        return dict(
            coef=np.asarray(fitted.params).T.ravel(),
            var_names=terms,
            covariance=np.asarray(fitted.cov_params()),
            categories=categories,
            base_outcome=base,
            n_obs=len(df),
            ll=fitted.llf,
            ll_0=fitted.llnull,
            pseudo_r2=fitted.prsquared,
            chi2=fitted.llr,
            chi2_pval=fitted.llr_pvalue,
            converged=True,
        )
    response = response.astype(float)
    if name == "glm":
        family = opts.get("family", "gaussian")
        family_types = {
            "gaussian": sm.families.Gaussian,
            "binomial": sm.families.Binomial,
            "poisson": sm.families.Poisson,
            "gamma": sm.families.Gamma,
        }
        links = {
            "identity": sm.families.links.Identity,
            "log": sm.families.links.Log,
            "logit": sm.families.links.Logit,
            "probit": sm.families.links.Probit,
            "inverse": sm.families.links.InversePower,
        }
        permitted = {
            "gaussian": {"identity", "log", "inverse"},
            "binomial": {"logit", "log", "identity", "probit"},
            "poisson": {"log", "identity"},
            "gamma": {"identity", "log", "inverse"},
        }
        link = opts.get("link")
        if family not in family_types or (
            link is not None and link not in permitted[family]
        ):
            raise ValueError(
                f"Unsupported family/link combination: {family!r}, {link!r}"
            )
        if family == "binomial" and not response.between(0, 1).all():
            raise ValueError("Binomial responses must be in [0, 1]")
        if family == "poisson" and ((response < 0) | (response % 1 != 0)).any():
            raise ValueError("Poisson responses must be non-negative counts")
        if family == "gamma" and not (response > 0).all():
            raise ValueError("Gamma responses must be positive")
        family_obj = (
            family_types[family](link=links[link]()) if link else family_types[family]()
        )
        fitted = sm.GLM(response, design, family=family_obj).fit(maxiter=200)
        if not fitted.converged or not np.isfinite(fitted.llf):
            raise ValueError("GLM did not converge to a finite likelihood")
        ll, null = float(fitted.llf), float(fitted.llnull)
        extra = dict(
            family=family,
            link=family_obj.link.__class__.__name__.lower(),
            deviance=fitted.deviance,
            null_deviance=fitted.null_deviance,
            scale=fitted.scale,
        )
    else:
        if set(response.unique()) != {0, 1}:
            raise ValueError(
                "Binary response must have both 0 and 1 in the estimation sample"
            )
        model = (
            sm.Logit(response, design)
            if name == "logit"
            else sm.Probit(response, design)
        )
        fitted = model.fit(maxiter=200, disp=False)
        ensure_convergence(fitted)
        ll, null = fitted.llf, fitted.llnull
        extra = dict(y_true=response.to_numpy(), y_pred=np.asarray(fitted.predict()))
    chi2 = 2 * (ll - null)
    return dict(
        coef=np.asarray(fitted.params),
        var_names=list(design.columns),
        covariance=np.asarray(fitted.cov_params()),
        fitted=np.asarray(fitted.predict()),
        resid=response.to_numpy() - np.asarray(fitted.predict()),
        n_obs=len(df),
        ll=ll,
        ll_0=null,
        pseudo_r2=1 - ll / null if null else np.nan,
        chi2=chi2,
        chi2_pval=stats.chi2.sf(chi2, fitted.df_model),
        df_m=fitted.df_model,
        converged=True,
        **extra,
    )


def ensure_convergence(fitted):
    """优化失败或有限参数无法识别时终止，不将半成品放入会话。"""
    if (
        not fitted.mle_retvals.get("converged", False)
        or not np.isfinite(np.asarray(fitted.params)).all()
    ):
        raise ValueError("Maximum likelihood estimation did not converge")
