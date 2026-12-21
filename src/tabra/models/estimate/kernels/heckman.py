#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/heckman.py

# Scientific support: EST-HECKMAN in SCIENTIFIC_SUPPORT.csv.

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import minimize

from .base import BaseModel


class HeckmanModel(BaseModel):
    """Heckman selection model estimated via MLE or two-step."""

    def fit(self, df, y, x, select_x, select_var=None,
            is_con=True, method="mle", max_iter=500, tol=1e-8):
        """Fit a Heckman selection model.

        Args:
            df (pd.DataFrame): Input dataset.
            y (str): Outcome variable name.
            x (list[str]): Outcome equation independent variable names.
            select_x (list[str]): Selection equation independent variable names.
            select_var (str): Binary selection indicator variable name.
                If None, missing y values indicate non-selection.
            is_con (bool): Whether to include constant terms. Default True.
            method (str): Estimation method. One of "mle", "twostep". Default "mle".
            max_iter (int): Maximum optimizer iterations. Default 500.
            tol (float): Convergence tolerance. Default 1e-8.

        Returns:
            HeckmanResult: Estimation result.

        Example:
            >>> dta = load_data("auto")
            >>> result = HeckmanModel().fit(dta._df, "price", ["weight"], select_x=["mpg", "weight"])
        """
        # Only drop NaN from x and select_x (NOT y — y can be NaN for unselected)
        use_cols = list(x) + list(select_x)
        if select_var is not None:
            use_cols.append(select_var)
        # 选择方程允许未入选观测没有结果或结果方程协变量。
        if select_var is not None:
            chosen = df[select_var].eq(1)
        else:
            chosen = df[y].notna()
        required = list(dict.fromkeys([*select_x, *([select_var] if select_var is not None else [])]))
        valid = df[required].notna().all(axis=1) & (~chosen | df[[y, *x]].notna().all(axis=1))
        df = df.loc[valid]

        y_vec = df[y].values.astype(float)
        X_outcome = df[x].values.astype(float)
        X_select = df[select_x].values.astype(float)

        outcome_var_names = list(x)
        select_var_names = list(select_x)

        if is_con:
            X_outcome = np.column_stack([X_outcome, np.ones(X_outcome.shape[0])])
            outcome_var_names = outcome_var_names + ["_cons"]
            X_select = np.column_stack([X_select, np.ones(X_select.shape[0])])
            select_var_names = select_var_names + ["_cons"]

        # Determine selection indicator
        if select_var is not None:
            selected = df[select_var].values.astype(float)
            selected = (selected != 0).astype(float)
        else:
            selected = (~np.isnan(y_vec)).astype(float)

        n = len(y_vec)
        n_selected = int(np.sum(selected))
        n_nonselected = n - n_selected

        if method == "twostep":
            return self._fit_twostep(
                y_vec, X_outcome, X_select, selected,
                n, n_selected, n_nonselected,
                outcome_var_names, select_var_names,
                y, is_con)
        else:
            return self._fit_mle(
                y_vec, X_outcome, X_select, selected,
                n, n_selected, n_nonselected,
                outcome_var_names, select_var_names,
                y, is_con, max_iter, tol)

    def _fit_mle(self, y_vec, X_outcome, X_select, selected,
                 n, n_selected, n_nonselected,
                 outcome_var_names, select_var_names,
                 y_name, is_con, max_iter, tol):
        """最大化完整样本的联合似然，并由观测信息计算协方差。"""
        k_out = X_outcome.shape[1]
        k_sel = X_select.shape[1]

        # Separate selected and non-selected
        mask_sel = selected == 1
        mask_nsel = selected == 0
        y_obs = y_vec[mask_sel]
        X_out_obs = X_outcome[mask_sel]
        X_sel_obs = X_select[mask_sel]
        X_sel_nobs = X_select[mask_nsel]

        def log_likelihood(params):
            """将已选与未选观测的似然贡献相加。"""
            beta = params[:k_out]
            gamma = params[k_out:k_out + k_sel]
            athrho = params[k_out + k_sel]
            lnsigma = params[k_out + k_sel + 1]

            rho = np.tanh(athrho)
            sigma = np.exp(lnsigma)

            if sigma < 1e-10:
                return -1e15

            # Selected observations
            resid = y_obs - X_out_obs @ beta
            a = resid / sigma
            rho2 = rho ** 2
            denom = np.sqrt(max(1 - rho2, 1e-15))

            arg = (X_sel_obs @ gamma + rho * a) / denom
            arg = np.clip(arg, -20, 20)
            Phi_arg = sp_stats.norm.cdf(arg)
            Phi_arg = np.clip(Phi_arg, 1e-300, 1)

            ll_sel = np.sum(
                -0.5 * np.log(2 * np.pi)
                - np.log(sigma)
                - 0.5 * a ** 2
                + np.log(Phi_arg)
            )

            # Non-selected observations
            xb_nobs = X_sel_nobs @ gamma
            xb_nobs = np.clip(xb_nobs, -20, 20)
            Phi_neg = sp_stats.norm.cdf(-xb_nobs)
            Phi_neg = np.clip(Phi_neg, 1e-300, 1)
            ll_nobs = np.sum(np.log(Phi_neg))

            return ll_sel + ll_nobs

        def neg_ll(params):
            """返回优化所需的负对数似然。"""
            return -log_likelihood(params)

        # Initialize
        x0 = np.zeros(k_out + k_sel + 2)
        x0[:k_out] = np.linalg.lstsq(X_out_obs, y_obs, rcond=None)[0]
        resid_init = y_obs - X_out_obs @ x0[:k_out]
        x0[k_out + k_sel + 1] = np.log(max(np.std(resid_init), 0.1))

        # Optimize: first L-BFGS-B coarse search
        bounds = [(None, None)] * (k_out + k_sel) + [(-5, 5), (-5, 5)]
        res1 = minimize(neg_ll, x0, method='L-BFGS-B', bounds=bounds,
                        options={'maxiter': max_iter, 'ftol': 1e-12})

        # Then Nelder-Mead refinement
        res = minimize(neg_ll, res1.x, method='Nelder-Mead',
                       options={'maxiter': max_iter * 4, 'xatol': 1e-10,
                                'fatol': 1e-10})

        successful = [opt for opt in (res1, res) if opt.success and np.isfinite(opt.fun) and opt.fun < 1e14]
        if not successful:
            raise ValueError("Heckman likelihood failed to converge")
        best = min(successful, key=lambda opt: opt.fun)
        params_opt = best.x
        ll = -best.fun
        converged = True

        beta = params_opt[:k_out]
        gamma = params_opt[k_out:k_out + k_sel]
        athrho = params_opt[k_out + k_sel]
        lnsigma = params_opt[k_out + k_sel + 1]

        rho = np.tanh(athrho)
        sigma = np.exp(lnsigma)
        lambda_ = rho * sigma

        # Compute standard errors via numerical Hessian
        n_params = len(params_opt)
        h = 1e-5
        H = np.zeros((n_params, n_params))
        f0 = neg_ll(params_opt)
        for i in range(n_params):
            params_plus = params_opt.copy()
            params_plus[i] += h
            fi_plus = neg_ll(params_plus)

            params_minus = params_opt.copy()
            params_minus[i] -= h
            fi_minus = neg_ll(params_minus)

            H[i, i] = (fi_plus - 2 * f0 + fi_minus) / h**2

            for j in range(i + 1, n_params):
                params_pp = params_opt.copy()
                params_pp[i] += h
                params_pp[j] += h
                f_pp = neg_ll(params_pp)

                params_pm = params_opt.copy()
                params_pm[i] += h
                params_pm[j] -= h
                f_pm = neg_ll(params_pm)

                params_mp = params_opt.copy()
                params_mp[i] -= h
                params_mp[j] += h
                f_mp = neg_ll(params_mp)

                params_mm = params_opt.copy()
                params_mm[i] -= h
                params_mm[j] -= h
                f_mm = neg_ll(params_mm)

                H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * h**2)
                H[j, i] = H[i, j]

        try:
            V = np.linalg.inv(H)
            if not np.all(np.diag(V) > 0):
                V = np.linalg.pinv(H)
        except np.linalg.LinAlgError:
            V = np.linalg.pinv(H)

        se_all = np.sqrt(np.maximum(np.diag(V), 0))
        z_stat = params_opt / se_all
        p_value = 2 * (1 - sp_stats.norm.cdf(np.abs(z_stat)))

        # Split standard errors by component
        outcome_se = se_all[:k_out]
        select_se = se_all[k_out:k_out + k_sel]
        athrho_se = se_all[k_out + k_sel]
        lnsigma_se = se_all[k_out + k_sel + 1]

        outcome_z = z_stat[:k_out]
        select_z = z_stat[k_out:k_out + k_sel]

        outcome_p = p_value[:k_out]
        select_p = p_value[k_out:k_out + k_sel]

        # Wald chi2 test for outcome equation coefficients (excluding constant)
        df_m = k_out - 1 if is_con else k_out
        R = np.zeros((df_m, n_params))
        for i in range(df_m):
            R[i, i] = 1.0

        try:
            Rb = R @ params_opt
            RVR = R @ V @ R.T
            chi2 = float(Rb.T @ np.linalg.solve(RVR, Rb))
        except Exception:
            chi2 = 0.0
        chi2_pval = 1 - sp_stats.chi2.cdf(chi2, df_m) if df_m > 0 else 1.0

        # LR test of independent equations (rho=0)
        # Constrained model: rho=0, i.e. athrho=0
        params_constrained = params_opt.copy()
        params_constrained[k_out + k_sel] = 0.0  # athrho = 0

        # Re-run constrained optimization
        def neg_ll_constrained(params_free):
            """在选择误差与结果误差独立的约束下计算目标值。"""
            params_full = params_opt.copy()
            idx = 0
            for i in range(n_params):
                if i == k_out + k_sel:
                    continue
                params_full[i] = params_free[idx]
                idx += 1
            params_full[k_out + k_sel] = 0.0
            return -log_likelihood(params_full)

        x0_c = np.delete(params_opt, k_out + k_sel)
        res_c = minimize(neg_ll_constrained, x0_c, method='L-BFGS-B',
                         options={'maxiter': max_iter, 'ftol': 1e-12})
        ll_constrained = -res_c.fun
        lr_chi2 = 2 * (ll - ll_constrained)
        lr_chi2 = max(lr_chi2, 0)
        lr_pval = 1 - sp_stats.chi2.cdf(lr_chi2, 1)

        # Standard errors for rho/sigma via delta method
        # rho = tanh(athrho), se(rho) = se(athrho) * (1 - rho^2)
        rho_se = athrho_se * (1 - rho**2)
        # sigma = exp(lnsigma), se(sigma) = se(lnsigma) * sigma
        sigma_se = lnsigma_se * sigma
        # lambda = rho * sigma
        # var(lambda) = sigma^2 * var(rho) + rho^2 * var(sigma) + 2*rho*sigma*cov(rho,sigma)
        # Approximate: from V matrix
        idx_athrho = k_out + k_sel
        idx_lnsigma = k_out + k_sel + 1
        # delta method: lambda = tanh(a) * exp(s)
        # d(lambda)/d(a) = (1-tanh(a)^2) * exp(s) = (1-rho^2) * sigma
        # d(lambda)/d(s) = tanh(a) * exp(s) = rho * sigma
        J = np.array([(1 - rho**2) * sigma, rho * sigma])
        V_aux = V[np.ix_([idx_athrho, idx_lnsigma], [idx_athrho, idx_lnsigma])]
        lambda_se = np.sqrt(max(float(J @ V_aux @ J.T), 0))

        return dict(
            coef=beta, var_names=outcome_var_names, covariance=V[:k_out, :k_out],
            outcome_coef=beta,
            outcome_se=outcome_se,
            outcome_z=outcome_z,
            outcome_p=outcome_p,
            select_coef=gamma,
            select_se=select_se,
            select_z=select_z,
            select_p=select_p,
            athrho=athrho,
            athrho_se=athrho_se,
            lnsigma=lnsigma,
            lnsigma_se=lnsigma_se,
            rho=rho,
            rho_se=rho_se,
            sigma=sigma,
            sigma_se=sigma_se,
            lambda_=lambda_,
            lambda_se=lambda_se,
            ll=ll,
            n_obs=n,
            n_selected=n_selected,
            n_nonselected=n_nonselected,
            chi2=chi2,
            chi2_pval=chi2_pval,
            df_m=df_m,
            outcome_var_names=outcome_var_names,
            select_var_names=select_var_names,
            y_name=y_name,
            converged=converged,
            method="mle",
            lr_chi2=lr_chi2,
            lr_pval=lr_pval,
            V=V,
        )

    def _fit_twostep(self, y_vec, X_outcome, X_select, selected,
                     n, n_selected, n_nonselected,
                     outcome_var_names, select_var_names,
                     y_name, is_con):
        """先估计选择方程，再用逆 Mills 比修正结果方程和标准误。"""
        k_out = X_outcome.shape[1]
        k_sel = X_select.shape[1]

        mask_sel = selected == 1
        y_obs = y_vec[mask_sel]
        X_out_obs = X_outcome[mask_sel]
        X_sel_obs = X_select[mask_sel]

        # Step 1: Probit
        from scipy.optimize import minimize as sp_minimize

        def probit_neg_ll(gamma):
            """计算选择方程的 probit 负对数似然。"""
            xb = X_select @ gamma
            xb = np.clip(xb, -20, 20)
            p = sp_stats.norm.cdf(xb)
            p = np.clip(p, 1e-15, 1 - 1e-15)
            return -np.sum(selected * np.log(p) + (1 - selected) * np.log(1 - p))

        gamma_init = np.zeros(k_sel)
        res_probit = sp_minimize(probit_neg_ll, gamma_init, method='L-BFGS-B',
                                 options={'maxiter': 200, 'ftol': 1e-12})
        if not res_probit.success:
            raise ValueError(f"Selection probit failed to converge: {res_probit.message}")
        gamma = res_probit.x

        # Compute IMR
        xb_sel = X_sel_obs @ gamma
        xb_sel = np.clip(xb_sel, -20, 20)
        phi_sel = sp_stats.norm.pdf(xb_sel)
        Phi_sel = sp_stats.norm.cdf(xb_sel)
        Phi_sel = np.clip(Phi_sel, 1e-15, 1)
        imr = phi_sel / Phi_sel

        # Step 2: OLS (y_obs = X_out_obs * beta + theta * imr + eps)
        X_aug = np.column_stack([X_out_obs, imr])
        beta_aug = np.linalg.lstsq(X_aug, y_obs, rcond=None)[0]
        beta = beta_aug[:k_out]
        theta = beta_aug[k_out]

        resid = y_obs - X_aug @ beta_aug
        n_sel = len(y_obs)
        # Heckman (1979) 两步协方差，同时计入选中样本异方差和估计 IMR 的误差。
        delta = imr * (xb_sel + imr)
        sigma_hat = np.sqrt(resid @ resid / n_sel + theta**2 * np.mean(delta))
        if not np.isfinite(sigma_hat) or sigma_hat <= 0:
            raise ValueError("Heckman second-stage residual variance is not identified")
        rho_hat = np.clip(theta / sigma_hat, -1.0, 1.0)
        lambda_hat = theta
        xb_all = np.clip(X_select @ gamma, -20, 20)
        sign = 2 * selected - 1
        signed = sign * xb_all
        mills = np.exp(sp_stats.norm.logpdf(signed) - sp_stats.norm.logcdf(signed))
        information = X_select.T @ ((mills * (mills + signed))[:, None] * X_select)
        V_probit = np.linalg.inv(information)
        XtX_inv = np.linalg.inv(X_aug.T @ X_aug)
        weighted = X_aug.T @ ((1 - rho_hat**2 * delta)[:, None] * X_aug)
        sensitivity = X_aug.T @ (delta[:, None] * X_sel_obs)
        V_aug = sigma_hat**2 * XtX_inv @ (
            weighted + rho_hat**2 * sensitivity @ V_probit @ sensitivity.T
        ) @ XtX_inv
        se_aug = np.sqrt(np.diag(V_aug))
        outcome_se = se_aug[:k_out]
        outcome_z = beta / np.maximum(outcome_se, 1e-15)
        outcome_p = 2 * sp_stats.norm.sf(np.abs(outcome_z))
        select_se = np.sqrt(np.maximum(np.diag(V_probit), 0))
        select_z = gamma / np.maximum(select_se, 1e-15)
        select_p = 2 * (1 - sp_stats.norm.cdf(np.abs(select_z)))

        # Wald chi2
        df_m = k_out - 1 if is_con else k_out
        R = np.zeros((df_m, k_out))
        for i in range(df_m):
            R[i, i] = 1.0
        V_outcome = V_aug[:k_out, :k_out]
        try:
            Rb = R @ beta
            RVR = R @ V_outcome @ R.T
            chi2 = float(Rb.T @ np.linalg.solve(RVR, Rb))
        except Exception:
            chi2 = 0.0
        chi2_pval = 1 - sp_stats.chi2.cdf(chi2, df_m) if df_m > 0 else 1.0

        return dict(
            coef=beta, var_names=outcome_var_names, covariance=V_outcome,
            outcome_coef=beta,
            outcome_se=outcome_se,
            outcome_z=outcome_z,
            outcome_p=outcome_p,
            select_coef=gamma,
            select_se=select_se,
            select_z=select_z,
            select_p=select_p,
            athrho=np.arctanh(rho_hat) if abs(rho_hat) < 1 else np.copysign(np.inf, rho_hat),
            athrho_se=np.nan,
            lnsigma=np.log(sigma_hat),
            lnsigma_se=np.nan,
            rho=rho_hat,
            rho_se=np.nan,
            sigma=sigma_hat,
            sigma_se=np.nan,
            lambda_=lambda_hat,
            lambda_se=se_aug[-1],
            ll=np.nan,
            n_obs=n,
            n_selected=n_selected,
            n_nonselected=n_nonselected,
            chi2=chi2,
            chi2_pval=chi2_pval,
            df_m=df_m,
            outcome_var_names=outcome_var_names,
            select_var_names=select_var_names,
            y_name=y_name,
            converged=res_probit.fun < 1e14,
            method="twostep",
            lr_chi2=0.0,
            lr_pval=1.0,
            V=None,
        )
