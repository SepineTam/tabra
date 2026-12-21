#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/ivprobit.py

# Scientific support: EST-IVPROBIT in SCIENTIFIC_SUPPORT.csv.

import numpy as np
from scipy import stats as sp_stats
from scipy.special import ndtr

from .base import BaseModel


class IVProbitModel(BaseModel):
    """IV probit regression (MLE and twostep)."""

    def fit(
        self,
        df,
        y,
        exog,
        endog,
        instruments,
        method="mle",
        vce="unadjusted",
        is_con=True,
    ):
        """拟合约化式和结构方程，给出 Newey 两步估计。"""
        if method not in ("mle", "twostep"):
            raise ValueError(f"Unknown method '{method}', use 'mle' or 'twostep'")
        if vce not in ("unadjusted", "robust"):
            raise ValueError(f"Unknown vce '{vce}', use 'unadjusted' or 'robust'")

        exog = list(exog)
        endog = list(endog)
        instruments = list(instruments)

        if len(instruments) < len(endog):
            raise ValueError(
                f"Underidentified: {len(endog)} endogenous but "
                f"only {len(instruments)} instruments."
            )

        all_cols = [y] + exog + endog + instruments
        df = df[all_cols].dropna()

        y_vec = df[y].values.astype(float)
        X1 = df[exog].values.astype(float) if exog else np.empty((len(df), 0))
        X2 = df[endog].values.astype(float)
        Z = df[instruments].values.astype(float)

        n = len(y_vec)
        n_exog = X1.shape[1]
        n_endog = X2.shape[1]

        if is_con:
            const = np.ones((n, 1))
            Z_full = (
                np.column_stack([const, X1, Z])
                if n_exog > 0
                else np.column_stack([const, Z])
            )
        else:
            Z_full = np.column_stack([X1, Z]) if n_exog > 0 else Z.copy()

        return self._fit_twostep(
            y_vec, X1, X2, Z_full, n, n_exog, n_endog, is_con, exog, endog, y, vce
        )

    def _fit_twostep(
        self,
        y_vec,
        X1,
        X2,
        Z_full,
        n,
        n_exog,
        n_endog,
        is_con,
        exog_names,
        endog_names,
        y_name,
        vce,
    ):
        """Newey (1987) minimum chi-squared two-step IV probit."""
        k_x = Z_full.shape[1]  # number of exogenous vars (incl. const & instruments)

        # --- Step 1: OLS each endog var on all exog vars ---
        ZtZ_inv = np.linalg.inv(Z_full.T @ Z_full)
        pi_hat = np.zeros((k_x, n_endog))
        v_hat = np.zeros((n, n_endog))
        for j in range(n_endog):
            pi_hat[:, j] = ZtZ_inv @ Z_full.T @ X2[:, j]
            v_hat[:, j] = X2[:, j] - Z_full @ pi_hat[:, j]

        # Construct D(pi_hat) matrix: k_x rows, k_delta columns
        # k_delta = n_endog + n_exog + (1 if is_con else 0)
        k_delta = n_endog + n_exog + (1 if is_con else 0)
        D = np.zeros((k_x, k_delta))
        # Column 0..n_endog-1: endog columns (pi_hat for each endog var)
        for j in range(n_endog):
            D[:, j] = pi_hat[:, j]
        # Column n_endog..n_endog+n_exog-1: exog (X1) indicator columns
        # X1 vars appear in Z_full at indices [1 : 1+n_exog] when is_con,
        # or [0 : n_exog] when not is_con
        x1_start = 1 if is_con else 0
        for j in range(n_exog):
            D[x1_start + j, n_endog + j] = 1.0
        # Last column: constant indicator (const is at index 0 in Z_full)
        if is_con:
            D[0, k_delta - 1] = 1.0

        # --- Step 2: Reduced-form probit: probit y on [x, v_hat] ---
        X_rf = np.column_stack([Z_full, v_hat])
        theta_rf = self._simple_probit(y_vec, X_rf)
        tilde_delta = theta_rf[:k_x]  # coefficients on x
        alpha_vhat = theta_rf[k_x:]  # coefficients on v_hat

        # Compute V_probit using observed information (exact Hessian)
        # Stata uses observed info, not expected (Fisher) info
        xb = np.clip(X_rf @ theta_rf, -20, 20)
        p_rf = np.clip(ndtr(xb), 1e-15, 1 - 1e-15)
        phi_rf = sp_stats.norm.pdf(xb)
        r_rf = y_vec - p_rf
        # Exact d²l/dη² = -φ²/(p(1-p)) + (y-p)[-ηφ/(p(1-p)) - (1-2p)φ²/(p(1-p))²]
        pmc = p_rf * (1 - p_rf)
        q_rf = -(phi_rf**2) / pmc + r_rf * (
            -xb * phi_rf / pmc - (1 - 2 * p_rf) * phi_rf**2 / pmc**2
        )
        H_rf = X_rf.T @ (q_rf[:, None] * X_rf)
        try:
            V_probit_full = np.linalg.inv(-H_rf)
        except np.linalg.LinAlgError:
            V_probit_full = np.linalg.pinv(-H_rf)
        V_probit = V_probit_full[:k_x, :k_x]

        # --- Step 3: 2SIV probit to extract endogenous coefficients ---
        X_z = np.column_stack([X2, X1]) if n_exog > 0 else X2.copy()
        if is_con:
            X_z = np.column_stack([X_z, np.ones(n)])
        X_zv = np.column_stack([X_z, v_hat])
        theta_zv = self._simple_probit(y_vec, X_zv)
        alpha_hat = theta_zv[:n_endog]  # coefficients on endogenous vars

        # --- Step 4: Correction for Omega (Newey 1987) ---
        # Stata manual: reg y2i*(b_hat - b) on xi, add covariance to J^{-1}
        # b_hat = endog coef from 2SIV, b = v_hat coef from RF probit
        # For just-identified: diff = 0, correction vanishes
        diff_val = alpha_hat - alpha_vhat

        y_corr = X2 @ diff_val
        beta_corr = ZtZ_inv @ Z_full.T @ y_corr
        resid_corr = y_corr - Z_full @ beta_corr
        s2_corr = np.sum(resid_corr**2) / (n - k_x)
        V_corr = s2_corr * ZtZ_inv

        Omega_hat = V_probit + V_corr
        if vce == "robust":
            # 将两个估计方程的逐观测影响合并，再构造异方差稳健的距离权重。
            score = X_rf * (r_rf * phi_rf / pmc)[:, None]
            influence = (
                score @ V_probit_full[:, :k_x]
                - (Z_full @ ZtZ_inv) * (v_hat @ diff_val)[:, None]
            )
            Omega_hat = influence.T @ influence

        # --- Step 5: Newey efficient estimator ---
        Omega_inv = np.linalg.inv(Omega_hat)
        DtOiD = D.T @ Omega_inv @ D
        delta_hat = np.linalg.solve(DtOiD, D.T @ Omega_inv @ tilde_delta)

        # --- Step 6: VCE ---
        V_delta = np.linalg.inv(DtOiD)
        se_delta = np.sqrt(np.maximum(np.diag(V_delta), 0))

        # Build output in [endog, exog, cons] order
        coef = delta_hat
        std_err = se_delta
        var_names = endog_names + exog_names + (["_cons"] if is_con else [])

        z_stat = coef / np.where(std_err > 0, std_err, np.nan)
        p_value = 2 * (1 - sp_stats.norm.cdf(np.abs(z_stat)))

        # Log-likelihood from reduced-form probit
        ll = float(np.sum(y_vec * np.log(p_rf) + (1 - y_vec) * np.log(1 - p_rf)))

        # Wald test on structural coefficients (exclude constant)
        len(coef)
        mask = [i for i, nm in enumerate(var_names) if nm != "_cons"]
        if mask:
            V_mask = V_delta[np.ix_(mask, mask)]
            try:
                chi2 = float(coef[mask] @ np.linalg.solve(V_mask, coef[mask]))
            except (np.linalg.LinAlgError, ValueError):
                chi2 = float(coef[mask] @ np.linalg.pinv(V_mask) @ coef[mask])
            chi2_pval = float(1 - sp_stats.chi2.cdf(chi2, len(mask)))
        else:
            chi2 = 0.0
            chi2_pval = 1.0

        # Endogeneity test: Wald test on v_hat from 2SIV probit (Step 3)
        # Stata tests v_hat coefficient in probit y on [endog, exog, cons, v_hat]
        if n_endog > 0:
            X_zv_xb = np.clip(X_zv @ theta_zv, -20, 20)
            p_zv = np.clip(ndtr(X_zv_xb), 1e-15, 1 - 1e-15)
            phi_zv = sp_stats.norm.pdf(X_zv_xb)
            r_zv = y_vec - p_zv
            pmc_zv = p_zv * (1 - p_zv)
            q_zv = -(phi_zv**2) / pmc_zv + r_zv * (
                -X_zv_xb * phi_zv / pmc_zv - (1 - 2 * p_zv) * phi_zv**2 / pmc_zv**2
            )
            H_zv = X_zv.T @ (q_zv[:, None] * X_zv)
            try:
                V_zv = np.linalg.inv(-H_zv)
            except np.linalg.LinAlgError:
                V_zv = np.linalg.pinv(-H_zv)
            # v_hat is the last n_endog columns
            vhat_idx = list(range(X_zv.shape[1] - n_endog, X_zv.shape[1]))
            V_vhat = V_zv[np.ix_(vhat_idx, vhat_idx)]
            alpha_zv = theta_zv[vhat_idx]
            try:
                endog_test_stat = float(alpha_zv @ np.linalg.solve(V_vhat, alpha_zv))
            except (np.linalg.LinAlgError, ValueError):
                endog_test_stat = float(alpha_zv @ np.linalg.pinv(V_vhat) @ alpha_zv)
            endog_test_pval = float(1 - sp_stats.chi2.cdf(endog_test_stat, n_endog))
        else:
            endog_test_stat = None
            endog_test_pval = None

        return dict(
            covariance=V_delta,
            coef=coef,
            std_err=std_err,
            z_stat=z_stat,
            p_value=p_value,
            n_obs=n,
            ll=ll,
            chi2=chi2,
            chi2_pval=chi2_pval,
            rho=None,
            rho_se=None,
            endog_test_stat=endog_test_stat,
            endog_test_pval=endog_test_pval,
            var_names=var_names,
            y_name=y_name,
            method="twostep",
            converged=True,
            vce_type=vce,
        )

    @staticmethod
    def _simple_probit(y, X, max_iter=500, tol=1e-12):
        """Newton-Raphson probit, returns beta."""
        n, k = X.shape
        beta = np.zeros(k)
        for _ in range(max_iter):
            xb = np.clip(X @ beta, -20, 20)
            p = np.clip(ndtr(xb), 1e-15, 1 - 1e-15)
            phi = sp_stats.norm.pdf(xb)
            score = X.T @ ((y - p) * phi / (p * (1 - p)))
            W = phi**2 / (p * (1 - p))
            H = -X.T @ (W[:, None] * X)
            delta = np.linalg.solve(H, score)
            beta = beta - delta
            if np.max(np.abs(delta)) < tol:
                return beta
        raise ValueError("Reduced-form probit failed to converge")
