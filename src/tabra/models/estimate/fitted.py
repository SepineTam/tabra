#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/fitted.py

"""将一次成功拟合的数值输出封装为 Tabra 原生结果。"""

from copy import deepcopy

import numpy as np
import pandas as pd

from ...data import Dataset, Variable
from .base import EstimateResult


class FittedResult(EstimateResult):
    """保存系数、完整参数协方差、原始观测掩码和模型专属诊断。"""

    def __init__(
        self,
        data: Dataset,
        response: str,
        sample_index: pd.Index,
        estimates: dict,
        vce: str,
    ):
        """入样行号一律来自估计使用的数据；系数名称与协方差按相同位置对齐。"""
        details = dict(estimates)
        if not bool(details.get("converged", True)):
            raise ValueError(
                "Estimator did not converge; the session retains the previous result"
            )
        used = pd.Index(details.pop("used_rows", sample_index))
        if (
            not used.is_unique
            or not used.isin(data.index).all()
            or len(used) != details["n_obs"]
        ):
            raise ValueError("Estimator sample does not match original data")
        terms = pd.Index(details.pop("var_names"), tupleize_cols=False)
        beta = np.asarray(details.pop("coef"), dtype=float)
        if not np.isfinite(beta).all():
            raise ValueError("Estimator returned non-finite coefficients")
        variance = details.pop("covariance")
        if variance is None:
            raise ValueError("Estimator could not identify the coefficient covariance")
        variance = np.asarray(variance, dtype=float)
        # 求逆舍入可能导致微小的不对称，校验后才取平均。
        if not np.allclose(variance, variance.T, rtol=1e-6, atol=1e-11, equal_nan=True):
            raise ValueError("Estimator returned an asymmetric covariance")
        variance = (variance + variance.T) / 2
        if np.any(np.diag(variance) < 0) or not np.isfinite(variance).all():
            raise ValueError("Estimator returned an invalid covariance")
        sample = pd.Series(data.index.isin(used), index=data.index)
        super().__init__(
            dependent=data.get_variable(response).description,
            coef=Variable("coef", pd.Series(beta, index=terms)),
            vcov=Dataset.from_pandas(pd.DataFrame(variance, columns=terms)),
            sample=Variable("sample", sample),
            vce=vce,
            df_inference=details.pop("df_inference", details.get("df_resid")),
        )
        for key in (
            "score_weights",
            "std_err",
            "t_stat",
            "z_stat",
            "p_value",
            "V",
            "n_obs",
        ):
            details.pop(key, None)
        details.setdefault("var_names", list(terms))
        details.setdefault("y_name", response)
        details.setdefault("vce_type", vce)
        details.setdefault("k_vars", len(terms))
        self._details = details

    def __getattr__(self, name: str):
        """按模型读取 R 方、似然、弱工具统计、残差等诊断，向调用端返回独立快照。"""
        if name.startswith("_") or name not in self._details:
            raise AttributeError(name)
        return deepcopy(self._details[name])

    @property
    def statistic(self) -> Variable:
        """完美拟合等退化情形中将检验统计量标为缺失。"""
        if self._details.get("degenerate"):
            return self._parameter_variable(
                self.statistic_name, np.full(len(self._terms), np.nan)
            )
        return super().statistic
