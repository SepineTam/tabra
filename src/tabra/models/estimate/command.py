#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/command.py

"""将用户指定的变量、条件与协方差选项绑定到各数值模型。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd

from ...core.condition import Condition
from ...data import Dataset
from .base import EstimateBase
from .fitted import FittedResult
from .kernels.absorbed import absorb_fit
from .kernels.heckman import HeckmanModel
from .kernels.ivprobit import IVProbitModel
from .kernels.likelihood import likelihood_fit
from .kernels.linear_iv import iv_fit
from .kernels.multivariate_iv import multivariate_fit
from .kernels.newey import fit_ivtobit_twostep
from .kernels.ols import OLS as OLSKernel
from .kernels.panel import PanelModel
from .kernels.qreg import QuantileRegression
from .kernels.tobit import TobitModel


def names(value, role: str, *, empty: bool = False) -> list[str]:
    """将单个列名或显式列表解析为保持原顺序的唯一名称。"""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(s, str) for s in value
    ):
        raise TypeError(f"{role} must be a column name or a list of names")
    if (not empty and not value) or len(set(value)) != len(value):
        raise ValueError(f"{role} must contain distinct column names")
    return list(value)


@dataclass
class EstimationModel(EstimateBase):
    """一次估计的规格对象，可用 fit(data) 在另一份同结构 Dataset 上重新估计。"""

    name: str
    y: str
    x: list[str]
    condition: Condition | None = None
    params: Mapping | None = None
    options: dict = field(default_factory=dict)

    def fit(self, data: Dataset) -> FittedResult:
        """先在原始数据上选择样本，再一次拟合并映射原始行号。"""
        if not isinstance(data, Dataset):
            raise TypeError("fit requires a Dataset")
        opt = dict(self.options)
        is_con = opt.pop("is_con", True)
        if not isinstance(is_con, bool):
            raise TypeError("is_con must be a bool")
        if not isinstance(self.y, str):
            raise TypeError("y must be a column name")
        extra = []
        for role in ("endog", "iv", "absorb", "select_x", "cluster"):
            if opt.get(role) is not None:
                opt[role] = names(opt[role], role)
                extra.extend(opt[role])
        for role in ("panel_var", "select_var"):
            if opt.get(role) is not None:
                extra.append(opt[role])
        regressors = [*self.x, *opt.get("endog", []), *opt.get("iv", [])]
        if not self.x and not opt.get("endog") and not is_con:
            raise ValueError("At least one regressor or intercept is required")
        if len(set(regressors)) != len(regressors) or self.y in regressors:
            raise ValueError(
                "Response, regressors and instruments must have distinct roles"
            )
        if is_con and "_cons" in regressors:
            raise ValueError("_cons is reserved for the intercept")
        columns = list(dict.fromkeys([self.y, *self.x, *extra]))
        frame = pd.DataFrame(
            {col: data.get_variable(col).values for col in columns}, index=data.index
        )
        mask = data._sample_mask(self.condition, self.params)
        if mask is not None:
            frame = frame.loc[mask]
        if self.name == "heckman":
            select_var = opt.get("select_var")
            required = opt["select_x"] + ([select_var] if select_var else [])
            chosen = frame[select_var].eq(1) if select_var else frame[self.y].notna()
            frame = frame.loc[
                frame[required].notna().all(axis=1)
                & (~chosen | frame[[self.y, *self.x]].notna().all(axis=1))
            ].copy()
            if select_var is not None and not frame[select_var].isin([0, 1]).all():
                raise ValueError("Selection variable must be binary")
            if not chosen.loc[frame.index].any() or chosen.loc[frame.index].all():
                raise ValueError(
                    "Selection model requires both selected and unselected observations"
                )
        else:
            frame = frame.dropna()
        if len(frame) <= len(regressors) - len(opt.get("iv", [])) + int(is_con):
            raise ValueError("Too few observations for estimation")
        categorical_y = self.name in {"ologit", "oprobit", "mlogit"}
        for col in set(
            [
                *regressors,
                *opt.get("select_x", []),
                *(() if categorical_y else (self.y,)),
            ]
        ):
            values = frame[col]
            if (
                self.name == "heckman" and col not in opt["select_x"]
                and col != opt.get("select_var")
            ):
                # 未入选者只贡献选择方程，其结果方程的占位值没有统计意义。
                values = values.where(chosen.loc[frame.index])
            raw = values.dropna()
            if pd.api.types.infer_dtype(raw, skipna=True) not in {
                "integer",
                "floating",
                "mixed-integer-float",
                "decimal",
                "boolean",
            }:
                raise TypeError(f"Expected numeric variable {col!r}")
            if not np.isfinite(raw.to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite value in {col!r}")
            if pd.api.types.is_object_dtype(raw.dtype) or (
                pd.api.types.is_integer_dtype(raw.dtype) and raw.size
                and (int(raw.max()) > 2**53 or int(raw.min()) < -(2**53))
            ):
                if any(isinstance(v, Integral) and int(v) != int(float(v)) for v in raw):
                    raise ValueError(
                        f"Column {col!r} loses integer precision in float64; rescale before fitting"
                    )
            frame[col] = values.to_numpy(dtype=float, na_value=np.nan)
        vce = opt.pop("vce", "unadjusted")
        cluster = opt.pop("cluster", None)
        if vce not in {"unadjusted", "robust", "cluster"} or (
            (vce == "cluster") != (cluster is not None)
        ):
            raise ValueError("cluster must be provided exactly when vce='cluster'")
        if "quantile" in opt and not 0 < opt["quantile"] < 1:
            raise ValueError("quantile must lie strictly between 0 and 1")
        if any(
            limit is not None and not np.isfinite(limit)
            for limit in (opt.get("ll"), opt.get("ul"))
        ):
            raise ValueError("Censoring bounds must be finite")
        if (
            opt.get("ll") is not None
            and opt.get("ul") is not None
            and opt["ll"] >= opt["ul"]
        ):
            raise ValueError("ll must be below ul")
        if self.name == "heckman" and opt["method"] not in {"mle", "twostep"}:
            raise ValueError("method must be 'mle' or 'twostep'")
        if self.name == "ivprobit" and set(frame[self.y].unique()) != {0, 1}:
            raise ValueError("IV probit requires a binary response")
        if any(
            value is not None and not np.isfinite(value)
            for value in (opt.get("kclass_k"), opt.get("fuller_alpha"))
        ):
            raise ValueError("K-class and Fuller parameters must be finite")
        if opt.get("estimator") == "kclass" and opt.get("kclass_k") is None:
            raise ValueError("kclass requires kclass_k")
        if opt.get("estimator") != "kclass" and opt.get("kclass_k") is not None:
            raise ValueError("kclass_k is only defined for kclass")
        if opt.get("estimator") != "fuller" and opt.get("fuller_alpha", 1.0) != 1.0:
            raise ValueError("fuller_alpha is only defined for fuller")
        try:
            raw = self._fit(frame, opt, is_con, vce, cluster)
        except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError) as error:
            raise ValueError(
                f"{self.name}: sample does not identify a finite model fit ({error})"
            ) from error
        return FittedResult(data, self.y, frame.index, raw, vce)

    def _fit(self, df, options, is_con, vce, cluster):
        """将公共选项映射到对应的估计内核。"""
        name, x, y = self.name, self.x, self.y
        if name in {"ols", "reg"}:
            return OLSKernel().fit(df, y, x, is_con)
        if name == "qreg":
            return QuantileRegression().fit(df, y, x, is_con=is_con, **options)
        if name in {"reghdfe", "ivreghdfe"}:
            opts = dict(options)
            if "iv" in opts:
                opts["instruments"] = opts.pop("iv")
            return absorb_fit(df, y, x, is_con=is_con, vce=vce, cluster=cluster, **opts)
        if name in {"ivreg", "ivreg2"}:
            opts = dict(options)
            endog, iv = opts.pop("endog"), opts.pop("iv")
            included = df[x].to_numpy(float)
            if is_con:
                included = np.column_stack([included, np.ones(len(df))])
            return iv_fit(
                df[y].to_numpy(float),
                included,
                df[endog].to_numpy(float),
                df[iv].to_numpy(float),
                endog + x + (["_cons"] if is_con else []),
                vce=vce,
                clusters=df[cluster] if cluster else None,
                **opts,
            )
        if name in {"ivprobit", "ivtobit"}:
            opts = dict(options)
            opts["instruments"] = opts.pop("iv")
            if opts["method"] not in {"mle", "twostep"} or vce not in {
                "unadjusted",
                "robust",
            }:
                raise ValueError("Invalid nonlinear IV method or VCE")
            if name == "ivtobit" and opts["method"] == "twostep":
                opts.pop("method")
                return fit_ivtobit_twostep(df, y, x, is_con=is_con, vce=vce, **opts)
            if opts["method"] == "mle":
                opts.pop("method")
                return multivariate_fit(
                    df, y, x, probit=name == "ivprobit", is_con=is_con, vce=vce, **opts
                )
            return IVProbitModel().fit(df, y, x, is_con=is_con, vce=vce, **opts)
        if name == "xtreg":
            estimates = PanelModel().fit(df, y, x, is_con=is_con, **options)
            if options["model"] in {"re", "mle", "pa"}:
                estimates["df_inference"] = None
            return estimates
        if name == "tobit":
            if vce not in {"unadjusted", "robust"}:
                raise ValueError("Tobit supports unadjusted or robust VCE")
            return TobitModel().fit(df, y, x, is_con=is_con, vce=vce, **options)
        if name == "heckman":
            return HeckmanModel().fit(df, y, x, is_con=is_con, **options)
        return likelihood_fit(name, df, y, x, is_con, **options)
