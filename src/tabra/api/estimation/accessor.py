#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/api/estimation/accessor.py

"""Tabra 会话上各模型的公共签名。"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING

from ...core.condition import Condition
from ...models.estimate.fitted import FittedResult

if TYPE_CHECKING:
    from ...core.engine import Tabra

from ...models.estimate.command import EstimationModel, names
from ...models.estimate.ols import OLS


class EstAccessor:
    """绑定一个会话，并且只在成功拟合后记录结果。"""

    def __init__(self, tab: Tabra) -> None:
        """保留会话引用以读取当前数据、面板设置与结果历史。"""
        self._tab = tab

    def _run(self, model_name, y, x, condition, params, **options):
        """按显式指定的列和条件创建模型、拟合数据并登记成功结果。"""
        x = names(x, "x", empty=True)
        model = (
            OLS(y, x, condition=condition, params=params, **options)
            if model_name in {"ols", "reg"}
            else EstimationModel(model_name, y, x, condition, params, options)
        )
        result = model.fit(self._tab.data)
        components = [f"{k}={v!r}" for k, v in options.items()]
        if condition is not None:
            components.append(f"condition={condition!r}")
        if params:
            components.append(f"params={dict(params)!r}")
        command = (
            f"{model_name}({y!r}, {x!r}"
            + (", " + ", ".join(components) if components else "")
            + ")"
        )
        return self._tab._finalize_result(result, command=command, model=model)

    def ols(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ols 估计，在原始行号上保存入样状态。"""
        return self._run("ols", y, x, condition, params, is_con=is_con)

    def reg(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 reg 估计，在原始行号上保存入样状态。"""
        return self._run("reg", y, x, condition, params, is_con=is_con)

    def reghdfe(
        self,
        y: str,
        x: str | list[str],
        absorb: str | list[str],
        *,
        vce: str = "unadjusted",
        cluster: str | list[str] | None = None,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 reghdfe 估计，在原始行号上保存入样状态。"""
        return self._run(
            "reghdfe",
            y,
            x,
            condition,
            params,
            absorb=absorb,
            vce=vce,
            cluster=cluster,
            is_con=is_con,
        )

    def qreg(
        self,
        y: str,
        x: str | list[str],
        *,
        quantile: float = 0.5,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 qreg 估计，在原始行号上保存入样状态。"""
        return self._run(
            "qreg", y, x, condition, params, quantile=quantile, is_con=is_con
        )

    def xtreg(
        self,
        y: str,
        x: str | list[str],
        *,
        model: str = "fe",
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 xtreg 估计，在原始行号上保存入样状态。"""
        panel, _ = self._tab.xtset()
        if panel is None:
            raise ValueError("Call tab.xtset() before estimating a panel model")
        return self._run(
            "xtreg",
            y,
            x,
            condition,
            params,
            model=model,
            is_con=is_con,
            panel_var=panel,
        )

    def probit(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 probit 估计，在原始行号上保存入样状态。"""
        return self._run("probit", y, x, condition, params, is_con=is_con)

    def logit(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 logit 估计，在原始行号上保存入样状态。"""
        return self._run("logit", y, x, condition, params, is_con=is_con)

    def oprobit(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 oprobit 估计，在原始行号上保存入样状态。"""
        return self._run("oprobit", y, x, condition, params, is_con=is_con)

    def ologit(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ologit 估计，在原始行号上保存入样状态。"""
        return self._run("ologit", y, x, condition, params, is_con=is_con)

    def mlogit(
        self,
        y: str,
        x: str | list[str],
        *,
        base_outcome: Hashable | None = None,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 mlogit 估计，在原始行号上保存入样状态。"""
        return self._run(
            "mlogit", y, x, condition, params, base_outcome=base_outcome, is_con=is_con
        )

    def glm(
        self,
        y: str,
        x: str | list[str],
        *,
        family: str = "gaussian",
        link: str | None = None,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 glm 估计，在原始行号上保存入样状态。"""
        return self._run(
            "glm", y, x, condition, params, family=family, link=link, is_con=is_con
        )

    def tobit(
        self,
        y: str,
        x: str | list[str],
        *,
        ll: float | None = None,
        ul: float | None = None,
        vce: str = "unadjusted",
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 tobit 估计，在原始行号上保存入样状态。"""
        return self._run(
            "tobit", y, x, condition, params, ll=ll, ul=ul, vce=vce, is_con=is_con
        )

    def heckman(
        self,
        y: str,
        x: str | list[str],
        select_x: str | list[str],
        *,
        select_var: str | None = None,
        is_con: bool = True,
        method: str = "mle",
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 heckman 估计，在原始行号上保存入样状态。"""
        return self._run(
            "heckman",
            y,
            x,
            condition,
            params,
            select_x=select_x,
            select_var=select_var,
            is_con=is_con,
            method=method,
        )

    def ivreg(
        self,
        y: str,
        exog: str | list[str],
        endog: str | list[str],
        iv: str | list[str],
        *,
        estimator: str = "2sls",
        vce: str = "unadjusted",
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ivreg 估计，在原始行号上保存入样状态。"""
        return self._run(
            "ivreg",
            y,
            exog,
            condition,
            params,
            endog=endog,
            iv=iv,
            estimator=estimator,
            vce=vce,
            is_con=is_con,
        )

    def ivreg2(
        self,
        y: str,
        exog: str | list[str],
        endog: str | list[str],
        iv: str | list[str],
        *,
        estimator: str = "2sls",
        vce: str = "unadjusted",
        cluster: str | list[str] | None = None,
        is_con: bool = True,
        fuller_alpha: float = 1.0,
        kclass_k: float | None = None,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ivreg2 估计，在原始行号上保存入样状态。"""
        return self._run(
            "ivreg2",
            y,
            exog,
            condition,
            params,
            endog=endog,
            iv=iv,
            estimator=estimator,
            vce=vce,
            cluster=cluster,
            is_con=is_con,
            fuller_alpha=fuller_alpha,
            kclass_k=kclass_k,
        )

    def ivprobit(
        self,
        y: str,
        exog: str | list[str],
        endog: str | list[str],
        iv: str | list[str],
        *,
        method: str = "mle",
        vce: str = "unadjusted",
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ivprobit 估计，在原始行号上保存入样状态。"""
        return self._run(
            "ivprobit",
            y,
            exog,
            condition,
            params,
            endog=endog,
            iv=iv,
            method=method,
            vce=vce,
            is_con=is_con,
        )

    def ivtobit(
        self,
        y: str,
        exog: str | list[str],
        endog: str | list[str],
        iv: str | list[str],
        *,
        ll: float | None = None,
        ul: float | None = None,
        method: str = "mle",
        vce: str = "unadjusted",
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ivtobit 估计，在原始行号上保存入样状态。"""
        return self._run(
            "ivtobit",
            y,
            exog,
            condition,
            params,
            endog=endog,
            iv=iv,
            ll=ll,
            ul=ul,
            method=method,
            vce=vce,
            is_con=is_con,
        )

    def ivreghdfe(
        self,
        y: str,
        exog: str | list[str],
        endog: str | list[str],
        iv: str | list[str],
        absorb: str | list[str],
        *,
        estimator: str = "2sls",
        vce: str = "unadjusted",
        cluster: str | list[str] | None = None,
        is_con: bool = True,
        condition: Condition | None = None,
        params: Mapping[str, object] | None = None,
    ) -> FittedResult:
        """执行 ivreghdfe 估计，在原始行号上保存入样状态。"""
        return self._run(
            "ivreghdfe",
            y,
            exog,
            condition,
            params,
            endog=endog,
            iv=iv,
            absorb=absorb,
            estimator=estimator,
            vce=vce,
            cluster=cluster,
            is_con=is_con,
        )
