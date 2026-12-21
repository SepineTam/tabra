#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_model_reference.py

"""通过真实用户入口核对固定样本的 Stata 参考斜率、标准误和估计行数。"""

import csv
from pathlib import Path

import pytest
import pandas as pd

from estimation_sample import model_survey
from tabra import Condition, load_data


X = ["x", "z"]
IV = ("outcome", X, ["endogenous"], ["instrument", "instrument2"])
OPTIONS = {
    "ols": ("ols", ("outcome", X), {}),
    "ols_no_constant": ("reg", ("outcome", X), {"is_con": False}),
    "hdfe": ("reghdfe", ("outcome", X, ["firm"]), {}),
    "xt_fe": ("xtreg", ("outcome", X), {"model": "fe"}),
    "xt_re": ("xtreg", ("outcome", X), {"model": "re"}),
    "xt_be": ("xtreg", ("outcome", X), {"model": "be"}),
    "xt_mle": ("xtreg", ("outcome", X), {"model": "mle"}),
    "xt_pa": ("xtreg", ("outcome", X), {"model": "pa"}),
    "logit": ("logit", ("response", X), {}),
    "probit": ("probit", ("response", X), {}),
    "ologit": ("ologit", ("level", X), {}),
    "oprobit": ("oprobit", ("level", X), {}),
    "mlogit": ("mlogit", ("choice", X), {"base_outcome": 0}),
    "glm": ("glm", ("events", X), {"family": "poisson", "link": "log"}),
    "qreg": ("qreg", ("outcome", X), {"quantile": 0.5}),
    "tobit": ("tobit", ("outcome", X), {"ll": 0, "ul": 2}),
    "tobit_rob": ("tobit", ("outcome", X), {"ll": 0, "ul": 2, "vce": "robust"}),
    "heck_ml": ("heckman", ("observed_outcome", ["x"], X), {"select_var": "selected", "method": "mle"}),
    "heck_two": ("heckman", ("observed_outcome", ["x"], X), {"select_var": "selected", "method": "twostep"}),
    "ivreg": ("ivreg", IV, {}),
    "ivreg_gmm": ("ivreg", IV, {"estimator": "gmm", "vce": "robust"}),
    "ivreg_liml": ("ivreg2", IV, {"estimator": "liml"}),
    "ivprobit_ml": ("ivprobit", ("response", *IV[1:]), {}),
    "ivprobit_two": ("ivprobit", ("response", *IV[1:]), {"method": "twostep"}),
    "ivtobit_ml": ("ivtobit", IV, {"ll": 0}),
    "ivtobit_two": ("ivtobit", IV, {"ll": 0, "method": "twostep"}),
    "iv_absorb": ("ivreghdfe", (*IV, ["firm"]), {}),
}
with (Path(__file__).parent / "fixtures/model_reference.csv").open() as stream:
    REFERENCE = {row["case"]: row for row in csv.DictReader(stream, skipinitialspace=True)}


@pytest.mark.parametrize("case", OPTIONS)
def test_model_against_stata(case: str) -> None:
    """固定随机种子与同一方程，检验系数和标准误；参考值来自相邻的 .do 文件。"""
    tab = model_survey()
    tab.xtset("firm", "year")
    cmd, args, kwargs = OPTIONS[case]
    result = getattr(tab.est, cmd)(*args, **kwargs)
    ref = REFERENCE[case]
    term = ref["term"]
    if case == "mlogit":
        equation, name = term.split(":")
        term = (int(equation), name)
    assert result.n_obs == int(ref["N"])
    assert result.coefficient(term) == pytest.approx(float(ref["coefficient"]), rel=1e-4, abs=1e-6)
    errors = result.std_error.values
    assert errors.iloc[errors.index.get_loc(term)] == pytest.approx(float(ref["std_error"]), rel=1e-3, abs=2e-5)
    expected_df = None if ref["df_inference"] == "." else float(ref["df_inference"])
    assert result.df_inference == expected_df
    p_values = result.p_value.values
    assert p_values.iloc[p_values.index.get_loc(term)] == pytest.approx(float(ref["p_value"]), rel=1e-3, abs=1e-6)


def test_ordered_response_uses_observed_levels_in_declared_order() -> None:
    """用户指定的有序类别在过滤后只保留有观测的类别，与阈值数一一对应。"""
    df = model_survey().data.to_pandas()
    df["tier"] = pd.Categorical(df["level"].map({0: "小", 1: "中", 2: "大"}),
                                categories=["小", "中", "大", "其他"], ordered=True)
    tab = load_data(df)
    result = tab.est.ologit("tier", ["x", "z"], condition=Condition("level != 1"))
    assert result.categories == ["小", "大"] and len(result.cutpoints) == 1
