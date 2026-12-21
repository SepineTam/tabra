#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_model_contracts.py

"""回归的样本、识别、参数轴、联合协方差和存档的独立 Stata 比对。"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from estimation_sample import model_survey
from tabra import Condition, load_data
from tabra.models.estimate import OLS, EstimateResult


def test_ols_parameters_covariance_and_original_sample() -> None:
    """用中心化正规方程核对完整协方差，条件和逐列缺失精确映回六行原表。"""
    frame = pd.DataFrame(
        {"y": [5.0, np.nan, 9.0, 2.0, 11.0, 14.0], "x": [1.0, 2.0, 3.0, 0.0, 4.0, 5.0]}
    )
    tab = load_data(frame)
    model = OLS("y", "x", condition=Condition("x >= @cut"), params={"cut": 1})
    result = model.fit(tab.data)
    assert isinstance(result, EstimateResult)
    mask = [True, False, True, False, True, True]
    assert result.sample.values.tolist() == mask
    x = np.column_stack([frame.loc[mask, "x"], np.ones(sum(mask))])
    y = frame.loc[mask, "y"].to_numpy()
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    sigma2 = np.sum((y - x @ beta) ** 2) / (len(y) - 2)
    np.testing.assert_allclose(result.coef.values, beta)
    np.testing.assert_allclose(result.vcov.to_pandas(), sigma2 * np.linalg.inv(x.T @ x))
    clean = tab.est.ols("y", ["x"])
    with pytest.raises(ValueError):
        tab.est.ols("y", ["x", "x"])
    assert tab.result is clean


def test_absorbed_singleton_and_cluster_inference() -> None:
    """含单例企业时剔除该观测并保留原始键；用虚拟变量回归独立核对斜率。"""
    df = model_survey().data.to_pandas()
    df.loc[3, "firm"] = 999
    tab = load_data(df)
    keep = df["firm"].ne(999)
    design = np.column_stack(
        [df.loc[keep, "x"], pd.get_dummies(df.loc[keep, "firm"]).to_numpy(float)]
    )
    beta = np.linalg.lstsq(design, df.loc[keep, "outcome"], rcond=None)[0][0]
    for vce, cluster in [
        ("unadjusted", None),
        ("robust", None),
        ("cluster", ["firm"]),
        ("cluster", ["firm", "year"]),
    ]:
        result = tab.est.reghdfe("outcome", "x", ["firm"], vce=vce, cluster=cluster)
        assert result.coefficient("x") == pytest.approx(beta)
        assert result.sample.values.tolist() == keep.tolist()
        assert result.vcov.to_pandas().iloc[0, 0] >= 0
    for is_con in (True, False):
        result = tab.est.reghdfe("outcome", "x", ["firm", "year"], is_con=is_con)
        assert ("_cons" in result.coef.values.index) == is_con


@pytest.mark.parametrize(
    "estimator", ["2sls", "gmm", "liml", "cue", "fuller", "kclass"]
)
@pytest.mark.parametrize("vce", ["unadjusted", "robust", "cluster"])
def test_iv_options_and_identification(estimator: str, vce: str) -> None:
    """工具估计各方式都使用同一原生结果；恰好识别时常用 IV 估计满足样本矩。"""
    tab = model_survey()
    kwargs = {"kclass_k": 0.7} if estimator == "kclass" else {}
    if vce == "cluster":
        kwargs["cluster"] = ["firm"]
    result = tab.est.ivreg2(
        "outcome",
        ["z"],
        ["endogenous"],
        ["instrument"],
        estimator=estimator,
        vce=vce,
        **kwargs,
    )
    assert result.n_obs == 144 and np.isfinite(result.std_error.values).all()
    assert result.j_stat is None and result.first_stage_f > 0
    if estimator not in {"fuller", "kclass"}:
        z = np.column_stack([tab.data.to_pandas()[["z", "instrument"]], np.ones(144)])
        np.testing.assert_allclose(z.T @ result.resid, 0, atol=2e-5)
    with pytest.raises(ValueError):
        tab.est.ivreg2("outcome", [], ["endogenous", "second_endog"], ["instrument"])


@pytest.mark.parametrize("method", ["mle", "twostep"])
@pytest.mark.parametrize("command", ["ivprobit", "ivtobit"])
@pytest.mark.parametrize("vce", ["unadjusted", "robust"])
def test_multiple_endogenous_reference(command: str, method: str, vce: str) -> None:
    """逐项核对 Stata 支持的六个组合；扩展稳健两步用工具变量换序不变性验证。"""
    tab = model_survey()
    name = "response" if command == "ivprobit" else "outcome"
    opts = {} if command == "ivprobit" else {"ll": 0}
    fit = getattr(tab.est, command)
    result = fit(
        name,
        ["z"],
        ["endogenous", "second_endog"],
        ["instrument", "instrument2"],
        method=method,
        vce=vce,
        **opts,
    )
    if method == "twostep" and vce == "robust":
        repeated = fit(
            name,
            ["z"],
            ["endogenous", "second_endog"],
            ["instrument2", "instrument"],
            method=method,
            vce=vce,
            **opts,
        )
        np.testing.assert_allclose(
            result.coef.values, repeated.coef.values, rtol=2e-5, atol=2e-5
        )
        np.testing.assert_allclose(
            result.vcov.to_pandas(), repeated.vcov.to_pandas(), rtol=2e-4, atol=1e-5
        )
        return
    with (
        Path(__file__).parent / "fixtures" / "multiple_iv_reference.csv"
    ).open() as stream:
        reference = [
            row
            for row in csv.DictReader(stream)
            if row["case"] == f"{command}_{method}_{vce}"
        ]
    assert len(reference) == 4
    for row in reference:
        assert result.coefficient(row["term"]) == pytest.approx(
            float(row["coefficient"]), abs=2e-5
        )
        assert result.std_error.values.at[row["term"]] == pytest.approx(
            float(row["std_error"]), abs=2e-5
        )


def test_heckman_unselected_outcome_regressor_can_be_missing() -> None:
    """未入选观测的结果方程不参与计算；选择方程仍使用这批观测。"""
    df = model_survey().data.to_pandas()
    df.loc[df["selected"] == 0, "x"] = np.nan
    df.loc[0, "z"] = np.nan
    tab = load_data(df)
    result = tab.est.heckman(
        "observed_outcome", "x", ["z"], select_var="selected", method="twostep"
    )
    assert (
        result.n_obs == len(df) - 1
        and result.sample.values.tolist() == df["z"].notna().tolist()
    )


@pytest.mark.parametrize("model", ["fe", "re", "be", "pa", "mle"])
def test_panel_settings_and_named_coefficients(model: str) -> None:
    """设置面板键后支持五种模型；取消截距时参数列表与声明一致。"""
    tab = model_survey()
    with pytest.raises(ValueError, match="xtset"):
        tab.est.xtreg("outcome", "x", model=model)
    tab.xtset("firm", "year")
    result = tab.est.xtreg("outcome", "x", model=model, is_con=False)
    assert result.n_obs == 144 and result.coef.values.index.tolist() == ["x"]


def test_categorical_response_labels_and_ordered_identification() -> None:
    """非连续整数和字符串也可作为类别。阈值的零点选择不改变斜率。"""
    df = model_survey().data.to_pandas()
    df["odd"] = df["choice"].map({0: "a", 1: "c", 2: "z"})
    tab = load_data(df)
    fitted = tab.est.mlogit("odd", "x", base_outcome="c")
    assert set(fitted.coef.values.index) == {
        ("a", "x"),
        ("a", "_cons"),
        ("z", "x"),
        ("z", "_cons"),
    }
    a = tab.est.ologit("level", "x", is_con=True)
    b = tab.est.ologit("level", "x", is_con=False)
    assert a.coefficient("x") == pytest.approx(b.coefficient("x"))
    np.testing.assert_allclose(a.cutpoints - a.coefficient("_cons"), b.cutpoints)


@pytest.mark.parametrize(
    "command,args,opts",
    [
        ("qreg", ("outcome", "x"), {"quantile": 0}),
        ("logit", ("outcome", "x"), {}),
        ("glm", ("outcome", "x"), {"family": "poisson"}),
        ("glm", ("response", "x"), {"family": "binomial", "link": "unknown"}),
        ("tobit", ("outcome", "x"), {"ll": 0, "ul": 0}),
        ("heckman", ("outcome", "x", ["z"]), {"method": "other"}),
        (
            "ivreg2",
            ("outcome", [], ["endogenous"], ["instrument"]),
            {"estimator": "kclass"},
        ),
        ("ivreg2", ("outcome", [], ["endogenous"], ["instrument"]), {"vce": "cluster"}),
    ],
)
def test_invalid_options_preserve_last_result(
    command: str, args: tuple, opts: dict
) -> None:
    """不合适的模型选项先报错，保留前次可用结果。"""
    tab = model_survey()
    original = tab.est.reg("outcome", "x")
    with pytest.raises(ValueError):
        getattr(tab.est, command)(*args, **opts)
    assert tab.result is original


@pytest.mark.parametrize("condition,sign", [(None, 1.0), (Condition("x > 0"), -1.0)])
def test_heckman_boundary_rho_has_extended_real_transform(
    condition, sign: float
) -> None:
    """两步估计将越界相关系数约束到 ±1，atanh 以对应有符号无穷表示。"""
    tab = model_survey()
    with np.errstate(divide="raise"):
        result = tab.est.heckman(
            "observed_outcome",
            ["x", "z"],
            ["z"],
            select_var="selected",
            method="twostep",
            condition=condition,
        )
    assert result.rho == sign and result.athrho == sign * np.inf


@pytest.mark.parametrize(
    "method,expected",
    [("re", "z"), ("mle", "z"), ("pa", "z"), ("fe", "t"), ("be", "t")],
)
def test_panel_inference_family(method: str, expected: str) -> None:
    """组间/组内 OLS 使用 t 推断；其余面板似然或总体平均模型使用渐近正态。"""
    tab = model_survey()
    tab.xtset("firm", "year")
    result = tab.est.xtreg("outcome", "x", model=method)
    assert result.statistic_name == expected and result.df_resid > 0


@pytest.mark.parametrize("vce", ["unadjusted", "cluster"])
def test_absorbed_iv_distinguishes_residual_and_test_df(vce: str) -> None:
    """模型自由度与单向聚类的检验自由度分别保留。"""
    tab = model_survey()
    options = {"vce": "cluster", "cluster": ["firm"]} if vce == "cluster" else {}
    result = tab.est.ivreghdfe(
        "outcome",
        ["x", "z"],
        ["endogenous"],
        ["instrument", "instrument2"],
        ["firm"],
        **options,
    )
    assert result.df_resid == 144 - 24 - 3
    assert result.df_inference == (23 if vce == "cluster" else result.df_resid)


@pytest.mark.parametrize(
    "command,y,opts", [("ivprobit", "response", {}), ("ivtobit", "outcome", {"ll": 0})]
)
def test_single_parameter_iv_shape(command: str, y: str, opts: dict) -> None:
    """只有一个内生解释变量、无截距时，delta 法协方差仍是 1 × 1。"""
    tab = model_survey()
    result = getattr(tab.est, command)(
        y, [], ["endogenous"], ["instrument", "instrument2"], is_con=False, **opts
    )
    assert result.vcov.frames == (1, 1) and result.coef.values.index.tolist() == [
        "endogenous"
    ]
    assert result.std_error.values.iloc[0] > 0


def test_float64_cannot_silently_drop_integer_bits() -> None:
    """不可用浮点精确表示的原始整型数据要求用户先重新选择单位。"""
    tab = load_data(
        pd.DataFrame(
            {
                "x": pd.array([2**63, 2**63 + 1, 2**63 + 3], dtype="UInt64"),
                "y": [2, 5, 8],
            }
        )
    )
    with pytest.raises(ValueError, match="precision"):
        tab.est.reg("y", "x")
