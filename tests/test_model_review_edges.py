#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_model_review_edges.py

"""使用列换单位、聚类重编码和选样外占位值挑战相同经济规格的不变性。"""

import numpy as np
import pandas as pd
import pytest

from estimation_sample import model_survey
from tabra import load_data


def firm_frame() -> pd.DataFrame:
    """构造 12 家企业与 6 期，企业还可按每三家归为一个地区。"""
    rng = np.random.default_rng(214)
    x, z, noise = rng.normal(size=(3, 72))
    firm = np.repeat(np.arange(12), 6)
    return pd.DataFrame(
        dict(
            y=4 * x + z + firm + 0.3 * noise,
            x=x,
            z=z,
            firm=firm,
            firm_copy=firm,
            district=firm // 3,
            year=np.tile(np.arange(6), 12),
        )
    )


@pytest.mark.parametrize("unit", [1e-17, 1e17])
@pytest.mark.parametrize("vce", ["unadjusted", "robust", "cluster"])
def test_hdfe_units_do_not_change_fit_inference_or_joint_test(
    unit: float, vce: str
) -> None:
    """先用显式企业虚拟变量定斜率，再检查缩放后的协方差、F、残差和全部系数。"""
    frame = firm_frame()
    design = np.column_stack(
        [frame[["x", "z"]], pd.get_dummies(frame.firm).to_numpy(float)]
    )
    dummy_beta = np.linalg.lstsq(design, frame.y, rcond=None)[0]
    kwargs = {"vce": vce, "cluster": ["district"] if vce == "cluster" else None}
    base = load_data(frame).est.reghdfe("y", ["x", "z"], ["firm"], **kwargs)
    changed = load_data(frame.assign(x=unit * frame.x)).est.reghdfe(
        "y", ["x", "z"], ["firm"], **kwargs
    )
    scales = np.array([unit, 1.0, 1.0])
    np.testing.assert_allclose(
        changed.coef.values[:2].to_numpy() * scales[:2], dummy_beta[:2]
    )
    np.testing.assert_allclose(changed.coef.values * scales, base.coef.values)
    np.testing.assert_allclose(
        changed.vcov.to_pandas().to_numpy() * np.outer(scales, scales),
        base.vcov.to_pandas(),
    )
    np.testing.assert_allclose(changed.resid, base.resid, atol=1e-12)
    assert changed.f_stat == pytest.approx(base.f_stat)


@pytest.mark.parametrize(
    "absorb,group,reference",
    [
        (
            ["firm"],
            ["firm"],
            [0.03378613332006879, 0.02999397439449646, 0.01106365262823947],
        ),
        (
            ["firm"],
            ["firm_copy"],
            [0.03378613332006879, 0.02999397439449646, 0.01106365262823947],
        ),
        (
            ["firm"],
            ["district"],
            [0.04552772419571648, 0.0353626673630385, 0.01466148246027672],
        ),
        (
            ["firm"],
            ["firm", "year"],
            [0.04240674996779575, 0.04612449307891443, 0.01811482856930276],
        ),
        (
            ["firm"],
            ["district", "year"],
            [0.04893652348338789, 0.04697053419302024, 0.02240769679116492],
        ),
        (
            ["firm", "year"],
            ["firm"],
            [0.03146921209686476, 0.02572339876407242, 0.01029907304634993],
        ),
        (
            ["firm", "year"],
            ["firm_copy"],
            [0.03146921209686476, 0.02572339876407242, 0.01029907304634993],
        ),
        (
            ["firm", "year"],
            ["district"],
            [0.03825725381502041, 0.03410803622768296, 0.01227594233351078],
        ),
        (
            ["firm", "year"],
            ["firm", "year"],
            [0.04085440172296735, 0.040226422287201, 0.006438423228768166],
        ),
        (
            ["firm", "year"],
            ["district", "year"],
            [0.0425518693051453, 0.0420835931325882, 0.01016342067388097],
        ),
    ],
)
def test_cluster_nested_dof_stata_reference(
    absorb: list[str], group: list[str], reference: list[float]
) -> None:
    """同一 firm_frame 以 Stata/MP 18 运行 reghdfe y x z, absorb(...) vce(cluster ...) 的原值。"""
    result = load_data(firm_frame()).est.reghdfe(
        "y", ["x", "z"], absorb, vce="cluster", cluster=group
    )
    np.testing.assert_allclose(
        result.std_error.values, reference, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("estimator", ["2sls", "liml", "gmm"])
@pytest.mark.parametrize("unit", [1e-17, 1e17])
def test_iv_regressor_and_instrument_units(estimator: str, unit: float) -> None:
    """单位变化既不制造欠识别，也不改变模型诊断和原尺度的协方差。"""
    frame = model_survey().data.to_pandas()
    args = ("outcome", ["x", "z"], ["endogenous"], ["instrument", "instrument2"])
    options = {"estimator": estimator, "vce": "robust"}
    base = load_data(frame).est.ivreg2(*args, **options)
    changed = load_data(
        frame.assign(
            endogenous=frame.endogenous * unit, instrument=frame.instrument / unit
        )
    ).est.ivreg2(*args, **options)
    scales = np.array([unit, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(changed.coef.values * scales, base.coef.values)
    np.testing.assert_allclose(
        changed.vcov.to_pandas().to_numpy() * np.outer(scales, scales),
        base.vcov.to_pandas(),
    )
    for prop in ("widstat", "idstat", "endog_test_stat", "j_stat"):
        assert getattr(changed, prop) == pytest.approx(getattr(base, prop))


@pytest.mark.parametrize("model", ["fe", "re", "be", "mle", "pa"])
def test_panel_membership_allows_mixed_hashable_labels(model: str) -> None:
    """企业编号在整数和字符串间一一重编码后面板拟合与参数顺序不变。"""
    frame = model_survey().data.to_pandas()
    frame["mixed"] = frame.firm.map(lambda v: v if v % 2 else f"公司{v}")
    tab = load_data(frame)
    tab.xtset("firm", "year")
    reference = tab.est.xtreg("outcome", ["x", "z"], model=model)
    tab.xtset("mixed", "year")
    changed = tab.est.xtreg("outcome", ["x", "z"], model=model)
    pd.testing.assert_series_equal(changed.coef.values, reference.coef.values)
    pd.testing.assert_series_equal(changed.std_error.values, reference.std_error.values)


def test_heckman_unselected_outcome_and_placeholder_and_no_false_success() -> None:
    """显式选择指示器时未入选者只需选择方程数据，入选者无效值仍导致错误。"""
    frame = model_survey().data.to_pandas()
    tab = load_data(frame)
    reference = tab.est.heckman(
        "observed_outcome", "x", ["z"], select_var="selected", method="twostep"
    )
    unselected = frame["selected"].eq(0)
    frame["x"] = frame.x.astype(object)
    frame.loc[unselected, "x"] = "未记录"
    frame.loc[unselected, "observed_outcome"] = np.inf
    tab = load_data(frame)
    changed = tab.est.heckman(
        "observed_outcome", "x", ["z"], select_var="selected", method="twostep"
    )
    pd.testing.assert_series_equal(changed.coef.values, reference.coef.values)
    pd.testing.assert_series_equal(changed.sample.values, reference.sample.values)


def test_precision_guard_also_applies_to_boxed_integers_and_preserves_history() -> None:
    """object 存储的超宽整数也必须在估计前发现精度丢失。"""
    frame = firm_frame()
    frame["oversized"] = pd.Series([2**63 + i for i in range(len(frame))], dtype=object)
    tab = load_data(frame)
    successful = tab.est.reg("y", ["x"])
    with pytest.raises(ValueError, match="precision"):
        tab.est.reg("y", ["oversized"])
    assert tab.result is successful and len(tab.results.history) == 1


def test_iv_cannot_identify_a_slope_from_fixed_effect_projection_noise() -> None:
    """不平衡面板中，工具只含两个固定效应的线性组合时，迭代残差不能充当工具。"""
    rng = np.random.default_rng(55)
    n = 200
    firm, year = rng.integers(16, size=n), rng.integers(8, size=n)
    z, v, u = rng.normal(size=(3, n))
    endog = z + v
    absorbed = 2 * firm - 0.7 * year
    tab = load_data(
        pd.DataFrame(
            dict(
                y=endog + u + firm,
                e=endog,
                z=z,
                firm=firm,
                year=year,
                absorbed=absorbed,
                redundant=z + absorbed,
            )
        )
    )
    good = tab.est.ivreghdfe("y", [], ["e"], ["z"], ["firm", "year"])
    for instruments in [["absorbed"], ["redundant", "z"]]:
        with pytest.raises(ValueError, match="absorb"):
            tab.est.ivreghdfe("y", [], ["e"], instruments, ["firm", "year"])
    assert tab.result is good and tab.results.history[-1].result is good


def test_exactly_orthogonal_instrument_rejected_without_intercept() -> None:
    """工具和解释变量虽都变化，但在样本中正交时结构系数仍不可识别。"""
    z = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x = np.array([1.0, 1.0, 1.0, 1.0, -2.0])
    tab = load_data(pd.DataFrame(dict(z=z, x=x, y=[1, 3, 4, 2, 5])))
    with pytest.raises(ValueError, match="underidentified"):
        tab.est.ivreg("y", [], ["x"], ["z"], is_con=False)


@pytest.mark.parametrize(
    "two_effects, clusters, reference",
    [
        (False, ["firm"], [0.07917569886406237, 0.08615242484978235]),
        (False, ["clone"], [0.07917569886406237, 0.08615242484978235]),
        (False, ["district"], [0.07356238530685381, 0.07751404032435660]),
        (False, ["firm", "year"], [0.06434283361545942, 0.07247235327294356]),
        (False, ["district", "year"], [0.05890190287458177, 0.06374392418586486]),
        (True, ["firm"], [0.08241340940221979, 0.09083587628515365]),
        (True, ["clone"], [0.08241340940221979, 0.09083587628515365]),
        (True, ["district"], [0.09207515757778048, 0.08915117876950204]),
        (True, ["firm", "year"], [0.06286033485692119, 0.07539069873111062]),
        (True, ["district", "year"], [0.07533735801681625, 0.07647287135105238]),
    ],
)
def test_absorbed_iv_cluster_slope_standard_errors(
    two_effects: bool,
    clusters: list[str],
    reference: list[float],
) -> None:
    """以 Stata/MP 18 的 ivreghdfe 独立核对结构斜率 SE，包含嵌套效应与多向聚类。"""
    frame = model_survey().data.to_pandas()
    tab = load_data(frame.assign(clone=frame.firm, district=frame.firm // 3))
    absorb = ["firm", "year"] if two_effects else ["firm"]
    for is_con in (True, False):
        res = tab.est.ivreghdfe(
            "outcome",
            ["x"],
            ["endogenous"],
            ["instrument", "instrument2"],
            absorb,
            vce="cluster",
            cluster=clusters,
            is_con=is_con,
        )
        np.testing.assert_allclose(
            res.std_error.values.loc[["x", "endogenous"]],
            reference,
            rtol=1e-10,
            atol=1e-12,
        )
