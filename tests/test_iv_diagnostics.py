#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_iv_diagnostics.py

"""IV 诊断以 Stata 18 冻结结果和可手算的退化情形为参照。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tabra import load_data


FIXTURES = Path(__file__).parent / "fixtures" / "iv_diagnostics"
GOLD = pd.read_csv(FIXTURES / "stata.csv", skipinitialspace=True, na_values=".").to_dict("records")


@pytest.mark.parametrize("reference", GOLD, ids=[
    f"{case['endogenous']}-{case['spec']}-{case['estimator']}" for case in GOLD
])
def test_public_iv_diagnostics_match_stata(reference: dict) -> None:
    """独立验收一和两内生变量、估计器、VCE、吸收效应以及嵌套聚类修正。"""
    frame = pd.read_csv(FIXTURES / "survey.csv", float_precision="round_trip")
    tab = load_data(frame)
    spec, method = reference["spec"], reference["estimator"]
    endog = ["endogenous"] if reference["endogenous"] == "one" else ["endogenous", "second_endog"]
    instruments = ["instrument", "instrument2", "instrument3"]
    cluster = None
    if spec.endswith("cl2"):
        cluster = ["firm", "year"]
    elif spec.endswith("cl"):
        cluster = ["firm"]
    elif spec == "fe_non_nested":
        cluster = ["year"]
    vce = "cluster" if cluster else "robust" if spec.endswith("hc") else "unadjusted"
    kwargs = dict(estimator=method, vce=vce, cluster=cluster)
    if method == "kclass":
        kwargs["kclass_k"] = 0.6
    if "fe_" in spec:
        absorb = ["firm", "year"] if spec == "twoway_fe_cl" else ["firm"]
        result = tab.est.ivreghdfe("outcome", ["z"], endog, instruments, absorb, **kwargs)
    else:
        result = tab.est.ivreg2("outcome", ["z"], endog, instruments, **kwargs)
    for actual, gold in [(result.idstat, "idstat"), (result.widstat, "widstat"), (result.j_stat, "j")]:
        assert actual == pytest.approx(reference[gold], abs=1e-8, rel=1e-7)
    first = result.first_stage_f_by_variable
    for i, term in enumerate(endog, start=1):
        assert first[term] == pytest.approx(reference[f"first{i}"], abs=1e-8, rel=1e-7)
    assert result.first_stage_f == min(first.values())
    assert result.idpval == pytest.approx(stats.chi2.sf(reference["idstat"], len(instruments) - len(endog) + 1))
    assert result.j_pval == pytest.approx(stats.chi2.sf(reference["j"], len(instruments) - len(endog)))
    if reference["c"] == 0:
        # 这些两维聚类样本的扩展矩协方差不正定。ivreg2 的零哨兵对应 Tabra 缺失。
        assert result.endog_test_stat is None and result.endog_test_pval is None
    else:
        assert result.endog_test_stat == pytest.approx(reference["c"], abs=1e-8, rel=1e-7)
        assert result.endog_test_pval == pytest.approx(stats.chi2.sf(reference["c"], len(endog)))
    assert result.widstat_name == ("Cragg-Donald Wald F" if vce == "unadjusted" else "Kleibergen-Paap rk Wald F")


def test_exact_identification_and_first_stage_perfect_fit() -> None:
    """恰好识别不报告过度识别统计，第一阶段完全拟合的诊断不产生伪有限值。"""
    frame = pd.read_csv(FIXTURES / "survey.csv")
    tab = load_data(frame)
    result = tab.est.ivreg2("outcome", ["z"], ["endogenous"], ["instrument"], vce="robust")
    assert result.j_stat is result.j_pval is None and result.j_df == 0
    frame["endogenous"] = frame["instrument"]
    fitted = load_data(frame).est.ivreg2("outcome", ["z"], ["endogenous"], ["instrument"], vce="robust")
    assert fitted.first_stage_f is fitted.idstat is fitted.widstat is None
    assert fitted.endog_test_stat is None


def test_rank_deficient_cluster_moments_are_unavailable() -> None:
    """簇数少于被检验的独立矩数时不把广义逆二次型冒充卡方或 F。"""
    frame = pd.read_csv(FIXTURES / "survey.csv")
    frame["group"] = np.arange(len(frame)) % 2
    result = load_data(frame).est.ivreg2(
        "outcome", ["z"], ["endogenous"], ["instrument", "instrument2", "instrument3"],
        vce="cluster", cluster=["group"],
    )
    assert result.idstat is result.widstat is result.first_stage_f is None
    assert result.j_stat is result.endog_test_stat is None


def test_rank_and_moment_tests_invariant_to_instrument_units_and_rotations() -> None:
    """对调内生变量并改变工具列单位和基底，联合识别及过度识别统计应保持不变。"""
    frame = pd.read_csv(FIXTURES / "survey.csv", float_precision="round_trip")
    frame["new_z1"] = (frame["instrument"] + frame["instrument3"]) * 1e6
    frame["new_z2"] = frame["instrument2"] * 1e-4
    tab = load_data(frame)
    original = tab.est.ivreg2("outcome", ["z"], ["endogenous", "second_endog"],
                              ["instrument", "instrument2", "instrument3"], vce="robust")
    transformed = tab.est.ivreg2("outcome", ["z"], ["second_endog", "endogenous"],
                                 ["new_z1", "new_z2", "instrument3"], vce="robust")
    for name in ("idstat", "widstat", "j_stat", "endog_test_stat"):
        assert getattr(transformed, name) == pytest.approx(getattr(original, name), abs=1e-8)
