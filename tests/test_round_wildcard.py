#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_round_wildcard.py

from decimal import Decimal

import pandas as pd
import numpy as np
import pytest

from tabra import Condition, ConditionColumnError, ConditionTypeError, Expression, cal, load_data


def check(rule: Condition, df: pd.DataFrame, expected: list[bool], **params) -> None:
    """用手算值同时核对本地绑定和独立 pandas 转写，导出支持重复行索引。"""
    assert rule.evaluate(load_data(df).data, params=params).tolist() == expected
    source = df.set_axis([3] * len(df))
    namespace = {"df": source, "params": params}
    exec(rule.to_pandas_code(), namespace)
    pd.testing.assert_series_equal(namespace["mask"], pd.Series(expected, index=source.index, dtype=bool))


def test_wildcard_all_matches_three_valued_logic_and_rebinding() -> None:
    """同一规则每次按表的实际列名重绑定，否定在全匹配后计算。"""
    df = pd.DataFrame({"age_a": [20, None, 20, 17], "age_b": [23, 19, None, 20], "x": [0, 1, 0, 0]})
    rule = Condition("age_* > @cut")
    check(rule, df, [True, False, False, False], cut=18)
    check(~rule, df, [False, False, False, True], cut=18)
    check(rule | Condition("x"), df, [True, True, False, False], cut=18)
    check(rule, df.drop(columns="age_a"), [True, True, False, True], cut=18)
    check(Condition("age_* <= age_*"), df, [True, False, False, True])
    with pytest.raises(ConditionColumnError, match="age_"):
        rule.evaluate(load_data(df[["x"]]).data, params={"cut": 18})
    with pytest.raises(KeyError, match="age_"):
        exec(rule.to_pandas_code(), {"df": df[["x"]], "params": {"cut": 18}})


def test_wildcard_names_multiplication_and_literal_star() -> None:
    """引用的星号是原名；乘法与字符串中的模式均保持其原义。"""
    df = pd.DataFrame({"age_*": [2, 9], "age_long": [5, 9], "units_": [5, 0], "cut": [2, 1]})
    check(Condition("`age_*` == 2"), df, [True, False])
    check(Condition("units_*2 == 10"), df, [True, False])
    check(Condition("sqrt(age_*) > cut"), df, [False, True])
    check(Condition("(age_* + 2) / 2 > 3"), df, [False, True])
    check(Condition("units_ * -1 < 0"), df, [True, False])
    check(Condition("age_* > 0 & age_* < 9"), df, [True, False])
    with pytest.raises(ValueError):
        exec(Condition("age_* > 0").to_pandas_code(), {"df": pd.DataFrame([[1, 2]], columns=["age_a", "age_a"])})


@pytest.mark.parametrize("digits", [-1, 0, 2])
def test_round_python_cal_formula_condition_and_export(digits: int) -> None:
    """取舍由小数位数决定，中点取偶，覆盖正负与缺失以及高精度十进制。"""
    values = [Decimal("1.225"), Decimal("-1.235"), Decimal("25"), Decimal("100000000000000000000000000.25"), None]
    frame = pd.DataFrame({"x": values})
    data = load_data(frame).data
    from decimal import localcontext
    with localcontext() as ctx:
        ctx.prec = 60
        expected = [round(x, digits) if x is not None else pd.NA for x in values]
    for expr in (cal.round(cal.x, digits), round(cal.x, digits), Expression("round(x, @n)")):
        assert expr.evaluate(data, params={"n": digits}).tolist() == expected
    check(Condition("round(x, @n) >= 0"), frame, [bool(v >= 0) if pd.notna(v) else False for v in expected], n=digits)
    with pytest.raises(ConditionTypeError, match="integer"):
        Condition("round(x, 1.5) > 0")


def test_rank_exact_large_numbers_ties_and_missing() -> None:
    """并列平均名次，不提前把相邻大整数转换成 double。"""
    df = pd.DataFrame({"x": pd.array([2**63 + 2, 2**63 + 1, None, 2**63 + 2], dtype="UInt64")})
    expected = [2.5, 1.0, pd.NA, 2.5]
    assert cal.rank.x.evaluate(load_data(df).data).tolist() == expected
    check(Condition("rank(x) > 1"), df, [True, False, False, True])


@pytest.mark.parametrize("name, operation", [("sin", np.sin), ("cos", np.cos)])
def test_trigonometry_uses_radians(name, operation) -> None:
    """零、半个圆周、负角与缺失在所有公开入口中一致。"""
    frame = pd.DataFrame({"x": [0., np.pi / 2, np.pi, -np.pi / 2, np.nan, np.inf]})
    with np.errstate(invalid="ignore"):
        expected = operation(frame.x.to_numpy())
    for expr in (Expression(f"{name}(x)"), getattr(cal, name).x):
        actual = expr.evaluate(load_data(frame).data)
        np.testing.assert_allclose(actual.to_numpy(dtype=float, na_value=np.nan), expected, atol=1e-15, equal_nan=True)
    check(Condition(f"{name}(x) > 0.5"), frame, (expected > 0.5).tolist())
