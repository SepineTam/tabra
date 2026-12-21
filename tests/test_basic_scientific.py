#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_basic_scientific.py

from decimal import Decimal
from math import ceil, floor, log, sqrt

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, ConditionSyntaxError, ConditionTypeError, Expression, cal, load_data
from tabra.core.calculate import ExpressionTypeError


def check_export(rule: Condition, frame: pd.DataFrame, expected: list[bool]) -> None:
    """在独立命名空间执行导出代码，检查类型、重复行标签及每个位置的入选结果。"""
    scope = {"df": frame}
    exec(compile(rule.to_pandas_code(), "<scientific condition>", "exec"), scope)
    pd.testing.assert_series_equal(scope["mask"], pd.Series(expected, index=frame.index, dtype=bool))


@pytest.mark.parametrize(("name", "expected"), [
    ("abs", [4., 0., 4., None]), ("sqrt", [None, 0., 2., None]),
    ("ln", [None, None, log(4), None]), ("log", [None, None, log(4), None]),
    ("log10", [None, None, np.log10(4), None]), ("exp", [np.exp(-4), 1., np.exp(4), None]),
    ("floor", [-4., 0., 4., None]), ("ceil", [-4., 0., 4., None]),
])
def test_elementwise_functions_across_interfaces(name: str, expected: list[float | None]) -> None:
    """每个逐行函数的字符串、cal、写入和条件转写都使用相同的手算样本。"""
    frame = pd.DataFrame({"x": pd.array([-4, 0, 4, None], dtype="Int8")})
    tab = load_data(frame)
    symbol = getattr(cal, name)
    for expr in [Expression(f"{name}(x)"), Expression(f"@{name}(x)"), symbol("x"), symbol.x, symbol(cal.x)]:
        result = expr.evaluate(tab.data)
        np.testing.assert_allclose(result.to_numpy(dtype=float, na_value=np.nan),
                                   np.array(expected, dtype=float), equal_nan=True)
    tab.data.gen("result", symbol.x)
    tab.data.replace("result", f"{name}(x)")
    np.testing.assert_allclose(tab.data.get_variable("result").to_numpy(dtype=float),
                               np.array(expected, dtype=float), equal_nan=True)
    rule = Condition(f"{name}(x) > 1")
    mask = [value is not None and value > 1 for value in expected]
    assert rule.evaluate(tab.data).tolist() == mask
    check_export(rule, frame.set_axis([4, 1, 4, 1]), mask)


@pytest.mark.parametrize(("name", "expected"), [
    ("sum", 15.), ("total", 15.), ("count", 3.), ("min", 2.), ("max", 9.), ("median", 4.),
    ("mean", 5.), ("variance", 13.), ("sd", sqrt(13.)), ("std", sqrt(13.)),
])
def test_aggregates_across_interfaces(name: str, expected: float) -> None:
    """数值含缺失时仍按有效观测聚合，数值表达式与 @ 前缀均可使用。"""
    frame = pd.DataFrame({"x": pd.array([2, 4, 9, None], dtype="Int64")})
    tab = load_data(frame)
    for expr in [f"{name}(x)", getattr(cal, name).x, f"@{name}(x)"]:
        tab.data.egen("result", expr, replace=True)
        np.testing.assert_allclose(tab.data.get_variable("result").to_numpy(dtype=float), [expected] * 4)
    rule = Condition(f"x >= {name}(x)")
    mask = [n >= expected for n in [2, 4, 9]] + [False]
    assert rule.evaluate(tab.data).tolist() == mask
    check_export(rule, frame.set_axis([8, 8, 0, 1]), mask)


def test_empty_singleton_and_nonnumeric_aggregates() -> None:
    """空样本的和与个数为零，离散程度至少需要两个有效值；文本只可计数。"""
    tab = load_data(pd.DataFrame({"x": pd.array([None, None], dtype="Int64"), "text": ["a", None],
                                  "once": [7., None]}))
    for name in ["min", "max", "median", "sd", "variance", "mean"]:
        assert Expression(f"{name}(x)").evaluate(tab.data).isna().all()
        with pytest.raises(ExpressionTypeError):
            Expression(f"{name}(text)").evaluate(tab.data)
    for name in ["sum", "count"]:
        assert Expression(f"{name}(x)").evaluate(tab.data).tolist() == [0, 0]
    assert cal.count.text.evaluate(tab.data).tolist() == [1, 1]
    assert cal.sd.once.evaluate(tab.data).isna().all()
    assert cal.variance.once.evaluate(tab.data).isna().all()
    assert cal.median.once.evaluate(tab.data).tolist() == [7., 7.]
    with pytest.raises(ConditionTypeError):
        Condition("sum(text) > 0").evaluate(tab.data)
    for name in ["ln", "log10", "sqrt", "abs", "floor", "ceil"]:
        with pytest.raises(ExpressionTypeError):
            Expression(f"{name}(text)").evaluate(tab.data)


def test_precision_of_absolute_rounding_and_wide_aggregates() -> None:
    """绝对值、取整、和、中位数及方差在 int64/uint64 边界保持精确。"""
    big = 2**63
    frame = pd.DataFrame({"x": pd.array([big, big + 1, None], dtype="UInt64"),
                          "y": pd.array([-big, -1, None], dtype="Int64"),
                          "decimal": [Decimal("-2.1"), Decimal("3.1"), None]})
    data = load_data(frame).data
    assert abs(cal.y).evaluate(data).tolist() == [big, 1, pd.NA]
    for name, fn in [("ceil", ceil), ("floor", floor)]:
        assert getattr(cal, name).decimal.evaluate(data).tolist() == [fn(Decimal("-2.1")), fn(Decimal("3.1")), pd.NA]
        assert getattr(cal, name).x.evaluate(data).tolist() == [big, big + 1, pd.NA]
    assert cal.sum.x.evaluate(data).iloc[0] == big * 2 + 1
    assert cal.median.x.evaluate(data).iloc[0] == Decimal("9223372036854775808.5")
    assert cal.variance.x.evaluate(data).iloc[0] == 0.5
    assert cal.min.x.evaluate(data).iloc[0] == big and cal.max.x.evaluate(data).iloc[0] == big + 1
    assert Expression("sum(decimal)").evaluate(data).iloc[0] == Decimal("1.0")
    check_export(Condition("x > median(x)"), frame, [False, True, False])


def test_domain_edges_and_intermediate_float_overflow() -> None:
    """超出双精度的输入仍可有有限的平方根；乘法溢出仅影响该行。"""
    frame = pd.DataFrame({"x": [Decimal("1e-600"), Decimal("-1e-600"), Decimal("1e400")],
                          "f": [1e300, 3., 0.]})
    data = load_data(frame).data
    roots = cal.sqrt.x.evaluate(data)
    assert roots.iloc[0] == pytest.approx(1e-300, abs=0.)
    assert pd.isna(roots.iloc[1]) and roots.iloc[2] == pytest.approx(1e200)
    assert cal.log10.x.evaluate(data).iloc[2] == 400.
    result = Expression("f * 1e100").evaluate(data)
    assert result.isna().tolist() == [True, False, False] and result.iloc[1] == pytest.approx(3e100)
    check_export(Condition("missing(f * 1e100)"), frame, [True, False, False])
    assert cal.exp.f.evaluate(data).isna().tolist() == [True, False, False]


def test_python_floor_division_remainder_and_power() -> None:
    """正负整数、Decimal 和数据缺失遵守 a = (a//b)*b + a%b，零除和无实数幂结果逐行置缺。"""
    frame = pd.DataFrame({"a": [Decimal("-5.5"), Decimal("5.5"), Decimal("-5.5"), Decimal("0"), None],
                          "b": [2, -2, -2, 0, 3]})
    data = load_data(frame).data
    quot = (cal.a // cal.b).evaluate(data)
    rem = (cal.a % cal.b).evaluate(data)
    assert quot.iloc[:3].tolist() == [-3, -3, 2] and rem.iloc[:3].tolist() == [.5, -.5, -1.5]
    assert quot.iloc[3:].isna().all() and rem.iloc[3:].isna().all()
    assert (2 % cal.b).evaluate(data).iloc[:3].tolist() == [0, 0, 0]
    check_export(Condition("a == (a // b) * b + a % b"), frame, [True, True, True, False, False])
    whole = load_data(pd.DataFrame({"x": pd.array([2**62, -2, 0, None], dtype="Int64")})).data
    assert (cal.x ** 2).evaluate(whole).iloc[0] == 2**124
    assert (cal.x ** -1).evaluate(whole).iloc[1] == -.5


def test_expression_function_and_column_namespace() -> None:
    """同名列可按字符串或方括号取原值，常用的 var 列仍可直接点取。"""
    data = load_data(pd.DataFrame({"var": [2, 3], "sum": [2, 7]})).data
    assert (cal.var * 2).evaluate(data).tolist() == [4, 6]
    assert (cal["sum"] + cal.sum("sum")).evaluate(data).tolist() == [11, 16]
    assert Expression("sum + sum(sum)").evaluate(data).tolist() == [11, 16]


def test_missing_literals_in_math_and_strict_predicate_grammar() -> None:
    """显式缺失标量在运算中传播；成员集合、排序比较和日期继续使用原有约束。"""
    frame = pd.DataFrame({"x": [1, 2]})
    data = load_data(frame).data
    for formula in ("sqrt(missing)", "abs(missing)", "x + missing", "missing % x"):
        assert Expression(formula).evaluate(data).isna().all()
        rule = Condition(f"missing({formula})")
        assert rule.evaluate(data).tolist() == [True, True]
        check_export(rule, frame, [True, True])
    for expression in ["x > missing", "x in [missing]", "x == date(missing)"]:
        with pytest.raises(ConditionSyntaxError):
            Condition(expression)
    with pytest.raises(ConditionTypeError):
        Condition("x in [median(x), 'text']")


@pytest.mark.parametrize("values", [
    pd.Series([np.uint64(2**64 - 1), np.uint64(2**64 - 2), pd.NA], dtype=object),
    pd.Series([np.uint64(2**63 + 3), np.float64(.125), pd.NA], dtype=object),
    pd.Series([np.uint64(2**63 + 3), np.float64(.125), Decimal("2.5"), pd.NA], dtype=object),
    pd.Series([Decimal("100000000000000000000000000000000001"),
               Decimal("100000000000000000000000000000000003"), pd.NA], dtype=object),
    pd.Series([np.inf, 1., None]), pd.Series([np.inf, -np.inf, None]),
    pd.Series([1.7e308, -1.7e308, None]), pd.Series([10**400, 2 * 10**400, None], dtype=object),
    pd.Series([pd.NA, pd.NA], dtype="Float64"), pd.Series([None, None], dtype=object),
])
def test_summary_agrees_with_aggregates(values: pd.Series) -> None:
    """所有支持的数值样本，包括混合宽整数、浮点和 Decimal，分别核对两条公开路径。"""
    frame = values.to_frame("x")
    data = load_data(frame).data
    summary = data.get_variable("x").summary
    report = data.summarize("x").iloc[0]
    assert summary.n == values.notna().sum()
    for name, field in [("mean", "mean"), ("sd", "std"), ("min", "min"), ("max", "max")]:
        expected = getattr(summary, field)
        actual = Expression(f"{name}(x)").evaluate(data).iloc[0]
        if expected is None:
            assert pd.isna(actual) and pd.isna(report[field])
            check_export(Condition(f"missing({name}(x))"), frame, [True] * len(values))
        else:
            assert actual == expected == report[field]
            check_export(Condition(f"{name}(x) == {name}(x)"), frame, [True] * len(values))


def test_wide_mixed_numbers_and_exact_division() -> None:
    """超大整数与小数混合时仍能区分相邻数；溢出和负数商也按行处理。"""
    big = 2**63
    frame = pd.DataFrame({"x": pd.Series([np.uint64(big + 3), Decimal("0.25"), np.float64(.5), pd.NA], dtype=object)})
    data = load_data(frame).data
    assert cal.sum.x.evaluate(data).iloc[0] == Decimal("9223372036854775811.75")
    assert data.get_variable("x").summary.mean == Decimal("3074457345618258603.25") + Decimal(2) / 3
    assert Expression("x + 0.25").evaluate(data).iloc[0] == Decimal("9223372036854775811.25")
    assert Expression("x / 1").evaluate(data).iloc[0] == big + 3
    assert Expression("x / 2").evaluate(data).iloc[0] == Decimal("4611686018427387905.5")
    check_export(Condition("x / 2 > 4611686018427387905"), frame, [True, False, False, False])
    vast = pd.Series([10**500, 1, None], dtype=object).to_frame("x")
    values = Expression("x / 2").evaluate(load_data(vast).data)
    assert values.iloc[0] == 5 * 10**499 and values.iloc[1] == .5
    decimals = [Decimal("1" + "0"*60 + "1"), Decimal("1" + "0"*60 + "3")]
    exact = Decimal("1" + "0"*60 + "2")
    d = load_data(pd.DataFrame({"x": decimals})).data
    assert d.get_variable("x").summary.mean == cal.mean.x.evaluate(d).iloc[0] == exact
    assert cal.median.x.evaluate(d).iloc[0] == exact


@pytest.mark.parametrize("formula", [
    "abs(flag)", "sqrt(flag)", "ln(flag)", "exp(flag)", "floor(flag)", "ceil(flag)", "log10(flag)",
    "mean(flag)", "sum(flag)", "median(flag)", "sd(flag)", "variance(flag)", "count(flag)", "min(flag)", "max(flag)",
    "+flag", "-flag", "flag + flag", "flag - 1", "flag * flag", "2 / flag", "2 // flag", "flag % 2", "flag ^ -1",
])
def test_boolean_storage_matches_integer_indicators_in_math(formula: str) -> None:
    """逐行函数、统计、四则和正负号使用 0/1 计算；裸条件仍选取真值行。"""
    raw = pd.DataFrame({"flag": pd.array([False, True, pd.NA], dtype="boolean")})
    codes = pd.DataFrame({"flag": pd.array([0, 1, pd.NA], dtype="Int8")})
    data = load_data(raw).data
    result = Expression(formula).evaluate(data)
    expected = Expression(formula).evaluate(load_data(codes).data)
    pd.testing.assert_series_equal(result, expected, check_dtype=False)
    for value in result.dropna():
        assert not isinstance(value, (bool, np.bool_))
    rule = Condition(f"({formula}) > 0")
    mask = rule.evaluate(load_data(codes).data).tolist()
    assert rule.evaluate(data).tolist() == mask
    check_export(rule, raw, mask)
    assert Condition("flag").evaluate(data).tolist() == [False, True, False]


def test_long_decimal_arithmetic_keeps_low_digits() -> None:
    """几十位 Decimal 加减、乘、整数幂和取负时要保留低位，否则条件会静默错选。"""
    n = 10**60 + 1
    frame = pd.DataFrame({"x": [Decimal(n), None]})
    data = load_data(frame).data
    for formula, expected in [("x + 1", n + 1), ("x - 1", n - 1), ("x * 2", 2*n), ("x ^ 2", n*n),
                              ("-x", -n), ("x // 4", n // 4), ("x % 4", n % 4)]:
        actual = Expression(formula).evaluate(data)
        assert actual.iloc[0] == expected and pd.isna(actual.iloc[1])
    rule = Condition("x + 1 > x & -x < 0")
    assert rule.evaluate(data).tolist() == [True, False]
    check_export(rule, frame, [True, False])
