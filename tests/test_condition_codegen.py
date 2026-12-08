#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_condition_codegen.py

from decimal import Decimal
from itertools import product

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, ConditionColumnError, ConditionSyntaxError, ConditionTypeError
from tabra.data import Dataset


def run_export(condition: Condition, frame: pd.DataFrame, *, params: dict[str, object] | None = None) -> pd.Series:
    """只提供 df 和条件参数，独立运行导出的源码并核对行索引。"""
    source = condition.to_pandas_code()
    namespace = {"df": frame, "params": params}
    exec(compile(source, "<exported pandas condition>", "exec"), namespace)
    mask = namespace["mask"]
    pd.testing.assert_index_equal(mask.index, frame.index, exact=True)
    assert mask.dtype == bool and mask.name is None
    return mask


@pytest.fixture
def frame() -> pd.DataFrame:
    """使用非默认重复索引、不同位置的缺失、部分标签和长整数。"""
    return pd.DataFrame({
        "y": pd.array([60, None, 40, 80], dtype="Int64"),
        "x": [10.0, 20.0, np.nan, 0.0],
        "城市": pd.array(["北京", "深圳", "上海", None], dtype="string"),
        "missing": ["A=B", None, "missing", "if"],
        "a`b": [0, 1, 1, 2],
        "id": pd.array([2**63+1, 2**63, None, 3], dtype="UInt64"),
        "object_id": np.array([np.uint64(2**63+1), np.uint64(2**63), None, 3], dtype=object),
    }, index=pd.Index([11, 7, 11, 3], name="观测"))


@pytest.mark.parametrize("rule", [
    "y > 50", "y == missing", "missing(y)", "missing is y",
    "y is not missing", "y not is missing", "x != missing", "y is x", "y not is x",
    '城市 in ["北京", "上海"]', '城市 not in ["北京", "上海"]',
    "y in []", "y not in []", "y in [-1, 40.0, 60]",
    'missing(城市) or not 城市 in ["深圳"]',
    "missing(y) | y > 20 & ~missing(x)",
    "0 <= y / x < 8", "missing(y / x)", "-y + 2 * x <= +y",
    "y > 3 | (x > 0 & y < x)", '`missing` is "A=B" and `a``b` == 0',
    'id == 9223372036854775808.0', "object_id > 9223372036854775808.0",
    'id in [9223372036854775808.0]', "x < 1e999", "1 == 1",
])
def test_exported_code_matches_condition(rule: str, frame: pd.DataFrame) -> None:
    """比较解释执行与转写执行的每一行，同时核对数据和行序不被改动。"""
    original = frame.copy()
    condition = Condition(rule)
    expected = condition.evaluate(Dataset.from_pandas(frame.reset_index(drop=True)))
    pd.testing.assert_series_equal(run_export(condition, frame), expected.set_axis(frame.index))
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(("expression", "expected"), [
    ("flag", [True, False, False]), ("~flag", [False, True, False]),
    ("zero_one", [True, False, False]), ("~zero_one", [False, True, False]),
    ("flag & zero_one", [True, False, False]), ("flag | missing(flag)", [True, False, True]),
    ("zero_one & zero_one == 0", [False, False, False]), ("`报告 文本`", [True, True, False]),
    ("zero_one == 0", [False, True, False]), ("zero_one + 1 == 2", [True, False, False]),
])
def test_bare_column_uses_variable_type(expression: str, expected: list[bool]) -> None:
    """布尔及数值指示列按真假判断，原始编码仍可比较和运算，缺失在取反时仍为未知。"""
    frame = pd.DataFrame({
        "flag": pd.array([True, False, None], dtype="boolean"),
        "zero_one": pd.array([1, 0, None], dtype="Int64"),
        "报告 文本": pd.array(["", "记录", None], dtype="string"),
    }, index=[7, 7, 1])
    rule = Condition(expression)
    assert rule.evaluate(Dataset.from_pandas(frame.reset_index(drop=True))).tolist() == expected
    assert run_export(rule, frame).tolist() == expected
    assert run_export(rule, frame.iloc[:0]).empty


def test_same_bare_rule_reads_type_of_each_dataset() -> None:
    """单列的解释在求值时决定，包括全缺失的布尔列、数值列和非布尔的分类列。"""
    rule = ~Condition("v")
    for series, expected in [
        (pd.Series([None], dtype="boolean"), [False]),
        (pd.Series([None], dtype="Int64"), [True]),
        (pd.Series([True, False], dtype=bool), [False, True]),
        (pd.Series(pd.Categorical([True, False, None])), [False, False, True]),
    ]:
        frame = series.to_frame("v")
        assert rule.evaluate(Dataset.from_pandas(frame)).tolist() == expected
        assert run_export(rule, frame).tolist() == expected


def test_indicator_reclassified_when_codes_change() -> None:
    """同一规则每次按当前取值推断；出现 2 后按非缺失筛行，恢复 0/1 后重新按真假筛行。"""
    data = Dataset.from_pandas(pd.DataFrame({"mpg": pd.array([0, 1, None], dtype="Int8")}))
    rule = Condition("mpg")
    for code, kind, selected in [
        (1, "boolean", [False, True, False]), (2, "integer", [True, True, False]),
        (1, "boolean", [False, True, False]),
    ]:
        data.iloc[1, 0] = code
        assert data.describe("mpg").iloc[0]["dtype"] == kind
        assert str(data.get_variable("mpg").values.dtype) == "Int8"
        assert rule.evaluate(data).tolist() == selected
        assert run_export(rule, data.to_pandas()).tolist() == selected
        if kind == "boolean":
            for expression, expected in [("mpg == True", selected), ("mpg in [False]", [True, False, False])]:
                explicit = Condition(expression)
                assert explicit.evaluate(data).tolist() == expected
                assert run_export(explicit, data.to_pandas()).tolist() == expected


def test_above_mean_replacement_and_bare_column_after_write() -> None:
    """整列均值使用修改前的数据，下一次求值和单列筛选都读取新值。"""
    frame = pd.DataFrame({"mpg": pd.array([0, 10, 20, None], dtype="Int64")}, index=[7, 7, 2, 3])
    data = Dataset.from_pandas(frame.reset_index(drop=True))
    rule = Condition("mpg > @mean(mpg)")
    mask = rule.evaluate(data)
    assert mask.tolist() == [False, False, True, False]
    assert run_export(rule, frame).tolist() == mask.tolist()
    assert Condition("mpg > mean(mpg)").evaluate(data).equals(mask)
    data.iloc[mask, 0] = pd.NA
    assert data.get_variable("mpg").values.tolist() == [0, 10, pd.NA, pd.NA]
    assert Condition("mpg").evaluate(data).tolist() == [True, True, False, False]
    assert rule.evaluate(data).tolist() == [False, True, False, False]
    assert run_export(rule, data.to_pandas()).tolist() == [False, True, False, False]


def test_mean_resolution_full_sample_and_numeric_precision() -> None:
    """列、外部参数和统计函数可以同名，均值跳过缺失并保留相邻大整数的顺序。"""
    big = 2**63
    frame = pd.DataFrame({
        "mean": pd.array([big+2, big+3, None], dtype="UInt64"),
        "flag": pd.array([False, True, None], dtype="boolean"),
        "amount": [Decimal("0.10"), Decimal("0.20"), None],
    })
    data = Dataset.from_pandas(frame)
    rules = [
        ("flag & mean > @mean(mean) & mean >= @mean", [False, True, False]),
        ("@mean(flag) == 0.5 & amount in [mean(amount), @high]", [False, True, False]),
        ("@mean(mean) == mean(mean)", [True, True, True]),
    ]
    params = {"mean": big+3, "high": Decimal("0.20")}
    for expression, expected in rules:
        rule = Condition(expression)
        assert rule.evaluate(data, params=params).tolist() == expected
        assert run_export(rule, frame, params=params).tolist() == expected
    assert data.get_variable("mean").summary.mean == Decimal("9223372036854775810.5")


@pytest.mark.parametrize("values", [pd.array([None, None], dtype="Int64"), [np.inf, -np.inf]])
def test_undefined_mean_is_missing(values: object) -> None:
    """没有有效观测，或同时包含正负无穷时，普通均值比较保留未知。"""
    frame = pd.DataFrame({"x": values})
    data = Dataset.from_pandas(frame)
    for expression, expected in [("~(x > mean(x))", [False, False]), ("missing(@mean(x))", [True, True])]:
        rule = Condition(expression)
        assert rule.evaluate(data).tolist() == expected
        assert run_export(rule, frame).tolist() == expected


def test_statistic_requires_a_registered_name_and_numeric_column() -> None:
    """未注册函数、参数写法错误、未知列和非数值输入分别在对应阶段报错。"""
    for expression in ["x > @unknown(x)", "x > @mean()", "x > mean(x, x)", "x > @mean(@x)"]:
        with pytest.raises(ConditionSyntaxError):
            Condition(expression)
    frame = pd.DataFrame({"x": ["1", "2"]})
    data = Dataset.from_pandas(frame)
    with pytest.raises(ConditionColumnError):
        Condition("mean(absent) > 0").evaluate(data)
    rule = Condition("mean(x) > 0")
    with pytest.raises(ConditionTypeError, match="numeric"):
        rule.evaluate(data)
    with pytest.raises(TypeError, match="numeric"):
        run_export(rule, frame)


def test_dashboard_arithmetic_with_numeric_functions() -> None:
    """验证 A01 原式，包括对数底、非正数、指数溢出、缺失以及重复行号。"""
    frame = pd.DataFrame({
        "col0": pd.array([0, 0, 1, 1000, None, 0, -1000, 0], dtype="Int64"),
        "col1": [0, 0, 4, 0, 0, 0, 0, 0],
        "col2": [10, 10, 10, 1, 1, 1, 0, 1],
        "col3": [1, 10, 10, 1, 1, -1, 10, 0],
    }, index=[7, 7, 3, 9, 2, 99, 2, 0])
    rule = Condition("exp(col0) + col1 + 18 > col2 * ln(col3)")
    expected = [True, False, True, False, False, False, True, False]
    data = Dataset.from_pandas(frame.reset_index(drop=True))
    assert rule.evaluate(data).tolist() == expected
    assert run_export(rule, frame).tolist() == expected
    assert run_export(rule, frame.iloc[:0]).empty


@pytest.mark.parametrize(("expression", "expected"), [
    ("missing(ln(x))", [False, True, True, True]),
    ("~(log(x) > 0)", [True, False, False, False]),
    ("missing(log(x)) | exp(x) == 1", [False, True, True, True]),
    ("ln(x + 1) > 0", [True, False, False, False]),
    ("missing(x / ln(1))", [True, True, True, True]),
    ("ln(exp(0)) == 0 & 4.60 < log(100) < 4.61 & ln(100) == log(100)", [True] * 4),
    ("exp(-1000) == 0 & missing(exp(1000))", [True] * 4),
])
def test_math_missing_and_nested_expressions(expression: str, expected: list[bool]) -> None:
    """用独立预期核对取反、显式缺失、嵌套、常量以及除以函数结果。"""
    frame = pd.DataFrame({"x": pd.array([1, 0, -1, None], dtype="Int64")})
    rule = Condition(expression)
    assert rule.evaluate(Dataset.from_pandas(frame)).tolist() == expected
    assert run_export(rule, frame).tolist() == expected


def test_math_names_columns_and_parameters() -> None:
    """函数名也可以是数据列，参数可在同一条规则的不同求值中换绑。"""
    frame = pd.DataFrame({"ln": [1, 10, None], "exp": [0, 0, 0], "log": [0, 1, 1]})
    data = Dataset.from_pandas(frame)
    rule = Condition("ln(ln) >= log(@cutoff) & exp(exp) == 1 & log >= 0")
    for cutoff, expected in [(5, [False, True, False]), (1, [True, True, False])]:
        assert rule.evaluate(data, params={"cutoff": cutoff}).tolist() == expected
        assert run_export(rule, frame, params={"cutoff": cutoff}).tolist() == expected


def test_math_with_decimal_amounts_and_wide_parameters() -> None:
    """Decimal 金额可与函数值四则运算，输入超出双精度时仍保留可表示的对数。"""
    frame = pd.DataFrame({"amount": [Decimal("2.05"), Decimal("0.1"), None]})
    data = Dataset.from_pandas(frame)
    params = {"large": 10**500, "small": Decimal("1e-500")}
    for expression, expected in [
        ("(exp(0) + amount) * exp(0) - exp(0) > 2", [True, False, False]),
        ("amount / exp(0) == amount", [True, True, False]),
        ("1151 < ln(@large) < 1152 & -1152 < log(@small) < -1151", [True] * 3),
        ("missing(exp(@large)) & exp(-@large) == 0", [True] * 3),
    ]:
        rule = Condition(expression)
        assert rule.evaluate(data, params=params).tolist() == expected
        assert run_export(rule, frame, params=params).tolist() == expected


@pytest.mark.parametrize("expression", [
    "ln() > 0", "exp(1, 2) > 0", "log(x, 10) > 0", "ln(exp()) > 1",
    "sinn(x) > 0", "cos(x, 1) > 0", "np.log(x) > 0", "exp(x)",
])
def test_unsupported_math_syntax(expression: str) -> None:
    """只接受三个指定的单参数函数，整条筛选规则须得出真假。"""
    with pytest.raises(ConditionSyntaxError):
        Condition(expression)


@pytest.mark.parametrize("expression", ["ln(城市) > 0", 'log("100") > 0'])
def test_math_rejects_nonnumeric_arguments(expression: str, frame: pd.DataFrame) -> None:
    """文本不会被数值函数隐式转换。"""
    rule = Condition(expression)
    with pytest.raises(ConditionTypeError, match="numeric"):
        rule.evaluate(Dataset.from_pandas(frame.reset_index(drop=True)))
    with pytest.raises(TypeError, match="numeric"):
        run_export(rule, frame)


def test_exported_composed_rule_reads_current_values_and_works_on_empty_frames(frame: pd.DataFrame) -> None:
    """组合 Condition 后可导出一次，对修改过的数据以及空表复用。"""
    rule = ~(Condition("y > 50") | Condition('城市 not in ["北京", "深圳"]')) | Condition("missing(y)")
    namespace = {"df": frame}
    exec(compile(rule.to_pandas_code(), "<exported pandas condition>", "exec"), namespace)
    function = namespace["condition_mask"]
    for current in (frame, frame.assign(y=0), frame.iloc[:0]):
        expected = rule.evaluate(Dataset.from_pandas(current.reset_index(drop=True)))
        pd.testing.assert_series_equal(function(current), expected.set_axis(current.index))


def test_exported_code_keeps_column_names_and_literals_separate() -> None:
    """引号、反斜杠、反引号及换行符作为数据传递，避免被转成运算符或源码。"""
    name = "收入'`(元)"
    text = "a'\\b\n=missing"
    frame = pd.DataFrame({name: [text, "other"]})
    rule = Condition("`收入'``(元)` == " + repr(text))
    assert run_export(rule, frame).tolist() == [True, False]


def test_exported_code_rejects_absent_ambiguous_or_incompatible_columns(frame: pd.DataFrame) -> None:
    """生成的代码对不存在的列、歧义列和类型冲突都明确报错。"""
    with pytest.raises(KeyError):
        run_export(Condition("unknown > 0"), frame)
    with pytest.raises(ValueError, match="one column"):
        run_export(Condition("x == missing"), pd.DataFrame([[1, 2]], columns=["x", "x"]))
    with pytest.raises(KeyError):
        run_export(Condition("`2024-01-01` == 1"), pd.DataFrame([[1]], columns=pd.date_range("2024", periods=1)))
    for rule in ('y in ["60"]', "城市 + 1 > 0", "城市 is 2", "-城市 < 3"):
        with pytest.raises(TypeError):
            run_export(Condition(rule), frame)


def test_partial_multiindex_name_never_selects_a_column() -> None:
    """即使 pandas 恰好能返回一列，Tabra 的文字列名也不能部分命中多层列名。"""
    frame = pd.DataFrame([[1], [0]], columns=pd.MultiIndex.from_tuples([("x", "")]))
    rule = Condition("x == 1")
    with pytest.raises(ValueError, match="complete column"):
        run_export(rule, frame)
    with pytest.raises(ConditionColumnError):
        rule.evaluate(Dataset.from_pandas(frame))


@pytest.mark.parametrize(("value", "expression"), [(3, "x > 1"), ("北京", 'x in ["北京", "上海"]')])
def test_missing_sentinels_do_not_change_object_comparison_type(value: object, expression: str) -> None:
    """未知类型的 object 列应从有效观测推断，NaT、NA 与 None 都属于缺失。"""
    frame = pd.DataFrame({"x": pd.Series([value, pd.NaT, pd.NA, None], dtype=object)})
    rule = Condition(expression)
    expected = pd.Series([True, False, False, False])
    pd.testing.assert_series_equal(rule.evaluate(Dataset.from_pandas(frame)), expected)
    pd.testing.assert_series_equal(run_export(rule, frame), expected)


def test_all_three_value_logical_combinations_against_independent_oracle() -> None:
    """假、未知、真按 0、1、2 排序，与/或/非分别对应 min、max 和 2-x。"""
    row_states = list(product(range(3), repeat=3))
    truth_values = [False, pd.NA, True]
    frame = pd.DataFrame([[truth_values[state] for state in row] for row in row_states],
                         columns=["a", "b", "c"], dtype="boolean")
    data = Dataset.from_pandas(frame)
    operators = {"&": min, "|": max}
    for negations in product([False, True], repeat=3):
        operands = [("~" if negate else "") + f"({name} == True)"
                    for name, negate in zip(frame.columns, negations, strict=True)]
        a, b, c = operands
        for first, second, group_left in product(operators, operators, [True, False]):
            rule = Condition(f"({a} {first} {b}) {second} {c}" if group_left
                             else f"{a} {first} ({b} {second} {c})")
            expected = []
            for row in row_states:
                x, y, z = [2 - v if negate else v for v, negate in zip(row, negations, strict=True)]
                value = (operators[second](operators[first](x, y), z) if group_left
                         else operators[first](x, operators[second](y, z)))
                expected.append(value == 2)
            assert rule.evaluate(data).tolist() == expected
            assert run_export(rule, frame).tolist() == expected
