#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_condition.py

import warnings

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, ConditionColumnError, ConditionError, ConditionSyntaxError, ConditionTypeError, load_data
from tabra.data import Dataset, Variable


@pytest.fixture
def survey() -> Dataset:
    """分数和收入在不同行缺失，同时使用中文列名和值标签。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "收入": pd.array([40, 60, pd.NA, 50], dtype="Int64"),
        "分数": [40.0, np.nan, 80.0, 55.0],
        "城市": ["北京", "深圳", "上海", None],
        "人均收入(元)": [40, 60, 10, 50],
        "备注": ["A=B", "missing", "is not", None],
    }))
    data.add_variable(Variable("培训", pd.Series([0, 1, 1, 0]), value_label_mask={0: "对照", 1: "处理"}))
    return data


def test_condition_import_paths_share_rules_and_errors(survey: Dataset) -> None:
    """新旧入口提供同一个类和异常，分别构造的条件也可以组合筛选。"""
    import tabra
    from tabra import core, data
    from tabra.core import condition
    from tabra.data import condition as legacy

    for name in condition.__all__:
        for module in (tabra, core, data, legacy):
            assert getattr(module, name) is getattr(condition, name)
    assert set(condition.__all__) <= set(dir(data))
    rule = core.Condition("收入 > @cutoff") & legacy.Condition("培训 == 1")
    assert rule.evaluate(survey, params={"cutoff": 50}).tolist() == [False, True, False, False]


@pytest.mark.parametrize("rule", ["收入 == missing", "收入 is missing", "missing(收入)", "missing == 收入"])
def test_explicit_missing_selects_only_missing_rows(survey: Dataset, rule: str) -> None:
    """各种显式缺失判断应得到同一列非空布尔值。"""
    result = Condition(rule).evaluate(survey)
    pd.testing.assert_series_equal(result, pd.Series([False, False, True, False]))


@pytest.mark.parametrize("op", ["!=", "is not", "not is"])
def test_negative_aliases_for_values_and_missing(survey: Dataset, op: str) -> None:
    """显式判断非缺失和普通的不等比较应当分别处理缺失行。"""
    assert Condition(f"收入 {op} missing").evaluate(survey).tolist() == [True, True, False, True]
    assert Condition(f"收入 {op} 60").evaluate(survey).tolist() == [True, False, False, True]
    assert Condition(f"收入 {op} 分数").evaluate(survey).tolist() == [False, False, False, True]


@pytest.mark.parametrize(("rule", "expected"), [
    ("  收入>50 ", [False, True, False, False]),
    ("收入 is 分数", [True, False, False, False]),
    ("40 <= 收入 < 60", [True, False, False, True]),
    ("收入 >= -1 & 培训 == 1", [False, True, False, False]),
    ('城市 in ["北京", "上海", "北京"]', [True, False, True, False]),
    ('城市 not in ["北京", "上海"]', [False, True, False, False]),
    ("收入 in []", [False, False, False, False]),
    ("收入 not in []", [True, True, False, True]),
    ("收入 in [-1, 40.0, 60]", [True, True, False, False]),
    ('备注 is "missing"', [False, True, False, False]),
    ('备注 == "A=B"', [True, False, False, False]),
    ('备注 == "is not"', [False, False, True, False]),
    ("`人均收入(元)` > 50", [False, True, False, False]),
    ("not 收入 > 50", [True, False, False, True]),
    ("missing(收入) or 收入 > 50 and 培训 == 1", [False, True, True, False]),
    ("(收入 - 分数) * 2 <= -10", [False, False, False, True]),
    ("missing(收入 / 培训)", [True, False, True, True]),
])
def test_parse_and_evaluate_common_conditions(survey: Dataset, rule: str, expected: list[bool]) -> None:
    """覆盖范围、成员判断、优先级、数值运算、字面字符串与特殊列名。"""
    assert Condition(rule).evaluate(survey).tolist() == expected


@pytest.mark.parametrize("expression", ["if 收入 > 50", " \n if(收入 > 50)"])
def test_leading_if_warns_once_at_construction(survey: Dataset, expression: str) -> None:
    """兼容带 if 的旧写法，提示定位到调用行，求值和转写沿用同一条规则。"""
    plain = Condition("收入 > 50")
    with pytest.warns(FutureWarning, match="condition of a condition.*leading 'if'.*future version") as notices:
        rule = Condition(expression)
        assert len(notices) == 1
        assert notices[0].filename == __file__
        pd.testing.assert_series_equal(rule.evaluate(survey), plain.evaluate(survey))
        assert rule.to_pandas_code() == plain.to_pandas_code()
    assert len(notices) == 1


def test_if_names_and_strings_are_not_prefixes() -> None:
    """列名、外部参数名及文本中的 if 都是数据，只有首个独立关键字才触发提示。"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for expression in ("if_score > 50", "`if` == 1", "@if == 1", '"if" == 备注', '备注 == "if"'):
            Condition(expression)


@pytest.mark.parametrize("expression", ["if", "if 收入 = 50"])
def test_leading_if_still_validates_expression(expression: str) -> None:
    """去掉前缀后仍按普通规则检查空条件和赋值。"""
    with pytest.warns(FutureWarning, match="leading 'if'"), pytest.raises(ConditionSyntaxError):
        Condition(expression)


def test_composition_preserves_unknown_until_the_final_filter(survey: Dataset) -> None:
    """取反前保留未知，而显式选缺失的条件可以通过或运算选中该行。"""
    high = Condition("收入 > 50")
    trained = Condition("培训 == 1")
    assert (~high).evaluate(survey).tolist() == [True, False, False, True]
    left = ((high & trained) | Condition("收入 == missing")).evaluate(survey)
    right = Condition("(收入 > 50 & 培训 == 1) | missing(收入)").evaluate(survey)
    pd.testing.assert_series_equal(left, right)
    assert left.tolist() == [False, True, True, False]
    with pytest.raises(ConditionTypeError, match="row-wise"):
        bool(high)


def test_reuse_after_edits_and_apply_mask_by_row_position(survey: Dataset) -> None:
    """同一条件使用当前列值，并可直接把求值结果用于已有的 iloc 条件赋值。"""
    rule = Condition("收入 > 50")
    survey.iloc[0, 0] = 100
    survey.iloc[rule.evaluate(survey), 1] = pd.NA
    assert survey.get_variable("分数").values.isna().tolist() == [True, True, False, False]
    survey.iloc[1, 0] = 20
    assert rule.evaluate(survey).tolist() == [True, False, False, False]
    other = load_data(pd.DataFrame({"收入": pd.Series([], dtype="Int64")})).data
    pd.testing.assert_series_equal(rule.evaluate(other), pd.Series([], dtype=bool))


def test_comparisons_keep_wide_integer_precision_and_nullable_semantics() -> None:
    """大整数编号和最接近的浮点数不能误判相等，浮点和文本缺失都保持未知。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "id": pd.array([2**63+1, 2**63, None], dtype="UInt64"),
        "object_id": pd.Series([np.uint64(2**63+1), np.uint64(2**63), None], dtype=object),
        "amt": [1.0, np.nan, 3.0], "txt": ["x", None, "y"],
    }))
    assert Condition("id is 9223372036854775808.0").evaluate(data).tolist() == [False, True, False]
    assert Condition("id in [9223372036854775808.0]").evaluate(data).tolist() == [False, True, False]
    assert Condition("object_id == 9223372036854775808.0").evaluate(data).tolist() == [False, True, False]
    assert Condition('amt != 2 and txt != "z"').evaluate(data).tolist() == [True, False, True]


@pytest.mark.parametrize("rule", [
    "", "收入 >", "True", "收入 in 3", "收入 in [培训]", "missing()", "missing(收入, 培训)",
    "收入 > missing", "income is not", "foo(收入)", "收入.round() > 50", "城市[0] == '北'",
    "收入 > @", "日期 >= date()",
])
def test_invalid_expression_fails_at_construction(rule: str) -> None:
    """语法错误在绑定数据前报告，普通比较不能把 missing 当作数字。"""
    with pytest.raises(ConditionSyntaxError):
        Condition(rule)


def test_assignment_is_rejected_without_modifying_text_or_quoted_names() -> None:
    """引号和反引号里的等号是名字或文本的一部分。"""
    with pytest.raises(ConditionSyntaxError, match="assignment.*=="):
        Condition("收入 = 50")
    data = Dataset.from_pandas(pd.DataFrame({"A=B": ["A=B"], "missing": [None], "a`b": [1]}))
    assert Condition('`A=B` == "A=B" and `missing` is missing and `a``b` is 1').evaluate(data).tolist() == [True]


def test_column_and_type_errors_are_reported_on_evaluation(survey: Dataset) -> None:
    """区分未知列、重名列、比较类型不符和输入类型不符。"""
    with pytest.raises(ConditionTypeError, match="string"):
        Condition(50)
    with pytest.raises(ConditionColumnError, match="cutoff"):
        Condition("收入 > cutoff").evaluate(survey)
    ambiguous = load_data(pd.DataFrame([[1, 2]], columns=["x", "x"])).data
    with pytest.raises(ConditionColumnError, match="x"):
        Condition("x == 1").evaluate(ambiguous)
    for rule in ('城市 > 50', '培训 in ["1", "2"]', '城市 + 1 > 0'):
        with pytest.raises(ConditionTypeError) as error:
            Condition(rule).evaluate(survey)
        assert isinstance(error.value, ConditionError)


@pytest.mark.parametrize("rule", ['城市 in ["A" "B"]', '城市 not in ["A"\n"B"]', '城市 == "A" "B"'])
def test_adjacent_string_literals_do_not_silently_change_the_sample(rule: str) -> None:
    """漏掉分隔符时应提示语法错误，不能把两个城市默默拼成另一个城市。"""
    with pytest.raises(ConditionSyntaxError, match="comma or operator"):
        Condition(rule)


@pytest.mark.parametrize("rule", ['id in [1, "1"]', "flag not in [True, 1]"])
def test_mixed_list_types_fail_without_binding_data(rule: str) -> None:
    """混合文字、布尔或数值的列表对有值列与全空列均无效。"""
    with pytest.raises(ConditionTypeError, match="single type"):
        Condition(rule)


def test_repr_shows_both_conditions_and_grouping() -> None:
    """在交互环境中查看筛选对象时可读到原始规则及其括号。"""
    with pytest.warns(FutureWarning, match="leading 'if'"):
        combined = Condition("if y>50") & ~Condition('城市 in ["北京"]')
    assert repr(combined) == '''(Condition('if y>50') & ~Condition('城市 in ["北京"]'))'''
