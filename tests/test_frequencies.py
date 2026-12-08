#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_frequencies.py

from itertools import product

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, ConditionParameterError, load_data


def test_one_way_uses_raw_codes_and_a_single_missing_category() -> None:
    """原码频数按真实观测统计，部分值标签、缺失和同名源列都不改变输出字段。"""
    values = pd.Series([2, 1, pd.NA, 2, np.nan, 1, None, 2, pd.NaT], dtype=object)
    data = load_data(pd.DataFrame({"frequency": values})).data
    data.set_variable_label("frequency", {1: "甲"})
    counts = data.tabulate("frequency")
    assert counts.to_dict("list") == {"value": [1, 2], "frequency": [2, 3]}
    table = data.tabulate("frequency", sort=True, missing=True)
    assert table["value"].iloc[0] is pd.NA
    assert table["value"].iloc[1:].tolist() == [2, 1]
    assert table["frequency"].tolist() == [4, 3, 2]
    assert data.get_variable_label("frequency") == {1: "甲"}


@pytest.mark.parametrize("sort,missing,filtered", product([False, True], repeat=3))
def test_crosstab_counts_and_axis_order(sort: bool, missing: bool, filtered: bool) -> None:
    """每个参数分别和交叉启用，用手算字典独立核对频数、边际排序与零频数组合。"""
    pairs = [("b", "z"), ("b", "z"), ("b", "x"), ("a", "z"), ("a", "x"),
             ("c", "z"), (None, "z"), ("c", None)]
    frame = pd.DataFrame(pairs, columns=["row", "col"]).assign(position=range(8))
    data = load_data(frame).data
    condition = Condition("position >= @first") if filtered else None
    table = data.tabulate("row", "col", sort=sort, missing=missing, condition=condition,
                          params={"first": 2} if filtered else None)
    selected = [p for p in pairs[2 if filtered else 0:] if missing or None not in p]
    row_values = sorted({p[0] for p in selected}, key=lambda v: (v is None, v))
    col_values = sorted({p[1] for p in selected}, key=lambda v: (v is None, v))
    if sort:
        row_values.sort(key=lambda v: sum(r == v for r, _ in selected), reverse=True)
        col_values.sort(key=lambda v: sum(c == v for _, c in selected), reverse=True)
    assert [None if pd.isna(v) else v for v in table.index] == row_values
    assert [None if pd.isna(v) else v for v in table.columns] == col_values
    assert (table.index.name, table.columns.name) == ("row", "col")
    assert table.to_numpy().tolist() == [[selected.count((r, c)) for c in col_values] for r in row_values]


def test_all_missing_no_rows_and_unobserved_categories() -> None:
    """无共同入样时双向表保留轴名，全空样本的单向表保留整数频数字段。"""
    frame = pd.DataFrame({"a": pd.Categorical(["b", None, None], categories=["a", "b", "never"]),
                          "b": [None, 1, 2]})
    data = load_data(frame).data
    assert data.tabulate("a").to_dict("list") == {"value": ["b"], "frequency": [1]}
    empty = data.tabulate("a", "b")
    assert empty.shape == (0, 0) and (empty.index.name, empty.columns.name) == ("a", "b")
    missing = data.tabulate("b", condition=Condition("a != missing"), missing=True)
    assert missing["value"].iloc[0] is pd.NA and missing["frequency"].tolist() == [1]
    none_selected = data.tabulate("a", condition=Condition("b > 20"), missing=True)
    assert none_selected.shape == (0, 2)
    assert pd.api.types.is_integer_dtype(none_selected["frequency"])


def test_self_crosstab_and_non_string_names() -> None:
    """同一变量可放到两个轴，完整元组列名与值标签不混淆。"""
    label = ("survey", "group")
    data = load_data(pd.DataFrame({label: [2, 1, 1, 2, 1]})).data
    data.set_variable_label(label, {1: "甲", 2: "乙"})
    result = data.tabulate(label, by=label)
    assert result.index.name == result.columns.name == label
    assert result.index.tolist() == result.columns.tolist() == [1, 2]
    assert result.to_numpy().tolist() == [[3, 0], [0, 2]]


def test_heterogeneous_and_large_keys() -> None:
    """不同种类的原码无法排序时保留观察顺序，混合整数和浮点数保留准确值及大小关系。"""
    n = 2**63
    frame = pd.DataFrame({"codes": pd.Series([np.uint64(n + 1), float(n), np.uint64(n + 1)], dtype=object),
                          "mixed": pd.Series([3, "a", 2], dtype=object)})
    data = load_data(frame).data
    result = data.tabulate("codes", "mixed")
    assert [int(v) for v in result.index] == [n, n + 1]
    assert result.columns.tolist() == [3, "a", 2]
    assert result.to_numpy().tolist() == [[0, 1, 0], [1, 0, 1]]


def test_invalid_calls_fail_without_changes() -> None:
    """未知列、重名列、非法开关、外部参数缺失和不可哈希取值均给出明确错误。"""
    data = load_data(pd.DataFrame([[1, 2, ["x"]]], columns=["u", "u", "v"])).data
    original = data.to_pandas()
    with pytest.raises(KeyError):
        data.tabulate("unknown")
    with pytest.raises(ValueError, match="exactly one"):
        data.tabulate("v", "u")
    with pytest.raises(TypeError, match="hashable"):
        data.tabulate("v")
    with pytest.raises(TypeError, match="bool"):
        data.tabulate("v", sort="true")
    with pytest.raises(TypeError, match="bool"):
        data.tabulate("v", missing=1)
    with pytest.raises(TypeError, match="Condition"):
        data.tabulate("v", condition="v")
    with pytest.raises(ConditionParameterError):
        load_data(pd.DataFrame({"x": [1]})).data.tabulate("x", condition=Condition("x > @cut"))
    pd.testing.assert_frame_equal(data.to_pandas(), original)
