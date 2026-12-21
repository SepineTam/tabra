#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_data_review_edges.py

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, load_data
from tabra.data import Dataset


def test_sparse_integer_sort_and_grouped_reductions_remain_exact() -> None:
    """排序和按组切片跨越 NaN 填充值时也要区分相邻 UInt64 整数。"""
    n = 2**63 + 17
    values = pd.arrays.SparseArray(np.array([n + 2, pd.NA, n, n + 1], dtype=object),
                                   dtype=pd.SparseDtype("uint64", np.nan))
    data = load_data(pd.DataFrame({"row": range(4), "g": ["A", "A", "A", "B"], "v": values})).data
    selected = data.iloc[[0, 1, 3], 2]
    assert selected.index.tolist() == [0, 1, 3] and selected.dtype == values.dtype
    assert [int(value) for value in selected.dropna()] == [n + 2, n + 1]
    assert data.sort("v", inplace=False).get_variable("row").values.tolist() == [2, 3, 0, 1]
    assert data.sort("v", ascending=False, inplace=False).get_variable("row").values.tolist() == [0, 3, 2, 1]
    result = data.collapse("mean", "v", by="g", inplace=False)
    assert [int(value) for value in result.get_variable("v").values] == [n + 1, n + 1]
    totals = data.collapse("sum", "v", by="g", inplace=False)
    assert [int(value) for value in totals.get_variable("v").values] == [2 * n + 2, n + 1]


def test_reshape_wide_distinguishes_boolean_periods_from_integer_periods() -> None:
    """False 和 0 是两个不同的期别；用相同的原始键规则校验、去重和取值。"""
    data = load_data(pd.DataFrame({"id": ["A", "A", "B", "B"],
                                   "wave": pd.Series([False, 0, 0, False], dtype=object),
                                   "w": [17, 92, 33, 71]})).data
    wide = data.reshape_wide("w", i="id", j="wave", inplace=False)
    assert wide.get_variable("wFalse").values.tolist() == [17, 71]
    assert wide.get_variable("w0").values.tolist() == [92, 33]


def test_reshape_long_chooses_lossless_storage_across_waves() -> None:
    """第一期储存为 float，第二期储存为 UInt64 时，宽变长不能把编号变成相邻浮点数。"""
    n = 2**63
    frame = pd.DataFrame({"id": ["A", "B"], "v1": [1.25, 2.25], "v2": pd.array([n + 1, n + 2], dtype="UInt64")})
    data = load_data(frame).data
    long = data.reshape_long("v", i="id", j="wave", inplace=False)
    values = long.get_variable("v").values.tolist()
    assert values[::2] == [1.25, 2.25]
    assert all(isinstance(value, int) for value in values[1::2])
    assert values[1::2] == [n + 1, n + 2]


def test_quantiles_of_numpy_scalars_in_object_columns() -> None:
    """装箱的 float32 可插值，uint64 降序也不会让分位差发生无符号回绕。"""
    n = 2**63 + 7
    data = load_data(pd.DataFrame({
        "f": pd.Series([np.float32(4), np.float32(1)], dtype=object),
        "n": pd.Series([np.uint64(n + 1), np.uint64(n)], dtype=object),
    })).data
    out = data.winsor2(["f", "n"], cuts=(25, 75), inplace=False)
    assert out.get_variable("f_w").values.tolist() == [3.25, 1.75]
    assert out.get_variable("n_w").values.tolist() == [Decimal(n) + Decimal(".75"), Decimal(n) + Decimal(".25")]


def test_numpy_timestamp_match_keys_never_equal_integer_nanoseconds() -> None:
    """对象列中的 datetime64[ns] 应按时间匹配，不能等同于整数纳秒编码。"""
    raw = pd.Series([np.datetime64(1, "ns"), np.datetime64(3, "ns")], dtype=object)
    left = load_data(pd.DataFrame({"key": raw, "var": [7, 8]}))
    numeric = load_data(pd.DataFrame({"key": [1, 3], "fee": [2, 5]}))
    timestamps = load_data(pd.DataFrame({"key": pd.to_datetime([3, 1], unit="ns"), "fee": [5, 2]}))
    left.set_index("key")
    numeric.set_index("key")
    timestamps.set_index("key")
    with pytest.raises(ValueError):
        left + numeric
    left += timestamps
    assert left.data.get_variable("fee").values.tolist() == [2, 5]


@pytest.mark.parametrize("kind", ["sparse", "category"])
@pytest.mark.parametrize("wide_first", [False, True])
def test_append_sparse_or_category_to_float_keeps_integer_codes(kind: str, wide_first: bool) -> None:
    """纵向追加即使必须改变列的存储类型，也应保留大整数和非整数小数两边的原值。"""
    n = 2**63 + 11
    if kind == "sparse":
        values = pd.arrays.SparseArray(np.array([n, pd.NA, n + 1], dtype=object),
                                       dtype=pd.SparseDtype("uint64", np.nan))
    else:
        values = pd.Categorical([n, None, n + 1])
    wide, floating = load_data(pd.DataFrame({"v": values})), load_data(pd.DataFrame({"v": [0.5]}))
    left, right = (wide, floating) if wide_first else (floating, wide)
    out = left.data.append(right, inplace=False).get_variable("v").values
    actual = out.dropna().tolist()
    assert actual == ([n, n + 1, 0.5] if wide_first else [0.5, n, n + 1])
    assert all(isinstance(v, int) for v in actual if v != 0.5)


def test_xttrans_wide_sparse_state_codes_and_gaps() -> None:
    """缺失状态切断相邻观测之间的转移，保留其它三个转移的精确编码。"""
    n = 2**63 + 17
    raw = np.array([n, n + 1, pd.NA, n + 2, n + 3, n], dtype=object)
    state = pd.arrays.SparseArray(raw, dtype=pd.SparseDtype("uint64", np.nan))
    data = load_data(pd.DataFrame({"firm": [1] * len(raw), "t": range(len(raw)), "state": state})).data
    transitions = data.xttrans("state", id="firm", time="t")
    assert transitions.shape == (3, 3)
    assert transitions.at[n, n + 1] == transitions.at[n + 2, n + 3] == transitions.at[n + 3, n] == 1
    assert transitions.to_numpy().sum() == 3


def test_grouping_and_recode_of_categorical_wide_integer() -> None:
    """分类列原码含缺失与相邻大整数时，分组、重编码和原始行位置仍须相符。"""
    n = 2**63 + 11
    data = load_data(pd.DataFrame({"code": pd.Categorical([n, None, n + 1, n]), "x": [4, 2, 5, 8]})).data
    grouped = data.collapse("sum", "x", by="code", inplace=False)
    assert grouped.get_variable("x").values.tolist() == [12, 2, 5]
    assert grouped.get_variable("code").values.tolist()[::2] == [n, n + 1]
    recoded = data.recode("code", {n + 1: "特殊"}, gen="description", inplace=False)
    values = recoded.get_variable("description").values.tolist()
    assert values[0] == values[3] == n and values[2] == "特殊" and pd.isna(values[1])


def test_multiindex_missing_level_does_not_round_other_column_names() -> None:
    """含空层的 MultiIndex 以 levels 和 codes 逐列定位，保留真列名、标签及匹配键。"""
    n = 2**63 + 1
    axis = pd.MultiIndex(levels=[["x"], pd.Index([n, n + 1], dtype="uint64")],
                         codes=[[0, 0, 0], [0, -1, 1]])
    frame = pd.DataFrame([[11, 12, 13], [21, 22, 23]], columns=axis)
    data = Dataset.from_pandas(frame, variable_labels={("x", n): "甲", ("x", n + 1): "乙"})
    assert [name[1] for name in data.list_var()[::2]] == [n, n + 1]
    assert all(isinstance(name[1], int) for name in data.list_var()[::2])
    assert data.label[("x", n)] == "甲" and data.label[("x", n + 1)] == "乙"
    data.set_index(("x", n + 1))
    assert data.index_variables == [("x", n + 1)]
    appended = data.append(data, inplace=False)
    assert appended.get_variable(("x", n)).values.tolist() == [11, 21, 11, 21]
    assert appended.get_variable(("x", n + 1)).values.tolist() == [13, 23, 13, 23]


def test_recode_closed_ranges_missing_and_tuple_literals() -> None:
    """标量列的区间使用原码且先到先得，真正的元组类别仍按完整键重编码。"""
    source = pd.DataFrame({"v": pd.array([0, 7, 9, 12, None], dtype="Int64")})
    data = load_data(source).data
    recoded = data.recode("v", {7: 70, (0, 9): 10, (9, 15): 20, np.nan: 99}, inplace=False)
    assert recoded.get_variable("v").values.tolist() == [10, 70, 10, 20, 99]
    with pytest.raises(ValueError, match="lower"):
        data.recode("v", {(0, 9): 10, (3, 1): 20})
    pd.testing.assert_frame_equal(data.to_pandas(), source)
    tuples = load_data(pd.DataFrame({"group": pd.Series([("A", 1), ("B", 2)], dtype=object)})).data
    tuples.recode("group", {("A", 1): "first"})
    assert tuples.get_variable("group").values.tolist() == ["first", ("B", 2)]


def test_textual_periods_reversible_with_underscore_and_name_collision_is_atomic() -> None:
    """显式下划线后缀可保留文字期别；不同类型期别同名时不可覆盖源数据。"""
    frame = pd.DataFrame({"firm": ["A", "A"], "wave": ["pre", "post"], "w": [10, 20]})
    data = load_data(frame).data
    data.recode("wave", {"pre": "_pre", "post": "_post"})
    wide = data.reshape_wide("w", i="firm", j="wave", inplace=False)
    assert wide.list_var() == ["firm", "w_post", "w_pre"]
    again = wide.reshape_long("w", i="firm", j="wave", inplace=False)
    again.recode("wave", {"_pre": "pre", "_post": "post"})
    pd.testing.assert_frame_equal(again.to_pandas().sort_values("wave").reset_index(drop=True),
                                  frame.sort_values("wave").reset_index(drop=True), check_dtype=False)
    frame["wave"] = pd.Series([1, "1"], dtype=object)
    collision = load_data(frame).data
    with pytest.raises(ValueError, match="ambiguous"):
        collision.reshape_wide("w", i="firm", j="wave")
    pd.testing.assert_frame_equal(collision.to_pandas(), frame)


@pytest.mark.parametrize("group", [None, "firm"])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("stat", ["count", "sum", "mean"])
def test_collapse_empty_sample_with_and_without_grouping(group: str | None, inplace: bool, stat: str) -> None:
    """空样本无分组仍有一行汇总，显式分组则没有观测组。"""
    frame = pd.DataFrame({"firm": ["A", "B"], "x": [1., 2.]})
    data = load_data(frame).data
    result = data.collapse(stat, "x", by=group, condition=Condition("x < 0"), inplace=inplace)
    if inplace:
        assert result is None
        result = data
    else:
        pd.testing.assert_frame_equal(data.to_pandas(), frame)
    if group is not None:
        assert result.frames == (0, 2) and result.index_variables == ["firm"]
    else:
        assert result.frames == (1, 1)
        value = result.iloc[0, 0]
        assert pd.isna(value) if stat == "mean" else value == 0
