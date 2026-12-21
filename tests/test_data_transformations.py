#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_data_transformations.py

"""数据整理的精度、标签、观测键及原地提交边界。"""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, load_data


def test_large_keys_and_outer_missing_do_not_round() -> None:
    """相邻 UInt64 编号逐条对齐，outer 缺失处也不会把项目金额降成浮点。"""
    first = 2**63 + 17
    left = load_data(pd.DataFrame({"id": pd.array([first, first + 1], dtype="UInt64"), "var": [1, 2]}))
    right = load_data(pd.DataFrame({"id": pd.array([first + 1, first, first + 2], dtype="UInt64"),
                                    "price": pd.array([first + 3, first + 4, first + 5], dtype="UInt64")}))
    joined = left.data.merge(right, on="id", how="outer", inplace=False)
    assert joined.get_variable("id").values.tolist() == [first, first + 1, first + 2]
    assert joined.get_variable("price").values.tolist() == [first + 4, first + 3, first + 5]
    assert pd.isna(joined.get_variable("var").values.iloc[-1])
    left.set_index("id")
    right.set_index("id")
    with pytest.raises(ValueError):
        left += right
    assert left.data.n_vars == 2


def test_append_mixed_numeric_storage_preserves_integers() -> None:
    """同名列以宽整数与非整数小数追加时保留两个取值。"""
    big = 2**63 + 1
    left = load_data(pd.DataFrame({"id": pd.array([big], dtype="UInt64")}))
    right = load_data(pd.DataFrame({"id": [0.5]}))
    out = left.data.append(right, inplace=False)
    assert out.get_variable("id").values.iloc[0] == big
    assert isinstance(out.get_variable("id").values.iloc[0], int)
    assert out.get_variable("id").values.iloc[1] == 0.5


def test_sparse_projection_and_empty_column_dataset() -> None:
    """稀疏整数含缺失时，筛选仍区分相邻的大整数；空列保留观测数。"""
    start = 2**63 + 17
    sparse = pd.arrays.SparseArray(np.array([start + 8, pd.NA, start, start + 1], dtype=object),
                                   dtype=pd.SparseDtype("uint64", np.nan))
    tab = load_data(pd.DataFrame({"id": sparse, "year": [0, 1, 2, 3]}))
    result = tab.data.keep("id", condition=Condition("year > 0"), inplace=False)
    values = result.get_variable("id").values.to_numpy(dtype=object)
    assert pd.isna(values[0]) and values[1:].tolist() == [start, start + 1]
    assert tab.data.keep([], condition=Condition("year > 0"), inplace=False).frames == (3, 0)


def test_large_winsor_and_detailed_statistics() -> None:
    """线性插值在 uint64 可精确表示的原码之间产生半元时使用 Decimal。"""
    n = 2**63 + 15
    tab = load_data(pd.DataFrame({"id": pd.array([n, n + 1, n + 2], dtype="UInt64")}))
    tab.data.winsor2("id", cuts=(25, 75))
    values = tab.data.get_variable("id_w").values
    assert values.tolist() == [Decimal(n) + Decimal("0.5"), n + 1, Decimal(n) + Decimal("1.5")]
    out = tab.data.sum("id", detail=True)
    assert out.loc[0, "p50"] == n + 1
    assert out.loc[0, "p25"] == Decimal(n) + Decimal("0.5")


def test_grouped_egen_reads_full_snapshot_and_writes_selected_rows() -> None:
    """按包含缺失键的完整原组求均值，条件命中行覆盖原列。"""
    tab = load_data(pd.DataFrame({"g": ["A", "A", None, None], "x": [1, 3, 7, 9]}))
    tab.data.set_label("x", "收入")
    tab.data.egen("x", "mean(x)", Condition("x in [3, 9]"), by="g", replace=True)
    assert tab.data.get_variable("x").values.tolist() == [1, 2, 7, 8]
    assert tab.data.get_label("x") == "收入"
    original = tab.data.to_pandas()
    with pytest.raises(KeyError):
        tab.data.egen("x", "mean(x)", by="absent", replace=True)
    pd.testing.assert_frame_equal(original, tab.data.to_pandas())


def test_panel_query_rename_delete_and_transitions() -> None:
    """面板声明跟随变量改名，删去时间列后清除；显式列也可直接统计。"""
    tab = load_data(pd.DataFrame({"id": ["A", "B", "A", "B"], "t": [1, 1, 2, 2], "s": [0, 0, 1, 0]}))
    assert tab.xtset() == (None, None)
    assert tab.xtset("id", "t") == ("id", "t")
    tab.data.rename("id", "company")
    assert tab.xtset() == ("company", "t")
    transitions = tab.data.xttrans("s")
    assert transitions.at[0, 1] == 1 and transitions.at[0, 0] == 1
    tab.data.drop("t")
    assert tab.xtset() == (None, None)
    with pytest.raises(ValueError):
        tab.data.xttrans("s")


def test_duplicate_names_remain_positional_and_ambiguous_operations_fail() -> None:
    """按行筛选、按其它唯一列排序需保留两个同名列及各自的物理值。"""
    frame = pd.DataFrame([[2, 9, 1], [1, 8, 2], [3, 7, 3]], columns=["id", "x", "x"])
    tab = load_data(frame)
    selected = tab.data.keep(condition=Condition("id > 1"), inplace=False)
    pd.testing.assert_frame_equal(selected.to_pandas(), frame.iloc[[0, 2]].reset_index(drop=True))
    sorted_ = tab.data.sort("id", inplace=False)
    pd.testing.assert_frame_equal(sorted_.to_pandas(), frame.iloc[[1, 0, 2]].reset_index(drop=True))
    with pytest.raises(ValueError):
        tab.data.keep("x")
    with pytest.raises(ValueError):
        tab.data.merge(tab, on="id")
    pd.testing.assert_frame_equal(tab.data.to_pandas(), frame)
    ambiguous = load_data(frame.set_axis(["firm", "w1", "w1"], axis=1))
    with pytest.raises(ValueError, match="unique"):
        ambiguous.data.reshape_long("w", i="firm")


def test_multiindex_and_numeric_column_names_survive_transformations() -> None:
    """完整元组键连表和新变量命名保留层级；数字列名不会转成字符串。"""
    ids, amount, fee = ("keys", 7), ("survey", "amount"), ("survey", "fee")
    left = load_data(pd.DataFrame([[3, 10], [2, 20]], columns=pd.MultiIndex.from_tuples([ids, amount])))
    right = load_data(pd.DataFrame([[2, 1], [3, 8]], columns=pd.MultiIndex.from_tuples([ids, fee])))
    left.set_index(ids)
    right.set_index(ids)
    left += right
    assert left.data.get_variable(fee).values.tolist() == [8, 1]
    left.data.winsor2(amount)
    assert left.data.get_variable(("survey", "amount_w")).values.tolist() == [10.1, 19.9]
    kept = left.data.keep([fee, ids], inplace=False)
    assert kept.index_variables == [ids]
    assert isinstance(kept.to_pandas().columns, pd.MultiIndex)
    large = 2**63 + 1
    data = load_data(pd.DataFrame([[1, 2], [3, 4]], columns=pd.Index([large, 1.5], dtype=object))).data
    data.keep([1.5, large])
    assert data.to_pandas().columns.tolist() == [1.5, large]
    assert type(data.list_var()[1]) is int


def test_incompatible_column_and_key_types_do_not_silently_match() -> None:
    """列名 True 与列名 1 在各自数值轴上的匹配规则需延续到跨表操作。"""
    left, right = load_data(pd.DataFrame({1: [3]})), load_data(pd.DataFrame({True: [3]}))
    left.set_index(1)
    right.set_index(True)
    with pytest.raises(ValueError):
        left + right
    with pytest.raises(ValueError):
        left.data.append(right, join="exact")
    assert left.data.list_var() == [1]


def test_append_or_merge_can_invalidate_an_xtset_declaration() -> None:
    """行堆叠或一对多连接引入重复个体期时，结果清除面板声明，原表仍可估计。"""
    frame = pd.DataFrame({"firm": ["A", "B"], "t": [1, 1], "var": [2, 3]})
    tab = load_data(frame)
    tab.xtset("firm", "t")
    repeat = tab.data.append(tab, inplace=False)
    assert repeat._panel is None
    assert tab.xtset() == ("firm", "t")
    lookup = load_data(pd.DataFrame({"firm": ["A", "A", "B"], "rate": [2, 3, 4]}))
    tab.data.merge(lookup, on="firm", validate="1:m")
    assert tab.xtset() == (None, None)
    snapshot = tab.data.to_pandas()
    with pytest.raises(ValueError):
        tab.xtset("firm", "t")
    pd.testing.assert_frame_equal(tab.data.to_pandas(), snapshot)


def test_atomic_write_when_a_late_target_or_stub_conflicts() -> None:
    """处理多列时在最后一列发现冲突也不改前列或其标签。"""
    frame = pd.DataFrame({"firm": [1, 2], "x": [5., 1.], "y": [3., 9.], "y_w": [0, 0]})
    tab = load_data(frame)
    tab.set_index("firm")
    tab.data.set_label("x", "收入")
    with pytest.raises(ValueError):
        tab.data.winsor2(["x", "y"])
    pd.testing.assert_frame_equal(tab.data.to_pandas(), frame)
    assert tab.data.get_label("x") == "收入" and tab.index_variables == ["firm"]
    with pytest.raises(ValueError):
        tab.data.merge(load_data(pd.DataFrame({"firm": [pd.NA], "z": [1]})), on="firm")
    pd.testing.assert_frame_equal(tab.data.to_pandas(), frame)
