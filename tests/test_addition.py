#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_addition.py

import operator
from collections.abc import Callable

import pandas as pd
import pytest

from tabra import Tabra
from tabra.data import Dataset, Variable


@pytest.mark.parametrize("as_session", [False, True])
@pytest.mark.parametrize("add", [operator.add, operator.iadd], ids=["plus", "inplace"])
def test_adding_variable_returns_same_left_object(
    as_session: bool, add: Callable[[Dataset | Tabra, Variable], Dataset | Tabra]
) -> None:
    """两种运算都原地添加第一列，保存原始类型和标签，并与输入变量隔离。"""
    data = Dataset()
    left = Tabra(data) if as_session else data
    variable = Variable("group", pd.Series([1, None], dtype="Int8"),
                        label="培训分组", value_label_mask={1: "培训组"})

    assert add(left, variable) is left
    variable.values.iloc[0] = 0
    assert variable.value_label_mask is not None
    variable.value_label_mask.clear()
    added = data.get_variable("group")
    assert data.frames == (2, 1)
    assert added.values.dtype == pd.Int8Dtype()
    assert added.values.tolist() == [1, pd.NA]
    assert added.label == "培训分组"
    assert added.value_label_mask == {1: "培训组"}


def test_augmented_assignment_to_session_data_adds_column_once() -> None:
    """通过会话的 data 属性使用 += 仍作用于同一数据集，并完整结束赋值。"""
    data = Dataset.from_pandas(pd.DataFrame({"firm": ["A", "B"]}))
    tab = Tabra(data)
    tab.set_index("firm")
    tab.data += Variable("sales", pd.Series([20, 40]))
    assert tab.data is data
    assert [var.name for var in data.variables] == ["firm", "sales"]
    assert tab.index_variables == ["firm"]
    with pytest.raises(AttributeError):
        tab.data = Dataset()
    assert tab.data is data


def test_table_without_columns_still_enforces_existing_observation_count() -> None:
    """已有行号的零列表也按现有观测数检查新变量。"""
    data = Dataset.from_pandas(pd.DataFrame(index=pd.RangeIndex(3)))
    with pytest.raises(ValueError):
        data += Variable("sales", pd.Series([1, 2]))
    assert data.frames == (3, 0)
    data += Variable("sales", pd.Series([1, 2, 3]))
    assert data.frames == (3, 1)


@pytest.mark.parametrize("as_session", [False, True])
def test_invalid_variable_addition_keeps_existing_data(as_session: bool) -> None:
    """观测数不等、列名重复、显式匹配键顺序错误时整张表保持原样。"""
    data = Dataset.from_pandas(pd.DataFrame({"firm": ["A", "B"]}))
    data.set_index("firm")
    left = Tabra(data) if as_session else data
    before = data.to_pandas()
    for invalid in (
        Variable("sales", pd.Series([20])),
        Variable("firm", pd.Series(["A", "B"])),
        Variable("sales", pd.Series([20, 40], index=["B", "A"])),
    ):
        with pytest.raises(ValueError):
            left += invalid
        pd.testing.assert_frame_equal(data.to_pandas(), before)
        assert data.index_variables == ["firm"]

    left += Variable("sales", pd.Series([20, 40], index=["A", "B"]))
    assert data.get_variable("sales").values.tolist() == [20, 40]


@pytest.mark.parametrize("as_session", [False, True])
def test_table_operands_require_matching_keys_and_unrelated_types_are_rejected(as_session: bool) -> None:
    """整表相加要求双方声明匹配键，失败时不添加变量。"""
    data = Dataset.from_pandas(pd.DataFrame({"firm": ["A", "B"]}))
    left = Tabra(data) if as_session else data
    other = Dataset.from_pandas(pd.DataFrame({"sales": [1, 2]}))
    for add in (operator.add, operator.iadd):
        for right in (other, Tabra(other)):
            with pytest.raises(ValueError, match="matching keys"):
                add(left, right)
        with pytest.raises(TypeError):
            add(left, "not-a-variable")
    assert data.frames == (2, 1)
