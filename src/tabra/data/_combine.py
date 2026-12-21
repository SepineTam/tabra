#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/_combine.py

"""跨 Dataset 的行列匹配及其元数据约定。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._transform import Columns, finish, keys_at, positions, projected, raw_values, rebuilt, take_rows
from .operations import sparse_values
from .table import _insert_column_label, _object_labels
from .variable import Variable

if TYPE_CHECKING:
    from ..core.engine import Tabra
    from .dataset import Dataset


def as_dataset(other: Dataset | Tabra) -> Dataset:
    """接受完整的会话或原生数据集。"""
    from ..core.engine import Tabra
    from .dataset import Dataset

    if isinstance(other, Tabra):
        return other.data
    if isinstance(other, Dataset):
        return other
    raise TypeError("Expected a Dataset or Tabra")


def _label_key(name) -> tuple:
    """按原标签匹配列，区分布尔与数字，且可识别来自不同表的 NaN 列名。"""
    if isinstance(name, tuple):
        return "tuple", tuple(_label_key(part) for part in name)
    if isinstance(name, np.generic) and name.dtype.kind in "biuf":
        name = name.item()
    if pd.api.types.is_scalar(name) and pd.isna(name):
        return "missing", type(name)
    return ("bool" if isinstance(name, bool) else "label"), name


def _keys_match(data, right) -> bool:
    """两边显式登记的非空业务键名称和顺序必须一致。"""
    return bool(data.index_variables) and (
        [_label_key(n) for n in data.index_variables] == [_label_key(n) for n in right.index_variables]
    )


def _groups(keys: list[tuple]) -> dict[tuple, list[int]]:
    """收集每个键在表中出现的所有位置，保留行顺序。"""
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return groups


def _metadata(variable: Variable) -> tuple:
    """记录列说明和值标签。"""
    return variable.label, variable.value_label_mask


def _take(values: pd.Series, index: Sequence[int]) -> pd.Series:
    """借助扩展数组插入未匹配行所需的缺失值，保留整数编码精度。"""
    return take_rows(values, list(index), allow_fill=-1 in index)


def _concat(left: pd.Series, right: pd.Series) -> pd.Series:
    """避免不同数值位宽或类别集合合并时发生有损转换。"""
    if left.dtype != right.dtype and (
        (pd.api.types.is_numeric_dtype(left.dtype) and pd.api.types.is_numeric_dtype(right.dtype))
        or isinstance(left.dtype, (pd.CategoricalDtype, pd.SparseDtype))
        or isinstance(right.dtype, (pd.CategoricalDtype, pd.SparseDtype))
    ):
        from ..core.calculate._values import _prepare_column, result_series

        raw = pd.Series(raw_values(left) + raw_values(right), dtype=object)
        return result_series(raw, _prepare_column(raw)[1])
    return pd.concat([left, right], ignore_index=True)


def _frame(columns, nrows: int, axis: pd.Index) -> pd.DataFrame:
    """用列位置构造 DataFrame，随后恢复原顺序及列轴类型。"""
    result = pd.DataFrame(dict(enumerate(columns)), index=pd.RangeIndex(nrows))
    result.columns = axis
    return result


def _distinct_axes(data, right) -> None:
    """合并必须能够按唯一列名追踪每列来源。"""
    if not data._table.columns.is_unique or not right._table.columns.is_unique:
        raise ValueError("Combining tables requires unique column names")


def add_by_key(left: Dataset, right: Dataset | Tabra) -> None:
    """右表按左表键顺序排列，只追加非键列。全部检查通过后才替换左表。"""
    right = as_dataset(right)
    _distinct_axes(left, right)
    if not _keys_match(left, right):
        raise ValueError("Both tables must register the same matching keys in the same order")
    lhs = keys_at(left, left._index_positions, allow_missing=False)
    rhs = keys_at(right, right._index_positions, allow_missing=False)
    lookup = {key: i for i, key in enumerate(rhs)}
    if len(set(lhs)) != len(lhs) or len(lookup) != len(rhs) or set(lhs) != lookup.keys():
        raise ValueError("Matching keys must be unique and have exactly the same values")
    nonkeys = [v for i, v in enumerate(right._table._variables) if i not in right._index_positions]
    for var in nonkeys:
        left._table._check_new_name(var.name)
    if not nonkeys:
        return
    result = projected(left)
    order = [lookup[key] for key in lhs]
    for var in nonkeys:
        result.add_variable(Variable(var.name, _take(var.values, order), label=var.label,
                                     value_label_mask=var.value_label_mask))
    finish(left, result, True)


class Combination:
    """跨表匹配、水平取列与纵向追加的公开入口。"""

    def merge(self, right: Dataset | Tabra, *, on: Columns | None = None, left_on: Columns | None = None,
              right_on: Columns | None = None, how: str = "left", validate: str = "1:1",
              columns: Columns | None = None, indicator: bool | str = False, inplace: bool = True) -> Dataset | None:
        """根据显式列名或登记键合并，按 validate 检查一对一、多对一或一对多关系。"""
        right = as_dataset(right)
        _distinct_axes(self, right)
        if how not in {"left", "right", "outer", "inner"} or validate not in {"1:1", "m:1", "1:m"}:
            raise ValueError("Unsupported join direction or key cardinality")
        if on is not None and (left_on is not None or right_on is not None):
            raise ValueError("Use on or both left_on and right_on")
        if on is None and left_on is None and right_on is None:
            if not _keys_match(self, right):
                raise ValueError("Specify keys or register the same matching keys")
            lhs, rhs = self._index_positions, right._index_positions
        else:
            if on is None and (left_on is None or right_on is None):
                raise ValueError("left_on and right_on must be given together")
            lhs = positions(self, on if on is not None else left_on)
            rhs = positions(right, on if on is not None else right_on)
        if len(lhs) != len(rhs):
            raise ValueError("Join keys must have the same number of components")
        keys_l = keys_at(self, lhs, allow_missing=False)
        keys_r = keys_at(right, rhs, allow_missing=False)
        groups_l, groups_r = _groups(keys_l), _groups(keys_r)
        if (validate != "m:1" and len(groups_l) != len(keys_l)) or (validate != "1:m" and len(groups_r) != len(keys_r)):
            raise ValueError(f"Matching keys are not unique for {validate}")
        incoming = (positions(right, columns, allow_empty=True) if columns is not None
                    else [i for i in range(right.n_vars) if i not in rhs])
        if any(i in rhs for i in incoming):
            raise ValueError("columns must select non-key variables")
        if not isinstance(indicator, (bool, str)) or indicator == "":
            raise ValueError("indicator must be a bool or nonempty column name")
        indicator_name = "_merge" if indicator is True else indicator
        axis = self._table.columns
        for name in [right._table._variables[i].name for i in incoming] + ([indicator_name] if indicator else []):
            self._table._check_new_name(name)
            if name in _object_labels(axis):
                raise ValueError(f"Output name {name!r} already exists")
            axis = _insert_column_label(axis, len(axis), name)

        pairs = []
        if how == "right":
            for j, key in enumerate(keys_r):
                pairs.extend((i, j) for i in groups_l.get(key, [-1]))
        elif how == "outer":
            keys = list(dict.fromkeys([*keys_l, *keys_r]))
            try:
                keys = sorted(keys)
            except TypeError:
                pass
            for key in keys:
                pairs.extend((i, j) for i in groups_l.get(key, [-1]) for j in groups_r.get(key, [-1]))
        else:
            for i, key in enumerate(keys_l):
                pairs.extend((i, j) for j in groups_r.get(key, [-1] if how == "left" else []))
        left_rows = [i for i, _ in pairs]
        right_rows = [j for _, j in pairs]
        values = [_take(var.values, left_rows) for var in self._table._variables]
        metadata = [_metadata(var) for var in self._table._variables]
        if -1 in left_rows:
            unmatched = np.asarray(left_rows) < 0
            for i, j in zip(lhs, rhs, strict=True):
                incoming_keys = _take(right._table._variables[j].values, right_rows)
                # 左侧键型无法容纳右侧键时保留两边的原始编码。
                if values[i].dtype != incoming_keys.dtype:
                    values[i] = sparse_values(values[i]).astype(object)
                    incoming_keys = sparse_values(incoming_keys).astype(object)
                if isinstance(values[i].dtype, pd.SparseDtype):
                    storage = values[i].dtype
                    combined = sparse_values(values[i]).where(~unmatched, sparse_values(incoming_keys))
                    values[i] = pd.Series(pd.arrays.SparseArray(combined.to_numpy(dtype=object), dtype=storage))
                else:
                    values[i] = values[i].where(~unmatched, incoming_keys)
        for i in incoming:
            var = right._table._variables[i]
            values.append(_take(var.values, right_rows))
            metadata.append(_metadata(var))
        if indicator:
            values.append(pd.Series(["right_only" if i < 0 else "left_only" if j < 0 else "both" for i, j in pairs],
                                    dtype="string"))
            metadata.append((None, None))
        result = rebuilt(self, _frame(values, len(pairs), axis), metadata, self.index_variables)
        result._panel = self._panel
        return finish(self, result, inplace)

    def append(self, other: Dataset | Tabra, *, join: str = "exact", inplace: bool = True) -> Dataset | None:
        """按同名列纵向追加；outer 允许列并集，缺少的列补缺，元数据冲突报错。"""
        other = as_dataset(other)
        _distinct_axes(self, other)
        if join not in {"exact", "outer"}:
            raise ValueError("join must be 'exact' or 'outer'")
        first = {_label_key(v.name): v for v in self._table._variables}
        second = {_label_key(v.name): v for v in other._table._variables}
        if join == "exact" and first.keys() != second.keys():
            raise ValueError("Exact append requires the same column names")
        axis = self._table.columns
        for key, var in second.items():
            if key not in first:
                axis = _insert_column_label(axis, len(axis), var.name)
        if not axis.is_unique:
            raise ValueError("Append would produce ambiguous column names")
        values, metadata = [], []
        for name in _object_labels(axis):
            key = _label_key(name)
            a, b = first.get(key), second.get(key)
            if a is not None and b is not None:
                if a.label is not None and b.label is not None and a.label != b.label:
                    raise ValueError(f"Conflicting variable labels for {name!r}")
                labels_a, labels_b = a.value_label_mask or {}, b.value_label_mask or {}
                if any(k in labels_a and labels_a[k] != v for k, v in labels_b.items()):
                    raise ValueError(f"Conflicting value labels for {name!r}")
                codes = None if a.value_label_mask is b.value_label_mask is None else {**labels_a, **labels_b}
                metadata.append((a.label if a.label is not None else b.label, codes))
                values.append(_concat(a.values, b.values))
            else:
                var = a if a is not None else b
                nulls = _take(var.values, [-1] * (other.observations if b is None else self.observations))
                values.append(_concat(var.values, nulls) if a is not None else _concat(nulls, var.values))
                metadata.append(_metadata(var))
        keys = self.index_variables if _keys_match(self, other) else []
        result = rebuilt(self, _frame(values, self.observations + other.observations, axis), metadata, keys)
        if self._panel == other._panel:
            result._panel = self._panel
        return finish(self, result, inplace)
