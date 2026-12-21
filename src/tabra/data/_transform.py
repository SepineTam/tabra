#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/_transform.py

"""按观测和列位置构造独立结果，全部校验成功后才更新原 Dataset。"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from copy import deepcopy
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .table import Table
from .operations import sparse_values
from .variable import Variable

if TYPE_CHECKING:
    from ..core.condition import Condition
    from .dataset import Dataset


Columns = Hashable | list[Hashable]
Params = Mapping[str, object] | None


def python_number(value: object) -> object:
    """将装箱的 NumPy 数值还原为标量，用精确整数比较，保留日期等其它类型。"""
    if isinstance(value, np.generic) and value.dtype.kind in "biufc":
        return value.item()
    return value


def raw_values(values: pd.Series) -> list:
    """按原码逐行取值；分类数组含缺失时直接 to_numpy(object) 可能会合并相邻大整数。"""
    values = sparse_values(values)
    result = values.tolist()
    if values.dtype == object or isinstance(values.dtype, pd.CategoricalDtype):
        return [python_number(value) for value in result]
    return result


def positions(data: Dataset, names: Columns, *, allow_empty: bool = False) -> list[int]:
    """查找唯一且不重复的列。元组可直接用作多层列名。"""
    names = names if isinstance(names, list) else [names]
    if not names and not allow_empty:
        raise ValueError("Select at least one column")
    found = [data._table._column_position(name) for name in names]
    if len(set(found)) != len(found):
        raise ValueError("Selected columns must be distinct")
    return found


def take_rows(series: pd.Series, rows, *, allow_fill: bool = False) -> pd.Series:
    """依次选行，保留稀疏整数原值；allow_fill 时 -1 表示跨表连接缺少该行。"""
    if isinstance(series.dtype, pd.SparseDtype):
        if isinstance(rows, slice) and rows == slice(None):
            return series.reset_index(drop=True)
        raw = sparse_values(series).to_numpy(copy=False)
        if allow_fill:
            index = np.asarray(rows, dtype=np.intp)
            output = np.full(len(index), np.nan, dtype=object)
            matched = index != -1
            output[matched] = raw[index[matched]]
        else:
            output = raw[rows]
        dtype = series.dtype
        if allow_fill and dtype.subtype.kind in "iub" and not pd.isna(dtype.fill_value):
            dtype = pd.SparseDtype(dtype.subtype, np.nan)
        return pd.Series(pd.arrays.SparseArray(output, dtype=dtype), name=series.name)
    if not allow_fill:
        return series.iloc[rows].reset_index(drop=True)
    from .operations import missing_capable

    source = missing_capable(series)
    array = pd.api.extensions.take(source.array, np.asarray(rows, dtype=np.intp), allow_fill=True)
    return pd.Series(array, name=series.name)


def projected(data: Dataset, rows=slice(None), cols: Sequence[int] | None = None) -> Dataset:
    """通过位置投影原值和元数据，保留重复列名与余下的匹配键。"""
    source = data._table
    cols = list(range(data.n_vars)) if cols is None else list(cols)
    result = type(data)()
    result.name = data.name
    table = result._table
    table.index = pd.RangeIndex(len(source.index[rows]))
    table.columns = source.columns.take(cols)
    table._attrs = deepcopy(source._attrs)
    table._allows_duplicate_labels = source._allows_duplicate_labels
    for pos in cols:
        var = source._variables[pos]
        values = take_rows(var.values, rows)
        table._variables.append(Variable(var.name, values, label=var.label,
                                         value_label_mask=deepcopy(var.value_label_mask)))
    locations = {old: new for new, old in enumerate(cols)}
    table._index_positions = [locations[pos] for pos in source.index_positions if pos in locations]
    panel = data._panel
    if panel is not None and all(name is None or name in table.columns for name in panel):
        result._panel = panel
    return result


def rebuilt(data: Dataset, frame: pd.DataFrame, labels: Iterable[tuple], keys: Sequence = ()) -> Dataset:
    """把已完成的变换及其列说明组装为新的 Dataset。"""
    result = type(data)()
    result.name = data.name
    result._table = Table.from_columns(frame.reset_index(drop=True), labels)
    result.set_index(*keys)
    result._table._attrs = deepcopy(data._table._attrs)
    result._table._allows_duplicate_labels = data._table._allows_duplicate_labels
    return result


def finish(data: Dataset, result: Dataset, inplace: bool) -> Dataset | None:
    """在单一步骤写回已完成的结果，或将独立副本交给调用者。"""
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool")
    if result._panel is not None:
        result._xtset()
    if inplace:
        data._table, data._panel = result._table, result._panel
        return None
    return result


def keys_at(data: Dataset, cols: Sequence[int], rows=None, *, allow_missing: bool) -> list[tuple]:
    """以 Python 标量表示分组键，避免大整数在混合数值列间被浮点化。"""
    arrays = [raw_values(data._table._variables[pos].values) for pos in cols]
    result = []
    for i in range(data.observations) if rows is None else rows:
        key = []
        for array in arrays:
            value = array[i]
            if pd.api.types.is_scalar(value) and pd.isna(value):
                if not allow_missing:
                    raise ValueError("Missing matching keys are not supported")
                value = None
            elif isinstance(value, np.datetime64):
                value = pd.Timestamp(value)
            elif isinstance(value, np.timedelta64):
                value = pd.Timedelta(value)
            # 布尔编码与数值匹配键分别处理，避免 True 与 1 偶然匹配。
            key.append((type(value) is bool, value))
        result.append(tuple(key))
    return result


def grouped_rows(data: Dataset, group: Sequence[int], rows) -> list[list[int]]:
    """按组首次出现的顺序返回每组原始行号，缺失键组成普通组。"""
    rows = list(rows)
    if not group:
        return [rows]
    groups = {}
    for key, i in zip(keys_at(data, group, rows, allow_missing=True), rows, strict=True):
        groups.setdefault(key, []).append(i)
    return list(groups.values())


class Selection:
    """Dataset 的行列投影、计数辅助及排序方法。"""

    def list_var(self) -> list[Hashable]:
        """按物理列序返回变量名。"""
        return [variable.name for variable in self._table._variables]

    def search(self, pattern: str) -> list[str]:
        """返回可由正则表达式命中的字符串列名。"""
        regex = re.compile(pattern)
        return [name for name in self.list_var() if isinstance(name, str) and regex.search(name)]

    def _selection(self, columns, condition, params, inplace: bool, *, drop: bool):
        """先验证列，再在原表评估行条件，最后按位置投影。"""
        if columns is None and condition is None:
            raise ValueError("Specify columns or a row condition")
        cols = None if columns is None else positions(self, columns, allow_empty=True)
        if drop and cols is not None:
            excluded = set(cols)
            cols = [i for i in range(self.n_vars) if i not in excluded]
        mask = self._sample_mask(condition, params)
        rows = slice(None) if mask is None else (~mask if drop else mask).to_numpy(dtype=bool)
        return finish(self, projected(self, rows, cols), inplace)

    def keep(self, columns: Columns | None = None, *, condition: Condition | None = None,
             params: Params = None, inplace: bool = True) -> Dataset | None:
        """先按 condition 留行，再按 columns 的顺序留列。"""
        return self._selection(columns, condition, params, inplace, drop=False)

    def drop(self, columns: Columns | None = None, *, condition: Condition | None = None,
             params: Params = None, inplace: bool = True) -> Dataset | None:
        """删除 condition 命中的行和列名清单中的列。"""
        return self._selection(columns, condition, params, inplace, drop=True)

    def sort(self, by: Columns, *, ascending: bool | list[bool] = True, inplace: bool = True) -> Dataset | None:
        """按指定列稳定排序，缺失置末，每个排序键可单独指定方向。"""
        cols = positions(self, by)
        directions = ascending if isinstance(ascending, list) else [ascending] * len(cols)
        if len(directions) != len(cols):
            raise ValueError("Provide one sort direction per key")
        if not all(isinstance(value, bool) for value in directions):
            raise TypeError("ascending must contain boolean values")
        order = np.arange(self.observations)
        # 从最低优先级键起逐次稳定排序，保留所有并列观测的先后次序。
        for pos, direction in reversed(list(zip(cols, directions, strict=True))):
            values = self._table._variables[pos].values
            if isinstance(values.dtype, pd.SparseDtype):
                values = sparse_values(values)
            if values.dtype == object:
                values = pd.Series(raw_values(values), index=values.index, dtype=object)
            values = values.iloc[order]
            order = values.sort_values(kind="stable", ascending=direction, na_position="last").index.to_numpy()
        return finish(self, projected(self, order), inplace)

    def gsort(self, spec: str, *, inplace: bool = True) -> Dataset | None:
        """用 +name、-name 组合各列的升降序。"""
        if not isinstance(spec, str):
            raise TypeError("gsort expects a string")
        parts = spec.split()
        return self.sort([(part[1:] if part[:1] in {"+", "-"} else part) for part in parts],
                         ascending=[not part.startswith("-") for part in parts], inplace=inplace)
