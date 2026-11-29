#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/table.py

from collections.abc import Hashable
from copy import deepcopy
from numbers import Integral
from typing import Self

import pandas as pd
from pandas.api.types import is_bool_dtype

from .metadata import VariableMetadata
from .summary import VariableSummary
from .variable import Variable


class ColumnILoc:
    """按行位置和单个列位置读写数据。一次赋值把同一个值写入所有选中行。"""

    def __init__(self, variables: list[Variable]):
        """引用表中按顺序保存的变量。"""
        self._variables = variables

    def _select(self, key):
        """定位列。带索引的布尔条件须与目标列逐行对应，条件缺失的行跳过。"""
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("Use iloc[rows, column_position]")
        rows, column = key
        if not isinstance(column, Integral) or isinstance(column, bool):
            raise TypeError("Column position must be an integer")
        variable = self._variables[column]
        if isinstance(rows, pd.Series):
            if not is_bool_dtype(rows.dtype):
                raise TypeError("A Series row selector must be boolean")
            if not rows.index.equals(variable.values.index):
                raise ValueError("Condition index must match the dataset index in the same order")
            rows = rows.to_numpy(dtype=bool, na_value=False)
        return variable, rows

    def __getitem__(self, key):
        """读取一个单元格或返回选中行的 Series 副本，可用于构建筛选条件。"""
        variable, rows = self._select(key)
        selected = variable.values.iloc[rows]
        return selected.copy() if isinstance(selected, pd.Series) else selected

    def __setitem__(self, key, value) -> None:
        """把值写回表中指定的变量，保留变量名和标签。"""
        variable, rows = self._select(key)
        variable._set_values_at(rows, value)


class Table:
    """按列保存 Variable。index 记录观测行，columns 的顺序与变量列表一一对应。"""

    def __init__(self):
        """创建零行零列的表，第一列可以为它提供观测索引。"""
        self._variables: list[Variable] = []
        self.iloc = ColumnILoc(self._variables)
        self.index: pd.Index = pd.RangeIndex(0)
        self.columns: pd.Index = pd.RangeIndex(0)
        self._attrs = {}
        self._allows_duplicate_labels = True

    @classmethod
    def from_pandas(cls, df: pd.DataFrame) -> Self:
        """按原顺序逐列复制 DataFrame，返回持有这些 Variable 的新表。

        同时保留行索引、列索引、表属性和 pandas 对重复标签的限制。
        即使输入有同名列，每一列也会被保存为单独的 Variable。
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        table = cls()
        table.index = df.index.copy(deep=True)
        table.columns = df.columns.copy(deep=True)
        table._attrs = deepcopy(df.attrs)
        table._allows_duplicate_labels = df.flags.allows_duplicate_labels
        for name, series in df.items():
            values = series.copy()
            values.index = table.index
            table._variables.append(Variable(name, values))
        return table

    def to_pandas(self) -> pd.DataFrame:
        """用各变量的原值重建 DataFrame，并还原导入时保存的表属性。"""
        # 先以列位置为键建表，再赋回列名，避免同名列在字典中相互覆盖。
        values = {position: var.values for position, var in enumerate(self._variables)}
        frame = pd.DataFrame(values, index=self.index.copy(deep=True), copy=True)
        frame.columns = self.columns.copy(deep=True)
        frame.attrs = deepcopy(self._attrs)
        frame.flags.allows_duplicate_labels = self._allows_duplicate_labels
        return frame

    def _column_position(self, name: Hashable) -> int:
        """将列名解析为唯一的位置。找不到列时引发 KeyError，匹配多列时引发 ValueError。"""
        position = self.columns.get_loc(name)
        if not isinstance(position, Integral):
            raise ValueError(f"{name!r} must identify exactly one column")
        return int(position)

    def _check_new_name(self, name: Hashable) -> None:
        """检查新增列名是否已被占用。多层列名须用包含全部层级的元组表示。"""
        if isinstance(self.columns, pd.MultiIndex):
            if not isinstance(name, tuple) or len(name) != self.columns.nlevels:
                raise ValueError("A MultiIndex column requires a full tuple name")
        if name in self.columns:
            raise ValueError(f"Variable {name!r} already exists")

    def get_variable(self, name: Hashable) -> Variable:
        """按名称取出一列的副本。修改副本的变量名或值标签不会写回表中。"""
        return self._variables[self._column_position(name)].copy()

    def _select_variables(self, names: Hashable | list[Hashable] | None) -> list[Variable]:
        """省略名称时按原顺序选取所有列，指定名称时沿用取列的唯一性检查。"""
        if names is None:
            return self._variables
        selected = names if isinstance(names, list) else [names]
        return [self._variables[self._column_position(name)] for name in selected]

    def variable_metadata(self, names: Hashable | list[Hashable] | None = None) -> list[VariableMetadata]:
        """按所选列的顺序提取元数据快照。"""
        return [variable.description for variable in self._select_variables(names)]

    def variable_summaries(self, names: Hashable | list[Hashable] | None) -> list[VariableSummary]:
        """按所选列的顺序分别计算描述统计。"""
        return [variable.summary for variable in self._select_variables(names)]

    def add_variable(self, variable: Variable) -> None:
        """复制 variable 并追加到表尾。

        零行零列时采用第一列的索引。表中已有行或列时，新列的索引值及其
        顺序必须与表一致。即使行数相同，索引顺序不同也可能把值配给错误的观测。
        """
        self._check_new_name(variable.name)
        index = self.index
        if not self._variables and index.empty:
            index = variable.values.index.copy(deep=True)
            if not self._allows_duplicate_labels and not index.is_unique:
                raise ValueError("This table requires a unique observation index")
        elif not index.equals(variable.values.index):
            raise ValueError("Variable index must match the dataset index in the same order")

        columns = self.columns.insert(len(self.columns), variable.name)
        stored = variable.copy()
        stored.values.index = index
        stored.values.name = stored.name
        self._variables.append(stored)
        self.index = index
        self.columns = columns

    def drop_variable(self, name: Hashable) -> None:
        """移除唯一匹配的列名和变量对象。删掉最后一列时也保留原有行索引。"""
        position = self._column_position(name)
        self.columns = self.columns.delete(position)
        del self._variables[position]

    def rename_variable(self, old: Hashable, new: Hashable) -> None:
        """在原位置改名，同步更新列索引、变量名和 Series 名称。"""
        position = self._column_position(old)
        if new in self.columns and self._column_position(new) == position:
            return
        self._check_new_name(new)
        columns = self.columns.delete(position).insert(position, new)
        variable = self._variables[position]
        variable.values.name = new
        variable.name = new
        self.columns = columns
