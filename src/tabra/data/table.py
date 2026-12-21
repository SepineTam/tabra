#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/table.py

from collections.abc import Hashable, Iterable, Mapping
from copy import deepcopy
from numbers import Integral
from typing import Self

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from ._dates import DateErrors, DatePrecision
from .metadata import VariableMetadata
from .operations import sparse_values
from .summary import VariableSummary
from .variable import Variable


def _object_labels(axis: pd.Index) -> pd.Index:
    """按原值比较列名，避免 pandas 对日期、区间或混合数值进行隐式匹配。"""
    if isinstance(axis, pd.MultiIndex):
        levels = [level.tolist() for level in axis.levels]
        labels = [tuple(level[code] if code >= 0 else np.nan for level, code in zip(levels, codes))
                  for codes in zip(*axis.codes)]
    else:
        labels = axis.tolist()
    return pd.Index(labels, dtype=object, tupleize_cols=False, name=axis.name)


def _insert_flat_label(axis: pd.Index, position: int, name: Hashable) -> pd.Index:
    """尽量保留原索引类型；若 pandas 强制改变列名的类型或值，则保留对象列名。"""
    expected = _object_labels(axis).insert(position, name)
    candidate = axis.insert(position, name)
    actual = _object_labels(candidate)
    if expected.equals(actual) and all(type(a) is type(b) for a, b in zip(expected, actual)):
        return candidate
    return expected


def _insert_column_label(axis: pd.Index, position: int, name: Hashable) -> pd.Index:
    """插入普通列名或完整的多层列名，逐层保留已有键值与未使用的层值。"""
    if not isinstance(axis, pd.MultiIndex):
        return _insert_flat_label(axis, position, name)
    levels, codes = [], []
    for level, existing_codes, key in zip(axis.levels, axis.codes, name, strict=True):
        if pd.api.types.is_scalar(key) and pd.isna(key):
            code = -1
        else:
            target = pd.Index([key], dtype=object, tupleize_cols=False)
            code = int(_object_labels(level).get_indexer_for(target)[0])
            if code < 0:
                code = len(level)
                level = _insert_flat_label(level, code, key)
        levels.append(level)
        codes.append(np.insert(existing_codes.astype("int64"), position, code))
    return pd.MultiIndex(levels=levels, codes=codes, names=axis.names)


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
        series = variable.values
        if isinstance(series.dtype, pd.SparseDtype) and not isinstance(rows, Integral):
            selected = sparse_values(series).iloc[rows]
            if isinstance(selected, pd.Series):
                return pd.Series(pd.arrays.SparseArray(selected.to_numpy(dtype=object), dtype=series.dtype),
                                 index=selected.index, name=series.name)
            return selected
        selected = series.iloc[rows]
        return selected.copy() if isinstance(selected, pd.Series) else selected

    def __setitem__(self, key, value) -> None:
        """把值写回表中指定的变量，保留变量名和标签。"""
        variable, rows = self._select(key)
        variable._set_values_at(rows, value)


class Table:
    """按列保存 Variable。行号是连续的位置，匹配变量单独按列位置登记。"""

    def __init__(self):
        """创建零行零列的表，第一列可以为它提供观测索引。"""
        self._variables: list[Variable] = []
        self.iloc = ColumnILoc(self._variables)
        self.index = pd.RangeIndex(0)
        self.columns: pd.Index = pd.RangeIndex(0)
        self._index_positions: list[int] = []
        self._attrs = {}
        self._allows_duplicate_labels = True

    @classmethod
    def from_pandas(
        cls, df: pd.DataFrame, *,
        variable_labels: Mapping[Hashable, str] | None = None,
        value_labels: Mapping[Hashable, Mapping[Hashable, str]] | None = None,
    ) -> Self:
        """按原顺序逐列复制 DataFrame，返回持有这些 Variable 的新表。

        有实际内容的行索引转为前置变量，同时保留列索引、表属性和 pandas 对重复标签的限制。
        即使输入有同名列，每一列也会被保存为单独的 Variable。
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")

        variable_labels = variable_labels or {}
        value_labels = value_labels or {}
        return cls.from_columns(df, ((variable_labels.get(name), value_labels.get(name))
                                     for name in _object_labels(df.columns)))

    @classmethod
    def from_columns(
        cls, df: pd.DataFrame, labels: Iterable[tuple[str | None, Mapping[Hashable, str] | None]],
        *, index_positions: list[int] | None = None,
    ) -> Self:
        """按列位置附加标签并建表；已规范化的文件可直接提供匹配键的位置。"""
        table = cls()
        table.index = pd.RangeIndex(len(df))
        table.columns = df.columns.copy(deep=True)
        table._attrs = deepcopy(df.attrs)
        table._allows_duplicate_labels = df.flags.allows_duplicate_labels
        column_names = _object_labels(df.columns)
        if index_positions is not None:
            if not cls._is_row_number(df.index):
                raise ValueError("Stored data with index_positions must use positional row numbers")
            if any(type(pos) is not int or not 0 <= pos < len(df.columns) for pos in index_positions):
                raise ValueError("Invalid index variable position")
            if len(set(index_positions)) != len(index_positions):
                raise ValueError("Index variables must be distinct")
            for position in index_positions:
                table._column_position(column_names[position])
            table._index_positions = list(index_positions)
        elif not cls._is_row_number(df.index):
            table.columns, keys = cls._materialize_index(df.index, table.columns)
            table._variables.extend(keys)
            table._index_positions = list(range(len(keys)))
        for position, (name, (label, codes)) in enumerate(zip(column_names, labels, strict=True)):
            values = df.iloc[:, position].copy()
            values.index = table.index
            values.name = name
            table._variables.append(Variable(
                name, values, label=label,
                value_label_mask=dict(codes) if codes is not None else None,
            ))
        return table

    @staticmethod
    def _is_row_number(index: pd.Index) -> bool:
        """只有无名、从零逐一递增的 RangeIndex 可以完全由观测数生成。"""
        return (isinstance(index, pd.RangeIndex) and index.name is None
                and index.start == 0 and index.step == 1 and index.stop == len(index))

    @staticmethod
    def _index_level(index: pd.Index, level: int) -> pd.Series:
        """按原始顺序取一层键值，避免含缺失的大整数层被 pandas 提升为浮点数。"""
        if not isinstance(index, pd.MultiIndex):
            return pd.Series(index.array, dtype=index.dtype, copy=True)
        source = index.levels[level]
        codes = index.codes[level]
        values = source.array
        if -1 in codes and isinstance(source.dtype, np.dtype) and source.dtype.kind in "iub":
            if source.dtype.kind == "b":
                values = pd.array(values, dtype="boolean")
            else:
                prefix = "Int" if source.dtype.kind == "i" else "UInt"
                values = pd.array(values, dtype=f"{prefix}{source.dtype.itemsize * 8}")
        taken = values.take(codes, allow_fill=True)
        return pd.Series(taken, dtype=taken.dtype, copy=True)

    @classmethod
    def _materialize_index(cls, index: pd.Index, columns: pd.Index) -> tuple[pd.Index, list[Variable]]:
        """把原索引各层变成普通变量，遇到重名时递增后缀，保留源索引的文字层名作为标签。"""
        keys = []
        reserved = set(columns)
        for level in range(index.nlevels):
            base = "_index" if index.nlevels == 1 else f"_index_{level}"
            suffix = 0
            while True:
                text = f"{base}_{suffix}" if suffix else base
                name = (text,) + ("",) * (columns.nlevels - 1) if isinstance(columns, pd.MultiIndex) else text
                if name not in reserved:
                    break
                suffix += 1
            reserved.add(name)
            columns = _insert_column_label(columns, level, name)
            series = cls._index_level(index, level)
            series.name = name
            source_name = index.names[level]
            keys.append(Variable(name, series, label=source_name if isinstance(source_name, str) else None))
        return columns, keys

    @property
    def index_positions(self) -> list[int]:
        """返回当前匹配键的列位置快照，列的位置从零开始。"""
        return self._index_positions.copy()

    @property
    def index_variables(self) -> list[Hashable]:
        """按登记顺序返回用于匹配观测的变量名称。"""
        return [self._variables[position].name for position in self._index_positions]

    def set_index(self, *names: Hashable) -> None:
        """登记唯一可定位的列作为匹配键，允许观测的键值重复或缺失；省略参数时清空。"""
        positions = [self._column_position(name) for name in names]
        if len(set(positions)) != len(positions):
            raise ValueError("Index variables must be distinct")
        self._index_positions = positions

    def to_pandas(self, *, rows: slice = slice(None)) -> pd.DataFrame:
        """按行位置切片后组装各列原值，并还原导入时保存的表属性。"""
        # 先以列位置为键建表，再赋回列名，避免同名列在字典中相互覆盖。
        values = {position: var.values.iloc[rows] for position, var in enumerate(self._variables)}
        frame = pd.DataFrame(values, index=self.index[rows].copy(deep=True), copy=True)
        frame.columns = self.columns.copy(deep=True)
        frame.attrs = deepcopy(self._attrs)
        frame.flags.allows_duplicate_labels = self._allows_duplicate_labels
        return frame

    def _column_matches(self, name: Hashable) -> np.ndarray:
        """按完整列名查找匹配位置，缺失的键返回 [-1]。"""
        if isinstance(self.columns, pd.MultiIndex) and (not isinstance(name, tuple) or len(name) != self.columns.nlevels):
            raise ValueError(f"{name!r} must identify exactly one column with a full tuple name")
        target = pd.Index([name], dtype=object, tupleize_cols=False)
        if type(self.columns) is pd.Index and (
            self.columns.dtype == object or (isinstance(self.columns.dtype, pd.StringDtype) and isinstance(name, str))
        ):
            return self.columns.get_indexer_for(target)
        return _object_labels(self.columns).get_indexer_for(target)

    def _column_position(self, name: Hashable) -> int:
        """将列名解析为唯一的位置。找不到列时引发 KeyError，匹配多列时引发 ValueError。"""
        boolean_key = isinstance(name, (bool, np.bool_))
        if is_numeric_dtype(self.columns.dtype) and is_bool_dtype(self.columns.dtype) != boolean_key:
            raise KeyError(name)
        positions = self._column_matches(name)
        if positions[0] < 0:
            raise KeyError(name)
        if len(positions) != 1:
            raise ValueError(f"{name!r} must identify exactly one column")
        return int(positions[0])

    def _check_new_name(self, name: Hashable) -> None:
        """检查新增列名是否已被占用。多层列名须用包含全部层级的元组表示。"""
        if self._column_matches(name)[0] >= 0:
            raise ValueError(f"Variable {name!r} already exists")

    def get_variable(self, name: Hashable) -> Variable:
        """按名称取出一列的副本。修改副本的变量名或值标签不会写回表中。"""
        return self._variables[self._column_position(name)].copy()

    @property
    def labels(self) -> dict[Hashable, str | None]:
        """按列顺序返回各列说明。重名列需用 describe() 按位置查看。"""
        if not self.columns.is_unique:
            raise ValueError("Column names must be unique for data.label. Use data.describe() for duplicate names.")
        return {variable.name: variable.label for variable in self._variables}

    def get_label(self, name: Hashable) -> str | None:
        """读取指定列的说明，未设置时返回 None。"""
        return self._variables[self._column_position(name)].label

    def set_label(self, name: Hashable, label: str | None) -> None:
        """就地更新指定列的说明，传入 None 清除说明。"""
        variable = self._variables[self._column_position(name)]
        if label is not None and not isinstance(label, str):
            raise TypeError("Column label must be a string or None")
        variable.label = label

    def get_value_labels(self, name: Hashable) -> dict[Hashable, str]:
        """复制指定列的原值到显示文字的映射，未设置时返回空字典。"""
        labels = self._variables[self._column_position(name)].value_label_mask
        return {} if labels is None else labels.copy()

    def set_value_labels(self, name: Hashable, mapping: Mapping[Hashable, str] | None) -> None:
        """复制并替换整份值标签，检查通过后才写回变量。"""
        variable = self._variables[self._column_position(name)]
        if mapping is not None:
            if not isinstance(mapping, Mapping):
                raise TypeError("Value labels must be a mapping or None")
            mapping = dict(mapping)
            if any(not isinstance(text, str) for text in mapping.values()):
                raise TypeError("Each value label must be a string")
        variable.value_label_mask = mapping

    def _assignment_target(self, name: Hashable, *, replace: bool, existing_only: bool) -> Variable | None:
        """计算前校验列名及覆盖规则，按惟一的原列对象定位写入目标。"""
        try:
            position = self._column_position(name)
        except KeyError:
            if existing_only:
                raise
            self._check_new_name(name)
            return None
        if not replace:
            raise ValueError(f"Variable {name!r} already exists")
        return self._variables[position]

    def _commit_values(self, name: Hashable, target: Variable | None, values: pd.Series) -> None:
        """计算成功后一次追加或替换，已有列的物理位置、标签和匹配键均沿用。"""
        if not values.index.equals(self.index):
            raise ValueError("Expression index must match the dataset row numbers")
        if target is None:
            self.add_variable(Variable(name, values))
            return
        if self._variables[self._column_position(name)] is not target:
            raise ValueError(f"Variable {name!r} changed during calculation")
        if values is not target.values:
            updated = values.copy()
            updated.name = name
            updated.index = self.index
            target.values = updated

    def as_date(self, name: Hashable, precision: DatePrecision, *, format: str | None, errors: DateErrors) -> None:
        """全部值和标签验证成功后，在原有位置替换这一列，匹配键引用同一位置。"""
        position = self._column_position(name)
        self._variables[position] = self._variables[position].as_date(precision, format=format, errors=errors)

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
        """按行号追加等长变量；输入使用自定义索引时须逐行匹配已登记的键。"""
        self._check_new_name(variable.name)
        source = variable.values.index
        columns = _insert_column_label(self.columns, len(self.columns), variable.name)
        keys = []
        if not self._variables and self.index.empty:
            index = pd.RangeIndex(len(source))
            if not self._is_row_number(source):
                columns, keys = self._materialize_index(source, columns)
        elif len(source) != len(self.index):
            raise ValueError("Variable length must match the dataset row count")
        elif not self._is_row_number(source) and not self._matches_index_variables(source):
            raise ValueError("Variable index must match the dataset index in the same order")
        else:
            index = self.index
        stored = variable.copy()
        stored.values.index = index
        stored.values.name = stored.name
        if keys:
            self._variables.extend(keys)
            self._index_positions = list(range(len(keys)))
        self._variables.append(stored)
        self.index = index
        self.columns = columns

    def _matches_index_variables(self, source: pd.Index) -> bool:
        """检查每层源索引是否与相应匹配变量逐行相等。"""
        if len(self._index_positions) != source.nlevels:
            return False
        for level, position in enumerate(self._index_positions):
            incoming = self._index_level(source, level)
            stored = self._variables[position].values
            if incoming.equals(stored):
                continue
            # Box numbers before comparing unlike dtypes to avoid rounding large integer keys to floats.
            if not incoming.astype(object).equals(stored.astype(object)):
                return False
        return True

    def drop_variable(self, name: Hashable) -> None:
        """移除唯一匹配的列名和变量对象。删掉最后一列时也保留原有行索引。"""
        position = self._column_position(name)
        self.columns = self.columns.delete(position)
        del self._variables[position]
        self._index_positions = [
            key - 1 if key > position else key for key in self._index_positions if key != position
        ]

    def rename_variable(self, old: Hashable, new: Hashable) -> None:
        """在原位置改名，同步更新列索引、变量名和 Series 名称。"""
        position = self._column_position(old)
        matches = self._column_matches(new)
        if matches[0] >= 0:
            if len(matches) == 1 and matches[0] == position:
                return
            raise ValueError(f"Variable {new!r} already exists")
        columns = _insert_column_label(self.columns.delete(position), position, new)
        variable = self._variables[position]
        variable.values.name = new
        variable.name = new
        self.columns = columns
