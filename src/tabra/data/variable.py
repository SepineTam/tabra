#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/variable.py

from collections.abc import Hashable
from copy import copy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import DTypeLike
import pandas as pd
from pandas.api.types import is_integer_dtype, is_scalar

from ._dates import DateErrors, DatePrecision, convert_dates
from .metadata import VariableMetadata
from .operations import missing_capable, sparse_values
from .summary import VariableSummary
from .types import VariableType


@dataclass(init=False)
class Variable:
    """一列观测值及其说明信息。例如 treat 的原值为 0/1，值标签可写为对照组/处理组。"""

    name: Hashable
    values: pd.Series
    label: str | None = None
    value_label_mask: dict[Hashable, str] | None = None

    def __init__(
        self,
        name: Hashable,
        values: pd.Series,
        dtype: VariableType | None = None,
        label: str | None = None,
        value_label_mask: dict[Hashable, str] | None = None,
    ):
        """用列名 name 和带行索引的 Series 创建变量。

        传入 dtype 表示要求数据符合该类型，不匹配时引发 ValueError。
        label 描述整列，value_label_mask 提供各原始取值对应的显示文字。
        构造时直接保存传入的 Series 和标签字典，加入 Table 时再复制。
        """
        if not isinstance(values, pd.Series):
            raise TypeError("Variable values must be a pandas Series")
        self.name = name
        self.values = values
        self.label = label
        self.value_label_mask = value_label_mask
        if dtype is not None and dtype != self.dtype:
            raise ValueError(f"Declared type {dtype!r} does not match column type {self.dtype.value!r}")

    def __eq__(self, other: object) -> bool:
        """比较两个变量的名称、标签及原始 Series。与标量逐行比较使用 values。"""
        if not isinstance(other, Variable):
            if is_scalar(other):
                raise TypeError("Compare variable.values with a scalar, or use Condition(...) to build a row mask")
            return NotImplemented
        names = pd.Index([self.name], dtype=object, tupleize_cols=False)
        other_names = pd.Index([other.name], dtype=object, tupleize_cols=False)
        return (names.equals(other_names) and self.label == other.label
                and self.value_label_mask == other.value_label_mask and self.values.equals(other.values))

    @property
    def dtype(self) -> VariableType:
        """根据当前列值推断 Tabra 类型。查看 pandas 的具体存储类型可用 values.dtype。"""
        return VariableType.from_series(self.values)

    def copy(self) -> "Variable":
        """返回变量副本，分别复制 Series 和值标签字典。

        普通数值可以在副本中独立修改。若单元格中存放列表或字典，
        pandas 会保留对该对象的引用，原地修改其内容会影响原列。
        """
        return Variable(
            self.name, self.values.copy(), label=self.label, value_label_mask=copy(self.value_label_mask)
        )

    def as_date(
        self, precision: DatePrecision = "auto", *, format: str | None = None, errors: DateErrors = "raise",
    ) -> "Variable":
        """返回时间变量副本。2025、2025Q1 和 2025-03 分别保留年度、季度和月份。

        非 ISO 文本可指定 format。混合精度需指定共同精度，如 precision="year"。
        day 取本地日历日期的零点，datetime 保留时刻和时区；只有年份时不能细化为日。
        非法值默认报错，errors="coerce" 可将其置为缺失。值标签按相同规则转换编码，
        合并为同一取值的不同标签会报错。
        """
        source = self.values.copy(deep=False)
        source.name = self.name
        values, resolved = convert_dates(source, precision, format, errors)
        labels = None
        if self.value_label_mask is not None:
            labels = {}
            codes = pd.Series(list(self.value_label_mask), dtype=object, name=self.name)
            keys, _ = convert_dates(codes, resolved, format, "raise")
            for key, label in zip(keys, self.value_label_mask.values(), strict=True):
                if pd.isna(key) or (key in labels and labels[key] != label):
                    raise ValueError(f"Cannot preserve value labels for {self.name!r} at {resolved} precision")
                labels[key] = label
        return Variable(self.name, values, label=self.label, value_label_mask=labels)

    def _set_values_at(self, rows, value) -> None:
        """按行位置写入标量。整数列首次写入缺失时保留位宽，赋值成功才替换原列。"""
        if not is_scalar(value):
            raise TypeError("Assign one scalar value to the selected rows")
        values = self.values.copy(deep=False)
        sparse = values.dtype if isinstance(values.dtype, pd.SparseDtype) else None
        if sparse is not None:
            values = missing_capable(values) if sparse.subtype.kind in "iub" else values.sparse.to_dense()
        if not isinstance(rows, Integral) and values.iloc[rows].empty:
            return
        if isinstance(values.dtype, np.dtype) and values.dtype.kind in "iub" and pd.isna(value):
            values = missing_capable(values)
            value = pd.NA
        values.iloc[rows] = value
        if sparse is not None and not (sparse.subtype.kind in "iub" and values.hasnans and not pd.isna(sparse.fill_value)):
            values = pd.Series(pd.arrays.SparseArray(values.to_numpy(dtype=object), dtype=sparse), index=values.index,
                               name=values.name)
        self.values = values

    @property
    def metadata(self) -> VariableMetadata:
        """返回变量名、标签、当前类型和值标签字典的快照，供查看变量定义时使用。"""
        return VariableMetadata(
            name=self.name,
            label=self.label,
            dtype=self.dtype,
            value_label_mask=copy(self.value_label_mask),
        )

    @property
    def description(self) -> VariableMetadata:
        """返回变量定义，包含列名、逻辑类型、变量标签和值标签。"""
        return self.metadata

    @property
    def summary(self) -> VariableSummary:
        """按原始编码计算当前列的描述统计，标准差的分母为有效观测数减一。"""
        return VariableSummary.from_values(self.name, self.label, self.values, self.dtype)

    def to_numpy(self, dtype: DTypeLike | None = None) -> np.ndarray:
        """将原始列值转为 NumPy 数组，可通过 dtype 指定输出类型。

        整数或整数类别含缺失值时，默认使用 object 数组保留精确整数。
        显式转为 float64 可供数值计算使用，但大整数编号可能被舍入。
        """
        values = self.values
        storage = values.dtype
        if isinstance(storage, pd.SparseDtype):
            if dtype is None:
                dtype = object if storage.subtype.kind in "iub" and values.hasnans else storage.subtype
            if np.dtype(dtype) == np.dtype(object):
                return sparse_values(values).to_numpy()
            return values.to_numpy(dtype=dtype)
        if isinstance(storage, pd.CategoricalDtype):
            storage = values.cat.categories.dtype
        if is_integer_dtype(storage) and (dtype is None or np.dtype(dtype) == np.dtype(object)):
            if values.hasnans:
                # NumPy 整数数组无法表示缺失值，先转成 object 可以同时容纳整数和缺失标记。
                return values.astype(object).to_numpy()
        return values.to_numpy(dtype=dtype)

    def display(self, n: int = 5) -> str:
        """返回应用值标签后的 head(n) 文本预览，默认显示前五行。"""
        return self.mask().head(n).__repr__()

    def mask(self) -> pd.Series:
        """返回用于显示的 Series。已定义的编码替换为文字，其余取值和缺失值按原样展示。"""
        labels = self.value_label_mask
        if not labels:
            return self.values.copy()
        displayed = sparse_values(self.values).astype(object)
        # 只替换有标签的非缺失编码，保留原列的缺失标记（如 pd.NA 或 NaN）。
        labeled = displayed.notna() & displayed.isin(pd.Series(list(labels), dtype=object))
        displayed.loc[labeled] = displayed.loc[labeled].map(labels.__getitem__)
        return displayed
