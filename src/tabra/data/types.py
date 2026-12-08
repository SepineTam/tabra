#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/types.py

from enum import Enum

import pandas as pd
from pandas.api.types import infer_dtype, is_object_dtype

from .operations import sparse_values


def is_boolean_variable(values: pd.Series) -> bool:
    """布尔存储或有效数值全为 0/1 的列视为布尔变量；全缺失的数值列沿用存储类型。"""
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return False
    if pd.api.types.is_bool_dtype(dtype):
        return True
    if isinstance(dtype, pd.SparseDtype):
        values = sparse_values(values)
        dtype = values.dtype
    if pd.api.types.is_object_dtype(dtype):
        valid = values.dropna()
        kind = pd.api.types.infer_dtype(valid, skipna=False)
        if kind == "boolean":
            return True
        if kind in {"mixed-integer", "mixed"}:
            # object 列可能混存整数、浮点和 Decimal，逐项排除字符串、日期及容器。
            return all(
                pd.api.types.infer_dtype([value], skipna=False) in {"boolean", "integer", "floating", "decimal"}
                and value in (0, 1) for value in valid
            )
        if kind not in {"integer", "floating", "mixed-integer-float", "decimal"}:
            return False
    elif pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_float_dtype(dtype):
        valid = values.dropna()
    else:
        return False
    return not valid.empty and bool((valid.eq(0) | valid.eq(1)).all())


class DataType(Enum):
    """预留的枚举，当前尚未定义成员。"""
    ...


class VariableType(Enum):
    """Tabra 对变量的分类。例如 Int8 和 UInt64 都归为 integer，具体位宽保存在 Series.dtype 中。"""

    string = 'string'
    integer = 'integer'
    float = 'float'
    boolean = 'boolean'
    datetime = 'datetime'
    null = 'null'
    categorical = 'categorical'
    decimal = 'decimal'
    complex = 'complex'
    binary = 'binary'
    date = 'date'
    time = 'time'
    timedelta = 'timedelta'
    period = 'period'
    interval = 'interval'
    other = 'other'

    @classmethod
    def from_series(cls, values: pd.Series) -> "VariableType":
        """从当前有效值判断逻辑类型。数值指示变量报告为 boolean，原始编码留在 Series 中。"""
        if is_boolean_variable(values):
            return cls.boolean
        return cls.storage_family(values)

    @classmethod
    def storage_family(cls, values: pd.Series) -> "VariableType":
        """识别原始存储家族，供数值校验和读取旧文件使用，不将数值编码解释为布尔值。"""
        kind = infer_dtype(values, skipna=True)
        if kind != "empty" and is_object_dtype(values.dtype) and values.isna().all():
            return cls.null
        return _INFERRED_TYPES.get(kind, cls.other)


_INFERRED_TYPES = {member.value: member for member in VariableType}
_INFERRED_TYPES.update({
    "floating": VariableType.float,
    "datetime64": VariableType.datetime,
    "timedelta64": VariableType.timedelta,
    "bytes": VariableType.binary,
    "empty": VariableType.null,
})
