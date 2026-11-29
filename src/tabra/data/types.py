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
        """根据 Series 的存储类型和非缺失值推断变量类别。

        例如，全缺失的可空整数列仍归为 integer，全缺失的 object 列归为 null。
        无法识别的类型归为 other，原始值和存储类型都保留。
        """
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
