#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/_values.py

"""计算与独立 pandas 源码共享的值转换和列类型规则。"""

import datetime as dt
from collections.abc import Callable, Mapping
from copy import deepcopy
from decimal import Decimal

import numpy as np
import pandas as pd

from ...data.operations import missing_capable, sparse_values


def parameter(params: Mapping[str, object] | None, name: str) -> object:
    """只查询调用者显式提供的字典，不访问 Python 局部或全局变量。"""
    if params is not None and not isinstance(params, Mapping):
        raise TypeError("params must be a mapping of parameter names to values")
    if params is None or name not in params:
        raise KeyError(f"Missing external parameter @{name}. Pass it in params with key {name!r}")
    return params[name]


def scalar_value(value: object) -> tuple[object, str]:
    """规范化一个外部标量或日期字面量，保留数字精度、期间频率与时区语义。"""
    if not pd.api.types.is_scalar(value):
        raise TypeError("Expected a scalar parameter; use 'in @names' for a collection")
    if pd.isna(value):
        return pd.NA, "null"
    if isinstance(value, pd.Period):
        if value.freqstr == "D":
            return value.start_time, "datetime:naive"
        return value, str(pd.PeriodDtype(value.freq))
    if isinstance(value, np.datetime64):
        unit = np.datetime_data(value.dtype)[0]
        if unit in {"Y", "M"}:
            period = pd.Period(str(value), freq="Y-DEC" if unit == "Y" else "M")
            return period, str(pd.PeriodDtype(period.freq))
    if isinstance(value, (dt.date, np.datetime64)):
        stamp = pd.Timestamp(value)
        return stamp, "datetime:aware" if stamp.tz is not None else "datetime:naive"
    if isinstance(value, str):
        return str(value), "string"
    if isinstance(value, (bool, np.bool_)):
        return bool(value), "boolean"
    if isinstance(value, (int, float, np.integer, np.floating, Decimal)) and not isinstance(value, np.timedelta64):
        return (value.item() if isinstance(value, np.number) else value), "number"
    raise TypeError(f"Unsupported condition parameter type: {type(value).__name__}")


def _prepare_column(values: pd.Series) -> tuple[pd.Series, str]:
    """按列的原始取值判断类型，装箱数值以保留不同位宽整数的比较精度。"""
    values = sparse_values(values)
    sample = values.cat.categories if isinstance(values.dtype, pd.CategoricalDtype) else values
    if sample.dtype == object:
        sample = sample.dropna()
    kind = pd.api.types.infer_dtype(sample, skipna=True)
    if kind in {"date", "datetime", "datetime64", "period"}:
        dtype = sample.dtype
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return values.astype(object), "datetime:aware" if getattr(dtype, "tz", None) is not None else "datetime:naive"
        if isinstance(dtype, pd.PeriodDtype) and str(dtype) != "period[D]":
            return values.astype(object), str(dtype)
        converted = [scalar_value(item) for item in values]
        kinds = {item_kind for _, item_kind in converted} - {"null"}
        fallback = "datetime:naive" if str(dtype) == "period[D]" else "null"
        family = next(iter(kinds), fallback) if len(kinds) <= 1 else "mixed temporal types"
        return pd.Series([item for item, _ in converted], index=values.index, dtype=object), family
    if kind in {"integer", "floating", "decimal", "mixed-integer-float"} or (
        kind in {"mixed", "mixed-integer"} and all(
            isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating, Decimal))
            and not isinstance(v, np.timedelta64) for v in sample
        )
    ):
        kind = "number"
    elif kind == "empty":
        kind = "null"
    if kind == "number" and values.dtype == object:
        raw = pd.Series([v.item() if isinstance(v, (np.number, np.bool_)) else v for v in values],
                        index=values.index, dtype=object)
    else:
        raw = values.astype(object)
    return raw, kind


def result_series(values: pd.Series, kind: str) -> pd.Series:
    """将计算产生的装箱值还原为可用列；保留 Decimal 和超出 64 位的整数。"""
    if not pd.api.types.is_object_dtype(values.dtype):
        return values
    valid = values.dropna()
    family = pd.api.types.infer_dtype(valid, skipna=False)
    nullable = len(valid) < len(values)
    if family == "integer":
        low, high = int(valid.min()), int(valid.max())
        if -(2**63) <= low and high < 2**63:
            return values.astype("Int64" if nullable else "int64")
        if 0 <= low and high < 2**64:
            return values.astype("UInt64" if nullable else "uint64")
    if family == "floating" or (valid.empty and kind == "number"):
        return values.astype("Float64" if nullable or valid.empty else "float64")
    if family == "mixed-integer-float" and all(
        not isinstance(v, (int, np.integer)) or abs(int(v)) <= 2**53 for v in valid
    ):
        return values.astype("Float64" if nullable else "float64")
    if kind == "boolean":
        return values.astype("boolean" if nullable or valid.empty else "bool")
    if kind == "string":
        return values.astype("string")
    if not valid.empty and (kind.startswith("datetime:") or kind.startswith("period[")):
        return pd.Series(values.tolist(), index=values.index, name=values.name)
    return values


def assigned_values(values: pd.Series, original: pd.Series | None, mask: pd.Series | None) -> pd.Series:
    """组合待写列。未选行取旧值或缺失，仅在数值无损时沿用旧 dtype。"""
    if mask is not None and not mask.index.equals(values.index):
        raise ValueError("Condition index must match expression rows in the same order")
    whole = mask is None or bool(mask.all())
    if original is None:
        return values if whole else missing_capable(values).where(mask)
    if not original.index.equals(values.index):
        raise ValueError("Expression index must match the destination column")
    if mask is not None and not mask.any():
        return original
    selected = values if whole else sparse_values(values)[mask]
    if len(selected) and selected.isna().all():
        keep = ~mask if mask is not None else pd.Series(False, index=values.index)
        return missing_capable(original).where(keep)
    if whole:
        return values
    if original.dtype == values.dtype and not isinstance(values.dtype, pd.SparseDtype):
        return original.where(~mask, values)
    # 在 object 中合并，避免先把未选中的大整数转换成浮点数。
    merged = sparse_values(original).astype(object).where(~mask, sparse_values(values).astype(object))
    valid = merged.notna()
    dtype = missing_capable(original).dtype if not valid.all() else original.dtype
    try:
        with np.errstate(invalid="ignore", over="ignore"):
            candidate = merged.astype(dtype)
    except (ValueError, TypeError, OverflowError):
        pass
    else:
        candidate_raw = sparse_values(candidate)
        if candidate_raw.notna().equals(valid) and candidate_raw[valid].astype(object).eq(merged[valid]).all():
            return candidate
    return result_series(merged, _prepare_column(merged)[1])


def call_custom(
    implementation: Callable, name: str, kind: str, values: pd.Series,
) -> object:
    """将列副本传给已登记的 Python 函数，检查标量或逐行 Series 的返回约定。"""
    argument = values.copy(deep=True)
    argument.index = values.index.copy(deep=True)
    if pd.api.types.is_object_dtype(argument.dtype):
        argument = pd.Series([deepcopy(v) for v in argument], dtype=object, index=argument.index, name=argument.name)
    result = implementation(argument)
    if kind == "aggregate":
        if not pd.api.types.is_scalar(result):
            raise TypeError(f"{name}() must return one scalar")
    elif not isinstance(result, pd.Series) or not result.index.equals(values.index):
        raise TypeError(f"{name}() must return a Series with the same row index in the same order")
    return result
