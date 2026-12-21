#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/_excel_types.py

import json
import math
import sys
from collections.abc import Hashable, Sequence
from datetime import date, datetime, time
from decimal import Decimal
from numbers import Integral, Real

import numpy as np
import pandas as pd
from pandas.api.types import is_scalar, pandas_dtype

from .._dates import calendar_value, period_text
from ...native.columns import decode_atom, encode_atom
from ..types import VariableType, is_boolean_variable


_SUPPORTED = {"string", "integer", "float", "boolean", "null", "date", "time", "datetime", "timedelta", "decimal", "period"}
_PERIOD_DTYPES = {"period[Y-DEC]", "period[Q-DEC]", "period[M]", "period[D]"}
_EXCEL_INTEGER_LIMIT = 10**15


def _check_storage(kind: str, storage: str) -> None:
    """限制 v1 的存储类型，并检查逻辑类型与存储类型是否匹配。"""
    if kind not in _SUPPORTED:
        raise ValueError(f"Unsupported Tabra XLSX v1 column type: {kind!r}")
    dtype = pandas_dtype(storage)
    if kind == "period":
        if storage not in _PERIOD_DTYPES:
            raise ValueError(f"Unsupported XLSX calendar period dtype: {storage!r}")
        return
    if dtype == np.dtype("O"):
        return
    if isinstance(dtype, (pd.SparseDtype, pd.ArrowDtype)) or getattr(dtype, "kind", None) not in "biufMmOT":
        raise ValueError(f"Unsupported Tabra XLSX v1 storage dtype: {storage!r}")
    if getattr(dtype, "kind", None) == "f" and dtype.itemsize > 8:
        raise ValueError(f"Unsupported floating-point width: {storage!r}")
    family = VariableType.storage_family(pd.Series([], dtype=dtype)).value
    if family != kind and not (kind == "boolean" and family in {"integer", "float"}):
        raise ValueError(f"Storage dtype {storage!r} does not match column type {kind!r}")


def cell_type_for(kind: str, storage: str) -> str:
    """逻辑布尔列按原始存储写单元格；object 中的不同数值类型需逐项区分。"""
    if kind != "boolean":
        return kind
    if storage == "object":
        return "boolean_object"
    return {"i": "integer", "u": "integer", "f": "float"}.get(pandas_dtype(storage).kind, kind)


def storage_dtype_for(values: pd.Series) -> str:
    """返回 variables 表所需的 dtype 名称，不支持的列在写文件前报错。"""
    storage = str(values.dtype)
    if isinstance(values.dtype, pd.StringDtype) and values.dtype.storage != "python":
        raise ValueError(f"Unsupported XLSX string storage: {values.dtype.storage!r}")
    _check_storage(VariableType.from_series(values).value, storage)
    return storage


def _encode_text(value: str) -> str:
    """用反斜杠转义空文本和已有前缀，区分空文本与真正空白的缺失单元格。"""
    if value == "":
        return r"\0"
    return "\\" + value if value.startswith("\\") else value


def _decode_text(cell: object) -> str:
    """还原空文本转义，数字列中误写的 Excel 数字不可冒充原始文本。"""
    if not isinstance(cell, str):
        raise ValueError(f"Expected an XLSX text cell, got {cell!r}")
    if cell == r"\0":
        return ""
    return cell[1:] if cell.startswith("\\\\") else cell


def encode_value(value: object, kind: str) -> object:
    """把一项原始取值写成 Excel 单元格值，保留长整数、浮点精度和时间精度。"""
    if kind not in _SUPPORTED and kind != "boolean_object":
        raise ValueError(f"Unsupported Tabra XLSX v1 column type: {kind!r}")
    if is_scalar(value) and pd.isna(value):
        return None
    if kind == "boolean_object":
        # Excel 会把 1.0 读成整数；只有声明为 object 的此类列需显式保存单个原值的类型。
        return value if type(value) in (bool, int) else json.dumps(encode_atom(value), ensure_ascii=False)
    if kind == "boolean" and not isinstance(value, (bool, np.bool_)) and isinstance(value, (Real, Decimal)):
        if value not in (0, 1):
            raise ValueError(f"Expected a 0/1 boolean code, got {value!r}")
        if isinstance(value, Decimal):
            return json.dumps(encode_atom(value))
        kind = "integer" if isinstance(value, Integral) else "float"
    if kind == "string" and isinstance(value, str):
        return _encode_text(value)
    if kind == "period" and isinstance(value, pd.Period):
        return period_text(value)
    if kind == "integer" and isinstance(value, Integral) and not isinstance(value, bool):
        integer = int(value)
        return integer if abs(integer) < _EXCEL_INTEGER_LIMIT else str(integer)
    if kind == "boolean" and isinstance(value, (bool, np.bool_)):
        return bool(value)
    if kind == "float" and isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number) or (number and abs(number) < sys.float_info.min):
            return repr(number)
        if float(format(number, ".15g")) != number or (number == 0 and math.copysign(1, number) < 0):
            return repr(number)
        return number
    if kind == "decimal" and isinstance(value, Decimal):
        return str(value)
    if kind in {"date", "time"} and isinstance(value, (date, time)):
        return value.isoformat()
    if kind == "datetime":
        return pd.Timestamp(value).isoformat()
    if kind == "timedelta":
        return pd.Timedelta(value).isoformat()
    raise ValueError(f"Unsupported value {value!r} for XLSX column type {kind!r}")


def _decode_value(cell: object, kind: str) -> Hashable | None:
    """按声明类型读取单元格，保存为文本的精确数值也可恢复。"""
    if cell is None:
        return None
    if kind == "boolean_object":
        return decode_atom(json.loads(cell)) if isinstance(cell, str) else cell
    if kind == "string":
        return _decode_text(cell)
    if kind == "integer":
        if isinstance(cell, str):
            return int(cell)
        if isinstance(cell, Real) and not isinstance(cell, bool) and int(cell) == cell:
            if abs(cell) >= _EXCEL_INTEGER_LIMIT:
                raise ValueError("Excel integers with more than 15 digits must be stored as text")
            return int(cell)
    elif kind == "float" and isinstance(cell, (Real, str)) and not isinstance(cell, bool):
        return float(cell)
    elif kind == "boolean" and isinstance(cell, bool):
        return cell
    elif kind == "decimal" and isinstance(cell, (Real, str)) and not isinstance(cell, bool):
        return Decimal(str(cell))
    elif kind == "date":
        if isinstance(cell, datetime):
            if cell.time() != time(0):
                raise ValueError(f"Date cell contains a time: {cell!r}")
            return cell.date()
        return date.fromisoformat(str(cell))
    elif kind == "time":
        return time.fromisoformat(str(cell))
    elif kind == "datetime" and isinstance(cell, (date, str)):
        return pd.Timestamp(cell)
    elif kind == "timedelta":
        return pd.Timedelta(cell)
    raise ValueError(f"Invalid XLSX value {cell!r} for declared type {kind!r}")


def decode_series(cells: Sequence[object], kind: str, storage_dtype: str) -> pd.Series:
    """按原存储类型重建整列并拒绝会把缺失误读成 False 的布尔列。"""
    _check_storage(kind, storage_dtype)
    if kind == "period":
        return pd.Series([_decode_period(cell, storage_dtype) for cell in cells], dtype=storage_dtype)
    cell_type = cell_type_for(kind, storage_dtype)
    values = [_decode_value(cell, cell_type) for cell in cells]
    if kind == "boolean" and cell_type != "boolean" and any(cell is not None for cell in cells):
        if not is_boolean_variable(pd.Series(values, dtype=object)):
            raise ValueError("A numeric boolean field must contain only 0, 1 or blank cells")
    if storage_dtype == "bool" and any(value is None for value in values):
        raise ValueError("A non-nullable bool column cannot contain a blank cell")
    if kind == "float" and storage_dtype != "object":
        dtype = pandas_dtype(storage_dtype)
        maximum = float(np.finfo(getattr(dtype, "numpy_dtype", dtype)).max)
        if any(value is not None and math.isfinite(value) and abs(value) > maximum for value in values):
            raise ValueError(f"Excel floating-point value exceeds the range of {storage_dtype}")
    return pd.Series(values, dtype=storage_dtype)


def _decode_period(cell: object, storage: str) -> pd.Period | None:
    """按元数据检查 Excel 中期间的实际精度，拒绝把年自动补为某月。"""
    if cell is None:
        return None
    value, precision = calendar_value(cell)
    if precision == "day":
        value = pd.Period(value, freq="D")
    if not isinstance(value, pd.Period) or str(pd.PeriodDtype(value.freq)) != storage:
        raise ValueError(f"Calendar value {cell!r} does not match XLSX dtype {storage!r}")
    return value


def encode_key(value: Hashable | None) -> tuple[object, str]:
    """编码列名或值标签键，同时保存类型，使字符串和数值可以区分。"""
    if value is None:
        return None, "none"
    if isinstance(value, pd.Period):
        return period_text(value), str(pd.PeriodDtype(value.freq))
    if isinstance(value, datetime):
        return value.isoformat(), "datetime"
    if isinstance(value, tuple):
        return json.dumps([encode_key(item) for item in value], ensure_ascii=False), "tuple"
    if isinstance(value, str):
        kind = "string"
    elif isinstance(value, (bool, np.bool_)):
        kind = "boolean"
    elif isinstance(value, Integral):
        kind = "integer"
    elif isinstance(value, Real) and not pd.isna(value):
        kind = "float"
    else:
        raise ValueError(f"Unsupported XLSX name or label code: {value!r}")
    return encode_value(value, kind), kind


def decode_key(cell: object, kind: str) -> Hashable | None:
    """根据记录的类型恢复列名或标签键，支持多层列名使用的元组。"""
    if kind == "none" and cell is None:
        return None
    if kind in _PERIOD_DTYPES:
        return _decode_period(cell, kind)
    if kind == "datetime" and cell is not None:
        return _decode_value(cell, kind)
    if kind == "tuple" and isinstance(cell, str):
        items = json.loads(cell)
        if not isinstance(items, list) or not all(isinstance(item, list) and len(item) == 2 for item in items):
            raise ValueError(f"Invalid XLSX tuple name: {cell!r}")
        return tuple(decode_key(value, item_kind) for value, item_kind in items)
    if cell is None or kind not in {"string", "boolean", "integer", "float"}:
        raise ValueError(f"Invalid XLSX name or label code: {cell!r}, {kind!r}")
    return _decode_value(cell, kind)
