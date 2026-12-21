#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/native/columns.py

"""原生包 v1 按列保存原值，由每列的存储描述指导读回。

逻辑类型说明数据的含义，存储类型决定怎样还原原值。例如 Int8 和 Int64 都是
整数，写入时各自保留位宽。可空整数的缺失位置另存掩码，从而区分有效的零与
缺失。分类列保存类别及其顺序，时间列保留解释数值所需的单位和时区。

固定宽度的数值使用一维 NumPy 数组，并禁用 pickle。字符串与受支持的对象值
使用带类型的 JSON，例如文本 "1" 和整数 1 可以区分。新增类型时应同步检查
write_column、read_column 和 table_hash.py，并验证保存读回后的值、类型和摘要。
"""

from __future__ import annotations

import base64
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
import json
import math
from typing import Any
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..data.operations import missing_capable

_NULLABLE = {
    **{f"{prefix}{bits}": physical + str(bits)
       for prefix, physical in (("Int", "int"), ("UInt", "uint")) for bits in (8, 16, 32, 64)},
    "boolean": "bool", "Float32": "float32", "Float64": "float64",
}
_UNITS = {"s", "ms", "us", "ns"}


def _encode_zone(zone: tzinfo | None) -> Any:
    """时区保存 IANA 名称或固定偏移的完整秒数和微秒数。"""
    if zone is None:
        return None
    key = getattr(zone, "key", None) or getattr(zone, "zone", None)
    if key is not None:
        return key
    offset = zone.utcoffset(None)
    if offset is None:
        raise ValueError(f"Unsupported native timezone: {zone!r}")
    return [offset.days, offset.seconds, offset.microseconds, zone.tzname(None)]


def _decode_zone(record: Any) -> tzinfo | None:
    """根据 IANA 名称或固定偏移恢复时区。"""
    if record is None:
        return None
    if isinstance(record, str):
        return ZoneInfo(record)
    days, seconds, microseconds, name = record
    offset = timedelta(days=days, seconds=seconds, microseconds=microseconds)
    return timezone(offset) if name is None else timezone(offset, name)


def _numeric_dtype(description: str) -> np.dtype:
    """仅允许定长的数值和时间 dtype，不允许对象、结构体或 pickle 数据。"""
    if not isinstance(description, str) or len(description) > 80:
        raise ValueError("Invalid native NumPy dtype")
    dtype = np.dtype(description)
    if dtype.kind not in "biufcmM" or dtype.hasobject or dtype.subdtype is not None:
        raise ValueError(f"Unsupported native NumPy dtype: {description!r}")
    return dtype


def encode_atom(value: Any, *, _depth: int = 0) -> Any:
    """把标量、元组、列表或字典转换成带类型的 JSON 值，保留各种缺失标记。"""
    if _depth > 64:
        raise ValueError("Native object exceeds maximum nesting depth")
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else ["float", value.hex()]
    if value is pd.NA:
        return ["NA", None]
    if value is pd.NaT:
        return ["NaT", None]
    if isinstance(value, np.str_):
        return ["numpy_string", str(value)]
    if isinstance(value, np.bytes_):
        return ["numpy_bytes", base64.b64encode(value).decode("ascii")]
    if isinstance(value, np.generic):
        dtype = _numeric_dtype(value.dtype.str)
        return ["numpy", [dtype.str, value.tobytes().hex()]]
    if isinstance(value, Decimal):
        return ["decimal", str(value)]
    if isinstance(value, bytes):
        return ["bytes", base64.b64encode(value).decode("ascii")]
    if isinstance(value, complex):
        return ["complex", [value.real.hex(), value.imag.hex()]]
    if isinstance(value, pd.Timestamp):
        return ["timestamp", [int(value.asm8.view("i8")), value.unit, _encode_zone(value.tz)]]
    if isinstance(value, pd.Timedelta):
        return ["duration", [int(value.asm8.view("i8")), value.unit]]
    if isinstance(value, datetime):
        return ["datetime", [value.isoformat(), _encode_zone(value.tzinfo), value.fold]]
    if isinstance(value, date):
        return ["date", value.isoformat()]
    if isinstance(value, time):
        return ["time", [value.replace(tzinfo=None).isoformat(), _encode_zone(value.tzinfo), value.fold]]
    if isinstance(value, timedelta):
        return ["timedelta", [value.days, value.seconds, value.microseconds]]
    if isinstance(value, pd.Period):
        return ["period", [value.ordinal, value.freqstr]]
    if isinstance(value, pd.Interval):
        return ["interval", [encode_atom(value.left, _depth=_depth + 1),
                             encode_atom(value.right, _depth=_depth + 1), value.closed]]
    if type(value) in (list, tuple):
        return [type(value).__name__, [encode_atom(item, _depth=_depth + 1) for item in value]]
    if type(value) is dict:
        return ["dict", [[encode_atom(key, _depth=_depth + 1), encode_atom(item, _depth=_depth + 1)]
                         for key, item in value.items()]]
    raise ValueError(f"Unsupported native value type: {type(value).__qualname__}")


def decode_atom(record: Any, *, _depth: int = 0) -> Any:
    """仅从协议列出的 JSON 类型构造已知值；不反序列化任意 Python 类。"""
    if _depth > 64:
        raise ValueError("Native object exceeds maximum nesting depth")
    if record is None or type(record) in (bool, int, str):
        return record
    if type(record) is float and math.isfinite(record):
        return record
    if not isinstance(record, list) or len(record) != 2:
        raise ValueError("Invalid typed JSON value")
    tag, payload = record
    if tag == "NA" and payload is None:
        return pd.NA
    if tag == "NaT" and payload is None:
        return pd.NaT
    if tag == "float":
        return float.fromhex(payload)
    if tag == "numpy":
        description, encoded = payload
        dtype = _numeric_dtype(description)
        if not isinstance(encoded, str) or len(encoded) != 2 * dtype.itemsize:
            raise ValueError("Invalid native NumPy scalar size")
        return np.frombuffer(bytes.fromhex(encoded), dtype=dtype)[0]
    if tag == "numpy_string" and isinstance(payload, str):
        return np.str_(payload)
    if tag == "numpy_bytes":
        return np.bytes_(base64.b64decode(payload, validate=True))
    if tag == "decimal":
        return Decimal(payload)
    if tag == "bytes":
        return base64.b64decode(payload, validate=True)
    if tag == "complex":
        return complex(float.fromhex(payload[0]), float.fromhex(payload[1]))
    if tag == "timestamp":
        ticks, unit, zone = payload
        return pd.Timestamp(ticks, unit=unit, tz=_decode_zone(zone)).as_unit(unit)
    if tag == "duration":
        ticks, unit = payload
        return pd.Timedelta(ticks, unit=unit).as_unit(unit)
    if tag == "datetime":
        stamp, zone, fold = payload
        result = datetime.fromisoformat(stamp)
        if zone is not None:
            result = result.astimezone(_decode_zone(zone))
        return result.replace(fold=fold)
    if tag == "date":
        return date.fromisoformat(payload)
    if tag == "time":
        return time.fromisoformat(payload[0]).replace(tzinfo=_decode_zone(payload[1]), fold=payload[2])
    if tag == "timedelta":
        return timedelta(*payload)
    if tag == "period":
        return pd.Period(ordinal=payload[0], freq=payload[1])
    if tag == "interval":
        left, right, closed = payload
        return pd.Interval(decode_atom(left, _depth=_depth + 1), decode_atom(right, _depth=_depth + 1), closed)
    if tag in ("list", "tuple") and isinstance(payload, list):
        values = [decode_atom(item, _depth=_depth + 1) for item in payload]
        return values if tag == "list" else tuple(values)
    if tag == "dict" and isinstance(payload, list):
        return {decode_atom(key, _depth=_depth + 1): decode_atom(item, _depth=_depth + 1) for key, item in payload}
    raise ValueError(f"Unknown native value type: {tag!r}")


def _write_array(archive: ZipFile, name: str, array: np.ndarray) -> None:
    """按原始二进制写入一维数组，显式禁用 pickle。"""
    _numeric_dtype(array.dtype.str)
    with archive.open(name, "w", force_zip64=True) as stream:
        np.save(stream, array, allow_pickle=False)


def _read_array(archive: ZipFile, name: str, length: int, description: str | None = None) -> np.ndarray:
    """分配数组前核对 NPY 头、长度、存储类型和 ZIP 成员实际大小。"""
    info = archive.getinfo(name)
    with archive.open(info) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY header version: {version!r}")
        _numeric_dtype(dtype.str)
        if shape != (length,) or (description is not None and dtype != _numeric_dtype(description)):
            raise ValueError(f"Unexpected shape or dtype of native array {name!r}")
        if stream.tell() + length * dtype.itemsize != info.file_size:
            raise ValueError(f"Native array size disagrees with its header: {name!r}")
        stream.seek(0)
        return np.load(stream, allow_pickle=False)


def write_column(archive: ZipFile, prefix: str, values: pd.Series) -> dict[str, Any]:
    """按列写入值和必要的类型参数。列名和行索引由上层表格统一保存。"""
    dtype = values.dtype
    meta: dict[str, Any] = {"length": len(values)}
    if isinstance(dtype, pd.CategoricalDtype):
        categories = values.cat.categories
        category_values = pd.Series(categories.array, dtype=categories.dtype, copy=False)
        meta.update(format="categorical", ordered=dtype.ordered, category_name=encode_atom(categories.name),
                    categories=write_column(archive, f"{prefix}/categories", category_values))
        _write_array(archive, f"{prefix}/codes.npy", values.cat.codes.to_numpy())
    elif isinstance(dtype, pd.DatetimeTZDtype):
        meta.update(format="timezone", zone=_encode_zone(dtype.tz), unit=dtype.unit)
        _write_array(archive, f"{prefix}/values.npy", values.array.asi8)
    elif isinstance(dtype, pd.PeriodDtype):
        meta.update(format="period", dtype=str(dtype))
        _write_array(archive, f"{prefix}/values.npy", values.array.asi8)
    elif isinstance(dtype, pd.IntervalDtype):
        left, right = values.array.left, values.array.right
        meta.update(format="interval", closed=dtype.closed,
                    left=write_column(archive, f"{prefix}/left", pd.Series(left.array, dtype=left.dtype)),
                    right=write_column(archive, f"{prefix}/right", pd.Series(right.array, dtype=right.dtype)))
    elif isinstance(dtype, pd.SparseDtype):
        # NumPy 的稠密整数没有 NaN。用 v1 已支持的可空列保存掩码和精确原码。
        dense = (missing_capable(values) if dtype.subtype.kind in "iub" and pd.isna(dtype.fill_value)
                 else values.sparse.to_dense())
        meta.update(format="sparse", fill=encode_atom(dtype.fill_value),
                    dense=write_column(archive, f"{prefix}/dense", dense))
    elif str(dtype) in _NULLABLE:
        meta.update(format="nullable", dtype=str(dtype))
        _write_array(archive, f"{prefix}/values.npy", values.to_numpy(dtype=_NULLABLE[str(dtype)], na_value=0))
        _write_array(archive, f"{prefix}/missing.npy", values.isna().to_numpy(dtype=bool))
    elif isinstance(dtype, np.dtype) and dtype.kind in "biufcmM":
        meta.update(format="numpy", dtype=dtype.str)
        _write_array(archive, f"{prefix}/values.npy", values.to_numpy())
    elif dtype == np.dtype(object) or isinstance(dtype, pd.StringDtype):
        meta.update(format="object")
        if isinstance(dtype, pd.StringDtype):
            meta.update(format="string", storage=dtype.storage, pandas_na=dtype.na_value is pd.NA)
        records = [encode_atom(value) for value in values]
        archive.writestr(f"{prefix}/values.json", json.dumps(records, ensure_ascii=True, allow_nan=False,
                                                              separators=(",", ":")).encode("utf-8"))
    else:
        raise ValueError(f"Unsupported native column dtype: {dtype!r}")
    return meta


def read_column(archive: ZipFile, prefix: str, metadata: dict[str, Any], *, _depth: int = 0) -> pd.Series:
    """按固定列路径和已验证的类型信息重建 Series，并校验引用的辅助列。"""
    if not isinstance(metadata, dict) or type(metadata.get("length")) is not int or metadata["length"] < 0:
        raise ValueError("Invalid native column length")
    if _depth > 8:
        raise ValueError("Native column type exceeds maximum nesting depth")
    length = metadata["length"]
    kind = metadata.get("format")
    member = f"{prefix}/values.npy"
    if kind == "numpy":
        return pd.Series(_read_array(archive, member, length, metadata["dtype"]))
    if kind == "nullable":
        dtype = metadata["dtype"]
        if dtype not in _NULLABLE:
            raise ValueError(f"Unknown native nullable dtype: {dtype!r}")
        data = _read_array(archive, member, length, _NULLABLE[dtype])
        mask = _read_array(archive, f"{prefix}/missing.npy", length, "bool")
        constructor = (pd.arrays.FloatingArray if dtype.startswith("Float") else
                       pd.arrays.BooleanArray if dtype == "boolean" else pd.arrays.IntegerArray)
        return pd.Series(constructor(data, mask))
    if kind == "timezone":
        unit = metadata["unit"]
        zone = _decode_zone(metadata["zone"])
        if unit not in _UNITS or zone is None:
            raise ValueError("Invalid native timezone metadata")
        ticks = _read_array(archive, member, length, "i8")
        return pd.Series(pd.to_datetime(ticks, unit=unit, utc=True).as_unit(unit).tz_convert(zone))
    if kind == "period":
        descriptor = metadata["dtype"]
        if not isinstance(descriptor, str) or not descriptor.startswith("period[") or not descriptor.endswith("]"):
            raise ValueError("Invalid native period dtype")
        dtype = pd.PeriodDtype(descriptor[7:-1])
        return pd.Series(pd.arrays.PeriodArray(_read_array(archive, member, length, "i8"), dtype=dtype))
    if kind == "categorical":
        codes = _read_array(archive, f"{prefix}/codes.npy", length)
        if codes.dtype.kind != "i" or type(metadata["ordered"]) is not bool:
            raise ValueError("Invalid native categorical codes or ordering")
        categories = read_column(archive, f"{prefix}/categories", metadata["categories"], _depth=_depth + 1)
        labels = pd.Index(categories.array, dtype=categories.dtype, name=decode_atom(metadata["category_name"]),
                          tupleize_cols=False)
        return pd.Series(pd.Categorical.from_codes(codes, labels, ordered=metadata["ordered"]))
    if kind == "interval":
        left = read_column(archive, f"{prefix}/left", metadata["left"], _depth=_depth + 1)
        right = read_column(archive, f"{prefix}/right", metadata["right"], _depth=_depth + 1)
        if not len(left) == len(right) == length:
            raise ValueError("Native interval endpoint lengths differ")
        return pd.Series(pd.arrays.IntervalArray.from_arrays(left.array, right.array, closed=metadata["closed"]))
    if kind == "sparse":
        dense = read_column(archive, f"{prefix}/dense", metadata["dense"], _depth=_depth + 1)
        if len(dense) != length:
            raise ValueError("Native sparse column length mismatch")
        fill = decode_atom(metadata["fill"])
        if str(dense.dtype) in _NULLABLE:
            dtype = pd.SparseDtype(dense.dtype.numpy_dtype, fill)
            return pd.Series(pd.arrays.SparseArray(dense.to_numpy(dtype=object), dtype=dtype))
        return pd.Series(pd.arrays.SparseArray(dense, fill_value=fill))
    if kind in ("string", "object"):
        with archive.open(f"{prefix}/values.json") as stream:
            records = json.load(stream)
        if not isinstance(records, list) or len(records) != length:
            raise ValueError("Native JSON column length mismatch")
        values = [decode_atom(record) for record in records]
        if kind == "object":
            return pd.Series(values, dtype=object)
        if metadata["storage"] not in ("python", "pyarrow") or type(metadata["pandas_na"]) is not bool:
            raise ValueError("Invalid native string dtype")
        if any(value is not None and value is not pd.NA and not isinstance(value, str)
               and not (type(value) is float and math.isnan(value)) for value in values):
            raise ValueError("Invalid native string value")
        return pd.Series(values, dtype=pd.StringDtype(storage=metadata["storage"],
                                                     na_value=pd.NA if metadata["pandas_na"] else np.nan))
    raise ValueError(f"Unsupported native column format: {kind!r}")
