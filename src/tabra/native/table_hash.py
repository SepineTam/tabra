#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/native/table_hash.py

"""未发布的原生协议 v1 的主表内容哈希。

SHA-256 的输入从 ASCII 的 tabra.table-sha256-v1 和一个零字节开始。接着
写 [行数, 列数]，再按列位置依次写各列的单元格，每列按行号从小到大。
每项值先编码为紧凑 ASCII JSON，再加八字节无符号大端长度前缀；不依赖
ZIP 排列、时间戳或文件名。JSON 数组的标签和字段顺序由 _atom 定义。

哈希只比较上述形状与内容。列名、行列轴、匹配键设置、存储位宽、标签、
研究说明和未使用的类别均不写入。若原 pandas 行索引已作为普通变量导入，
该列的值与其他数据列一样参与计算。缺失统一为 null，布尔值使用 true 或
false，文本保持文本。实数按精确的最简分数编码，所以整数 1、浮点数 1.0
与十进制 1.00 等价；数值精度转换若确实改变了值，摘要也会变。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import datetime, timedelta
from decimal import Decimal
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pandas.api.types import is_scalar

from .columns import encode_atom

if TYPE_CHECKING:
    from ..data.dataset import Dataset


_JSON_ENCODER = json.JSONEncoder(ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
_ATTOSECONDS = {
    "W": 604800 * 10**18, "D": 86400 * 10**18, "h": 3600 * 10**18, "m": 60 * 10**18,
    "s": 10**18, "ms": 10**15, "us": 10**12, "ns": 10**9, "ps": 10**6, "fs": 10**3, "as": 1,
}


def _number(value: Real | Decimal) -> list[str]:
    """以最简分数的十六进制分子、分母表示实数，单独编码正负无穷。"""
    if isinstance(value, Integral):
        return ["number", format(int(value), "x"), "1"]
    if value == float("inf"):
        return ["number", "+inf"]
    if value == float("-inf"):
        return ["number", "-inf"]
    numerator, denominator = value.as_integer_ratio()
    return ["number", format(numerator, "x"), format(denominator, "x")]


def _time_ticks(value: np.datetime64 | np.timedelta64, tag: str) -> list[str]:
    """用 Python 整数表示时间刻度，换单位不丢精度；日历时长单独按月计。"""
    unit, step = np.datetime_data(value.dtype)
    count = int(value.view("i8")) * step
    if unit in {"Y", "M"}:
        months = count * (12 if unit == "Y" else 1)
        if isinstance(value, np.datetime64):
            day = value.astype("datetime64[D]")
            if day.astype(value.dtype) == value:
                return _time_ticks(day, tag)
        return [tag + "-months", format(months, "x")]
    if unit == "generic":
        return [tag + "-unitless", format(count, "x")]
    return [tag, format(count * _ATTOSECONDS[unit], "x")]


def _atom(value: Any, depth: int = 0) -> Any:
    """规范化一个实际值；容器递归处理，字典按编码后的键值对稳定排序。"""
    if depth > 64:
        raise ValueError("Table hash value exceeds maximum nesting depth")
    if type(value) in (tuple, list):
        return [type(value).__name__, [_atom(item, depth + 1) for item in value]]
    if type(value) is dict:
        pairs = [[_atom(key, depth + 1), _atom(item, depth + 1)] for key, item in value.items()]
        return ["dict", sorted(pairs, key=_JSON_ENCODER.encode)]
    if isinstance(value, Decimal) and value.is_nan():
        return None
    if is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, pd.Timedelta):
        return _time_ticks(value.asm8, "duration")
    if isinstance(value, np.timedelta64):
        return _time_ticks(value, "duration")
    if isinstance(value, timedelta):
        seconds = value.days * 86400 + value.seconds
        attoseconds = seconds * _ATTOSECONDS["s"] + value.microseconds * _ATTOSECONDS["us"]
        return ["duration", format(attoseconds, "x")]
    if isinstance(value, np.datetime64):
        return _time_ticks(value, "datetime")
    if isinstance(value, datetime):
        timestamp = pd.Timestamp(value)
        return _time_ticks(timestamp.asm8, "datetime" if timestamp.tz is None else "instant")
    if isinstance(value, (Real, Decimal)):
        return _number(value)
    if isinstance(value, (complex, np.complexfloating)):
        if value.imag == 0:
            return _number(value.real)
        return ["complex", _number(value.real), _number(value.imag)]
    if isinstance(value, (str, np.str_)):
        return str(value)
    if isinstance(value, (bytes, np.bytes_)):
        return encode_atom(bytes(value))
    if isinstance(value, pd.Interval):
        return ["interval", [_atom(value.left, depth + 1), _atom(value.right, depth + 1), value.closed]]
    return encode_atom(value)


def _calculate(shape: tuple[int, int], series: Iterable[pd.Series]) -> str:
    """逐列散列形状与各位置的值，避免生成整表的文本或二进制副本。"""
    digest = hashlib.sha256(b"tabra.table-sha256-v1\0")

    def record(content: Any) -> None:
        """为每项内容记录固定长度前缀，保证单元格边界清晰。"""
        payload = _JSON_ENCODER.encode(content).encode("ascii")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    record(shape)
    for values in series:
        for value in values.array:
            record(_atom(value))
    return digest.hexdigest()


def frame_table_hash(frame: pd.DataFrame) -> str:
    """只对给定 DataFrame 中实际存在的单元格进行内容哈希，忽略 pandas 行列轴。"""
    return _calculate(frame.shape, (values for _, values in frame.items()))


def table_hash(dataset: Dataset) -> str:
    """不复制表，按当前行数和变量排列顺序计算主表内容哈希。"""
    table = dataset._table
    return _calculate(dataset.frames, (variable.values for variable in table._variables))
