#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/dta.py

import warnings
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_float_dtype, is_integer_dtype
from pandas.errors import InvalidColumnName, PossiblePrecisionLoss, ValueLabelTypeMismatch
from pandas.io.stata import StataReader, StataWriter, StataWriter117, StataWriterUTF8

from ..dataset import Dataset
from .base import IOBase, uncompressed_path


# Stata 年度直接使用公历年，季度和月份从 1960 年开始计数。pandas 的序数从 1970 年开始。
_PERIOD_FORMATS = {"ty": ("Y-DEC", 1970), "tq": ("Q-DEC", 40), "tm": ("M", 120)}
_PERIOD_ENCODINGS = {freq: ("%" + fmt, offset) for fmt, (freq, offset) in _PERIOD_FORMATS.items()}


class StataIO(IOBase):
    """读取与写出 Stata 数据文件，变量说明和值标签随数据传递。"""

    def load_data(self, path: Path, **options: Any) -> Dataset:
        """恢复标签和日历期间；convert_dates=False 读取 Stata 原始数值编码。"""
        if options.get("index_col") is not None or options.get("chunksize") is not None:
            raise ValueError("StataIO loads variables as columns in a single Dataset")
        if options.get("convert_categoricals") or options.get("convert_missing"):
            raise ValueError("StataIO preserves raw codes and normalizes Stata missing values")
        options.update(convert_categoricals=False, convert_missing=False)
        integer_types = {"b": "Int8", "h": "Int16", "l": "Int32"}
        with StataReader(path, **options) as reader:
            labels = {name: text for name, text in reader.variable_labels().items() if text}
            periods = {}
            if options.get("convert_dates", True):
                # 先读取期间的原始编码。pandas 直接用 Stata byte 换算起点会溢出。
                for position, (name, fmt) in enumerate(zip(reader._varlist, reader._fmtlist, strict=True)):
                    period = _PERIOD_FORMATS.get(fmt.removeprefix("%")[:2])
                    if period is not None:
                        periods[name] = period
                        reader._fmtlist[position] = "%9.0g"
            frame = reader.read()
            label_sets = reader.value_labels()
            value_labels = {}
            # pandas 公开标签表，变量与标签表的对应关系则记录在文件头。
            for name, label_set, storage in zip(frame.columns, reader._lbllist, reader._typlist, strict=True):
                if label_set in label_sets:
                    value_labels[name] = label_sets[label_set]
                column = frame[name]
                if name in periods:
                    freq, offset = periods[name]
                    ordinals = column.astype("Int64") - offset
                    frame[name] = pd.PeriodIndex.from_ordinals(
                        ordinals.to_numpy(dtype="int64", na_value=pd.NaT.value), freq=freq
                    )
                    if name in value_labels:
                        value_labels[name] = {
                            pd.Period(ordinal=int(code) - offset, freq=freq): text
                            for code, text in value_labels[name].items()
                        }
                elif storage in integer_types and is_float_dtype(column.dtype):
                    frame[name] = column.astype(integer_types[storage])
                elif isinstance(storage, int) or storage == "Q":
                    frame[name] = column.mask(column.eq(""), pd.NA)
        dataset = Dataset.from_pandas(frame, variable_labels=labels, value_labels=value_labels)
        dataset.name = uncompressed_path(path).stem
        return dataset

    def _write(self, path: Path, data: Dataset, **options: Any) -> None:
        """将原值、变量标签和值标签写到指定路径。默认使用 Unicode 格式且省略行索引。"""
        frame = data.to_pandas()
        if not len(frame.columns) or not frame.columns.is_unique or not all(
            isinstance(name, str) for name in frame.columns
        ):
            raise ValueError("Stata export requires at least one column and unique string variable names")

        labels = {}
        value_labels = {}
        periods = {}
        for metadata in data.variables:
            name = metadata.name
            if metadata.label:
                labels[name] = metadata.label
            codes = metadata.value_label_mask
            column = frame[name]
            if isinstance(column.dtype, pd.PeriodDtype):
                freq = pd.Period(ordinal=0, freq=column.dtype.freq).freqstr
                if freq not in _PERIOD_ENCODINGS:
                    raise ValueError(f"Unsupported Stata period frequency {freq!r} for {name!r}")
                periods[name], offset = _PERIOD_ENCODINGS[freq]
                # 用数值列写入可同时绑定值标签及 Stata 的 %ty、%tq、%tm 显示格式。
                ordinal = pd.Series(column.array.asi8, index=column.index, dtype="Int64")
                column = ordinal.mask(column.isna()) + offset
                if codes:
                    if any(not isinstance(code, pd.Period) or code.freqstr != freq for code in codes):
                        raise ValueError(f"Stata labels for {name!r} must use periods of frequency {freq!r}")
                    codes = {code.ordinal + offset: text for code, text in codes.items()}
            if codes:
                for code in codes:
                    if not isinstance(code, Integral) or not -(2**31) <= int(code) < 2**31:
                        raise ValueError(f"Stata value label codes for {name!r} must be signed 32-bit integers")
                value_labels[name] = codes
            frame[name] = self._prepare_column(column)

        options.setdefault("version", None)
        options.setdefault("write_index", False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", (InvalidColumnName, PossiblePrecisionLoss, ValueLabelTypeMismatch))
            try:
                options = dict(variable_labels=labels, value_labels=value_labels, **options)
                if periods:
                    self._write_periods(frame, path, periods, options)
                else:
                    frame.to_stata(path, **options)
            except (InvalidColumnName, PossiblePrecisionLoss, ValueLabelTypeMismatch) as error:
                raise ValueError(str(error)) from error

    @staticmethod
    def _write_periods(frame: pd.DataFrame, path: Path, periods: dict[str, str], options: dict[str, Any]) -> None:
        """使用 pandas 写入器把期间的 Stata 格式配给已编码的数值列。"""
        version = options.pop("version")
        if version not in (None, 114, 117, 118, 119):
            raise ValueError(f"Unsupported Stata version {version!r}")
        convert = dict(options.pop("convert_dates", None) or {})
        for key, fmt in list(convert.items()):
            name = frame.columns[key] if isinstance(key, int) else key
            if name in periods:
                if fmt.lstrip("%") != periods[name].lstrip("%"):
                    raise ValueError(f"convert_dates conflicts with the period frequency of {name!r}")
                del convert[key]
        if version == 114:
            if options.pop("convert_strl", None) is not None:
                raise ValueError("strl is not supported in Stata format 114")
            writer = StataWriter(path, frame, convert_dates=convert, **options)
        elif version == 117:
            writer = StataWriter117(path, frame, convert_dates=convert, **options)
        else:
            writer = StataWriterUTF8(path, frame, convert_dates=convert, version=version, **options)
        for name, fmt in periods.items():
            writer.fmtlist[writer.varlist.index(name)] = fmt
        writer.write_file()

    @staticmethod
    def _prepare_column(column: pd.Series) -> pd.Series:
        """处理 Stata 的空字符串与 long 范围，拒绝无法精确保存的整数。"""
        dtype = column.dtype
        if isinstance(dtype, pd.StringDtype):
            return column.fillna("").astype(object)
        if is_integer_dtype(dtype) and dtype.itemsize >= 4:
            valid = column.dropna()
            if not valid.empty and (int(valid.min()) < -2147483647 or int(valid.max()) > 2147483620):
                # Stata long 的高位数值留给缺失编码，超出有效范围的整数需要用 double 保存。
                if any(int(float(value)) != int(value) for value in valid):
                    raise ValueError(f"Integer values in {column.name!r} cannot be represented exactly in Stata")
                return column.astype("float64")
        elif is_float_dtype(dtype) and dtype.itemsize <= 4:
            # Stata float 的有效范围小于 IEEE 单精度，两端超出的有限值都可用 double 表示。
            if column.abs().gt(np.finfo(np.float32).max / 2).any():
                return column.astype("float64")
            if dtype.itemsize < 4:
                return column.astype("float32")
        elif is_datetime64_any_dtype(dtype) and column.dt.tz is None:
            beyond_milliseconds = (column.dt.microsecond % 1000 != 0) | (column.dt.nanosecond != 0)
            if (column.notna() & beyond_milliseconds).any():
                raise ValueError(f"Dates in {column.name!r} exceed Stata's millisecond precision")
        return column
