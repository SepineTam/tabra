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
from pandas.io.stata import StataReader

from ..dataset import Dataset
from .base import IOBase, uncompressed_path


class StataIO(IOBase):
    """读取与写出 Stata 数据文件，变量说明和值标签随数据传递。"""

    def load_data(self, path: Path, **options: Any) -> Dataset:
        """读入原始数值和标签，Stata 扩展缺失值与普通缺失值统一处理。"""
        if options.get("index_col") is not None or options.get("chunksize") is not None:
            raise ValueError("StataIO loads variables as columns in a single Dataset")
        if options.get("convert_categoricals") or options.get("convert_missing"):
            raise ValueError("StataIO preserves raw codes and normalizes Stata missing values")
        options.update(convert_categoricals=False, convert_missing=False)
        integer_types = {"b": "Int8", "h": "Int16", "l": "Int32"}
        with StataReader(path, **options) as reader:
            frame = reader.read()
            labels = {name: text for name, text in reader.variable_labels().items() if text}
            label_sets = reader.value_labels()
            value_labels = {}
            # pandas 公开标签表，变量与标签表的对应关系则记录在文件头。
            for name, label_set, storage in zip(frame.columns, reader._lbllist, reader._typlist, strict=True):
                if label_set in label_sets:
                    value_labels[name] = label_sets[label_set]
                column = frame[name]
                if storage in integer_types and is_float_dtype(column.dtype):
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
        for metadata in data.variables:
            name = metadata.name
            if metadata.label:
                labels[name] = metadata.label
            if metadata.value_label_mask:
                for code in metadata.value_label_mask:
                    if not isinstance(code, Integral) or not -(2**31) <= int(code) < 2**31:
                        raise ValueError(f"Stata value label codes for {name!r} must be signed 32-bit integers")
                value_labels[name] = metadata.value_label_mask
            frame[name] = self._prepare_column(frame[name])

        options.setdefault("version", None)
        options.setdefault("write_index", False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", (InvalidColumnName, PossiblePrecisionLoss, ValueLabelTypeMismatch))
            try:
                frame.to_stata(path, variable_labels=labels, value_labels=value_labels, **options)
            except (InvalidColumnName, PossiblePrecisionLoss, ValueLabelTypeMismatch) as error:
                raise ValueError(str(error)) from error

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
