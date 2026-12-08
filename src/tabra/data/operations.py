#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/operations.py

import operator
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd


def sparse_values(values: pd.Series) -> pd.Series:
    """稀疏列直接从原值构造 object Series，保留填充值和不能用双精度表示的整数。"""
    if isinstance(values.dtype, pd.SparseDtype):
        if values.dtype.subtype.kind in "mM":
            # NumPy 将纳秒时间直接转换为 object 时会给出整数刻度。
            return values.sparse.to_dense().astype(object)
        return pd.Series(values.to_numpy(dtype=object), index=values.index, name=values.name, dtype=object)
    return values


def missing_capable(values: pd.Series) -> pd.Series:
    """为普通整数或布尔列选择同位宽的可空类型，其余列使用自己的缺失表示。"""
    dtype = values.dtype
    if isinstance(dtype, pd.SparseDtype) and dtype.subtype.kind in "iub":
        # 直接给稀疏整数列填 NaN 会转为 float64，可能舍入未选中的大整数。
        dtype = dtype.subtype
        values = sparse_values(values)
    if isinstance(dtype, np.dtype) and dtype.kind in "iu":
        prefix = "Int" if dtype.kind == "i" else "UInt"
        return values.astype(f"{prefix}{dtype.itemsize * 8}")
    return values.astype("boolean") if dtype == np.dtype("bool") else values


def apply_numeric_function(values: pd.Series, kind: str, function: np.ufunc) -> pd.Series:
    """逐行计算实数函数；对数无定义或结果溢出时，该行保留为缺失。"""
    if kind not in ("number", "null"):
        raise TypeError(f"Expected a numeric function argument, got {kind}")
    raw = values.to_numpy(dtype=object, na_value=np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        try:
            numbers = raw.astype(np.float64)
        except OverflowError:
            # 任意长整数转 float 可能抛错；经 Decimal 转换只让该数饱和为对应符号的无穷。
            numbers = np.fromiter((float(Decimal(v)) if isinstance(v, int) else float(v) for v in raw), dtype=float)
        result = function(numbers)
        if function is np.log:
            # 极大整数和极小的正 Decimal 自身可能超出双精度，其对数通常仍可表示。
            edges = np.flatnonzero((numbers < np.finfo(float).tiny) | np.isposinf(numbers))
            for pos in edges[raw[edges] > 0]:
                value = raw[pos]
                if isinstance(value, (int, Decimal)):
                    result[pos] = float(Decimal(value).ln())
                elif isinstance(value, np.floating):
                    result[pos] = np.log(value)
    result[~np.isfinite(result)] = np.nan
    return pd.Series(result, index=values.index)


def real_power(base: object, exponent: object) -> object:
    """计算一个实数幂。整数幂保留精度，零的负次幂、非实数及溢出结果记缺失。"""
    if isinstance(base, Decimal) and isinstance(exponent, (float, np.floating)):
        exponent = Decimal.from_float(float(exponent))
    elif isinstance(exponent, Decimal) and isinstance(base, (float, np.floating)):
        base = Decimal.from_float(float(base))
    if exponent == 0:
        return 1
    try:
        value = base ** exponent
    except (ValueError, ArithmeticError):
        return np.nan
    if isinstance(value, complex) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return np.nan
    if isinstance(value, Decimal) and not value.is_finite():
        return np.nan
    return value


def arithmetic_values(left: pd.Series, right: pd.Series, method: str) -> pd.Series:
    """按行做算术，跳过缺失和零除；整数幂在 Python 整数上计算，避免窄位宽回绕。"""
    valid = left.notna() & right.notna()
    if method == "truediv":
        valid &= right.ne(0)
    first, second = left[valid], right[valid]
    if method == "pow":
        powers = [real_power(a, b) for a, b in zip(first, second, strict=True)]
        return pd.Series(powers, index=first.index, dtype=object).reindex(left.index)
    try:
        calculated = getattr(first, method)(second)
    except TypeError:
        # Python 禁止 float 与 Decimal 直接运算。只为混合的那一对转换浮点数。
        operation = getattr(operator, method)
        paired = []
        for a, b in zip(first, second, strict=True):
            if isinstance(a, Decimal) and isinstance(b, (float, np.floating)):
                b = Decimal.from_float(float(b))
            elif isinstance(b, Decimal) and isinstance(a, (float, np.floating)):
                a = Decimal.from_float(float(a))
            paired.append(operation(a, b))
        calculated = pd.Series(paired, index=first.index, dtype=object)
    return calculated.astype(object).reindex(left.index)
