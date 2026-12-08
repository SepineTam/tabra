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
    if kind not in ("number", "boolean", "null"):
        raise TypeError(f"Expected a numeric function argument, got {kind}")
    raw = values.to_numpy(dtype=object, na_value=np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        try:
            numbers = raw.astype(np.float64)
        except OverflowError:
            # 任意长整数转 float 可能抛错；经 Decimal 转换只让该数饱和为对应符号的无穷。
            numbers = np.fromiter((float(Decimal(v)) if isinstance(v, int) else float(v) for v in raw), dtype=float)
        result = function(numbers)
        if function in (np.log, np.log10, np.sqrt):
            # 转成 float 后可能先溢出或下溢，但原数的对数或平方根仍在可表示范围内。
            edges = np.flatnonzero((np.abs(numbers) < np.finfo(float).tiny) | np.isposinf(numbers))
            for pos in edges:
                value = raw[pos]
                if value < 0:
                    result[pos] = np.nan
                elif value > 0 and isinstance(value, (int, Decimal)):
                    exact = Decimal(value)
                    if function is np.sqrt:
                        result[pos] = float(exact.sqrt())
                    elif function is np.log10:
                        result[pos] = float(exact.log10())
                    else:
                        result[pos] = float(exact.ln())
                elif value > 0 and isinstance(value, np.floating):
                    result[pos] = function(value)
    result[~np.isfinite(result)] = np.nan
    return pd.Series(result, index=values.index)


def decimal_arithmetic(left: Decimal, right: Decimal, method: str) -> Decimal:
    """保留十进制数有效位；整除、取余按向下取整，非终止商使用工作精度。"""
    operation = getattr(operator, method)
    if method == "pow" and right == 0:
        return Decimal(1)
    if not left.is_finite() or not right.is_finite():
        return operation(left, right)
    a, b = left.as_tuple(), right.as_tuple()
    if method in {"add", "sub", "floordiv", "mod"}:
        digits = max(left.adjusted(), right.adjusted()) - min(a.exponent, b.exponent) + 2
    elif method == "mul":
        digits = len(a.digits) + len(b.digits)
    elif method == "pow" and right > 0 and right == right.to_integral_value() and left.copy_abs() not in (0, 1):
        digits = len(a.digits) * int(right)
    else:
        digits = max(len(a.digits), len(b.digits)) + 2
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, digits)
        if method in {"floordiv", "mod"}:
            quotient, remainder = divmod(left, right)
            if remainder and (remainder < 0) != (right < 0):
                quotient -= 1
                remainder += right
            return quotient if method == "floordiv" else remainder
        return operation(left, right)


def unary_values(values: pd.Series, *, negative: bool) -> pd.Series:
    """一元算术把布尔值解释为 0/1；Decimal 改符号时保留全部有效位。"""
    original = values.dropna()
    if pd.api.types.infer_dtype(original) == "boolean":
        original = original.astype("int8").astype(object)
    if not negative:
        return original.reindex(values.index)
    if pd.api.types.infer_dtype(original) in {"integer", "floating"}:
        return (-original).reindex(values.index)
    transformed = [value.copy_negate() if isinstance(value, Decimal) else -value for value in original]
    return pd.Series(transformed, index=original.index, dtype=object).reindex(values.index)


def wide_integer_divide(left: int, right: int) -> int | float | Decimal:
    """正常返回真除结果；若舍入到相邻整数或溢出，恢复准确的整数或 Decimal 商。"""
    whole, remainder = divmod(left, right)
    try:
        approx = left / right
    except OverflowError:
        approx = None
    if not remainder:
        return approx if approx == whole else whole
    if approx is not None and whole < approx < whole + 1:
        return approx
    numerator = Decimal(left)
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, numerator.adjusted() + 2)
        return numerator / Decimal(right)


def arithmetic_values(left: pd.Series, right: pd.Series, method: str) -> pd.Series:
    """逐行计算实数算术。整数使用 Python 精度，零除、非实数及浮点溢出在该行置缺。"""
    valid = left.notna() & right.notna()
    if method in {"truediv", "floordiv", "mod"}:
        valid &= right.ne(0)
    first, second = left[valid], right[valid]
    operation = getattr(operator, method)
    name = left.name if left.name == right.name else None
    left_kind = pd.api.types.infer_dtype(first, skipna=False)
    right_kind = pd.api.types.infer_dtype(second, skipna=False)
    kinds = {left_kind, right_kind}
    if kinds == {"integer"} and method in {"add", "sub", "mul", "floordiv", "mod"}:
        # 两列已装箱为 Python 整数，逐元素运算不会发生定宽整数回绕。
        return operation(first, second).reindex(left.index)
    if kinds <= {"integer", "floating"} and ("floating" in kinds or method == "truediv"):
        # longdouble 精度高于双精度的平台上，由 NumPy 按真实标量推断共同浮点宽度。
        extended = np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant
        a_array = np.asarray(first.tolist()) if left_kind == "integer" or extended else first.to_numpy(dtype=float)
        b_array = np.asarray(second.tolist()) if right_kind == "integer" or extended else second.to_numpy(dtype=float)
        fast = a_array.dtype.kind in "iuf" and b_array.dtype.kind in "iuf"
        for array, kind in ((a_array, left_kind), (b_array, right_kind)):
            if kind == "integer" and (array.dtype.kind not in "iu" or
                                      int(array.min()) < -(2**53) or int(array.max()) > 2**53):
                fast = False
        if fast:
            with np.errstate(all="ignore"):
                calculated = operation(a_array, b_array)
            calculated[~np.isfinite(calculated)] = np.nan
            return pd.Series(calculated.astype(object), index=first.index, name=name, dtype=object).reindex(left.index)
    output = []
    for a, b in zip(first, second, strict=True):
        try:
            wide_mixed = (isinstance(a, int) and abs(a) > 2**53 and isinstance(b, (float, np.floating))) or (
                isinstance(b, int) and abs(b) > 2**53 and isinstance(a, (float, np.floating)))
            if isinstance(a, Decimal) or isinstance(b, Decimal) or wide_mixed:
                value = decimal_arithmetic(Decimal(a), Decimal(b), method)
            elif method == "truediv" and isinstance(a, int) and isinstance(b, int) and (
                abs(a) > 2**53 or abs(b) > 2**53
            ):
                value = wide_integer_divide(a, b)
            elif method == "pow" and b == 0:
                value = 1
            else:
                value = operation(a, b)
        except (ArithmeticError, ValueError):
            value = np.nan
        if isinstance(value, complex) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            value = np.nan
        elif isinstance(value, Decimal) and not value.is_finite():
            value = np.nan
        output.append(value)
    return pd.Series(output, index=first.index, name=name, dtype=object).reindex(left.index)
