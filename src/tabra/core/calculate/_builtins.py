#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/_builtins.py

"""随 Tabra 加载的函数及其独立 pandas 转写所需的实现。"""

from collections.abc import Callable
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from math import ceil, floor, fsum, inf
from statistics import stdev, variance

import numpy as np
import pandas as pd

from ...data.operations import apply_numeric_function
from ...data.summary import column_mean, decimal_precision, numeric_mean, numeric_sample, sample_dispersion
from ._values import _prepare_column, result_series, scalar_value
from .registry import FunctionKind, SeriesFunction, function


def natural_log(values: pd.Series) -> pd.Series:
    """逐行取自然对数，非正数及缺失得到缺失。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.log)


def exponential(values: pd.Series) -> pd.Series:
    """逐行计算 e 的幂，溢出的行得到缺失。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.exp)


def common_log(values: pd.Series) -> pd.Series:
    """取以十为底的对数。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.log10)


def square_root(values: pd.Series) -> pd.Series:
    """逐行取实数平方根，负数记缺失。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.sqrt)


def sine(values: pd.Series) -> pd.Series:
    """逐行计算弧度值的正弦，缺失和无穷输入置缺。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.sin)


def cosine(values: pd.Series) -> pd.Series:
    """逐行计算弧度值的余弦。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.cos)


def exact_unary(values: pd.Series, operation: Callable) -> pd.Series:
    """按原值取绝对值或整数边界，避免先转浮点损失大整数精度。"""
    numbers, kind = _prepare_column(values)
    if kind not in {"number", "boolean", "null"}:
        raise TypeError(f"Expected a numeric function argument, got {kind}")
    output = []
    for value in numbers:
        if pd.isna(value) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
            output.append(pd.NA)
        elif isinstance(value, Decimal) and not value.is_finite():
            output.append(pd.NA)
        elif isinstance(value, (bool, np.bool_)):
            output.append(operation(int(value)))
        elif operation is abs and isinstance(value, Decimal):
            output.append(value.copy_abs())
        else:
            output.append(operation(value))
    return result_series(pd.Series(output, index=values.index, dtype=object), "number")


def absolute(values: pd.Series) -> pd.Series:
    """对每一行取绝对值。"""
    return exact_unary(values, abs)


def round_down(values: pd.Series) -> pd.Series:
    """向负无穷方向取整。"""
    return exact_unary(values, floor)


def round_up(values: pd.Series) -> pd.Series:
    """向正无穷方向取整。"""
    return exact_unary(values, ceil)


def column_total(values: pd.Series) -> object:
    """对非缺失值求和。空样本的和为零，整数求和不受存储位宽限制。"""
    numbers = numeric_sample(values)
    if all(isinstance(value, int) for value in numbers):
        return sum(numbers)
    low, high = min(numbers), max(numbers)
    if low == -inf or high == inf:
        return None if low == -inf and high == inf else (low if low == -inf else high)
    if isinstance(numbers[0], Decimal):
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, decimal_precision(numbers))
            return sum(numbers)
    try:
        return fsum(numbers)
    except OverflowError:
        # 正负巨数相消时，精确累加可恢复中间溢出后仍有限的和。
        exact = sum(map(Fraction, numbers))
        try:
            return float(exact)
        except OverflowError:
            return None


def column_minimum(values: pd.Series) -> object:
    """返回最小非缺失实数，空样本返回缺失。"""
    return min(numeric_sample(values), default=None)


def column_maximum(values: pd.Series) -> object:
    """返回最大非缺失实数，空样本返回缺失。"""
    return max(numeric_sample(values), default=None)


def column_median(values: pd.Series) -> object:
    """按有效样本求中位数。偶数个观测的中点沿用均值的大整数精度规则。"""
    numbers = sorted(numeric_sample(values))
    if not numbers:
        return None
    middle = len(numbers) // 2
    if len(numbers) % 2:
        return numbers[middle]
    a, b = numbers[middle - 1:middle + 1]
    return numeric_mean([a, b], a, b, integral=isinstance(a, int) and isinstance(b, int))


def column_sd(values: pd.Series) -> object:
    """返回非缺失样本的标准差。"""
    return sample_dispersion(numeric_sample(values), stdev)


def column_variance(values: pd.Series) -> object:
    """返回非缺失样本的方差。"""
    return sample_dispersion(numeric_sample(values), variance)


def column_count(values: pd.Series) -> int:
    """统计任何类型列中的非缺失值。"""
    return int(values.count())


def round_column(values: pd.Series, ndigits: int = 0) -> pd.Series:
    """按 Python 小数位数四舍六入五成双；负位数用于十位、百位等。"""
    if isinstance(ndigits, (bool, np.bool_)) or not isinstance(ndigits, (int, np.integer)):
        raise TypeError("round() requires an integer number of decimal places")
    digits = int(ndigits)

    def rounded(value):
        """避免 Decimal 默认精度和 NumPy 整数位宽丢掉低位。"""
        if isinstance(value, Decimal):
            if value.as_tuple().exponent >= -digits:
                return value
            if value.adjusted() < -digits - 1:
                return Decimal(0).copy_sign(value)
            with localcontext() as ctx:
                ctx.rounding = ROUND_HALF_EVEN
                ctx.prec = max(ctx.prec, len(value.as_tuple().digits) + 1)
                return round(value, digits)
        return round(value, digits)

    return exact_unary(values, rounded)


def column_rank(values: pd.Series) -> pd.Series:
    """给非缺失实数按升序排名，名次从 1 开始，并列取平均名次。"""
    valid = values.notna()
    sample = numeric_sample(values)
    # 先把精确的原值编码为有序整数，以免相邻大整数在排名前被舍入成并列。
    order = {value: i for i, value in enumerate(sorted(set(sample)))}
    codes = pd.Series([order[value] for value in sample], index=values.index[valid], dtype="int64")
    return codes.rank(method="average").reindex(values.index).astype("Float64")


PORTABLE_HELPERS: dict[str, tuple[Callable, ...]] = {}


def _preset(
    name: str, kind: FunctionKind, implementation: SeriesFunction,
    dependencies: tuple[Callable, ...], aliases: tuple[str, ...] = (),
) -> None:
    """使用公共注册规则登记内置函数，并列出独立导出时需要附带的源码。"""
    function(name=name, kind=kind, aliases=aliases)(implementation)
    PORTABLE_HELPERS[name] = (*dependencies, implementation)


_numeric_helpers = (scalar_value, _prepare_column, apply_numeric_function)
_preset("ln", "elementwise", natural_log, _numeric_helpers, aliases=("log",))
_preset("exp", "elementwise", exponential, _numeric_helpers)
_preset("mean", "aggregate", column_mean, (numeric_sample, decimal_precision, numeric_mean))

_preset("log10", "elementwise", common_log, _numeric_helpers)
_preset("sqrt", "elementwise", square_root, _numeric_helpers)
_exact_helpers = (scalar_value, _prepare_column, result_series, exact_unary)
_preset("abs", "elementwise", absolute, _exact_helpers)
_preset("floor", "elementwise", round_down, _exact_helpers)
_preset("ceil", "elementwise", round_up, _exact_helpers)
_preset("sum", "aggregate", column_total, (numeric_sample, decimal_precision), aliases=("total",))
_preset("min", "aggregate", column_minimum, (numeric_sample,))
_preset("max", "aggregate", column_maximum, (numeric_sample,))
_preset("median", "aggregate", column_median, (numeric_sample, decimal_precision, numeric_mean))
_preset("sd", "aggregate", column_sd, (numeric_sample, sample_dispersion), aliases=("std",))
_preset("variance", "aggregate", column_variance, (numeric_sample, sample_dispersion))
_preset("count", "aggregate", column_count, ())
_preset("rank", "elementwise", column_rank, (numeric_sample,))
_preset("round", "elementwise", round_column, _exact_helpers)
_preset("sin", "elementwise", sine, _numeric_helpers)
_preset("cos", "elementwise", cosine, _numeric_helpers)
