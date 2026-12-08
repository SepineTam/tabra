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
from decimal import Decimal, localcontext
from fractions import Fraction
from math import fsum, inf

import numpy as np
import pandas as pd

from ...data.operations import apply_numeric_function
from ...data.summary import column_mean, decimal_precision, numeric_mean, numeric_sample
from ...data.types import is_boolean_variable
from ._values import _prepare_column, scalar_value
from .registry import FunctionKind, SeriesFunction, function


def natural_log(values: pd.Series) -> pd.Series:
    """逐行取自然对数，非正数及缺失得到缺失。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.log)


def exponential(values: pd.Series) -> pd.Series:
    """逐行计算 e 的幂，溢出的行得到缺失。"""
    numbers, kind = _prepare_column(values)
    return apply_numeric_function(numbers, kind, np.exp)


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


PORTABLE_HELPERS: dict[str, tuple[Callable, ...]] = {}


def _preset(
    name: str, kind: FunctionKind, implementation: SeriesFunction,
    dependencies: tuple[Callable, ...], aliases: tuple[str, ...] = (),
) -> None:
    """使用公共注册规则登记内置函数，并列出独立导出时需要附带的源码。"""
    function(name=name, kind=kind, aliases=aliases)(implementation)
    PORTABLE_HELPERS[name] = (*dependencies, implementation)


_numeric_helpers = (scalar_value, is_boolean_variable, _prepare_column, apply_numeric_function)
_preset("ln", "elementwise", natural_log, _numeric_helpers, aliases=("log",))
_preset("exp", "elementwise", exponential, _numeric_helpers)
_preset("mean", "aggregate", column_mean, (numeric_sample, decimal_precision, numeric_mean))
