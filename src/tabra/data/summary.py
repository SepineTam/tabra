#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/summary.py

from collections.abc import Callable, Hashable
from decimal import Decimal, localcontext
from math import inf
from statistics import mean, stdev
from typing import NamedTuple

import numpy as np
import pandas as pd

from .operations import sparse_values
from .types import VariableType


def numeric_sample(values: pd.Series) -> list:
    """获得非缺失的实数样本；布尔值转换为 0/1，整数运算使用 Python 整数。"""
    if isinstance(values.dtype, pd.CategoricalDtype):
        raise TypeError("Expected a numeric column, got categorical")
    valid = sparse_values(values).dropna().astype(object).tolist()
    numbers = []
    for value in valid:
        if isinstance(value, (bool, np.bool_, int, np.integer)) and not isinstance(value, np.timedelta64):
            numbers.append(int(value))
        elif isinstance(value, (float, np.floating, Decimal)):
            numbers.append(value.item() if isinstance(value, np.floating) else value)
        else:
            raise TypeError(f"Expected a numeric column, got {type(value).__name__}")
    wide_mixed = (any(isinstance(value, int) and abs(value) > 2**53 for value in numbers)
                  and any(isinstance(value, float) for value in numbers))
    if wide_mixed or any(isinstance(value, Decimal) for value in numbers):
        numbers = [value if isinstance(value, Decimal) else Decimal(value) for value in numbers]
    return numbers


def sample_dispersion(numbers: list, operation: Callable) -> object:
    """按 n−1 计算离散程度，样本不足或含无穷值时返回缺失。"""
    if len(numbers) < 2 or min(numbers) == -inf or max(numbers) == inf:
        return None
    try:
        return operation(numbers)
    except OverflowError:
        return None


def decimal_precision(numbers: list[Decimal]) -> int:
    """为十进制样本的和及均值保留整数位、最低小数位和累加所需的额外位数。"""
    span = max(value.adjusted() for value in numbers) - min(value.as_tuple().exponent for value in numbers)
    return span + len(str(len(numbers))) + 2


def numeric_mean(
    numbers: list[int | float | Decimal], minimum: int | float | Decimal, maximum: int | float | Decimal,
    *, integral: bool,
) -> int | float | Decimal | None:
    """计算非空有效样本的均值；大整数的分数均值须能正确区分两侧相邻的整数。"""
    if minimum == -inf or maximum == inf:
        if minimum == -inf and maximum == inf:
            return None
        return minimum if minimum == -inf else maximum
    if integral:
        total = sum(map(int, numbers))
        whole, remainder = divmod(total, len(numbers))
        if not remainder:
            return whole
        try:
            approximate = total / len(numbers)
        except OverflowError:
            approximate = None
        if approximate is not None and whole < approximate < whole + 1:
            return approximate
        # 双精度将分数均值舍入到整数时，比较会错选相邻的观测。
        numerator = Decimal(total)
        with localcontext() as context:
            context.prec = max(context.prec, numerator.adjusted() + 2)
            return numerator / len(numbers)
    if isinstance(numbers[0], Decimal):
        with localcontext() as context:
            context.prec = max(context.prec, decimal_precision(numbers))
            return mean(numbers)
    return mean(numbers)


def column_mean(values: pd.Series) -> int | float | Decimal | None:
    """按与 summarize 相同的定义计算整列均值，忽略缺失，布尔值按 0/1 计。"""
    numbers = numeric_sample(values)
    if not numbers:
        return None
    return numeric_mean(numbers, min(numbers), max(numbers), integral=all(isinstance(n, int) for n in numbers))


class VariableSummary(NamedTuple):
    """单个变量的描述统计快照。n 是有效观测数，missing 是缺失数。"""

    name: Hashable
    label: str | None
    n: int
    missing: int
    mean: int | float | Decimal | None = None
    std: float | Decimal | None = None
    min: int | float | Decimal | None = None
    max: int | float | Decimal | None = None

    @classmethod
    def from_values(
        cls, name: Hashable, label: str | None, values: pd.Series, kind: VariableType
    ) -> "VariableSummary":
        """逐列排除缺失值。文本等非数值列只计数，布尔列按 0/1 计算。"""
        valid = sparse_values(values).dropna()
        n = len(valid)
        missing = len(values) - n
        if not n or kind not in (
            VariableType.integer, VariableType.boolean, VariableType.float, VariableType.decimal, VariableType.other
        ):
            return cls(name, label, n, missing)
        try:
            numbers = numeric_sample(valid)
        except TypeError:
            # 混合或容器对象列仍可统计有效数和缺失数。
            return cls(name, label, n, missing)
        minimum, maximum = min(numbers), max(numbers)
        average = numeric_mean(numbers, minimum, maximum, integral=all(isinstance(n, int) for n in numbers))
        sample_std = sample_dispersion(numbers, stdev)
        return cls(name, label, n, missing, average, sample_std, minimum, maximum)
