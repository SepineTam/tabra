#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/summary.py

from collections.abc import Hashable
from decimal import Decimal, localcontext
from math import inf
from statistics import mean, stdev
from typing import NamedTuple

import pandas as pd

from .types import VariableType, is_boolean_variable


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
    return mean(numbers)


def column_mean(values: pd.Series) -> int | float | Decimal | None:
    """按与 summarize 相同的定义计算整列均值，忽略缺失，布尔值按 0/1 计。"""
    valid = values.dropna()
    kind = pd.api.types.infer_dtype(valid, skipna=True)
    integral = kind in {"integer", "boolean"} or is_boolean_variable(values)
    if not integral and kind not in {"floating", "decimal", "mixed-integer-float", "empty"}:
        raise TypeError(f"@mean() requires a numeric column, got {kind}")
    if valid.empty:
        return None
    numbers = list(map(int, valid)) if integral else valid.tolist()
    return numeric_mean(numbers, min(numbers), max(numbers), integral=integral)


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
        valid = values.dropna()
        n = len(valid)
        missing = len(values) - n
        if not n or kind not in (
            VariableType.integer, VariableType.boolean, VariableType.float, VariableType.decimal
        ):
            return cls(name, label, n, missing)

        integral = kind in (VariableType.integer, VariableType.boolean)
        if integral:
            # Python 整数可精确计算大整数之间的差值，避免先转浮点数使标准差变为零。
            numbers = list(map(int, valid))
        else:
            numbers = valid.tolist()
        minimum, maximum = min(numbers), max(numbers)
        average = numeric_mean(numbers, minimum, maximum, integral=integral)
        sample_std = stdev(numbers) if n > 1 and minimum != -inf and maximum != inf else None
        return cls(name, label, n, missing, average, sample_std, minimum, maximum)
