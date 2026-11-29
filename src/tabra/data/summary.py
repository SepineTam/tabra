#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/summary.py

from collections.abc import Hashable
from decimal import Decimal
from math import inf
from statistics import mean, stdev
from typing import NamedTuple

import pandas as pd

from .types import VariableType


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

        if kind in (VariableType.integer, VariableType.boolean):
            # Python 整数可精确计算大整数之间的差值，避免先转浮点数使标准差变为零。
            numbers = list(map(int, valid))
        else:
            numbers = valid.tolist()
        minimum, maximum = min(numbers), max(numbers)
        if minimum == -inf or maximum == inf:
            if minimum == -inf and maximum == inf:
                return cls(name, label, n, missing, None, None, minimum, maximum)
            average = minimum if minimum == -inf else maximum
            return cls(name, label, n, missing, average, None, minimum, maximum)

        sample_std = stdev(numbers) if n > 1 else None
        return cls(name, label, n, missing, mean(numbers), sample_std, minimum, maximum)
