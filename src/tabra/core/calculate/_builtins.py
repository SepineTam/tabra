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

import numpy as np
import pandas as pd

from ...data.operations import apply_numeric_function
from ...data.summary import column_mean, numeric_mean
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
_preset("mean", "aggregate", column_mean, (is_boolean_variable, numeric_mean))
