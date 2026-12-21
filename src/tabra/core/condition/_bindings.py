#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/_bindings.py

"""筛选条件的成员判断、比较类型与可空布尔语义。"""

import numpy as np
import pandas as pd

from ...data.types import is_boolean_variable
from ...data.operations import sparse_values
from ..calculate._values import _prepare_column, scalar_value


def condition_operand(values: pd.Series) -> tuple[pd.Series, str]:
    """保留指示变量的原始数值，使它可与布尔值及原编码比较。"""
    raw, kind = _prepare_column(values)
    if kind != "boolean" and is_boolean_variable(values):
        kind = "indicator"
    return raw, kind


def column_predicate(values: pd.Series) -> pd.Series:
    """单列作条件时，布尔变量保留真假和未知，其余变量按是否有值判断。"""
    if is_boolean_variable(values):
        values = sparse_values(values)
        return values.eq(1).astype("boolean").mask(values.isna())
    return sparse_values(values).notna().astype("boolean")


def choice_values(items: object) -> tuple[list[object], str | None]:
    """校验成员列表的标量及类型，对缺失的筛选由显式 missing 表达。"""
    collections = (list, tuple, set, frozenset, np.ndarray, pd.Index, pd.Series, pd.api.extensions.ExtensionArray)
    if not isinstance(items, collections) or getattr(items, "ndim", 1) != 1:
        raise TypeError("Expected a one-dimensional collection after 'in'")
    choices = []
    kind = None
    for item in items:
        value, item_kind = scalar_value(item)
        if item_kind == "null":
            raise TypeError("Use missing(column) to select missing values")
        if kind is not None and item_kind != kind:
            raise TypeError(f"An 'in' list must use a single type, got {kind} and {item_kind}")
        choices.append(value)
        kind = item_kind
    return choices, kind


def compatible_kinds(first: str, second: str) -> bool:
    """比较双方须同类；日历期间须同频率，时间戳须同时有或同时没有时区。"""
    kinds = {first, second} - {"null"}
    if "indicator" in kinds:
        return kinds <= {"indicator", "boolean", "number"}
    return len(kinds) <= 1 and all(
        kind in {"number", "string", "boolean", "datetime:naive", "datetime:aware"} or kind.startswith("period[")
        for kind in kinds
    )
