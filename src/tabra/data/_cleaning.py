#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/_cleaning.py

"""保留原始编码的缩尾、重编码、去重、组聚合与详细统计。"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from decimal import Decimal, localcontext
from fractions import Fraction
import math
from numbers import Real
from statistics import stdev
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ._transform import Columns, Params, finish, grouped_rows, positions, projected, python_number, raw_values, rebuilt, take_rows
from .operations import sparse_values
from .summary import column_mean, numeric_sample
from .types import VariableType
from .variable import Variable

if TYPE_CHECKING:
    from ..core.condition import Condition
    from .dataset import Dataset


def _require_bool(value: object, name: str) -> None:
    """只接受布尔型开关，避免字符串和整数被解释为真。"""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _numeric(values: pd.Series) -> list:
    """检查列的数值类型，支持全缺失数值列和宽整数。"""
    if isinstance(values.dtype, pd.CategoricalDtype):
        raise TypeError("Expected a numeric column")
    if not pd.api.types.is_numeric_dtype(values.dtype) and values.dtype != object:
        raise TypeError("Expected a numeric column")
    if isinstance(values.dtype, pd.SparseDtype):
        values = sparse_values(values)
    return numeric_sample(values)


def quantile(ordered: list, percent: Real):
    """在线性分位点上插值；大整数及 Decimal 直到表示最终阈值才转换。"""
    if not ordered:
        return pd.NA
    position = Fraction(str(percent)) * (len(ordered) - 1) / 100
    lo, part = divmod(position, 1)
    a = ordered[lo]
    if not part:
        return a
    b = ordered[lo + 1]
    if a == b:
        return a
    if a == -math.inf or b == math.inf:
        return pd.NA if a == -math.inf and b == math.inf else a if a == -math.inf else b
    exact = Fraction(a) + part * (Fraction(b) - Fraction(a))
    if exact.denominator == 1:
        return exact.numerator
    if isinstance(a, Decimal) or isinstance(b, Decimal) or max(abs(a), abs(b)) > 2**53:
        with localcontext() as context:
            context.prec = max(context.prec, len(str(abs(exact.numerator))) + len(str(exact.denominator)) + 2)
            return Decimal(exact.numerator) / exact.denominator
    return float(exact)


def _packed(values: list, name=None, *, source: pd.Series | None = None) -> pd.Series:
    """将 Python 原值还原为适合的 pandas 类型，避免宽整数被强制舍入。"""
    from ..core.calculate._values import _prepare_column, result_series
    raw = pd.Series([python_number(value) for value in values], name=name, dtype=object)
    if source is not None:
        from .operations import missing_capable

        dtype = missing_capable(source).dtype if raw.hasnans else source.dtype
        if isinstance(dtype, pd.CategoricalDtype) and not raw.dropna().isin(dtype.categories.astype(object)).all():
            return result_series(raw, _prepare_column(raw)[1])
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                candidate = raw.astype(dtype)
        except (ValueError, TypeError, OverflowError):
            pass
        else:
            valid = raw.notna()
            if candidate.notna().equals(valid) and candidate[valid].astype(object).eq(raw[valid]).all():
                return candidate
    return result_series(raw, _prepare_column(raw)[1])


def _write_column(data, source: Variable, name, values: pd.Series, *, replacing: bool) -> None:
    """向临时结果写一整列，同时继承该列的说明与值标签。"""
    if replacing:
        var = data._table._variables[data._table._column_position(name)]
        values.name = name
        var.values = values
    else:
        data.add_variable(Variable(name, values, label=source.label, value_label_mask=source.value_label_mask))


def _cuts(cuts) -> tuple:
    """解析对称百分位或上下两端百分位。"""
    if isinstance(cuts, (Real, Decimal)) and not isinstance(cuts, bool):
        cuts = cuts, 100 - cuts
    if not isinstance(cuts, (tuple, list)) or len(cuts) != 2:
        raise ValueError("cuts requires a percentage or (lower, upper)")
    lo, hi = cuts
    if not all(isinstance(p, (Real, Decimal)) and not isinstance(p, bool) for p in cuts) or not (0 <= lo < hi <= 100):
        raise ValueError("Require 0 <= lower < upper <= 100")
    return lo, hi


class Cleaning:
    """数据集上的变量清理与按组统计方法。"""

    def winsor2(self, variables: Columns, *, cuts: Real | tuple[Real, Real] = (1, 99), by: Columns | None = None,
                condition: Condition | None = None, params: Params = None, trim: bool = False,
                replace: bool = False, suffix: str = "_w", prefix: str | None = None,
                inplace: bool = True) -> Dataset | None:
        """在各组选中样本的非缺失原值上求分位点，按门槛缩尾或将越界值置缺。"""
        _require_bool(trim, "trim")
        _require_bool(replace, "replace")
        cols = positions(self, variables)
        sources = [self._table._variables[pos] for pos in cols]
        for var in sources:
            _numeric(var.values)
        lo, hi = _cuts(cuts)
        if not isinstance(suffix, str) or not isinstance(prefix, (str, type(None))):
            raise TypeError("prefix and suffix must be strings")
        if (replace and (prefix is not None or suffix != "_w")) or (prefix is not None and suffix != "_w"):
            raise ValueError("Conflicting output naming options")
        targets = []
        for var in sources:
            if replace:
                targets.append(var.name)
                continue
            base = var.name[-1] if isinstance(var.name, tuple) and var.name else var.name
            ending = prefix + str(base) if prefix is not None else str(base) + suffix
            targets.append((*var.name[:-1], ending) if isinstance(var.name, tuple) and var.name else ending)
        if not replace:
            if len(set(targets)) != len(targets):
                raise ValueError("Conflicting output column names")
            for name in targets:
                self._table._check_new_name(name)
        mask = self._sample_mask(condition, params)
        rows = self.index if mask is None else self.index[mask]
        groups = grouped_rows(self, [] if by is None else positions(self, by), rows)
        result = projected(self)
        for var, name in zip(sources, targets, strict=True):
            raw = raw_values(var.values)
            output = raw.copy() if replace else [pd.NA] * self.observations
            for indices in groups:
                valid = [i for i in indices if not pd.isna(raw[i])]
                ordered = sorted(raw[i] for i in valid)
                low, high = quantile(ordered, lo), quantile(ordered, hi)
                for i in valid:
                    value = raw[i]
                    if pd.isna(low) or pd.isna(high):
                        output[i] = pd.NA
                    elif trim:
                        output[i] = value if low <= value <= high else pd.NA
                    else:
                        output[i] = min(high, max(low, value))
            _write_column(result, var, name, _packed(output, name, source=var.values), replacing=replace)
        return finish(self, result, inplace)

    def recode(self, name: Hashable, mapping: Mapping, *, gen: Hashable | None = None,
               condition: Condition | None = None, params: Params = None, inplace: bool = True) -> Dataset | None:
        """按旧值重编码。标量列的 (lo, hi) 表示闭区间，按映射顺序首次命中。"""
        source = self.get_variable(name)
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must map old codes to new values")
        if gen is not None:
            self._table._check_new_name(gen)
        mask = self._sample_mask(condition, params)
        raw = raw_values(source.values)
        output = raw.copy() if gen is None else [pd.NA] * len(raw)
        # 元组编码本身可作字典键；只有标量列才把二元组解释为区间。
        ranges = any(isinstance(key, tuple) for key in mapping) and all(pd.api.types.is_scalar(v) for v in raw)
        missing_key = object()
        rules = {}
        for key, target in mapping.items():
            if ranges and isinstance(key, tuple):
                if len(key) != 2 or not all(pd.api.types.is_scalar(k) and not pd.isna(k) for k in key):
                    raise ValueError("A recode range requires two non-missing bounds")
                key = tuple(python_number(k) for k in key)
                if key[0] > key[1]:
                    raise ValueError("A recode range must have lower <= upper")
            elif pd.api.types.is_scalar(key) and pd.isna(key):
                key = missing_key
            else:
                key = python_number(key)
            rules.setdefault(key, target)
        for i in self.index if mask is None else self.index[mask]:
            code = raw[i]
            key = missing_key if pd.api.types.is_scalar(code) and pd.isna(code) else code
            if not ranges or key is missing_key:
                output[i] = rules.get(key, code)
                continue
            output[i] = code
            for pattern, target in rules.items():
                if pattern is missing_key:
                    continue
                matched = pattern[0] <= key <= pattern[1] if isinstance(pattern, tuple) else key == pattern
                if matched:
                    output[i] = target
                    break
        result = projected(self)
        _write_column(result, source, name if gen is None else gen, _packed(output, source=source.values), replacing=gen is None)
        return finish(self, result, inplace)

    def duplicates(self, cmd: str, variables: Columns | None = None, *, gen: Hashable | None = None,
                   inplace: bool = True) -> Dataset | None:
        """查询重复组、输出示例，或按组标记重复数、稳定保留首行。"""
        _require_bool(inplace, "inplace")
        if cmd not in {"report", "examples", "list", "tag", "drop"}:
            raise ValueError("Unknown duplicates command")
        if (cmd == "tag") != (gen is not None):
            raise ValueError("Only duplicates('tag') takes a required gen name")
        cols = list(range(self.n_vars)) if variables is None else positions(self, variables)
        groups = grouped_rows(self, cols, self.index) if cols else ([list(self.index)] if self.observations else [])
        first = [group[0] for group in groups]
        if cmd == "report":
            result = projected(self, first, cols)
            result.add_variable(Variable("frequency", pd.Series([len(g) for g in groups], dtype="int64")))
            return result
        if cmd in {"list", "examples"}:
            multiple = [g for g in groups if len(g) > 1]
            rows = [g[0] for g in multiple] if cmd == "examples" else sorted(i for g in multiple for i in g)
            return projected(self, rows)
        if cmd == "drop":
            return finish(self, projected(self, first), inplace)
        self._table._check_new_name(gen)
        counts = np.zeros(self.observations, dtype="int64")
        for group in groups:
            counts[group] = len(group) - 1
        result = projected(self)
        result.add_variable(Variable(gen, pd.Series(counts)))
        return finish(self, result, inplace)

    def collapse(self, stat: str = "mean", variables: Columns | None = None, *, by: Columns | None = None,
                 condition: Condition | None = None, params: Params = None, inplace: bool = True) -> Dataset | None:
        """将选中样本按组压缩为每组一行，组内按指定统计量汇总。"""
        group_cols = [] if by is None else positions(self, by)
        cols = ([i for i, v in enumerate(self._table._variables) if i not in group_cols and v.dtype in
                 (VariableType.integer, VariableType.float, VariableType.decimal, VariableType.boolean)]
                if variables is None else positions(self, variables))
        if set(cols) & set(group_cols):
            raise ValueError("Group variables cannot also be aggregation targets")
        if stat not in {"count", "mean", "sd", "sum", "total", "min", "max", "median", "first", "last", "iqr"} and not (
            isinstance(stat, str) and re_percentile(stat)
        ):
            raise ValueError("Unknown aggregate")
        mask = self._sample_mask(condition, params)
        rows = self.index if mask is None else self.index[mask]
        groups = grouped_rows(self, group_cols, rows)
        keys = [self._table._variables[i] for i in group_cols]
        first = [g[0] for g in groups if g]
        values = [take_rows(v.values, first) for v in keys]
        metadata = [(v.label, v.value_label_mask) for v in keys]
        for i in cols:
            var = self._table._variables[i]
            if stat not in {"count", "first", "last"}:
                _numeric(var.values)
            series = sparse_values(var.values) if isinstance(var.values.dtype, pd.SparseDtype) else var.values
            values.append(_packed([aggregate(series.iloc[g], stat) for g in groups]))
            metadata.append((var.label, None))
        frame = pd.DataFrame(dict(enumerate(values)), index=pd.RangeIndex(len(groups)))
        frame.columns = self._table.columns.take(group_cols + cols)
        return finish(self, rebuilt(self, frame, metadata, [v.name for v in keys]), inplace)

    def sum(self, variables: Columns | None = None, *, detail: bool = False, condition: Condition | None = None,
            params: Params = None) -> pd.DataFrame:
        """返回选中样本的列统计。detail 附加线性分位点、修正偏度和超额峰度。"""
        _require_bool(detail, "detail")
        cols = None if variables is None else positions(self, variables, allow_empty=True)
        mask = self._sample_mask(condition, params)
        data = projected(self, slice(None) if mask is None else mask.to_numpy(dtype=bool), cols)
        result = data.summarize()
        if not detail:
            return result
        percentiles = (1, 5, 10, 25, 50, 75, 90, 95, 99)
        rows = []
        for var in data._table._variables:
            try:
                values = sorted(_numeric(var.values))
            except TypeError:
                values = []
            row = [quantile(values, p) for p in percentiles]
            skew = kurt = pd.NA
            if values and values[0] != -math.inf and values[-1] != math.inf and values[0] != values[-1]:
                # 先按原值中心化、归一，再计算无量纲矩，保留大整数之间的小差。
                minimum, maximum = Fraction(values[0]), Fraction(values[-1])
                normalized = pd.Series([float((Fraction(value) - minimum) / (maximum - minimum)) for value in values])
                skew, kurt = normalized.skew(), normalized.kurt()
            rows.append([*row, skew, kurt])
        extra = pd.DataFrame(rows, columns=[*(f"p{p}" for p in percentiles), "skewness", "kurtosis"], dtype=object)
        return pd.concat([result, extra], axis=1)


def re_percentile(stat: str) -> bool:
    """识别 p1 到 p99 的百分位名称。"""
    return stat[0:1] == "p" and stat[1:].isdigit() and 1 <= int(stat[1:]) <= 99


def aggregate(series: pd.Series, stat: str):
    """按非缺失值计算单组统计，和与均值沿用表达式的精度约定。"""
    if stat == "count":
        return series.count()
    valid = series.dropna()
    if stat in {"first", "last"}:
        return pd.NA if valid.empty else valid.iloc[0 if stat == "first" else -1]
    numbers = numeric_sample(valid)
    if stat in {"sum", "total"}:
        from ..core.calculate._builtins import column_total
        return column_total(series)
    if not numbers:
        return pd.NA
    if stat == "mean":
        return column_mean(valid)
    if stat == "sd":
        from .summary import sample_dispersion
        return sample_dispersion(numbers, stdev)
    if stat in {"min", "max"}:
        return min(numbers) if stat == "min" else max(numbers)
    ordered = sorted(numbers)
    if stat == "iqr":
        return quantile(ordered, 75) - quantile(ordered, 25)
    return quantile(ordered, 50 if stat == "median" else int(stat[1:]))
