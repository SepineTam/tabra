#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/_reshape.py

"""按标识列和期别重新排列宽表、长表。"""

from __future__ import annotations

from collections.abc import Hashable
from typing import TYPE_CHECKING

import pandas as pd

from ._cleaning import _packed
from ._combine import _frame, _metadata, _take
from ._transform import Columns, finish, grouped_rows, keys_at, positions, rebuilt


if TYPE_CHECKING:
    from .dataset import Dataset


def _stubs(stub: str | list[str]) -> list[str]:
    """检查待转换的变量前缀。"""
    names = stub if isinstance(stub, list) else [stub]
    if not names or not all(isinstance(s, str) and s for s in names) or len(set(names)) != len(names):
        raise ValueError("Specify distinct nonempty string stubs")
    return names


def _axis(names: list) -> pd.Index:
    """混合列名按原值保存，普通文字列保留 pandas 的字符串轴。"""
    return pd.Index(names, dtype=None if all(isinstance(n, str) for n in names) else object, tupleize_cols=False)


def _unique_keys(data, cols: list[int]) -> None:
    """每个标识组合只对应一条观测。"""
    keys = keys_at(data, cols, allow_missing=False)
    if len(set(keys)) != len(keys):
        raise ValueError("The identifier and period must uniquely identify each observation")


def _shared_metadata(variables) -> tuple:
    """只有已有列说明和值标签相容时才折叠到同一变量。"""
    labels = {v.label for v in variables if v.label is not None}
    if len(labels) > 1:
        raise ValueError("Reshaping would combine conflicting variable labels")
    masks = [v.value_label_mask for v in variables if v.value_label_mask is not None]
    codes = {}
    for mask in masks:
        for code, text in mask.items():
            if code in codes and codes[code] != text:
                raise ValueError("Reshaping would combine conflicting value labels")
            codes[code] = text
    return next(iter(labels), None), codes if masks else None


class Reshape:
    """Dataset 的宽长表转换。"""

    def reshape_long(self, stub: str | list[str], *, i: Columns, j: Hashable = "_j",
                     inplace: bool = True) -> Dataset | None:
        """按原观测顺序展开时期列；数字后缀按数值排序，其余支持带下划线的后缀。"""
        if not self._table.columns.is_unique:
            raise ValueError("Reshaping requires unique input column names")
        stubs = _stubs(stub)
        ids = positions(self, i)
        _unique_keys(self, ids)
        self._table._check_new_name(j)
        if j in stubs:
            raise ValueError("Period name conflicts with a stub")
        variables = self._table._variables
        waves = []
        mapping = {}
        used = set()
        for prefix in stubs:
            self._table._check_new_name(prefix)
            found = {}
            for pos, var in enumerate(variables):
                if pos in ids or not isinstance(var.name, str) or not var.name.startswith(prefix):
                    continue
                suffix = var.name[len(prefix):]
                if not suffix or not (suffix.isdecimal() or suffix.startswith("_")):
                    continue
                wave = int(suffix) if suffix.isdecimal() and str(int(suffix)) == suffix else suffix
                if pos in used:
                    raise ValueError("Multiple stubs match the same column")
                used.add(pos)
                found[wave] = var
                if wave not in waves:
                    waves.append(wave)
            if not found:
                raise KeyError(f"No period columns found for {prefix!r}")
            mapping[prefix] = found
        waves.sort(key=lambda wave: (not isinstance(wave, int), wave))
        extras = [pos for pos in range(self.n_vars) if pos not in used and pos not in ids]
        repeated = [row for row in self.index for _ in waves]
        fixed = [variables[k] for k in ids + extras]
        values = [_take(v.values, repeated) for v in fixed]
        metadata = [_metadata(v) for v in fixed] + [(None, None)]
        values.append(_packed(waves * self.observations))
        for prefix in stubs:
            cols = mapping[prefix]
            metadata.append(_shared_metadata(cols.values()))
            collected = [cols[w].values.iloc[row] if w in cols else pd.NA for row in self.index for w in waves]
            values.append(_packed(collected, source=next(iter(cols.values())).values))
        names = [v.name for v in fixed] + [j, *stubs]
        result = rebuilt(self, _frame(values, len(repeated), _axis(names)), metadata,
                         [*(variables[k].name for k in ids), j])
        return finish(self, result, inplace)

    def reshape_wide(self, stub: str | list[str], *, i: Columns, j: Hashable,
                     inplace: bool = True) -> Dataset | None:
        """把各期值展开成列；其它变量在每个标识组内须为常量。"""
        if not self._table.columns.is_unique:
            raise ValueError("Reshaping requires unique input column names")
        stubs = _stubs(stub)
        ids = positions(self, i)
        stub_cols = positions(self, stubs)
        time = positions(self, [j])[0]
        if set(ids) & set(stub_cols) or time in ids + stub_cols:
            raise ValueError("Identifiers, periods and stub columns must be distinct")
        _unique_keys(self, ids + [time])
        groups = grouped_rows(self, ids, self.index)
        variables = self._table._variables
        extra = [k for k in range(self.n_vars) if k not in ids + stub_cols + [time]]
        fixed = [variables[k] for k in ids + extra]
        for k in extra:
            tags = keys_at(self, [k], allow_missing=True)
            if any(tags[row] != tags[group[0]] for group in groups for row in group[1:]):
                raise ValueError(f"Column {variables[k].name!r} varies within an identifier")
        first = [g[0] for g in groups]
        values = [_take(v.values, first) for v in fixed]
        metadata = [_metadata(v) for v in fixed]
        names = [v.name for v in fixed]
        wave_keys = keys_at(self, [time], allow_missing=False)
        waves = list(dict.fromkeys(wave_keys))
        try:
            waves = sorted(waves, key=lambda key: key[0][1])
        except TypeError:
            pass
        lookups = [{wave_keys[row]: row for row in group} for group in groups]
        for k in stub_cols:
            var = variables[k]
            for wave in waves:
                name = f"{var.name}{wave[0][1]}"
                if name in names:
                    raise ValueError(f"Reshaped column {name!r} is ambiguous")
                names.append(name)
                values.append(_take(var.values, [group.get(wave, -1) for group in lookups]))
                metadata.append(_metadata(var))
        result = rebuilt(self, _frame(values, len(groups), _axis(names)), metadata, [variables[k].name for k in ids])
        return finish(self, result, inplace)
