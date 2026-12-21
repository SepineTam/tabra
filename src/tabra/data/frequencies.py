#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/frequencies.py

import numpy as np
import pandas as pd

from .variable import Variable


def _encode(values: pd.Series) -> tuple[np.ndarray, pd.Index, list[int]]:
    """为实际出现的原码分配整数。缺失共用 pd.NA，混合类型不可比较时保留首次出现顺序。"""
    try:
        codes, unique = pd.factorize(values, sort=False)
    except TypeError as exc:
        raise TypeError(f"tabulate requires hashable values in column {values.name!r}") from exc
    labels = unique.tolist()
    # 混合 NumPy 大整数和 Python 小数时使用 Python 标量比较，避免排序时提升到 float。
    sort_keys = [label.item() if isinstance(label, np.generic) and label.dtype.kind in "biuf" else label
                 for label in labels]
    try:
        order = sorted(range(len(labels)), key=sort_keys.__getitem__)
    except TypeError:
        order = list(range(len(labels)))
    has_missing = bool(np.any(codes < 0))
    if has_missing:
        codes = np.where(codes < 0, len(labels), codes)
        order.append(len(labels))
        labels.append(pd.NA)
    # 显式保留对象类型，避免不同数值编码组合成一个轴时大整数被舍入。
    dtype = object if has_missing or len({type(label) for label in labels}) > 1 else None
    index = pd.Index(labels, dtype=dtype, tupleize_cols=False, name=values.name)
    return codes, index, order


def frequency_table(
    row: Variable, column: Variable | None, mask: pd.Series | None, *, sort: bool, missing: bool,
) -> pd.DataFrame:
    """使用同一选样掩码计算单向频数或双向交叉表，两个轴都只保留入样中出现的分组。"""
    if not isinstance(sort, bool) or not isinstance(missing, bool):
        raise TypeError("sort and missing must be bool")
    selected = np.ones(len(row.values), dtype=bool) if mask is None else mask.to_numpy(dtype=bool, copy=True)
    if not missing:
        selected &= row.values.notna().to_numpy()
        if column is not None:
            selected &= column.values.notna().to_numpy()

    rows, row_labels, row_order = _encode(row.values.iloc[selected])
    row_totals = np.bincount(rows, minlength=len(row_labels))
    if sort:
        row_order.sort(key=row_totals.__getitem__, reverse=True)
    if column is None:
        return pd.DataFrame({
            "value": pd.Series(row_labels.take(row_order).array, dtype=row_labels.dtype),
            "frequency": row_totals[row_order],
        })

    columns, column_labels, column_order = _encode(column.values.iloc[selected])
    counts = np.zeros((len(row_labels), len(column_labels)), dtype=np.int64)
    np.add.at(counts, (rows, columns), 1)
    if sort:
        column_order.sort(key=counts.sum(axis=0).__getitem__, reverse=True)
    return pd.DataFrame(counts[np.ix_(row_order, column_order)], index=row_labels.take(row_order),
                        columns=column_labels.take(column_order))
