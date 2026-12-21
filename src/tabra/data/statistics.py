#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/statistics.py

from decimal import Decimal, localcontext
from fractions import Fraction
import math
from numbers import Integral
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

from .variable import Variable


MatrixMethod = Literal["pearson", "spearman", "kendall", "cov"]


def _finite_scalar(value: object) -> bool:
    """分辨对象列的有限数值，避免将大整数或 Decimal 先转成浮点数。"""
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, Integral):
        return True
    return bool(pd.notna(value) and np.isfinite(value))


def _column(variable: Variable, selected: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """按条件取出原始编码和有效行，保留整数位宽及精确排序所需的原值。"""
    series = variable.values
    dtype = series.dtype
    if selected is not None and not isinstance(dtype, pd.SparseDtype):
        series = series.iloc[selected]
        selected = None
    if dtype.kind in "biuf":
        storage = dtype.subtype if isinstance(dtype, pd.SparseDtype) else getattr(dtype, "numpy_dtype", dtype)
        # 稀疏整数可以用 NaN 填充空位。先用对象保留整数位宽，并把空位单独标为无效。
        needs_placeholder = isinstance(dtype, pd.SparseDtype) and storage.kind in "biu" and pd.isna(dtype.fill_value)
        array = series.to_numpy(dtype=object if needs_placeholder else storage, na_value=0)
        if needs_placeholder:
            array = array.astype(storage)
        valid = series.notna().to_numpy(dtype=bool) & np.isfinite(array)
    else:
        array = series.to_numpy(dtype=object)
        valid = np.fromiter(map(_finite_scalar, array), dtype=bool, count=len(array))
    # 直接用布尔掩码索引稀疏整数 Series 时，pandas 会把带 NaN 填充值的结果提升为浮点。
    return (array, valid) if selected is None else (array[selected], valid[selected])


def _exact_number(value: object) -> int | Fraction:
    """将精确计算路径上的有限数转换成有理数，保留输入浮点数的实际二进制值。"""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal):
        return Fraction(value)
    return Fraction(*value.as_integer_ratio())


def _exact_moment(left: np.ndarray, right: np.ndarray, covariance: bool) -> float:
    """用有理数计算精确中心积，处理十进制数、跨度很大的样本和强相消。"""
    x0, y0 = _exact_number(left[0]), _exact_number(right[0])
    sx = sy = sxy = sxx = syy = 0
    n = len(left)
    for x, y in zip(left, right, strict=True):
        dx, dy = _exact_number(x) - x0, _exact_number(y) - y0
        sx += dx
        sy += dy
        sxy += dx * dy
        if not covariance:
            sxx += dx * dx
            syy += dy * dy
    cross = n * sxy - sx * sy
    if covariance:
        try:
            return float(cross / (n * (n - 1)))
        except OverflowError:
            return math.nan
    variance_product = (n * sxx - sx * sx) * (n * syy - sy * sy)
    if not variance_product:
        return math.nan
    squared = Fraction(cross * cross, variance_product)
    # 在开方之后才转双精度，以保留平方后低于浮点范围的微小相关系数。
    with localcontext() as context:
        context.prec = 40
        coefficient = float((Decimal(squared.numerator) / Decimal(squared.denominator)).sqrt())
    return coefficient if cross >= 0 else -coefficient


def _centered(values: np.ndarray) -> tuple[np.ndarray, int] | None:
    """先用二的幂缩放再中心化，返回残差和还原量纲的指数。"""
    if values.dtype.kind in "iub":
        # 用无符号差表示原值减最小值，避免跨过有符号边界时溢出。
        unsigned = values.astype(np.uint64, copy=False)
        offsets = unsigned - unsigned[values.argmin()]
        if int(offsets.max()) > 2**53:
            return None
        numbers = offsets.astype(np.float64)
    elif values.dtype.kind == "f" and values.dtype.itemsize <= np.dtype(float).itemsize:
        numbers = values
    else:
        return None
    magnitudes = np.abs(numbers)
    maximum = magnitudes.max()
    if not maximum:
        return np.zeros(len(values)), 0
    exponent = math.frexp(maximum)[1]
    minimum = magnitudes[magnitudes != 0].min()
    # 量级差过大时，归一化后的元素参与乘法可能下溢或被较大项抵消。
    if exponent - math.frexp(minimum)[1] > 480:
        return None
    scaled = np.ldexp(numbers.astype(np.float64, copy=False), -exponent)
    differences = scaled - scaled[0]
    return differences - differences.mean(), exponent


def _moment(left: np.ndarray, right: np.ndarray, covariance: bool) -> float:
    """由共同样本的中心积计算 Pearson 系数或分母为 n−1 的样本协方差。"""
    first, second = _centered(left), _centered(right)
    if first is None or second is None:
        return _exact_moment(left, right, covariance)
    x, x_exp = first
    y, y_exp = second
    norm_product = np.linalg.norm(x) * np.linalg.norm(y)
    if not norm_product:
        return 0.0 if covariance else math.nan
    cross = float(np.dot(x, y))
    if abs(cross) <= 8 * np.finfo(float).eps * norm_product:
        return _exact_moment(left, right, covariance)
    if not covariance:
        return float(np.clip(cross / norm_product, -1, 1))
    try:
        return math.ldexp(cross / (len(x) - 1), x_exp + y_exp)
    except OverflowError:
        return math.nan


def pairwise_matrix(
    variables: list[Variable], mask: pd.Series | None, method: MatrixMethod,
) -> pd.DataFrame:
    """按变量顺序计算两两相关或样本协方差，每一对仅使用双方均有限的观测。"""
    names = [variable.name for variable in variables]
    # 混合类型的标签使用 object，避免 pandas 将大整数列名与小数列名一起舍入。
    label_dtype = object if len({type(name) for name in names}) > 1 else None
    labels = pd.Index(names, dtype=label_dtype, tupleize_cols=False)
    result = np.full((len(labels), len(labels)), np.nan)
    selected = None if mask is None else mask.to_numpy(dtype=bool, na_value=False)
    columns = [_column(variable, selected) for variable in variables]
    if method == "kendall":
        # tau-b 只需要保留顺序与平手。分别编码可避免 SciPy 将混合 uint64/int64 提升为浮点。
        for position, (values, valid) in enumerate(columns):
            order = np.zeros(len(values), dtype=np.intp)
            order[valid] = rankdata(values[valid], method="dense")
            columns[position] = order, valid
    for i, (left, left_valid) in enumerate(columns):
        for j in range(i, len(columns)):
            right, right_valid = columns[j]
            valid = left_valid & right_valid
            if valid.sum() < 2:
                continue
            x, y = left[valid], right[valid]
            if method != "cov" and ((x == x[0]).all() or (y == y[0]).all()):
                continue
            if i == j and method != "cov":
                value = 1.0
            elif method == "kendall":
                value = kendalltau(x, y, variant="b").statistic
            elif method == "spearman":
                value = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
            else:
                value = _moment(x, y, method == "cov")
            result[i, j] = result[j, i] = value
    return pd.DataFrame(result, index=labels, columns=labels)
