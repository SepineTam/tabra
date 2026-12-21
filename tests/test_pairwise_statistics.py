#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_pairwise_statistics.py

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, load_data
from tabra.data import Dataset


def test_pairwise_samples_and_conditional_matrix() -> None:
    """交集以变量对为单位，零、无穷、缺失及条件外观测分别处理。"""
    data = load_data(pd.DataFrame({
        "x": [1, 2, 3, np.inf, np.nan],
        "y": [5, 9, np.nan, 4, 12],
        "w": [2, 4, 7, 10, 11],
    })).data
    result = data.cov(["w", "y", "x"])
    assert result.columns.tolist() == ["w", "y", "x"]
    assert result.index.equals(result.columns)
    assert result.at["x", "x"] == pytest.approx(1)
    assert result.at["x", "y"] == pytest.approx(2)
    assert result.at["x", "w"] == pytest.approx(2.5)
    assert result.at["y", "y"] == pytest.approx(41 / 3)
    np.testing.assert_array_equal(result, result.T)
    assert data.corr(["x", "y"]).at["x", "y"] == pytest.approx(1)
    selected = data.cov(["w", "x"], condition=Condition("w <= @limit"), params={"limit": 4})
    np.testing.assert_allclose(selected, [[2, 1], [1, 0.5]])


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_constants_insufficient_samples_and_ordinary_tuple_labels(method: str) -> None:
    """常量或仅有一个共同观测时相关缺失，元组仍是列标签，布尔取值按 0/1。"""
    labels = [("x", 2), ("x", 1), ("x", 0)]
    frame = pd.DataFrame(
        [[True, 8, None], [False, 8, 3.0], [True, 8, None]], columns=labels
    )
    data = Dataset.from_pandas(frame)
    matrix = data.corr(labels, method=method)
    assert matrix.index.tolist() == labels and matrix.columns.tolist() == labels
    assert not isinstance(matrix.index, pd.MultiIndex)
    assert matrix.iat[0, 0] == 1
    assert matrix.iloc[1:, :].isna().all().all()
    assert matrix.iloc[:, 1:].isna().all().all()
    cov = data.cov(labels)
    assert cov.iat[0, 0] == pytest.approx(1 / 3)
    assert cov.iat[1, 0] == cov.iat[1, 1] == 0
    assert cov.iloc[2].isna().all()
    assert data.corr([], method=method).shape == (0, 0)
    assert data.cov([]).shape == (0, 0)


def test_ranks_are_recomputed_on_common_rows_and_ties_are_averaged() -> None:
    """删去单边缺失后按共同样本作秩；手算 Spearman 为 5/6，Kendall tau-b 为 4/5。"""
    data = Dataset.from_pandas(pd.DataFrame({"x": [1, 1, 2, 3, 1.5], "y": [1, 2, 2, 3, np.nan]}))
    assert data.corr(method="spearman").at["x", "y"] == pytest.approx(5 / 6)
    assert data.corr(method="kendall").at["x", "y"] == pytest.approx(4 / 5)
    subset = data.corr(method="kendall", condition=Condition("y != 2"))
    assert subset.at["x", "y"] == pytest.approx(1)


def test_adjacent_unsigned_integers_and_decimal_values() -> None:
    """即使原值在浮点表示下相同，也应保留精确差值及排序。"""
    start = 2**63 + 1
    amounts = [Decimal(f"123456789012345678901234567890.00000000000000{n}") for n in (3, 2, 1)]
    data = Dataset.from_pandas(pd.DataFrame({
        "id": pd.array([start, start + 1, start + 2], dtype="UInt64"),
        "amount": amounts,
    }))
    cov = data.cov()
    assert cov.at["id", "id"] == pytest.approx(1)
    assert cov.at["id", "amount"] == pytest.approx(-1e-15, abs=0)
    assert cov.at["amount", "amount"] == pytest.approx(1e-30, abs=0)
    for method in ("pearson", "spearman", "kendall"):
        assert data.corr(method=method).at["id", "amount"] == pytest.approx(-1)


def test_extreme_scales_preserve_correlation_and_representable_covariances() -> None:
    """相关与量纲无关；计算协方差时只能在最终换回量纲后出现上溢或下溢。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "huge": [-1e300, 0.0, 1e300], "tiny": [1e-300, 0.0, -1e-300],
    }))
    assert data.corr().iat[0, 1] == pytest.approx(-1)
    cov = data.cov()
    assert np.isnan(cov.iat[0, 0]) and cov.iat[1, 1] == 0
    assert cov.iat[0, 1] == pytest.approx(-1)

    # 两个大尺度列的交叉积仅由极小观测贡献；逐列普通缩放会丢失该贡献。
    mixed = Dataset.from_pandas(pd.DataFrame({
        "x": [1e300, -1e300, 1e-300, -1e-300], "y": [0, 0, 1e300, -1e300],
    }))
    assert mixed.cov().at["x", "y"] == pytest.approx(2 / 3)


def test_mixed_numeric_labels_and_uniform_string_labels() -> None:
    """混合数字标签保留类型和精确整数，同时普通字符串列沿用 pandas 默认索引类型。"""
    labels = pd.Index([2**63 + 1, 1.5], dtype=object)
    data = Dataset.from_pandas(pd.DataFrame([[1, 2], [3, 4]], columns=labels))
    for matrix in (data.corr(), data.cov()):
        pd.testing.assert_index_equal(matrix.index, labels)
        pd.testing.assert_index_equal(matrix.columns, labels)
        assert matrix.columns[0] == 2**63 + 1
        assert isinstance(matrix.columns[0], int)
    strings = pd.DataFrame({"xx": [1, 2], "yy": [4, 5]})
    matrix = Dataset.from_pandas(strings).corr()
    pd.testing.assert_index_equal(matrix.columns, strings.columns)


def test_mixed_real_values_used_by_both_summary_and_matrix() -> None:
    """同一 object 列混用整数、Decimal 和浮点时，两类统计均按实数处理。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "x": pd.Series([1, Decimal("1.5"), 2.0], dtype=object), "y": [2, 3, 4],
    }))
    assert data.get_variable("x").summary.mean == Decimal("1.5")
    assert data.corr().at["x", "y"] == pytest.approx(1)
    assert data.cov(["x", "y"]).at["x", "x"] == pytest.approx(0.25)


def test_sparse_numeric_fill_missing_and_large_integer_sample() -> None:
    """保留稀疏整数的零填充值，筛掉缺失和条件外行，并保留相邻大整数差异。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "x": pd.arrays.SparseArray([1, 0, 3]), "y": [3, 2, 1],
    }))
    assert data.corr(["x", "y"]).at["x", "y"] == pytest.approx(-np.sqrt(3 / 7))
    assert data.cov(["x", "y"]).at["x", "y"] == pytest.approx(-1)

    start = 2**63 + 15
    sparse_ids = pd.arrays.SparseArray(
        np.array([start + 500, pd.NA, start, start + 1], dtype=object),
        dtype=pd.SparseDtype("uint64", np.nan),
    )
    frame = pd.DataFrame({"x": sparse_ids, "y": [200, -100, 1, 3], "keep": [0, 1, 1, 1]})
    data = Dataset.from_pandas(frame)
    condition = Condition("keep == 1")
    cov = data.cov(["x", "y"], condition=condition)
    assert cov.at["x", "x"] == pytest.approx(0.5)
    assert cov.at["x", "y"] == pytest.approx(1.0)
    for method in ("pearson", "spearman", "kendall"):
        corr = data.corr(["x", "y"], condition=condition, method=method)
        assert corr.at["x", "y"] == pytest.approx(1)
