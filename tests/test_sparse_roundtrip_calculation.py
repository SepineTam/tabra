#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_sparse_roundtrip_calculation.py

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, cal, load_data, load_tabra


@pytest.mark.parametrize("dtype, fill, values", [
    ("uint64", np.nan, [2**63 + 21, None, 2**63 + 19, 2**63 + 20]),
    ("int16", np.nan, [5, None, 2, -3]),
    ("bool", np.nan, [True, None, False, True]),
    ("uint64", 0, [2**63 + 21, 0, 2**63 + 19, 2**63 + 20]),
])
def test_sparse_native_and_calculations(tmp_path: Path, dtype: str, fill, values: list) -> None:
    """同一组原值经计算、筛选、标签、部分写入及 .tabra 文件后仍可逐个区分。"""
    sparse = pd.arrays.SparseArray(np.array(values, dtype=object), dtype=pd.SparseDtype(dtype, fill))
    tab = load_data(pd.DataFrame({"x": sparse, "selected": [1, 0, 1, 1]}))
    tab.data.set_variable_label("x", {values[-1]: "目标"})
    restored = load_tabra(tab.save(tmp_path / "sparse.tabra"))
    pd.testing.assert_frame_equal(restored.data.to_pandas(), tab.data.to_pandas())
    assert restored.table_hash == tab.table_hash
    data = restored.data
    v = data.get_variable("x")
    assert int(v.to_numpy()[-1]) == int(values[-1])
    assert v.mask().iloc[-1] == "目标"
    valid = [int(x) for x in values if x is not None]
    assert int(v.summary.min) == min(valid) and int(v.summary.max) == max(valid)
    assert int(cal.sum.x.evaluate(data).iloc[0]) == sum(valid)
    incremented = (cal.x + 1).evaluate(data)
    for i, value in enumerate(values):
        if value is None:
            assert pd.isna(incremented.iloc[i])
        else:
            assert int(incremented.iloc[i]) == int(value) + 1
    rule = Condition("x == @target")
    params = {"target": values[-1]}
    expected = [x is not None and x == values[-1] for x in values]
    assert rule.evaluate(data, params=params).tolist() == expected
    scope = {"df": data.to_pandas(), "params": params}
    exec(rule.to_pandas_code(), scope)
    assert scope["mask"].tolist() == expected
    data.gen("copy", cal.x, Condition("selected"))
    assert int(data.iloc[0, 2]) == int(values[0]) and pd.isna(data.iloc[1, 2])
    data.iloc[0, 0] = values[-1]
    assert int(data.iloc[0, 0]) == int(values[-1])


def test_sparse_nanosecond_timestamp_is_not_a_numeric_tick() -> None:
    """装箱为对象时保留纳秒时刻，既能展示也能和外部时间戳比较。"""
    times = np.array([1, 2, "NaT"], dtype="datetime64[ns]")
    data = load_data(pd.DataFrame({"t": pd.arrays.SparseArray(times)})).data
    stamp = pd.Timestamp(2, unit="ns")
    assert data.get_variable("t").to_numpy(dtype=object)[1] == stamp
    assert Condition("t == @stamp").evaluate(data, params={"stamp": stamp}).tolist() == [False, True, False]
