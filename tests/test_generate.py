#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_generate.py

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from tabra import Condition, ConditionTypeError, Expression, cal, function, load_data, missing
from tabra.core.calculate import ExpressionTypeError
from tabra.data import Dataset


def test_conditional_column_does_not_broadcast_python_equality() -> None:
    """未求值列的 Python 比较不能静默写成常量，布尔公式显式按行生成。"""
    data = Dataset.from_pandas(pd.DataFrame({"x": [3, 8, 12]}))
    with pytest.raises(ExpressionTypeError, match="Condition"):
        data.gen("flag", cal.x == 8)
    predicate = Condition("x == 8")
    for scalar in (True, False):
        with pytest.raises(ConditionTypeError, match="row mask"):
            data.gen("flag", predicate == scalar)
        with pytest.raises(ConditionTypeError, match="row mask"):
            data.replace("x", predicate != scalar)
    x = data.get_variable("x")
    with pytest.raises(TypeError, match="variable.values"):
        data.gen("flag", x != 8)
    assert (x.values == 8).tolist() == [False, True, False]
    assert x == x.copy()
    assert "flag" not in data.label
    data.gen("flag", Condition("x == 8"))
    assert data.get_variable("flag").values.tolist() == [False, True, False]
    data.replace("flag", Condition("x != 8"))
    assert data.get_variable("flag").values.tolist() == [True, False, True]


def test_price_workflow_and_conditional_overwrite() -> None:
    """均值在变更前的全表计算，新增列的未选行留空，覆盖只动选中行。"""
    data = Dataset.from_pandas(pd.DataFrame({
        "price": np.array([1001, 2001, 9001], dtype="int16"), "keep": [True, True, False],
    }), variable_labels={"price": "价格"}, value_labels={"price": {1001: "基线"}})
    data.set_index("price")
    data.egen("cutoff", cal.mean.price, Condition("keep"))
    assert data.get_variable("cutoff").values.tolist() == [4001, 4001, pd.NA]
    data.gen("cutoff", "mean(price) + @offset", Condition("price == @selected"),
             replace=True, params={"offset": 10, "selected": 2001})
    assert data.get_variable("cutoff").values.tolist() == [4001, 4011, pd.NA]
    data.replace("price", missing, Condition("price > @mean(price)"))
    price = data.get_variable("price")
    assert price.values.tolist() == [1001, 2001, pd.NA] and str(price.values.dtype) == "Int16"
    assert price.label == "价格" and price.value_label_mask == {1001: "基线"}
    assert data.index_variables == ["price"]
    data.gen("price_sq", "price ^ 2")
    square = data.get_variable("price_sq").values
    assert square.tolist() == [1002001, 4004001, pd.NA] and str(square.dtype) == "Int64"
    pd.testing.assert_series_equal(square, (cal.price ** 2).evaluate(data).rename("price_sq"))
    data.replace("price", "mean(price)", Condition("price"))
    assert data.get_variable("price").values.tolist() == [1501, 1501, pd.NA]


def test_target_contract_and_atomic_errors() -> None:
    """覆盖选项只能按关键字传入，重名、缺列、错误参数均不产生任何写入。"""
    data = load_data(pd.DataFrame({"x": [1, 2]})).data
    original = data.table_hash
    with pytest.raises(ValueError, match="already exists"):
        data.gen("x", "absent + 1")
    with pytest.raises(KeyError):
        data.replace("absent", 42)
    with pytest.raises(TypeError):
        data.gen("new", "x", None, True)
    with pytest.raises(TypeError, match="Condition"):
        data.gen("new", "x", True)
    with pytest.raises(TypeError, match="bool"):
        data.gen("new", "x", replace="yes")
    with pytest.raises(KeyError):
        data.gen("x", "@unbound", replace=True)
    with pytest.raises(ValueError):
        data.gen("new", "x ^")
    assert data.table_hash == original and data.n_vars == 1
    data.gen("upsert", "x", replace=True)
    data.replace("upsert", 0, Condition("x > 99"))
    assert data.get_variable("upsert").values.tolist() == [1, 2]
    data.gen("empty", "x", Condition("x > 99"))
    assert data.get_variable("empty").values.isna().all()


def test_expression_reuse_names_params_and_exact_storage() -> None:
    """复用同一公式时读取当前行，用方括号引用保留名，未改的大整数不经浮点舍入。"""
    big = 2**63 + 9
    data = load_data(pd.DataFrame({
        "mean": pd.array([big, big+1, None], dtype="UInt64"), "a b": [1, 2, 3],
    })).data
    expr = 2 * cal["a b"] + cal.mean(cal["a b"])
    pd.testing.assert_series_equal(expr.evaluate(data), Expression("2 * `a b` + mean(`a b`)").evaluate(data))
    data.gen("raw", cal["mean"])
    pd.testing.assert_series_equal(data.get_variable("raw").values, data.get_variable("mean").values.rename("raw"))
    data.replace("raw", "0.5", Condition("`a b` == 2"))
    raw = data.get_variable("raw").values
    assert raw.iloc[0] == big and isinstance(raw.iloc[0], int) and raw.iloc[1] == 0.5 and pd.isna(raw.iloc[2])
    data.replace("a b", "missing", Condition("`a b` > @max"), params={"max": 2})
    assert expr.evaluate(data).tolist() == [3.5, 5.5, pd.NA]
    data.gen("date", 'date("2025-02")')
    assert str(data.get_variable("date").values.dtype) == "period[M]"
    data.gen("decimal", Expression.from_value(Decimal("0.10000000000000000001")))
    assert data.get_variable("decimal").values.iloc[0] == Decimal("0.10000000000000000001")


def test_powers_match_in_strings_objects_and_condition_export() -> None:
    """验证幂结合顺序、精确整数平方、无定义行及字符串内的字面 ^。"""
    frame = pd.DataFrame({"x": pd.array([-2, 0, 3, None], dtype="Int16")})
    data = Dataset.from_pandas(frame)
    with pytest.warns(SyntaxWarning, match="Python parses"):
        legacy_square = cal.x ^ 2
    for text, symbol, expected in [
        ("-x ^ 2", -(cal.x ** 2), [-4, 0, -9, pd.NA]),
        ("2 * x ^ 2", 2 * legacy_square, [8, 0, 18, pd.NA]),
        ("2 ^ 3 ^ 2", 2 ** Expression("3 ^ 2"), [512] * 4),
        ("x ^ -1", cal.x ** -1, [-0.5, pd.NA, 1/3, pd.NA]),
    ]:
        for expr in [Expression(text), symbol]:
            assert expr.evaluate(data).tolist() == expected
    result = Expression("x ^ 0.5").evaluate(data)
    assert result.isna().tolist() == [True, False, False, True]
    rule = Condition("x ^ 2 > 3")
    scope = {"df": frame.set_axis([4, 4, 1, 0])}
    exec(rule.to_pandas_code(), scope)
    assert scope["mask"].tolist() == rule.evaluate(data).tolist() == [True, False, True, False]
    assert Expression('"^"').evaluate(data).tolist() == ["^"] * 4


def test_custom_functions_work_in_gen_condition_and_do_not_mutate_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """注册一次后两种入口都能使用；错误的返回行号或执行失败均不会改动目标或原值。"""
    from tabra.core.calculate import registry

    monkeypatch.setattr(registry, "_functions", registry._functions.copy())

    @function(kind="aggregate", name="gen_test_p90")
    def percentile(values: pd.Series) -> float:
        """计算分位数并修改参数副本，检查原列隔离。"""
        threshold = values.quantile(0.90)
        values.iloc[0] = 999
        return threshold

    @function(kind="elementwise", name="gen_test_shift")
    def shifted(values: pd.Series) -> pd.Series:
        """故意改变索引顺序，检验写入前的行对齐检查。"""
        return values.iloc[::-1]

    data = Dataset.from_pandas(pd.DataFrame({"x": [10, 20, 30]}))
    data.gen("p90", cal.gen_test_p90.x)
    assert data.get_variable("p90").values.tolist() == [28.0] * 3
    assert data.get_variable("x").values.tolist() == [10, 20, 30]
    assert Condition("x > gen_test_p90(x)").evaluate(data).tolist() == [False, False, True]
    before = data.table_hash
    with pytest.raises(TypeError, match="same row index"):
        data.replace("x", "gen_test_shift(x)")
    assert data.table_hash == before


def test_empty_dataset_and_scalar_broadcast() -> None:
    """标量按已有行数展开，空表不凭空增加观测，条件更新不破坏匹配键。"""
    empty = Dataset()
    empty.gen("constant", "2 ^ 2")
    assert empty.frames == (0, 1)
    before = empty.get_variable("constant").values
    empty.replace("constant", "'unused'", Condition("constant"))
    pd.testing.assert_series_equal(empty.get_variable("constant").values, before)
    data = Dataset.from_pandas(pd.DataFrame(index=pd.RangeIndex(3)))
    data.gen("constant", "2 ^ 2")
    assert data.get_variable("constant").values.tolist() == [4, 4, 4]


def test_masking_a_sparse_integer_does_not_round_the_remaining_values() -> None:
    """稀疏整数写入缺失时转成同位宽可空整数，保留超过双精度精确范围的编号。"""
    big = 2**63 + 1
    data = Dataset.from_pandas(pd.DataFrame({
        "id": pd.Series([big, 2], dtype=pd.SparseDtype("uint64", 0)), "keep": [True, False],
    }))
    data.gen("selected", cal.id, Condition("keep"))
    for name in ("selected", "id"):
        if name == "id":
            data.replace(name, missing, ~Condition("keep"))
        result = data.get_variable(name).values
        assert str(result.dtype) == "UInt64"
        assert int(result.iloc[0]) == big and pd.isna(result.iloc[1])


def test_one_aggregate_per_write_across_mask_and_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    """筛选与写入用同一个统计量时只调用一次；下次写入重新读取列。"""
    from tabra.core.calculate import registry

    monkeypatch.setattr(registry, "_functions", registry._functions.copy())
    calls = []

    @function(kind="aggregate", name="gen_test_center", aliases=("gen_test_avg",))
    def center(values: pd.Series) -> float:
        """保存实际输入，用于检查两次写入读取的数据和调用次数。"""
        calls.append(values.tolist())
        return values.mean()

    data = Dataset.from_pandas(pd.DataFrame({"x": [10, 20, 90]}))
    rule = Condition("x < gen_test_center(x)")
    data.gen("cutoff", cal.gen_test_avg.x, rule)
    assert calls == [[10, 20, 90]]
    assert data.get_variable("cutoff").values.tolist()[:2] == [40, 40]
    data.replace("x", 0, Condition("x == 90"))
    data.gen("cutoff", "gen_test_avg(x)", rule, replace=True)
    assert calls == [[10, 20, 90], [10, 20, 0]]
    assert data.get_variable("cutoff").values.tolist() == [40, 40, 10]
