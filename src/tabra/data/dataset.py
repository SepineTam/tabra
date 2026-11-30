#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/dataset.py

from __future__ import annotations

import sys
from collections.abc import Hashable, Mapping
from types import FrameType
from typing import TYPE_CHECKING, Never, Self, overload

import pandas as pd

from ._dates import DateErrors, DatePrecision
from .metadata import VariableMetadata
from .summary import VariableSummary
from .table import ColumnILoc, Table
from .variable import Variable

if TYPE_CHECKING:
    from ..core.calculate import Expression
    from ..core.condition import Condition
    from ..core.engine import Tabra


class Dataset:
    """用户通过 tab.data 操作的数据集。内部的 Table 按列保存 Variable。"""

    def __init__(self):
        """创建名为 Untitled 的空数据集，之后可以逐列添加变量。"""
        self.name: str = "Untitled"
        self._table = Table()

    @property
    def table_hash(self) -> str:
        """按主表的形状和单元格内容计算 SHA-256，每次读取都反映最新数据。"""
        from ..native.table_hash import table_hash

        return table_hash(self)

    @classmethod
    def from_memory(cls, caller: FrameType | None = None) -> Self:
        """读取调用处名为 df 的 DataFrame，局部同名变量优先。

        Tabra() 会传入用户代码所在的栈帧。直接调用本方法时使用其调用者的栈帧。
        df 缺失或类型不符时返回空数据集。
        """
        if caller is None:
            caller = sys._getframe(1)
        namespace = caller.f_locals if "df" in caller.f_locals else caller.f_globals
        df = namespace.get("df")
        if isinstance(df, pd.DataFrame):
            return cls.from_pandas(df)
        return cls()

    @classmethod
    def from_pandas(
        cls, df: pd.DataFrame, *,
        variable_labels: Mapping[Hashable, str] | None = None,
        value_labels: Mapping[Hashable, Mapping[Hashable, str]] | None = None,
    ) -> Self:
        """按原始行列顺序建表；有实际内容的 pandas 行索引转为前置的普通匹配变量。"""
        dataset = cls()
        dataset._table = Table.from_pandas(df, variable_labels=variable_labels, value_labels=value_labels)
        return dataset

    @classmethod
    def _from_columns(
        cls, frame: pd.DataFrame, variables: list[VariableMetadata], *, index_positions: list[int] | None = None
    ) -> Self:
        """读取按列位置组织的文件元数据，保留重复列名和各列独立的标签。"""
        dataset = cls()
        labels = ((v.label, v.value_label_mask) for v in variables)
        dataset._table = Table.from_columns(frame, labels, index_positions=index_positions)
        return dataset

    @property
    def index(self) -> pd.RangeIndex:
        """观测行号始终从 0 开始；返回副本以隔离对索引名的修改。"""
        return self._table.index.copy()

    @property
    def index_variables(self) -> list[Hashable]:
        """返回当前登记的匹配变量名列表，顺序与 set_index() 的参数一致。"""
        return self._table.index_variables

    @property
    def _index_positions(self) -> list[int]:
        """返回匹配键的物理列位置，供格式读写器引用各列。"""
        return self._table.index_positions

    def set_index(self, *names: Hashable) -> None:
        """原地设置匹配变量，保留每一列及其顺序；无参清空。"""
        self._table.set_index(*names)

    @property
    def observations(self) -> int:
        """返回观测数。即使删光所有变量，已有的观测行仍然计数。"""
        return len(self._table.index)

    @property
    def n(self) -> int:
        """变量数，简称用 n"""
        return self.n_vars

    @property
    def n_vars(self) -> int:
        """返回变量数，导入时的同名列分别计数。"""
        return len(self._table.columns)

    @property
    def frames(self) -> tuple[int, int]:
        """按（观测数，变量数）的顺序返回表的大小。"""
        return self.observations, self.n_vars

    @property
    def iloc(self) -> ColumnILoc:
        """用 [行位置或布尔条件, 列位置] 读写单列。位置从 0 开始。"""
        return self._table.iloc

    @property
    def variables(self) -> list[VariableMetadata]:
        """按列顺序返回变量元数据快照。每列对应一项，name 保留原始列名。"""
        return self._table.variable_metadata()

    @property
    def label(self) -> dict[Hashable, str | None]:
        """按列顺序返回 {列名: 整列说明} 的快照，含未设置说明的列。重名时引发 ValueError。"""
        return self._table.labels

    def get_label(self, name: Hashable) -> str | None:
        """读取整列说明，例如“价格 (USD)”。未设置时返回 None。"""
        return self._table.get_label(name)

    def set_label(self, name: Hashable, label: str | None) -> None:
        """设置整列说明，传入 None 清除说明。"""
        self._table.set_label(name, label)

    def get_variable_label(self, name: Hashable) -> dict[Hashable, str]:
        """返回该列的值标签字典副本，例如 {0: "对照组", 1: "处理组"}。未设置时返回 {}。"""
        return self._table.get_value_labels(name)

    def set_variable_label(self, name: Hashable, mapping: Mapping[Hashable, str] | None) -> None:
        """替换该列的整份值标签。未映射的值按原样显示，传入 None 清除映射。"""
        self._table.set_value_labels(name, mapping)

    def describe(self, variables: Hashable | list[Hashable] | None = None) -> pd.DataFrame:
        """查看变量定义。可传入单个列名或列名列表，默认每个变量一行。"""
        rows = [
            (info.name, info.label, info.dtype.value, info.value_label_mask)
            for info in self._table.variable_metadata(variables)
        ]
        return pd.DataFrame(rows, columns=["name", "label", "dtype", "value_label_mask"], dtype=object)

    def summarize(self, variables: Hashable | list[Hashable] | None = None) -> pd.DataFrame:
        """返回各列的有效数、缺失数、均值、样本标准差和极值。省略参数时统计全部变量。"""
        rows = self._table.variable_summaries(variables)
        # 混合类型的结果表也应保留原始整数极值和 Decimal 精度。
        result = pd.DataFrame(rows, columns=VariableSummary._fields, dtype=object)
        return result.astype({"n": "int64", "missing": "int64"}).rename(columns={"n": "N"})

    def head(self, n: int = 5) -> pd.DataFrame:
        """返回前 n 行的 DataFrame，负数表示省略末尾相应行数。"""
        return self._table.to_pandas(rows=slice(n))

    def to_pandas(self) -> pd.DataFrame:
        """把各列原值组装成 DataFrame。Tabra 的变量标签和值标签单独保存在 Variable 上。"""
        return self._table.to_pandas()

    def get_variable(self, name: Hashable) -> Variable:
        """按列名返回 Variable 的副本。复制范围见 Variable.copy()。"""
        return self._table.get_variable(name)

    def gen(
        self, name: Hashable, expr: str | Expression, condition: Condition | None = None, *,
        replace: bool = False, params: Mapping[str, object] | None = None,
    ) -> None:
        """生成一列。公式与 condition 都读取修改前的全表，条件只决定写入哪些行。

        新列未选中的行为缺失；replace=True 时允许覆盖，原列未选中的值和变量标签保留。
        字符串中的 ^ 表示幂，params 为公式与条件共同提供 @name 参数。
        """
        if not isinstance(replace, bool):
            raise TypeError("replace must be a bool")
        self._assign_expression(name, expr, condition, replace=replace, existing_only=False, params=params)

    egen = gen

    def replace(
        self, name: Hashable, expr: object, condition: Condition | None = None, *,
        params: Mapping[str, object] | None = None,
    ) -> None:
        """只修改已有列。支持公式、cal 表达式以及 missing 等 Python 标量。"""
        self._assign_expression(name, expr, condition, replace=True, existing_only=True, params=params)

    def _assign_expression(
        self, name: Hashable, expr: object, condition: Condition | None, *,
        replace: bool, existing_only: bool, params: Mapping[str, object] | None,
    ) -> None:
        """校验目标，在旧数据上算好选择和数值后，才把整列结果交给 Table。"""
        from ..core.calculate import Expression
        from ..core.calculate._evaluation import ValueEvaluation
        from ..core.calculate._values import assigned_values
        from ..core.condition import Condition

        if condition is not None and not isinstance(condition, Condition):
            raise TypeError("condition must be a Condition or None")
        target = self._table._assignment_target(name, replace=replace, existing_only=existing_only)
        formula = Expression.from_value(expr)
        evaluation = ValueEvaluation(self, params)
        mask = None if condition is None else condition._mask(self, params, shared=evaluation)
        values = formula._evaluate_on(evaluation)
        updated = assigned_values(values, target.values if target is not None else None, mask)
        self._table._commit_values(name, target, updated)

    def as_date(
        self, name: Hashable, precision: DatePrecision = "auto", *,
        format: str | None = None, errors: DateErrors = "raise",
    ) -> None:
        """原地把一列转为日历期间或日期时间。失败时保留原列及其标签。"""
        self._table.as_date(name, precision, format=format, errors=errors)

    def add_variable(self, variable: Variable) -> None:
        """在当前数据集末尾添加一列。新列须与已有观测的索引和顺序一致。"""
        self._table.add_variable(variable)

    @overload
    def __add__(self, other: Variable, /) -> Self:
        """追加一列并返回当前数据集。"""
        ...

    @overload
    def __add__(self, other: Dataset | Tabra, /) -> Never:
        """整表相加的匹配规则待定，调用时抛出 NotImplementedError。"""
        ...

    def __add__(self, other: Variable | Dataset | Tabra, /) -> Self:
        """+ 和 += 均原地追加变量，观测数和匹配键的检查沿用 add_variable。"""
        if isinstance(other, Variable):
            self.add_variable(other)
            return self

        from ..core.engine import Tabra

        if isinstance(other, (Dataset, Tabra)):
            # TODO: 为后续的 merge 做好准备
            raise NotImplementedError(f"Addition with a {type(other).__name__} is not implemented")
        raise TypeError(f"Expected a Variable, Dataset or Tabra, got {type(other).__name__}")

    def __sub__(self, name: Hashable, /) -> Self:
        """data - name 和 data -= name 都删除一列，并返回同一个数据集。"""
        self.drop_variable(name)
        return self

    def drop_variable(self, name: Hashable) -> None:
        """从当前数据集中删除指定变量及其标签，保留观测行。"""
        self._table.drop_variable(name)

    def rename(self, old: Hashable, new: Hashable) -> None:
        """原地修改列名。原名不存在时引发 KeyError，新名已被其他列占用时引发 ValueError。"""
        self._table.rename_variable(old, new)

    rename_variable = rename
