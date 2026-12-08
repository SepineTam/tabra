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
from typing import TYPE_CHECKING, Literal, Self

import pandas as pd

from ._cleaning import Cleaning, _packed
from ._combine import Combination, add_by_key
from ._reshape import Reshape
from ._transform import Columns, Selection, grouped_rows, keys_at, positions, projected
from ._dates import DateErrors, DatePrecision
from .metadata import VariableMetadata
from .summary import VariableSummary, numeric_sample
from .table import ColumnILoc, Table
from .types import VariableType
from .variable import Variable

if TYPE_CHECKING:
    from ..core.condition import Condition
    from ..core.engine import Tabra


class Dataset(Selection, Cleaning, Combination, Reshape):
    """用户通过 tab.data 操作的数据集。内部的 Table 按列保存 Variable。"""

    def __init__(self):
        """创建名为 Untitled 的空数据集，之后可以逐列添加变量。"""
        self.name: str = "Untitled"
        self._table = Table()
        self._panel: tuple[Hashable, Hashable | None] | None = None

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

    def _sample_mask(self, condition: Condition | None, params: Mapping[str, object] | None) -> pd.Series | None:
        """在当前完整样本上计算观测选择条件。"""
        from ..core.condition import Condition

        if params is not None and not isinstance(params, Mapping):
            raise TypeError("params must be a mapping of parameter names to values")
        if condition is None:
            return None
        if not isinstance(condition, Condition):
            raise TypeError("condition must be a Condition or None")
        return condition.evaluate(self, params=params)

    def count(self, condition: Condition | None = None, *, params: Mapping[str, object] | None = None) -> int:
        """返回符合条件的观测行数。省略条件时也计入含缺失值的行。"""
        mask = self._sample_mask(condition, params)
        return self.observations if mask is None else int(mask.sum())

    def tabulate(
        self, var: Hashable, by: Hashable | None = None, *, sort: bool = False, missing: bool = False,
        condition: Condition | None = None, params: Mapping[str, object] | None = None,
    ) -> pd.DataFrame:
        """统计原始取值。单列返回 value、frequency 两列，提供 by 时返回行列交叉表。

        missing=True 将不同缺失标记归入同一组。sort=True 按频数（二维时按各轴合计）降序；
        平手按原码排列，无法比较的混合类型按首次出现顺序。条件先于分组求值。
        """
        from .frequencies import frequency_table

        variables = self._table._select_variables([var] if by is None else [var, by])
        mask = self._sample_mask(condition, params)
        return frequency_table(variables[0], None if by is None else variables[1], mask, sort=sort, missing=missing)

    def corr(
        self, variables: Hashable | list[Hashable] | None = None, *,
        method: Literal["pearson", "spearman", "kendall"] = "pearson",
        condition: Condition | None = None, params: Mapping[str, object] | None = None,
    ) -> pd.DataFrame:
        """计算相关矩阵。每对列使用共同有效的有限观测，常量列的相关系数为缺失。"""
        if method not in ("pearson", "spearman", "kendall"):
            raise ValueError("method must be 'pearson', 'spearman' or 'kendall'")
        return self._pairwise(variables, condition, params, method)

    def cov(
        self, variables: Hashable | list[Hashable] | None = None, *,
        condition: Condition | None = None, params: Mapping[str, object] | None = None,
    ) -> pd.DataFrame:
        """计算样本协方差矩阵，每对列至少需要两个共同有效的有限观测，分母为 n−1。"""
        return self._pairwise(variables, condition, params, "cov")

    def _pairwise(
        self, variables: Hashable | list[Hashable] | None, condition: Condition | None,
        params: Mapping[str, object] | None, method: Literal["pearson", "spearman", "kendall", "cov"],
    ) -> pd.DataFrame:
        """省略变量时选取数值列。显式指定列时接受全缺失列，并检查其它列的类型。"""
        from .statistics import pairwise_matrix

        numeric = []
        for column in self._table._select_variables(variables):
            kind = column.dtype
            if kind is VariableType.other:
                try:
                    numeric_sample(column.values)
                except TypeError:
                    pass
                else:
                    numeric.append(column)
                    continue
            if kind in (VariableType.boolean, VariableType.integer, VariableType.float, VariableType.decimal):
                numeric.append(column)
            elif variables is not None:
                if not column.values.isna().all():
                    raise TypeError(f"Expected a real-valued column, got {column.name!r}")
                numeric.append(column)
        return pairwise_matrix(numeric, self._sample_mask(condition, params), method)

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
        self, name: Hashable, expr: object, condition: Condition | None = None, *,
        replace: bool = False, params: Mapping[str, object] | None = None,
    ) -> None:
        """生成一列。公式与 condition 都读取修改前的全表，条件只决定写入哪些行。

        新列未选中的行为缺失；replace=True 时允许覆盖，原列未选中的值和变量标签保留。
        expr 可以是公式字符串、cal 表达式、标量或生成布尔值的 Condition。字符串中的 ^ 表示幂，
        params 为公式与条件共同提供 @name 参数。
        """
        if not isinstance(replace, bool):
            raise TypeError("replace must be a bool")
        self._assign_expression(name, expr, condition, replace=replace, existing_only=False, params=params)

    def egen(
        self, name: Hashable, expr: object, condition: Condition | None = None, *,
        by: Columns | None = None, replace: bool = False, params: Mapping[str, object] | None = None,
    ) -> None:
        """在全组原值上求右侧公式，然后按全表 condition 写回指定行。"""
        if by is None:
            self.gen(name, expr, condition, replace=replace, params=params)
            return
        from ..core.calculate import Expression
        from ..core.calculate._values import assigned_values
        from ..core.condition import Condition

        if not isinstance(replace, bool):
            raise TypeError("replace must be a bool")
        target = self._table._assignment_target(name, replace=replace, existing_only=False)
        groups = grouped_rows(self, positions(self, by), self.index)
        formula = expr if isinstance(expr, Condition) else Expression.from_value(expr)
        mask = self._sample_mask(condition, params)
        assembled = [pd.NA] * self.observations
        for group in groups or [[]]:
            subset = projected(self, group)
            part = formula.evaluate(subset, params=params)
            for i, value in zip(group, part.tolist(), strict=True):
                assembled[i] = value
        updated = assigned_values(_packed(assembled), target.values if target is not None else None, mask)
        self._table._commit_values(name, target, updated)

    def replace(
        self, name: Hashable, expr: object, condition: Condition | None = None, *,
        params: Mapping[str, object] | None = None,
    ) -> None:
        """只修改已有列。expr 与 gen 的用法相同，支持公式、标量和 Condition 的布尔结果。"""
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
        formula = expr if isinstance(expr, Condition) else Expression.from_value(expr)
        evaluation = ValueEvaluation(self, params)
        mask = None if condition is None else condition._mask(self, params, shared=evaluation)
        if isinstance(formula, Condition):
            values = formula._mask(self, params, shared=evaluation)
        else:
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

    def __add__(self, other: Variable | Dataset | Tabra, /) -> Self:
        """+ 和 += 均原地追加变量，观测数和匹配键的检查沿用 add_variable。"""
        if isinstance(other, Variable):
            self.add_variable(other)
            return self

        from ..core.engine import Tabra

        if isinstance(other, (Dataset, Tabra)):
            add_by_key(self, other)
            return self
        raise TypeError(f"Expected a Variable, Dataset or Tabra, got {type(other).__name__}")

    def __sub__(self, name: Hashable, /) -> Self:
        """data - name 和 data -= name 都删除一列，并返回同一个数据集。"""
        self.drop_variable(name)
        return self

    def drop_variable(self, name: Hashable) -> None:
        """从当前数据集中删除指定变量及其标签，保留观测行。"""
        self._table.drop_variable(name)
        if self._panel and name in self._panel:
            self._panel = None

    def rename(self, old: Hashable, new: Hashable) -> None:
        """原地修改列名。原名不存在时引发 KeyError，新名已被其他列占用时引发 ValueError。"""
        self._table.rename_variable(old, new)
        if self._panel:
            panel, time = self._panel
            self._panel = (new if panel == old else panel, new if time is not None and time == old else time)

    rename_variable = rename

    def _xtset(self, panel_var: Hashable | None = None, time_var: Hashable | None = None, *,
               clear: bool = False) -> tuple[Hashable | None, Hashable | None]:
        """设置或查询面板的个体与时间列，重复个体期或缺失键报错。"""
        if not isinstance(clear, bool):
            raise TypeError("clear must be a bool")
        if clear:
            if panel_var is not None or time_var is not None:
                raise ValueError("Do not combine clear with a panel or time variable")
            self._panel = None
        elif panel_var is not None:
            self._validate_panel(panel_var, time_var)
            self._panel = panel_var, time_var
        elif time_var is not None:
            raise ValueError("time_var requires panel_var")
        elif self._panel is not None:
            # 任何行或单元格操作之后，估计器读取的面板声明仍须有效。
            try:
                self._validate_panel(*self._panel)
            except (KeyError, ValueError, TypeError):
                self._panel = None
        return self._panel or (None, None)

    def _validate_panel(self, panel_var: Hashable, time_var: Hashable | None) -> None:
        """要求个体键非缺失；另指定时间时，个体与时间的组合必须唯一。"""
        keys = [panel_var] if time_var is None else [panel_var, time_var]
        records = keys_at(self, positions(self, keys), allow_missing=False)
        if time_var is not None and len(set(records)) != len(records):
            raise ValueError("Repeated time within panel")

    def xttrans(self, var: Hashable, *, id: Hashable | None = None, time: Hashable | None = None,
                condition: Condition | None = None, params: Mapping[str, object] | None = None) -> pd.DataFrame:
        """按个体内时间顺序统计相邻两条入样观测的状态转移，任一端缺失则跳过。"""
        from .frequencies import frequency_table
        from .operations import sparse_values

        panel, wave = self._xtset()
        key = panel if id is None else id
        time_key = wave if time is None else time
        if key is None or time_key is None:
            raise ValueError("Specify id and time or call xtset(panel_var, time_var) first")
        k, t = positions(self, [key, time_key])
        state = self.get_variable(var)
        mask = self._sample_mask(condition, params)
        rows = self.index if mask is None else self.index[mask]
        sample_keys = keys_at(self, [k, t], rows, allow_missing=False)
        if len(set(sample_keys)) != len(sample_keys):
            raise ValueError("Repeated time within panel")
        previous, current = [], []
        for group in grouped_rows(self, [k], rows):
            group.sort(key=self._table._variables[t].values.iloc.__getitem__)
            previous.extend(group[:-1])
            current.extend(group[1:])
        values = sparse_values(state.values)
        a = Variable(var, values.iloc[previous].reset_index(drop=True))
        b = Variable(var, values.iloc[current].reset_index(drop=True))
        return frequency_table(a, b, None, sort=False, missing=False)
