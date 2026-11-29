#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/dataset.py

import sys
from collections.abc import Hashable
from types import FrameType
from typing import Self

import pandas as pd

from .metadata import VariableMetadata
from .summary import VariableSummary
from .table import ColumnILoc, Table
from .variable import Variable


class Dataset:
    """用户通过 tab.data 操作的数据集。内部的 Table 按列保存 Variable。"""

    def __init__(self):
        """创建名为 Untitled 的空数据集，之后可以逐列添加变量。"""
        self.name: str = "Untitled"
        self._table = Table()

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
    def from_pandas(cls, df: pd.DataFrame) -> Self:
        """把 DataFrame 导入一个新数据集，保留原始行索引、列顺序和各列的存储类型。"""
        dataset = cls()
        dataset._table = Table.from_pandas(df)
        return dataset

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

    def to_pandas(self) -> pd.DataFrame:
        """把各列原值组装成 DataFrame。Tabra 的变量标签和值标签单独保存在 Variable 上。"""
        return self._table.to_pandas()

    def get_variable(self, name: Hashable) -> Variable:
        """按列名返回 Variable 的副本。复制范围见 Variable.copy()。"""
        return self._table.get_variable(name)

    def add_variable(self, variable: Variable) -> None:
        """在当前数据集末尾添加一列。新列须与已有观测的索引和顺序一致。"""
        self._table.add_variable(variable)

    def __add__(self, variable: Variable) -> Self:
        """data + variable 和 data += variable 共用此方法，约定修改当前数据集并返回 self。"""
        if not isinstance(variable, Variable):
            raise TypeError("Dataset addition requires a Variable")

        # TODO: 在这里写加入 variable 的规则，完成后返回 self。
        raise NotImplementedError("Dataset + Variable is not implemented yet")

    def drop_variable(self, name: Hashable) -> None:
        """从当前数据集中删除指定变量及其标签，保留观测行。"""
        self._table.drop_variable(name)

    def rename_variable(self, old: Hashable, new: Hashable) -> None:
        """把当前数据集中的 old 改名为 new，保留原有列顺序、数据和标签。"""
        self._table.rename_variable(old, new)
