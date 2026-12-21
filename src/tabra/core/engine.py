#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/engine.py

from __future__ import annotations

import sys
from collections.abc import Hashable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import pandas as pd

from ..data.dataset import Dataset
from ..data.variable import Variable
from .about import AboutInfo, collect_about
from .result_store import ResultStore

if TYPE_CHECKING:
    from ..api.estimation.accessor import EstAccessor
    from ..models.estimate.base import EstimateResult


class Tabra:
    """对外的分析会话，持有一个 Dataset 和一份本次会话的研究说明。"""

    def __init__(self, dataset: Dataset | None = None, *, name: str | None = None):
        """使用传入的数据集。省略时，尝试加载调用 Tabra() 处的 df。"""
        if dataset is None:
            dataset = Dataset.from_memory(sys._getframe(1))
        elif not isinstance(dataset, Dataset):
            raise TypeError("dataset must be a Dataset; use load_data(df) for a DataFrame")
        self._data = dataset
        self.name = dataset.name if name is None else name
        self._notes: str = ""
        self._results = ResultStore()
        self._style = "stata"
        self._is_display_result = False

    @property
    def name(self) -> str:
        """返回会话名称，省略保存路径时用它生成文件名。"""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        """设置会话名称。数据集自己的名称和主表哈希独立于会话名称。"""
        if not isinstance(value, str):
            raise TypeError("name must be a string")
        if not value.strip():
            raise ValueError("name must not be empty")
        self._name = value

    @property
    def data(self) -> Dataset:
        """返回当前数据集。通过它增删变量会直接改变本次会话的数据。"""
        return self._data

    @data.setter
    def data(self, dataset: Dataset) -> None:
        """允许 tab.data 的增减列运算将原地修改后的同一对象赋回属性。"""
        if dataset is not self._data:
            raise AttributeError("Cannot replace the dataset of an existing session")

    def __add__(self, other: Variable | Dataset | Tabra, /) -> Self:
        """通过会话内的数据集执行加法；+ 和 += 都保留同一个会话。"""
        self._data += other
        return self

    def __sub__(self, name: Hashable, /) -> Self:
        """按名称从当前数据集删除一列。- 和 -= 均返回原会话。"""
        self._data -= name
        return self

    @property
    def index(self) -> pd.RangeIndex:
        """返回当前数据集从零开始的观测行号。"""
        return self.data.index

    @property
    def index_variables(self) -> list[Hashable]:
        """返回当前数据集登记的匹配变量名。"""
        return self.data.index_variables

    def set_index(self, *names: Hashable) -> None:
        """在当前数据集上设置匹配变量，省略名称时清空。"""
        self.data.set_index(*names)

    def xtset(self, panel_var: Hashable | None = None, time_var: Hashable | None = None, *,
              clear: bool = False) -> tuple[Hashable | None, Hashable | None]:
        """登记或查询用于面板估计与状态转移的个体、时间列。"""
        return self.data._xtset(panel_var, time_var, clear=clear)

    @property
    def notes(self) -> str:
        """返回当前会话自己的说明，其他会话可共享数据但另写说明。"""
        return self._notes

    @notes.setter
    def notes(self, text: str) -> None:
        """更新此会话的说明，保存原生包时按 UTF-8 写入 NOTES。"""
        if not isinstance(text, str):
            raise TypeError("notes must be a string")
        self._notes = text

    @cached_property
    def est(self) -> EstAccessor:
        """提供绑定当前会话数据的估计命令。"""
        from ..api.estimation.accessor import EstAccessor
        return EstAccessor(self)

    @property
    def results(self) -> ResultStore:
        """访问本会话的历史和命名估计结果。"""
        return self._results

    @property
    def result(self) -> EstimateResult | None:
        """返回本会话最近一次成功的估计。"""
        return self._results.last

    @property
    def model(self) -> object | None:
        """返回最近的拟合模型。"""
        return self._results._last_model

    def set_style(self, style: str) -> None:
        """设置之后生成的估计报告样式，支持 stata 与 simple。"""
        if style not in ("stata", "simple"):
            raise ValueError("style must be 'stata' or 'simple'")
        self._style = style

    def display_result(self, is_display: bool = True) -> None:
        """设置拟合完成时是否主动展示文本结果。"""
        if not isinstance(is_display, bool):
            raise TypeError("is_display must be bool")
        self._is_display_result = is_display

    def _finalize_result(self, result: EstimateResult, *, command: str, model: object = None) -> EstimateResult:
        """保存一次已完成的拟合并按会话偏好显示。"""
        result._style = self._style
        if self._is_display_result:
            print(result)
        self._results._record(result, command, model)
        return result

    @property
    def table_hash(self) -> str:
        """返回当前主表的哈希，可用于比较两次分析使用的数据。"""
        return self.data.table_hash

    def about(self, is_display: bool = False) -> AboutInfo:
        """返回运行环境报告。脚本可传入 True 打印文本，IPython 可渲染单元格结果。"""
        info = collect_about()
        if is_display:
            get_shell = getattr(sys.modules.get("IPython"), "get_ipython", None)
            if get_shell is None or get_shell() is None:
                print(info)
        return info

    def describe(self, variables: Hashable | list[Hashable] | None = None) -> pd.DataFrame:
        """查看当前数据集的变量定义，参数与 data.describe() 相同。"""
        return self.data.describe(variables)

    def summarize(self, variables: Hashable | list[Hashable] | None = None) -> pd.DataFrame:
        """查看当前数据集的描述统计，参数与 data.summarize() 相同。"""
        return self.data.summarize(variables)

    def head(self, n: int = 5) -> pd.DataFrame:
        """预览当前数据集的前 n 行，默认返回五行原始数据。"""
        return self.data.head(n)

    def save(
        self,
        file_path: Path | str | None = None,
        *,
        extension: str | None = None,
        replace: bool = False,
        **options: Any,
    ) -> Path:
        """保存当前会话。默认写入当前工作目录中的「会话名.tabra」。"""
        from ..data.io import save_data

        return save_data(self, file_path, extension=extension, replace=replace, **options)
