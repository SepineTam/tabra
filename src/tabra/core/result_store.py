#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/result_store.py

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models.estimate.base import EstimateResult


@dataclass(frozen=True)
class ResultRecord:
    """保存一次成功拟合的命令、结果和模型。"""

    command: str
    result: EstimateResult
    model: object


class ResultStore:
    """当前会话的估计历史与命名结果。"""

    def __init__(self) -> None:
        """新会话从空历史开始。"""
        self._history: list[ResultRecord] = []
        self._named: dict[str, EstimateResult] = {}

    @property
    def last(self) -> EstimateResult | None:
        """返回最近一次成功估计的结果。"""
        return self._history[-1].result if self._history else None

    @property
    def history(self) -> tuple[ResultRecord, ...]:
        """按完成顺序返回历史记录。"""
        return tuple(self._history)

    @property
    def _last_model(self) -> object | None:
        """直接从最后一条记录读取模型，避免复制整段历史。"""
        return self._history[-1].model if self._history else None

    def _record(self, result: EstimateResult, command: str, model: object) -> None:
        """在模型完成后一次性登记。"""
        self._history.append(ResultRecord(command, result, model))

    def store(self, name: str, result: EstimateResult | None = None) -> None:
        """按名称保存给定或最近的结果，同名记录更新为新结果。"""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if result is None:
            result = self.last
        if result is None:
            raise ValueError("No estimation result to store")
        from ..models.estimate.base import EstimateResult
        if not isinstance(result, EstimateResult):
            raise TypeError("result must be an EstimateResult")
        self._named[name] = result

    def get(self, name: str) -> EstimateResult:
        """按名称读取结果，名称不存在时抛 KeyError。"""
        return self._named[name]

    def clear(self) -> None:
        """清除当前会话历史和命名结果。"""
        self._history.clear()
        self._named.clear()
