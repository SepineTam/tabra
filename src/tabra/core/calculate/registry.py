#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/registry.py

"""计算函数注册表。注册在当前 Python 进程生效，同名列仍可独立引用。"""

from collections.abc import Callable
from dataclasses import dataclass
from inspect import signature
from keyword import iskeyword
from threading import RLock
from typing import Literal, TypeVar

import pandas as pd

FunctionKind = Literal["elementwise", "aggregate"]
SeriesFunction = Callable[[pd.Series], object]
_F = TypeVar("_F", bound=SeriesFunction)


@dataclass(frozen=True)
class FunctionSpec:
    """一个规范名称对应一项计算，全部别名共享该项。"""

    name: str
    kind: FunctionKind
    implementation: SeriesFunction


_functions: dict[str, FunctionSpec] = {}
_lock = RLock()


def function(
    *, kind: FunctionKind, name: str | None = None, aliases: tuple[str, ...] = (),
) -> Callable[[_F], _F]:
    """将一个接收 Series 的 Python 函数登记为表达式函数，返回原函数。

    elementwise 返回与输入行索引相同的 Series，aggregate 返回一个标量。
    默认使用 Python 函数名。名字和别名一次性登记，重名时抛出 ValueError。
    """
    if kind not in ("elementwise", "aggregate"):
        raise ValueError("kind must be 'elementwise' or 'aggregate'")
    if isinstance(aliases, str):
        raise TypeError("aliases must be a sequence of function names")

    def register(implementation: _F) -> _F:
        """检查函数、名称和全部别名后一起发布，避免部分注册。"""
        canonical = implementation.__name__ if name is None else name
        names = (canonical, *aliases)
        for item in names:
            if (not isinstance(item, str) or not item.isidentifier() or iskeyword(item)
                    or item in {"date", "missing"} or item.startswith("__tabra_")):
                raise ValueError(f"Invalid or reserved calculation function name {item!r}")
        if len(set(names)) != len(names):
            raise ValueError("A function name and its aliases must be distinct")
        try:
            signature(implementation).bind(object())
        except (ValueError, TypeError) as error:
            raise TypeError("A calculation function must accept one positional Series") from error
        spec = FunctionSpec(canonical, kind, implementation)
        with _lock:
            for item in names:
                if item in _functions:
                    raise ValueError(f"Calculation function {item!r} is already registered")
            _functions.update(dict.fromkeys(names, spec))
        return implementation

    return register


def lookup(name: str) -> FunctionSpec | None:
    """按确切的名称或别名读取已注册的函数。"""
    return _functions.get(name)
