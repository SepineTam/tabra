#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/__init__.py

from importlib import import_module
from typing import TYPE_CHECKING

from .dataset import Dataset
from .types import VariableType
from .variable import Variable

if TYPE_CHECKING:
    from .condition import (
        Condition, ConditionColumnError, ConditionError, ConditionParameterError, ConditionSyntaxError, ConditionTypeError,
    )

__all__ = [
    "Dataset", "Variable", "VariableType", "Condition",
    "ConditionError", "ConditionSyntaxError", "ConditionColumnError", "ConditionTypeError", "ConditionParameterError",
]


def __getattr__(name: str) -> object:
    """按需提供旧的条件入口，使数据类型初始化时无需反向导入 core。"""
    if name != "condition" and name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(".condition", __name__)
    return module if name == "condition" else getattr(module, name)


def __dir__() -> list[str]:
    """让交互环境仍能列出按需加载的公共名称。"""
    return sorted(set(globals()) | set(__all__) | {"condition"})
