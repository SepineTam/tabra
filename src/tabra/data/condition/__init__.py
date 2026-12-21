#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/condition/__init__.py

"""兼容从 tabra.data.condition 导入规则的已有代码。实现位于 tabra.core.condition。"""

from ...core.condition import (
    Condition, ConditionColumnError, ConditionError, ConditionParameterError, ConditionSyntaxError, ConditionTypeError,
)

__all__ = [
    "Condition", "ConditionError", "ConditionColumnError", "ConditionParameterError",
    "ConditionSyntaxError", "ConditionTypeError",
]
