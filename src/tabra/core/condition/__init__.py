#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/__init__.py

"""数据筛选和回归选样共用 Condition。规则在构造时解析，求值时读取当前 Dataset。"""

from .errors import ConditionColumnError, ConditionError, ConditionParameterError, ConditionSyntaxError, ConditionTypeError
from .rule import Condition

__all__ = [
    "Condition", "ConditionError", "ConditionColumnError", "ConditionParameterError",
    "ConditionSyntaxError", "ConditionTypeError",
]
