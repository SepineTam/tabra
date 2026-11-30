#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/errors.py

"""筛选与模型可以捕获同一组条件错误。"""


class ConditionError(Exception):
    """筛选条件解析或求值失败。"""


class ConditionSyntaxError(ConditionError, ValueError):
    """条件不完整，或含有当前语法不支持的写法。"""


class ConditionTypeError(ConditionError, TypeError):
    """条件的输入或运算对象类型不匹配。"""


class ConditionColumnError(ConditionError):
    """条件中的列名不存在，或同一名字匹配了多列。"""


class ConditionParameterError(ConditionError, KeyError):
    """表达式引用了调用时没有提供的外部参数。"""
