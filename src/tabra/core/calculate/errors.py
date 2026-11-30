#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/errors.py

"""值表达式在解析、绑定数据和执行计算时使用的异常。"""


class ExpressionError(Exception):
    """值表达式解析或求值失败。"""


class ExpressionSyntaxError(ExpressionError, ValueError):
    """表达式不完整或使用了不支持的语法。"""


class ExpressionTypeError(ExpressionError, TypeError):
    """输入类型或函数返回值与表达式约定不符。"""


class ExpressionColumnError(ExpressionError):
    """列名不存在或无法唯一定位。"""


class ExpressionParameterError(ExpressionError, KeyError):
    """未提供表达式引用的外部参数。"""
