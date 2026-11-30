#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/_syntax.py

"""条件入口增加逐行比较、逻辑运算和历史 if 前缀的兼容提示。"""

import ast
import warnings

from ..calculate._syntax import (
    COMPARISON_METHOD, check_operand, choice_kind, is_missing_literal, parameter_name, parse_tokens, tokens_for,
)
from ..calculate.errors import ExpressionSyntaxError, ExpressionTypeError
from .errors import ConditionSyntaxError, ConditionTypeError


def _check_predicate(node: ast.expr) -> None:
    """构造条件时就检查每个逻辑分支，列名和实际类型留到取数时判断。"""
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.BoolOp):
        for child in node.values:
            _check_predicate(child)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _check_predicate(node.operand)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "missing":
        if len(node.args) != 1 or node.keywords:
            raise ConditionSyntaxError("Use missing(column) with exactly one argument")
        check_operand(node.args[0])
    elif isinstance(node, ast.Compare):
        left = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            if isinstance(op, (ast.In, ast.NotIn)):
                check_operand(left)
                if isinstance(right, ast.List):
                    kinds = {choice_kind(item) for item in right.elts} - {None}
                    if len(kinds) > 1:
                        raise ConditionTypeError(f"An 'in' list must use a single type, got {sorted(kinds)}")
                elif parameter_name(right) is None:
                    raise ConditionSyntaxError("Use a list or @parameter after 'in'")
            elif COMPARISON_METHOD.get(type(op)) in ("eq", "ne") and (is_missing_literal(left) or is_missing_literal(right)):
                if is_missing_literal(left) and is_missing_literal(right):
                    raise ConditionSyntaxError("Compare a column or expression with missing")
                check_operand(right if is_missing_literal(left) else left)
            elif type(op) in COMPARISON_METHOD:
                check_operand(left)
                check_operand(right)
            else:
                raise ConditionSyntaxError("Unsupported comparison")
            left = right
    else:
        raise ConditionSyntaxError("Expected a column, a comparison or missing(column)")


def parse_condition(expression: str) -> ast.expr:
    """对开头的 if 发出兼容提示，再按“比较、非、与、或”的顺序解析。"""
    tokens = tokens_for(expression)
    if tokens and tokens[0]["name"] == "if":
        warnings.warn(
            "Condition('if x > 0') reads as the condition of a condition. "
            "Write Condition('x > 0') for the same rule. "
            "Support for the leading 'if' may be removed in a future version.",
            FutureWarning,
            stacklevel=3,
        )
        tokens = tokens[1:]
    if not tokens:
        raise ConditionSyntaxError("Expected a condition after 'if'" if expression.strip() else "Empty condition")

    try:
        return parse_tokens(expression, tokens, _check_predicate)
    except ExpressionSyntaxError as error:
        raise ConditionSyntaxError(str(error)) from error
    except ExpressionTypeError as error:
        raise ConditionTypeError(str(error)) from error
