#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/expression.py

"""公式和 cal 使用同一棵表达式树，求值时才从 Dataset 取数。"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import Self

import pandas as pd

from ...data.dataset import Dataset
from ._evaluation import ValueEvaluation
from ._syntax import check_operand, is_missing_literal, parse_tokens, tokens_for
from ._values import scalar_value
from .errors import ExpressionTypeError
from .registry import FunctionSpec, lookup


def _check_value(node: ast.expr) -> None:
    """缺失可以单独用作赋值公式，其他节点遵循共享计算语法。"""
    if not is_missing_literal(node):
        check_operand(node)


class Expression:
    """可复用的逐行值表达式，例如 Expression("2 * mpg + mean(price)")。

    公式字符串中的 ^ 与 ** 都是幂。Python 构造 cal 表达式时，使用 ** 或显式括号指定幂的优先级。
    """

    def __init__(self, text: str):
        """解析公式。字符串里的 ^ 和 ** 都按数学幂的优先级处理。"""
        if not isinstance(text, str):
            raise ExpressionTypeError("Expression requires a formula string")
        self._tree = parse_tokens(text, tokens_for(text), _check_value)

    @classmethod
    def _from_tree(cls, tree: ast.expr) -> Self:
        """从计算器生成的节点构造表达式，沿用公式入口的检查。"""
        _check_value(tree)
        expr = cls.__new__(cls)
        expr._tree = tree
        return expr

    @staticmethod
    def _node(value: object) -> ast.expr:
        """引用已有表达式，或把 Python 标量表示成一个值节点。"""
        if isinstance(value, Expression):
            return value._tree
        scalar, kind = scalar_value(value)
        return ast.Constant(value=None if kind == "null" else scalar)

    @classmethod
    def from_value(cls, value: object) -> Self:
        """字符串作为公式，其余标量作为常量，已有表达式直接复用。"""
        if isinstance(value, cls):
            return value
        return cls(value) if isinstance(value, str) else cls._from_tree(cls._node(value))

    def evaluate(self, data: Dataset, *, params: Mapping[str, object] | None = None) -> pd.Series:
        """在当前完整数据集上求值，返回与观测行号一致的独立 Series。"""
        if not isinstance(data, Dataset):
            raise ExpressionTypeError("evaluate() requires a Dataset")
        return self._evaluate_on(ValueEvaluation(data, params))

    def _evaluate_on(self, evaluation: ValueEvaluation) -> pd.Series:
        """在一次独立计算或一次条件写入已有的取数上下文中求值。"""
        return evaluation.result(self._tree)

    def _binary(self, op: ast.operator, other: object, *, reverse: bool = False) -> Expression:
        """组合算术表达式，保留参与运算的左右顺序。"""
        left, right = self._tree, self._node(other)
        if reverse:
            left, right = right, left
        return self._from_tree(ast.BinOp(left=left, op=op, right=right))

    def __add__(self, other: object) -> Expression:
        """构造加法。"""
        return self._binary(ast.Add(), other)

    def __radd__(self, other: object) -> Expression:
        """构造左侧为外部值的加法。"""
        return self._binary(ast.Add(), other, reverse=True)

    def __sub__(self, other: object) -> Expression:
        """构造减法。"""
        return self._binary(ast.Sub(), other)

    def __rsub__(self, other: object) -> Expression:
        """构造左侧为外部值的减法。"""
        return self._binary(ast.Sub(), other, reverse=True)

    def __mul__(self, other: object) -> Expression:
        """构造乘法。"""
        return self._binary(ast.Mult(), other)

    def __rmul__(self, other: object) -> Expression:
        """构造左侧为外部值的乘法。"""
        return self._binary(ast.Mult(), other, reverse=True)

    def __truediv__(self, other: object) -> Expression:
        """构造除法。"""
        return self._binary(ast.Div(), other)

    def __rtruediv__(self, other: object) -> Expression:
        """构造左侧为外部值的除法。"""
        return self._binary(ast.Div(), other, reverse=True)

    def __pow__(self, other: object) -> Expression:
        """构造幂。Python 复合表达式中使用 ** 可以保留幂的优先级。"""
        return self._binary(ast.Pow(), other)

    def __rpow__(self, other: object) -> Expression:
        """构造以外部值为底数的幂。"""
        return self._binary(ast.Pow(), other, reverse=True)

    __xor__ = __pow__
    __rxor__ = __rpow__

    def __neg__(self) -> Expression:
        """构造取负表达式。"""
        return self._from_tree(ast.UnaryOp(op=ast.USub(), operand=self._tree))

    def __pos__(self) -> Expression:
        """构造带正号的数值表达式。"""
        return self._from_tree(ast.UnaryOp(op=ast.UAdd(), operand=self._tree))

    def __bool__(self) -> bool:
        """阻止 Python 在表达式尚未绑定数据时直接判断真假。"""
        raise ExpressionTypeError("Evaluate the expression on a Dataset before testing its values")


class _Function:
    """已注册函数的符号入口，支持 cal.log.price 和 cal.log(cal.price + 1)。"""

    def __init__(self, spec: FunctionSpec):
        """保存函数的规范名称，使别名产生相同的调用。"""
        self._spec = spec

    def __call__(self, value: object) -> Expression:
        """列名和表达式均可作为函数参数。"""
        arg = cal[value]._tree if isinstance(value, str) else Expression._node(value)
        name = ast.Call(func=ast.Name(id="__tabra_param__", ctx=ast.Load()),
                        args=[ast.Constant(self._spec.name)], keywords=[])
        return Expression._from_tree(ast.Call(func=name, args=[arg], keywords=[]))

    def __getattr__(self, name: str) -> Expression:
        """点号后面的列名作为该函数的唯一参数。"""
        if name.startswith("_"):
            raise AttributeError(name)
        return self(name)


class _Calculator:
    """cal 的列名和函数名都在使用时解析。"""

    def __getitem__(self, name: str) -> Expression:
        """按确切字符串引用列，支持中文、空格及与函数同名的列。"""
        if not isinstance(name, str):
            raise TypeError("cal[...] requires a column name string")
        return Expression._from_tree(ast.Name(id=name, ctx=ast.Load()))

    def __getattr__(self, name: str) -> Expression | _Function:
        """已登记的名字返回函数入口，其余名字表示列。"""
        if name.startswith("_"):
            raise AttributeError(name)
        spec = lookup(name)
        return _Function(spec) if spec is not None else self[name]


cal = _Calculator()
