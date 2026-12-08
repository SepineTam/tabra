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
import warnings

import pandas as pd

from ...data.dataset import Dataset
from ._evaluation import ValueEvaluation
from ._syntax import check_operand, is_missing_literal, parse_tokens, tokens_for
from ._values import scalar_value
from .errors import ExpressionSyntaxError, ExpressionTypeError
from .registry import FunctionSpec, lookup


def _check_value(node: ast.expr) -> None:
    """缺失可以单独用作赋值公式，其他节点遵循共享计算语法。"""
    if isinstance(node, (ast.Compare, ast.BoolOp)) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
        raise ExpressionSyntaxError("To generate a boolean column, pass your comparison as Condition(formula)")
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
        if not pd.api.types.is_scalar(value):
            raise ExpressionTypeError("Expected a formula, cal expression or scalar; add a Series with Variable")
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

    def __floordiv__(self, other: object) -> Expression:
        """按行计算向下取整的商。"""
        return self._binary(ast.FloorDiv(), other)

    def __rfloordiv__(self, other: object) -> Expression:
        """计算外部值除以当前列的整数商。"""
        return self._binary(ast.FloorDiv(), other, reverse=True)

    def __mod__(self, other: object) -> Expression:
        """按行计算余数。"""
        return self._binary(ast.Mod(), other)

    def __rmod__(self, other: object) -> Expression:
        """计算外部值除以当前列的余数。"""
        return self._binary(ast.Mod(), other, reverse=True)

    def __pow__(self, other: object) -> Expression:
        """构造幂。Python 复合表达式中使用 ** 可以保留幂的优先级。"""
        return self._binary(ast.Pow(), other)

    def __rpow__(self, other: object) -> Expression:
        """构造以外部值为底数的幂。"""
        return self._binary(ast.Pow(), other, reverse=True)

    def __xor__(self, other: object) -> Expression:
        """兼容 Python 中的 ^ 写法，提醒其组合优先级与公式字符串不同。"""
        warnings.warn("Python parses + before ^. Use ** for powers in cal expressions.", SyntaxWarning, stacklevel=2)
        return self ** other

    def __rxor__(self, other: object) -> Expression:
        """兼容外部底数的 ^ 写法。"""
        warnings.warn("Python parses + before ^. Use ** for powers in cal expressions.", SyntaxWarning, stacklevel=2)
        return self.__rpow__(other)

    def __abs__(self) -> Expression:
        """让 Python abs(cal.x) 与公式 abs(x) 使用同一个逐行计算。"""
        return cal.abs(self)

    def __round__(self, ndigits: int = 0) -> Expression:
        """支持 Python round(cal.x, 2) 的列运算写法。"""
        return cal.round(self, ndigits)

    def __neg__(self) -> Expression:
        """构造取负表达式。"""
        return self._from_tree(ast.UnaryOp(op=ast.USub(), operand=self._tree))

    def __pos__(self) -> Expression:
        """构造带正号的数值表达式。"""
        return self._from_tree(ast.UnaryOp(op=ast.UAdd(), operand=self._tree))

    def __bool__(self) -> bool:
        """阻止 Python 在表达式尚未绑定数据时直接判断真假。"""
        raise ExpressionTypeError("Evaluate the expression on a Dataset before testing its values")

    def __eq__(self, other: object) -> bool:
        """阻止未求值的列被当作普通 Python 对象比较，避免把单一布尔值写入所有行。"""
        raise ExpressionTypeError("For row comparisons, put the comparison in Condition(...) or compare expr.evaluate(data)")

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__


class _Function:
    """已注册函数的符号入口，支持 cal.log.price 和 cal.log(cal.price + 1)。"""

    def __init__(self, spec: FunctionSpec):
        """保存函数的规范名称，使别名产生相同的调用。"""
        self._spec = spec

    def __call__(self, value: object) -> Expression:
        """列名和表达式均可作为函数参数。"""
        if not isinstance(value, (str, Expression)) and not pd.api.types.is_scalar(value):
            raise ExpressionTypeError(f"{self._spec.name}() expects a column name or a cal expression")
        arg = cal[value]._tree if isinstance(value, str) else Expression._node(value)
        name = ast.Call(func=ast.Name(id="__tabra_param__", ctx=ast.Load()),
                        args=[ast.Constant(self._spec.name)], keywords=[])
        return Expression._from_tree(ast.Call(func=name, args=[arg], keywords=[]))

    def __getattr__(self, name: str) -> Expression:
        """点号后面的列名作为该函数的唯一参数。"""
        if name.startswith("_"):
            raise AttributeError(name)
        return self(name)


class _RoundFunction(_Function):
    """round 的第二个参数明确表示小数位数。"""

    def __call__(self, value: object, ndigits: int = 0) -> Expression:
        """与字符串 round(x, ndigits) 共用相同的校验和求值。"""
        node = super().__call__(value)._tree
        node.args.append(Expression._node(ndigits))
        return Expression._from_tree(node)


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
        if spec is not None and spec.name == "round":
            return _RoundFunction(spec)
        return _Function(spec) if spec is not None else self[name]


cal = _Calculator()
