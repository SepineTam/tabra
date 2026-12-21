#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/rule.py

"""按原始列值逐行计算条件。中间结果可为未知，最终筛选时未知行取 False。"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from itertools import product
import operator
from typing import Self

import pandas as pd

from ...data.dataset import Dataset
from ..calculate._evaluation import ValueEvaluation
from ..calculate._syntax import COMPARISON_METHOD, is_missing_literal
from ._bindings import choice_values, column_predicate, compatible_kinds, condition_operand
from ._syntax import bind_prefixes, matching_names, parse_condition, prefixes
from .errors import ConditionColumnError, ConditionParameterError, ConditionSyntaxError, ConditionTypeError


class _Evaluation(ValueEvaluation):
    """复用值计算，额外按条件的类型和三值逻辑比较各行。"""

    column_error = ConditionColumnError
    parameter_error = ConditionParameterError
    type_error = ConditionTypeError
    syntax_error = ConditionSyntaxError
    prepare = staticmethod(condition_operand)

    def _compare(self, left: ast.expr, op: ast.cmpop, right: ast.expr) -> pd.Series:
        """显式判断 missing 返回确定值，普通比较在存在缺失的行保留未知。"""
        if is_missing_literal(left) or is_missing_literal(right):
            operand = right if is_missing_literal(left) else left
            missing = self._raw_values(operand).isna().astype("boolean")
            return ~missing if isinstance(op, (ast.NotEq, ast.IsNot)) else missing

        first = self._operand(left)
        if isinstance(op, (ast.In, ast.NotIn)):
            items = [self._bound_value(item) for item in right.elts] if isinstance(right, ast.List) else self._bound_value(right)
            try:
                choices, kind = choice_values(items)
            except TypeError as error:
                raise ConditionTypeError(str(error)) from error
            if kind is not None and not compatible_kinds(first.kind, kind):
                raise ConditionTypeError(f"{first.source!r} is {first.kind}, but the list contains {kind}")
            matched = first.values.isin(pd.Series(choices, dtype=object)).astype("boolean")
            matched = matched.mask(first.values.isna())
            return ~matched if isinstance(op, ast.NotIn) else matched

        second = self._operand(right)
        if not compatible_kinds(first.kind, second.kind):
            raise ConditionTypeError(f"Cannot compare {first.source!r} ({first.kind}) "
                                     f"with {second.source!r} ({second.kind})")
        valid = first.values.notna() & second.values.notna()
        try:
            method = getattr(first.values[valid], COMPARISON_METHOD[type(op)])
            result = method(second.values[valid])
        except (TypeError, ArithmeticError) as error:
            raise ConditionTypeError(f"Cannot compare {first.source!r} with {second.source!r}: {error}") from error
        return result.astype("boolean").reindex(self.index)

    def predicate(self, node: ast.expr) -> pd.Series:
        """按表达式树组合 pandas 可空布尔列，同时保留与、或、非的三值逻辑。"""
        if isinstance(node, ast.UnaryOp):
            return ~self.predicate(node.operand)
        if isinstance(node, ast.BoolOp):
            combine = operator.and_ if isinstance(node.op, ast.And) else operator.or_
            result = self.predicate(node.values[0])
            for child in node.values[1:]:
                result = combine(result, self.predicate(child))
            return result
        if patterns := prefixes(node):
            try:
                matches = [matching_names(self.data._table.columns, prefix) for prefix in patterns]
            except KeyError as error:
                raise ConditionColumnError(error.args[0]) from error
            selected = pd.Series(True, index=self.index, dtype="boolean")
            for names in product(*matches):
                selected &= self.predicate(bind_prefixes(node, dict(zip(patterns, names, strict=True))))
            return selected
        if isinstance(node, ast.Name):
            return column_predicate(self._column_values(node.id))
        if isinstance(node, ast.Call):
            return self._raw_values(node.args[0]).isna().astype("boolean")
        if isinstance(node, ast.Compare):
            result = self._compare(node.left, node.ops[0], node.comparators[0])
            for left, op, right in zip(node.comparators[:-1], node.ops[1:], node.comparators[1:], strict=True):
                result &= self._compare(left, op, right)
            return result
        raise ConditionSyntaxError("Expected a row condition")


class Condition:
    """可复用的逐行筛选规则，例如 Condition("收入 > 50")。

    直接写筛选表达式即可。开头多写 if 仍可正常解析，构造时会发出 FutureWarning。
    单写列名时，布尔变量（含非缺失编码全为 0/1 的数值列）按真假筛选，缺失保留为未知。
    其他列按是否有值判断。显式比较可直接使用指示变量的原始编码。
    按原始编码比较。== 和 is 表示值相等，!=、is not 和 not is 表示不等。
    单个 = 表示赋值，在条件中会报错。missing(收入) 与 收入 == missing 都选缺失行，
    加引号的 "missing" 是文字。列名包含空格或运算符时可用反引号括住。

    支持四则、整除、取余、幂和已注册函数的嵌套，如 sqrt(abs(x)) 或 median(x)。
    ln 和 log 都取自然对数，log10 取十进对数。
    exp 计算 e 的 x 次方。对非正数取对数或指数溢出时，该行的函数值为缺失。
    支持链式比较、in / not in 以及括号。普通比较在缺失行得到
    未知，依次完成非、与、或之后才将剩余的未知转为 False。两条已建好的条件
    可以用 &、|、~ 组合，evaluate(tab.data) 返回与行号对齐的布尔 Series。
    age_* > 18 要求每个 age_ 前缀列均通过该比较，零匹配报错。

    date(2025)、date("2025Q1")、date("2025-03") 生成相应精度的日历期间。
    date("2025-03-01") 表示当日零点，可以同无时区的日期时间列比较。
    期间比较要求频率相同。带时区的时间戳之间按实际时刻比较。
    @cutoff 只从 evaluate(data, params={"cutoff": ...}) 读取。in @codes 使用一维集合中的值。
    mean(mpg) 和 @mean(mpg) 均取得当前整列非缺失值的平均数。全部缺失时该统计量为缺失。
    """

    def __init__(self, expression: str):
        """解析并检查字符串语法。访问具体变量和校验列类型在 evaluate() 时进行。"""
        if not isinstance(expression, str):
            raise ConditionTypeError("Condition requires an expression string")
        self._tree = parse_condition(expression)
        self._display = f"{type(self).__name__}({expression.strip()!r})"

    @classmethod
    def _from_tree(cls, tree: ast.expr, display: str) -> Self:
        """复用已解析的子条件构造新的组合条件。"""
        condition = cls.__new__(cls)
        condition._tree = tree
        condition._display = display
        return condition

    def __repr__(self) -> str:
        """在 Notebook 中展示原表达式与组合顺序，便于核对样本条件。"""
        return self._display

    def __and__(self, other: Condition) -> Self:
        """组合两个必须同时满足的条件。"""
        if not isinstance(other, Condition):
            return NotImplemented
        return self._from_tree(ast.BoolOp(op=ast.And(), values=[self._tree, other._tree]), f"({self!r} & {other!r})")

    def __or__(self, other: Condition) -> Self:
        """组合两个至少满足一个的条件。"""
        if not isinstance(other, Condition):
            return NotImplemented
        return self._from_tree(ast.BoolOp(op=ast.Or(), values=[self._tree, other._tree]), f"({self!r} | {other!r})")

    def __invert__(self) -> Self:
        """对每一行取反，同时保留未知。"""
        return self._from_tree(ast.UnaryOp(op=ast.Not(), operand=self._tree), f"~{self!r}")

    def __bool__(self) -> bool:
        """防止 Python 的标量 if、and 或 or 意外丢弃一部分逐行条件。"""
        raise ConditionTypeError("A Condition is row-wise. Use &, | or ~, then evaluate(dataset)")

    def __eq__(self, other: object) -> bool:
        """阻止未求值的行条件经对象比较变为单个 True/False 再广播写入。"""
        raise ConditionTypeError("Use the Condition directly as a row mask, or compare its evaluate(data) result")

    __ne__ = __eq__

    def evaluate(self, data: Dataset, *, params: Mapping[str, object] | None = None) -> pd.Series:
        """返回逐行布尔列。@name 从 params 取值，普通名称始终查找数据列。"""
        if not isinstance(data, Dataset):
            raise ConditionTypeError("evaluate() requires a Dataset, for example tab.data")
        return self._mask(data, params)

    def _mask(
        self, data: Dataset, params: Mapping[str, object] | None, *, shared: ValueEvaluation | None = None,
    ) -> pd.Series:
        """比较并生成最终布尔列。作为写入条件时沿用同一次值计算的读取缓存。"""
        result = _Evaluation(data, params, shared=shared).predicate(self._tree)
        return result.fillna(False).astype(bool).rename(None)

    def to_pandas_code(self) -> str:
        """返回可在 Notebook 中运行的 Python 源码，使用 DataFrame 变量 df 并生成布尔列 mask。

        转写使用已检查过的条件树，只读取表达式涉及的列。生成的代码仅依赖 pandas 和 NumPy，
        mask 按输入 df 原来的行顺序和索引返回。单独引用 @name 参数时还需提供 params 字典。
        @mean(column) 直接使用传入的 df，不需要额外参数。
        导出时引用的自定义函数通过 functions 字典按注册名称提供。
        参数值始终作为数据传递。生成源码本身不会执行它。
        """
        from ._codegen import pandas_code

        return pandas_code(self._tree)
