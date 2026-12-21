#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/_evaluation.py

"""字符串公式和符号表达式共用的按列计算。"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from ...data._dates import date_value
from ...data.dataset import Dataset
from ...data.operations import arithmetic_values, unary_values
from ._builtins import PORTABLE_HELPERS
from ._syntax import ARITHMETIC_METHOD, bound_source, is_date_call, literal, parameter_name, registered_call
from ._values import _prepare_column, call_custom, parameter, result_series, scalar_value
from .errors import ExpressionColumnError, ExpressionParameterError, ExpressionSyntaxError, ExpressionTypeError
from .registry import FunctionSpec


@dataclass
class _Operand:
    """待比较或运算的一列原值，以及用于检查和报错的类型与来源。"""

    values: pd.Series
    kind: str
    source: str
    native: pd.Series | None = None


class ValueEvaluation:
    """一次求值共用当前行号和已读取的列，下次求值重新取数。"""

    column_error: type[Exception] = ExpressionColumnError
    parameter_error: type[KeyError] = ExpressionParameterError
    type_error: type[TypeError] = ExpressionTypeError
    syntax_error: type[ValueError] = ExpressionSyntaxError
    prepare = staticmethod(_prepare_column)

    def __init__(
        self, data: Dataset, params: Mapping[str, object] | None, *, shared: ValueEvaluation | None = None,
    ):
        """同一次写入的筛选和公式共用原列及统计量，按各自语义准备比较类型。"""
        if params is not None and not isinstance(params, Mapping):
            raise self.type_error("params must be a mapping of parameter names to values")
        self.data = data
        self.params = params
        self.index = data.index
        self.raw_columns: dict[str, pd.Series] = {} if shared is None else shared.raw_columns
        self.columns: dict[str, _Operand] = {}
        self.statistics: dict[tuple[str, str], object] = {} if shared is None else shared.statistics

    def _column_values(self, name: str) -> pd.Series:
        """每次求值按原名读取一次数据，保留原列类型用于按类型判断。"""
        if name not in self.raw_columns:
            try:
                self.raw_columns[name] = self.data.get_variable(name).values
            except KeyError as error:
                raise self.column_error(f"Unknown column {name!r}") from error
            except ValueError as error:
                raise self.column_error(f"Column {name!r}: {error}") from error
        return self.raw_columns[name]

    def _column(self, name: str) -> _Operand:
        """比较或运算时才按列类型准备操作数。"""
        if name not in self.columns:
            raw, kind = self.prepare(self._column_values(name))
            self.columns[name] = _Operand(raw, kind, name, self._column_values(name))
        return self.columns[name]

    def _raw_values(self, node: ast.expr) -> pd.Series:
        """检查缺失或向函数传参时直接读取原列，表达式则先计算其值。"""
        return self._column_values(node.id) if isinstance(node, ast.Name) else self._operand(node).values

    def _call_function(self, spec: FunctionSpec, arg: ast.expr, *options: object) -> object:
        """将当前列传入解析时确定的函数，保留原始存储类型。"""
        values = self._raw_values(arg)
        try:
            if spec.name in PORTABLE_HELPERS:
                return spec.implementation(values, *options)
            return call_custom(spec.implementation, spec.name, spec.kind, values)
        except (ValueError, TypeError, ArithmeticError, KeyError) as error:
            raise self.type_error(f"{spec.name}(): {error}") from error

    def _bound_value(self, node: ast.expr) -> object:
        """取得标量。每次求值仅计算一次同一列的同一统计量，下次使用时重新取数。"""
        name = parameter_name(node)
        try:
            if name is not None:
                return parameter(self.params, name)
            spec = registered_call(node)
            if spec is not None and spec.kind == "aggregate":
                arg = node.args[0]
                key = (spec.name, ast.dump(arg))
                if key not in self.statistics:
                    self.statistics[key] = self._call_function(spec, arg)
                return self.statistics[key]
            if is_date_call(node):
                return date_value(self._bound_value(node.args[0]))
            return literal(node)
        except KeyError as error:
            raise self.parameter_error(*error.args) from error
        except (ValueError, TypeError, OverflowError) as error:
            raise self.type_error(str(error)) from error

    def _operand(self, node: ast.expr) -> _Operand:
        """读取列或字面量，也可逐行计算数值表达式。除数为零时结果为缺失。"""
        if isinstance(node, ast.Name):
            return self._column(node.id)
        if isinstance(node, ast.Call):
            spec = registered_call(node)
            if spec is not None and spec.kind == "elementwise":
                options = [self._bound_value(arg) for arg in node.args[1:]]
                native = self._call_function(spec, node.args[0], *options)
                values, kind = _prepare_column(native)
                return _Operand(values, kind, f"{spec.name}(...)", native)
            try:
                value, kind = scalar_value(self._bound_value(node))
            except TypeError as error:
                raise self.type_error(str(error)) from error
            return _Operand(pd.Series(value, index=self.index, dtype=object), kind, bound_source(node))
        if isinstance(node, ast.Constant):
            value, kind = scalar_value(node.value)
            return _Operand(pd.Series(value, index=self.index, dtype=object), kind, repr(node.value))
        if isinstance(node, ast.UnaryOp):
            value = self._operand(node.operand)
            if value.kind not in {"number", "indicator", "boolean", "null"}:
                raise self.type_error(f"Expected a number, got {value.source!r} ({value.kind})")
            result = unary_values(value.values, negative=isinstance(node.op, ast.USub))
            return _Operand(result, "number", value.source)
        if isinstance(node, ast.BinOp):
            left, right = self._operand(node.left), self._operand(node.right)
            if any(item.kind not in {"number", "indicator", "boolean", "null"} for item in (left, right)):
                raise self.type_error(f"Arithmetic requires numbers: {left.source} ({left.kind}), "
                                         f"{right.source} ({right.kind})")
            try:
                result = arithmetic_values(left.values, right.values, ARITHMETIC_METHOD[type(node.op)])
            except (TypeError, ArithmeticError) as error:
                raise self.type_error(f"Cannot calculate {left.source} and {right.source}: {error}") from error
            return _Operand(result, "number", "arithmetic expression")
        raise self.syntax_error("Expected a column, literal or numeric expression")

    def result(self, node: ast.expr) -> pd.Series:
        """给调用方独立的逐行结果，直接引用列时保留原 dtype，聚合标量沿行号展开。"""
        operand = self._operand(node)
        if operand.native is not None:
            return operand.native.copy()
        return result_series(operand.values, operand.kind).copy()
