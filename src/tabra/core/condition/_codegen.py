#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/condition/_codegen.py

"""把经过语法检查的 Condition 表达式树转成可单独运行的 pandas 代码。"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from inspect import getsource
from textwrap import indent

import pandas as pd

from ...data._dates import calendar_value, date_value, period_text
from ...data.operations import (
    apply_numeric_function, arithmetic_values, decimal_arithmetic, sparse_values, unary_values, wide_integer_divide,
)
from ...data.summary import numeric_mean
from ...data.types import is_boolean_variable
from ..calculate._builtins import (
    PORTABLE_HELPERS, column_sd, column_total, column_variance, exact_unary, numeric_sample, round_column, round_down, round_up,
    sample_dispersion,
)
from ..calculate._syntax import (
    ARITHMETIC_METHOD, COMPARISON_METHOD, bound_source, is_date_call, is_missing_literal, literal, literal_kind,
    parameter_name, registered_call,
)
from ..calculate._values import _prepare_column, call_custom, parameter, scalar_value
from ..calculate.registry import FunctionSpec
from ._bindings import choice_values, column_predicate, compatible_kinds, condition_operand
from ._syntax import bind_prefixes, matching_names, prefixes


_STATISTIC_IMPORTS = {
    numeric_mean: ("from decimal import localcontext", "from math import inf", "from statistics import mean"),
    column_total: ("from decimal import localcontext", "from fractions import Fraction", "from math import inf, fsum"),
    sample_dispersion: ("from collections.abc import Callable", "from math import inf"),
    exact_unary: ("from collections.abc import Callable",),
    column_sd: ("from statistics import stdev",),
    column_variance: ("from statistics import variance",),
    round_down: ("from math import floor",),
    round_up: ("from math import ceil",),
    round_column: ("from decimal import ROUND_HALF_EVEN, localcontext",),
}


@dataclass(frozen=True)
class _Value:
    """生成的 Series 变量名、类型表达式和报错所用的来源名称。"""

    values: str
    kind: str
    source: str


def _constant(value: str | int | float | bool | None) -> str:
    """生成 Python 字面量，特别处理解析科学计数法后超出浮点范围的常量。"""
    if isinstance(value, float) and abs(value) == float("inf"):
        return f"float({str(value)!r})"
    return repr(value)


class _PandasCode:
    """为一次转写保存列绑定和运算语句。运算符取自与求值器共用的映射。"""

    def __init__(self) -> None:
        """为每个生成块单独分配局部名称。"""
        self.columns: dict[str, _Value] = {}
        self.typed_columns: set[str] = set()
        self.lines: list[str] = []
        self.counter = 0
        self.operands: dict[ast.expr, _Value] = {}
        self.statistics: dict[tuple[str, str], str] = {}
        self.uses_positions = False
        self.helpers = set()

    def assign(self, prefix: str, expression: str) -> str:
        """为中间结果生成一次赋值，便于在 Notebook 中逐项核对。"""
        self.counter += 1
        name = f"{prefix}_{self.counter}"
        self.lines.append(f"{name} = {expression}")
        return name

    def reject_if(self, test: str, error: str) -> None:
        """数据相关的类型检查在生成代码运行时进行。"""
        self.lines.extend([f"if {test}:", f"    raise TypeError({error!r})"])

    def call_function(self, spec: FunctionSpec, arg: ast.expr, *options: str) -> str:
        """内置函数随源码导出；外部函数使用显式传入的函数表。"""
        self.uses_positions = True
        values = self.operand(arg, typed=False).values
        if spec.name in PORTABLE_HELPERS:
            self.helpers.update(PORTABLE_HELPERS[spec.name])
            return f"{spec.implementation.__name__}({', '.join((values, *options))})"
        self.helpers.add(call_custom)
        return f"call_custom(functions[{spec.name!r}], {spec.name!r}, {spec.kind!r}, {values})"

    def bound(self, node: ast.expr) -> str:
        """生成按键读取外部参数的代码，代码中只出现参数名。"""
        name = parameter_name(node)
        if name is not None:
            self.helpers.add(parameter)
            return f"parameter(params, {name!r})"
        spec = registered_call(node)
        if spec is not None and spec.kind == "aggregate":
            arg = node.args[0]
            key = (spec.name, ast.dump(arg))
            if key not in self.statistics:
                self.statistics[key] = self.assign("statistic", self.call_function(spec, arg))
            return self.statistics[key]
        if is_date_call(node):
            arg = node.args[0]
            if parameter_name(arg) is None:
                value, _ = calendar_value(literal(arg))
                if isinstance(value, pd.Period):
                    return f"pd.Period({period_text(value)!r}, freq={value.freqstr!r})"
                return f"pd.Timestamp({value.isoformat()!r})"
            self.helpers.update((calendar_value, date_value))
            return f"date_value({self.bound(arg)})"
        return _constant(literal(node))

    def operand(self, node: ast.expr, *, typed: bool = True) -> _Value:
        """生成列、常量或四则运算；同一列只从 df 中提取一次。"""
        if isinstance(node, ast.Name):
            if node.id not in self.columns:
                position = len(self.columns) + 1
                self.columns[node.id] = _Value(f"column_{position}", f"kind_{position}", node.id)
            column = self.columns[node.id]
            if not typed:
                return column
            self.typed_columns.add(node.id)
            return _Value(f"values_{column.values}", column.kind, node.id)
        if node in self.operands:
            return self.operands[node]
        self.uses_positions = True
        if isinstance(node, ast.Constant):
            text = _constant(node.value)
            values = self.assign("literal", f"pd.Series({text}, index=rows, dtype=object)")
            result = _Value(values, repr(literal_kind(node.value)), text)
        elif (spec := registered_call(node)) is not None and spec.kind == "elementwise":
            self.helpers.add(_prepare_column)
            options = [self.bound(arg) for arg in node.args[1:]]
            pair = self.assign("computed", f"_prepare_column({self.call_function(spec, node.args[0], *options)})")
            result = _Value(f"{pair}[0]", f"{pair}[1]", f"{spec.name}(...)")
        elif isinstance(node, ast.Call):
            self.helpers.add(scalar_value)
            pair = self.assign("bound", f"scalar_value({self.bound(node)})")
            values = self.assign("literal", f"pd.Series({pair}[0], index=rows, dtype=object)")
            result = _Value(values, f"{pair}[1]", bound_source(node))
        elif isinstance(node, ast.UnaryOp):
            child = self.operand(node.operand)
            self.reject_if(f"{child.kind} not in ('number', 'indicator', 'boolean', 'null')", f"Expected a number in {child.source!r}")
            self.helpers.add(unary_values)
            expression = f"unary_values({child.values}, negative={isinstance(node.op, ast.USub)})"
            result = _Value(self.assign("value", expression), "'number'", child.source)
        elif isinstance(node, ast.BinOp):
            left, right = self.operand(node.left), self.operand(node.right)
            self.reject_if(f"not {{{left.kind}, {right.kind}}} <= {{'number', 'indicator', 'boolean', 'null'}}",
                         f"Arithmetic requires numbers in {left.source!r} and {right.source!r}")
            self.helpers.add(arithmetic_values)
            method = ARITHMETIC_METHOD[type(node.op)]
            self.helpers.update((decimal_arithmetic, wide_integer_divide))
            expression = f"arithmetic_values({left.values}, {right.values}, {method!r})"
            result = _Value(self.assign("value", expression), "'number'", "arithmetic expression")
        else:
            raise TypeError(f"Unexpected operand: {type(node).__name__}")
        self.operands[node] = result
        return result

    def compare(self, left: ast.expr, op: ast.cmpop, right: ast.expr) -> str:
        """生成比较或成员判断，先保留未知，再向外层传递可空布尔值。"""
        if is_missing_literal(left) or is_missing_literal(right):
            arg = right if is_missing_literal(left) else left
            method = "notna" if isinstance(op, (ast.NotEq, ast.IsNot)) else "isna"
            return f"{self.operand(arg, typed=False).values}.{method}()"

        first = self.operand(left)
        if isinstance(op, (ast.In, ast.NotIn)):
            self.helpers.update((choice_values, scalar_value, compatible_kinds))
            items = ("[" + ", ".join(self.bound(item) for item in right.elts) + "]"
                     if isinstance(right, ast.List) else self.bound(right))
            choices = self.assign("choices", f"choice_values({items})")
            self.reject_if(f"{choices}[1] is not None and not compatible_kinds({first.kind}, {choices}[1])",
                           f"Incompatible list element types for {first.source!r}")
            matches = f"{first.values}.isin(pd.Series({choices}[0], dtype=object)).astype('boolean')"
            result = f"{matches}.mask({first.values}.isna())"
            return f"(~{result})" if isinstance(op, ast.NotIn) else result

        second = self.operand(right)
        self.uses_positions = True
        self.helpers.add(compatible_kinds)
        self.reject_if(f"not compatible_kinds({first.kind}, {second.kind})",
                     f"Incompatible types for {first.source!r} and {second.source!r}")
        valid = self.assign("valid", f"{first.values}.notna() & {second.values}.notna()")
        method = COMPARISON_METHOD[type(op)]
        return f"{first.values}[{valid}].{method}({second.values}[{valid}]).astype('boolean').reindex(rows)"

    def predicate(self, node: ast.expr) -> str:
        """展开组合与链式比较，并用括号明确 pandas 位运算的优先级。"""
        if isinstance(node, ast.Name):
            self.helpers.add(column_predicate)
            return f"column_predicate({self.operand(node, typed=False).values})"
        if isinstance(node, ast.Call):
            return f"{self.operand(node.args[0], typed=False).values}.isna()"
        if isinstance(node, ast.UnaryOp):
            return f"(~{self.predicate(node.operand)})"
        if isinstance(node, ast.BoolOp):
            joiner = " & " if isinstance(node.op, ast.And) else " | "
            return "(" + joiner.join(self.predicate(child) for child in node.values) + ")"
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            parts = [self.compare(left, op, right) for left, op, right in
                     zip(operands[:-1], node.ops, operands[1:], strict=True)]
            return "(" + " & ".join(parts) + ")" if len(parts) > 1 else parts[0]
        raise TypeError(f"Unexpected predicate: {type(node).__name__}")

    def render(self, tree: ast.expr, *, leaf: str | None = None, dynamic: dict[str, int] | None = None) -> str:
        """生成完整的代码块，内部按位置运算，结果重新使用 df 的原始行索引。"""
        expression = self.predicate(tree)
        prelude = ["import pandas as pd"]
        if self.typed_columns:
            self.helpers.add(condition_operand)
        if condition_operand in self.helpers:
            self.helpers.update((_prepare_column, is_boolean_variable))
        if _prepare_column in self.helpers:
            self.helpers.add(scalar_value)
        if column_predicate in self.helpers:
            self.helpers.add(is_boolean_variable)
        if self.helpers.intersection((is_boolean_variable, numeric_sample, _prepare_column)):
            self.helpers.add(sparse_values)
        if calendar_value in self.helpers or scalar_value in self.helpers:
            prelude.append("import datetime as dt")
        numeric_helpers = (calendar_value, scalar_value, numeric_sample, apply_numeric_function,
                           arithmetic_values, unary_values)
        if self.helpers.intersection(numeric_helpers):
            prelude.extend(["from decimal import Decimal", "import numpy as np"])
        if arithmetic_values in self.helpers:
            prelude.extend(["import operator", "from decimal import localcontext"])
        if calendar_value in self.helpers:
            prelude.append("import re")
        if parameter in self.helpers:
            prelude.append("from collections.abc import Mapping")
        if call_custom in self.helpers:
            prelude.extend(["from collections.abc import Callable", "from copy import deepcopy"])
        for helper, imports in _STATISTIC_IMPORTS.items():
            if helper in self.helpers:
                prelude.extend(imports)
        prelude = list(dict.fromkeys(prelude))
        builtins = (fn for helpers in PORTABLE_HELPERS.values() for fn in helpers)
        ordered = (calendar_value, date_value, parameter, scalar_value, choice_values, sparse_values, is_boolean_variable,
                   column_predicate, compatible_kinds, _prepare_column, condition_operand, apply_numeric_function,
                   decimal_arithmetic, wide_integer_divide, unary_values, arithmetic_values, call_custom, *builtins)
        for helper in dict.fromkeys(ordered):
            if helper in self.helpers:
                prelude.extend(["", getsource(helper).rstrip()])
        body = ["rows = pd.RangeIndex(len(df))"] if self.uses_positions else []
        if self.columns:
            body.extend(["if isinstance(df.columns, pd.MultiIndex):",
                         "    raise ValueError('A condition column name must identify a complete column')"])
        for name, column in self.columns.items():
            var = column.values
            key = f"keys[{dynamic[name]}]" if dynamic and name in dynamic else repr(name)
            body.extend([
                f"{var} = df[{key}]",
                f"if not isinstance({var}, pd.Series):",
                f"    raise ValueError({f'Expected one column named {name!r}'!r})",
                f"if not isinstance({var}.name, str) or {var}.name != {key}:",
                f"    raise KeyError({key})",
            ])
            if self.uses_positions:
                body.append(f"{var} = {var}.reset_index(drop=True)")
            if name in self.typed_columns:
                body.append(f"values_{var}, {column.kind} = condition_operand({var})")
        body.extend(self.lines)
        if leaf is not None:
            body.append(f"return ({expression}).astype('boolean').set_axis(df.index).rename(None)")
            return "\n".join([*prelude, "", f"def {leaf}(df, params, functions, keys):",
                              indent("\n".join(body), "    ")])
        body.extend([f"selected = {expression}",
                     "return selected.fillna(False).astype(bool).set_axis(df.index).rename(None)"])
        arguments = "df, params" if parameter in self.helpers else "df"
        if call_custom in self.helpers:
            arguments += ", functions"
        return "\n".join([*prelude, "", f"def condition_mask({arguments}):", indent("\n".join(body), "    "),
                          "", f"mask = condition_mask({arguments})"])


def pandas_code(tree: ast.expr) -> str:
    """只转写解析器已验证的节点，不执行表达式或读取用户的 DataFrame。"""
    if not prefixes(tree):
        return _PandasCode().render(tree)
    definitions = ["import pandas as pd", "from itertools import product", getsource(matching_names)]
    body = []
    required = set()

    def branch(node: ast.expr) -> str:
        """组合逻辑节点，在每个原子条件上展开通配符并保留未知值。"""
        if isinstance(node, ast.BoolOp):
            joiner = " & " if isinstance(node.op, ast.And) else " | "
            return "(" + joiner.join(branch(child) for child in node.values) + ")"
        if isinstance(node, ast.UnaryOp):
            return f"(~{branch(node.operand)})"
        patterns = prefixes(node)
        reserved = {part.id for part in ast.walk(node) if isinstance(part, ast.Name)}
        replacements = {}
        for i, prefix in enumerate(patterns):
            key = f"wildcard_{i}"
            while key in reserved:
                key += "_"
            replacements[prefix] = key
            reserved.add(key)
        slot = len(body)
        atom = f"condition_part_{slot}"
        renderer = _PandasCode()
        definitions.append(renderer.render(bind_prefixes(node, replacements), leaf=atom,
                                           dynamic={k: i for i, k in enumerate(replacements.values())}))
        required.update(renderer.helpers)
        result = f"part_{slot}"
        if patterns:
            choices = ", ".join(f"matching_names(df.columns, {p!r})" for p in patterns)
            body.extend([f"{result} = pd.Series(True, index=df.index, dtype='boolean')",
                         f"for keys in product({choices}):",
                         f"    {result} &= {atom}(df, params, functions, keys)"])
        else:
            body.append(f"{result} = {atom}(df, params, functions, ())")
        return result

    expression = branch(tree)
    body.append(f"return ({expression}).fillna(False).astype(bool).rename(None)")
    passed = ["df"]
    if parameter in required:
        passed.append("params=params")
    if call_custom in required:
        passed.append("functions=functions")
    return "\n\n".join([*definitions, "def condition_mask(df, params=None, functions=None):\n" +
                        indent("\n".join(body), "    "), f"mask = condition_mask({', '.join(passed)})"])
