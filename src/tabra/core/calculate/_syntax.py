#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/calculate/_syntax.py

"""把值表达式或条件表达式的文字解析成经过对应语法检查的树。"""

import ast
from collections.abc import Callable
import re

from ...data._dates import calendar_value
from ._builtins import PORTABLE_HELPERS
from ._values import scalar_value
from .errors import ExpressionSyntaxError, ExpressionTypeError
from .registry import FunctionSpec, lookup


_TOKEN = re.compile(
    r"""(?P<string>'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*")"""
    r"|`(?P<column>(?:``|[^`\n])+)`"
    r"|@(?P<parameter>[^\W\d]\w*)"
    r"|(?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
    r"|(?P<name>[^\W\d]\w*)"
    r"|(?P<operator>==|!=|<=|>=|\*\*|//|[=<>~&|+*/%^(),\[\]\-])"
    r"|(?P<space>\s+)|(?P<invalid>.)"
)
_OPERATORS = {"&": "and", "|": "or", "~": "not", "^": "**"}
_KEYWORDS = {"and", "or", "not", "is", "in", "True", "False"}
# pandas 方法名由求值器和代码转写器共用。is 在 Tabra 中按值比较。
COMPARISON_METHOD = {
    ast.Eq: "eq", ast.Is: "eq", ast.NotEq: "ne", ast.IsNot: "ne",
    ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge",
}
ARITHMETIC_METHOD = {
    ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "truediv",
    ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.Pow: "pow",
}


def is_missing_literal(node: ast.expr) -> bool:
    """识别解析器从未加引号的 missing 生成的专用标记。"""
    return isinstance(node, ast.Constant) and node.value is None


def literal(node: ast.expr) -> str | bool | int | float:
    """读取列表中的文字、布尔值或带符号数字。"""
    if isinstance(node, ast.Constant) and type(node.value) in (str, bool, int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
            return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    raise ExpressionSyntaxError("An 'in' list may contain only literal strings, numbers or booleans")


def literal_kind(value: str | bool | int | float | None) -> str:
    """把字面量归为文字、布尔或数值，避免将文本编号隐式转成数值。"""
    if value is None:
        return "null"
    if isinstance(value, str):
        return "string"
    return "boolean" if isinstance(value, bool) else "number"


def parameter_name(node: ast.expr) -> str | None:
    """取得由 @name 生成的参数名，普通列名即使同名也单独处理。"""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__tabra_param__":
        return node.args[0].value
    return None


def is_date_call(node: ast.expr) -> bool:
    """识别由 date(...) 生成的日期字面量节点。"""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "__tabra_date__"


def registered_call(node: ast.expr) -> FunctionSpec | None:
    """识别登记的调用，保留前期已解析规则中的普通函数名和 @name 两种表示。"""
    if not isinstance(node, ast.Call):
        return None
    name = parameter_name(node.func)
    if name is None and isinstance(node.func, ast.Name):
        name = node.func.id
    return lookup(name) if name is not None else None


def bound_source(node: ast.Call) -> str:
    """为错误信息提供可读的参数、整列统计或日期来源。"""
    name = parameter_name(node)
    if name is not None:
        return f"@{name}"
    spec = registered_call(node)
    return f"{spec.name}(...)" if spec is not None else "date(...)"


def _uses_column(node: ast.expr) -> bool:
    """判断参数是否依赖逐行数据，聚合函数须接收列或按列计算的式子。"""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp):
        return _uses_column(node.operand)
    if isinstance(node, ast.BinOp):
        return _uses_column(node.left) or _uses_column(node.right)
    spec = registered_call(node)
    return spec is not None and spec.kind == "elementwise" and _uses_column(node.args[0])


def _check_call(node: ast.Call, spec: FunctionSpec) -> None:
    """检查统一的单列函数签名；输入是否为数值留到绑定具体变量时判断。"""
    if spec.name == "round" and len(node.args) == 2 and not node.keywords:
        digits = node.args[1]
        if parameter_name(digits) is None:
            value = digits.operand if isinstance(digits, ast.UnaryOp) and isinstance(digits.op, (ast.UAdd, ast.USub)) else digits
            if not isinstance(value, ast.Constant) or type(value.value) is not int:
                raise ExpressionTypeError("round() requires integer decimal places or an @parameter")
    elif len(node.args) != 1 or node.keywords:
        raise ExpressionSyntaxError(f"{spec.name}() requires exactly one argument")
    arg = node.args[0]
    check_operand(arg, allow_missing=True)
    if spec.kind == "aggregate" and not _uses_column(arg):
        raise ExpressionSyntaxError(f"{spec.name}() requires a column or column expression")


def choice_kind(node: ast.expr) -> str | None:
    """检查标量列表项；参数的实际类型在每次求值时检查。"""
    if parameter_name(node) is not None:
        return None
    spec = registered_call(node)
    if spec is not None and spec.kind == "aggregate":
        _check_call(node, spec)
        return "number" if spec.name in PORTABLE_HELPERS else None
    if is_date_call(node):
        if len(node.args) != 1 or node.keywords:
            raise ExpressionSyntaxError("Use date(value) with one ISO literal or @parameter")
        arg = node.args[0]
        if parameter_name(arg) is not None:
            return None
        if not isinstance(arg, ast.Constant) or type(arg.value) not in (str, int, float):
            raise ExpressionSyntaxError('Use date(2025), date("2025-03-01") or date(@parameter)')
        try:
            value, _ = calendar_value(arg.value)
            return scalar_value(value)[1]
        except (ValueError, TypeError) as error:
            raise ExpressionTypeError(f"Invalid date literal: {error}") from error
    return literal_kind(literal(node))


def check_operand(node: ast.expr, *, allow_missing: bool = False) -> None:
    """检查比较两侧的列名、常量、算术和单参数数值函数，允许嵌套。"""
    if isinstance(node, ast.Name):
        return
    if parameter_name(node) is not None or is_date_call(node):
        choice_kind(node)
        return
    spec = registered_call(node)
    if spec is not None:
        _check_call(node, spec)
        return
    if isinstance(node, ast.Constant) and (allow_missing or not is_missing_literal(node)):
        scalar_value(node.value)
        return
    if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC_METHOD:
        check_operand(node.left, allow_missing=True)
        check_operand(node.right, allow_missing=True)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        check_operand(node.operand, allow_missing=True)
        return
    raise ExpressionSyntaxError("Expected a column name, a literal or a numeric expression")


def tokens_for(expression: str) -> list[re.Match[str]]:
    """识别词元并跳过空白，引号内的内容完整保留。"""
    return [token for token in _TOKEN.finditer(expression) if token.lastgroup != "space"]


def parse_tokens(
    expression: str, tokens: list[re.Match[str]], validate: Callable[[ast.expr], None],
    *, wildcard_columns: bool = False,
) -> ast.expr:
    """保留真实列名，统一运算符优先级，再按入口检查可接受的表达式。"""
    if not tokens:
        raise ExpressionSyntaxError("Empty expression")
    parts: list[str] = []
    names: dict[str, str] = {}
    patterns = set()
    skip = -1
    for position, token in enumerate(tokens):
        if position == skip:
            continue
        text = token[0]
        if token.lastgroup == "string" and position and tokens[position - 1].lastgroup == "string":
            raise ExpressionSyntaxError(f"Adjacent strings at character {token.start() + 1}: missing comma or operator")
        if text == "=":
            raise ExpressionSyntaxError("'=' is assignment; use '==' for equality")
        if token.lastgroup == "invalid" or text == "if":
            raise ExpressionSyntaxError(f"Unexpected {text!r} at character {token.start() + 1}")
        is_call = position + 1 < len(tokens) and tokens[position + 1][0] == "("
        if token.lastgroup == "parameter":
            name = token["parameter"]
            if is_call and lookup(name) is None:
                raise ExpressionSyntaxError(f"Unknown calculation function @{name}()")
            parts.append(f"__tabra_param__({name!r})")
        elif is_call and token.lastgroup == "name" and lookup(text) is not None:
            parts.append(f"__tabra_param__({text!r})")
        elif is_call and token.lastgroup == "column":
            raise ExpressionSyntaxError("A quoted column name cannot be called as a function")
        elif is_call and text == "date":
            parts.append("__tabra_date__")
        elif text == "missing":
            parts.append("missing" if is_call else "None")
        elif is_call and token.lastgroup == "name" and text not in _KEYWORDS:
            raise ExpressionSyntaxError(f"Unknown calculation function {text!r}")
        elif token.lastgroup == "column" or (token.lastgroup == "name" and text not in _KEYWORDS):
            # 使用临时标识符，让包含空格、关键字或特殊 Unicode 字符的真实列名原样保留。
            identifier = f"col_{position}"
            names[identifier] = token["column"].replace("``", "`") if token.lastgroup == "column" else text
            if (wildcard_columns and token.lastgroup == "name" and text.endswith("_")
                    and position + 1 < len(tokens) and tokens[position + 1][0] == "*"
                    and token.end() == tokens[position + 1].start()
                    and (position + 2 == len(tokens) or tokens[position + 2][0] in {
                        ">", ">=", "<", "<=", "==", "!=", "is", "not", "in", ")", "and", "or", "|", "&", ",",
                        "+", "-", "*", "/", "//", "%", "^", "**",
                    })):
                patterns.add(identifier)
                skip = position + 1
            parts.append(identifier)
        elif text == "is" and parts[-1:] == ["not"]:
            parts[-1:] = ["is", "not"]
        else:
            parts.append(_OPERATORS.get(text, text))
    if parts[-1] in {"==", "!=", "<", ">", "<=", ">=", "is", "in", "not", "and", "or", "+", "-", "*", "/", "//", "%", "**"}:
        raise ExpressionSyntaxError(f"Missing operand after {tokens[-1][0]!r} in {expression!r}")
    try:
        tree = ast.parse(" ".join(parts), mode="eval").body
    except SyntaxError as error:
        raise ExpressionSyntaxError(f"Incomplete or invalid expression {expression!r}") from error
    validate(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names:
            if node.id in patterns:
                node.wildcard_prefix = names[node.id]
            node.id = names[node.id]
    return tree
