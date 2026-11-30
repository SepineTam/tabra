#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/xlsx.py

from __future__ import annotations

import json
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..dataset import Dataset
from ..metadata import VariableMetadata
from ..types import VariableType
from ._excel_types import cell_type_for, decode_key, decode_series, encode_key, encode_value, storage_dtype_for
from .base import IOBase, uncompressed_path

if TYPE_CHECKING:
    from openpyxl import Workbook
    from openpyxl.worksheet.worksheet import Worksheet


_PROTOCOL = "dataset/1"
_VARIABLE_HEADERS = ("field", "role", "name", "type", "storage_dtype", "label")
_LABEL_HEADERS = ("field", "code", "code_type", "label")


def _engine() -> ModuleType:
    """在实际读取或写入 XLSX 时加载 openpyxl。"""
    try:
        import openpyxl
    except ImportError as error:
        raise ImportError("Excel I/O requires openpyxl. Reinstall Tabra with its dependencies.") from error
    return openpyxl


@dataclass
class _Field:
    """记录一个物理列如何还原为观测索引或变量。"""

    field: str
    role: str
    name: Hashable | None
    kind: str
    storage: str
    label: str | None


def _field_name(name: Hashable | None, role: str, used: set[str]) -> str:
    """为 Excel 分配唯一的可读表头，同时允许原始变量同名。"""
    base = str(name) if name is not None and str(name) else role
    header = base
    counter = 1
    while header in used:
        counter += 1
        header = f"{base}_{counter}"
    used.add(header)
    return header


def _write_row(sheet: Worksheet, position: int, values: Sequence[Any]) -> None:
    """按明确的单元格类型写一行，原始字符串包括等号开头的文本。"""
    for column, value in enumerate(values, start=1):
        cell = sheet.cell(position, column)
        if isinstance(value, str) and len(value) > 32767:
            raise ValueError(f"Text in {sheet.title}!{cell.coordinate} exceeds the Excel cell limit")
        cell.value = value
        if isinstance(value, str):
            cell.data_type = "s"


def _set_headers(sheet: Worksheet, headers: Sequence[str]) -> None:
    """设置固定表头、冻结首行及初始列宽。"""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    _write_row(sheet, 1, headers)
    sheet.freeze_panes = "A2"
    fill = PatternFill("solid", fgColor="27514A")
    font = Font(color="FFFFFF", bold=True)
    for position, header in enumerate(headers, start=1):
        cell = sheet.cell(1, position)
        cell.fill, cell.font = fill, font
        sheet.column_dimensions[get_column_letter(position)].width = min(46, max(17, len(header) + 5))
    sheet.row_dimensions[1].height = 21


def _rows(sheet: Worksheet) -> Iterator[tuple[Any, ...]]:
    """读取标记工作簿的原始单元格，拒绝没有静态原值的公式或 Excel 错误。"""
    for row in sheet.iter_rows():
        for cell in row:
            if cell.data_type in {"f", "e"}:
                raise ValueError(f"Expected a literal value at {sheet.title}!{cell.coordinate}")
        yield tuple(cell.value for cell in row)


def _header(rows: Iterator[tuple[Any, ...]], sheet: str) -> tuple[str, ...]:
    """验证字段表头非空且唯一，返回物理列顺序。"""
    headers = next(rows, ())
    if not headers or any(not isinstance(name, str) or not name for name in headers):
        raise ValueError(f"{sheet}: invalid or empty field name in headers")
    if len(set(headers)) != len(headers):
        raise ValueError(f"{sheet}: duplicate field names in headers")
    return headers


def _records(sheet: Worksheet, required: Sequence[str]) -> Iterator[dict[str, Any]]:
    """按列名读取元数据表，允许增加可选字段。"""
    rows = _rows(sheet)
    headers = _header(rows, sheet.title)
    if not set(required).issubset(headers):
        raise ValueError(f"{sheet.title}: missing required columns {sorted(set(required) - set(headers))}")
    for row in rows:
        if any(value is not None for value in row):
            yield dict(zip(headers, row, strict=True))


class ExcelIO(IOBase):
    """读写 Tabra 三表协议，未标记的普通工作簿按所选工作表导入。"""

    def load_data(self, path: Path, **options: Any) -> Dataset:
        """标记文件按协议恢复元数据；普通文件默认读取第一张表。"""
        excel = _engine()
        with path.open("rb") as stream:
            workbook = excel.load_workbook(stream, read_only=True, data_only=False)
            try:
                props = workbook.custom_doc_props
                if "tabra_protocol" in props.names:
                    version = props["tabra_protocol"].value
                    if version != _PROTOCOL:
                        raise ValueError(f"Unsupported Tabra XLSX protocol version: {version!r}")
                    if options:
                        raise ValueError("Worksheet parser options apply only to ordinary Excel workbooks")
                    return self._read_protocol(workbook)
            finally:
                workbook.close()

        selected = options.pop("sheet_name", 0)
        if not isinstance(selected, (int, str)):
            raise ValueError("load_xlsx requires a single sheet_name")
        options.setdefault("dtype_backend", "numpy_nullable")
        frame = pd.read_excel(path, sheet_name=selected, engine="openpyxl", **options)
        dataset = Dataset.from_pandas(frame)
        dataset.name = uncompressed_path(path).stem
        return dataset

    def _write(self, path: Path, data: Dataset, **options: Any) -> None:
        """按原始行序写入原值、变量定义和值标签，随后标记工作簿版本。"""
        excel = _engine()
        from openpyxl.packaging.custom import StringProperty

        if options:
            raise TypeError(f"Unsupported Tabra XLSX write options: {sorted(options)}")
        frame = data.to_pandas()
        metadata = data.variables
        if len(frame) > 1048575 or len(metadata) > 16384:
            raise ValueError("Dataset exceeds Excel worksheet dimensions")
        if sum(len(info.value_label_mask or {}) for info in metadata) > 1048575:
            raise ValueError("Value labels exceed Excel worksheet dimensions")

        book = excel.Workbook()
        data_sheet = book.active
        data_sheet.title = "data"
        variables = book.create_sheet("variables")
        mappings = book.create_sheet("value_labels")
        try:
            _set_headers(variables, (*_VARIABLE_HEADERS, "name_type"))
            _set_headers(mappings, _LABEL_HEADERS)
            views = list(zip((series for _, series in frame.items()), metadata, strict=True))
            match_positions = data._index_positions
            used: set[str] = set()
            headers: list[str] = []
            kinds: list[str] = []
            mapping_row = 2
            for position, (series, info) in enumerate(views):
                role = "index" if position in match_positions else "variable"
                name = info.name
                kind = info.dtype.value
                storage = storage_dtype_for(series)
                key = _field_name(name, role, used)
                encoded_name, name_type = encode_key(name)
                _write_row(variables, position + 2, (
                    key, role, encoded_name, kind, storage,
                    encode_value(info.label, "string"), name_type,
                ))
                headers.append(key)
                kinds.append(cell_type_for(kind, storage))
                for code, text in (info.value_label_mask or {}).items():
                    encoded_code, code_type = encode_key(code)
                    _write_row(mappings, mapping_row, (key, encoded_code, code_type, encode_value(text, "string")))
                    mapping_row += 1

            _set_headers(data_sheet, headers)
            for i, row in enumerate(zip(*(series.array for series, _ in views), strict=True), start=2):
                _write_row(data_sheet, i, [encode_value(value, kind) for value, kind in zip(row, kinds, strict=True)])
            variables.column_dimensions["F"].width = 34
            mappings.column_dimensions["D"].width = 30
            axes = {"column_names": [encode_key(name) for name in frame.columns.names],
                    "index_fields": [headers[i] for i in match_positions]}
            if not headers:
                axes["rows"] = len(frame)
            if not isinstance(frame.columns, pd.MultiIndex):
                axes["column_dtype"] = str(frame.columns.dtype)
            if isinstance(frame.columns, pd.RangeIndex):
                axes["column_range"] = [frame.columns.start, frame.columns.stop, frame.columns.step]
            for name, value in (
                ("tabra_protocol", _PROTOCOL), ("tabra_dataset_name", data.name),
                ("tabra_axes", json.dumps(axes, ensure_ascii=False)),
            ):
                book.custom_doc_props.append(StringProperty(name=name, value=value))
            book.save(path)
        finally:
            book.close()

    def _read_protocol(self, book: Workbook) -> Dataset:
        """校验三表关联，以字段身份取值，以逻辑列名和原索引恢复 Dataset。"""
        required = {"data", "variables", "value_labels"}
        if not required.issubset(book.sheetnames):
            raise ValueError(f"Missing Tabra worksheets: {sorted(required - set(book.sheetnames))}")
        props = book.custom_doc_props
        if "tabra_dataset_name" not in props.names:
            raise ValueError("Missing workbook property tabra_dataset_name")
        axes = json.loads(props["tabra_axes"].value) if "tabra_axes" in props.names else {}
        has_match_keys = "index_fields" in axes

        fields: dict[str, _Field] = {}
        for record in _records(book["variables"], _VARIABLE_HEADERS):
            key, role = record["field"], record["role"]
            if not isinstance(key, str) or not key or key in fields:
                raise ValueError(f"Invalid or duplicate variable field: {key!r}")
            if role not in {"index", "variable"}:
                raise ValueError(f"Invalid role for field {key!r}: {role!r}")
            name_type = record.get("name_type") or ("none" if record["name"] is None else "string")
            name = decode_key(record["name"], name_type)
            if record["type"] not in {kind.value for kind in VariableType} or not isinstance(record["storage_dtype"], str):
                raise ValueError(f"Invalid type or storage_dtype for field {key!r}")
            label = None if record["label"] is None else decode_key(record["label"], "string")
            fields[key] = _Field(key, role, name, record["type"], record["storage_dtype"], label)

        mappings: dict[str, dict[Hashable, str]] = {}
        for record in _records(book["value_labels"], _LABEL_HEADERS):
            key = record["field"]
            if key not in fields or (not has_match_keys and fields[key].role != "variable"):
                raise ValueError(f"Value label refers to an unknown variable field: {key!r}")
            code = decode_key(record["code"], record["code_type"])
            if code is None or code in mappings.setdefault(key, {}) or record["label"] is None:
                raise ValueError(f"Missing or duplicate value label for {key!r}, code {code!r}")
            mappings[key][code] = decode_key(record["label"], "string")

        rows = _rows(book["data"])
        headers = _header(rows, "data") if fields else ()
        if set(headers) != set(fields):
            raise ValueError("Column names in data and field definitions in variables must match")
        values: dict[str, list[Any]] = {key: [] for key in headers}
        for row in rows:
            if not fields and all(cell is None for cell in row):
                continue
            for key, cell in zip(headers, row, strict=True):
                values[key].append(cell)

        columns = {key: decode_series(values[key], fields[key].kind, fields[key].storage) for key in headers}
        index_fields = [field for field in fields.values() if field.role == "index"]
        match_positions = None
        if has_match_keys or not index_fields:
            keys = axes.get("index_fields", [])
            if (not isinstance(keys, list) or any(not isinstance(key, str) for key in keys)
                    or len(keys) != len(set(keys)) or set(keys) != {f.field for f in index_fields}):
                raise ValueError("index_fields must identify the declared index variables in order")
            row_count = len(columns[headers[0]]) if headers else axes.get("rows", 0)
            if type(row_count) is not int or row_count < 0:
                raise ValueError("Invalid row count for empty workbook table")
            index = pd.RangeIndex(row_count)
            match_positions = [headers.index(key) for key in keys]
        elif len(index_fields) == 1:
            field = index_fields[0]
            index = pd.Index(columns[field.field].array, name=field.name)
            if "range" in axes:
                original = pd.RangeIndex(*axes["range"], name=field.name)
                if original.equals(index):
                    index = original
        else:
            index = pd.MultiIndex.from_arrays(
                [columns[field.field].array for field in index_fields], names=[field.name for field in index_fields]
            )

        data_fields = [fields[key] for key in headers if has_match_keys or fields[key].role == "variable"]
        frame = pd.DataFrame(
            {i: columns[field.field] for i, field in enumerate(data_fields)},
            index=pd.RangeIndex(len(index)),
        )
        frame.index = index
        names = [field.name for field in data_fields]
        level_names = [decode_key(value, kind) for value, kind in axes.get("column_names", [[None, "none"]])]
        if len(level_names) > 1:
            frame.columns = pd.MultiIndex.from_tuples(names, names=level_names)
        else:
            frame.columns = pd.Index(names, name=level_names[0], dtype=axes.get("column_dtype"), tupleize_cols=False)
            if "column_range" in axes:
                original = pd.RangeIndex(*axes["column_range"], name=level_names[0])
                if original.equals(frame.columns):
                    frame.columns = original
        descriptions = [VariableMetadata(field.name, field.label, VariableType(field.kind), mappings.get(field.field))
                        for field in data_fields]
        dataset = Dataset._from_columns(frame, descriptions, index_positions=match_positions)
        dataset.name = props["tabra_dataset_name"].value
        return dataset
