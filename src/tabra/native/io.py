#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/native/io.py

from __future__ import annotations

import json
import re
from collections.abc import Hashable
from pathlib import Path, PureWindowsPath
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import pandas as pd
from pandas.api.types import is_scalar
from pandas.tseries.frequencies import to_offset

from ..core.engine import Tabra
from ..data.dataset import Dataset
from ..data.io.base import IOBase
from ..data.metadata import VariableMetadata
from ..data.types import VariableType
from .columns import decode_atom, encode_atom, read_column, write_column
from .schema import COLUMNS_MEMBER, FILE_FORMAT, FORMAT_VERSION, NOTES_MEMBER, NativeManifest
from .table_hash import frame_table_hash


def _json_member(archive: ZipFile, name: str, value: Any) -> None:
    """以 UTF-8 写入清单、结构说明或列名列表，拒绝非标准 JSON 数值。"""
    archive.writestr(name, json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def _safe_member(name: str) -> bool:
    """检查包成员名为规范的相对路径，避免跨目录、盘符或混淆名称。"""
    return (
        isinstance(name, str) and bool(name) and "\\" not in name and "\x00" not in name
        and not PureWindowsPath(name).drive
        and all(component not in {"", ".", ".."} for component in name.split("/"))
    )


def _length(value: Any) -> int:
    """校验来自清单的维度为非负整数。"""
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid axis length: {value!r}")
    return value


def _axis_values(axis: pd.Index) -> list[Any]:
    """编码列名。多层列名逐层取值，避免含缺失的长整数键被提升为浮点数。"""
    if isinstance(axis, pd.MultiIndex):
        return [
            encode_atom(tuple(level[code] if code >= 0 else None for level, code in zip(axis.levels, codes)))
            for codes in zip(*axis.codes)
        ]
    return [encode_atom(name) for name in axis]


def _column_axis_schema(axis: pd.Index) -> dict[str, Any]:
    """描述列名的 pandas 类型。列名和排列顺序在 data/columns.json 中记录。"""
    if isinstance(axis, pd.MultiIndex):
        return {"kind": "multi", "names": [encode_atom(name) for name in axis.names],
                "levels": [_axis_dictionary(level) for level in axis.levels], "sortorder": axis.sortorder}
    spec = {"kind": "index", "name": encode_atom(axis.name), "dtype": str(axis.dtype)}
    if isinstance(axis, pd.RangeIndex):
        spec["range"] = [axis.start, axis.stop, axis.step]
    elif isinstance(axis, pd.CategoricalIndex):
        spec["categories"] = _axis_dictionary(axis.categories)
        spec["ordered"] = axis.ordered
    elif isinstance(axis, (pd.DatetimeIndex, pd.TimedeltaIndex)) and axis.freq is not None:
        if to_offset(axis.freqstr) != axis.freq:
            raise ValueError(f"Unsupported custom column frequency: {axis.freq!r}")
        spec["frequency"] = axis.freqstr
    return spec


def _axis_dictionary(axis: pd.Index) -> dict[str, Any]:
    """保留多层列名的层值或分类字典，包括尚未出现的类别。"""
    return {"axis": _column_axis_schema(axis), "values": _axis_values(axis)}


def _restore_columns(encoded: list[Any], spec: dict[str, Any]) -> pd.Index:
    """从列名列表重建列轴；物理位置由列表顺序决定。"""
    names = [decode_atom(value) for value in encoded]
    if spec["kind"] == "multi":
        level_names = [decode_atom(name) for name in spec["names"]]
        levels = [_restore_columns(item["values"], item["axis"]) for item in spec["levels"]]
        if not levels or len(level_names) != len(levels) or any(
            not isinstance(key, tuple) or len(key) != len(levels) for key in names
        ):
            raise ValueError("Invalid multi-level variable names")
        codes = [
            [-1 if is_scalar(key[i]) and pd.isna(key[i]) else level.get_loc(key[i]) for key in names]
            for i, level in enumerate(levels)
        ]
        return pd.MultiIndex(levels=levels, codes=codes, names=level_names, sortorder=spec.get("sortorder"))
    if spec["kind"] != "index":
        raise ValueError("Invalid column axis description")
    name, dtype = decode_atom(spec["name"]), spec["dtype"]
    if "range" in spec:
        bounds = spec["range"]
        if len(bounds) != 3 or any(type(bound) is not int for bound in bounds):
            raise ValueError("Invalid RangeIndex column bounds")
        axis = pd.RangeIndex(*bounds, name=name)
        if len(axis) != len(names) or not all(type(value) is int and value == n for value, n in zip(names, axis)):
            raise ValueError("RangeIndex does not match columns.json")
        return axis
    if "categories" in spec:
        dictionary = spec["categories"]
        categories = _restore_columns(dictionary["values"], dictionary["axis"])
        dtype = pd.CategoricalDtype(categories, ordered=spec["ordered"])
    axis = pd.Index(names, dtype=dtype, name=name, tupleize_cols=False)
    if "frequency" in spec:
        if not isinstance(axis, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            raise ValueError("Frequency metadata requires datetime or timedelta columns")
        axis.freq = spec["frequency"]
    if _axis_values(axis) != encoded:
        raise ValueError("Column axis metadata changes the names in columns.json")
    return axis


def _value_labels(items: list | None) -> dict[Hashable, str] | None:
    """将有类型标记的编码键还原为标签字典，校验字符串标签与唯一性。"""
    if items is None:
        return None
    labels = {}
    for encoded, label in items:
        code = decode_atom(encoded)
        if not isinstance(label, str) or code in labels:
            raise ValueError(f"Invalid or duplicate value label for code {code!r}")
        labels[code] = label
    return labels


class NativeIO(IOBase):
    """读写版本化的 .tabra ZIP 包，v1 包含主表哈希与根目录下的 NOTES。"""

    @staticmethod
    def _package_name(path: Path) -> str:
        """去掉原生格式后缀，保留名称中间的点。"""
        return path.stem if path.suffix.lower() == ".tabra" else path.name

    def save_data(self, path: Path, data: Tabra | Dataset, *, replace: bool = False, **options: Any) -> Path:
        """原生包另存成功后，会话采用新文件名，之后可直接保存。"""
        if not self._package_name(path).strip():
            raise ValueError("The native package name must not be empty")
        saved = super().save_data(path, data, replace=replace, **options)
        if isinstance(data, Tabra):
            data.name = self._package_name(saved)
        return saved

    def _write(self, path: Path, data: Dataset, **options: Any) -> None:
        """单独保存数据集时创建一份空的会话说明。"""
        self._write_session(path, Tabra(data), **options)

    def _write_session(self, path: Path, session: Tabra, **options: Any) -> None:
        """将 Tabra 会话的说明写入 NOTES，数据集提供变量、匹配键及主表哈希。"""
        if options:
            raise TypeError(f"Unsupported Tabra write options: {sorted(options)}")
        data = session.data
        frame = data.to_pandas()
        if not isinstance(data.name, str):
            raise ValueError("The dataset name must be a string")
        manifest: NativeManifest = {
            "format": FILE_FORMAT,
            "version": FORMAT_VERSION,
            "name": self._package_name(path),
            "dataset_name": data.name,
            "rows": len(frame),
            "columns": len(frame.columns),
            "table_hash": frame_table_hash(frame),
        }
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            _json_member(archive, "manifest.json", manifest)
            archive.writestr(NOTES_MEMBER, session.notes.encode("utf-8"))
            _json_member(archive, COLUMNS_MEMBER, _axis_values(frame.columns))
            schema = {
                "column_axis": _column_axis_schema(frame.columns),
                "index_variables": [encode_atom(name) for name in data.index_variables],
                "attrs": encode_atom(frame.attrs),
                "allows_duplicate_labels": frame.flags.allows_duplicate_labels,
                "variables": [],
            }
            for i, ((name, series), var) in enumerate(zip(frame.items(), data.variables, strict=True)):
                if var.label is not None and not isinstance(var.label, str):
                    raise ValueError(f"Expected a string label for variable {name!r}")
                labels = None
                if var.value_label_mask is not None:
                    labels = [[encode_atom(code), label] for code, label in var.value_label_mask.items()]
                    if any(not isinstance(label, str) for _, label in labels):
                        raise ValueError(f"Expected string value labels for variable {name!r}")
                schema["variables"].append({
                    "type": var.dtype.value, "label": var.label,
                    "value_labels": labels, "storage": write_column(archive, f"data/var{i}", series),
                })
            _json_member(archive, "schema.json", schema)

    def load_data(self, path: Path, **options: Any) -> Dataset:
        """仅取原生包的数据集，使用相同的 v1 校验和还原规则。"""
        return self.load_session(path, **options).data

    def load_session(self, path: Path, **options: Any) -> Tabra:
        """一次打开原生包，校验主表并将 NOTES 还原到所属会话。"""
        if options:
            raise TypeError(f"Unsupported Tabra read options: {sorted(options)}")
        try:
            with ZipFile(path, "r") as archive:
                names = archive.namelist()
                if len(set(names)) != len(names) or any(
                    entry.orig_filename != entry.filename or not _safe_member(entry.filename.removesuffix("/"))
                    for entry in archive.infolist()
                ):
                    raise ValueError("Duplicate or unsafe Tabra archive member path")
                manifest = json.loads(archive.read("manifest.json"))
                version = manifest["version"]
                if manifest["format"] != FILE_FORMAT or type(version) is not int or version != FORMAT_VERSION:
                    raise ValueError(f"Unsupported Tabra format or version: {version!r}")
                if not isinstance(manifest["dataset_name"], str):
                    raise ValueError("Expected a string dataset name")
                allowed = {"manifest.json", "schema.json", NOTES_MEMBER, COLUMNS_MEMBER, "data/"}
                if "attachments" in manifest or any(
                    name not in allowed and not re.fullmatch(r"data/var(?:0|[1-9][0-9]*)/.*", name)
                    for name in names
                ):
                    raise ValueError("Unexpected member or attachment declaration in a v1 .tabra archive")
                digest = manifest["table_hash"]
                if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                    raise ValueError("Invalid table_hash: expected 64 lowercase SHA-256 hex digits")
                try:
                    notes = archive.read(NOTES_MEMBER).decode("utf-8")
                except UnicodeDecodeError as error:
                    raise ValueError(f"{NOTES_MEMBER} must be UTF-8 text") from error
                schema = json.loads(archive.read("schema.json"))
                result = self._restore(archive, manifest, schema)
                if result.table_hash != manifest["table_hash"]:
                    raise ValueError("Stored table_hash does not match the reconstructed table")
                file_name = self._package_name(path)
                stored_name = manifest.get("name", file_name)
                if not isinstance(stored_name, str) or not stored_name.strip():
                    raise ValueError("Expected a non-empty session name in the manifest")
                # 外部改过文件名时，继续保存到当前文件名。早期样例只有 dataset_name。
                session = Tabra(result, name=file_name if path.suffix.lower() == ".tabra" else stored_name)
                session.notes = notes
                return session
        except (BadZipFile, KeyError, TypeError, IndexError, RecursionError) as error:
            raise ValueError(f"Invalid .tabra archive: {error}") from error

    @staticmethod
    def _restore(archive: ZipFile, manifest: dict[str, Any], schema: dict[str, Any]) -> Dataset:
        """校对观测数、变量数、名称与原值，按位置恢复各列的独立元数据。"""
        rows, count = _length(manifest["rows"]), _length(manifest["columns"])
        encoded_columns = json.loads(archive.read(COLUMNS_MEMBER))
        if not isinstance(encoded_columns, list) or len(encoded_columns) != count or len(schema["variables"]) != count:
            raise ValueError("Column count disagrees with manifest or schema")
        columns = _restore_columns(encoded_columns, schema["column_axis"])
        index = pd.RangeIndex(rows)
        series_by_position = {}
        descriptions = []
        for i, (name, item) in enumerate(zip(columns, schema["variables"], strict=True)):
            series = read_column(archive, f"data/var{i}", item["storage"])
            kind = VariableType.from_series(series)
            # 早期 v1 以原始数值家族标记 0/1 列。只接受与实际存储匹配的旧标记。
            legacy_indicator = (kind is VariableType.boolean and item["type"] != kind.value
                                and item["type"] == VariableType.storage_family(series).value)
            if len(series) != rows or (item["type"] != kind.value and not legacy_indicator):
                raise ValueError(f"Column length or type mismatch at position {i}")
            label = item["label"]
            if label is not None and not isinstance(label, str):
                raise ValueError(f"Invalid variable label at position {i}")
            labels = _value_labels(item["value_labels"])
            descriptions.append(VariableMetadata(name, label, kind, labels))
            series_by_position[i] = series
        frame = pd.DataFrame(series_by_position) if count else pd.DataFrame(index=index)
        frame.index, frame.columns = index, columns
        attrs, duplicate_labels = decode_atom(schema["attrs"]), schema["allows_duplicate_labels"]
        if not isinstance(attrs, dict) or type(duplicate_labels) is not bool:
            raise ValueError("Invalid DataFrame attributes or duplicate-label flag")
        frame.attrs = attrs
        frame.flags.allows_duplicate_labels = duplicate_labels
        dataset = Dataset._from_columns(frame, descriptions)
        dataset.name = manifest["dataset_name"]
        keys = schema["index_variables"]
        if not isinstance(keys, list):
            raise ValueError("index_variables must be a list")
        dataset.set_index(*(decode_atom(key) for key in keys))
        return dataset
