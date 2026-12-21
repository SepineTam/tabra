#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/_io.py

from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd

from ...core.engine import Tabra
from ..dataset import Dataset
from .base import IOBase, uncompressed_path
from .csv import CSVIO
from .dta import StataIO
from .native import NativeIO
from .xlsx import ExcelIO


DEFAULT_SAVE_FORMAT = "tabra"
_FORMATS: dict[str, IOBase] = {"tabra": NativeIO(), "csv": CSVIO(), "dta": StataIO(), "xlsx": ExcelIO()}


def _file_io(extension: str) -> IOBase:
    """根据扩展名选择同一个读写器，支持带点和大写的扩展名。"""
    if not isinstance(extension, str):
        raise TypeError("extension must be a string")
    key = extension.strip().lower().removeprefix(".")
    if key not in _FORMATS:
        raise ValueError(f"Unsupported extension {extension!r}. Supported formats: {', '.join(_FORMATS)}")
    return _FORMATS[key]


def load_stata(file_path: str | Path, **options: Any) -> Tabra:
    """读取本地 Stata 数据文件，返回可通过 tab.data 操作的分析会话。"""
    return load_data(file_path=file_path, extension="dta", **options)


def load_csv(file_path: str | Path, **options: Any) -> Tabra:
    """读取本地 CSV 文件，可用 sep、encoding、dtype 等参数指定解析方式。"""
    return load_data(file_path=file_path, extension="csv", **options)


def load_xlsx(file_path: str | Path, **options: Any) -> Tabra:
    """读取 Excel 并返回 Tabra。普通文件默认读第一张表，可用 sheet_name 选表；
    带 dataset/1 标记的文件按三表协议恢复索引、类型和标签。
    """
    return load_data(file_path=file_path, extension="xlsx", **options)


read_xlsx = load_xlsx


def load_tabra(file_path: str | Path) -> Tabra:
    """打开 Tabra 原生数据包，并校验主表哈希。

    Args:
        file_path: 本地 ``.tabra`` 文件的路径。可以使用相对路径、绝对路径
            或以 ``~`` 开头的路径。

    Returns:
        已还原的 Tabra 会话。通过 ``tab.data`` 访问数据集及变量标签，
        通过 ``tab.notes`` 读取保存时的会话备注。

    Raises:
        FileNotFoundError: 指定的文件不存在。
        PermissionError: 没有读取文件的权限。
        ValueError: 文件不是有效的 Tabra 数据包、格式版本不受支持，
            或读取后计算出的主表哈希与包内记录不一致。

    Examples:
        >>> from tabra import load_tabra
        >>> tab = load_tabra("survey.tabra")
        >>> data = tab.data
        >>> notes = tab.notes
    """
    return load_data(file_path=file_path, extension="tabra")


def load_data(
    df: pd.DataFrame | None = None,
    *,
    file_path: str | Path | None = None,
    extension: str | None = None,
    **options: Any,
) -> Tabra:
    """从 DataFrame 创建会话，或按指定的文件格式读取数据。"""
    if df is not None:
        if file_path is not None or extension is not None:
            raise TypeError("Pass either df or file_path with extension")
        if options:
            raise TypeError("File reader options require a file_path")
        return Tabra(Dataset.from_pandas(df))

    if file_path is not None and extension is not None:
        return _file_io(extension).load_session(Path(file_path).expanduser(), **options)

    raise TypeError("Pass a pandas DataFrame or provide both file_path and extension")


def save_data(
    dataset: Dataset | Tabra,
    target: str | Path | None = None,
    *,
    replace: bool = False,
    extension: str | None = None,
    **options: Any,
) -> Path:
    """省略路径时会话使用 tab.name，裸数据集使用 dataset.name，默认格式是 .tabra。"""
    data = dataset.data if isinstance(dataset, Tabra) else dataset
    if not isinstance(data, Dataset):
        raise TypeError("dataset must be a Tabra session or a Dataset")
    if target is None:
        extension = DEFAULT_SAVE_FORMAT if extension is None else extension
        handler = _file_io(extension)
        name = dataset.name
        if (not isinstance(name, str) or not name.strip() or name in {".", ".."}
                or "\x00" in name or Path(name).name != name or PureWindowsPath(name).name != name):
            raise ValueError("Provide a file path explicitly or use a name without path components")
        path = Path.cwd() / f"{name}.{extension.strip().lower().removeprefix('.')}"
    else:
        path = Path(target).expanduser()
        if extension is None and not path.suffix and path.name:
            path = path.with_suffix(f".{DEFAULT_SAVE_FORMAT}")
        if extension is None:
            # 跳过末尾的压缩后缀，例如从 survey.csv.tar.gz 取到 .csv。
            extension = uncompressed_path(path).suffix
        handler = _file_io(extension)
    return handler.save_data(path, dataset, replace=replace, **options)


export_data = save_data


def save_stata(dataset: Dataset | Tabra, target: str | Path, *, replace: bool = False, **options: Any) -> Path:
    """将原值和支持的变量标签、值标签保存到 Stata 文件。"""
    return save_data(dataset, target, extension="dta", replace=replace, **options)


def save_csv(dataset: Dataset | Tabra, target: str | Path, *, replace: bool = False, **options: Any) -> Path:
    """将数据保存为 CSV，分隔符、编码等选项可传给 CSV 写入器。"""
    return save_data(dataset, target, extension="csv", replace=replace, **options)


def save_xlsx(dataset: Dataset | Tabra, target: str | Path, *, replace: bool = False) -> Path:
    """按 Tabra 三张工作表协议保存数据、变量定义和值标签。"""
    return save_data(dataset, target, extension="xlsx", replace=replace)


def save_tabra(dataset: Dataset | Tabra, target: str | Path, *, replace: bool = False) -> Path:
    """按当前原生格式版本保存，返回已写好的数据包路径。"""
    return save_data(dataset, target, extension="tabra", replace=replace)
