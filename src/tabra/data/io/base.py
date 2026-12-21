#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/base.py

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ...core.engine import Tabra
from ..dataset import Dataset


def uncompressed_path(path: Path) -> Path:
    """移除末尾的压缩后缀，保留数据格式后缀及文件名中间的点。"""
    while path.suffix.lower() in {".gz", ".bz2", ".xz", ".zst", ".zip", ".tar"}:
        path = path.with_suffix("")
    return path


class IOBase(ABC):
    """一种文件格式的双向接口：读取生成 Dataset，写入接收 Dataset。"""

    @abstractmethod
    def load_data(self, path: Path, **options: Any) -> Dataset:
        """从 path 解析该格式的原值及支持的元数据。"""

    def load_session(self, path: Path, **options: Any) -> Tabra:
        """交换文件用文件名创建会话，数据集可独立保留文件中记录的标题。"""
        return Tabra(self.load_data(path, **options), name=uncompressed_path(path).stem)

    def save_data(self, path: Path, data: Tabra | Dataset, *, replace: bool = False, **options: Any) -> Path:
        """完整写出数据或会话再发布。默认拒绝覆盖，即使同时有其他写入者。"""
        if not replace and os.path.lexists(path):
            raise FileExistsError(f"{path} already exists")
        # 同一文件系统内发布，临时文件保留目标名称供 pandas 判断压缩格式。
        with TemporaryDirectory(dir=path.parent, prefix=".tabra-") as staging:
            temporary = Path(staging) / path.name
            if isinstance(data, Tabra):
                self._write_session(temporary, data, **options)
            else:
                self._write(temporary, data, **options)
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        return path

    def _write_session(self, path: Path, session: Tabra, **options: Any) -> None:
        """表格交换格式写出会话中的数据，原生格式同时写出会话说明。"""
        self._write(path, session.data, **options)

    @abstractmethod
    def _write(self, path: Path, data: Dataset, **options: Any) -> None:
        """由格式子类把完整数据集写入指定临时路径。"""
