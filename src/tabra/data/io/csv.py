#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/io/csv.py

from pathlib import Path
from typing import Any

import pandas as pd

from ..dataset import Dataset
from .base import IOBase, uncompressed_path


class CSVIO(IOBase):
    """在 Dataset 和 CSV 文本之间转换，文件中保存列名和原始值。"""

    def load_data(self, path: Path, **options: Any) -> Dataset:
        """读取整张表，默认使用可空类型。编码、分隔符和列类型等选项传给 pandas。"""
        if options.get("chunksize") is not None or options.get("iterator"):
            raise ValueError("load_csv returns one dataset; chunked reading is not supported")
        options.setdefault("dtype_backend", "numpy_nullable")
        dataset = Dataset.from_pandas(pd.read_csv(path, **options))
        dataset.name = uncompressed_path(path).stem
        return dataset

    def _write(self, path: Path, data: Dataset, **options: Any) -> None:
        """将原值写为 CSV，默认省略行索引。可指定 sep、encoding、na_rep 或 index。"""
        if options.get("mode", "w") not in ("w", "wt", "wb"):
            raise ValueError("CSV export writes a complete dataset; mode must be 'w', 'wt', or 'wb'")
        options.setdefault("index", False)
        data.to_pandas().to_csv(path, **options)
