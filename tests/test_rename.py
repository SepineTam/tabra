#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_rename.py

import pandas as pd
import pytest

from tabra import load_data


def test_rename_updates_matching_key_and_preserves_values() -> None:
    """通过会话改列名后，匹配键随之更新，列顺序和内容哈希保持一致。"""
    tab = load_data(pd.DataFrame({"ori_name": [1, 2], "x": [3, 4]}))
    tab.set_index("ori_name")
    digest = tab.table_hash
    tab.data.rename("ori_name", "new_name")

    assert tab.index_variables == ["new_name"]
    assert tab.head().columns.tolist() == ["new_name", "x"]
    assert tab.table_hash == digest


def test_rename_to_existing_column_raises_before_modifying_dataset() -> None:
    """目标列名已被占用时，原表和匹配变量都保留。"""
    frame = pd.DataFrame({"ori_name": [1], "new_name": [2]})
    tab = load_data(frame)
    tab.set_index("ori_name")
    with pytest.raises(ValueError, match="new_name"):
        tab.data.rename("ori_name", "new_name")
    pd.testing.assert_frame_equal(tab.data.to_pandas(), frame)
    assert tab.index_variables == ["ori_name"]
