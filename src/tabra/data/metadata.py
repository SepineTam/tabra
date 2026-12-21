#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/metadata.py

from collections.abc import Hashable
from dataclasses import dataclass

from .types import VariableType


@dataclass
class VariableMetadata:
    """变量的说明信息。label 描述整列，value_label_mask 把原始取值映射为显示文字。"""

    name: Hashable
    label: str | None
    dtype: VariableType
    value_label_mask: dict[Hashable, str] | None = None
