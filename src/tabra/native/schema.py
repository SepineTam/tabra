#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/native/schema.py

"""Tabra 原生数据包 v1 的结构约定。

一个 .tabra 文件是一个 ZIP 包。根成员的名称区分大小写：

* manifest.json 是 UTF-8 编码的清单，字段见 NativeManifest。
* data/columns.json 是原始列名的有序数组，例如 ["_index", "education"]。
  第 i 项对应 data/var{i}/ 的列值、类别与缺失位置。普通字符串按原文写入，
  元组等特殊名称采用 columns.py 的带类型 JSON 编码，重名列各占一项。
* schema.json 按相同顺序记录变量逻辑类型、存储方式、变量标签和值标签。
  数值指示变量的逻辑类型是 boolean，列数据保留原始 0/1 编码及位宽。
  column_axis 描述列名的 pandas 类型，index_variables 列出用户选作匹配键的
  变量名。键的原值已在变量中保存，改名和删除由 Dataset 同步维护。
* 行号固定从 0 开始，读取器按 manifest.rows 生成。包中省略行索引文件。
* NOTES 是当前 Tabra 会话的 UTF-8 纯文本说明，全大写、无后缀，换行原样保留。
  同一 Dataset 可以由多个会话共享，每个会话单独读写 tab.notes。
  裸 Dataset 或没有说明的会话保存时都生成零字节 NOTES。

io.py 的 NativeIO 负责读写和校验这些成员。包协议和 Excel 交换格式分别定义。
"""

from typing import Final, Literal, TypedDict


FILE_FORMAT: Final = "tabra"
FORMAT_VERSION: Final = 1
NOTES_MEMBER: Final = "NOTES"
COLUMNS_MEMBER: Final = "data/columns.json"


class NativeManifest(TypedDict):
    """manifest.json 的必填字段。format 和 version 用于识别格式和版本。

    name 记录原生包的会话名（文件名去掉 .tabra），dataset_name 保留数据集原名。
    rows 和 columns 是非负整数，须与还原后的表形状一致。table_hash 是 64 位
    小写十六进制 SHA-256 摘要，读取时用还原的主表重新计算并核对。
    哪些内容参与计算以及具体字节顺序，见同包的 table_hash.py。
    """

    format: Literal["tabra"]
    version: Literal[1]
    name: str
    dataset_name: str
    rows: int
    columns: int
    table_hash: str
