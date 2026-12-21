#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/io/base.py

import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


_LATEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&",
    "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "\n": " ", "\r": " ", "\t": " ",
})


def _latex_row(cells: Iterable[object]) -> str:
    """转义单元格的文本，再用 LaTeX 的列与行分隔符连接。"""
    return " & ".join(str(cell).translate(_LATEX_ESCAPES) for cell in cells) + r" \\"


class TableOutputBase(ABC):
    """分析结果表共用的 Notebook 显示与文件保存接口。"""

    _text_columns = 1

    def __init__(self, *, title: str | None = None) -> None:
        """记录可选标题，供预览和导出使用。"""
        if title is not None and not isinstance(title, str):
            raise TypeError("title must be a string or None")
        self._title = title

    @abstractmethod
    def _display_frame(self) -> pd.DataFrame:
        """提供已格式化的表头和单元格，渲染时不使用 DataFrame 的行索引。"""

    def _repr_html_(self) -> str:
        """让 Jupyter 自动显示表格，按普通文本处理标题、标签和单元格。"""
        html = self._display_frame().to_html(index=False, border=0, escape=True)
        if self._title:
            caption = f"<caption>{escape(self._title)}</caption>"
            html = html.replace("<thead>", f"{caption}\n  <thead>", 1)
        return html

    def save(self, target: str | Path, *, replace: bool = False) -> Path:
        """按文件后缀保存为 LaTeX 或 Word，默认拒绝覆盖已有文件。"""
        if not isinstance(replace, bool):
            raise TypeError("replace must be bool")
        path = Path(target).expanduser()
        writers = self._writers()
        writer = writers.get(path.suffix.lower())
        if writer is None:
            raise ValueError(f"Unsupported table format. Choose from {', '.join(writers)}")
        if not replace and os.path.lexists(path):
            raise FileExistsError(f"{path} already exists")
        with TemporaryDirectory(dir=path.parent, prefix=".tabra-") as staging:
            temporary = Path(staging) / path.name
            writer(temporary)
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        return path

    def _writers(self):
        """列出此表可通过后缀选择的写入器。"""
        return {".tex": self._save_to_tex, ".docx": self._save_to_docx}

    def _save_to_tex(self, path: Path) -> None:
        """写出 UTF-8 的 tabular 片段，可在论文中通过 input 插入。"""
        frame = self._display_frame()
        columns = len(frame.columns)
        text_columns = min(self._text_columns, columns)
        alignment = "l" * text_columns + "r" * (columns - text_columns)
        lines = [rf"\begin{{tabular}}{{{alignment}}}", r"\hline"]
        if self._title:
            title = self._title.translate(_LATEX_ESCAPES)
            lines.extend([rf"\multicolumn{{{columns}}}{{c}}{{\textbf{{{title}}}}} \\", r"\hline"])
        lines.extend([_latex_row(frame.columns), r"\hline"])
        lines.extend(_latex_row(row) for row in frame.itertuples(index=False, name=None))
        lines.extend([r"\hline", r"\end{tabular}"])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _save_to_docx(self, path: Path) -> None:
        """写出可在 Word 中编辑的表格和标题。"""
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH

        frame = self._display_frame()
        document = Document()
        if self._title:
            document.add_paragraph().add_run(self._title).bold = True
        table = document.add_table(rows=1, cols=len(frame.columns), style="Table Grid")
        for cell, name in zip(table.rows[0].cells, frame.columns, strict=True):
            cell.paragraphs[0].add_run(str(name)).bold = True
        for row in frame.itertuples(index=False, name=None):
            for position, (cell, value) in enumerate(zip(table.add_row().cells, row, strict=True)):
                cell.text = str(value)
                if position >= self._text_columns:
                    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        document.save(str(path))
