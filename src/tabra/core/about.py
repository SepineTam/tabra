#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/core/about.py

from __future__ import annotations

import platform
import shutil
from dataclasses import dataclass
from html import escape
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import pandas as pd


_BYTES_PER_GB = 1024**3


def _usage_row(label: str, used: float, total: float) -> str:
    """用一行 HTML 显示资源占用条、已用量和总量。"""
    fraction = min(1.0, max(0.0, used / total)) if total > 0 else 0.0
    label = escape(label)
    return (
        f'<tr><th scope="row">{label}</th><td>'
        f'<meter min="0" max="1" value="{fraction:.6f}" aria-label="{label} usage" '
        f'style="width:8rem;vertical-align:middle">{fraction:.0%}</meter>'
        f' <span style="white-space:nowrap">{used:.2f} / {total:.2f} GB · {fraction:.0%}</span>'
        '</td></tr>'
    )


@dataclass
class AboutInfo:
    """Tabra 的软件版本和系统环境，可在终端和 Notebook 中查看。"""

    tabra_version: str
    python_version: str
    os_name: str
    os_version: str
    os_release: str
    machine: str
    processor: str
    cpu_physical: int | str
    cpu_logical: int | str
    ram_total_gb: float | None
    ram_used_gb: float | None
    ram_available_gb: float | None
    disk_total_gb: float
    disk_used_gb: float
    disk_free_gb: float
    pandas_version: str
    numpy_version: str

    def _rows(self, *, include_usage: bool = True) -> list[tuple[str, str]]:
        """整理环境字段，按需列出内存和磁盘明细。"""
        rows = [
            ("Tabra version", self.tabra_version),
            ("Python version", self.python_version),
            ("OS", self.os_name),
            ("OS version", self.os_version),
            ("OS release", self.os_release),
            ("Machine", self.machine),
            ("Processor", self.processor),
            ("CPU (physical)", str(self.cpu_physical)),
            ("CPU (logical)", str(self.cpu_logical)),
        ]
        if include_usage:
            for label, value in (
                ("RAM total", self.ram_total_gb),
                ("RAM used", self.ram_used_gb),
                ("RAM available", self.ram_available_gb),
                ("Disk total", self.disk_total_gb),
                ("Disk used", self.disk_used_gb),
                ("Disk free", self.disk_free_gb),
            ):
                if value is not None:
                    rows.append((label, f"{value:.2f} GB"))
        rows.extend([
            ("Pandas version", self.pandas_version),
            ("NumPy version", self.numpy_version),
        ])
        return rows

    def __str__(self) -> str:
        """把报告渲染为终端可读的纯文本。"""
        lines = ["Tabra Environment", "=" * 50]
        lines.extend(f"  {label:<19}: {value}" for label, value in self._rows())
        lines.append("=" * 50)
        return "\n".join(lines)

    def __repr__(self) -> str:
        """在交互式会话中使用同一份纯文本报告。"""
        return str(self)

    def _repr_html_(self) -> str:
        """把报告渲染为 HTML 表格，内存和磁盘各用一行展示占用情况。"""
        rows = [
            f'<tr><th scope="row">{escape(label)}</th><td>{escape(value)}</td></tr>'
            for label, value in self._rows(include_usage=False)
        ]
        if self.ram_total_gb is not None and self.ram_used_gb is not None:
            rows.append(_usage_row("RAM", self.ram_used_gb, self.ram_total_gb))
        rows.append(_usage_row("Disk", self.disk_used_gb, self.disk_total_gb))
        return f"<table><caption>Tabra Environment</caption><tbody>{''.join(rows)}</tbody></table>"


def collect_about() -> AboutInfo:
    """收集版本和系统信息，按需使用可选的 psutil 读取 CPU 和内存。"""
    try:
        tabra_version = version("tabra")
    except PackageNotFoundError:
        tabra_version = "unknown"

    cpu_physical: int | str = "unknown"
    cpu_logical: int | str = "unknown"
    ram_total = ram_used = ram_available = None
    try:
        import psutil
    except ImportError:
        pass
    else:
        cpu_physical = psutil.cpu_count(logical=False) or "unknown"
        cpu_logical = psutil.cpu_count(logical=True) or "unknown"
        memory = psutil.virtual_memory()
        ram_total = memory.total / _BYTES_PER_GB
        ram_used = memory.used / _BYTES_PER_GB
        ram_available = memory.available / _BYTES_PER_GB

    disk = shutil.disk_usage("/")
    return AboutInfo(
        tabra_version=tabra_version,
        python_version=platform.python_version(),
        os_name=platform.system(),
        os_version=platform.version(),
        os_release=platform.release(),
        machine=platform.machine(),
        processor=platform.processor() or "unknown",
        cpu_physical=cpu_physical,
        cpu_logical=cpu_logical,
        ram_total_gb=ram_total,
        ram_used_gb=ram_used,
        ram_available_gb=ram_available,
        disk_total_gb=disk.total / _BYTES_PER_GB,
        disk_used_gb=disk.used / _BYTES_PER_GB,
        disk_free_gb=disk.free / _BYTES_PER_GB,
        pandas_version=pd.__version__,
        numpy_version=np.__version__,
    )
