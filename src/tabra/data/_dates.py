#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/data/_dates.py

"""研究数据的时间精度。年、季度、月使用日历期间，日和具体时刻使用时间戳。

自动识别只依据输入实际给出的精度。同列混用不同粒度时，可显式选共同粒度；
日、月、季度可以归入所属公历年。局部日历边界按原时区计算。
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

CalendarPrecision = Literal["year", "quarter", "month", "day", "datetime"]
DatePrecision = Literal["auto"] | CalendarPrecision
DateErrors = Literal["raise", "coerce"]
_FREQUENCIES = {"year": "Y-DEC", "quarter": "Q-DEC", "month": "M"}


def calendar_value(value: object) -> tuple[pd.Period | pd.Timestamp, str]:
    """解析一个明确的日历值，返回值及输入精度。数字仅允许四位整数年份。"""
    if isinstance(value, pd.Period):
        precisions = {"Y-DEC": "year", "Q-DEC": "quarter", "M": "month", "D": "day"}
        if value.freqstr not in precisions:
            raise ValueError(f"Unsupported calendar frequency {value.freqstr!r}")
        if value.freqstr == "D":
            return value.start_time, "day"
        return value, precisions[value.freqstr]
    if isinstance(value, np.datetime64):
        unit = np.datetime_data(value.dtype)[0]
        if unit in {"Y", "M", "D"}:
            value = str(value)
        else:
            value = pd.Timestamp(value)
    if isinstance(value, dt.datetime):
        return pd.Timestamp(value), "datetime"
    if isinstance(value, dt.date):
        return pd.Timestamp(value), "day"
    if (isinstance(value, (int, float, np.integer, np.floating, Decimal))
            and not isinstance(value, (bool, np.bool_, np.timedelta64))):
        if 1000 <= value <= 9999 and int(value) == value:
            value = str(int(value))
        else:
            raise ValueError(f"Expected a four-digit year, got {value!r}")
    if not isinstance(value, str):
        raise ValueError(f"Expected an ISO date or a four-digit year, got {value!r}")
    text = value.strip()
    if re.fullmatch(r"[0-9]{4}", text) and int(text) > 0:
        return pd.Period(text, freq="Y-DEC"), "year"
    quarter = re.fullmatch(r"([0-9]{4})-?[Qq]([1-4])", text)
    if quarter and int(quarter[1]) > 0:
        return pd.Period(f"{quarter[1]}Q{quarter[2]}", freq="Q-DEC"), "quarter"
    if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", text) and int(text[:4]) > 0:
        return pd.Period(text, freq="M"), "month"
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        return pd.Timestamp(dt.date.fromisoformat(text)), "day"
    iso_time = (r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ](?:[01][0-9]|2[0-3]):[0-5][0-9]"
                r"(?::[0-5][0-9](?:\.[0-9]{1,9})?)?(?:Z|[+-](?:[01][0-9]|2[0-3]):?[0-5][0-9])?")
    if re.fullmatch(iso_time, text):
        dt.date.fromisoformat(text[:10])
        stamp = pd.Timestamp(text)
        return stamp, "datetime"
    raise ValueError(f"Expected YYYY, YYYYQn, YYYY-MM, YYYY-MM-DD or an ISO timestamp, got {value!r}")


def _format_precision(fmt: str) -> str:
    """从显式 strptime 格式提取精度，避免解析库给残缺的日期补月、补日。"""
    if not isinstance(fmt, str):
        raise TypeError("format must be a strptime format string")
    directives = set(re.findall(r"%([A-Za-z])", fmt.replace("%%", "")))
    unsupported = directives - set("YymbBdjHIMSfzZpaA")
    if unsupported:
        raise ValueError(f"Unsupported date format directives: {sorted(unsupported)}")
    if not directives.intersection({"Y", "y"}):
        raise ValueError("A date format must include a year (%Y or %y)")
    month = bool(directives.intersection({"m", "b", "B"}))
    day = "j" in directives or ("d" in directives and month)
    if "d" in directives and not day:
        raise ValueError("A day in the format requires a month")
    if directives.intersection({"a", "A"}) and not day:
        raise ValueError("A weekday in the format requires a complete date")
    if directives.intersection({"H", "I", "M", "S", "f", "z", "Z"}):
        if not day:
            raise ValueError("A timestamp format requires a complete date")
        return "datetime"
    return "day" if day else "month" if month else "year"


def date_value(value: object) -> pd.Period | pd.Timestamp:
    """给条件表达式构造一个日期或期间，显式传入的缺失值继续传播。"""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return pd.NaT
    return calendar_value(value)[0]


def period_text(value: pd.Period) -> str:
    """用显示精度明确的公历文本表示一个期间，四位年份保留前导零。"""
    if not 1 <= value.year <= 9999:
        raise ValueError(f"Expected a calendar year between 0001 and 9999, got {value.year}")
    prefix = f"{value.year:04d}"
    if value.freqstr == "Y-DEC":
        return prefix
    if value.freqstr == "Q-DEC":
        return f"{prefix}Q{value.quarter}"
    if value.freqstr == "M":
        return f"{prefix}-{value.month:02d}"
    if value.freqstr == "D":
        return f"{prefix}-{value.month:02d}-{value.day:02d}"
    raise ValueError(f"Unsupported calendar frequency {value.freqstr!r}")


def _at_precision(value: pd.Period | pd.Timestamp, precision: str) -> pd.Period | pd.Timestamp:
    """允许把更细的值归入日历期间，拒绝把一整年或一整月猜成某一天。"""
    if isinstance(value, pd.Period):
        if precision in _FREQUENCIES:
            first = value.asfreq(_FREQUENCIES[precision], how="start")
            if first != value.asfreq(_FREQUENCIES[precision], how="end"):
                raise ValueError(f"Cannot refine {value} ({value.freqstr}) to {precision}")
            return first
        if value.freqstr != "D":
            raise ValueError(f"Cannot refine {value} ({value.freqstr}) to {precision}")
        value = value.start_time
    if precision in _FREQUENCIES or precision == "day":
        local = value.tz_localize(None) if value.tz is not None else value
        if precision == "day":
            return local.normalize()
        return local.to_period(_FREQUENCIES[precision])
    return value


def _check_ordinal_year(text: str, fmt: str, result: pd.Timestamp) -> None:
    """核对元旦是否属于输入的年份，避免把平年的第 366 天悄悄进位到次年。"""
    year = f"{result.year:04d}"
    # 要求输入中年份所在的位置匹配结果年份。保留 %% 转义和原格式中的时区、亚秒。
    literal_year_format = "%%".join(
        part.replace("%Y", year).replace("%y", year[-2:]) for part in fmt.split("%%")
    )
    # 追加年份，使 %j 仍按同一个公历年份解析，即使原来的年份指令已经换成了文字。
    check = pd.to_datetime(f"{text}/{year}", format=f"{literal_year_format}/%Y", exact=True, errors="coerce")
    if pd.isna(check):
        raise ValueError("Day 366 requires a leap year")


def convert_dates(
    values: pd.Series, precision: str, fmt: str | None, errors: DateErrors,
) -> tuple[pd.Series, str]:
    """先识别整列的精度，再转换；缺失、行序和列名均保留。"""
    if precision not in ("auto", "year", "quarter", "month", "day", "datetime"):
        raise ValueError(f"Unknown date precision {precision!r}")
    if errors not in ("raise", "coerce"):
        raise ValueError("errors must be 'raise' or 'coerce'")
    format_kind = _format_precision(fmt) if fmt is not None else None
    has_ordinal_day = fmt is not None and "%j" in fmt.replace("%%", "")
    if fmt is None and pd.api.types.is_datetime64_any_dtype(values.dtype):
        if precision in ("auto", "datetime"):
            return values.copy(), "datetime"
        local = values.dt.tz_localize(None) if values.dt.tz is not None else values
        if precision == "day":
            return local.dt.normalize(), "day"
        return local.dt.to_period(_FREQUENCIES[precision]), precision
    # 调查年份和月份常在一列里重复出现。缓存本次转换的常用输入，相同日期只解析一次。
    cached_calendar = lru_cache(maxsize=256, typed=True)(calendar_value)
    parsed = []
    kinds = set()
    for row, raw in values.items():
        if pd.api.types.is_scalar(raw) and pd.isna(raw):
            parsed.append(pd.NaT)
            continue
        try:
            if fmt is None:
                if isinstance(raw, (str, int, float, np.integer, np.floating)):
                    value, kind = cached_calendar(raw)
                else:
                    value, kind = calendar_value(raw)
            else:
                text = str(int(raw)) if isinstance(raw, (float, np.floating)) and raw.is_integer() else str(raw)
                value = pd.to_datetime(text, format=fmt, exact=True, errors="raise")
                if pd.isna(value):
                    raise ValueError(f"Expected a date matching {fmt!r}")
                if has_ordinal_day and value.dayofyear == 1:
                    _check_ordinal_year(text, fmt, value)
                kind = format_kind
                value = _at_precision(value, kind)
            if precision != "auto":
                value = _at_precision(value, precision)
            parsed.append(value)
            kinds.add(kind)
        except (ValueError, TypeError, OverflowError) as error:
            if errors == "raise":
                raise ValueError(f"Cannot convert {values.name!r} at row {row!r}: {raw!r}. {error}") from error
            parsed.append(pd.NaT)
    target = precision
    if target == "auto":
        if len(kinds) > 1:
            raise ValueError(f"Mixed date precision {sorted(kinds)}; specify a common precision")
        if kinds:
            target = kinds.pop()
        elif format_kind:
            target = format_kind
        elif isinstance(values.dtype, pd.PeriodDtype):
            _, target = calendar_value(pd.Period(ordinal=0, freq=values.dtype.freq))
        else:
            raise ValueError("Cannot infer date precision without valid dates; specify precision")
    if target in _FREQUENCIES:
        array = pd.PeriodIndex(parsed, freq=_FREQUENCIES[target])
    else:
        times = [pd.Timestamp(value) if value is not pd.NaT else pd.NaT for value in parsed]
        zones = {str(value.tz) if value.tz is not None else None for value in times if value is not pd.NaT}
        if None in zones and len(zones) > 1:
            raise ValueError("Cannot mix timezone-aware and naive timestamps")
        if len(zones) > 1:
            times = [value.tz_convert("UTC") if value is not pd.NaT else pd.NaT for value in times]
        array = pd.DatetimeIndex(times)
    return pd.Series(array, index=values.index, name=values.name), target
