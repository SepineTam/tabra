#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/test_session_results.py

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabra import load_data


def test_successful_fit_history_and_failed_fit_are_isolated(tmp_path: Path, capsys) -> None:
    """失败的拟合不抢占当前结果；命名记录、报告文件和显示设置逐会话独立。"""
    df = pd.DataFrame({"x": [1, 2, 4, 7, 9], "y": [1., 7., 9., 16., np.nan]})
    tab = load_data(df)
    other = load_data(df)
    assert tab.model is None and tab.result is None and tab.results.history == ()
    with pytest.raises(ValueError):
        tab.results.store("empty")
    tab.set_style("simple")
    tab.display_result(True)
    result = tab.est.reg("y", "x")
    assert "coef" in capsys.readouterr().out
    assert result.df_inference == 2
    assert result.sample.values.tolist() == [True] * 4 + [False]
    tab.results.store("base")
    assert tab.result is result and tab.results.get("base") is result
    model = tab.model
    assert model is not None and tab.results.history[-1].model is model
    with pytest.raises((KeyError, ValueError)):
        tab.est.reg("y", "absent")
    assert tab.model is model and tab.result is result and len(tab.results.history) == 1
    for suffix in ("txt", "tex", "docx"):
        path = tmp_path / f"base.{suffix}"
        assert result.save(path) == path
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            result.save(path)
        assert path.read_bytes() == before
        assert result.save(path, replace=True) == path
    assert result.summary().index.tolist() == ["x", "_cons"]
    tab.display_result(False)
    tab.set_style("stata")
    second = tab.est.ols("y", ["x"], is_con=False)
    assert capsys.readouterr().out == ""
    assert second is tab.results.last and tab.results.get("base") is result
    assert other.results.history == ()
    tab.results.clear()
    assert tab.model is None and tab.result is None
    with pytest.raises(KeyError):
        tab.results.get("base")
