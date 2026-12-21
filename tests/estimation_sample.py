#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tests/estimation_sample.py

import numpy as np
import pandas as pd

from tabra import Tabra, load_data


def model_survey() -> Tabra:
    """生成含连续、二元、有序响应及工具变量的固定面板，供未来命令的调用示例使用。"""
    rng = np.random.default_rng(7301)
    n = 144
    x, z, instrument, instrument2, shock, noise = rng.normal(size=(6, n))
    endogenous = instrument + 0.5 * shock + noise
    outcome = 1 + 0.7 * x + 0.4 * z + endogenous + shock
    frame = pd.DataFrame({
        "firm": np.repeat(np.arange(24), 6), "year": np.tile(np.arange(2020, 2026), 24),
        "x": x, "z": z, "instrument": instrument, "instrument2": instrument2,
        "endogenous": endogenous, "second_endog": instrument2 + rng.normal(size=n),
        "outcome": outcome, "response": (x + rng.normal(size=n) > 0).astype(int),
        "selected": (z + rng.normal(size=n) > 0).astype(int),
        "level": np.digitize(outcome, [0., 2.]), "choice": rng.integers(0, 3, n),
    })
    frame["treat"] = frame["response"]
    frame["observed_outcome"] = frame["outcome"].where(frame["selected"].eq(1))
    frame["events"] = rng.poisson(np.exp(0.2 + 0.3 * x))
    return load_data(frame)
