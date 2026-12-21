#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/ols.py

"""普通最小二乘模型的原生 Dataset 入口。"""

from .command import EstimationModel, names


class OLS(EstimationModel):
    """保存 OLS 的变量、截距和样本条件。"""

    def __init__(
        self,
        y: str,
        x: str | list[str],
        *,
        is_con: bool = True,
        condition=None,
        params=None,
    ):
        """配置待估计的因变量和解释变量。"""
        super().__init__(
            "ols", y, names(x, "x", empty=True), condition, params, {"is_con": is_con}
        )
