#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/__init__.py

"""回归模型与原生推断结果。"""

from .base import EstimateBase, EstimateResult
from .ols import OLS

__all__ = ["OLS", "EstimateBase", "EstimateResult"]
