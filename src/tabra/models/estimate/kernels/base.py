#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/base.py

from .stats import EstimationStats


class BaseModel:
    """复用估计自由度、拟合优度和完整样本准备。"""

    @staticmethod
    def _prepare_df(df, y, x, extra_cols=None):
        """选取方程所需列并留下完整观测。"""
        use_cols = [y] + list(x)
        if extra_cols:
            use_cols.extend(extra_cols)
        return df[list(dict.fromkeys(use_cols))].dropna()

    @staticmethod
    def _model_df(k_vars, is_con=True):
        """由回归参数个数扣除显式截距，得到模型自由度。"""
        return EstimationStats.model_df(k_vars, is_con=is_con)

    @staticmethod
    def _resid_df(n_obs, k_vars):
        """由可用观测数减去估计参数个数，得到残差自由度。"""
        return EstimationStats.resid_df(n_obs, k_vars)

    @classmethod
    def _adjusted_r_squared(cls, r_squared, n_obs, k_vars, is_con=True):
        """用含截距或无截距模型相应的总自由度调整拟合优度。"""
        return EstimationStats.adjusted_r_squared(
            r_squared, n_obs, k_vars, is_con=is_con
        )

    @staticmethod
    def _pseudo_r_squared(ll, ll_0):
        """计算 McFadden 伪 R 方。"""
        return EstimationStats.pseudo_r_squared(ll, ll_0)

    @staticmethod
    def _f_statistics(sse, ssr, df_model, df_resid):
        """计算联合显著性的 F 统计量及右尾概率。"""
        return EstimationStats.f_statistics(sse, ssr, df_model, df_resid)
