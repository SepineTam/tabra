#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/stats.py

import numpy as np
from scipy import stats as sp_stats


def f_pval(value, df1, df2):
    """返回 F 统计量的右尾概率。"""
    return float(sp_stats.f.sf(value, df1, df2))


def t_pval(value, df):
    """返回双侧 t 检验的 p 值。"""
    return float(2 * sp_stats.t.sf(abs(value), df))


class EstimationStats:
    """Utility class for reusable estimator statistics."""

    @staticmethod
    def model_df(k_vars, is_con=True):
        """由回归参数个数扣除显式截距，得到模型自由度。"""
        return (k_vars - 1) if is_con else k_vars

    @staticmethod
    def resid_df(n_obs, k_vars):
        """由可用观测数减去估计参数个数，得到残差自由度。"""
        return n_obs - k_vars

    @classmethod
    def adjusted_r_squared(cls, r_squared, n_obs, k_vars, is_con=True):
        """用含截距或无截距模型相应的总自由度调整拟合优度。"""
        df_resid = cls.resid_df(n_obs, k_vars)
        if df_resid <= 0:
            return 0.0
        adj_n = (n_obs - 1) if is_con else n_obs
        return 1 - (1 - r_squared) * adj_n / df_resid

    @staticmethod
    def pseudo_r_squared(ll, ll_0):
        """计算 McFadden 伪 R 方。"""
        return 1 - ll / ll_0 if ll_0 != 0 else 0.0

    @staticmethod
    def r_squared(ssr, sst):
        """由残差平方和与总平方和计算拟合优度。"""
        if sst <= 0:
            return 0.0
        return 1 - ssr / sst

    @staticmethod
    def f_statistics(sse, ssr, df_model, df_resid):
        """计算联合显著性的 F 统计量及右尾概率。"""
        if df_model <= 0 or df_resid <= 0 or ssr <= 0 or sse < 0:
            return np.nan, np.nan
        f_stat = (sse / df_model) / (ssr / df_resid)
        return f_stat, f_pval(f_stat, df_model, df_resid)

    @staticmethod
    def mse(ssr, df_resid):
        """计算残差均方。"""
        if df_resid <= 0:
            return 0.0
        return ssr / df_resid

    @classmethod
    def root_mse(cls, ssr, df_resid):
        """计算残差均方根。"""
        return np.sqrt(cls.mse(ssr, df_resid))
