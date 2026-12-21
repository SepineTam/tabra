#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/base.py

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ...data import Dataset, Variable, VariableType
from ...data.metadata import VariableMetadata
from ...io.base import TableOutputBase


class EstimateResult(TableOutputBase):
    """保存一次估计的结果。读取属性只使用本次估计留下的数值。

    coef 的索引是参数名，vcov 的行、列都按相同的参数顺序排列。
    sample 按原数据行号排列。例如 [True, False, True] 表示第 0、2 行入样。
    """

    def __init__(
        self,
        *,
        dependent: VariableMetadata,
        coef: Variable,
        vcov: Dataset,
        sample: Variable,
        vce: str,
        df_inference: float | None,
    ) -> None:
        """把 fit() 算好的系数、协方差和入样标记保存为一次回归的结果。

        self 是 Python 自动传入的结果对象。签名中的 * 表示后面的参数都按名称传入，例如 sample=used_rows。

        参数
        ----
        dependent : VariableMetadata
            因变量的说明信息，包括变量名、标签和类型。例如工资是因变量时，
            传入 data.get_variable("wage").metadata，之后用 result.dependent.label 取回工资的变量标签。
        coef : Variable
            本次估计得到的一列系数，每个参数占一行。索引是唯一的参数名，值是对应的估计值。
            例如索引为 ["education", "_cons"] 时，第一个值是教育年限的系数，第二个值是截距。
        vcov : Dataset
            系数的方差协方差矩阵。有几个系数就有几行、几列，行和列都按 coef 的参数顺序排列，
            列名也要与参数名一致。上例中左上角是教育年限系数的方差，开平方就得到它的标准误。
        sample : Variable
            原数据每一行是否参与了这次估计。长度等于原数据行数，使用从 0 开始的原始行号，
            每个值都必须是 True 或 False。例如 [True, False, True, True] 表示第二个人被排除，
            其余三人参与了回归，因此 result.n_obs 等于 3。
        vce : str
            记录 fit() 采用了哪种标准误计算方法。例如 "unadjusted" 表示常规标准误。
            这个名称用于说明结果，标准误的数值取自传入的 vcov。
        df_inference : float | None
            计算 p 值和置信区间时使用的自由度。传入有限正数时使用相应自由度的 t 分布。
            例如上面三人入样，普通 OLS 估计教育年限和截距两个参数，残差自由度为 3 - 2 = 1，
            因此传入 1。模型使用标准正态分布做 z 检验时，传入 None。
        """
        super().__init__()
        self._style = "stata"
        if sample.dtype is not VariableType.boolean or sample.values.hasnans:
            raise ValueError("sample must contain only True or False")
        if not sample.values.index.equals(pd.RangeIndex(len(sample.values))):
            raise ValueError("sample must be in original dataset row order")
        # 系数和协方差可恰好全为 0/1，这里检查原始数值类型。
        if VariableType.storage_family(coef.values) not in (VariableType.integer, VariableType.float):
            raise ValueError("coef must contain real-valued estimates")
        if df_inference is not None and (not np.isfinite(df_inference) or df_inference <= 0):
            raise ValueError("df_inference must be positive and finite")

        terms = coef.values.index
        covariance = vcov.to_pandas()
        if not terms.is_unique or covariance.shape != (len(terms), len(terms)):
            raise ValueError("vcov must be square with one row and column per unique term")
        labels = pd.Index(terms.tolist(), dtype=object, tupleize_cols=False)
        columns = pd.Index(covariance.columns.tolist(), dtype=object, tupleize_cols=False)
        if not labels.equals(columns) or any(
            pd.api.types.is_bool(term) != pd.api.types.is_bool(column)
            for term, column in zip(labels, columns, strict=True)
        ):
            raise ValueError("vcov columns must match the coefficient names in order")
        if any(VariableType.storage_family(column) not in (VariableType.integer, VariableType.float)
               for _, column in covariance.items()):
            raise ValueError("vcov must contain real-valued covariances")
        self._covariance = covariance.to_numpy(dtype=float, na_value=np.nan, copy=True)
        if np.isinf(self._covariance).any():
            raise ValueError("vcov must not contain infinite values")
        if not np.allclose(self._covariance, self._covariance.T, rtol=1e-12, atol=0, equal_nan=True):
            raise ValueError("vcov must be symmetric")
        if (self._covariance.diagonal() < 0).any():
            raise ValueError("Coefficient variances must be nonnegative")
        self._terms = labels
        self._coef = coef.copy()
        self._sample = sample.copy()
        self._n_obs = int(sample.values.sum())
        self.dependent = deepcopy(dependent)
        self.vce = vce
        self._df_inference = df_inference
        self._distribution = stats.norm if df_inference is None else stats.t(df_inference)

    @property
    def df_inference(self) -> float | None:
        """返回推断使用的自由度；None 表示使用标准正态分布。"""
        return self._df_inference

    def summary(self) -> pd.DataFrame:
        """按参数名返回系数、标准误、检验值、双侧 p 值与 95% 置信区间。"""
        lower, upper = self.conf_int()
        return pd.DataFrame({
            "coef": self.coef.values, "std_error": self.std_error.values,
            self.statistic_name: self.statistic.values, "p_value": self.p_value.values,
            "lower": lower.values, "upper": upper.values,
        })

    def _display_frame(self) -> pd.DataFrame:
        """为 HTML、LaTeX 和 Word 把参数名显示为第一列。"""
        return self.summary().rename_axis("term").reset_index()

    def __str__(self) -> str:
        """按会话样式展示估计结果。"""
        table = self.summary().to_string()
        if self._style == "simple":
            return table
        return f"{self.dependent.name}   N = {self.n_obs}   VCE = {self.vce}\n{table}"

    def _save_text(self, path: Path) -> None:
        """保存 UTF-8 纯文本估计报告。"""
        path.write_text(str(self) + "\n", encoding="utf-8")

    def _writers(self):
        """估计结果还支持纯文本导出。"""
        return {**super()._writers(), ".txt": self._save_text}

    def save(self, path: str | Path, *, replace: bool = False) -> Path:
        """按后缀原子写入 .txt、.tex 或 .docx 估计报告。"""
        return super().save(path, replace=replace)

    @property
    def statistic_name(self) -> str:
        """返回系数检验所用的统计量名称。"""
        return "z" if self._df_inference is None else "t"

    @property
    def sample(self) -> Variable:
        """返回覆盖原数据全部行的入样标记副本，True 表示该行参与了本次估计。"""
        return self._sample.copy()

    @property
    def n_obs(self) -> int:
        """返回创建结果时已数好的入样行数。"""
        return self._n_obs

    @property
    def coef(self) -> Variable:
        """返回以参数名为索引的系数列副本。"""
        return self._coef.copy()

    def coefficient(self, term: Hashable) -> float:
        """按完整参数名取一个系数，例如 result.coefficient("education")。"""
        position = self._terms.get_loc(term)
        if pd.api.types.is_bool(term) != pd.api.types.is_bool(self._terms[position]):
            raise KeyError(term)
        return float(self._coef.values.iloc[position])

    @property
    def vcov(self) -> Dataset:
        """返回参数的协方差矩阵副本，行顺序与列名顺序一致。"""
        return Dataset.from_pandas(pd.DataFrame(self._covariance, columns=self._coef.values.index))

    def _parameter_variable(self, name: str, values: np.ndarray) -> Variable:
        """用原系数的参数名和顺序保存一列统计量，每个参数对应一个值。"""
        return Variable(name, pd.Series(values, index=self._coef.values.index.copy(), name=name))

    @property
    def std_error(self) -> Variable:
        """对协方差矩阵的对角线开平方，得到每个系数的标准误。"""
        return self._parameter_variable("std_error", np.sqrt(self._covariance.diagonal()))

    @property
    def statistic(self) -> Variable:
        """检验各系数是否为零。系数除以标准误得到 t 或 z 值，标准误为零时返回缺失。"""
        estimates = self._coef.to_numpy(dtype=float)
        errors = self.std_error.to_numpy()
        statistic = np.full(len(estimates), np.nan)
        np.divide(estimates, errors, out=statistic, where=errors > 0)
        return self._parameter_variable(self.statistic_name, statistic)

    @property
    def p_value(self) -> Variable:
        """按本次估计使用的 t 分布或标准正态分布，计算各系数检验的双侧 p 值。"""
        absolute_statistic = np.abs(self.statistic.to_numpy())
        return self._parameter_variable("p_value", 2 * self._distribution.sf(absolute_statistic))

    def conf_int(self, level: float = 0.95) -> tuple[Variable, Variable]:
        """返回各系数的双侧置信区间。用 lower, upper = result.conf_int(0.90) 取 90% 区间的两端。"""
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        estimates = self._coef.to_numpy(dtype=float)
        critical_value = self._distribution.isf((1 - level) / 2)
        width = critical_value * self.std_error.to_numpy()
        return (
            self._parameter_variable("ci_lower", estimates - width),
            self._parameter_variable("ci_upper", estimates + width),
        )


class EstimateBase(ABC):
    """估计方法的公共入口。具体模型负责选样本、拟合并生成本次结果。"""

    @abstractmethod
    def fit(self, data: Dataset) -> EstimateResult:
        """在给定数据上执行估计，每次成功调用都返回独立的结果实例。"""
