# 线性 IV 诊断的 Stata 参考

survey.csv 是 144 行的合成面板。stata.csv 由 Stata/MP 18、ivreg2 4.1.12、ranktest 2.0.04 和 ivreghdfe 生成。要单独再生成一份，在本目录运行 `do reference.do "survey.csv" "new-reference.csv"`。35 个规格包括一个或两个内生变量、六种估计方法、同方差或稳健协方差、一或两维聚类、固定效应和嵌套的自由度修正。

同方差下的识别统计量是 Anderson LM 和 Cragg–Donald Wald F；稳健与聚类下分别使用 Kleibergen–Paap rk LM 和 rk Wald F。计算时把偏回归后的工具与内生列各自白化，按规范相关矩阵的最弱奇异方向投影矩条件。LM 的得分使用受限残差，Wald 使用非受限残差。每个内生变量另外计算自己的排除工具第一阶段 F。[Kleibergen 与 Paap 的原文](https://doi.org/10.1016/j.jeconom.2005.02.011) · [ivreg2 作者的统计量说明](https://doi.org/10.1177/1536867X0800700402)

J 检验采用对应的同方差 Sargan 或有效 GMM 准则。二步 GMM 使用第一步的权重，CUE 使用其最终目标函数。Tabra 的 GMM 在 coefficient VCE 选 unadjusted 时仍用异方差 GMM 权重，故 reference.do 对这个规格另取 Stata `ivregress gmm, wmatrix(robust) vce(unadjusted)` 的 Hansen J。内生性 C 统计在同一外生性原假设下，用扩展矩协方差和其主子矩阵进行差分检验。

两种双向聚类样本的扩展矩协方差不正定，Stata 的 endog() 返回零哨兵。Tabra 在这些规格中将 C 统计及 p 值返回为 None，保留其余可识别的统计量。恰好识别时 J 及其 p 值为 None。
