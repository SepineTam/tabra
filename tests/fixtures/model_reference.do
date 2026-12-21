* 生成固定企业面板上的 Stata 参考结果。两个参数分别是数据与输出 CSV 的路径。
version 18
clear all
set more off
args data output
use "`data'", clear
xtset firm year
file open report using "`output'", write replace text
file write report "case,term,N,coefficient,std_error,p_value,df_inference" _n
quietly regress outcome x z
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "ols,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly regress outcome x z, noconstant
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "ols_no_constant,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly areg outcome x z, absorb(firm)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "hdfe,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly xtreg outcome x z, fe
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "xt_fe,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly xtreg outcome x z, re
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "xt_re,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly xtreg outcome x z, be
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "xt_be,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly xtreg outcome x z, mle
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "xt_mle,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly xtreg outcome x z, pa
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "xt_pa,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly logit response x z
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "logit,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly probit response x z
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "probit,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly oprobit level x z
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "oprobit,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ologit level x z
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "ologit,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly mlogit choice x z, base(0)
matrix report_table = r(table)
local pos = colnumb(report_table, "1:x")
file write report "mlogit,1:x," %9.0f (e(N)) "," %24.17g (_b[1:x]) "," %24.17g (_se[1:x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly glm events x z, family(poisson) link(log)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "glm,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly qreg outcome x z, quantile(.5)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "qreg,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly tobit outcome x z, ll(0) ul(2)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "tobit,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly tobit outcome x z, ll(0) ul(2) vce(robust)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "tobit_rob,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly heckman observed_outcome x, select(selected = x z)
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "heck_ml,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly heckman observed_outcome x, select(selected = x z) twostep
matrix report_table = r(table)
local pos = colnumb(report_table, "x")
file write report "heck_two,x," %9.0f (e(N)) "," %24.17g (_b[x]) "," %24.17g (_se[x]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivregress 2sls outcome x z (endogenous = instrument instrument2)
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivreg,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivregress gmm outcome x z (endogenous = instrument instrument2)
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivreg_gmm,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivregress liml outcome x z (endogenous = instrument instrument2)
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivreg_liml,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivprobit response x z (endogenous = instrument instrument2)
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivprobit_ml,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivprobit response x z (endogenous = instrument instrument2), twostep
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivprobit_two,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivtobit outcome x z (endogenous = instrument instrument2), ll(0)
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivtobit_ml,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivtobit outcome x z (endogenous = instrument instrument2), ll(0) twostep
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "ivtobit_two,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n

quietly ivregress 2sls outcome x z i.firm (endogenous = instrument instrument2), small
matrix report_table = r(table)
local pos = colnumb(report_table, "endogenous")
file write report "iv_absorb,endogenous," %9.0f (e(N)) "," %24.17g (_b[endogenous]) "," %24.17g (_se[endogenous]) "," %24.17g (report_table[4,`pos']) "," %24.17g (report_table[7,`pos']) _n
file close report
