* 传入 examples.api.sample.model_survey() 导出的数据和期望的 CSV 输出文件名。
version 18
clear all
set more off
args data output
use "`data'", clear
file open out using "`output'", write replace text
file write out "case,term,coefficient,std_error" _n
foreach cmd in ivprobit ivtobit {
    local y = cond("`cmd'"=="ivprobit","response","outcome")
    foreach method in mle twostep {
        foreach vce in unadjusted robust {
            if "`method'" == "twostep" & "`vce'" == "robust" continue
            local options ""
            if "`method'"=="twostep" local options "twostep"
            if "`vce'"=="robust" local options "`options' vce(robust)"
            if "`cmd'"=="ivtobit" local options "`options' ll(0)"
            quietly `cmd' `y' z (endogenous second_endog = instrument instrument2), `options'
            foreach term in endogenous second_endog z _cons {
                file write out "`cmd'_`method'_`vce',`term'," %22.12g (_b[`term']) "," %22.12g (_se[`term']) _n
            }
        }
    }
}
file close out
