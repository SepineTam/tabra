* Stata 18 / ivreg2 4.1.12 / ranktest 2.0.04.
* Example: do reference.do "survey.csv" "new-reference.csv"
version 18
args source target
import delimited using "`source'", clear varnames(1) asdouble
tempname results
file open `results' using "`target'", write
file write `results' "endogenous,spec,estimator,idstat,widstat,j,c,first1,first2" _n
foreach endo in one two {
    local d endogenous
    if "`endo'" == "two" local d endogenous second_endog
    foreach spec in iid hc cl cl2 fe_iid fe_hc fe_cl fe_non_nested fe_cl2 twoway_fe_cl {
        local command ivreg2
        local opt
        if inlist("`spec'","hc","fe_hc") local opt robust
        if inlist("`spec'","cl","fe_cl","twoway_fe_cl") local opt cluster(firm)
        if inlist("`spec'","cl2","fe_cl2") local opt cluster(firm year)
        if "`spec'"=="fe_non_nested" local opt cluster(year)
        if substr("`spec'",1,3)=="fe_" {
            local command ivreghdfe
            local opt `opt' absorb(firm)
        }
        if "`spec'"=="twoway_fe_cl" {
            local command ivreghdfe
            local opt `opt' absorb(firm year)
        }
        local methods 2sls
        if "`endo'"=="one" & inlist("`spec'","iid","hc","cl") local methods 2sls liml fuller kclass gmm cue
        foreach method of local methods {
            local eopt
            if "`method'"=="gmm" local eopt gmm2s
            if "`method'"=="cue" local eopt cue
            if "`method'"=="liml" local eopt liml
            if "`method'"=="fuller" local eopt fuller(1)
            if "`method'"=="kclass" local eopt kclass(.6)
            if "`command'"=="ivreg2" {
                quietly ivreg2 outcome z (`d'=instrument instrument2 instrument3), `opt' `eopt' first endog(`d')
            }
            else quietly ivreghdfe outcome z (`d'=instrument instrument2 instrument3), `opt' `eopt' first endog(`d')
            matrix FS = e(first)
            scalar lm = e(idstat)
            scalar weak = e(widstat)
            scalar over = e(j)
            scalar endog_c = e(estat)
            if "`spec'"=="iid" & "`method'"=="gmm" {
                * Tabra uses heteroskedastic 2-step weighting even when the reported coefficient VCE is iid.
                quietly ivregress gmm outcome z (`d'=instrument instrument2 instrument3), wmatrix(robust) vce(unadjusted)
                quietly estat overid
                scalar over = r(HansenJ)
            }
            file write `results' "`endo',`spec',`method'," %22.16g (lm) "," %22.16g (weak) "," %22.16g (over) "," %22.16g (endog_c) "," %22.16g (FS[4,1]) "," %22.16g (FS[4,2]) _n
        }
    }
}
file close `results'
