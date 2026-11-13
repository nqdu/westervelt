# westervelt_att with beta = 0 everywhere: the linear power-law fluid (rho, kappa0,
# alpha0 kernels; no beta dataset in a linear database)
BETA_ARGS="--beta 0 --alpha0 0.02"
source "$HERE/westervelt_att/case.sh"
FD_PARAMS="fluid:rho fluid:kappa fluid:alpha0"
