# the westervelt case in a power-law fluid (Westervelt.pdf sec. 2-3, a_l = eps0 a_l^0):
# alpha0 = 0.02 per unit length at f_ref = 0.2 (eps0 = 0.024, sum a_l = 0.55), y0 = 1.5,
# beta = 3.5 tapered around the source as in westervelt. ln(rho), ln(kappa0),
# ln(alpha0) (U8) and beta; a perturbation of rho, kappa or alpha0 rebuilds the
# stored attenuation factors (fd_tools.py), CHECK_SLS checks that rebuild first.
# Strengths from tools/wsem/attenuation/fit_powerlaw.py --fmin 0.05 --fmax 0.6
#   --fref 0.2 --y0 1.5 --N 8 (one zero pole dropped).
DATA_FROM=westervelt
BETA_ARGS="${BETA_ARGS:---alpha0 0.02}"
source "$HERE/westervelt/case.sh"
CFG_SET+=("materials.attenuation {freq_ref: 0.2, user_att: true, solid: {w_sls: [1.0], tau_sls: [0.0]}, fluid: {model: power_law, y0: 1.5, freq_range: [0.05, 0.6], w_sls: [0.08650334626, 0.238185842, 0.6558416267, 1.805851413, 4.972388444, 13.69140709, 37.69911184], tau_sls: [0.3564960365, 0.3578195513, 0.6776876188, 1.061122336, 2.024881109, 0.514019857, 18.15506233], fit_inputs: {freq_ref: 0.2, freq_range: [0.05, 0.6], y0: 1.5}}}")
CHECK_SLS=1
FD_PARAMS="fluid:rho fluid:kappa fluid:alpha0 fluid:beta:0.2"
# the data also differ in alpha0 (+30 % around the kappa anomaly), so the residual
# carries an amplitude part and the alpha0 kernel a measurable share
TRUE_PERT="fluid:kappa:0.05:-5:5:-45:15 fluid:alpha0:0.3:-5:5:-45:15"
# The FD bump is kept off the source (weight 3e-4 there, against 0.08 for the bump of
# the westervelt case). A pressure source's load is (P/kappa0(x_s)) S(t) delta, so a
# kappa0 perturbation at the source changes the forcing, which the kernels hold fixed
# (Westervelt.pdf sec. 7.1 and 7.4, as AcousticKernel does); with the bump on the
# source the l2 kappa check reads 7.4 % (7.9 % at beta = 0) from that alone.
BUMP_fluid="8 0 -40 10"
