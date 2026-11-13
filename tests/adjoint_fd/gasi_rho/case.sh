# GASI density kernels at frozen reference fields (Elasto_Gravity.pdf Eq. 131
# without delta g, delta H, delta p0): the gasi case, with rho perturbed instead.
# run.sh computes the reference field once, from the starting model, and every
# perturbed run reuses it, which is exactly the frozen-reference derivative.
source "$HERE/gasi/case.sh"
DATA_FROM=gasi
FD_PARAMS="solid:rho fluid:rho"
CFG_SET=("adjoint.reference_fields frozen")
