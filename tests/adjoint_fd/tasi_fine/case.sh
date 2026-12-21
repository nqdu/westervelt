# the tasi case at half the time step, where an inexact solve would show most: the
# accelerations must not lose accuracy as dt falls
source "$HERE/tasi/case.sh"
DATA_FROM=tasi
CFG_SET=("simulation.dt 0.01" "simulation.nstep 300")
