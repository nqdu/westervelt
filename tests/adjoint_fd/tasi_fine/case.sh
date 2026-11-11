# the tasi case at half the time step: the continuous adjoint's error against the
# derivative of the discrete misfit is O(dt^2), so it should drop about four times
source "$HERE/tasi/case.sh"
DATA_FROM=tasi
CFG_SET=("simulation.dt 0.01" "simulation.nstep 300")
