# the tasi case measured on displacement and pressure only: in `tasi` the temperature
# misfit is about 100 times the others, so this is the case that checks the path from
# the mechanical adjoint sources (through mu, the moment vector Y and Lambda) into
# every kernel, the thermal ones included
source "$HERE/tasi/case.sh"
DATA_FROM=tasi
SEIS="el:semd ac:semp"
