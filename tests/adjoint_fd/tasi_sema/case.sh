# the tasi case measured on acceleration (and pressure), as tasi_semv
source "$HERE/tasi/case.sh"
DATA_FROM=tasi
CFG_SET=("seismograms.fields.acceleration true")
SEIS="el:sema ac:semp"
# the horizontal component above the source has an energy close to the default threshold of
# cc (1e-4 of the largest): a perturbation would switch it on and off, and the misfit jump
MISFIT_OPTS="$MISFIT_OPTS --min_energy 7e-4"
