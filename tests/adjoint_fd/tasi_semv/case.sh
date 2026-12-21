# the tasi case measured on velocity (and pressure): the solid's adjoint source is
# converted by the transpose of the implicit scheme's own velocity (misfit.py --implicit)
source "$HERE/tasi/case.sh"
DATA_FROM=tasi
CFG_SET=("seismograms.fields.velocity true")
SEIS="el:semv ac:semp"
# the horizontal component above the source has an energy close to the default threshold of
# cc (1e-4 of the largest): a perturbation would switch it on and off, and the misfit jump
MISFIT_OPTS="$MISFIT_OPTS --min_energy 3e-4"
