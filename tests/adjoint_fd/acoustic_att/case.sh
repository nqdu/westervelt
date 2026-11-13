# the water box with attenuation, xfwd_ac
DATA_FROM=acoustic
SOLVER=xfwd_ac
SEIS="ac:semp"
MAX_LAG=2.0
CFG_SET=("materials.domain [{tag: 0, fileorstr: '0 1 1.03 1.5 80', type: str}]")
CHECK_SLS=1
TRUE_PERT="fluid:kappa:0.05:-5:5:-45:15"
FD_PARAMS="fluid:rho fluid:kappa fluid:Qkappa:0.004"
BUMP_fluid="8 0 -50 12"
