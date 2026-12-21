# water over a solid half box with heat conduction in both, xtasi (heat.pdf)
# Driven by a heat pulse in the solid; displacement, pressure and temperature are all
# measured, and every parameter of the three physics is checked, the thermal ones
# (heat group: rho*cv, conductivity, expansion) over a bump straddling the seafloor
# so that both the solid's and the water's thermal kernels enter.
SOLVER=xtasi
SCHEME=NewmarkImplicit
SEIS="el:semd ac:semp heat:semt"
MAX_LAG=1.0
MISFIT_OPTS="--implicit"
# The "observed" data differ in all three physics, so that every measurement has a
# residual well above what one FD bump changes: with a small residual the misfit is
# dominated by its curvature over the bump, and the central difference by its cubic
# term (single precision rules out a much smaller EPS)
TRUE_PERT="heat:xalpha_T:0.3:0:0:-1:3 solid:kappa:0.05:2:0:-2:2 fluid:kappa:0.05:1:0:1.5:1.5"
FD_PARAMS="solid:rho solid:kappa solid:mu fluid:rho fluid:kappa heat:Cvxrho heat:xkappa_T heat:xalpha_T"
BUMP_solid="1 0 -1.5 1.5"
BUMP_fluid="1 0 1 1.2"
BUMP_heat="0.5 0 -0.2 2"
