# the westervelt case in scaled units (as acoustic_scaled): the residual adjoint
# source (scale_pressure * scale_t on reading), the D4 factor of beta in the
# nonlinear mass and in the beta and kappa kernels, and the kernels' 1/L^3.
#
# A point source's amplitude is in the solver's units: the physical load of a
# pressure source P is P (L^3 / T^2) S(t) delta / kappa0, L = grid.scaling_length,
# T = L sqrt(scaling.density / scaling.modulus) (see docs/example.md). Here
# L^3/T^2 = 125 / (25 * 2/30) = 75, so the source factor is divided by 75 to keep the
# physical field -- and its nonlinearity -- that of the westervelt case.
DATA_FROM=westervelt
source "$HERE/westervelt/case.sh"
CFG_SET+=("scaling.density 2.0" "scaling.modulus 30.0" "scaling.force 1000.0")
MESH_SET=("grid.scaling_length 5.0")
case_setup() {
    mkdir -p DATA/tomo_files
    python3 "$HERE/westervelt/make_model.py" DATA/tomo_files/fluid.xyz
    sed -i 's/^60.0        # factor/0.8         # factor = 60 \/ 75/' DATA/source.in
    grep -q "^0.8 " DATA/source.in || { echo "westervelt_scaled: source factor not set"; exit 1; }
}
