#!/bin/bash
# Regenerate the SLS fit figures in this directory.
#
# The fitting code itself now lives in the wsem package, as
# tools/wsem/attenuation/. This script is only a caller: it shows how to invoke
# those modules and reproduces sls_fit.png / sls_fit_compliance.png.
#
#   ./make_figures.sh                 # the band the EXAMPLES use
#   Q=100 N=3 ./make_figures.sh       # override any of Q / N / FMIN / FMAX
#
# wsem is made importable by putting tools/ on PYTHONPATH, so nothing has to be
# installed. If you have run `pip install -e tools/`, drop the PYTHONPATH= and
# the commands below work unchanged from any directory.
set -e

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$here/..:${PYTHONPATH}"

# defaults match EXAMPLES/*/DATA/config.yaml: 5 mechanisms over [1e-3, 1] Hz
FMIN=${FMIN:-0.001}
FMAX=${FMAX:-1.0}
N=${N:-5}
Q=${Q:-50}
SEED=${SEED:-0}

cd "$here"

echo "fitting Q = $Q with $N mechanisms over [$FMIN, $FMAX] Hz"
echo

# ---------------------------------------------------------------- modulus fit
# writes sls_fit.png (--out), prints tau_p / omega_p, and the w_sls / tau_sls
# block for `attenuation.solid` in DATA/config.yaml
set -x
python -m wsem.attenuation.fit_sls \
    --fmin "$FMIN" --fmax "$FMAX" --Q "$Q" --N "$N" --seed "$SEED" \
    --out sls_fit.png
set +x

echo
# ------------------------------------------------------------- compliance fit
# the same module with --fit compliance: writes sls_fit_compliance.png and
# prints the w_sls / tau_sls block for `attenuation.fluid` in DATA/config.yaml.
# (fit_sls_compliance.py is the older stand-alone version of exactly this; its
#  --emit-yaml prints the CORRECTED coefficients, which the database would then
#  correct a second time -- prefer --fit compliance.)
set -x
python -m wsem.attenuation.fit_sls \
    --fmin "$FMIN" --fmax "$FMAX" --Q "$Q" --N "$N" --seed "$SEED" \
    --fit compliance --out sls_fit_compliance.png
set +x

echo
echo "wrote $here/sls_fit.png and $here/sls_fit_compliance.png"
echo
echo "As a library instead of a CLI:"
echo "    from wsem.attenuation.fit_sls import fit_sls, plot_q"
echo "    fit = fit_sls(q_target=$Q, fmin=$FMIN, fmax=$FMAX, nfsamp=100, n_mech=$N)"
echo "    plot_q(fit, $FMIN, $FMAX, fname='sls_fit.png')"
