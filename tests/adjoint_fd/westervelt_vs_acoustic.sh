#!/bin/bash
# beta = 0: the kernels of xwestervelt --adjoint against xfwd_ac --adjoint, same problem.
#
#   bash tests/adjoint_fd/westervelt_vs_acoustic.sh <work_dir>      (env BIN, NP, SAVE_STATE)
#
# In a linear fluid, xwestervelt's p for the source time function T and xfwd_ac's
# potential chi for S solve the same equation with loads (P/kappa) T and (P/kappa) S.
# xfwd_ac's pressure is -chi..; so with T = -S.. (external source time functions, the
# Gaussian S of the water box and its analytic second derivative) the two record the
# same pressure, the same misfits (l2, cc on the pressure), and their kernels for
# ln(rho), ln(kappa) must agree. They differ by discretisation only: xfwd_ac's
# pressure is the Newmark acceleration of a field driven by S, not the field driven
# by S..; its adjoint source is misfit.py's second difference of the residual, not
# the residual; and its kernels pair the potentials, not the pressures. All of it is
# O((omega dt)^2), ~1e-3 here. Reported: the bump predictions of run.sh, and the
# relative L2 difference of the kernel fields outside the PML.
set -e
WORK=$1
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BIN=${BIN:-$ROOT/bin}
NP=${NP:-4}
SAVE_STATE=${SAVE_STATE:-checkpointing}
TOOLS="python3 $HERE/fd_tools.py"
TOL=${TOL:-0.01}

rm -rf "$WORK"; mkdir -p "$WORK"
stage() { local name=$1; shift; if ! "$@" > $name.log 2>&1; then echo "stage $name failed:"; tail -40 $name.log; exit 1; fi; }

for s in ac wv; do
    d=$WORK/$s
    mkdir -p $d/OUTPUT_FILES $d/OBS
    cp -r $HERE/acoustic/DATA $d/
    cd $d
    $TOOLS setcfg DATA/config.yaml source.use_external_stf true
    $TOOLS setcfg DATA/config.yaml source.stf_file stf.h5
    $TOOLS setcfg DATA/config.yaml simulation.time_scheme Newmark
    python3 - <<'PY'
import h5py, numpy as np, yaml
c = yaml.safe_load(open('DATA/config.yaml'))
nt, dt = c['simulation']['nstep'], c['simulation']['dt']
hd = 1.0 / (0.2 * 1.628)            # SeisOBS's Gaussian, f0 = 0.2
a, tc = 1.0 / hd ** 2, 12.0
t = np.arange(nt + 2) * dt - tc
S = np.exp(-a * t * t) / (np.sqrt(np.pi) * hd)
Sdd = S * (4 * a * a * t * t - 2 * a)
import os
for name, f in (('stf_ac.h5', S), ('stf_wv.h5', -Sdd)):
    with h5py.File(os.path.join('DATA', name), 'w') as h:
        h.create_dataset('0', data=np.repeat(f[:, None], 3, axis=1).astype(np.float32))
PY
    cp DATA/stf_$s.h5 DATA/stf.h5
    SOLVER=xfwd_ac; [ $s = wv ] && SOLVER=xwestervelt
    stage mesh mpirun -np $NP $BIN/xmesh3D
    stage db mpirun -np $NP $BIN/xgen_database
    cp OUTPUT_FILES/database.h5 db0.h5
    $TOOLS perturb --db OUTPUT_FILES/database.h5 --mesh OUTPUT_FILES/mesh.h5 \
        --group fluid --param kappa --eps=0.05 --center -5 5 -45 --radius 15
    $TOOLS setcfg DATA/config.yaml adjoint.save_state.type none
    stage obs mpirun -np $NP $BIN/$SOLVER
    cp OUTPUT_FILES/seismograms_$s.h5 OBS/
    cp db0.h5 OUTPUT_FILES/database.h5
    $TOOLS setcfg DATA/config.yaml adjoint.save_state.type $SAVE_STATE
    stage syn mpirun -np $NP $BIN/$SOLVER
    for type in l2 cc; do
        stage misfit_$type python3 $HERE/misfit.py --type $type --measure semp \
            --syn OUTPUT_FILES/seismograms_$s.h5 --obs OBS/seismograms_$s.h5 --max_lag 2.0
        cp OUTPUT_FILES/misfit.txt misfit_$type.txt
        stage adjoint_$type mpirun -np $NP $BIN/$SOLVER --adjoint
        cp OUTPUT_FILES/frechet.h5 frechet_$type.h5
    done
    cd $WORK
done

HERE_DIR=$HERE python3 - "$WORK" "$TOL" <<'PY'
import os, sys, subprocess, h5py, numpy as np
work, tol = sys.argv[1], float(sys.argv[2])
ok = True
for type in ('l2', 'cc'):
    mac = open(f'{work}/ac/misfit_{type}.txt').read().split('# total')[1].split()[0]
    mwv = open(f'{work}/wv/misfit_{type}.txt').read().split('# total')[1].split()[0]
    print(f'{type}: misfit xfwd_ac {float(mac):.6e}  xwestervelt {float(mwv):.6e}  '
          f'rel. diff {abs(float(mac) / float(mwv) - 1):.2e}')
    fa, fw = h5py.File(f'{work}/ac/frechet_{type}.h5', 'r'), h5py.File(f'{work}/wv/frechet_{type}.h5', 'r')
    for p in ('rho', 'kappa'):
        ka, kw = fa['fluid/' + p][:].astype(float), fw['fluid/' + p][:].astype(float)
        rel = np.linalg.norm(ka - kw) / np.linalg.norm(ka)
        pred = []
        for s in ('ac', 'wv'):
            out = subprocess.run(['python3', os.path.join(os.environ['HERE_DIR'], 'fd_tools.py'),
                                  'predict', '--kernel', f'{work}/{s}/frechet_{type}.h5', '--mesh',
                                  f'{work}/{s}/OUTPUT_FILES/mesh.h5', '--group', 'fluid', '--param', p,
                                  '--center', '8', '0', '-50', '--radius', '12'],
                                 capture_output=True, text=True).stdout.strip()
            pred.append(float(out))
        prel = abs(pred[1] / pred[0] - 1)
        good = rel <= tol and prel <= tol
        ok &= good
        print(f'  [{"PASS" if good else "FAIL"}] {type} {p}: |K_wv - K_ac|/|K_ac| = {rel:.2e}, '
              f'bump prediction ac {pred[0]:+.6e} wv {pred[1]:+.6e} rel. {prel:.2e} (tol {tol})')
print('westervelt_vs_acoustic: ALL OK' if ok else 'westervelt_vs_acoustic: FAILED')
sys.exit(0 if ok else 1)
PY
