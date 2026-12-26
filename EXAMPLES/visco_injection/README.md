# visco_injection: AxiSEM wavefield injected into a viscoelastic regional chunk

A teleseismic P wave (event P21, the 1993-05-24 Jujuy, Argentina, M6.2 earthquake at
232 km depth) is computed globally by AxiSEM in a smoothed ak135 with attenuation,
and injected into a westervelt `cube2sph` chunk of the US Pacific Northwest through a
`discontinuity` surface. Inside the chunk the two codes solve the same viscoelastic
problem, so their seismograms at 30 stations must agree.

Both codes use one model and one attenuation model:

- **Model:** `axisemlib smooth --model ak135 --smooth-att` smooths vp, vs, rho and 1/Q
  together. AxiSEM reads `ak135.smooth.bm`; westervelt gets the same profile as a box
  tomography file, a function of depth only (the box is bent onto the sphere
  afterwards).
- **Attenuation:** `axisemlib fit-attenuation` fits 5 SLS over 0.001-1 Hz at
  `F_REFERENCE` 1 Hz and writes `external_sls_coefs.dat` (frequencies in Hz and
  Q-independent coefficients). AxiSEM reads it with `USING_EXTERNAL_SLS_COEFS true`;
  westervelt uses `w_sls = 2 pi f_p` and `tau_sls` = the same coefficients
  (`user_att: true`). AxiSEM's log prints the model it uses (`y_sls`, `w_sls`), which
  is the westervelt one digit for digit.

## Region and mesh

| | |
|---|---|
| region | lat 40-50 N, lon 130-110 W, 400 km deep (the chunk covers the whole box) |
| chunk | centre (45.2 N, 120 W), 1720 x 1170 km, sphere of radius 6371 km |
| elements | 164 x 112 x 39 = 716,352 (quadratic geometry, NGLL 5), 10.49 km |
| resolved period | 3.79 s (`xgen_database`: 0.264 Hz) |
| PML | 4 elements on the sides and the bottom |
| discontinuity | the box on the inner side of the PML: `x [4,4], y [4,4], z [4,0]` |
| AxiSEM mesh | `DOMINANT_PERIOD` 3 s (finer than the target), 4 x 8 slices |
| time | `t0_injection` 620 s (raw AxiSEM time), AxiSEM dump 570-985 s; westervelt dt 0.05 s, 7200 steps, step `it` is AxiSEM time 620 + it * dt |

Units: the inputs are SI (m, kg/m^3, m/s), so that `mesh.h5` holds metres, as
AxiSEMLib expects. Internally westervelt uses km, 1000 kg/m^3 and GPa
(`scaling_length 1000`, `density 1000`, `modulus 1e9`; the time unit stays 1 s, as
attenuation requires), so `step5_scale_bc_fields.py` converts the coupling output.
`force 1e6` makes the solver's displacement unit (force * L^2 / modulus) 1000 m as
well, so the injected field (in km) comes out of the seismograms in metres. There is
no point source for the force unit to affect.

## Running it

Every compute step is a Slurm job; the environment is `module add fwi/work`.

```bash
# 1. westervelt build (curvilinear), AxiSEM checkout, model and attenuation
cmake -S ../.. -B ../../build_curv -DWSEM_USE_CURVSYS=ON -DWSEM_BUILD_TESTING=OFF \
      -DEXECUTABLE_OUTPUT_PATH=$PWD/../../build_curv/bin   # with CC=mpicc CXX=mpicxx
make -C ../../build_curv -j 32
git clone --branch AxiSEMLib https://github.com/nqdu/axisem.git axisem
(cd axisem && ./copytemplates.sh release)     # then set NETCDF_PATH in make_axisem.macros
mkdir -p model && axisemlib smooth --model ak135 --smooth-att --output-dir model
axisemlib fit-attenuation --fmin 0.001 --fmax 1.0 --fref 1.0 --N 5 --seed 1 \
      --out model/sls_fit.png --sls-out model/external_sls_coefs.dat
# axisem/MESHER/inparam_mesh: external ak135.smooth.bm, DOMINANT_PERIOD 3, 4 x 8 slices
sbatch slurm_axisem_mesher.sh                 # -> SOLVER/MESHES/ak135_smooth_3s

# 2. westervelt inputs and mesh (2 nodes; the rank count fixes the BC files)
python3 step2_prepare_westervelt.py           # DATA/ from model/ and stations/
sbatch slurm_westervelt_mesh.sh               # xmesh3D, xgen_database, xcube2sph, xtrans_src_rec

# 3. the discontinuity surface for AxiSEM
python3 step3_merge_faces.py                  # -> axisem/SOLVER/boundary_faces.dat

# 4. AxiSEM with attenuation and boundary-face output
#    inparam_basic: MESHNAME ak135_smooth_3s, ATTENUATION true
#    inparam_advanced: USING_EXTERNAL_SLS_COEFS true, SAVE_BDRY_FACES true
cp model/external_sls_coefs.dat axisem/SOLVER/
cp stations/CMTSOLUTION stations/STATIONS axisem/SOLVER/CMT_DIR/
cd axisem/SOLVER && axisemlib prepare --region-box -130 -110 40 50 400 \
      --t0-injection 620 --pre-buffer-seconds 50 --post-buffer-seconds 365 --cmtsolution CMT_DIR/CMTSOLUTION --stations CMT_DIR/STATIONS && cd -
sbatch slurm_axisem_solver.sh                 # -> axisem/SOLVER/ak135.P21

# 5-6. transpose, interpolate onto the discontinuity (physics mode), BC_FIELD/
sbatch slurm_coupling.sh

# 7. westervelt and the comparison
sbatch slurm_westervelt_solve.sh
axisemlib seismogram axisem/SOLVER/ak135.P21 --output-dir seismograms/axisem
python3 step7_compare.py --time-offset -4.500803   # figures/, seismograms/misfit.txt
```

`stations/` holds the event and stations (geographic latitudes), copied from
`~/scratch/axisem/SOLVER/CMT_DIR/{CMTSOLUTION,STATIONS}_P21*`. `axisem/` and all run
output are not in git (`.gitignore`).

Latitudes: the two codes take different conventions, so the station and event
coordinates are only ever given as geographic, and each side converts with WGS-84
(f = 1/298.257223563) on a spherical Earth:

- AxiSEM reads geocentric latitudes (`inparam_source`, the run's `STATIONS`).
  `axisemlib prepare` converts the geographic `CMTSOLUTION` and `STATIONS`, e.g.
  the event -23.45 -> `SOURCE_LAT -23.3098`, A02 44.4201 -> 44.227729.
- westervelt's `xtrans_src_rec` reads geographic `lon lat depth` from
  `DATA/receivers.in` and rewrites it as Earth-centred x y z in metres
  (`surface_flattening` in `DATA/config.yaml`). `slurm_westervelt_mesh.sh` copies
  `receivers.in.geo` over it first, so the run stays repeatable; A02 comes out at
  geocentric 44.22773, r = 6371 km, as in AxiSEM. Do not give it the geocentric
  AxiSEM `STATIONS`: that would convert twice and move the stations ~21 km south.

## Notes

- Keep `SMALL_Q_CORRECTION true` in AxiSEM's `inparam_advanced` (the default).
  westervelt always applies its small-Q correction of the SLS coefficients
  (`get_sls_model`, no switch); with both on, the corrected coefficients agree to
  2e-4 at Q = 143 and the effective Q to 0.01. With AxiSEM's off they differ by 4 %
  (effective Q 147 vs 143 at 0.2 Hz). AxiSEM also takes one Q per element (from one
  GLL point), westervelt one per GLL point; this only matters in the 190-225 km Q
  transition.
- `step3_merge_faces.py` is `axisemlib merge cube2sph ... --h5` with the depth
  tolerance raised from 1 mm to 1 m: `mesh.h5` stores single-precision coordinates,
  about 0.5 m at the Earth's radius, so free-surface points can read slightly above
  it. axisemlib clamps the depth to the surface right after the check.
- westervelt runs the elastic law inside the PML, with the moduli at 1 Hz;
  `xgen_database` warns that Q is not tapered before it (Q = 143-600 there, a
  reflection of order 1/(4Q) plus the dispersion step). With injection only the
  scattered field reaches the PML, here under 1 % of the wavefield, so the
  reflection is a few 1e-5 of the signal.
- `t0_injection` is westervelt's t = 0, so no wave may have reached the
  discontinuity surface by then. The earliest P on the box surface (ak135 TauP,
  bottom of the south-east corner, 400 km deep, 74.8 deg) is 630.4 s after the
  origin, 634.9 s on AxiSEM's raw clock; the boundary field first moves at about
  636 s. 620 s leaves 15 s. AxiSEM dumps from `t0_injection - 50` (the interpolation
  in time needs samples before t0) to `t0_injection + 365`; westervelt runs 360 s.
  The `injection_time` of the original P21 setup (679.045) was for a smaller box:
  here the field is at half its peak by then.
- `--time-offset -4.500803`: the boundary fields are on AxiSEM's raw solver clock,
  the AxiSEM seismograms on the clock shifted by the source time function
  (`axisemlib seismogram` subtracts 4.500803 s).

## Results

Runs on Trillium (192 cores a node):

| step | nodes | wall time |
| --- | --- | --- |
| AxiSEM mesher | 1 | 1.5 min |
| AxiSEM solver, 4 runs, boundary faces saved (dump 570-985 s) | 1 | 3 h 08 min |
| transpose + coupling (physics) + scaling | 1 | 1 h 38 min |
| westervelt, 384 ranks, 7200 steps | 2 | 7.5 min solve (0.063 s/step), 8.1 min job |

The attenuation is the same in both codes: AxiSEM prints
`y_sls 1.692099 1.134118 0.9866321 0.9238948 1.461273` and
`w_sls 9.196407E-03 7.193010E-02 3.762212E-01 1.660598 8.660968`, which are the
`tau_sls` and `w_sls` (2 pi f_p) of `DATA/config.yaml`, both from
`model/external_sls_coefs.dat`.

The boundary file holds 34,424 faces (860,600 points); BC_FIELD is 7200 records,
208 GB over 307 ranks. At t0_injection (westervelt step 0) the injected
displacement is 7e-27 km, i.e. zero; it first exceeds 1e-12 km at 636.75 s raw.

Seismograms at the 30 stations, 0.01-0.2 Hz (4th-order Butterworth, zero phase), over
the westervelt window (615.5-975.5 s after the origin), from `seismograms/misfit.txt`
(misfit = |w - a| / |a|). The shortest periods the meshes resolve are 3.79 s
(westervelt, 0.264 Hz) and 3.0 s (AxiSEM); the filter passes 8 % and 1 % of the
power there. The station figures also show (westervelt - AxiSEM) x 20.

| component | misfit (min - max) | cc (min) | max-amplitude ratio | lag |
| --- | --- | --- | --- | --- |
| Z | 0.46 - 0.52 % | 0.99999 | 1.0026 - 1.0028 | 0 |
| N | 0.74 - 1.12 % | 0.99994 | 1.0021 - 1.0036 | 0 |
| E | 0.73 - 1.07 % | 0.99994 | 1.0021 - 1.0036 | 0 |

With the high corner at 8 s (`--fmax 0.125 --diff-scale 100`) the misfit is
0.15 % (Z) and 0.18-0.25 % (N, E), the amplitude ratio 1.0004-1.0011.

![XZ.A03, AxiSEM vs westervelt, 0.01-0.2 Hz](figures/compare_A03.png)

westervelt is slightly larger than AxiSEM, by an amount that grows with frequency
(least-squares amplitude ratio - 1, mean over the stations, westervelt with its
per-point Q):

| band (Hz) | Z | N, E |
| --- | --- | --- |
| 0.01-0.03 | +1e-5 | +4e-4 |
| 0.03-0.07 | +2.0e-4 | +4e-4 |
| 0.07-0.12 | +7.7e-4 | +5e-4 |
| 0.12-0.20 | +1.5e-3 | +3.3e-3 |
| 0.20-0.25 | +2.0e-3 | +1.2e-2 |

It is not attenuation: the SLS coefficients of the two codes agree to 2e-4 and the
effective Q to 0.01. Giving westervelt AxiSEM's one-Q-per-element (one test run)
removes about a tenth of it. The model on the discontinuity agrees to 1e-4, and the
elastic PML (the Q not tapered before it) reflects only the scattered field, a few
1e-5. The steep rise towards the mesh limit (0.264 Hz) points to the different
spatial discretisation of the two codes; at about 1 % for periods down to 5 s it is
accepted here.
