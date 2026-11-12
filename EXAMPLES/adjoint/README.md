# Sensitivity kernels

Kernels of a waveform (`l2`) and a cross-correlation traveltime (`cc`) misfit for
three small models, drawn on a vertical slice through the source:

| directory   | solver    | model                                   | kernels                   |
|-------------|-----------|-----------------------------------------|---------------------------|
| `elastic/`  | `xfwd_el` | elastic half space                      | rho, kappa, mu            |
| `acoustic/` | `xfwd_ac` | water box                               | rho, kappa                |
| `asi/`      | `xasi`    | 10 deep water layer over a solid        | rho, kappa (both), mu     |

They are the models of `tests/adjoint_fd/{elastic,acoustic,asi}`, where the
kernels are checked against finite differences (`docs/adjoint.md`). The "observed"
data are the synthetics delayed by `NSHIFT` time steps (default 15),
d(t) = s(t - TSHIFT) with TSHIFT = NSHIFT dt (`shift_seismograms.py --nshift`), so the
kernels are those of a model that is too fast everywhere, and the cc misfit measures
dT = TSHIFT on every trace (step 1 prints it): 0.225 s in `elastic/` (dt 0.015 s),
1.05 s in `acoustic/` (dt 0.07 s), 0.45 s in `asi/` (dt 0.03 s).

In each directory, with the binaries built (`bin` links to the repository's):

```bash
bash step1_run_adjoint.sh   # mesh, database, synthetic run, shifted copy in OBS/,
                            # misfits, one adjoint run per misfit -> KL/frechet_{l2,cc}.h5
bash step2_get_slice.sh     # xcreate_slice / xinterp_slice, as in EXAMPLES/half_space
bash step3_plot.sh          # kernels_l2.png, kernels_cc.png
```

`NP` sets the number of MPI ranks of step 1 (default 4), `NSHIFT` the delay of the
data in time steps, `AZIMUTH` the orientation of the slice in step 2 (degrees from +x towards +y,
default 0, the x-z plane through the source), and `BIN` the directory of the binaries
in steps 1 and 2 (default `./bin`). Each stage's output is in `LOG/`.

The shared `kernel_slice.py` makes the profile and the figures. Every panel's colour
scale is symmetric with 0 white, ending at the `CLIP`th percentile of |K| on the
slice (default 99; `CLIP=100 bash step3_plot.sh` for max|K|), since the source and
receiver singularities would otherwise leave everything else white. Each material's kernel
is first smoothed with a Gaussian of standard deviation `SMOOTH` (model length units,
default 1% of the slice width; `SMOOTH=0` for none), over that material's points only,
so nothing is smeared across the water bottom. The kernels are
zero in the absorbing layers, which stay white. The star is the
source, the triangles the receivers within 2% of the slice width of the plane, and
the dashed line in `asi/` the water bottom. The solid and the fluid kernel of the same
parameter share a panel.
