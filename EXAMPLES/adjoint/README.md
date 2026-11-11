# Sensitivity kernels

Kernels of a waveform (`l2`) and a cross-correlation traveltime (`cc`) misfit for
three small models, drawn on a vertical slice through the source:

| directory   | solver    | model                                   | kernels                   |
|-------------|-----------|-----------------------------------------|---------------------------|
| `elastic/`  | `xfwd_el` | elastic half space                      | rho, kappa, mu            |
| `acoustic/` | `xfwd_ac` | water box                               | rho, kappa                |
| `asi/`      | `xasi`    | 10 deep water layer over a solid        | rho, kappa (both), mu     |

They are the models of `tests/adjoint_fd/{elastic,acoustic,asi}`, where the same
kernels are checked against finite differences (`docs/adjoint.md`). The "observed"
data come from the model with a smooth bump in ln(mu) (ln(kappa) for the water box)
added, the synthetics from the starting model.

In each directory, with the binaries built (`bin` links to the repository's):

```bash
bash step1_run_adjoint.sh   # mesh, database, observed and synthetic runs, misfits,
                            # one adjoint run per misfit -> KL/frechet_{l2,cc}.h5
bash step2_get_slice.sh     # xcreate_slice / xinterp_slice, as in EXAMPLES/half_space
bash step3_plot.sh          # kernels_l2.png, kernels_cc.png
```

`NP` sets the number of MPI ranks of step 1 (default 4) and `AZIMUTH` the
orientation of the slice in step 2 (degrees from +x towards +y, default 0, the x-z
plane through the source). Each stage's output is in `LOG/`.

The shared `kernel_slice.py` makes the profile and the figures. Every panel's colour
scale is symmetric with 0 white, ending at the `CLIP`th percentile of |K| on the
slice (default 99; `CLIP=100 bash step3_plot.sh` for max|K|), since the source and
receiver singularities would otherwise leave everything else white. The kernels are
zero in the absorbing layers, which stay white. The star is the
source, the triangles the receivers within 2% of the slice width of the plane, and
the dashed line in `asi/` the water bottom. The solid and the fluid kernel of the same
parameter share a panel.
