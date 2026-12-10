# Pure-acoustic scaling on Rorqual

The ASI scaling study of `../../scaling_asi/rorqual` with one material: every
element is the water of `EXAMPLES/coupling_ac_el` and the solver is `xfwd_ac`.
Box, element counts, rank counts, `dt` rule (same CFL) and the receivers are
those of the ASI study, so the time per element-step compares directly with
ASI and with `../../scaling_el`. The source is at the same point (30 km depth)
but is a pressure source of unit amplitude (`set_physics_inputs` in lib.sh), since a
force has no meaning in the fluid. dt is larger than in ASI/elastic (vp 1.5
instead of 4.85 km/s), so 500 steps cover more physical time. With one
physics there is no fluid-solid coupling and no mixed element cost for METIS
(fluid 10, solid 40, x1.2 on the interface) to get wrong.

The harness is `../../scaling_asi/lib.sh` with `PHYSICS=ac` (`rorqual/env.sh`).
The December campaign (METIS weights of ba71669) ran all three studies together
from `../../scaling_asi` (`rorqual/campaign_cpu.sh`, `rorqual/campaign_gpu.sh`);
its results are here:

- `rorqual-cpu/`, `rorqual-cpu-ftz/`, `rorqual-cpu-intel/`,
  `rorqual-cpu-intel-precise/`: CPU, GCC as built, GCC with FTZ/DAZ preloaded,
  Intel icpx -O3 (FTZ on), icpx -fp-model=precise
- `rorqual-gpu/`: GPU, staged and CUDA-aware

each with `results.csv` and `figures/`. Results, findings and how to run are in
`../../scaling_asi/rorqual/README.md`. The scripts in `rorqual/` here ran the
earlier as-built and FTZ rounds (`cases_r2/`, `profile_r2/`, not kept).
