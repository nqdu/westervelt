# METIS partition weights: measurement, scan and validation

The vertex weights in `src/generate_mesh/metis_interface.cpp` decide how many
elements each rank gets. This study determines them for the CPU solvers on
Trillium (2 x 96-core EPYC 9655 per node), 2026-12-09. The study used
temporary builds (below); the weights in the table's "applied" column are now in
`metis_interface.cpp` (solid 16 chosen within the 12-16 optimum).

> **Superseded for new meshes.** The weights are now set in the `partition` section of
> `mesh.yaml`. The "applied" values below are still its defaults, but the PML kernels have
> become cheaper since. Use the values of
> [docs/partition_weights.md](../../docs/partition_weights.md), measured in
> [cpu_compare](../cpu_compare/README.md).

## Result

Fixed as requested: acoustic 10, gravity 5, default 10, porous 30. Determined:

| weight | old code | **applied** | basis |
|---|---|---|---|
| elastic (solid) | 40 | **16** | scan optimum 12-16; measured cost ratio 1.6-2.2 |
| PML factor, Cartesian build | x5.5 | **x3.0** | scan: elastic 2.5, acoustic 3.0, ASI 2.5-3.0 |
| PML factor, curvilinear build (`WSEM_USE_CURVSYS`) | x5.5 | **x5.5** | scan: elastic 4, acoustic 8, ASI 6.5; 5.5 minimises the worst case |
| discon factor | x1.2 on every pair | **x1.2 on fluid-solid pairs only** | coupling = 2% of an ASI step = x1.18 |

All factors multiply: `weight = base x PML factor (PML elements) x discon factor
(fluid-solid pairs)`. Same-physics pairs (solid_solid, fluid_fluid) carry no
extra cost in a forward step (they are only used by the adjoint boundary
kernels), so they keep factor 1. **Every** discon pair must stay on one rank,
because `get_coupling_surfaces` aborts otherwise, so the 5000 edge weight stays
for all pairs. The PML factor depends on the build, which is a compile-time
choice, so `#ifdef WSEM_USE_CURVSYS` can select it.

## Validation: old vs recommended weights (solid 14)

Full runs, 500 steps, PML 5 elements thick (sides and bottom) where present.
`validate_summary.txt` has every case. Time per step and speedup:

| configuration | 192 ranks (1 node) | 384 ranks | 768 ranks |
|---|---|---|---|
| ASI, no PML, strong 100k | 2.41 -> 1.53 ms (1.58x) | 1.34 -> 0.68 (1.98x) | |
| ASI, no PML, strong 803k | 25.6 -> 18.4 (1.40x) | 13.2 -> 7.4 (1.78x) | 5.69 -> 3.35 (1.70x) |
| ASI, no PML, weak | 64.7 -> 47.7 (1.36x) | 64.0 -> 46.4 (1.38x) | 66.8 -> 47.6 (1.40x) |
| ASI + PML, strong 100k | 7.15 -> 3.46 (2.06x) | 3.23 -> 1.37 (2.35x) | |
| ASI + PML, strong 803k | 45.2 -> 29.8 (1.52x) | 25.6 -> 14.0 (1.83x) | 13.5 -> 5.87 (2.29x) |
| ASI + PML, weak | 105 -> 70.5 (1.50x) | 105 -> 63.2 (1.67x) | 101 -> 59.5 (1.70x) |
| ASI + curvilinear PML, strong 100k | 13.9 -> 7.66 (1.81x) | 7.24 -> 3.08 (2.35x) | |
| ASI + curvilinear PML, strong 803k | 67.2 -> 47.6 (1.41x) | 36.5 -> 20.4 (1.79x) | 18.6 -> 10.3 (1.80x) |
| ASI + curvilinear PML, weak | 143 -> 102 (1.40x) | 134 -> 86.1 (1.55x) | mesher out of memory* |
| elastic + PML, strong 100k | 4.87 -> 3.76 (1.30x) | 2.25 -> 1.55 (1.45x) | |
| elastic + PML, strong 803k | 37.1 -> 32.1 (1.16x) | 18.3 -> 15.2 (1.20x) | 8.55 -> 6.44 (1.33x) |
| elastic + PML, weak | 84.4 -> 75.1 (1.12x) | 78.6 -> 70.2 (1.12x) | 72.8 -> 66.9 (1.09x) |
| acoustic + PML, strong 100k | 2.70 -> 1.84 (1.47x) | 1.11 -> 0.76 (1.46x) | |
| acoustic + PML, strong 803k | 19.6 -> 16.9 (1.16x) | 9.10 -> 7.84 (1.16x) | 4.16 -> 3.33 (1.25x) |
| acoustic + PML, weak | 41.1 -> 37.6 (1.09x) | 37.1 -> 34.5 (1.08x) | 34.5 -> 33.0 (1.05x) |

- The recommended weights are faster in every case: 1.05x to 2.35x, most for
  ASI and at high rank counts, where imbalance matters most.
- Results do not change. The max displacement agrees between the two weight sets
  and across rank counts (for example 968.9998-969.0001 Cartesian and 970.865
  curvilinear on 803k elements).
- Strong efficiencies against 1 or 16 ranks understate the gain for PML meshes,
  because the 16-rank baseline itself gets faster (1.17-1.27x). Weak efficiency
  with PML exceeds 100% because a 5-element PML is a smaller share of larger
  meshes.
- \* The curvilinear mesher (27-node elements) ran out of node memory (Slurm
  OUT_OF_MEMORY, 783 GB on one node) on the 7.65M-element mesh at 768 ranks,
  with both weight sets. The Cartesian mesher handles it. This is a mesher
  memory limit, not a weight problem.

Rerun of the full scaling studies with the applied weights (solid 16):
`../scaling_asi/trillium_cpu/README.md`, `../scaling_el/trillium_cpu`,
`../scaling_ac/trillium_cpu`.

## How the weights were found

1. **Element costs** (`slurm_measure*.sh`, `lib.sh`, `fit_weights*.py`): ~10k-element
   meshes, one rank each, run alone and as 192 independent copies (a full node,
   no communication). A linear cost model (elastic, acoustic, elastic-PML,
   acoustic-PML, per-pair coupling) fits to 0.3-3% and predicts ASI with PML to
   1-2%. Under full load, us per element-step: elastic 4.84, acoustic 2.25,
   elastic PML 16.7 (Cartesian) / 25.9 (curvilinear), acoustic PML 8.9 / 17.7.
   The coupling, from perf, is 2% of an ASI step (discon factor 1.18).
   `fit_weights2.txt`.
2. **These costs depend on the neighbours.** 96 elastic copies next to 96
   acoustic copies: elastic 19% faster, acoustic 10% slower than alone, because
   they share memory bandwidth. So isolated measurements bracket the weights
   (elastic 16-22, Cartesian PML 2.5-4) but do not fix them.
3. **Scan in real partitioned runs** (`slurm_scan_*.sh`, `scan_lib.sh`,
   `scan_summary.txt`): 192 ranks on the ~1.94M-element mesh, one weight varied
   at a time. Run-to-run noise is 0.5%; a different partition adds about 2%.
4. **Validation** (`validate/`, `validate_lib.sh`, `validate_summary.txt`):
   above.

## Builds used (not in the repository; delete when done)

- `build_scan/`, `build_scan_curv/`: `xmesh3D` with the weights read from
  `WSEM_W_*` environment variables (see `scan_lib.sh`); unset, they reproduce
  the repository's partition exactly (checked). `binall/` links these meshers with
  the solvers of `bin/` and `build_curv/bin`.
- `build_curv/`: `WSEM_USE_CURVSYS=ON`.
- `build_w20/`: an earlier test, solid weight 20.

## Curvilinear runs need xcube2sph

The first curvilinear runs skipped `xcube2sph` and `xtrans_src_rec`, and their
PML fields diverged. They are kept in `cases_bad/`, `scan_bad_curv_no_cube2sph/`
and `validate_bad_asi_pml5_curv_no_cube2sph/` and are not used. The harnesses
now run the documented workflow when `CURV=1` (`curv_stage` in
`../scaling_asi/lib.sh` and `../scaling_single_lib.sh`). `curvbug/` holds the
debug run that found the mistake.
