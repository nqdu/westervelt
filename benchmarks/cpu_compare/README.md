# Old against new CPU solver, and the partition weights

Compares commit `a74cd1f` ("old") with the branch that adds the kernel optimizations of
`devel`, the PML direction mask of the CPU elastic kernel and the `partition` section of
`mesh.yaml` ("new"). Measured 2026-12-29 on Trillium CPU nodes (2 x 96-core EPYC 9655), GCC,
single precision, Newmark. Tuned weights: [partition_weights](../partition_weights/README.md).

## Result

Time per step in ms (300 steps, median of 3 runs, PML 5 elements thick on the sides and the
bottom). "Old" and "new" use solid 16 and a PML factor of 3 (5.5 curvilinear), the defaults at that
time. "Tuned" is the new solver with `tuned_weights.txt`, which are the defaults of `xmesh3D` now.

| Case | 1 node: old | new | new, tuned | speedup | 2 nodes: old | new | new, tuned | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Elastic, no PML | 54.1 | 53.2 | | 1.02x | | | | |
| Acoustic, no PML | 25.3 | 25.3 | | 1.00x | | | | |
| ASI, no PML | 48.7 | 47.9 | 46.8 | 1.04x | | | | |
| Elastic, Cartesian PML | 75.7 | 63.0 | 58.4 | 1.30x | 70.4 | 60.8 | 57.3 | 1.23x |
| Acoustic, Cartesian PML | 37.3 | 30.7 | 28.5 | 1.31x | 34.8 | 29.5 | 27.6 | 1.26x |
| ASI, Cartesian PML | 69.2 | 59.7 | 51.7 | 1.34x | 64.9 | 55.2 | 51.3 | 1.27x |
| Elastic, curvilinear PML | 94.1 | 71.2 | 64.0 | 1.47x | 91.4 | 69.5 | 61.7 | 1.48x |
| Acoustic, curvilinear PML | 57.2 | 37.9 | 33.0 | 1.73x | 51.4 | 35.3 | 31.2 | 1.65x |
| ASI, curvilinear PML | 105.6 | 74.0 | 59.6 | 1.77x | 90.3 | 74.8 | 59.8 | 1.51x |

- One node: NE=151 (1.94M elements), 192 ranks. Two nodes: NE=190, 384 ranks.
- Old and new use the same mesh and partition, so their difference is the solver alone. It
  covers every kernel change since `a74cd1f`, not only the direction mask.
- On that partition the seismograms of old and new are bit-identical in all nine cases
  (NE=32, 64 ranks, 1500 steps).
- A different partition changes the rounding of the sums. Between the old and the tuned
  partition the maximum of the field changes by less than 0.02%.
- The slowest rank has 1.1 to 1.7 times the mean compute time. PML kernels got faster than
  the old weights assume, so the new solver is less balanced than the old one until the
  weights are tuned.
- Runs of one case agree within 1% in most cases. The worst spread is 5.4%.

## Files

| File | What it does |
|---|---|
| `slurm_compare.sh` | Old, new and optionally tuned, one case per array task, with the seismogram check |
| `slurm_scan.sh` | One weight of the `partition` section over several values |
| `slurm_gpu_scan.sh` | GPU device tests and a short scan on 4 GPUs |
| `tuned_weights.txt` | The `partition` section of each case for the "tuned" column |
| `summary.py` | Table of the runs in `cases/` (`--cases DIR` for the scans, then name prefixes) |
| `compare_seismograms.py` | Compares the seismograms of two runs |
| `lib.sh` | Shared functions; the case itself comes from `../scaling_asi/lib.sh` |

## Running it

Make a Cartesian and a curvilinear build of each version in `<name>_cart` and `<name>_curv`
(executables in `bin/`), then submit from this folder:

```sh
mkdir -p logs                                     # Slurm does not make it
sbatch slurm_compare.sh /path/old /path/new                              # old and new
sbatch slurm_compare.sh /path/old /path/new tuned_weights.txt            # with tuned
sbatch --nodes=2 slurm_compare.sh /path/old /path/new tuned_weights.txt 190 384
sbatch slurm_scan.sh /path/new "el cart 5 pml" 'partition: {pml_factor: @}' "1 1.5 2"
python3 summary.py
```

Settings are arguments, because `sbatch` on Trillium does not pass on environment variables.
For the split into compute and MPI time, build `../scaling_asi/rorqual/tools/mpi_timer.c` as
`libmpi_timer.so` in this folder. The scripts use the maintainer's accounts and modules.
