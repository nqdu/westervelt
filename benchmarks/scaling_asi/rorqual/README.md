# ASI, elastic and acoustic scaling on Rorqual

Weak and strong scaling of `xasi` (water over solid), `xfwd_el` (solid only) and
`xfwd_ac` (water only) on Rorqual GPU nodes, with the METIS element weights of
ba71669 (solid 16, fluid 10, PML x3.0, x1.2 on fluid-solid pairs). The case and
harness are those of `../README.md` (`EXAMPLES/coupling_ac_el`, no absorbing
layer, explicit time stepping, `../lib.sh`); the pure runs replace every element
by the solid or the water of that example (`PHYSICS=el|ac`, see
`../../scaling_el/rorqual` and `../../scaling_ac/rorqual`).

Hardware: 2 x 32-core Sapphire Rapids (Xeon Gold 6448Y) and 4 H100 per node, on
InfiniBand. Software: Open MPI 4.1.5, UCX 1.14.1, CUDA 12.6, single precision.
500 steps per run; times leave out the first 5 steps.

## What was run

| study | backends | mesh (elements) | ranks / GPUs |
|---|---|---|---|
| strong | CPU | 147k | 1, 2, 4, 8, 16, 32, 64 |
| strong | CPU | 1.18M | 16, 32, 64 |
| weak | CPU | ~20k per rank, up to 1.31M | 1, 2, 4, 8, 16, 32, 64 |
| strong | GPU, staged and CUDA-aware | 1.18M, 3.98M | 1, 2, 4, 8, 16 |
| weak | GPU, staged and CUDA-aware | ~500k per GPU, up to 7.96M | 1, 2, 4, 8, 16 |

CPU runs use one core per rank on one node (a job on `rrg-liuqy` may hold only
one MIG slice, so CPU runs cannot span nodes). GPU runs use one rank per GPU
with 4 cores each; 8 and 16 GPUs span 2 and 4 nodes. Four CPU builds were run:

| directory (in each `scaling_<p>/`) | build |
|---|---|
| `rorqual-cpu/` | GCC 12.3 `-O3 -march=native`, as built |
| `rorqual-cpu-ftz/` | the same binaries, FTZ/DAZ preloaded into the solver (`tools/ftz.c`), diagnostic |
| `rorqual-cpu-intel/` | Intel icpx 2023.2.1 `-O3 -xHost`, which turns FTZ/DAZ on at start-up |
| `rorqual-cpu-intel-precise/` | icpx with `-fp-model=precise` (FTZ off), 1 and 64 ranks only |
| `rorqual-gpu/` | nvcc `-O3`, sm_90, no fast math (denormals kept); staged and CUDA-aware |

Each directory holds `results.csv` (`../collect.py --dir`) and `figures/`
(`../plot_scaling.py`). Tables: `tables.py` (GPU staged vs aware) and
`compare_compilers.py` (the four CPU builds).

## Results

### GPU

Strong scaling against 1 GPU, staged / CUDA-aware, ms per step (efficiency):

| | GPUs | ASI | elastic | acoustic |
|---|---|---|---|---|
| 1.18M | 1 | 10.36 | 11.69 | 6.30 |
| | 4 | 2.82 (92%) / 2.69 (96%) | 3.15 (93%) / 3.02 (97%) | 1.65 (96%) / 1.58 (100%) |
| | 16 | 0.89 (73%) / 2.03 (32%) | 0.92 (79%) / 2.35 (31%) | 0.51 (78%) / 1.21 (32%) |
| 3.98M | 1 | 34.82 | 39.41 | 21.28 |
| | 4 | 9.04 (96%) / 8.81 (99%) | 10.35 (95%) / 10.07 (98%) | 5.42 (98%) / 5.34 (100%) |
| | 16 | 2.49 (87%) / 3.94 (55%) | 2.77 (89%) / 3.97 (62%) | 1.48 (90%) / 2.67 (50%) |

Weak scaling (~500k elements per GPU), 16 GPUs, staged: 91% (ASI), 92%
(elastic), 95% (acoustic).

- Within a node, 92-100%; CUDA-aware is 1-5% faster than staging.
- Across nodes, use staged MPI. CUDA-aware loses 0.6-1.5 ms per step there,
  which is most of the step on the 1.18M mesh. `slurm_gdr_check.sh` (OSU 7.2)
  shows why: `nvidia_peermem` is not loaded and `ucx_info -d` lists host memory
  only for `mlx5_0` (no GPUDirect RDMA), and GPU-buffer messages below ~128 KB
  cost 135-380 us between nodes (8 KB or less: ~145 us even within a node),
  against 1.5-11 us from host memory.
- Below ~250k elements per GPU the fixed cost per step shows: 1.18M on 16 GPUs
  (74k per GPU) drops to 73-79%.

### CPU

ms per step (efficiency); weak efficiency compares the cost per element per
rank with 1 rank:

| | ranks | GCC | GCC + FTZ | Intel -O3 | Intel precise |
|---|---|---|---|---|---|
| ASI, strong 147k | 1 | 2196 | 379 | 406 | 1973 |
| | 32 | 186 (37%) | 16.1 (74%) | 19.0 (67%) | |
| | 64 | 127 (27%) | 10.1 (59%) | 10.4 (61%) | 108 (29%) |
| ASI, weak | 64 | 1453 (9%) | 106 (48%) | 109 (49%) | 1184 (12%) |
| elastic, strong 147k | 64 | 111 (32%) | 11.0 (62%) | 11.3 (60%) | 90.5 (34%) |
| elastic, weak | 64 | 1600 (8%) | 103 (58%) | 100 (60%) | 1289 (11%) |
| acoustic, strong 147k | 64 | 77.8 (31%) | 5.8 (63%) | 6.2 (67%) | 67.9 (34%) |
| acoustic, weak | 64 | 639 (18%) | 52.5 (59%) | 54.0 (66%) | 644 (22%) |

- The CPU step time is dominated by denormal floats, unevenly across ranks.
  Flushing them (FTZ/DAZ) makes the same GCC binary 5-15x faster and its scaling
  close to ideal up to 16-32 ranks (weak 82-99% at 16 ranks).
- The compiler hardly matters: Intel with FTZ is within ~10% of GCC with FTZ,
  and Intel without FTZ is as slow as GCC.
- With FTZ, the remaining loss is at 64 ranks, the only runs that fill the node
  and so share its memory bandwidth; ASI also loses to its two-phase (fluid,
  then solid) halo exchange.
- FTZ is not enabled in the code, because the solvers include CG/GMRES. It
  changes the maximum pressure or displacement by 1-4e-4 relative for ASI and
  acoustic (elastic: 1e-7).
- On 1.18M elements one H100 (10.4 ms, ASI) is 9x faster than the whole node
  with FTZ (96 ms) and 120x faster than the node as built (1259 ms). The GPU
  build keeps denormals at full speed, so it needs no FTZ.

## Reliability

- Maximum displacement and pressure agree between CPU, staged and CUDA-aware
  GPU (gate `slurm_smoke_rq.sh`: ASI 115.82647 / 115.82646 / 115.82646) and
  across rank counts.
- Repeats: within 0.4% for GPU and as-built CPU; 0.1-6% for the faster CPU runs
  with FTZ at 64 ranks.
- CPU runs on 4-32 ranks share a node. With an uneven split of cores between the
  sockets, Open MPI's default by-socket mapping refused to bind ("binding more
  processes than cpus"); the FTZ runs asked Slurm for an even split
  (`--ntasks-per-socket=NP/2`). The Intel 32-rank runs got 26 + 6 cores and used
  `CPU_MAP="--map-by core --bind-to core"`, so they may be slightly pessimistic.
- 8 and 16 GPUs were run once. Only explicit time stepping is covered: not the
  global solves of GASI or TASI, nor PML load imbalance.

## How to run

From `benchmarks/scaling_asi`, account `rrg-liuqy`:

    # build on a GPU node (-march=native must match the runs)
    sbatch --export=ALL,BUILD_SCAL=$PWD/../../build_rq,TARGETS="xmesh3D xgen_database xasi xfwd_el xfwd_ac" rorqual/slurm_build.sh
    sbatch --export=ALL,RQ_COMPILER=intel,TREES="cpu cpu_precise",BUILD_SCAL=$PWD/../../build_rq_intel,TARGETS="..." rorqual/slurm_build.sh
    sbatch rorqual/slurm_smoke_rq.sh     # CPU / staged / aware agree, all physics

    # one job per rank count (headers of the scripts give the sizes used)
    sbatch -N1 -n NP --mem=.. -t .. --export=ALL,NP=NP rorqual/campaign_cpu.sh
    sbatch -N1 -n NP --ntasks-per-socket=NP/2 ... --export=ALL,NP=NP,FTZ=1,OUT_NAME=rorqual-cpu-ftz rorqual/campaign_cpu.sh
    sbatch -N nodes --ntasks-per-node=g --gpus-per-node=h100:g ... --export=ALL,NP=NP rorqual/campaign_gpu.sh

    for p in asi el ac; do for o in rorqual-cpu rorqual-cpu-ftz rorqual-cpu-intel rorqual-gpu; do
        python3 collect.py --dir ../scaling_$p/$o; done; done
    python3 rorqual/tables.py asi el ac
    python3 rorqual/compare_compilers.py

The older scripts in this directory (`slurm_cpu.sh`, `slurm_gpu_*.sh`,
`slurm_profile_cpu.sh`, `slurm_trace_*.sh`, `slurm_nsys_gpu.sh`) ran the
November round and the profiling that found the denormals (`analyze_profile.py`,
`analyze_trace.py`, MPI timer `tools/mpi_timer.c`). The figures in this
directory (`*.png`) are from the November round, with the old METIS weights.
