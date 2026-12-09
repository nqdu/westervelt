# ASI scaling on Trillium CPU nodes, old partition weights (solid 40)

**Superseded by `../trillium_cpu`**, which repeats this study with the
partition weights now in the repository (solid 16 instead of 40, see
`../../partition_weights/README.md`). Kept for the comparison; `bin/` here was
built from `a2cc418`, before the weight change. `profile/` found the cause
(load imbalance from the weights).

Weak and strong scaling of `xasi` on the Trillium CPU partition, 1 to 4 nodes.
The case and harness are those of `../README.md` (`EXAMPLES/coupling_ac_el`, no
absorbing layer, explicit time stepping, `../lib.sh`); the weak meshes up to 96
ranks are the same as there. That study ran on the CPUs of Trillium's GPU
nodes, this one on the CPU nodes, so the numbers do not compare directly.

Hardware: 2 x 96-core AMD EPYC 9655 (Zen 5) per node, 192 cores, InfiniBand.
Software: GCC 12.3 (`-march=native`), Open MPI 4.1.5, HDF5 1.14.2 (`fwi/work`
module), single precision, linear elements, built from the working tree of
2026-12-08 (`a2cc418`). One core per rank, `--bind-to core`; 500 steps per run,
times leave out the first 5 (`../collect.py`).

- `figures/strong_scaling.png` -- speedup and parallel efficiency, fixed mesh
- `figures/weak_scaling.png` -- weak efficiency and cost per element-step
- `results.csv` -- the numbers behind them, and the `spread_*` cases

## What was run

| study | mesh (elements) | ranks | job |
|---|---|---|---|
| strong | 100k (NE=56) | 1, 2, 4, ..., 128, 192 (1 node); 384 (2 nodes) | `slurm_1node.sh`, `slurm_multinode.sh` |
| strong | 803k (NE=112) | 16, ..., 192 (1 node); 384, 768 (2, 4 nodes) | same |
| weak | ~10k per rank, up to 7.65M | 1, ..., 192 (1 node); 384, 768 (2, 4 nodes) | same |
| spread | 100k, 979k, 1.94M | 96 or 192 ranks over 1, 2 or 4 nodes | same |

Placement: with `--bind-to core` Open MPI fills cores in order, so a run
smaller than a node is packed onto the first socket (96 ranks fill socket 0).
The multi-node strong and weak runs use full nodes. The `spread_*` cases use
`--map-by ppr:K:socket` to place the same ranks on both sockets and on more
nodes; the name gives sockets per node and nodes (`s2n4` = both sockets of 4
nodes).

```bash
cd benchmarks/scaling_asi/trillium_cpu_w40
sbatch slurm_1node.sh        # ~20 min, 1 node
sbatch slurm_multinode.sh    # ~12 min, 4 nodes
cd .. && python3 collect.py --dir trillium_cpu_w40 strong weak rep spread \
      && python3 plot_scaling.py --dir trillium_cpu_w40 --weak-baseline node
```

The binaries are the CPU build in `../../bin` (`CC=mpicc CXX=mpicxx cmake ..`
inside the module environment; without the wrappers CMake does not find MPI).

## Results

Milliseconds per step:

| ranks | 1 | 4 | 16 | 96 | 192 | 384 | 768 |
|---|---|---|---|---|---|---|---|
| 100k elements | 172 | 43.3 | 13.2 | 4.32 | 2.43 | 1.29 | -- |
| 803k elements | -- | -- | 116 | 37.1 | 25.3 | 12.6 | 5.60 |
| weak, ~10k/rank | 15.4 | 16.2 | 22.7 | 43.2 | 64.1 | 65.8 | 66.8 |

- **Strong:** efficiency at a full node (192 ranks) is 37% on 100k elements
  (vs 1 rank) and 38% on 803k (vs 16). Going from 1 to 4 nodes loses nothing:
  803k runs 2.0x faster from 192 to 384 ranks and 2.3x faster from 384 to 768,
  so efficiency rises to 43% at 768 (about 1k elements per rank).
- **Weak:** the cost per element-step rises from 1.5 us on 1 rank to 6.4 us
  at 192, so weak efficiency is 24% on one full node. Beyond that it stays flat:
  6.6 us at 384 and 6.7 us at 768 ranks (23%). Within the node the efficiency is
  89-91% up to 4 ranks, 67% at 16, 36% at 96.
- **The loss is not memory bandwidth.** The old README attributed the CPU loss
  to memory-bandwidth saturation but did not measure it. Here the same ranks
  were spread over more sockets and nodes, giving each rank more bandwidth,
  with the same mesh and decomposition:

  | case | 1 node, packed | 1 node, 2 sockets | 2 nodes | 4 nodes |
  |---|---|---|---|---|
  | 96 ranks, 979k el. | 43.2 ms | 57.4 | 55.7 | 45.5 |
  | 192 ranks, 1.94M el. | 64.1 | (same) | 66.7 | 65.8 |
  | 96 ranks, 100k el. | 4.32 | 4.46 | -- | 3.71 |

  Spreading never makes a run more than 1.2x faster, and the 96-rank case is
  fastest packed onto one socket. So the per-rank cost depends on how many ranks
  there are, not on how many share a node. The partitions are balanced (METIS
  max imbalance 1.003 on the 96-rank mesh), and the step time does not grow
  during the run (step-5 average within 0-23% of the full-run average, unlike
  the denormal slowdown seen on Rorqual). The per-rank profile (`profile/`)
  found the cause: the METIS weights (solid 40, fluid 10) gave fluid ranks
  about twice the mean work, and the other ranks waited for them.
- Compared with the CPUs of Trillium's GPU nodes (`../README.md`): 1 rank on
  100k elements is 172 vs 270 ms, and 96 ranks 4.3 vs 9.5 ms.

## Reliability

- All 39 cases finished. Max displacement agrees across rank counts: 6.45839
  (100k, to 1.4e-6 relative, 1 to 384 ranks), 968.9998 (803k, 3e-7, 16 to 768),
  1113.9353 (979k, the four placements of 96 ranks).
- Seismograms on 100k elements agree to 2.6e-6 of peak between 1 rank and 96,
  192 or 384 ranks. On 803k the wave has not reached the receivers after 500
  steps (peak 5e-12), so max displacement is the check there.
- Repeat of 192 ranks on 100k elements: 2.43 vs 2.44 ms (0.4%). Every other
  point was run once.

Weak-scaling figure: efficiency is measured against one full node (192 ranks),
`--weak-baseline node`, so it shows the parallelization alone. Within one node,
a single rank has the node's memory bandwidth, cache and turbo clock to
itself. The slowdown as the node fills up is drawn separately, as cost per
element-step against ranks on one node (lower panel).
