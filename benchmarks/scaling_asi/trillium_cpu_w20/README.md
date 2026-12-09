# ASI scaling on Trillium CPU, solid:fluid partition weight 2

The study of `../trillium_cpu_w40` repeated (same cases, scripts and node type,
2026-12-09) with one change: METIS weights a solid element 20 instead of 40
against 10 for a fluid element (`src/generate_mesh/metis_interface.cpp`), so
the solid:fluid ratio is 2 instead of 4. Measured on this CPU, an elastic
element costs 1.8x an acoustic one on 1 rank and 2.1x on a full node
(`../../scaling_el`, `../../scaling_ac`). The repository now uses solid 16:
`../trillium_cpu`. The binaries are `build_w20/bin`,
built with that one edit to the source, which was then reverted. It is not
in the repository.

Figures with `--weak-baseline node`; `results.csv` has every case.

## Efficiency, weight 4 -> weight 2

| | weight 4 | weight 2 | elastic only | acoustic only |
|---|---|---|---|---|
| weak, vs 1 node: 2 nodes | 96% | 100% | 99% | 101% |
| weak, vs 1 node: 4 nodes | 95% | 99% | 99% | 100% |
| weak, 1 node (192), vs 1 rank | 24% | 31% | 32% | 38% |
| strong 100k, 96 ranks | 41% | 59% | 72% | 72% |
| strong 100k, 192 ranks | 37% | 57% | 61% | 66% |
| strong 100k, 384 ranks | 35% | 59% | 66% | 63% |
| strong 803k (vs 16), 192 | 38% | 46% | 45% | 50% |
| strong 803k (vs 16), 768 | 43% | 63% | 61% | 58% |

Time per step at the largest counts: 100k elements on 384 ranks 1.29 -> 0.76
ms; 803k on 768 ranks 5.60 -> 3.66 ms; weak 1.94M elements on 192 ranks 64.1
-> 50.1 ms.

- With weight 2, ASI scales like the single-physics solvers: within a few
  points of elastic everywhere except strong 100k at 96-384 ranks (57-59% vs
  61-72%), where each rank holds only 260-1,000 elements. There, the coupling
  elements on the interface are a bigger share of the work.
- Across nodes, weak efficiency against one full node is 99-100%.
- Max displacement agrees with the weight-4 runs (6.45839 on 100k, 968.9999
  on 803k, to 6e-7). The 192-rank repeat on 100k elements agrees within 0.9%.
