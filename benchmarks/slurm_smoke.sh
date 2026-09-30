#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --time=00:30:00
#SBATCH --mem=0
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-global-smoke
#SBATCH --output=%x-%j.out

# westervelt-global test sweep: unit/integration ctest plus the two
# regressions. Run from the repo root:  sbatch benchmarks/slurm_smoke.sh
set -e

module add fwi/work

# Slurm grants 192 CPUs; we launch only NP=2 ranks, so unpinned OpenMP would
# spawn ~192 threads per rank and oversubscribe the node. Pin to 1 thread/rank.
export OMP_NUM_THREADS=1

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}"

echo "=== ctest ==="
(cd build && ctest --output-on-failure)

echo "=== regression_fluid ==="
(cd benchmarks/regression_fluid && NP=2 bash run.sh)

echo "=== regression_prem_cube ==="
(cd benchmarks/regression_prem_cube && NP=2 bash run.sh)

# The gravity Poisson solve used to converge at NP=2 and diverge at NP>=4, and
# nothing in the suite ran above 2 ranks to catch it. Run the gravity regression
# at 4 as well: the CG trajectory depends on the reduction order, so rank count
# is a real axis of the test matrix.
echo "== regression_prem_cube at NP=4"
(cd benchmarks/regression_prem_cube && NP=4 bash run.sh)

# GASI had no physics validation at all -- only an exit-code smoke test. This
# checks the two equivalences the coupled loop must satisfy; see its run.sh.
echo "== regression_gasi"
(cd benchmarks/regression_gasi && NP=2 bash run.sh)

echo "ALL OK"
