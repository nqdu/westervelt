#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --time=00:30:00
#SBATCH --mem=0
#SBATCH --account=rrg-liuqy
#SBATCH --partition=debug
#SBATCH --job-name=wsem-prem-cube
#SBATCH --output=%x-%j.out

# Central-cube PREM reference-gravity run. Submit from the repo root:
#   sbatch benchmarks/regression_prem_cube/slurm_prem_cube.sh
set -e

module add fwi/work
export OMP_NUM_THREADS=1
exec 2>&1
ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "${ROOT}/benchmarks/regression_prem_cube"
NP=${NP:-2} bash run.sh
