#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=192
#SBATCH --time=04:00:00
#SBATCH --account=rrg-liuqy
#SBATCH --job-name=vi-axisem-solver
#SBATCH --output=logs/%x-%j.out
#
# AxiSEM for the visco_injection example: the four moment-tensor runs (4 x 32
# ranks) of event P21 with attenuation and boundary-face output, in
# axisem/SOLVER/ak135.P21 (the name must not exist yet).
set -euo pipefail
module add fwi/work
RUN=${1:-ak135.P21}
cd "${SLURM_SUBMIT_DIR}/axisem/SOLVER"
./submit.csh "$RUN"
sleep 30
while pgrep -u "$USER" -x axisem > /dev/null; do sleep 10; done
for d in "$RUN"/*/; do echo "$d: $(tail -1 "$d"/OUTPUT_* 2>/dev/null)"; done
