#!/bin/bash
# Functional check of lib.sh on the regression-sized mesh. Not a timing.
set -euo pipefail
module use $HOME/.modules
module load fwi/work
export OMP_NUM_THREADS=1
source "$(dirname "$0")/lib.sh"
run_case smoke_ne6_np2 6 2 cpu 10
