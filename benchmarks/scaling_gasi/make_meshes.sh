#!/bin/bash
# Generate every mesh of the study up front. The slurm jobs share meshes/ and
# run concurrently, so none of them may be the one that writes a mesh.
set -euo pipefail
module use $HOME/.modules
module load fwi/work
source "$(dirname "$0")/lib.sh"
for ne in 6 8 10 12 15 18 19 24 27 30; do make_mesh $ne; done
