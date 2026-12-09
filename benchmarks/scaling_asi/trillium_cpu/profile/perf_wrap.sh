#!/bin/bash
# Per-rank profiler wrapper for xasi (ASI_WRAP in ../../lib.sh). Every rank:
# perf stat sampled each second (so the set-up can be cut off in the analysis)
# and perf record at 199 Hz (flat profile), so the time in the kernels and in
# MPI waiting is known for every rank, not only for a sample.
r=${OMPI_COMM_WORLD_RANK:-0}
mkdir -p perf
EV=cycles:u,instructions:u,cache-references:u,cache-misses:u,stalled-cycles-frontend:u,task-clock
exec perf stat -x, -I 1000 -e $EV -o perf/stat.$r.csv -- \
     perf record -F 199 -o perf/record.$r.data -q -- "$@"
