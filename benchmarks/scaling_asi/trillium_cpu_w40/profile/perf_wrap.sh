#!/bin/bash
# Per-rank profiler wrapper for xasi (ASI_WRAP in ../../lib.sh). Every rank:
# perf stat sampled each second (so the set-up can be cut off in the analysis).
# Ranks 0 and N/2 also: perf record, flat profile, for the time per function.
r=${OMPI_COMM_WORLD_RANK:-0}; n=${OMPI_COMM_WORLD_SIZE:-1}
mkdir -p perf
EV=cycles:u,instructions:u,cache-references:u,cache-misses:u,stalled-cycles-frontend:u,task-clock
if [ "$r" -eq 0 ] || [ "$r" -eq $((n / 2)) ]; then
    exec perf stat -x, -I 1000 -e $EV -o perf/stat.$r.csv -- \
         perf record -F 499 -o perf/record.$r.data -q -- "$@"
fi
exec perf stat -x, -I 1000 -e $EV -o perf/stat.$r.csv -- "$@"
