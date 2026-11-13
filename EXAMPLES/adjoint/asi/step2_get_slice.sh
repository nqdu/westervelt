#!/bin/bash
# Interpolate the kernels onto a vertical slice through the source, with the
# half_space tools: bin/xcreate_slice locates the profile points in the mesh once,
# bin/xinterp_slice evaluates one kernel there, SLICE/<misfit>/<solid|fluid>/<param>.out.
# AZIMUTH (degrees from +x towards +y, default 0) orients the slice, BIN (default ./bin)
# is the directory of the binaries.
set -e
BIN=$(cd ${BIN:-./bin} && pwd)
python3 ../kernel_slice.py profile --azimuth ${AZIMUTH:-0}

meshfile=./OUTPUT_FILES/mesh.h5
nprocs=`h5dump -a'nprocs' $meshfile | grep : | cut -d':' -f2`
mpirun -np $nprocs $BIN/xcreate_slice $meshfile SLICE/profile.txt > SLICE/create_slice.log

while read misfit name; do
    mkdir -p SLICE/$misfit/$(dirname $name)
    (cd SLICE/$misfit && $BIN/xinterp_slice ../../KL/frechet_$misfit.h5 ../profile.txt.out.bin $name)
done < SLICE/names.txt
