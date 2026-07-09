#!/bin/bash
set -e 
sourcedir=../../bin/

# mesh
mpirun -np 4 $sourcedir/xgenerate_mesh

# solver
mpirun -np 4 $sourcedir/xfwd_el

# interpolate