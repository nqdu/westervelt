#!/bin/bash

# generate profile
xmin=-60; xmax=60;
zmin=-67.5; zmax=0;
python << EOF
n=1024
import numpy as np
x = np.linspace($xmin,$xmax,n)
z = np.linspace($zmin,$zmax,n)
f = open("profile1.txt","w")
for i in range(n):
  for j in range(n):
    f.write("%f %f %f\n"%(x[i],0.0,z[j]))
f.close()
EOF

meshfile=./OUTPUT_FILES/mesh.h5

# interpolate
nprocs=`h5dump -a'nprocs' $meshfile | grep : |cut -d':' -f2`
time mpirun -np $nprocs ./bin/xcreate_slice $meshfile profile1.txt 
\rm profile1.txt
