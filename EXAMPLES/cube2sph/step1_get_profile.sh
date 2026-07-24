#!/bin/bash

# region
xmin=-3.8; xmax=3.8
ymin=0; ymax=0
depmin=0; depmax=390
R=3271
meshfile=./OUTPUT_FILES/mesh.h5

set -e

#generate profile in lon/lat
python << EOF
import numpy as np

def sph2cart(lon, lat, r):
    lon = np.radians(lon)
    lat = np.radians(lat)
    x = r * np.cos(lat) * np.cos(lon)
    y = r * np.cos(lat) * np.sin(lon)
    z = r * np.sin(lat)
    return x, y, z

def gcdist(lon1, lat1, lon2, lat2,R):
    # input is radians
    
    # Haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    # Radius of Earth in kilometers (mean radius)
    return c * R

nx = 256
nz = 256
lon=np.linspace($xmin, $xmax, nx)
lat=lon*0 + $ymin
depth=np.linspace($depmin, $depmax, nz)

# convert to cartesian
x = np.zeros((nx, nz))
y = np.zeros((nx, nz))
z = np.zeros((nx, nz))
for i in range(nx):
    for j in range(nz):
        x[i,j], y[i,j], z[i,j] = sph2cart(lon[i], lat[i], ($R-depth[j]))

# distance
dist = gcdist(np.radians($xmin), np.radians($ymin), np.radians(lon),np.radians(lat), $R)

# save to file
with open("profile.txt","w") as f:
    for i in range(len(lon)):
        for j in range(len(depth)):
            f.write(f"{x[i,j]} {y[i,j]} {z[i,j]}\n")

with open("profile1.txt","w") as f:
    for i in range(len(lon)):
        for j in range(len(depth)):
            f.write(f"{dist[i]} {depth[j]}\n")

EOF

# interpolate
nprocs=`h5dump -a'nprocs' $meshfile | grep : |cut -d':' -f2`
time mpirun -np $nprocs ./bin/xcreate_slice $meshfile profile.txt 

# delete
    # rm temp.txt* greate_circle.xyz profile.txt profile1.txt