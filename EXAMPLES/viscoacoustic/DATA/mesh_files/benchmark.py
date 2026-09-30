"""Regenerate the Cartesian interface used by the viscoacoustic benchmark."""

from pathlib import Path

import numpy as np


xmin = ymin = zmin = -1500.0
xmax = ymax = zmax = 1500.0
nx = ny = 2

x = np.linspace(xmin, xmax, nx)
y = np.linspace(ymin, ymax, ny)
top_z = np.full((ny, nx), zmax)

path = Path(__file__).with_name("interface_top.dat")
with path.open("w", encoding="utf-8") as stream:
    stream.write(f"{xmin:f} {xmax:f} {ymin:f} {ymax:f}\n")
    stream.write(f"{nx:d} {ny:d}\n")
    for iy in range(ny):
        for ix in range(nx):
            stream.write(f"{top_z[iy, ix]:f}\n")
