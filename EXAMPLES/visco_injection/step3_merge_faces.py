#!/usr/bin/env python3
"""Build AxiSEM's boundary_faces.dat from the bent westervelt mesh.

Same as `axisemlib merge cube2sph OUTPUT_FILES/mesh.h5 axisem/SOLVER/boundary_faces.dat
--h5 --surface discontinuity`, but with the depth tolerance raised from 1 mm to 1 m:
mesh.h5 stores the coordinates in single precision, which resolves about 0.5 m at
the Earth's radius, so points on the free surface can read up to 0.5 m above it.
axisemlib clamps the depth to [0, R] right after this check anyway.
"""
import axisemlib.surface_merge as sm

sm.DEPTH_TOLERANCE_KM = 1.0e-3
sm.merge_surfaces("OUTPUT_FILES/mesh.h5", "axisem/SOLVER/boundary_faces.dat", "cube2sph",
                  h5=True, surface="discontinuity")
