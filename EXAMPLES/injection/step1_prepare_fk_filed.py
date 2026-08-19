import h5py
import numpy as np

# the solver's python companion; see tools/wsem (symlinked here as ./wsem,
# or `pip install -e ../../tools`). wsem.fk is resolved lazily, so importing
# wsem does not require the compiled libfk*.so unless fk is actually used.
from wsem import Mesh, PHYSICS_SUFFIX, fk

# read model and param 
model, param = fk.read_fk_model("./DATA/FKMODEL")
rho,vp,vs,h,ztop,z_ref = model['rho'],model['vp'],model['vs'],model['h'],model['ztop'],model['z_ref']
nt = 2000
dt = 0.05

# get how many procs
M = Mesh("./OUTPUT_FILES/mesh.h5")
print(M.nprocs, PHYSICS_SUFFIX)

# load discon surface
for part in M.partitions():
    irank = part.rank

    for name in PHYSICS_SUFFIX:
        surf = part.surface("discontinuity", name)
        if surf.nfaces == 0:
            continue

        norm = surf.norm
        x, y, z = surf.x, surf.y, surf.z

        if name == "el":
            ncomp = 3
        else:
            ncomp = 1

        nfaces, ngll2 = norm.shape[0], norm.shape[1]

        # in fio, the format is like [displ (nfaces,25,3), accel(nfaces,25,3), tract(nfaces,25,3)] x nt repeat
        #
        # i.e. one record per time step, each holding the three fields back to
        # back, and the face loop INSIDE each field -- not one contiguous block
        # per face. This is what BCManager::read() expects: it reads a record of
        # nfaces*NGLLSF*ncomp*3 Reals and slices it at n and 2n into u, a and
        # traction (see src/solver/utils/BCManager.cpp).
        #
        # The name must match BCManager::initialize(), which builds
        #   BC_FIELD/<surface>_<phys>.bin.rank.<5-digit rank>
        fname = f"BC_FIELD/discontinuity_{name}.bin.rank.%05d" % (irank)

        # Real is float in include/numerical.hpp unless built with USE_DOUBLE;
        # check_file_() verifies the exact byte count, so this has to match.
        REAL = np.float32
        nbytes = nt * 3 * nfaces * ngll2 * ncomp * np.dtype(REAL).itemsize
        print(f"{fname}: {nfaces} faces, total size = {nbytes / 1024**3:.3f} GB")

        # memmap so the strided writes below are just array assignments; the
        # (nt, 3, nfaces, ngll2, 3) C-order layout IS the file layout above
        fio = np.memmap(fname, dtype=REAL, mode="w+",
                        shape=(nt, 3, nfaces, ngll2, ncomp))

        # fk_bc takes every face at once and returns (nstep, npts, NGLL2, 3), but
        # all three fields together are ~1.7 MB per face per step in float64, so
        # go in chunks to keep the peak resident set bounded
        max_mem_in_GB = 1.0 
        CHUNK = int(max_mem_in_GB * 1024**3 / (nbytes / nfaces))
        #CHUNK = 100
        for i0 in range(0, nfaces, CHUNK):
            i1 = min(i0 + CHUNK, nfaces)
            print(f"  faces {i0:6d} - {i1:6d} of {nfaces}", flush=True)
            field = fk.fk_bc(x[i0:i1, ...],
                             y[i0:i1, ...],
                             z[i0:i1, ...],
                             norm[i0:i1, ...],
                             rho,vp,vs,h,**param,z_ref=z_ref,nstep=nt,dt=dt,
                             disp=False)
            if name == 'el':
                fio[:, 0, i0:i1] = field['displ']
                fio[:, 1, i0:i1] = field['accel']
                fio[:, 2, i0:i1] = field['traction']
            else:
                fio[:, 0, i0:i1] = field['chi']
                fio[:, 1, i0:i1] = field['dchi']
                fio[:, 2, i0:i1] = field['ddchi']
            

        fio.flush()
        del fio

M.close()





