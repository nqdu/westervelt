import h5py
import numpy as np
from mpi4py import MPI

# the solver's python companion; see tools/wsem (symlinked here as ./wsem,
# or `pip install -e ../../tools`). wsem.fk is resolved lazily, so importing
# wsem does not require the compiled libfk*.so unless fk is actually used.
from wsem import Mesh, PHYSICS_SUFFIX, RankPointers, fk

# MPI-parallel over the FACE axis of each discontinuity surface, rather than
# over mesh partitions. The mesh here has only a handful of partitions (and the
# per-physics face counts are very uneven -- ~25k elastic faces against ~2k
# acoustic), so splitting on partitions alone would cap the speedup and leave
# ranks idle. Splitting faces gives fine-grained, balanced work for any rank
# count, and fk_bc has no cross-face state, so no communication is needed.
#
# NOTE (single node): ranks write disjoint face slices of one np.memmap. A face
# slice is only ngll2*ncomp*4 bytes (300 for el, 100 for ac), so consecutive
# faces SHARE 4 KiB pages and every rank boundary lands mid-page. That is safe
# here only because mmap is MAP_SHARED and all ranks on one node share the page
# cache. Across NODES on a distributed FS (Lustre/NFS/GPFS) the caches are
# separate and the boundary page would be written back twice, one clobbering
# the other. Run this on a single node, or switch to MPI-IO collective writes.
comm = MPI.COMM_WORLD
prank = comm.Get_rank()
psize = comm.Get_size()

# read model and param
model, param = fk.read_fk_model("./DATA/FKMODEL")
rho,vp,vs,h,ztop,z_ref = model['rho'],model['vp'],model['vs'],model['h'],model['ztop'],model['z_ref']
nt = 5000
dt = 0.01

# get how many procs
M = Mesh("./OUTPUT_FILES/mesh.h5")
if prank == 0:
    print(M.nprocs, PHYSICS_SUFFIX, f"; {psize} MPI rank(s)")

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

        # Real is float in include/numerical.hpp unless built with WSEM_USE_DOUBLE;
        # check_file_() verifies the exact byte count, so this has to match.
        REAL = np.float32
        nbytes = nt * 3 * nfaces * ngll2 * ncomp * np.dtype(REAL).itemsize
        if prank == 0:
            print(f"{fname}: {nfaces} faces, total size = {nbytes / 1024**3:.3f} GB")

        # rank 0 creates the file at full size (mode="w+" truncates/allocates);
        # every rank then reopens it "r+" and writes only its own disjoint face
        # slice, so no rank may open "r+" before rank 0's create has landed.
        if prank == 0:
            fio = np.memmap(fname, dtype=REAL, mode="w+",
                            shape=(nt, 3, nfaces, ngll2, ncomp))
            fio.flush()
            del fio
        comm.Barrier()

        # contiguous, load-balanced split of this surface's faces across ranks
        counts = np.full(psize, nfaces // psize, dtype=np.int64)
        counts[: nfaces % psize] += 1
        my = RankPointers(counts)
        lo, hi = my.start(prank), my.stop(prank)

        fio = np.memmap(fname, dtype=REAL, mode="r+",
                        shape=(nt, 3, nfaces, ngll2, ncomp))

        # fk_bc takes every face at once, so go in chunks to bound the peak
        # resident set. Size the chunk off what fk_bc actually RETURNS, not off
        # the file: it hands back displ/accel/traction/pressure/chi/chi_dot/
        # chi_dotdot (mostly float64) while only three of those, in float32,
        # reach the file. Sizing off nbytes/nfaces as before understated the
        # peak by 1.4x for el and 4.3x for ac (measured).
        #
        # This budget is PER RANK, so a run peaks at about psize * max_mem_in_GB.
        FK_BC_BYTES_PER_FACE_STEP = 1400   # measured, both physics
        max_mem_in_GB = 1.0
        CHUNK = max(1, int(max_mem_in_GB * 1024**3
                           / (nt * FK_BC_BYTES_PER_FACE_STEP)))
        for i0 in range(lo, hi, CHUNK):
            i1 = min(i0 + CHUNK, hi)
            print(f"  [rank {prank}] faces {i0:6d} - {i1:6d} of {nfaces}", flush=True)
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
                # The three slots are [u][a][traction] for BOTH physics -- see
                # DiscontinuityBC in solver/utils/BCManager.hpp. The fluid's
                # counterparts of those, in the chi formulation, are:
                #   u        -> chi
                #   a        -> chi.. (SECOND derivative). compute_forces.cpp
                #               feeds wd_bc.a straight into update_att_ddchi_ac
                #               as Dchi..Gamma of CPML.pdf (8.17), and parks it
                #               in ddchi_wd_prev; chi_dot there is simply the
                #               wrong quantity.
                #   traction -> u.n, the normal displacement. The fluid weak
                #               form int grad(dchi).u dV leaves the surface term
                #               int dchi (u.n) dS, which is what
                #               apply_discontinuity_bc multiplies by jacoSF.
                fio[:, 0, i0:i1] = field['chi']
                fio[:, 1, i0:i1] = field['chi_dotdot']
                fio[:, 2, i0:i1] = np.sum(field['displ'] * norm[None, i0:i1],
                                          axis=-1, keepdims=True)


        fio.flush()
        del fio
        comm.Barrier()

M.close()





