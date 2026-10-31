#include "mesh/Mesh.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

#include <fmt/base.h>

#include <cmath>
#include <vector>

namespace WaveSem3D {

/**
 * @brief check that this rank's halo list lines up with its neighbours'
 *
 * `halo_unpack_buffer` adds the i-th received value to `nbr_indices[i]`, so the
 * i-th entry of the list for a given neighbour has to be the same physical point
 * on both sides. `get_MPI_boundaries` only checks that the two sides have the
 * same *number* of entries, which a permutation passes. This sends the actual
 * coordinates and compares them, so a mismatch names the entry, the neighbour
 * and the position.
 *
 * @param verbose print a report on rank 0
 * @return number of mismatched entries over all ranks (0 = consistent)
 */
int Mesh::check_halo_consistency(bool verbose) const
{
    using constants::NDIM;
    const int nprocs = mpi::size();
    if(nprocs == 1) return 0;

    const int myrank = mpi::rank();
    const int comm_size = static_cast<int>(nbr_indices.size());

    std::vector<double> send(static_cast<size_t>(comm_size) * NDIM);
    std::vector<double> recv(static_cast<size_t>(comm_size) * NDIM);

    for(int ip = 0; ip < comm_size; ip ++) {
        const int inode = nbr_indices[ip];
        for(int d = 0; d < NDIM; d ++) {
            send[(size_t)ip * NDIM + d] = globcoord(inode, d);
        }
    }

    const int tag = 917;
    std::vector<MPI_Request> req_sd(num_nbrs), req_rv(num_nbrs);
    for(int in = 0; in < num_nbrs; in ++) {
        const int istart = nbr_ptr[in], iend = nbr_ptr[in + 1];
        int peer = nbr_ranks[in];
        const int count = (iend - istart) * NDIM;
        if(count == 0) peer = MPI_PROC_NULL;
        mpi::isend(&send[(size_t)istart * NDIM], count, peer, tag, &req_sd[in]);
        mpi::irecv(&recv[(size_t)istart * NDIM], count, peer, tag, &req_rv[in]);
    }
    std::vector<MPI_Status> st(num_nbrs);
    MPI_Waitall(num_nbrs, req_rv.data(), st.data());
    MPI_Waitall(num_nbrs, req_sd.data(), st.data());

    // A shared point is the same physical location on both ranks, so the two
    // coordinate triples come from the same arithmetic and should agree to
    // round-off. Scale the bound by the coordinate magnitude: the outermost
    // infinite-element nodes are ~40x farther out than the mesh skeleton.
    int nbad_loc = 0;
    double worst = 0.0;
    int worst_nbr = -1, worst_pos = -1;
    for(int in = 0; in < num_nbrs; in ++) {
        const int istart = nbr_ptr[in], iend = nbr_ptr[in + 1];
        for(int ip = istart; ip < iend; ip ++) {
            double d2 = 0.0, r2 = 0.0;
            for(int d = 0; d < NDIM; d ++) {
                const double a = send[(size_t)ip * NDIM + d];
                const double b = recv[(size_t)ip * NDIM + d];
                d2 += (a - b) * (a - b);
                r2 += a * a;
            }
            const double rel = std::sqrt(d2) / std::max(std::sqrt(r2), 1.0);
            if(rel > worst) { worst = rel; worst_nbr = nbr_ranks[in]; worst_pos = ip - istart; }
            if(rel > 1.0e-6) nbad_loc += 1;
        }
    }

    int nbad = 0;
    mpi::sum_all(&nbad_loc, &nbad, 1);
    double worst_all = 0.0;
    mpi::max_all(&worst, &worst_all, 1);

    if(nbad_loc > 0) {
        fmt::print("rank {}: halo MISMATCH, {} of {} shared entries disagree; "
                   "worst {:.3e} with rank {} at position {}\n",
                   myrank, nbad_loc, comm_size, worst, worst_nbr, worst_pos);
    }
    if(verbose && mpi::rank() == 0) {
        if(nbad == 0) {
            fmt::print("halo consistency: OK (worst relative coordinate "
                       "mismatch {:.3e})\n", worst_all);
        }
        else {
            fmt::print("halo consistency: FAILED, {} mismatched entries; the "
                       "pack/unpack exchange is adding values to the wrong "
                       "nodes\n", nbad);
        }
    }
    return nbad;
}

} // namespace WaveSem3D
