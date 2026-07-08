#include "share/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

namespace {
Real parallel_dot(const Array<Real, 2>& x, const Array<Real, 2>& y,const Array<Real, 1>& inv_count) {
    // Compute local dot product
    Real local_dot = 0.0;
    Kokkos::parallel_reduce(
        "local_dot",
        x.extent(0),
        KOKKOS_LAMBDA(const int i, Real& update) {
            for(size_t j = 0; j < x.extent(1); ++j) {
                update += x(i, j) * y(i, j) * inv_count(i);
            }
        },
        local_dot
    );

    // Reduce across all ranks
    Real global_dot = 0.0;
    mpi::allreduce(&local_dot, &global_dot,1, MPI_SUM);
    return global_dot;
}
}

void SpMat::init(
    int nmaterials,
    const int *nelem_per_mat,
    const int *ncomp_per_elem,
    const int *ndof_per_mat,
    bool mat_free_mode
)
{
    constexpr int NGLLEM = constants::NGLLEM;
    int64_t ndof_all = 0;
    int64_t nnz_all = 0;
    for(int imat = 0; imat < nmaterials; ++imat) {
        int ndof = ndof_per_mat[imat];
        int ncomp = ncomp_per_elem[imat];
        int nelem = nelem_per_mat[imat];

        // in each material, we shape shape(ndof_per_mat[imat], ncomp_per_elem[imat]) to a column vector
        ndof_all += ndof * ncomp;

        // note it's elementwise, so each element contributes NGLLEM^2 nonzeros per component
        nnz_all += (int64_t)nelem * ncomp * ncomp * NGLLEM * NGLLEM;
    }

    mat_free_mode_ = mat_free_mode;

    // allocate the sparse matrix in CSR format
    nrows = ndof_all;
    ncols = ndof_all;
    nnz = nnz_all;
    if(!mat_free_mode_) {
        row_ptr = Array<int64_t, 1>("SpMat/row_ptr", nrows + 1);
        col_idx = Array<int64_t, 1>("SpMat/col_idx", nnz);
        values = Array<Real, 1>("SpMat/values", nnz);
    }
    else {
        // matrix-free mode, only allocate inv_count_ for inner product normalization
        inv_count_ = Array<Real, 1>("SpMat/inv_count", nrows);
    }
}

Real SpMat::dot(const Array<Real, 2>& x, Array<Real, 2>& y) const
{
    // Ensure dimensions match
    if(x.extent(0) != y.extent(0) || x.extent(1) != y.extent(1) || x.extent(0) != inv_count_.extent(0)) {
        throw std::invalid_argument("Input arrays must be column vectors of the same length.");
    }
    return parallel_dot(x, y, inv_count_);


}

} // namespace WaveSem3D