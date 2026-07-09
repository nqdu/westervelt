#include "share/spmat/spmat.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

namespace {
Real parallel_dot(View<const Real, 2> x, View<const Real, 2> y, View<const Real, 1> inv_count) {
    // Compute local dot product
    double local_dot = 0.0;

    int64_t nrows = x.extent(0);
    int ncomp = x.extent(1);

    for(int64_t i = 0; i < nrows; ++i) {
        for(int j = 0; j < ncomp; ++j) {
            local_dot += x(i, j) * y(i, j) * inv_count(i);
        }
    }

    // Reduce across all ranks
    Real global_dot = 0.0;
    Real local_dot_real = static_cast<Real>(local_dot);
    mpi::allreduce(&local_dot_real, &global_dot,1, MPI_SUM);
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
        row_ptr.resize(nrows + 1);
        col_idx.resize(nnz);
        values.resize(nnz);
    }
    else {
        // matrix-free mode, only allocate inv_count_ for inner product normalization
        inv_count_.resize(nrows);
    }
}

Real SpMat::dot(View<const Real, 2> x, View<const Real, 2> y) const
{
    auto inv = View(inv_count_.data(), nrows);
    return parallel_dot(x, y, inv);
}

} // namespace WaveSem3D