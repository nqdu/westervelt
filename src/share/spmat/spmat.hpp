#ifndef _WAVESEM_SPMAT_H
#define _WAVESEM_SPMAT_H

#include "numerical.hpp"
#include "tensor.hpp"

namespace WaveSem3D {


// parallel sparse matrix in CSR format
struct SpMat {
    int64_t nrows, ncols, nnz;

    Array<int64_t, 1> row_ptr; // shape = (nrows + 1)
    Array<int64_t, 1> col_idx; // shape = (nnz)
    Array<Real, 1> values;     // shape = (nnz)

public:
    SpMat() = default;

    Real dot(const Array<Real, 2>& x, Array<Real, 2>& y) const;

    void init(
        int nmaterials,
        const int *nelem_per_mat,
        const int *ncomp_per_elem,
        const int *ndof_per_mat,
        bool matrix_free_mode = true
    );

private:
    bool mat_free_mode_ = false;
    Array<Real,1> inv_count_; // shape = (nrows), used for inner product normalization

};

} // namespace WaveSem3D

#endif