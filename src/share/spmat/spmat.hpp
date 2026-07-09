#ifndef _WAVESEM_SPMAT_H
#define _WAVESEM_SPMAT_H

#include "numerical.hpp"
#include "tensor.hpp"
#include <vector>

namespace WaveSem3D {


// parallel sparse matrix in CSR format
struct SpMat {
    int64_t nrows, ncols, nnz;

    std::vector<int64_t> row_ptr;
    std::vector<int64_t> col_idx;
    std::vector<Real> values;

public:
    SpMat() = default;

    Real dot(View<const Real, 2> x, View<const Real, 2> y) const;

    void init(
        int nmaterials,
        const int *nelem_per_mat,
        const int *ncomp_per_elem,
        const int *ndof_per_mat,
        bool matrix_free_mode = true
    );

private:
    bool mat_free_mode_ = false;
    std::vector<Real> inv_count_; // shape = (nrows), used for inner product normalization

};

} // namespace WaveSem3D

#endif