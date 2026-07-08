#include <petscksp.h>
#include <vector>

#include "tensor.hpp"

namespace WaveSem3D
{

struct PetscFEMCtx {
    // mat and vectors
    Mat K_mat;
    Vec rhs_vec;
    Vec local_sol_vec;
    Vec sol_vec;
    VecScatter sol_scatter;

    KSP ksp; // linear solver context

    // DOFS
    int ndof; // local dofs
    int ndim_per_node; // ndim per node, e.g., 3 for 3D elasticity, 4 for 3D elasticity + acoustic pressure, etc.
    std::vector<int> owner_rank; // owner rank for each node
    int ndof_owned; // number of dofs owned by this rank
    std::vector<PetscInt> l2g_indices; // mapping from local node index to global dof index, shape(ndof)

    // COO assembly
    void setup(int nelmnts, int ndim_per_node,
                int num_nbrs,
               const int *nbr_ptr,
               const int *nbr_ranks,
               const int *nbr_indices,
               const int *h_conn);
    
    PetscFEMCtx() = default;
    ~PetscFEMCtx();

    void fill_vector(const PetscReal *f_elem);
    void fill_matrix(const PetscReal *k_elem);

    void solve();
    void extract(Real *out);

private:
    std::vector<PetscInt> conn_; // host copy of connectivity, shape(nelmnts, NGLLEM)
    PetscInt nelmnts_ = 0; // number of elements, for COO assembly

};
    
} // namespace WaveSem3D
