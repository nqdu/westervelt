#ifdef WSEM_WITH_PETSC

#include "constants.hpp"
#include "share/mpi/mpi.hpp"

#include "share/petsc/context.hpp"
#include <algorithm>

namespace WaveSem3D
{

/**
 * @brief Setup PETSc backend for COO sparse matrix assembly
 * @param ndim_per_node Number of degrees of freedom per node (e.g., 3 for 3D elasticity)
 * @param h_conn Global connectivity array mapping elements to current dof, different materials are included
 * @param nbr_ptr Neighbor pointer array for ghost node communication
 * @param nbr_ranks Vector to store ranks of neighboring processes
 * @param nbr_indices Vector to store local indices of neighboring nodes
 * @param owner_rank Vector to store the owning rank for each node
 * @param local_to_global Vector to map local node indices to global indices
 * @param coo_i Vector to store row indices for COO format
 * @param coo_j Vector to store column indices for COO format
 * 
 * @return local_owned_dof
 */
static int64_t petsc_backend_impl(
    int nelmnts,
    int ndim_per_node,
    int num_nbrs,
    const int *nbr_ptr,
    const int *nbr_ranks,
    const int *nbr_indices,
    const int *h_conn,
    std::vector<int> &owner_rank,
    std::vector<PetscInt> &local_to_global,
    std::vector<PetscInt> &coo_i,
    std::vector<PetscInt> &coo_j
)
{
    const int myrank   = mpi::rank();
    constexpr int ngllem = constants::NGLLEM;

    // find ndofs
    int ndofs = -1;
    for(int ie = 0; ie < nelmnts; ++ie) {
        for(int a = 0; a < ngllem; ++a) {
            int inode_a = h_conn[ie * ngllem + a];
            if (inode_a > ndofs) ndofs = inode_a;
        }
    }
    ndofs += 1; // assuming node indices are 0-based and contiguous


    // 1. Node ownership. A node shared across processes is owned by the smallest
    //    rank among all that share it. Because every pair of ranks sharing a node
    //    is a neighbor pair (the same property that makes Mesh::synchronize give a
    //    full assembly), taking the min over this rank and its neighbors yields a
    //    globally consistent owner without further communication.
    owner_rank.assign(ndofs, myrank);
    for (int ineigh = 0; ineigh < num_nbrs; ++ineigh) {
        const int nbr = nbr_ranks[ineigh];
        for (int ipt = nbr_ptr[ineigh]; ipt < nbr_ptr[ineigh + 1]; ++ipt) {
            const int inode = nbr_indices[ipt];
            owner_rank[inode] = std::min(owner_rank[inode], nbr);
        }
    }

    // 2. Global block (per-node) numbering. Each rank numbers the nodes it owns
    //    into a contiguous range starting at the exclusive prefix sum of the owned
    //    counts, matching PETSc's contiguous row distribution.
    PetscInt n_owned = 0;
    for (int inode = 0; inode < ndofs; ++inode) {
        if (owner_rank[inode] == myrank) ++n_owned;
    }

    PetscInt node_offset = 0;
    MPI_Exscan(&n_owned, &node_offset, 1, MPIU_INT, MPI_SUM, mpi::GLOB_COMM);

    local_to_global.assign(ndofs, -1);
    {
        PetscInt gid = node_offset;
        for (int inode = 0; inode < ndofs; ++inode) {
            if (owner_rank[inode] == myrank) {
                local_to_global[inode] = gid;
                gid += 1;
            }
        }
    }

    // 3. Tell ghost nodes their global id. nbr_indices is coordinate-sorted, so the
    //    k-th shared node with a neighbor is the same physical node on both ranks.
    //    Only the owner holds a valid (>= 0) id for a shared node, so any non-negative
    //    value received is the authoritative global id for that ghost.
    if (num_nbrs > 0) {
        const int comm_size = nbr_ptr[num_nbrs];
        std::vector<int64_t> buf_send(comm_size), buf_recv(comm_size);
        for (int ipt = 0; ipt < comm_size; ++ipt) {
            buf_send[ipt] = local_to_global[nbr_indices[ipt]];
        }

        std::vector<MPI_Request> req_send(num_nbrs), req_recv(num_nbrs);
        const int tag = 217;
        for (int ineigh = 0; ineigh < num_nbrs; ++ineigh) {
            const int istart = nbr_ptr[ineigh];
            const int count  = nbr_ptr[ineigh + 1] - istart;
            int nbr = nbr_ranks[ineigh];
            if (count == 0) nbr = MPI_PROC_NULL;
            MPI_Isend(buf_send.data() + istart, count, MPI_INT64_T, nbr, tag,
                      mpi::GLOB_COMM, &req_send[ineigh]);
            MPI_Irecv(buf_recv.data() + istart, count, MPI_INT64_T, nbr, tag,
                      mpi::GLOB_COMM, &req_recv[ineigh]);
        }
        MPI_Waitall(num_nbrs, req_recv.data(), MPI_STATUSES_IGNORE);

        for (int ipt = 0; ipt < comm_size; ++ipt) {
            if (buf_recv[ipt] >= 0) local_to_global[nbr_indices[ipt]] = buf_recv[ipt];
        }
        MPI_Waitall(num_nbrs, req_send.data(), MPI_STATUSES_IGNORE);
    }

    // 4. COO sparsity pattern. Every pair of GLL nodes inside an element couples,
    //    expanded into ndof_per_node x ndof_per_node scalar blocks of global dofs.
    //    PETSc sums duplicate (i,j) entries (shared nodes / repeated elements) and
    //    routes entries that belong to rows owned by another rank.
    //    the local matrix is of shape (ngllem, ndof_per_node) x (ngllem, ndof_per_node)
    const std::size_t npairs = static_cast<std::size_t>(nelmnts) * ngllem * ngllem;
    const std::size_t nblock = static_cast<std::size_t>(ndim_per_node) * ndim_per_node;
    coo_i.clear();
    coo_j.clear();
    coo_i.reserve(npairs * nblock);
    coo_j.reserve(npairs * nblock);

    for (int ie = 0; ie < nelmnts; ++ie) {
        for(int a = 0; a < ngllem; ++a) {
            int inode_a = h_conn[ie * ngllem + a];
            for(int ia = 0; ia < ndim_per_node; ++ia) {
                PetscInt row = local_to_global[inode_a] * ndim_per_node + ia;
                // cols
                for(int b = 0; b < ngllem; ++b) {
                    int inode_b = h_conn[ie * ngllem + b];
                    for(int ib = 0; ib < ndim_per_node; ++ib) {
                        PetscInt col = local_to_global[inode_b] * ndim_per_node + ib;
                        coo_i.push_back(row);
                        coo_j.push_back(col);
                    }
                }
            }
        }
    }

    return (int64_t) n_owned;
}

/**
 * @brief Setup PETSc matrix and vectors for COO assembly
 * @param ndim_per_node Number of degrees of freedom per node (e.g., 3 for 3D elasticity)
 * @param h_conn Global connectivity array mapping elements to current dof, different materials are included
 * @param nbr_ptr Neighbor pointer array for ghost node communication
 * @param nbr_ranks Vector to store ranks of neighboring processes
 * @param nbr_indices Vector to store local indices of neighboring nodes
 */
void PetscFEMCtx::
setup(int nelmnts, int ndof_per_node,
    int num_nbrs,const int *nbr_ptr,
    const int *nbr_ranks,
    const int *nbr_indices,
    const int *h_conn)
{
    std::vector<PetscInt> coo_i, coo_j;
    this -> ndim_per_node = ndof_per_node;
    ndof_owned = petsc_backend_impl(
                    nelmnts,ndim_per_node,
                    num_nbrs, nbr_ptr, nbr_ranks, 
                    nbr_indices, h_conn,
                    owner_rank, l2g_indices,
                    coo_i, coo_j
                );
    
    // set ptrs and constants
    conn_.resize(nelmnts * constants::NGLLEM);
    for(int i = 0; i < nelmnts * constants::NGLLEM; ++i) {
        conn_[i] = h_conn[i];
    }
    nelmnts_ = nelmnts;

    // setup PETSc matrix and vectors
    PetscInt local_dofs = ndof_owned * ndim_per_node; 
    PetscCount coo_n = static_cast<PetscCount>(coo_i.size());
    PetscCallVoid(MatCreate(PETSC_COMM_WORLD, &K_mat));
    PetscCallVoid(MatSetSizes(K_mat, local_dofs, local_dofs, PETSC_DETERMINE, PETSC_DETERMINE));
    PetscCallVoid(MatSetBlockSize(K_mat, ndim_per_node));
    PetscCallVoid(MatSetType(K_mat, MATAIJ));
    PetscCallVoid(MatSetFromOptions(K_mat));
    PetscCallVoid(MatSetPreallocationCOO(K_mat, coo_n, (PetscInt*)coo_i.data(), (PetscInt*)coo_j.data()));

    /* Node-level local-to-global map for the vector BlockedLocal API and
     * the global-to-local scatter. */
    ISLocalToGlobalMapping l2g_mapping;
    PetscCallVoid(ISLocalToGlobalMappingCreate(PETSC_COMM_WORLD, ndim_per_node, ndof,
                                               l2g_indices.data(), PETSC_COPY_VALUES, &l2g_mapping));

    /* RHS / solution vectors — original BlockedLocal pipeline. */
    PetscCallVoid(VecCreate(PETSC_COMM_WORLD, &rhs_vec));
    PetscCallVoid(VecSetSizes(rhs_vec, local_dofs, PETSC_DETERMINE));
    PetscCallVoid(VecSetBlockSize(rhs_vec, ndim_per_node));
    PetscCallVoid(VecSetType(rhs_vec, VECMPI));
    PetscCallVoid(VecSetFromOptions(rhs_vec));
    PetscCallVoid(VecSetUp(rhs_vec));
    PetscCallVoid(VecSetLocalToGlobalMapping(rhs_vec, l2g_mapping));

    PetscCallVoid(VecDuplicate(rhs_vec, &sol_vec));

    /* Local solution vector and scatter (unchanged from AIJ version). */
    PetscCallVoid(VecCreate(PETSC_COMM_SELF, &local_sol_vec));
    PetscCallVoid(VecSetSizes(local_sol_vec, ndof * ndim_per_node, PETSC_DETERMINE));
    PetscCallVoid(VecSetBlockSize(local_sol_vec, ndim_per_node));
    PetscCallVoid(VecSetType(local_sol_vec, VECSEQ));
    PetscCallVoid(VecSetFromOptions(local_sol_vec));
    PetscCallVoid(VecSetUp(local_sol_vec));

    IS from_is, to_is;
    PetscCallVoid(ISCreateBlock(PETSC_COMM_SELF, ndim_per_node, ndof,
                                l2g_indices.data(), PETSC_COPY_VALUES, &from_is));
    PetscInt *seq_indices = (PetscInt *)malloc(ndof * sizeof(PetscInt));
    for (int i = 0; i < ndof; i++) seq_indices[i] = i;
    PetscCallVoid(ISCreateBlock(PETSC_COMM_SELF, ndim_per_node, ndof,
                                seq_indices, PETSC_COPY_VALUES, &to_is));
    PetscCallVoid(VecScatterCreate(sol_vec, from_is, local_sol_vec, to_is, &sol_scatter));

    PetscCallVoid(ISDestroy(&from_is));
    PetscCallVoid(ISDestroy(&to_is));
    PetscCallVoid(ISLocalToGlobalMappingDestroy(&l2g_mapping));
    free(seq_indices);

    // setup ksp solver
    PetscCallVoid(KSPCreate(PETSC_COMM_WORLD, &ksp));
}

/**
 * @brief fill right-hand side vector with element-wise contributions
 * @param f_elem Element-wise contributions to the right-hand side vector, shape(nelmnts,)
 */
void PetscFEMCtx::fill_vector(const PetscReal *f_elem)
{   
    using constants::NGLLEM;
    PetscCallVoid(VecZeroEntries(rhs_vec));
    PetscCallVoid(VecSetValuesBlockedLocal(rhs_vec,
                                           NGLLEM * nelmnts_, conn_.data(),
                                           f_elem,
                                           ADD_VALUES));
    PetscCallVoid(VecAssemblyBegin(rhs_vec));
    PetscCallVoid(VecAssemblyEnd(rhs_vec));
}

/**
 * @brief fill sparse matrix with element-wise contributions
 * @param k_elem Element-wise contributions to the sparse matrix, shape(nelmnts, NGLLEM, ndim, NGLLEM,ndim)
 */
void PetscFEMCtx::fill_matrix(const PetscReal *k_elem)
{
    using constants::NGLLEM;
    using constants::NDIM;

    PetscCallVoid(MatZeroEntries(K_mat));
    PetscCallVoid(MatSetValuesCOO(K_mat,k_elem,ADD_VALUES));
}

/**
 * @brief solve the linear system K_mat * sol_vec = rhs_vec, result is stored in sol_vec
 * After this, call extract() to get the solution into user-provided array.
 */
void PetscFEMCtx::solve()
{

    PetscCallVoid(KSPSetOperators(ksp, K_mat, K_mat));
    PetscCallVoid(KSPSetFromOptions(ksp));
    PetscCallVoid(KSPSolve(ksp, rhs_vec, sol_vec));
}

/**
 * @brief extract solution from PETSc vector to user-provided array
 * @param out Output array to store the solution, shape(ndof * ndim_per_node,)
 */
void PetscFEMCtx::extract(Real *out)
{
    VecScatterBegin(sol_scatter, sol_vec, local_sol_vec, INSERT_VALUES, SCATTER_FORWARD);
    VecScatterEnd(sol_scatter, sol_vec, local_sol_vec, INSERT_VALUES, SCATTER_FORWARD);

    const PetscScalar *local_sol_array;
    PetscCallVoid(VecGetArrayRead(local_sol_vec, &local_sol_array));

    // copy to out 
    for(int i = 0; i < ndof * ndim_per_node; ++i) {
        out[i] = local_sol_array[i];
    }
    PetscCallVoid(VecRestoreArrayRead(local_sol_vec, &local_sol_array));
}

PetscFEMCtx::~PetscFEMCtx()
{
    PetscCallVoid(MatDestroy(&K_mat));
    PetscCallVoid(VecDestroy(&rhs_vec));
    PetscCallVoid(VecDestroy(&local_sol_vec));
    PetscCallVoid(VecDestroy(&sol_vec));
    PetscCallVoid(VecScatterDestroy(&sol_scatter));
    PetscCallVoid(KSPDestroy(&ksp));
}

} // namespace WaveSem3D

#endif // WSEM_WITH_PETSC