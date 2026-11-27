#ifndef _WSEM_SOLVER_BC_MANAGER_HPP
#define _WSEM_SOLVER_BC_MANAGER_HPP

#include "mesh/Mesh.hpp"
#include "mesh/MaterialType.hpp"
#include "share/io/WavefieldIO.hpp"
#include "solver/utils/config.hpp"

#include <array>
#include <utility>

namespace WaveSem3D
{

// define several struct for boundary condition fields, including dirichlet, neumann, robin, and discontinuity
struct BoundaryBCBase {
    std::string name; // name of the boundary surface in Mesh::boundary_surfaces, e.g. "dirichlet_top"
    const BoundaryFaces *bdry_ptr = nullptr; // pointer to the boundary faces for this boundary condition
    int face_start= 0, nfaces= 0; // starting face index and number of faces for this boundary condition
    std::vector<std::pair<int,int>> face_ranges; // compact list of (face_start, nfaces) ranges
    int ncomp = 0; // number of components for this boundary condition, e.g., 3 for 3D vector field
    bool is_enabled = false; // whether this boundary condition is enabled
    std::unique_ptr<WavefieldIO> io_ptr = nullptr; // WavefieldIO object for this boundary condition

    BoundaryBCBase() = default;
    ~BoundaryBCBase() = default;

    // move-only (io_ptr is a unique_ptr); required to live in a std::vector
    BoundaryBCBase(BoundaryBCBase&&) noexcept = default;
    BoundaryBCBase& operator=(BoundaryBCBase&&) noexcept = default;

    void initialize(const std::string &name_in, const BoundaryFaces &bdry_in,
                    int physics_id, int ncomp_in, int nt, int nt_dump,
                    const uint8_t *enable_phys = nullptr);

private:
    int nt_ = 0, nt_dump_ = 0; // number of time steps and dump interval for this boundary condition
};

struct DirichletBC : public BoundaryBCBase {
    // saved in disk: [u][v][a], all are of the shape (nfaces,NGLLSF,ncomp)
    View<Real,3> u,v,a; // boundary condition field, shape(nfaces*NGLLSF*ncomp)

};

struct NeumannBC : public BoundaryBCBase {
    // traction vector, shape(nfaces*NGLLSF*ncomp)
    View<Real,3> traction; // boundary condition field, shape(nfaces*NGLLSF*ncomp)
};

struct DiscontinuityBC : public BoundaryBCBase {
    // saved in disk: [u][a][traction], all are of the shape (nt_dump, nfaces,NGLLSF,ncomp)
    View<Real,3> u; // displacement vector, shape(nfaces,NGLLSF,ncomp)
    View<Real,3> a; // acceleration vector, shape(nfaces,NGLLSF,ncomp)
    View<Real,3> traction; // traction vector, shape(nfaces,NGLLSF,ncomp)

    View<int,1> elem_lookup; // convert from ispec -> ispec_wd 
    View<int,2> conn; // connectivity for weak discontinuity elements, shape(nspec_wd,NGLLEM)
};

struct PMLPhysicalBC : public BoundaryBCBase {
    View<int,1> elem_lookup; // convert from ispec -> ispec_phy 
    View<int,2> conn; // connectivity for PML physical elements, shape(nspec_phy,NGLLEM)

    View<int,2> face_lookup; //face id for a given physics, shape(nspec_abs,6) # 6 for 6 faces of a hexahedron
};


/**
 * @brief Boundary condition manager class
 */
struct BCManager {

    // boundary conditions, one entry per boundary surface of that kind, e.g. every
    // surface named "dirichlet" or "dirichlet_*" gets its own DirichletBC
    std::vector<DirichletBC> dirichlet_bcs; // dirichlet boundary conditions
    std::vector<NeumannBC> neumann_bcs; // neumann boundary conditions
    // weak discontinuity data consumed by the strain/displacement kernels. Those
    // kernels take a single (elem_lookup,conn,u) triple, so only one discontinuity
    // surface is supported for now (initialize() aborts if the mesh carries more
    // than one). Left default-constructed (is_enabled false, nfaces 0) when there
    // is none.
    DiscontinuityBC discontinuity_bc;
    View<int,1> fixed_bc_nodes; // nodes clamped to zero: fixed/free surfaces (+ Dirichlet ones in an adjoint run) and the PML outer edge, shape(npts_fixed)
    View<int,1> constrained_bc_nodes; // every node with a prescribed value: fixed_bc_nodes plus the enabled Dirichlet BCs, shape(npts_con)
    // PMLPhysicalBC pml_phy_bc; // PML physical boundary condition

    BCManager() = default;
    ~BCManager() = default;

    void initialize(const Mesh &mesh,const SolverConfig &param,int physics_id,char simu_type_in,
                    int ncomp_in,const uint8_t *enable_phys = nullptr, int nstages_in = 1);
    void prepare_arrays(View<const int,2> h_conn);

    // Load the fields of the next stage. See read() in BCManager.cpp for the times
    void read();
    // checkpoint replay: the next read() loads the first stage of step `it`
    void seek(int it);

    // true if any boundary condition of this run reads its fields from a file
    bool has_external_fields() const {
        return need_external_file_ &&
               (!dirichlet_bcs.empty() || !neumann_bcs.empty() || discontinuity_bc.is_enabled);
    }

    void apply_dirichlet(View<Real,2> field, View<const int,2> conn, int deriv=0);
    void apply_neumann(View<Real,2> field, View<const int,2> conn);
    void apply_fixed(View<Real,2> field, View<const int,2> conn);
    void apply_identity(View<const Real,2> source, View<Real,2> field); // over constrained_bc_nodes
    void apply_constrained_zero(View<Real,2> field);                    // over constrained_bc_nodes
    void apply_discontinuity_force(View<const Real,2> mass_wd,View<Real,2> field, View<const int,2> conn);

private:
    // save a copy of Mesh pointer 
    const Mesh* mesh_ = nullptr;
    int nt_, nt_dump_; // number of time steps and dump interval for this boundary condition
    int it_begin_ = 0; // global step of this job's first step, its rows start at it_begin_*nstages_
    int nstages_ = 1; // read() calls per time step, each with its own row on disk
    int nread_ = 0; // read() calls so far
    // rows are read in time order: a forward run, and a checkpointing reconstruction,
    // which replays each segment forward (seek() to its first step). Only a backward
    // reconstruction reads the files back to front.
    bool rows_forward_ = true;
    char simu_type_; // simulation type, 'F' for forward, 'C' for reconstruction and 'A' for adjoint
    int physics_id_; // physics id for this boundary condition
    int ncomp_; // number of components for this boundary condition, e.g., 3
    bool need_external_file_ = false; // whether to read boundary condition fields from external file, if false, we will read from the forward wavefield file
    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> enable_phys_{};

    // collect all boundary surface names of one kind, i.e. "<base>" and "<base>_*",
    // sorted so every rank walks them in the same (collective-safe) order
    std::vector<std::string> collect_bc_names_(const std::string &base) const;

    // functions
    void prepare_fixed_bc_(View<const int,2> h_conn);
    void prepare_discontinuity_bc_(View<const int,2> h_conn);
    void prepare_pml_phy_bc_(View<const int,2> h_conn);

    // advance bc's file to the row for this read() call. False means the row is the
    // implicit all-zero one before the file starts.
    bool next_row_(BoundaryBCBase &bc);

    MemoryPool pool_; // memory pool for this boundary condition (host/device/pinned)
    bool gpu_mode_ = false; // set when required
};

} // namespace WaveSem3D


#endif