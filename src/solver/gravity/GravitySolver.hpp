#ifndef _WSEM_GRAVITY_SOLVER_H
#define _WSEM_GRAVITY_SOLVER_H

#include "solver/spmat/spmat.hpp"
#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include "solver/utils/config.hpp"
#include "solver/utils/PhysicsHalo.hpp"
#include "solver/gravity/NodeGroups.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief Poisson operator K_phi = int grad(phi).grad(psi) dV, with a Dirichlet
 *        far-field on the outer "fixed_gravity" surface.
 *
 * The unknown lives on the mesh-level node numbering (mesh.conn), spanning
 * solid, fluid and vacuum-gravity elements alike. Shared nodes across MPI ranks
 * are assembled with a PhysicsHalo for the scalar potential (ndim = 1), the
 * same communication object the mechanical solvers use; if no halo is attached
 * the operator falls back to Mesh::synchronize(). The outermost layer may be
 * discretised with infinite elements (mesh.is_inf_elem), whose Gauss-Radau-
 * Legendre radial basis is pinned at the inner interface only.
 */
class SpMatOpGravity : public SpMatOpBase
{
public:
    SpMatOpGravity() = default;

    // `pinned_nodes` are this rank's mesh-level nodes whose operator rows become
    // the identity. They are only a local, partially-owned list: initialize()
    // halo-assembles them into the globally consistent set stored in
    // fixed_nodes_, so the caller hands them over here rather than writing the
    // member directly.
    void initialize(const Mesh &mesh, const std::string &fixed_surface,
                    PhysicsHalo *halo,
                    const std::vector<int> &pinned_nodes = {});

    // y = A x: the stiffness, then the projections (see project()), then identity
    // rows on fixed_nodes_
    virtual void Adotx(View<const Real,1> x, View<Real,1> y) const override;

    // y = K x, the assembled stiffness of the operator's materials alone
    void stiffness(View<const Real,1> x, View<Real,1> y) const;

    // Make an assembled load the right-hand side of cg(): zero on the fixed nodes,
    // averaged over each tied group, without the mean of each floating group. Adotx
    // ends with the same projections, so on their range the operator is symmetric and
    // positive definite. The initial guess of cg() has to lie in that range too; zero
    // does.
    void project(View<Real,1> b) const;

    // tie the nodes of each group to one common unknown, and replace the Jacobi
    // diagonal there by that of the common unknown, so that the preconditioner keeps
    // the group's values equal. After initialize(); collective.
    void set_tied(std::unique_ptr<NodeGroups> tied);
    // the node groups over which the operator has a constant null vector
    void set_floating(std::unique_ptr<NodeGroups> floating);

    // Jacobi preconditioner: z_i = r_i / diag(K)_i
    virtual void precondition(View<const Real,1> r, View<Real,1> z) const override;

    const Mesh *mesh_ = nullptr;
    std::string fixed_surface_;
    bool has_fixed_ = false;

    // mesh-level nodes whose operator rows are the identity: the Dirichlet
    // far-field surface for the potential operator, the vacuum region for the
    // pressure operator. Globally consistent (every owner of a shared node holds
    // it) and read by Adotx on every matvec, so it lives in the pool like
    // inv_diag_ rather than in a std::vector. Empty when nothing is pinned.
    View<int,1> fixed_nodes_;

    // reciprocal of the operator diagonal, shape(mesh.ndof)
    View<Real,1> inv_diag_;

    // halo for the scalar potential; not owned
    PhysicsHalo *halo_ptr_ = nullptr;

    // The materials whose elements are assembled, shape(MaterialType::SIZE); set it
    // before initialize(). The potential (Eq. 74) is posed on all of R^3, the
    // default. The reference pressure takes the fluid alone in its first stage
    // (Eq. 85) and the solid alone in the second (Eq. 88).
    std::vector<uint8_t> use_material_ =
        std::vector<uint8_t>(static_cast<size_t>(MaterialType::SIZE), 1);

    std::unique_ptr<NodeGroups> tied_;      // one unknown per group; may be null
    std::unique_ptr<NodeGroups> floating_;  // constant null vectors; may be null
};

/**
 * @brief Elasto-gravity potential solver.
 *
 * IMPORTANT: the gravity MATERIAL (MaterialGravity) is only the vacuum exterior
 * batch, but the gravity PHYSICS spans ALL elements. The Poisson operator, the
 * reference source rho0, and the wave-field source rho*s / (grad(chi)+u) are
 * assembled over every element of the mesh (solid, fluid and vacuum); in the
 * vacuum the density is zero, so only the Laplacian survives there. Nothing
 * here iterates the GravitySolver over a single material batch.
 *
 * Owns the gravitational perturbation potential phi, the reference potential
 * phi0, the reference pressure p0 and the reference gravity fields
 * g = -grad(phi0 + Psi) and H = grad(g), symmetrised (Elasto_Gravity.pdf Eqs. 74-79). phi,
 * phi0, p0 and g live on the mesh-level node numbering (g is the L2-projected,
 * hence continuous, nodal field); H stays element-wise.
 *
 * The reference field is produced by a dedicated stage (xfwd_grav0) that calls
 * solve_reference() and write_reference(); a coupled run calls read_reference()
 * to load it. initialize() only assembles the operators.
 */
class GravitySolver
{
public:
    GravitySolver() = default;

    void build(const Mesh *mesh_in,
               const MaterialDatabase *matdb_in,
               const SolverConfig &param_in);

    void initialize();

    // Assemble `rhs` across the ranks sharing each node, split so the interior
    // elements can be integrated while the exchange is in flight. GASI builds
    // the dynamic load itself and needs the same exchange the internal loads
    // use; it goes through the solver's halo rather than Mesh::synchronize()
    // because rhs is device memory under GPU_MODE.
    void rhs_send();
    void rhs_recv();

    // K_phi phi = rhs; `phi` is both the initial guess (when warm_start) and
    // the result. Returns the CG iteration count. rhs is non-const because the
    // Dirichlet far-field nodes are zeroed on it before the solve.
    int solve(View<Real,1> phi, View<Real,1> rhs, bool warm_start = true);

    // Reference potential and its derived gravity. This is NOT run by
    // initialize(): producing the reference field is a separate stage
    // (xfwd_grav0) whose result is saved to disk, and a coupled run (xgasi)
    // reads it back instead of recomputing it.
    void solve_reference();

    // Snapshot output, driven by the [snapshots] block of config.yaml exactly
    // like the mechanical solvers: SAVE_SNAP_AS_VTK picks .vtkhdf over .h5,
    // SNAPSHOT_HIGH_RESOLUTION picks the subdivided cells, and SNAPSHOT_FIELDS
    // selects what is written. Only the gravity field names below are written;
    // anything else in the list belongs to another solver and is skipped, so the
    // one shared list can drive every solver.
    //
    //   phi0, p0, phi, rho0, g_x, g_y, g_z, g_norm
    //
    // write_snapshot() is a no-op when the list names none of them.
    void write_snapshot(int it);
    void sync_snapshot();

    // true when `name` is one of the gravity fields listed above
    static bool has_snapshot_field(const std::string &name);

    // Gather `name` onto the element-wise buffer the writers take,
    // shape(mesh->nelmnts, NGLLEM). The nodal fields are gathered through conn.
    void assemble_global_field(const std::string &name, Real *glob_field) const;

    // Stage the reference field onto its h_ mirrors. A no-op without a GPU,
    // where the mirrors ARE the arrays. Anything that reads the reference field
    // from host code -- the HDF5 writer, the snapshot writer, the xfwd_grav0
    // text dump -- has to call this first, because phi0/p0/g_node/H are device
    // memory under GPU_MODE and dereferencing them on the host faults.
    void sync_reference_host() const;

    // Save / load the reference field (phi0, g, H, p0) to the single HDF5 file
    // "<base>.h5": HDF5File concatenates the local arrays of every rank along
    // axis 0, so all ranks call these collectively. The mesh partition must
    // match between the run that writes and the run that reads.
    void write_reference(const std::string &base) const;
    void read_reference(const std::string &base);

    // the transpose of solve_reference(): dJ/dg and dJ/dp0 (nodal, rank-local
    // partial sums, overwritten) -> the density kernel (mesh element order,
    // accumulated). All three are HOST arrays in both builds; the two Krylov
    // solves inside run on the device under GPU_MODE. See adjoint.cpp.
    void reference_adjoint(View<Real,2> lam_g, View<Real,1> lam_p0, View<Real,2> rho_kl);

    // The pressure stage of solve_reference() alone: p0 from the present g and
    // density. Returns whether both solves converged.
    bool solve_pressure();
    // Its transpose: dJ/dp0 (assembled across ranks) -> dJ/dg (rank-local partial
    // sums, accumulated) and the density kernel (accumulated), all HOST arrays.
    // Returns whether both solves converged.
    bool pressure_adjoint(View<const Real,1> lam_p0, View<Real,2> lam_g, View<Real,2> rho_kl);

    // reference file base name, from config.yaml [gravity].reference_file
    std::string reference_file() const { return reference_file_; }

    // accessors for the coupling kernels
    const Mesh &mesh() const { return *mesh_; }
    bool enabled() const { return enabled_; }
    Real four_pi_G() const { return four_pi_G_; }
    const Real *omega() const { return OMEGA_; }
    // g = -grad(phi0 + Psi), NODAL (continuous), shape(ndof,NDIM)
    View<const Real,2> gravity() const { return g_node; }
    View<const Real,4> gravity_gradient() const { return H; }
    View<const Real,1> reference_potential() const { return phi0; }
    // reference pressure p0, shape(ndof)
    View<const Real,1> pressure() const { return p0; }

    // reference density of every mesh element, shape(nspec_mesh,NGLLEM);
    // used by the GASI solver's force and dynamic-source kernels
    View<const Real,2> rho_elements() const { return rho_elem_; }

    // the CG iterations of the last solve, for monitoring
    int niter_last = 0;

    // dynamic potential and its load; the coupling assembles rhs and calls
    // solve(phi, rhs), shape(ndof)
    View<Real,1> phi, rhs;

    // ---- reference field -----------------------------------------------
    // Produced by solve_reference(), written and read by write/read_reference().
    // The kernels consume the DEVICE views below; the h_ mirrors are the packed
    // host copies the HDF5 layer reads and writes in place.
    //
    // phi0 and p0 are nodal, shape(ndof). g is NODAL too (continuous at shared
    // nodes); H is element-wise and derived from the nodal g, with the
    // device-padded trailing extent (NGLL3PAD on GPU, NGLLEM on CPU).
    View<Real,1> phi0;
    View<Real,1> p0;      // reference pressure, shape(ndof)
    View<Real,2> g_node;  // shape(ndof,NDIM)
    View<Real,4> H;       // shape(nspec,NDIM,NDIM,N), H(e,i,j,q) = H_ij, symmetric

    // Host mirrors, always packed to NGLLEM. With GPU_MODE off these ALIAS the
    // views above -- same memory, no copy -- so the IO path writes straight into
    // the solver's arrays. With GPU_MODE on they are separate host allocations
    // and the IO path syncs them with deep_copy.
    View<Real,1> h_phi0;
    View<Real,1> h_p0;
    View<Real,2> h_g_node;
    View<Real,4> h_H;     // shape(nspec,NDIM,NDIM,NGLLEM), never padded
    View<Real,1> h_phi;   // host mirror of the dynamic potential, for snapshots

    // Node coordinates the kernels read, shape(ndof,NDIM). mesh_->globcoord is
    // host memory; this is the device-side copy (an alias of it without a GPU).
    View<Real,2> d_globcoord;

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;
    // kept for the [snapshots] settings, which are read at write time
    const SolverConfig *param_ = nullptr;

    bool enabled_ = false;
    Real four_pi_G_ = 0.0;   // nondimensional
    Real OMEGA_[3] = {0.0, 0.0, 0.0}; // nondimensional
    Real tol_ = 1.0e-8;
    int maxiter_ = 500;
    std::string fixed_surface_ = "fixed_gravity";
    std::string reference_file_ = "gravity_field";

    int nspec_ = 0, ndof_ = 0;
    // print the CG residual history of the reference solves (WSEM_CG_VERBOSE=1)
    bool verbose_cg_ = (std::getenv("WSEM_CG_VERBOSE") != nullptr);

    std::unique_ptr<SpMatOpGravity> kptr_;

    // op x = b from host b and x, staged through the device under GPU_MODE
    // (reference_adjoint's potential solve); returns whether it converged
    bool solve_staged_(SpMatOpGravity &op, View<Real,1> b, View<Real,1> x);

    // ---- reference pressure, Elasto_Gravity.pdf Eqs. (82)-(90) -----------------
    // Built on first use, by solve_pressure() or pressure_adjoint(): a time loop on
    // a stored reference field never needs them.
    //
    // kf_ptr_ is the fluid's stiffness with natural boundaries, zero on the vacuum
    // and floating on every fluid system that does not touch it; ks_ptr_ the solid's,
    // zero on the vacuum and on the contacts of the fluid systems that touch it, tied
    // on the contacts of the other systems.
    void build_pressure_operators_();
    std::unique_ptr<SpMatOpGravity> kf_ptr_, ks_ptr_;
    // the nodes of each floating fluid system, and those of them off its contacts;
    // same numbering as ks_ptr_->tied_
    NodeGroups fluid_system_, fluid_interior_;
    int nfluid_sys_ = 0;       // fluid systems in all, and those without a
    int nfluid_float_ = 0;     // pressure-free boundary
    int niter_pressure_[2] = {0, 0};   // CG iterations of the last fluid, solid solve

    // halo for the scalar potential phi (mesh-level node numbering, ndim = 1);
    // shared nodes are assembled with it instead of Mesh::synchronize()
    std::unique_ptr<PhysicsHalo> halo_ptr_;

    // density of every element in mesh order, shape(nspec,N). rho_elem_ is the
    // device view the kernels take; h_rho_elem_ is its packed host mirror, which
    // the monopole initial guess reads in a plain host loop. Without a GPU they
    // are the same memory.
    View<Real,2> rho_elem_;
    View<Real,2> h_rho_elem_;

    // The steps of solve_reference(), in the order it calls them. Split out so
    // the driver reads as the sequence it is; each one owns a stage of
    // Elasto_Gravity.pdf Section 5 and communicates through the solver's own
    // fields (rhs, phi0, g_node, H, p0) rather than through arguments.
    void assemble_potential_load_();    // Eq. 74 load  -> rhs
    void monopole_initial_guess_();     // analytic seed -> phi0
    void project_gravity_();            // Eq. 78       -> g_node
    void compute_gravity_gradient_();   // Eq. 79       -> H
                                        // solve_pressure(): Eqs. 82-90 -> p0
    // load int rho0 g.grad(psi) dV over the elements of the given materials -> rhs
    void assemble_pressure_load_(const std::vector<uint8_t> &use);

    // ||rho0 g - grad(p0)|| / ||rho0 g|| over the elements of the given materials:
    // the misfit of the hydrostatic balance (82) in the fluid, the residual (91) of
    // the pressure-only approximation in the solid
    double hydrostatic_residual_(const std::vector<uint8_t> &use);

    // error of the trace of H against Poisson's equation, per region
    void report_gravity_trace_();

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
