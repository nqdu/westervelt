#include "solver/gravity/GravitySolver.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/spmat_blas.hpp"
#include "kernels/bc_impl.hpp"
#include "share/io/IO.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief Initialize the Poisson operator: node multiplicity (for parallel_dot),
 *        the exact SEM Jacobi diagonal and the Dirichlet far-field surface.
 */
void SpMatOpGravity::
initialize(const Mesh &mesh, const std::string &fixed_surface, PhysicsHalo *halo,
           const std::vector<int> &pinned_nodes)
{
    mesh_ = &mesh;
    fixed_surface_ = fixed_surface;
    halo_ptr_ = halo;
    has_fixed_ = (mesh.boundary_surfaces.find(fixed_surface_) != mesh.boundary_surfaces.end());

    nrows = mesh.ndof;
    ncols = mesh.ndof;
    is_symmetric_ = true;

    // inv_count removes the double counting of shared nodes in parallel_dot.
    // A node's multiplicity is the number of ranks and local elements that
    // touch it, which is what one assembly of a unit field gives.
    if(halo_ptr_ == nullptr) {
        mpi::abort("SpMatOpGravity::initialize: a PhysicsHalo is required; Adotx "
                   "assembles shared nodes with it so the exchange overlaps the "
                   "interior phase, which Mesh::synchronize() cannot do.\n");
    }
    std::vector<Real> temp(mesh.ndof, 1);
    mesh.synchronize(temp.data(), 1);
    for(int i = 0; i < mesh.ndof; i ++) {
        temp[i] = 1.0 / temp[i];
    }
    View<Real,1> h_inv(temp.data(), mesh.ndof);
    inv_count_ = pool_.addDevice<Real>("SpMatOpGravity/inv_count", mesh.ndof);
    detail::deep_copy(inv_count_, h_inv);

    // Make the pinned set globally consistent. `pinned_nodes` is built from the
    // faces or elements this rank owns, so a shared node can be listed on one
    // owner and not another: Adotx would then overwrite its row on one rank only
    // and the ranks would hold different values for the same dof, which breaks
    // CG. Marking, assembling the marks and rebuilding the list makes every owner
    // of a pinned node agree. This is one-time setup, so it assembles with the
    // blocking Mesh::synchronize() rather than the halo that Adotx's hot path
    // needs. The marks are staging only; the result lands in the pooled
    // fixed_nodes_ that Adotx reads.
    // host copy of the pinned set; fixed_nodes_ itself lives in device memory and
    // must not be indexed from the host loops below
    std::vector<int> fixed_host;
    {
        std::vector<Real> mark(mesh.ndof, 0.0);
        for(int n : pinned_nodes) {
            if(n >= 0 && n < mesh.ndof) mark[n] = 1.0;
        }
        mesh.synchronize(mark.data(), 1);

        std::vector<int> &list = fixed_host;
        for(int n = 0; n < mesh.ndof; n ++) {
            if(mark[n] > 0.0) list.push_back(n);
        }
        const int nfix = static_cast<int>(list.size());
        fixed_nodes_ = pool_.addDevice<int>("SpMatOpGravity/fixed_nodes",
                                            std::max(nfix, 1));
        fixed_nodes_ = View<int,1>(fixed_nodes_.data_handle(), nfix);
        if(nfix > 0) {
            detail::deep_copy(fixed_nodes_, View<const int,1>(list.data(), nfix));
        }
    }

    // Jacobi preconditioner diagonal: the exact SEM stiffness diagonal
    //   D_q = sum_p w_p J_p |grad psi_q(p)|^2   (+ Robin diagonal),
    // where psi_q is the tensor-product basis function of node q. For q=(ai,aj,ak)
    // the reference derivatives are d psi_q/d xi_a (p) = hprime(p_a, q_a) times
    // deltas on the other two axes, so only the three coordinate lines through q
    // contribute. Assembled on the host, summed across ranks, then inverted.
    {
        using namespace constants;
        const int NG = NGLL;
        const Real* hp = libgll::hprime.data();
        const Real* wg = libgll::wgll_elem.data();
        std::vector<Real> diag(mesh.ndof, 0.0);
        for(int e = 0; e < mesh.nelmnts; e ++) {
            if(!use_material_[mesh.elem_mat_type[e]]) continue;
            // infinite elements use the GRL radial basis and weights; jacomat is
            // already expressed w.r.t. the GRL radial coordinate by the mesher
            const bool inf = e < static_cast<int>(mesh.is_inf_elem.size())
                             && mesh.is_inf_elem[e] != 0;
            const Real* hp_z = inf ? libgrl::hprime.data()  : hp;
            const Real* w3d  = inf ? libgrl::wgrl_elem.data() : wg;
            for(int q = 0; q < NGLLEM; q ++) {
                const int ai = q%NG, aj = (q/NG)%NG, ak = q/(NG*NG);
                Real Dq = 0.0;

                // p = (i, aj, ak): a=0 for all i; at i=ai also a=1,a=2
                for(int i = 0; i < NG; i ++) {
                    const int p = (ak*NG + aj)*NG + i;
                    const Real wpJ = w3d[p]*mesh.jacodet(e,p);
                    Real gb[NDIM];
                    const Real f0 = hp[i*NG + ai];
                    for(int b = 0; b < NDIM; b ++) gb[b] = f0*mesh.jacomat(e,0,b,p);
                    if(i == ai) {
                        const Real f1 = hp[aj*NG + aj], f2 = hp_z[ak*NG + ak];
                        for(int b = 0; b < NDIM; b ++)
                            gb[b] += f1*mesh.jacomat(e,1,b,p) + f2*mesh.jacomat(e,2,b,p);
                    }
                    Real g2 = 0.0;
                    for(int b = 0; b < NDIM; b ++) g2 += gb[b]*gb[b];
                    Dq += wpJ*g2;
                }
                // p = (ai, j, ak), j != aj: a=1 only (node itself already counted)
                for(int j = 0; j < NG; j ++) {
                    if(j == aj) continue;
                    const int p = (ak*NG + j)*NG + ai;
                    const Real wpJ = w3d[p]*mesh.jacodet(e,p);
                    const Real f1 = hp[j*NG + aj];
                    Real g2 = 0.0;
                    for(int b = 0; b < NDIM; b ++) { const Real gb = f1*mesh.jacomat(e,1,b,p); g2 += gb*gb; }
                    Dq += wpJ*g2;
                }
                // p = (ai, aj, k), k != ak: a=2 only
                for(int k = 0; k < NG; k ++) {
                    if(k == ak) continue;
                    const int p = (k*NG + aj)*NG + ai;
                    const Real wpJ = w3d[p]*mesh.jacodet(e,p);
                    const Real f2 = hp_z[k*NG + ak];
                    Real g2 = 0.0;
                    for(int b = 0; b < NDIM; b ++) { const Real gb = f2*mesh.jacomat(e,2,b,p); g2 += gb*gb; }
                    Dq += wpJ*g2;
                }
                diag[mesh.conn(e,q)] += Dq;
            }
        }
        mesh.synchronize(diag.data(), 1);
        // Identity rows (Dirichlet far-field, or the nodes off the domain of the
        // pressure operators) have Jacobi diagonal 1; this also keeps
        // precondition() from dividing by zero.
        for(int i = 0; i < mesh.ndof; i ++) {
            diag[i] = (diag[i] > 0.0) ? 1.0 / diag[i] : 0.0;
        }
        for(int n : fixed_host) {
            diag[n] = 1.0;
        }
        View<Real,1> h_diag(diag.data(), mesh.ndof);
        inv_diag_ = pool_.addDevice<Real>("SpMatOpGravity/inv_diag", mesh.ndof);
        detail::deep_copy(inv_diag_, h_diag);
    }
}

void SpMatOpGravity::
precondition(View<const Real,1> r, View<Real,1> z) const
{
    // z_i = r_i / diag_i, with inv_diag_ holding the reciprocal. Runs once per
    // CG iteration on whichever memory space the vectors live in.
    kernels::spmat_hadamard(r, inv_diag_, z, gpu_mode_);
}

void SpMatOpGravity::
project(View<Real,1> b) const
{
    kernels::apply_dirichlet_zero(fixed_nodes_, View<Real,2>(b.data_handle(), nrows, 1),
                                  gpu::GPU_MODE);
    if(tied_) tied_->average(b);
    if(floating_) floating_->remove_mean(b);
}

void SpMatOpGravity::
set_tied(std::unique_ptr<NodeGroups> tied)
{
    tied_ = std::move(tied);
    if(!tied_->active()) return;

    // the common unknown of group k, in the direction e_k = 1 on its n_k nodes, has
    // the diagonal e_k.K e_k / e_k.e_k = the mean of K e_k over the group
    MemoryPool pool;
    auto e  = pool.addDevice<Real>("SpMatOpGravity/e", nrows);
    auto ke = pool.addDevice<Real>("SpMatOpGravity/ke", nrows);
    const int ng = tied_->ngroup();
    std::vector<double> val(ng), m, inv(ng, 0.0);
    detail::fill(e, 0.0, gpu::stream_compute);
    for(int k = 0; k < ng; k ++) {
        std::fill(val.begin(), val.end(), 0.0);
        val[k] = 1.0;
        tied_->assign(e, val);
        stiffness(e, ke);
        tied_->means(ke, m);
        if(m[k] > 0.0) inv[k] = 1.0 / m[k];
    }
    tied_->assign(inv_diag_, inv);
    gpu::sync_compute_stream();
}

void SpMatOpGravity::
set_floating(std::unique_ptr<NodeGroups> floating)
{
    floating_ = std::move(floating);
}

void GravitySolver::
build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
      const SolverConfig &param_in)
{
    mesh_ = mesh_in;
    mat_db_ = matdb_in;
    param_ = &param_in;
    nspec_ = mesh_->nelmnts;
    ndof_ = mesh_->ndof;

    enabled_ = param_in.GRAVITY_ENABLED;
    tol_ = param_in.GRAVITY_TOL;
    maxiter_ = param_in.GRAVITY_MAXITER;
    // CG on an n x n SPD system is exact in at most n iterations, so the cap
    // defaults to ndof. A non-positive config value means "use ndof".
    if(maxiter_ <= 0) {
        maxiter_ = mesh_->ndof;
    }
    fixed_surface_ = param_in.GRAVITY_FIXED_SURFACE;
    reference_file_ = param_in.GRAVITY_REFERENCE_FILE;

    // nondimensionalization (see .claude/AGENT.md section 4.7):
    //   v* = sqrt(M*/rho*),  L = SCALE_LENGTH, t* = L/v*
    //   G' = G rho*^2 L^2 / M*,  Omega' = Omega L / v*,  phi* = M*/rho*
    const MaterialScaling s = read_scaling_from_config();
    const Real rhostar = mat_db_->SCALE_RHO;
    const Real mstar = mat_db_->SCALE_MODULUS;
    const Real L = mesh_->SCALE_LENGTH;
    const Real Gnd = s.G * rhostar * rhostar * L * L / mstar;
    four_pi_G_ = 4.0 * M_PI * Gnd;
    const Real inv_vstar = std::sqrt(rhostar / mstar);
    for(int i = 0; i < 3; i ++) {
        OMEGA_[i] = param_in.OMEGA[i] * L * inv_vstar;
    }

    // Device allocation, exactly like the heat solver: dof-sized arrays are
    // 1-D, element-sized arrays carry the device-padded trailing extent
    // (NGLL3PAD = 128 on GPU, NGLLEM = 125 on CPU).
    int N = constants::NGLLEM;
    if(gpu::GPU_MODE) {
        N = gpu::NGLL3PAD;
    }

    phi0    = pool_.addDevice<Real>("GravitySolver/phi0", ndof_);
    phi      = pool_.addDevice<Real>("GravitySolver/phi", ndof_);
    rhs      = pool_.addDevice<Real>("GravitySolver/rhs", ndof_);
    detail::fill(phi0, 0.0);
    detail::fill(phi, 0.0);
    detail::fill(rhs, 0.0);

    rho_elem_ = pool_.addDevice<Real>("GravitySolver/rho_elem", nspec_, N);
    h_rho_elem_ = gpu::GPU_MODE
        ? pool_.addHost<Real>("GravitySolver/h_rho_elem", nspec_, constants::NGLLEM)
        : rho_elem_;
    g_node = pool_.addDevice<Real>("GravitySolver/g_node", ndof_, constants::NDIM);
    p0     = pool_.addDevice<Real>("GravitySolver/p0", ndof_);
    H = pool_.addDevice<Real>("GravitySolver/H", nspec_, constants::NDIM, constants::NDIM, N);
    detail::fill(g_node, 0.0);
    detail::fill(p0, 0.0);
    detail::fill(H, 0.0);

    // Host mirrors of the reference field, always packed to NGLLEM: HDF5 only
    // sees host memory, and the file layout is unpadded. Without a GPU the
    // device views already ARE host memory and already carry NGLLEM, so alias
    // them and the IO path reads and writes the solver's arrays in place.
    if(gpu::GPU_MODE) {
        h_phi0   = pool_.addHost<Real>("GravitySolver/h_phi0", ndof_);
        h_p0     = pool_.addHost<Real>("GravitySolver/h_p0", ndof_);
        h_g_node = pool_.addHost<Real>("GravitySolver/h_g_node", ndof_, constants::NDIM);
        h_H      = pool_.addHost<Real>("GravitySolver/h_H", nspec_, constants::NDIM,
                                        constants::NDIM, constants::NGLLEM);
        h_phi    = pool_.addHost<Real>("GravitySolver/h_phi", ndof_);
        detail::fill(h_phi, 0.0);
        detail::fill(h_phi0, 0.0);
        detail::fill(h_p0, 0.0);
        detail::fill(h_g_node, 0.0);
        detail::fill(h_H, 0.0);
    }
    else {
        // same memory as the device views, which were just zeroed
        h_phi0   = phi0;
        h_p0     = p0;
        h_g_node = g_node;
        h_H      = H;
        h_phi    = phi;
    }

    // Node coordinates for the kernels. mesh_->globcoord is host memory, so
    // without a GPU this aliases it and costs nothing.
    if(gpu::GPU_MODE) {
        d_globcoord = pool_.addDevice<Real>("GravitySolver/globcoord",
                                            ndof_, constants::NDIM);
        detail::deep_copy(d_globcoord, mesh_->globcoord);
    }
    else {
        d_globcoord = mesh_->globcoord;
    }
}

void GravitySolver::
initialize()
{
    if(!enabled_) return;

    // density of every element in mesh order, rho = 0 for vacuum gravity
    // elements. assemble_global_property writes a packed (NGLLEM) host array, so
    // it fills the host mirror directly; with a GPU that is then pushed to the
    // padded device array, and without one it already IS the device array.
    mat_db_->assemble_global_property("rho", *mesh_, h_rho_elem_.data_handle());
    if(gpu::GPU_MODE) detail::deep_copy2D(rho_elem_, h_rho_elem_);

    // Scalar halo for phi: the field lives on the mesh-level node numbering, so
    // the neighbour indices in mesh.nbr_indices are already local and no
    // global-to-local map is needed (build accepts a null ig2local).
    halo_ptr_ = std::make_unique<PhysicsHalo>();
    halo_ptr_->build(1, mesh_->num_nbrs, nullptr,
                     mesh_->nbr_ranks.data(),
                     mesh_->nbr_ptr.data(),
                     mesh_->nbr_indices.data());

    kptr_ = std::make_unique<SpMatOpGravity>();

    // Dirichlet far-field nodes: the mesh-level nodes of the outer surface. The
    // potential operator pins them (identity rows) so K_phi is well posed and
    // the reference/dynamic potential is zero at the outer boundary.
    std::vector<int> fixed_nodes;
    if(mesh_->boundary_surfaces.find(fixed_surface_) != mesh_->boundary_surfaces.end()) {
        const auto &bd = mesh_->boundary_surfaces.at(fixed_surface_);
        for(int iface = 0; iface < bd.nfaces; iface ++) {
            const int ielem = bd.face_ielem(iface);
            for(int g2 = 0; g2 < constants::NGLLSF; g2 ++) {
                fixed_nodes.push_back(mesh_->conn(ielem, bd.gll_nodes(iface, g2)));
            }
        }
        std::sort(fixed_nodes.begin(), fixed_nodes.end());
        fixed_nodes.erase(std::unique(fixed_nodes.begin(), fixed_nodes.end()),
                          fixed_nodes.end());
    }
    kptr_->initialize(*mesh_, fixed_surface_, halo_ptr_.get(), fixed_nodes);

    // The reference field is NOT solved here: it is produced by the dedicated
    // reference stage (xfwd_grav0) and read back with read_reference().
}

/**
 * @brief The operators of the two-stage reference pressure, Eqs. (82)-(90).
 *
 * Three facts about the mesh decide them, all found by region and node sharing, so
 * they are exact and do not depend on the partition:
 *
 *   - which nodes belong to a vacuum (MaterialType::GRAVITY) element. A material node
 *     among them lies on the pressure-free exterior: p0 = 0;
 *   - the connected systems of the fluid. The pressure in one that touches the vacuum
 *     is fixed by it. In any other, hydrostatic balance gives the pressure up to one
 *     constant (85), so its stage-1 problem is pure Neumann (a floating group), and
 *     the solid stage carries that constant as a single unknown on all the contact
 *     nodes of the system (86)-(87) (a tied group): an outer core has one offset for
 *     both of its boundaries;
 *   - the connected parts of the body. One that touches no vacuum has no pressure
 *     reference at all, and p0 is defined only up to a constant there (a floating
 *     group of the solid stage). Only grad(p0) enters the wave equations.
 *
 * Any non-fluid, non-vacuum material counts as solid.
 */
void GravitySolver::
build_pressure_operators_()
{
    using namespace constants;
    if(kf_ptr_) return;

    const int nmat = static_cast<int>(MaterialType::SIZE);
    const int iflu = static_cast<int>(MaterialType::FLUID);
    const int ivac = static_cast<int>(MaterialType::GRAVITY);
    std::vector<uint8_t> use_fluid(nmat, 0), use_solid(nmat, 1), use_body(nmat, 1);
    use_fluid[iflu] = 1;
    use_solid[iflu] = use_solid[ivac] = 0;
    use_body[ivac] = 0;

    // which nodes touch the vacuum and the solid, on any rank
    std::vector<Real> in_vac(ndof_, 0.0), in_sol(ndof_, 0.0);
    for(int e = 0; e < nspec_; e ++) {
        const int m = mesh_->elem_mat_type[e];
        if(m == iflu) continue;
        std::vector<Real> &mark = (m == ivac) ? in_vac : in_sol;
        for(int q = 0; q < NGLLEM; q ++) mark[mesh_->conn(e, q)] = 1.0;
    }
    mesh_->synchronize(in_vac.data(), 1);
    mesh_->synchronize(in_sol.data(), 1);

    // the components of `use` that touch no vacuum, renumbered 0..n-1: label[n] is
    // that number, or -1; returns (n, number of components)
    auto floating_parts = [&](const std::vector<uint8_t> &use, std::vector<int> &all,
                              std::vector<int> &label) {
        const int ncomp = label_components(*mesh_, use, all);
        std::vector<int> touch(ncomp, 0);
        for(int n = 0; n < ndof_; n ++) if(all[n] >= 0 && in_vac[n] > 0) touch[all[n]] = 1;
        if(ncomp > 0) mpi::max_all(touch.data(), touch.data(), ncomp);
        int nfloat = 0;
        std::vector<int> num(ncomp, -1);
        for(int k = 0; k < ncomp; k ++) if(!touch[k]) num[k] = nfloat ++;
        label.assign(ndof_, -1);
        for(int n = 0; n < ndof_; n ++) if(all[n] >= 0) label[n] = num[all[n]];
        return std::pair<int,int>(nfloat, ncomp);
    };

    std::vector<int> fluid, fluid_float;       // fluid system of a node
    std::tie(nfluid_float_, nfluid_sys_) = floating_parts(use_fluid, fluid, fluid_float);
    std::vector<int> body, body_float;         // part of the body of a node
    const auto [nbody_float, nbody] = floating_parts(use_body, body, body_float);

    std::vector<int> contact(ndof_, -1), interior(ndof_, -1), solid_float(ndof_, -1);
    std::vector<int> fix_f, fix_s;
    for(int n = 0; n < ndof_; n ++) {
        const bool sol = in_sol[n] > 0, vac = in_vac[n] > 0;
        if(sol) { contact[n] = fluid_float[n]; solid_float[n] = body_float[n]; }
        else    { interior[n] = fluid_float[n]; }
        if(fluid[n] < 0 || vac) fix_f.push_back(n);
        // off the solid, on the free surface, or on a fluid whose pressure is known
        if(!sol || vac || (fluid[n] >= 0 && fluid_float[n] < 0)) fix_s.push_back(n);
    }
    fluid_system_.build(*mesh_, fluid_float, nfluid_float_);
    fluid_interior_.build(*mesh_, interior, nfluid_float_);

    auto groups = [&](const std::vector<int> &label, int ng) {
        auto g = std::make_unique<NodeGroups>();
        g->build(*mesh_, label, ng);
        return g;
    };
    kf_ptr_ = std::make_unique<SpMatOpGravity>();
    kf_ptr_->use_material_ = use_fluid;
    kf_ptr_->initialize(*mesh_, "__pressure_no_fixed__", halo_ptr_.get(), fix_f);
    kf_ptr_->set_floating(groups(fluid_float, nfluid_float_));

    ks_ptr_ = std::make_unique<SpMatOpGravity>();
    ks_ptr_->use_material_ = use_solid;
    ks_ptr_->initialize(*mesh_, "__pressure_no_fixed__", halo_ptr_.get(), fix_s);
    ks_ptr_->set_tied(groups(contact, nfluid_float_));
    ks_ptr_->set_floating(groups(solid_float, nbody_float));

    if(mpi::rank() == 0) {
        fmt::print("GravitySolver: reference pressure: {} fluid system(s), {} with an "
                   "unknown offset\n", nfluid_sys_, nfluid_float_);
        if(nbody_float > 0) {
            fmt::print("GravitySolver: WARNING {} of {} connected part(s) of the body "
                       "touch no vacuum, so there is no pressure-free surface: the "
                       "reference pressure there is defined only up to a constant\n",
                       nbody_float, nbody);
        }
    }
}

} // namespace WaveSem3D
