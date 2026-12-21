#include "solver/heat/HeatSolver.hpp"
#include "share/gpu/gpu.hpp"
#include "kernels/heat_eq.hpp"
#include "kernels/spmat_blas.hpp"
#include "kernels/utils.hpp"
#include "kernels/sources.hpp"
#include "kernels/seismograms.hpp"

namespace WaveSem3D
{

void accumulate_heat_stiffness(
    const Mesh &mesh,
    const MaterialDatabase &db,
    const uint8_t *enable_phys,
    View<const Real,1> temperature,
    View<Real,1> force,
    int iphase,
    bool gpu_mode
) {
    int nphys = static_cast<int>(MaterialType::SIZE);
    auto mat_heat = db.heat();

    // enable_phys selects which mechanical regions the heat operator acts on:
    // every one of them for a plain heat run or TASI coupling, a single one when
    // heat is used to smooth just that material
    for(int iph = 0; iph < nphys; iph++) {
        if(enable_phys[iph] == 0) {
            continue;
        }
        const auto &batch = mesh.material_batches[iph];
        int istart = batch.start_index;
        int nspec_used = batch.cnt_reg_mpi + batch.cnt_pml_mpi;
        if(iphase == 1) {
            istart += nspec_used;
            nspec_used = batch.cnt_reg_inner + batch.cnt_pml_inner;
        }
        if(nspec_used == 0) {
            continue;
        }
        // call kernel to update temperature field for this physics type
        kernels::compute_forces_heat(
            temperature,
            mesh.d_conn,
            mesh.d_jacodet,
            mesh.d_jacomat,
            mat_heat->d_xkappa_T,
            mat_heat->d_xkappa_T_off, // empty unless the smoother set it
            istart,nspec_used,
            force,gpu_mode
        );
    }
}

void HeatSolver::compute_forces(Real t, bool send_stage)
{
    accumulate_heat_stiffness(
        *mesh_,
        *mat_db_,
        enable_phys.data(),
        theta,
        force_,
        send_stage ? 0 : 1,
        gpu::GPU_MODE
    );

    // heat loads, on the same side of the equation as -K*theta now that the kernel
    // carries the minus. Added at the send stage so the halo assembles them along
    // with the stiffness, exactly as ElasticSolver::compute_forces does.
    if(send_stage) {
        this -> add_external_loads(t, force_);
    }
}

/**
 * @brief accumulate the external heat loads at time t into `field`
 *
 * The Neumann flux and the point sources -- everything on the right of
 * C theta. + K theta = F. Split out so the implicit schemes, which need F at
 * their own sample time rather than at the stiffness's, can ask for it directly.
 *
 * @param t     current time
 * @param field accumulated, shape(ndof)
 */
void HeatSolver::add_external_loads(Real t, View<Real,1> field)
{
    if(bc_ptr_) {
        View<Real,2> field_2d(field.data_handle(), ndof, 1);
        bc_ptr_->apply_neumann(field_2d, conn);
    }
    add_source_terms_(field, t);
}

void HeatSolver::exchange_send(View<Real,1> field)
{
    if(!halo_ptr_) return;
    View<Real,2> field_2d(field.data_handle(), field.extent(0), 1);
    halo_ptr_->async_send(field_2d);
}

void HeatSolver::exchange_recv(View<Real,1> field)
{
    if(!halo_ptr_) return;
    View<Real,2> field_2d(field.data_handle(), field.extent(0), 1);
    halo_ptr_->async_update(field_2d);
}

void SpMatOpHeat::exchange_send(View<Real,1> field) const
{
    if(halo_ptr == nullptr) return;
    View<Real,2> field_2d(field.data_handle(), field.extent(0), 1);
    halo_ptr->async_send(field_2d);
}

void SpMatOpHeat::exchange_recv(View<Real,1> field) const
{
    if(halo_ptr == nullptr) return;
    View<Real,2> field_2d(field.data_handle(), field.extent(0), 1);
    halo_ptr->async_update(field_2d);
}

void HeatSolver::iterate_time(int it,bool interp_seismograms) 
{
    auto theta_2d = View<Real,2>(theta.data_handle(), ndof, 1);
    if(bc_ptr_) {
        bc_ptr_->read();
        bc_ptr_->apply_fixed(theta_2d, conn);
        bc_ptr_->apply_dirichlet(theta_2d, conn, 0);
    }

    // set force to 0
    detail::fill(force_, 0.0, gpu::stream_compute);

    // -K*theta plus the heat loads, MPI boundary first so the exchange overlaps the
    // inner batch. force_ is the full right-hand side afterwards, no rescale needed.
    //
    // NOTE the source time is absolute, t0 + it*dt, as in ElasticSolver: the stf
    // table is indexed by (t - t0)/dt, so passing it*dt would start sampling the
    // wavelet at t = 0 -- its peak -- and throw away the whole rising limb.
    const Real t_src = t0_ + it * dt_;
    this -> compute_forces(t_src, true);
    this -> exchange_send(force_);
    this -> compute_forces(t_src, false);
    this -> exchange_recv(force_);

    // theta <- theta + dt * C^-1 (F - K theta), forward Euler on heat.pdf (38) without the coupling
    kernels::spmat_scal(dt_, force_, gpu::GPU_MODE);
    kernels::apply_massinv(
        force_,
        rmassinv_,
        gpu::GPU_MODE
    );

    // update temperature field
    kernels::spmat_axpy(1.0,force_,theta,gpu::GPU_MODE);
    if(bc_ptr_) {
        bc_ptr_->apply_fixed(theta_2d, conn);
        bc_ptr_->apply_dirichlet(theta_2d, conn, 0);
    }
    if(interp_seismograms) {
        compute_seismograms(it);
    }
}

void HeatSolver::compute_seismograms(int it)
{
    if(nrecvs <= 0 || seismo_theta.extent(0) == 0) return;

    kernels::compute_seismogram_dof(
        it,
        View<Real,2>(theta.data_handle(), ndof, 1),
        conn,
        recv_elemnts,
        recv_terms,
        seismo_theta,
        gpu::GPU_MODE
    );
}

void HeatSolver::add_source_terms_(View<Real,1> field, Real t)
{
    // the adjoint run is driven by the temperature adjoint sources at the
    // receivers, on the same time axis as the forward table
    if(SIMU_TYPE == 'A') {
        if(nrecvs <= 0) return;
        kernels::add_adjoint_source(
            View<Real,2>(field.data_handle(), ndof, 1),
            conn, recv_elemnts, recv_terms, stf_adj,
            t, t0_, dt_, nstep, 0, gpu::GPU_MODE);
        return;
    }
    if(nevts <= 0) return;

    kernels::add_forward_source(
        View<Real,2>(field.data_handle(), ndof, 1),
        conn,
        evts_elemnts,
        evts_terms,
        stf_func,
        t, t0_, dt_, nstep, 0,   // the whole table, from sample 0
        gpu::GPU_MODE
    );
}

void SpMatOpHeat::Adotx(View<const Real,1> x, View<Real,1> y) const {
    // A = M + dt/2 * K, where K is assembled as a positive heat stiffness.
    detail::fill(y, 0.0, gpu::stream_compute);

    // same two-batch shape as HeatSolver::compute_forces, but on the operator's own
    // input/output rather than theta/force_
    accumulate_heat_stiffness(*mesh_, *db_, enable_phys_, x, y, 0, gpu::GPU_MODE);
    this -> exchange_send(y);
    accumulate_heat_stiffness(*mesh_, *db_, enable_phys_, x, y, 1, gpu::GPU_MODE);
    this -> exchange_recv(y);
    // y holds -K x, so the negative scale rebuilds +dt/2 K x for A = C + dt/2 K
    kernels::spmat_scal(-dt_/2.0, y, gpu::GPU_MODE);

    detail::deep_copy(mass_workspace_, x, gpu::stream_compute);
    kernels::apply_massinv(mass_workspace_, rmass_, gpu::GPU_MODE);
    kernels::spmat_axpy(1.0, mass_workspace_, y, gpu::GPU_MODE);

    if(bc_ptr_) {
        bc_ptr_->apply_identity(
            View<const Real,2>(x.data_handle(), ncols, 1),
            View<Real,2>(y.data_handle(), nrows, 1)
        );
    }
}

void HeatSolver::iterate_time_cn(int it,bool interp_seismograms) 
{
    auto theta_2d = View<Real,2>(theta.data_handle(), ndof, 1);
    if(bc_ptr_) {
        bc_ptr_->read();
        bc_ptr_->apply_fixed(theta_2d, conn);
        bc_ptr_->apply_dirichlet(theta_2d, conn, 0);
    }

    // Crank-Nicolson: (M + dt/2 K) theta_{n+1} = (M - dt/2 K) theta_n.
    detail::deep_copy(rhs_, theta, gpu::stream_compute);
    kernels::apply_massinv(rhs_, rmass_, gpu::GPU_MODE);

    // Crank-Nicolson needs the stiffness on its own -- its loads are sampled at
    // t_{n+1/2}, not at t_n -- so this goes through accumulate_heat_stiffness
    // rather than compute_forces(), which would fold in the loads at the wrong time.
    detail::fill(force_, 0.0, gpu::stream_compute);
    accumulate_heat_stiffness(*mesh_, *mat_db_, enable_phys.data(),
                             theta, force_, 0, gpu::GPU_MODE);
    this -> exchange_send(force_);
    accumulate_heat_stiffness(*mesh_, *mat_db_, enable_phys.data(),
                             theta, force_, 1, gpu::GPU_MODE);
    this -> exchange_recv(force_);

    // force_ holds -K theta_n, so this is rhs_ += -dt/2 K theta_n
    kernels::spmat_axpy(dt_/2.0, force_, rhs_, gpu::GPU_MODE);
    // The heat loads, sampled at t_{n+1/2}. They come out of a point-source
    // scatter and a face integral, so each rank holds only a PARTIAL sum at a
    // shared dof and they must be assembled -- a source sitting on a partition
    // boundary would otherwise leave theta with different values at the same
    // physical dof on the two ranks, and CG assumes a consistent vector.
    // (The explicit step gets this for free: compute_forces() adds the loads at
    // the send stage, inside the stiffness exchange.)
    detail::fill(force_, 0.0, gpu::stream_compute);
    this -> add_external_loads(t0_ + (it + 0.5) * dt_, force_);  // t_{n+1/2}, absolute
    this -> exchange_send(force_);
    this -> exchange_recv(force_);
    kernels::spmat_axpy(dt_, force_, rhs_, gpu::GPU_MODE);
    if(bc_ptr_) {
        auto rhs_2d = View<Real,2>(rhs_.data_handle(), ndof, 1);
        bc_ptr_->apply_fixed(rhs_2d, conn);
        bc_ptr_->apply_dirichlet(rhs_2d, conn, 0);
    }

    cg_iters_last = spmat_ptr_->cg(rhs_, theta, 1e-6, 1000, false);
    if(bc_ptr_) {
        bc_ptr_->apply_fixed(theta_2d, conn);
        bc_ptr_->apply_dirichlet(theta_2d, conn, 0);
    }
    if(interp_seismograms) {
        compute_seismograms(it);
    }
}

} // namespace WaveSem3D