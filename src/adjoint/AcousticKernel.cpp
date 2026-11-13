#include "adjoint/AcousticKernel.hpp"
#include "share/io/IO.hpp"
#include "database/attenuation_table.hpp"
#include "kernels/adjoint_ops.hpp"
#include "kernels/frechet_ac.hpp"
#include "kernels/spmat_blas.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

AcousticKernel::AcousticKernel(AcousticSolver &b_in, AcousticSolver &a_in, const Mesh &mesh,
                               const MaterialFluid &mat_in)
    : b(b_in), a(a_in), mat(mat_in), mesh_(mesh)
{
    nspec_ = b.nspec;
    offset_ = mesh.elem_offset[static_cast<int>(MaterialType::FLUID)];
    att_ = mat.ATTENUATION;
    nsls_ = att_ ? mat.nsls_att : 0;
    dt_ = a.dt_;
}

void AcousticKernel::allocate()
{
    using namespace constants;
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
    const auto s = gpu::stream_compute;

    auto add2 = [&](const char *name) {
        auto v = pool_.addDevice<Real>(name, nspec_, N);
        detail::fill(v, 0, s);
        return v;
    };
    rho_kl_ = add2("rho_kl");
    kappa_kl_ = add2("kappa_kl");
    hess_kl_ = add2("hess_kl");
    a_grad = pool_.addDevice<Real>("a_grad", nspec_, NDIM, N);
    detail::fill(a_grad, 0, s);

    if(att_) {
        // the factors below and the kappa kernel hold Q^-1 fixed, which is the
        // constant-Q parametrisation; a power-law fluid's kernels are with respect
        // to kappa0, rho, alpha0 (Westervelt.pdf (63)-(84)) and do not exist yet
        if(mat.att_model == FluidAttModel::POWER_LAW) {
            throw std::runtime_error(
                "AcousticKernel error: kernels for a power-law fluid "
                "(materials.attenuation.fluid.model: power_law) are not implemented");
        }
        Qk_kl_ = add2("Qk_kl");

        // the fluid's factors fit the compliance, hence is_modulus = false, as in
        // MaterialFluid::compute_att_model()
        auto h_sk = pool_.addHost<Real>("h_scale_kappa_dqi", nspec_, NGLLEM);
        auto h_dk = pool_.addHost<Real>("h_Dfac_k_dqi", nspec_, nsls_, NGLLEM);
        set_sls_model_dqi(mat.tau_ref_sls.data(), mat.w_sls.data(), nsls_,
                          mat.f_ref_att, mat.fmin_att, mat.fmax_att,
                          View<const Real,2>(mat.xQkinv.data_handle(), nspec_, NGLLEM),
                          h_sk.data_handle(), h_dk.data_handle(), false);
        scale_kappa_dqi_ = pool_.addDevice<Real>("scale_kappa_dqi", nspec_, N);
        Dfac_k_dqi_ = pool_.addDevice<Real>("Dfac_k_dqi", nspec_, nsls_, N);
        detail::fill(scale_kappa_dqi_, 0); detail::fill(Dfac_k_dqi_, 0);
        detail::deep_copy2D(scale_kappa_dqi_, h_sk);
        detail::deep_copy2D(Dfac_k_dqi_, h_dk);
    }

    if(need_grad_) {
        b_ds = pool_.addDevice<Real>("b_ds", nspec_, NDIM, NDIM, N);
        a_ds = pool_.addDevice<Real>("a_ds", nspec_, NDIM, NDIM, N);
        a_displ = pool_.addDevice<Real>("a_displ", nspec_, NDIM, N);
        detail::fill(b_ds, 0, s);
        detail::fill(a_ds, 0, s);
        detail::fill(a_displ, 0, s);

        // the adjoint field starts from rest, and so does psi
        const int ndof = b.ndof;
        psi = pool_.addDevice<Real>("psi", ndof);
        dpsi_ = pool_.addDevice<Real>("dpsi", ndof);
        mu_prev_ = pool_.addDevice<Real>("mu_prev", ndof);
        detail::fill(psi, 0, s);
        detail::fill(dpsi_, 0, s);
        detail::fill(mu_prev_, 0, s);
    }
}

/**
 * @brief psi = int int mu dt dt, for the boundary kernel only
 *
 * Average acceleration, from rest at the first adjoint step:
 * psi_{n+1} = psi_n + dt psi._n + dt^2/4 (mu_n + mu_{n+1}),
 * psi._{n+1} = psi._n + dt/2 (mu_n + mu_{n+1}). Called at every adjoint step, so the
 * integral has no gaps whatever adjoint.save_state is.
 */
void AcousticKernel::observe_step()
{
    if(!need_grad_) return;
    const bool gpu = gpu::GPU_MODE;
    const double h = dt_, h2 = 0.25 * dt_ * dt_;
    kernels::spmat_axpy(h, dpsi_, psi, gpu);
    kernels::spmat_axpy(h2, mu_prev_, psi, gpu);
    kernels::spmat_axpy(h2, a.chi, psi, gpu);
    kernels::spmat_axpy(0.5 * h, mu_prev_, dpsi_, gpu);
    kernels::spmat_axpy(0.5 * h, a.chi, dpsi_, gpu);
    detail::deep_copy(mu_prev_, a.chi, gpu::stream_compute);
}

void AcousticKernel::prepare_step()
{
    // the reconstruction restores chi only (or steps without the PML), so its
    // element-wise displacement is recomputed; for SIMU_TYPE 'C' compute_displ()
    // skips the PML and has no side effects. The adjoint one is taken from the
    // stepped mu, without the PML (whose kernels are zeroed anyway): the 'A' run's own
    // displ is the one of its last force evaluation, an rk stage node rather than the
    // end of the step, and recomputing it through compute_displ() would advance its
    // PML memory variables a second time.
    b.compute_displ();
    a.compute_grad_elem(a.chi, a_grad);

    if(need_grad_) {
        a.compute_grad_elem(psi, a_displ);
        kernels::compute_displ_grad_elem(b.displ, mesh_.d_jacomat, offset_, b_ds, gpu::GPU_MODE);
        kernels::compute_displ_grad_elem(a_displ, mesh_.d_jacomat, offset_, a_ds, gpu::GPU_MODE);
    }
}

void AcousticKernel::accumulate(Real w)
{
    const bool gpu = gpu::GPU_MODE;
    // compute_rho_kl_ac() adds -w rho u . a: K_rho is + int rho u . a_grad dt
    kernels::compute_rho_kl_ac(-w, b.displ, a_grad, mat.d_xrho, rho_kl_, gpu);
    kernels::compute_hess_kl_ac(w, a_grad, a_grad, hess_kl_, gpu);

    // K_kappa: kappa^-1 chi.. mu, the forward chi.. restored with chi in every save
    // mode. The attenuating form keeps kappa^-1 chi mu.., whose memory variables are
    // the 'A' run's own (those of mu..)
    if(!att_) {
        kernels::compute_noatt_kl_ac(w, b.ddchi, a.chi, b.conn, mat.d_xkappa, kappa_kl_, gpu);
    }
    else {
        kernels::compute_att_kl_ac(w, nsls_, b.chi, a.ddchi, a.att_ddchi, b.conn,
            mat.d_xkappa, mat.d_scale_kappa, scale_kappa_dqi_, mat.d_Dfactor_k, Dfac_k_dqi_,
            kappa_kl_, Qk_kl_, gpu);
    }
}

void AcousticKernel::finalize(const Mesh &mesh, Real scale)
{
    using constants::NGLLEM;
    gpu::sync_compute_stream();

    // compute_*_kl_ac() accumulate -kappa^-1 chi.. mu (chi mu.. with attenuation) into
    // kappa_kl: K_kappa is the
    // opposite. Their Q^-1 kernel already has the sign of K_Q (dM/dQ^-1 enters
    // through the factors' derivatives, not as -M).
    auto to_host2 = [&](const char *name, View<Real,2> d, Real sgn) {
        if(d.size() == 0) return View<Real,2>();
        auto h = pool_.addHost<Real>(name, nspec_, NGLLEM);
        detail::deep_copy2D(h, d);
        for(int ispec = 0; ispec < nspec_; ispec ++) {
            const bool abs = mesh.is_abs[ispec + offset_] != 0;
            for(int q = 0; q < NGLLEM; q ++) h(ispec,q) = abs ? Real(0) : sgn * h(ispec,q) * scale;
        }
        return h;
    };
    h_rho_kl_ = to_host2("h_rho_kl", rho_kl_, 1);
    h_kappa_kl_ = to_host2("h_kappa_kl", kappa_kl_, -1);
    h_Qk_kl_ = to_host2("h_Qk_kl", Qk_kl_, 1);
    h_hess_kl_ = to_host2("h_hess_kl", hess_kl_, 1);
}

void AcousticKernel::write(HDF5File &fs) const
{
    using constants::NGLLEM;
    const std::string group_name = IO::material_group(MaterialType::FLUID);
    fs.create_group(group_name.c_str());

    const bool ATTENUATION = att_;
    fs.put_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    int nelmnts = nspec_;
    fs.put_var(group_name + "nelmnts", &nelmnts, {1});

    fs.put_var(group_name + "rho", h_rho_kl_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "kappa", h_kappa_kl_.data_handle(), {nspec_, NGLLEM});
    if(att_) fs.put_var(group_name + "Qkappa", h_Qk_kl_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "hess", h_hess_kl_.data_handle(), {nspec_, NGLLEM});
}

} // namespace WaveSem3D
