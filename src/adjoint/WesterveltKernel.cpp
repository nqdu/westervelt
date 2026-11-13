#include "adjoint/WesterveltKernel.hpp"
#include "kernels/frechet_ac.hpp"
#include "kernels/westervelt.hpp"
#include "database/attenuation_table.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

WesterveltKernel::WesterveltKernel(WesterveltSolver &b, WesterveltSolver &a, const Mesh &mesh,
                                   const MaterialFluid &mat)
    : b_(b), a_(a), mat_(mat)
{
    if(mat.ATTENUATION && mat.att_model != FluidAttModel::POWER_LAW) {
        mpi::abort("xwestervelt --adjoint: kernels of a constant-Q fluid are not implemented "
                   "for the Westervelt solver (power-law and lossless fluids are)\n");
    }
    power_law_ = mat.ATTENUATION;
    nsls_ = power_law_ ? mat.nsls_att : 0;
    nspec_ = b.acsol->nspec;
    offset_ = mesh.elem_offset[static_cast<int>(MaterialType::FLUID)];
    fac_ = b.nonlinear_scale();
}

void WesterveltKernel::allocate()
{
    using namespace constants;
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
    const auto s = gpu::stream_compute;
    auto add2 = [&](const char *name) {
        auto v = pool_.addDevice<Real>(name, nspec_, N);
        detail::fill(v, 0, s);
        return v;
    };
    rho_kl_ = add2("wv_rho_kl");
    i0_kl_ = add2("wv_i0_kl");
    ibeta_kl_ = add2("wv_ibeta_kl");
    hess_kl_ = add2("wv_hess_kl");
    a_grad_ = pool_.addDevice<Real>("wv_a_grad", nspec_, NDIM, N);
    detail::fill(a_grad_, 0, s);

    if(power_law_) {
        eps_kl_ = add2("wv_eps_kl");
        auto h_s = pool_.addHost<Real>("h_wv_scale_deps", nspec_, NGLLEM);
        auto h_d = pool_.addHost<Real>("h_wv_Dfac_deps", nspec_, nsls_, NGLLEM);
        set_powerlaw_model_dm(mat_.tau_ref_sls.data(), mat_.w_sls.data(), nsls_,
            mat_.f_ref_att, mat_.fmin_att, mat_.fmax_att, mat_.y0_att,
            View<const Real,2>(mat_.xalpha0.data_handle(), nspec_, NGLLEM),
            View<const Real,2>(mat_.xrho.data_handle(), nspec_, NGLLEM),
            View<const Real,2>(mat_.xkappa.data_handle(), nspec_, NGLLEM),
            PowerLawParam::LN_ALPHA0, h_s.data_handle(), h_d.data_handle());
        scale_deps_ = pool_.addDevice<Real>("wv_scale_deps", nspec_, N);
        Dfac_deps_ = pool_.addDevice<Real>("wv_Dfac_deps", nspec_, nsls_, N);
        detail::fill(scale_deps_, 0); detail::fill(Dfac_deps_, 0);
        detail::deep_copy2D(scale_deps_, h_s);
        detail::deep_copy2D(Dfac_deps_, h_d);
    }
}

void WesterveltKernel::prepare_step()
{
    // as AcousticKernel: the reconstruction's displ = grad(p)/rho recomputed (no PML,
    // no side effect for 'C'), the adjoint's grad(lambda)/rho from its stepped chi
    b_.acsol->compute_displ();
    a_.acsol->compute_grad_elem(a_.acsol->chi, a_grad_);
}

void WesterveltKernel::accumulate(Real w)
{
    const bool gpu = gpu::GPU_MODE;
    AcousticSolver &b = *b_.acsol, &a = *a_.acsol;

    // compute_rho_kl_ac() adds -w rho u . v; with -w it is + int rho (grad p/rho).(grad lambda/rho)
    kernels::compute_rho_kl_ac(-w, b.displ, a_grad_, mat_.d_xrho, rho_kl_, gpu);
    kernels::compute_hess_kl_ac(w, a_grad_, a_grad_, hess_kl_, gpu);

    if(!power_law_) {
        // compute_noatt_kl_ac() adds -w kappa^-1 p.. lambda: -I_0/kappa0, flipped in finalize()
        kernels::compute_noatt_kl_ac(w, b.ddchi, a.chi, b.conn, mat_.d_xkappa, i0_kl_, gpu);
    }
    else {
        // -A into i0_kl_ and -B into eps_kl_ (class comment): p against the compliance
        // operator of lambda.. -- its memory variables those of the 'A' run -- with
        // the factors, and with their eps0 derivatives
        kernels::compute_att_kl_ac(w, nsls_, b.chi, a.ddchi, a.att_ddchi, b.conn,
            mat_.d_xkappa, mat_.d_scale_kappa, scale_deps_, mat_.d_Dfactor_k, Dfac_deps_,
            i0_kl_, eps_kl_, gpu);
    }

    // I_beta = int lambda.. p^2
    kernels::compute_nl_kl_ac(w, b.chi, a.ddchi, b.conn, ibeta_kl_, gpu);
}

void WesterveltKernel::finalize(const Mesh &mesh, Real scale)
{
    using constants::NGLLEM;
    gpu::sync_compute_stream();

    auto to_host = [&](const char *name, View<Real,2> d) {
        auto h = pool_.addHost<Real>(name, nspec_, NGLLEM);
        detail::deep_copy2D(h, d);
        return h;
    };
    auto rho = to_host("h_wv_rho", rho_kl_);
    auto i0 = to_host("h_wv_i0", i0_kl_);
    auto ib = to_host("h_wv_ibeta", ibeta_kl_);
    auto hess = to_host("h_wv_hess", hess_kl_);
    View<Real,2> eps;
    if(power_law_) {
        eps = to_host("h_wv_eps", eps_kl_);
        h_alpha0_ = pool_.addHost<Real>("h_wv_alpha0_kl", nspec_, NGLLEM);
    }

    h_rho_ = pool_.addHost<Real>("h_wv_rho_kl", nspec_, NGLLEM);
    h_kappa_ = pool_.addHost<Real>("h_wv_kappa_kl", nspec_, NGLLEM);
    h_beta_ = pool_.addHost<Real>("h_wv_beta_kl", nspec_, NGLLEM);
    h_hess_ = pool_.addHost<Real>("h_wv_hess_kl", nspec_, NGLLEM);
    for(int ispec = 0; ispec < nspec_; ispec ++) {
        const bool abs = mesh.is_abs[ispec + offset_] != 0;
        for(int q = 0; q < NGLLEM; q ++) {
            if(abs) {
                h_rho_(ispec,q) = h_kappa_(ispec,q) = h_beta_(ispec,q) = h_hess_(ispec,q) = 0;
                if(power_law_) h_alpha0_(ispec,q) = 0;
                continue;
            }
            const double kappa = mat_.xkappa(ispec, q);
            const double beta = mat_.xbeta(ispec, q);
            const double ibeta = (double)ib(ispec, q) * fac_;         // I_beta in the solver's units
            // -B, the eps0 part (zero for a lossless fluid)
            if(!power_law_) {
                // stage 3a's expressions exactly (a +0.0 would turn -0 into +0)
                h_rho_(ispec,q) = rho(ispec, q) * scale;
                h_kappa_(ispec,q) = (Real)((-(double)i0(ispec, q) - 2. * beta * ibeta / (kappa * kappa)) * scale);
            }
            else {
                const double mb = (double)eps(ispec, q);    // -B
                h_rho_(ispec,q) = (Real)(((double)rho(ispec, q) - 0.5 * mb) * scale);
                h_kappa_(ispec,q) = (Real)((-(double)i0(ispec, q) + 0.5 * mb
                                            - 2. * beta * ibeta / (kappa * kappa)) * scale);
                h_alpha0_(ispec,q) = (Real)(mb * scale);
            }
            h_beta_(ispec,q) = (Real)(ibeta / (kappa * kappa) * scale);
            h_hess_(ispec,q) = hess(ispec, q) * scale;
        }
    }
}

void WesterveltKernel::write(HDF5File &fs) const
{
    using constants::NGLLEM;
    const std::string group_name = IO::material_group(MaterialType::FLUID);
    fs.create_group(group_name.c_str());
    const bool ATTENUATION = power_law_;
    fs.put_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    int nelmnts = nspec_;
    fs.put_var(group_name + "nelmnts", &nelmnts, {1});
    fs.put_var(group_name + "rho", h_rho_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "kappa", h_kappa_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "beta", h_beta_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "hess", h_hess_.data_handle(), {nspec_, NGLLEM});
    if(power_law_) fs.put_var(group_name + "alpha0", h_alpha0_.data_handle(), {nspec_, NGLLEM});
}

} // namespace WaveSem3D
