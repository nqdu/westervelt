#include "adjoint/ElasticKernel.hpp"
#include "share/io/IO.hpp"
#include "database/aniso_model.hpp"
#include "database/attenuation_table.hpp"
#include "kernels/adjoint_ops.hpp"
#include "kernels/frechet_el.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"

#include <utility>
#include <vector>

namespace WaveSem3D
{

namespace {

// number of index quadruples (ijpq) the stored entry of Voigt pair (m,n) stands for
int cij_multiplicity(int m, int n)
{
    const int nm = m < 3 ? 1 : 2, nn = n < 3 ? 1 : 2;
    return nm * nn * (m == n ? 1 : 2);
}

// the 21 multiplicities, in the storage order of the 21 cij entries
std::array<Real,21> cij_multiplicities()
{
    std::array<Real,21> mult{};
    int idx = 0;
    for(int m = 0; m < 6; m ++) {
    for(int n = m; n < 6; n ++) {
        mult[idx ++] = (Real)cij_multiplicity(m, n);
    }}
    return mult;
}

} // namespace

void rotate_cij_kernel_to_local(View<Real,3> K, View<const Real,3> rot)
{
    using constants::NDIM;
    const auto mult = cij_multiplicities();
    const int nspec = static_cast<int>(K.extent(0));
    const int ngll = static_cast<int>(K.extent(2));
    for(int ispec = 0; ispec < nspec; ispec ++) {
    for(int q = 0; q < ngll; q ++) {
        Real k21[21], R[NDIM * NDIM];
        for(int i = 0; i < 21; i ++) k21[i] = K(ispec,i,q) / mult[i];
        for(int i = 0; i < NDIM * NDIM; i ++) R[i] = rot(ispec,i,q);
        rotate_cijkl_model(k21, R, false);
        for(int i = 0; i < 21; i ++) K(ispec,i,q) = k21[i] * mult[i];
    }}
}

ElasticKernel::ElasticKernel(ElasticSolver &b_in, ElasticSolver &a_in, const Mesh &mesh,
                             const MaterialSolid &mat_in)
    : b(b_in), a(a_in), mat(mat_in), mesh_(mesh)
{
    nspec_ = b.nspec;
    offset_ = mesh.elem_offset[static_cast<int>(MaterialType::SOLID)];
    aniso_ = mat.ANISOTROPY;
    att_ = mat.ATTENUATION;
    nsls_ = att_ ? mat.nsls_att : 0;
    is_rk_ = b.param_->TIME_SCHEME == TimeSchemeOption::RK;
}

void ElasticKernel::allocate()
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
    hess_kl_ = add2("hess_kl");
    if(aniso_) {
        cij_kl_ = pool_.addDevice<Real>("cij_kl", nspec_, 21, N);
        detail::fill(cij_kl_, 0, s);
    }
    else {
        kappa_kl_ = add2("kappa_kl");
        mu_kl_ = add2("mu_kl");
    }

    if(att_) {
        Qk_kl_ = add2("Qk_kl");
        Qm_kl_ = add2("Qm_kl");

        // d/dQ^-1 of scale_kappa/mu and Dfactor_k/m, from the same reference SLS
        // model compute_att_model() used, so they are in the solver's units
        auto h_sk = pool_.addHost<Real>("h_scale_kappa_dqi", nspec_, NGLLEM);
        auto h_sm = pool_.addHost<Real>("h_scale_mu_dqi", nspec_, NGLLEM);
        auto h_dk = pool_.addHost<Real>("h_Dfac_k_dqi", nspec_, nsls_, NGLLEM);
        auto h_dm = pool_.addHost<Real>("h_Dfac_m_dqi", nspec_, nsls_, NGLLEM);
        set_sls_model_dqi(mat.tau_ref_sls.data(), mat.w_sls.data(), nsls_,
                          mat.f_ref_att, mat.fmin_att, mat.fmax_att,
                          View<const Real,2>(mat.xQkinv.data_handle(), nspec_, NGLLEM),
                          h_sk.data_handle(), h_dk.data_handle(), true);
        set_sls_model_dqi(mat.tau_ref_sls.data(), mat.w_sls.data(), nsls_,
                          mat.f_ref_att, mat.fmin_att, mat.fmax_att,
                          View<const Real,2>(mat.xQminv.data_handle(), nspec_, NGLLEM),
                          h_sm.data_handle(), h_dm.data_handle(), true);
        scale_kappa_dqi_ = pool_.addDevice<Real>("scale_kappa_dqi", nspec_, N);
        scale_mu_dqi_ = pool_.addDevice<Real>("scale_mu_dqi", nspec_, N);
        Dfac_k_dqi_ = pool_.addDevice<Real>("Dfac_k_dqi", nspec_, nsls_, N);
        Dfac_m_dqi_ = pool_.addDevice<Real>("Dfac_m_dqi", nspec_, nsls_, N);
        detail::fill(scale_kappa_dqi_, 0); detail::fill(scale_mu_dqi_, 0);
        detail::fill(Dfac_k_dqi_, 0); detail::fill(Dfac_m_dqi_, 0);
        detail::deep_copy2D(scale_kappa_dqi_, h_sk);
        detail::deep_copy2D(scale_mu_dqi_, h_sm);
        detail::deep_copy2D(Dfac_k_dqi_, h_dk);
        detail::deep_copy2D(Dfac_m_dqi_, h_dm);

        // Newmark stores the shifted memory variable; the kernels need the physical one
        if(!is_rk_) {
            att_phys_ = pool_.addDevice<Real>("att_phys", nspec_, nsls_, 6, N);
            detail::fill(att_phys_, 0, s);
        }
    }

    if(need_grad_) {
        b_ds = pool_.addDevice<Real>("b_ds", nspec_, NDIM, NDIM, N);
        a_ds = pool_.addDevice<Real>("a_ds", nspec_, NDIM, NDIM, N);
        detail::fill(b_ds, 0, s);
        detail::fill(a_ds, 0, s);
    }
}

void ElasticKernel::prepare_step()
{
    // The reconstruction restores displ only (subsample, checkpointing) or steps it
    // without forces in the PML (backward), so its strain is recomputed here. For
    // SIMU_TYPE 'C' compute_strain() skips the PML, which keeps it free of side
    // effects. The adjoint solver's strain is the one its last force evaluation
    // computed from its current displ, and is NOT recomputed: for 'A' that call
    // would advance the PML memory variables a second time.
    b.compute_strain();

    if(att_ && !is_rk_) {
        kernels::unshift_att_memory_el(a.att_eps, a.strain, a.mem_coef, att_phys_, gpu::GPU_MODE);
    }

    if(need_grad_) {
        kernels::compute_displ_grad_el(b.displ, mesh_.d_jacomat, b.conn, offset_, b_ds, gpu::GPU_MODE);
        kernels::compute_displ_grad_el(a.displ, mesh_.d_jacomat, a.conn, offset_, a_ds, gpu::GPU_MODE);
    }
}

void ElasticKernel::accumulate(Real w)
{
    const bool gpu = gpu::GPU_MODE;
    kernels::compute_rho_kl_el(w, b.displ, a.accel, b.conn, mat.d_xrho, rho_kl_, gpu);
    kernels::compute_hess_kl_el(w, b.conn, a.accel, a.accel, hess_kl_, gpu);

    if(!att_) {
        if(aniso_) {
            kernels::compute_noatt_kl_aniso_el(w, b.strain, a.strain, cij_kl_, gpu);
        }
        else {
            kernels::compute_noatt_kl_iso_el(w, b.strain, a.strain, mat.d_xkappa, mat.d_xmu,
                                             kappa_kl_, mu_kl_, gpu);
        }
        return;
    }

    const View<const Real,4> M = is_rk_ ? View<const Real,4>(a.att_eps) : View<const Real,4>(att_phys_);
    if(aniso_) {
        kernels::compute_att_kl_aniso_el(w, nsls_, b.strain, a.strain, mat.d_xcij,
            mat.d_scale_kappa, mat.d_scale_mu, scale_kappa_dqi_, scale_mu_dqi_,
            mat.d_Dfactor_k, mat.d_Dfactor_m, Dfac_k_dqi_, Dfac_m_dqi_, M,
            cij_kl_, Qk_kl_, Qm_kl_, gpu);
    }
    else {
        kernels::compute_att_kl_iso_el(w, nsls_, b.strain, a.strain, mat.d_xkappa, mat.d_xmu,
            mat.d_scale_kappa, mat.d_scale_mu, scale_kappa_dqi_, scale_mu_dqi_,
            mat.d_Dfactor_k, mat.d_Dfactor_m, Dfac_k_dqi_, Dfac_m_dqi_, M,
            kappa_kl_, mu_kl_, Qk_kl_, Qm_kl_, gpu);
    }
}

void ElasticKernel::finalize(const Mesh &mesh, Real scale)
{
    using constants::NGLLEM;
    gpu::sync_compute_stream();

    auto to_host2 = [&](const char *name, View<Real,2> d) {
        if(d.size() == 0) return View<Real,2>();
        auto h = pool_.addHost<Real>(name, nspec_, NGLLEM);
        detail::deep_copy2D(h, d);
        for(int ispec = 0; ispec < nspec_; ispec ++) {
            const bool abs = mesh.is_abs[ispec + offset_] != 0;
            for(int q = 0; q < NGLLEM; q ++) h(ispec,q) = abs ? Real(0) : h(ispec,q) * scale;
        }
        return h;
    };
    h_rho_kl_ = to_host2("h_rho_kl", rho_kl_);
    h_hess_kl_ = to_host2("h_hess_kl", hess_kl_);
    h_kappa_kl_ = to_host2("h_kappa_kl", kappa_kl_);
    h_mu_kl_ = to_host2("h_mu_kl", mu_kl_);
    h_Qk_kl_ = to_host2("h_Qk_kl", Qk_kl_);
    h_Qm_kl_ = to_host2("h_Qm_kl", Qm_kl_);

    if(aniso_) {
        h_cij_kl_ = pool_.addHost<Real>("h_cij_kl", nspec_, 21, NGLLEM);
        detail::deep_copy2D(h_cij_kl_, cij_kl_);
        for(int ispec = 0; ispec < nspec_; ispec ++) {
            const bool abs = mesh.is_abs[ispec + offset_] != 0;
            for(int i = 0; i < 21; i ++) {
            for(int q = 0; q < NGLLEM; q ++) {
                h_cij_kl_(ispec,i,q) = abs ? Real(0) : h_cij_kl_(ispec,i,q) * scale;
            }}
        }
        // database.h5 stores cij in the local frame of a spherical mesh
        if(mat.SPHERICAL) {
            rotate_cij_kernel_to_local(h_cij_kl_,
                View<const Real,3>(mat.rot_matrix.data_handle(), nspec_, 9, NGLLEM));
        }
    }
}

void ElasticKernel::write(HDF5File &fs) const
{
    using constants::NGLLEM;
    const std::string group_name = IO::material_group(MaterialType::SOLID);
    fs.create_group(group_name.c_str());

    const bool ANISOTROPY = aniso_, ATTENUATION = att_, SPHERICAL = mat.SPHERICAL;
    fs.put_attr("ANISOTROPY", &ANISOTROPY, 1, group_name);
    fs.put_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    fs.put_attr("SPHERICAL", &SPHERICAL, 1, group_name);
    int nelmnts = nspec_;
    fs.put_var(group_name + "nelmnts", &nelmnts, {1});

    auto put2 = [&](const char *name, const View<Real,2> &h) {
        fs.put_var(group_name + name, h.data_handle(), {nspec_, NGLLEM});
    };
    if(write_rho_) put2("rho", h_rho_kl_);
    if(aniso_) {
        fs.put_var(group_name + "cij", h_cij_kl_.data_handle(), {nspec_, 21, NGLLEM});
    }
    else {
        put2("kappa", h_kappa_kl_);
        put2("mu", h_mu_kl_);
    }
    if(att_) {
        put2("Qkappa", h_Qk_kl_);
        put2("Qmu", h_Qm_kl_);
    }
    put2("hess", h_hess_kl_);
}

} // namespace WaveSem3D
