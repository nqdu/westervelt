#include "adjoint/GASIKernel.hpp"
#include "kernels/frechet_ac.hpp"
#include "kernels/frechet_el.hpp"
#include "kernels/gravity.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "constants.hpp"

#include <vector>

namespace WaveSem3D
{

GASIKernel::GASIKernel(GASISolver &b_in, GASISolver &a_in, const Mesh &mesh,
                                 const MaterialFluid &mat_in, const MaterialSolid &mat_el_in,
                                 bool total)
    : b(b_in), a(a_in), mat(mat_in), mat_el(mat_el_in), mesh_(mesh), total_(total)
{
    nspec_ = b.acsol->nspec;
    offset_ = mesh.elem_offset[static_cast<int>(MaterialType::FLUID)];
    nspec_el_ = b.elsol->nspec;
    offset_el_ = mesh.elem_offset[static_cast<int>(MaterialType::SOLID)];
}

void GASIKernel::allocate()
{
    using namespace constants;
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
    kappa_kl_ = pool_.addDevice<Real>("GASIKernel/kappa_kl", nspec_, N);
    hess_kl_ = pool_.addDevice<Real>("GASIKernel/hess_kl", nspec_, N);
    b_q_ = pool_.addDevice<Real>("GASIKernel/b_q", nspec_, NDIM, N);
    a_grad_ = pool_.addDevice<Real>("GASIKernel/a_grad", nspec_, NDIM, N);
    rho_kl_ = pool_.addDevice<Real>("GASIKernel/rho_kl", nspec_, N);
    rho_el_kl_ = pool_.addDevice<Real>("GASIKernel/rho_el_kl", nspec_el_, N);
    detail::fill(kappa_kl_, 0);
    detail::fill(hess_kl_, 0);
    detail::fill(rho_kl_, 0);
    detail::fill(rho_el_kl_, 0);
    total_ = total_ && b.gravsol->enabled();
    if(total_) {
        // accumulated where the fields are (device under GPU_MODE, element arrays
        // padded like every other one), staged to the host once in finalize()
        lam_g_ = pool_.addDevice<Real>("GASIKernel/lam_g", mesh_.ndof, NDIM);
        lam_H_ = pool_.addDevice<Real>("GASIKernel/lam_H", nspec_el_, NDIM, NDIM, N);
        lam_P_ = pool_.addDevice<Real>("GASIKernel/lam_P", nspec_el_, NDIM, N);
        detail::fill(lam_g_, 0);
        detail::fill(lam_H_, 0);
        detail::fill(lam_P_, 0);
    }
    detail::fill(b_q_, 0);
    detail::fill(a_grad_, 0);
}

void GASIKernel::prepare_step()
{
    // the reconstruction restores chi, chi_ddot and u; q = rho * (grad(chi)/rho) + u
    b.acsol->compute_displ();
    kernels::gasi_fluid_source(b.gravsol->rho_elements(), b.acsol->displ, b.w, b_q_,
                               offset_, nspec_, gpu::GPU_MODE);
    a.acsol->compute_grad_elem(a.acsol->chi, a_grad_);
    // phi of the restored forward sample (the adjoint's psi~ is that of its step)
    if(b.gravsol->enabled()) b.refresh_potential();
}

void GASIKernel::accumulate(Real w)
{
    const bool gpu = gpu::GPU_MODE;
    if(b.gravsol->enabled()) {
        kernels::gasi_kappa_kernel_ac(w, b.acsol->ddchi, b_q_, a.acsol->chi, a.w,
                                      b.gravsol->rho_elements(), mat.d_xkappa,
                                      b.gravsol->gravity(), b.acsol->conn, mesh_.d_conn,
                                      kappa_kl_, offset_, nspec_, gpu);
    }
    else {
        // compute_noatt_kl_ac() adds -w kappa^-1 chi.. eta (finalize() keeps its sign
        // convention below by negating it here)
        kernels::compute_noatt_kl_ac(-w, b.acsol->ddchi, a.acsol->chi, b.acsol->conn,
                                     mat.d_xkappa, kappa_kl_, gpu);
    }
    kernels::compute_hess_kl_ac(w, a_grad_, a_grad_, hess_kl_, gpu);

    if(!b.gravsol->enabled()) {
        // the plain ASI density kernels: K = -rho s.lam_ddot, + rho^-1 grad(chi).grad(eta)
        kernels::compute_rho_kl_el(w, b.elsol->displ, a.elsol->accel, b.elsol->conn,
                                   mat_el.d_xrho, rho_el_kl_, gpu);
        kernels::compute_rho_kl_ac(-w, b.acsol->displ, a_grad_, mat.d_xrho, rho_kl_, gpu);
        return;
    }
    const auto rho = b.gravsol->rho_elements();
    const auto g = b.gravsol->gravity();
    kernels::gasi_rho_kernel_el(w, b.elsol->displ, a.elsol->displ, a.elsol->veloc,
                                a.elsol->accel, b.grad_phi(), a.grad_phi(), rho,
                                b.gravsol->gravity_gradient(), g, b.elsol->conn, mesh_.d_conn,
                                mesh_.d_jacomat, b.gravsol->omega(), rho_el_kl_,
                                offset_el_, nspec_el_, gpu);
    kernels::gasi_rho_kernel_ac(w, b.acsol->ddchi, b_q_, a.acsol->chi, a.w, b.grad_phi(),
                                rho, mat.d_xkappa, g, b.acsol->conn, mesh_.d_conn,
                                mesh_.d_jacodet, mesh_.d_jacomat, rho_kl_, offset_, nspec_, gpu);
    const auto &coupl = mesh_.coupling_surfaces.at(IO::FLUID_SOLID);
    kernels::gasi_rho_kernel_interface(w, coupl.d_face_ielem1, coupl.d_gll_nodes1, coupl.d_norm,
                                       coupl.d_jacoSFw, mesh_.d_conn, b.elsol->dof_lookup,
                                       b.elsol->displ, a.elsol->displ, rho, g, mesh_.d_jacodet,
                                       rho_kl_, offset_, coupl.nfaces, gpu);

    if(!total_) return;
    kernels::gasi_reference_sensitivity_el(w, b.elsol->displ, a.elsol->displ, rho, b.elsol->conn,
                                           mesh_.d_conn, mesh_.d_jacodet, mesh_.d_jacomat,
                                           lam_g_, lam_H_, lam_P_, offset_el_, nspec_el_, gpu);
    kernels::gasi_reference_sensitivity_ac(w, b.acsol->ddchi, b_q_, a.acsol->chi, a.w, rho,
                                           mat.d_xkappa, b.A_, g, b.acsol->conn, mesh_.d_conn,
                                           mesh_.d_jacodet, lam_g_, offset_, nspec_, gpu);
    kernels::gasi_reference_sensitivity_interface(w, coupl.d_face_ielem1, coupl.d_gll_nodes1,
                                                  coupl.d_norm, coupl.d_jacoSFw, mesh_.d_conn,
                                                  b.elsol->dof_lookup, b.elsol->displ,
                                                  a.elsol->displ, rho, lam_g_, coupl.nfaces, gpu);
    kernels::gasi_reference_sensitivity_receivers(w, a.adjoint_pressure_residual(),
                                                  b.acsol->recv_elemnts, b.acsol->recv_terms,
                                                  b_q_, mesh_.d_conn, lam_g_, offset_, gpu);
}

void GASIKernel::finalize(const Mesh &mesh, Real scale)
{
    using constants::NGLLEM;
    gpu::sync_compute_stream();

    // stage 4: the reference fields' share of the density kernels, kr (mesh element
    // order). The pull-back runs on host arrays (GravitySolver::reference_adjoint,
    // .claude/plans/gasi-gpu-adjoint.md 2.3): without a GPU the accumulators are
    // host arrays already, with one they are staged here, once.
    std::vector<Real> kr_v;
    View<Real,2> kr;
    if(total_) {
        using namespace constants;
        View<Real,2> lam_g = lam_g_;
        View<Real,4> lam_H = lam_H_;
        View<Real,3> lam_P = lam_P_;
        if(gpu::GPU_MODE) {
            lam_g = pool_.addHost<Real>("GASIKernel/h_lam_g", mesh_.ndof, NDIM);
            lam_H = pool_.addHost<Real>("GASIKernel/h_lam_H", nspec_el_, NDIM, NDIM, NGLLEM);
            lam_P = pool_.addHost<Real>("GASIKernel/h_lam_P", nspec_el_, NDIM, NGLLEM);
            detail::deep_copy(lam_g, lam_g_);
            detail::deep_copy2D(lam_H, lam_H_);
            detail::deep_copy2D(lam_P, lam_P_);
        }
        std::vector<Real> lp0_v(mesh_.ndof, 0.0);
        View<Real,1> lam_p0(lp0_v.data(), mesh_.ndof);
        kernels::gasi_reference_gradients_transpose(lam_H, lam_P, mesh_.conn, mesh_.jacomat,
                                                    lam_g, lam_p0, offset_el_, nspec_el_);
        kr_v.assign((size_t)mesh_.nelmnts * NGLLEM, 0.0);
        kr = View<Real,2>(kr_v.data(), mesh_.nelmnts, NGLLEM);
        b.gravsol->reference_adjoint(lam_g, lam_p0, kr);
    }

    // to the host, kr added (density kernels only), scaled, zero in absorbing elements
    auto to_host2 = [&](const char *name, View<Real,2> d, int nspec, int offset, bool add_kr) {
        auto h = pool_.addHost<Real>(name, nspec, NGLLEM);
        detail::deep_copy2D(h, d);
        if(add_kr && total_) {
            for(int ispec = 0; ispec < nspec; ispec ++)
                for(int q = 0; q < NGLLEM; q ++) h(ispec,q) += kr(offset + ispec, q);
        }
        for(int ispec = 0; ispec < nspec; ispec ++) {
            const bool abs = mesh.is_abs[ispec + offset] != 0;
            for(int q = 0; q < NGLLEM; q ++) h(ispec,q) = abs ? Real(0) : h(ispec,q) * scale;
        }
        return h;
    };
    h_kappa_kl_ = to_host2("GASIKernel/h_kappa_kl", kappa_kl_, nspec_, offset_, false);
    h_hess_kl_ = to_host2("GASIKernel/h_hess_kl", hess_kl_, nspec_, offset_, false);
    h_rho_kl_ = to_host2("GASIKernel/h_rho_kl", rho_kl_, nspec_, offset_, true);
    h_rho_el_kl_ = to_host2("GASIKernel/h_rho_el_kl", rho_el_kl_, nspec_el_, offset_el_, true);
}

void GASIKernel::write(HDF5File &fs) const
{
    using constants::NGLLEM;
    const std::string group_name = IO::material_group(MaterialType::FLUID);
    fs.create_group(group_name.c_str());
    const bool ATTENUATION = false;
    fs.put_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    int nelmnts = nspec_;
    fs.put_var(group_name + "nelmnts", &nelmnts, {1});
    fs.put_var(group_name + "rho", h_rho_kl_.data_handle(), {nspec_, NGLLEM});
    fs.put_var(group_name + "kappa", h_kappa_kl_.data_handle(), {nspec_, NGLLEM});
    // into the solid group ElasticKernel::write() created
    fs.put_var(IO::material_group(MaterialType::SOLID) + "rho", h_rho_el_kl_.data_handle(),
               {nspec_el_, NGLLEM});
    fs.put_var(group_name + "hess", h_hess_kl_.data_handle(), {nspec_, NGLLEM});
}

} // namespace WaveSem3D
