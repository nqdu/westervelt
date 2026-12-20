#ifndef _WSEM_ADJOINT_GASI_KERNEL_HPP_
#define _WSEM_ADJOINT_GASI_KERNEL_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "solver/GASI/GASI.hpp"
#include "MemoryPool.hpp"

namespace WaveSem3D
{

/**
 * @brief the kernels GASI adds to ElasticKernel's: fluid ln(kappa), ln(rho) of
 *        both materials at frozen reference fields, and the fluid pseudo-Hessian
 *
 * Elasto_Gravity.pdf Eq. (131) at fixed density (Eq. 129: delta c = -c dln kappa,
 * delta b = -b dln kappa, delta A = -delta b g): the kappa terms collect into
 *
 *     K_kappa = + int kappa^-1 (chi_ddot - q.g) (eta + rho g.mu) dt,
 *
 * with the forward chi_ddot, q = grad(chi) + u of the reconstruction `b` and the
 * adjoint eta = a.acsol->chi, mu = a.w (the code's adjoint, minus the PDF's
 * multipliers, so the sign is that of AcousticKernel's K_kappa, to which it
 * reduces when g = 0). chi_ddot - q.g = -p is the Lagrangian pressure.
 *
 * The solid kappa and mu kernels are ElasticKernel's: the elastic stiffness is
 * the only kappa_S/mu_S dependence of Eq. (131). The density kernels are Eq. (131)
 * with the reference fields g, H, p0 held fixed (stage 3 of
 * .claude/plans/gasi-adjoint.md): kernels::gasi_rho_kernel_el / _ac / _interface.
 * Their ElasticKernel counterpart is omitted (omit_rho) and this class writes
 * solid/rho into the group ElasticKernel created, so it must come after it.
 * With `total` (adjoint.reference_fields: total, the default) the density kernels
 * also carry the change of g, H and p0 with rho: the derivatives of the residual
 * with respect to them are accumulated over the run
 * (kernels::gasi_reference_sensitivity_*) and pulled back through the reference
 * stage at the end (GravitySolver::reference_adjoint).
 * The forward potential is re-solved at every kernel step (refresh_potential),
 * since a restored sample carries no phi. No attenuation (GASISolver refuses an
 * attenuating fluid in 'A').
 */
class GASIKernel : public PhysicsKernel {
public:
    // total: also differentiate through the reference fields g, H, p0 (stage 4)
    GASIKernel(GASISolver &b, GASISolver &a, const Mesh &mesh, const MaterialFluid &mat,
               const MaterialSolid &mat_el, bool total);

    void allocate() override;
    void prepare_step() override;
    void accumulate(Real w) override;
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

    GASISolver &b, &a;
    const MaterialFluid &mat;
    const MaterialSolid &mat_el;

private:
    const Mesh &mesh_;
    int nspec_ = 0, offset_ = 0;

    int nspec_el_ = 0, offset_el_ = 0;
    bool total_ = false;

    // stage 4: dJ/dg (mesh nodes, rank-local), dJ/dH and dJ/dgrad(p0) of the solid
    // elements, accumulated over the run (device under GPU_MODE, element arrays
    // padded) and pulled back on the host in finalize()
    View<Real,2> lam_g_;
    View<Real,4> lam_H_;
    View<Real,3> lam_P_;

    // forward q = grad(chi) + u at the sample, and the adjoint grad(eta)/rho
    View<Real,3> b_q_, a_grad_;
    View<Real,2> kappa_kl_, hess_kl_, rho_kl_, rho_el_kl_;
    View<Real,2> h_kappa_kl_, h_hess_kl_, h_rho_kl_, h_rho_el_kl_;

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
