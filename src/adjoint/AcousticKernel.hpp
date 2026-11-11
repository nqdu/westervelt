#ifndef _WSEM_ADJOINT_ACOUSTIC_KERNEL_HPP_
#define _WSEM_ADJOINT_ACOUSTIC_KERNEL_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "solver/acoustic/AcousticSolver.hpp"
#include "MemoryPool.hpp"

namespace WaveSem3D
{

/**
 * @brief the fluid volume kernels: ln(rho), ln(kappa), Q^-1 and the pseudo-Hessian
 *
 * Pairs the reconstructed field of `b` (SIMU_TYPE 'C') with the adjoint field of `a`
 * (SIMU_TYPE 'A').
 *
 * Which adjoint the 'A' run computes. The fluid integrates the potential system
 * M chi.. + K chi = F (M = kappa^-1, K = rho^-1 grad grad), coupled to the solid by
 * -Q^T u in the fluid and Q chi.. in the solid. The transpose of the coupled operator
 * has the coupling the other way round: the solid takes the adjoint potential mu
 * itself and the fluid the solid's adjoint acceleration (heat.pdf 72 without the heat
 * terms). The 'A' run integrates exactly that system (ASISolver::advance_step()), so
 *
 *     u^dagger = a.displ (solid),     chi^dagger = mu = a.chi,
 *
 * with the adjoint source of a pressure misfit -d2r/dt2 (misfit.py). A fluid-only run
 * uses the same convention. With dK/dln(rho) = -K and dM/dln(kappa) = -M, the
 * kernels of the potential system are then
 *
 *     K_rho   = + int rho^-1 grad(chi) . grad(mu) dt = + int rho u . a_grad dt,
 *     K_kappa = + int kappa^-1 chi.. mu dt,
 *
 * u = grad(chi)/rho the forward fluid displacement and a_grad = grad(mu)/rho its
 * adjoint counterpart. Every kernel then pairs the undifferentiated adjoint field with
 * the forward one, so a subsampled forward field (smooth, band-limited by the source)
 * does not alias the rough part of the adjoint: the reconstruction restores chi.. with
 * chi in every save mode for this. The attenuating fluid keeps the equivalent
 * kappa^-1 chi mu.. (chi.. mu integrated by parts twice), because its memory
 * variables are the 'A' run's own, those of mu..; K_Q (with respect to Q^-1) is its
 * attenuating form with the factors' Q^-1 derivatives and the opposite sign. That
 * pairing's boundary terms vanish at t = 0 (the forward field is at rest) and at the
 * end of the record only if the adjoint source and its slope vanish there. In any
 * case the 'A' run starts from rest, which is the right terminal state only for such
 * a source: a window that tapers to zero at t_end (misfit.py does so by default).
 * kernels::compute_*_kl_ac() take the products with the opposite sign convention for
 * kappa and rho, hence the signs passed below. hess is the adjoint-adjoint
 * pseudo-Hessian, int |a_grad|^2 dt.
 */
class AcousticKernel : public PhysicsKernel {
public:
    AcousticKernel(AcousticSolver &b, AcousticSolver &a, const Mesh &mesh,
                   const MaterialFluid &mat);

    // the fluid-solid boundary kernel needs the displacement gradients of both
    // fields and the adjoint displacement potential; ask for them before allocate()
    void request_gradients() { need_grad_ = true; }

    // the device kappa kernel, for ThermalKernel to add the thermal part of the
    // ln(kappa) kernel at fixed alpha to. It holds -K_kappa (finalize() flips it)
    View<Real,2> kappa_kl_device() const { return kappa_kl_; }

    void allocate() override;
    void observe_step() override;
    void prepare_step() override;
    void accumulate(Real w) override;
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

    AcousticSolver &b, &a;
    const MaterialFluid &mat;

    // adjoint element-wise displacement grad(mu)/rho, shape(nspec,NDIM,N)
    View<Real,3> a_grad;

    // Only when request_gradients() was called, for the boundary kernel, whose
    // formula (kernels/frechet_el.cpp) is written with the adjoint DISPLACEMENT
    // potential psi, mu = psi..: psi itself (shape(ndof)), the adjoint fluid
    // displacement grad(psi)/rho (shape(nspec,NDIM,N)), and the gradients of the
    // element-wise displacements b.displ and a_displ (shape(nspec,NDIM,NDIM,N)).
    View<Real,1> psi;
    View<Real,3> a_displ;
    View<Real,4> b_ds, a_ds;

private:
    const Mesh &mesh_;
    int nspec_ = 0, offset_ = 0, nsls_ = 0;
    bool att_ = false, need_grad_ = false;
    Real dt_ = 0;   // the solver's step, for integrating psi

    // psi. and the mu of the previous adjoint step, for the average-acceleration
    // update of psi (need_grad_ only)
    View<Real,1> dpsi_, mu_prev_;

    View<Real,2> rho_kl_, kappa_kl_, Qk_kl_, hess_kl_;
    View<Real,2> h_rho_kl_, h_kappa_kl_, h_Qk_kl_, h_hess_kl_;

    // d/dQ^-1 of the compliance factors (set_sls_model_dqi, is_modulus = false)
    View<Real,2> scale_kappa_dqi_;
    View<Real,3> Dfac_k_dqi_;

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
