#ifndef _WSEM_ADJOINT_WESTERVELT_KERNEL_HPP_
#define _WSEM_ADJOINT_WESTERVELT_KERNEL_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "solver/westervelt/WesterveltSolver.hpp"
#include "MemoryPool.hpp"

namespace WaveSem3D
{

/**
 * @brief kernels of the Westervelt equation, lossless fluid: ln(rho), ln(kappa0), beta
 *
 * The 'A' run integrates the PDF's multiplier lambda^dagger itself, Westervelt.pdf
 * (60)-(65) (WesterveltSolver), with the data residual as its source, so with
 * E = kappa0^-1 p.. - div(rho^-1 grad p) - (beta/kappa0^2)(p^2).. - f (plan U4) and
 * J augmented by -<lambda, E>, the kernels are, as the integrals (66), (68), (69)
 * pairing the adjoint field of step `it` with the forward one of sample nt-1-it:
 *
 *     K_ln(rho)    = rho G_rho     = I_rho / rho,                      I_rho  = int grad(lambda).grad(p) dt
 *     K_ln(kappa0) = kappa0 G_k0   = I_0 / kappa0 - 2 beta I_beta / kappa0^2,
 *     K_beta       = dchi/dbeta    = I_beta / kappa0^2,                I_beta = int lambda.. p^2 dt
 *
 * with I_0 = int lambda.. p dt = int lambda p.. dt, taken in the second form (the
 * forward p.. restored with p in both save modes, against the undifferentiated
 * adjoint field, as AcousticKernel does). beta is the DIMENSIONLESS parameter, and
 * its kernel is with respect to beta itself, not ln(beta): beta = 0 is a legitimate
 * value (a linear fluid), like Q^-1 for the Q kernels. Westervelt.pdf (72) writes the
 * kernel per relative change, G_beta = beta I_beta / kappa0^2; this one is absolute
 * (plan U8), and the two differ by the factor beta. In the
 * solver's units beta enters as beta * fac, fac = scale_pressure / SCALE_MODULUS
 * (plan D4), so I_beta is multiplied by fac where it appears. Written like AcousticKernel's, as densities per
 * physical volume (AdjointOpt::finalize()), zero in the absorbing layers: group fluid/,
 * datasets rho, kappa, beta, hess (int |grad lambda / rho|^2 dt).
 *
 * The mass of the 'A' run is (63), M_eff - 2 D_beta p(tau - t), the continuous
 * adjoint discretised by the forward scheme. The transpose of the implemented
 * nonlinear Newmark step would have b + 2 a A = m - 2 d (P + h Pdot) - 2 d h^2 A
 * there, plus terms from the dependence of P and Pdot on earlier accelerations; the
 * difference is O(h) in the nonlinear part of the gradient (tests/adjoint_fd/westervelt
 * measures what it leaves).
 *
 * POWER-LAW FLUID (Westervelt.pdf (66)-(82), strengths calibrated by (19)-(25)). The
 * compliance operator of (5) is kappa0^-1 [scale p.. + sum_l Dfactor_l M_l(p..)], so
 * integrating by parts in time (66)-(67)
 *
 *     -<lambda, d E/dm>  =  - int p [d(scale/kappa0)/dm lambda.. + sum_l d(Dfactor_l/kappa0)/dm M_l^dagger] dt,
 *
 * M_l^dagger the 'A' run's own memory variables (driven by lambda.., the recurrence
 * (65) in reverse time). Every factor depends on the material through eps0 =
 * alpha0 c0/w0 only (set_powerlaw_model_dm()), d ln(eps0)/d(ln kappa0, ln rho,
 * ln alpha0) = (1/2, -1/2, 1), so with
 *
 *     A = int p [scale lambda.. + sum Dfactor M^dagger] / kappa0 dt                  (I_0, I_l of (66)-(67))
 *     B = int p [eps0 dscale/deps0 lambda.. + sum eps0 dD/deps0 M^dagger] / kappa0 dt
 *
 * (one kernels::compute_att_kl_ac() call accumulates -A and -B) the kernels are
 *
 *     K_ln(kappa0) = A - B/2 - 2 beta I_beta / kappa0^2,
 *     K_ln(rho)    = I_rho/rho + B/2,
 *     K_ln(alpha0) = -B           (alpha0 dchi/dalpha0, zero where alpha0 = 0),
 *
 * and K_beta as above. A lossless fluid keeps the I_0 = int lambda p.. form. A
 * constant-Q fluid is refused (its Q^-1 kernel is AcousticKernel's, not wired here).
 */
class WesterveltKernel : public PhysicsKernel {
public:
    WesterveltKernel(WesterveltSolver &b, WesterveltSolver &a, const Mesh &mesh,
                     const MaterialFluid &mat);

    void allocate() override;
    void prepare_step() override;
    void accumulate(Real w) override;
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

private:
    WesterveltSolver &b_, &a_;
    const MaterialFluid &mat_;
    int nspec_ = 0, offset_ = 0;
    Real fac_ = 1;      // the D4 factor of beta

    View<Real,3> a_grad_;                       // grad(lambda)/rho, shape(nspec,NDIM,N)
    View<Real,2> rho_kl_, i0_kl_, ibeta_kl_, hess_kl_;   // device, shape(nspec,N)
    View<Real,2> h_rho_, h_kappa_, h_beta_, h_hess_;    // host results, shape(nspec,NGLLEM)

    // power law: eps0 d(scale)/d eps0, eps0 d(Dfactor)/d eps0 (set_powerlaw_model_dm,
    // ln alpha0), and the accumulated -B of the class comment
    bool power_law_ = false;
    int nsls_ = 0;
    View<Real,2> scale_deps_, eps_kl_;
    View<Real,3> Dfac_deps_;
    View<Real,2> h_alpha0_;

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
