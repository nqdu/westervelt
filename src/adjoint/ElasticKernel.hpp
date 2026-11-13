#ifndef _WSEM_ADJOINT_ELASTIC_KERNEL_HPP_
#define _WSEM_ADJOINT_ELASTIC_KERNEL_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "solver/elastic/ElasticSolver.hpp"
#include "MemoryPool.hpp"

namespace WaveSem3D
{

/**
 * @brief K_l = A^T K_g, the cij kernel of the global frame taken to the local one
 *
 * The solver works with cij in the global frame, c_g = A(R) c_l, where A is the map
 * rotate_cijkl_model(., R, true) applies to the 21 stored entries. A kernel is a
 * derivative, so it goes back with the transpose, which differs from A^-1 because A is
 * not orthogonal on the stored Voigt entries. Spread each stored entry evenly over the
 * index quadruples (ijpq) it stands for, rotate that full tensor with R^T (the to-local
 * rotation), and gather back: with m(I,J) the number of quadruples of the stored
 * entry (I,J),
 *
 *     K_l = m * rotate_to_local(K_g / m).
 *
 * @param K   kernel per GLL point, global frame on entry, local on exit, shape(nspec,21,NGLLEM)
 * @param rot rotation matrix per GLL point, MaterialSolid::rot_matrix, shape(nspec,9,NGLLEM)
 */
void rotate_cij_kernel_to_local(View<Real,3> K, View<const Real,3> rot);

/**
 * @brief the solid volume kernels: ln(rho), ln(kappa)/ln(mu) or cij, Q^-1 and the
 *        pseudo-Hessian
 *
 * Pairs the reconstructed field of `b` (SIMU_TYPE 'C') with the adjoint field of `a`
 * (SIMU_TYPE 'A'). The formulas, and the sign conventions, are those of
 * kernels/frechet_el.hpp. hess is the adjoint-adjoint pseudo-Hessian, integral of
 * a.accel . a.accel, which is available whatever adjoint.save_state is (only the
 * displacement of the forward field is saved by subsample and checkpointing).
 */
class ElasticKernel : public PhysicsKernel {
public:
    ElasticKernel(ElasticSolver &b, ElasticSolver &a, const Mesh &mesh,
                  const MaterialSolid &mat);

    // the boundary kernels need the displacement gradients of both fields; ask for
    // them before allocate()
    void request_gradients() { need_grad_ = true; }

    // leave the ln(rho) kernel out of the file: GASI's density kernel has the
    // gravity terms of Elasto_Gravity.pdf Eq. (131), which this class lacks
    void omit_rho() { write_rho_ = false; }

    // the device kappa kernel, for ThermalKernel to add the thermal part of the
    // ln(kappa) kernel at fixed alpha to; empty for an anisotropic solid
    View<Real,2> kappa_kl_device() const { return kappa_kl_; }

    void allocate() override;
    void prepare_step() override;
    void accumulate(Real w) override;
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

    ElasticSolver &b, &a;
    const MaterialSolid &mat;

    // displacement gradients of both fields, filled by prepare_step() when requested,
    // shape(nspec,NDIM,NDIM,N)
    View<Real,4> b_ds, a_ds;

private:
    const Mesh &mesh_;
    int nspec_ = 0, offset_ = 0, nsls_ = 0;
    bool aniso_ = false, att_ = false, is_rk_ = false, need_grad_ = false;
    bool write_rho_ = true;

    // accumulators, device side, trailing extent N
    View<Real,2> rho_kl_, kappa_kl_, mu_kl_, Qk_kl_, Qm_kl_, hess_kl_;
    View<Real,3> cij_kl_;

    // host copies made by finalize(), trailing extent NGLLEM
    View<Real,2> h_rho_kl_, h_kappa_kl_, h_mu_kl_, h_Qk_kl_, h_Qm_kl_, h_hess_kl_;
    View<Real,3> h_cij_kl_;

    // d/dQ^-1 of the attenuation factors (set_sls_model_dqi), device side
    View<Real,2> scale_kappa_dqi_, scale_mu_dqi_;
    View<Real,3> Dfac_k_dqi_, Dfac_m_dqi_;

    // physical adjoint memory variables under Newmark, shape(nspec,NSLS,6,N)
    View<Real,4> att_phys_;

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
