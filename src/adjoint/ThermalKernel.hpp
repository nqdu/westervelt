#ifndef _WSEM_ADJOINT_THERMAL_KERNEL_HPP_
#define _WSEM_ADJOINT_THERMAL_KERNEL_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "MemoryPool.hpp"
#include "numerical.hpp"

namespace WaveSem3D
{

class TASISolver;
class MaterialDatabase;
class ElasticKernel;
class AcousticKernel;

/**
 * @brief the thermal kernels of a TASI adjoint run, heat.pdf (104)-(114)
 *
 * With respect to ln(h) (h = rho*cv, the database's heat/Cvxrho), ln(k_d) (the
 * three components of heat/xkappa_T) and ln(alpha) (heat/xalpha_T), all over the
 * whole mesh, written to the kernel file's heat group under those names. gamma =
 * 3*kappa*alpha, so the ln(kappa) kernels at fixed alpha have a thermal part too;
 * it is added to the solid and fluid kappa kernels of ElasticKernel and
 * AcousticKernel, which therefore must exist alongside (see
 * AdjointTraits<TASISolver>). The formulas are in kernels/frechet_heat.hpp.
 *
 * The adjoint fields are the 'A' run's Lambda (elsol->displ, its strain computed
 * by the step), M = mu (acsol->chi), E = eta (htsol->theta) and the
 * Crank-Nicolson rate E. (TASISolver::adjoint_thermal_rate()), never the moment
 * vector Y. The forward fields (u, chi.., theta) are the reconstruction's, so no
 * forward rate is needed: every rate term is integrated by parts onto the
 * adjoint.
 */
class ThermalKernel : public PhysicsKernel {
public:
    ThermalKernel(TASISolver &b, TASISolver &a, const Mesh &mesh,
                  const MaterialDatabase &matdb, ElasticKernel &el, AcousticKernel *ac);

    void allocate() override;
    void prepare_step() override {}
    void accumulate(Real w) override;
    void finalize(const Mesh &mesh, Real scale) override;
    void write(HDF5File &fs) const override;

private:
    TASISolver &b_, &a_;
    const Mesh &mesh_;
    const MaterialDatabase &matdb_;
    ElasticKernel &el_;
    AcousticKernel *ac_ = nullptr;

    int nelmnts_ = 0;
    View<Real,2> h_kl_, alpha_kl_;
    View<Real,3> k_kl_;
    View<Real,2> h_h_kl_, h_alpha_kl_;
    View<Real,3> h_k_kl_;

    MemoryPool pool_;
};

} // namespace WaveSem3D

#endif
