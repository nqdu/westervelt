#include "adjoint/ThermalKernel.hpp"
#include "adjoint/AcousticKernel.hpp"
#include "adjoint/ElasticKernel.hpp"
#include "solver/TASI/TASI.hpp"
#include "kernels/frechet_heat.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

ThermalKernel::ThermalKernel(TASISolver &b, TASISolver &a, const Mesh &mesh,
                             const MaterialDatabase &matdb, ElasticKernel &el,
                             AcousticKernel *ac)
    : b_(b), a_(a), mesh_(mesh), matdb_(matdb), el_(el), ac_(ac)
{
    nelmnts_ = mesh.nelmnts;
    // frechet_heat knows the three diagonal conductivities only
    if(matdb.has_heat_material() && matdb.heat()->has_offdiag()) {
        mpi::abort("ThermalKernel: the heat material has an off-diagonal conductivity "
                   "(xkappa_T_off), which the thermal kernels do not support\n");
    }
}

void ThermalKernel::allocate()
{
    using namespace constants;
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM;
    h_kl_ = pool_.addDevice<Real>("ThermalKernel/h_kl", nelmnts_, N);
    alpha_kl_ = pool_.addDevice<Real>("ThermalKernel/alpha_kl", nelmnts_, N);
    k_kl_ = pool_.addDevice<Real>("ThermalKernel/k_kl", nelmnts_, NDIM, N);
    detail::fill(h_kl_, 0);
    detail::fill(alpha_kl_, 0);
    detail::fill(k_kl_, 0);
}

void ThermalKernel::accumulate(Real w)
{
    const bool gpu = gpu::GPU_MODE;
    const MaterialHeat &heat = *matdb_.heat();
    const auto &hb = *b_.htsol;
    const View<const Real,1> rate = a_.adjoint_thermal_rate();
    const Real T0 = a_.T0();

    // h and k over every region the heat operator runs on, mesh-indexed
    const int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph = 0; iph < nphys; ++iph) {
        if(hb.enable_phys[iph] == 0) continue;
        const auto &batch = mesh_.material_batches[iph];
        const int nelem = batch.cnt_reg_mpi + batch.cnt_pml_mpi +
                          batch.cnt_reg_inner + batch.cnt_pml_inner;
        kernels::compute_heat_kl(w, hb.theta, a_.htsol->theta, rate, hb.conn,
                                 mesh_.d_jacomat, heat.d_Cvxrho, heat.d_xkappa_T,
                                 batch.start_index, nelem, h_kl_, k_kl_, gpu);
    }

    // alpha, and the thermal part of the kappa kernels
    const auto &mat_s = *static_cast<const MaterialSolid*>(matdb_.get(MaterialType::SOLID));
    const auto &bs = mesh_.material_batches[(int)MaterialType::SOLID];
    kernels::compute_thermo_solid_kl(
        w, b_.elsol->strain, a_.elsol->strain, hb.theta, rate, hb.conn,
        mat_s.d_xkappa, heat.d_xalpha_T, T0,
        b_.elsol->nspec, bs.start_index, alpha_kl_, el_.kappa_kl_device(), gpu);

    if(ac_ != nullptr) {
        const auto &mat_f = *static_cast<const MaterialFluid*>(matdb_.get(MaterialType::FLUID));
        const auto &bf = mesh_.material_batches[(int)MaterialType::FLUID];
        kernels::compute_thermo_fluid_kl(
            w, b_.acsol->ddchi, a_.acsol->chi, b_.acsol->conn, hb.theta, rate, hb.conn,
            mat_f.d_xkappa, heat.d_xalpha_T, T0,
            b_.acsol->nspec, bf.start_index, alpha_kl_, ac_->kappa_kl_device(), gpu);
    }
}

void ThermalKernel::finalize(const Mesh &mesh, Real scale)
{
    using namespace constants;
    gpu::sync_compute_stream();
    (void)mesh;

    auto to_host2 = [&](const char *name, View<Real,2> d) {
        auto h = pool_.addHost<Real>(name, nelmnts_, NGLLEM);
        detail::deep_copy2D(h, d);
        for(int e = 0; e < nelmnts_; ++e)
            for(int q = 0; q < NGLLEM; ++q) h(e, q) *= scale;
        return h;
    };
    h_h_kl_ = to_host2("ThermalKernel/h_h_kl", h_kl_);
    h_alpha_kl_ = to_host2("ThermalKernel/h_alpha_kl", alpha_kl_);

    h_k_kl_ = pool_.addHost<Real>("ThermalKernel/h_k_kl", nelmnts_, NDIM, NGLLEM);
    detail::deep_copy2D(h_k_kl_, k_kl_);
    for(int e = 0; e < nelmnts_; ++e)
        for(int d = 0; d < NDIM; ++d)
            for(int q = 0; q < NGLLEM; ++q) h_k_kl_(e, d, q) *= scale;
}

void ThermalKernel::write(HDF5File &fs) const
{
    using namespace constants;
    const std::string group_name = "heat/";
    fs.create_group(group_name.c_str());
    int nelmnts = nelmnts_;
    fs.put_var(group_name + "nelmnts", &nelmnts, {1});
    // named as the database's heat group, so a kernel and its parameter pair up
    fs.put_var(group_name + "Cvxrho", h_h_kl_.data_handle(), {nelmnts_, NGLLEM});
    fs.put_var(group_name + "xkappa_T", h_k_kl_.data_handle(), {nelmnts_, NDIM, NGLLEM});
    fs.put_var(group_name + "xalpha_T", h_alpha_kl_.data_handle(), {nelmnts_, NGLLEM});
}

} // namespace WaveSem3D
