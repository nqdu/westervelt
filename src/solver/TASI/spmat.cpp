#include "solver/TASI/TASI.hpp"

#include "kernels/spmat_blas.hpp"
#include "kernels/thermoelastic.hpp"
#include "share/gpu/gpu.hpp"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <stdexcept>
#include <string>

namespace WaveSem3D
{

SpMatOpTASI::SpMatOpTASI(SpMatOpBase *Auu, SpMatOpBase *Axx, SpMatOpBase *Att,
                         TASICouplingData data, Real a0, Real a1, Real T0)
    : Auu_(Auu), Axx_(Axx), Att_(Att), data_(std::move(data)),
      a0_(a0), a1_(a1), T0_(T0)
{
    if(Auu_ == nullptr || Att_ == nullptr) {
        throw std::runtime_error(
            "SpMatOpTASI error: the solid and thermal diagonal blocks are required.");
    }
    nu_ = Auu_->ncols;
    nx_ = (Axx_ != nullptr) ? Axx_->ncols : 0;
    nt_ = Att_->ncols;

    nrows = nu_ + nx_ + nt_;
    ncols = nrows;

    // heat.pdf (29) is non-symmetric whatever the blocks are: Q_uchi enters the
    // solid row with +a0 and the fluid row with -1, and the thermal row carries
    // a1 and T_0 factors its transpose partner does not.
    is_symmetric_ = false;

    // the preconditioner's blocks, with constrained dofs eliminated symmetrically
    if(data_.bc_el != nullptr)
        Puu_ = std::make_unique<SpMatOpConstrainedBlock>(Auu_, data_.bc_el, constants::NDIM);
    if(data_.bc_ac != nullptr && Axx_ != nullptr)
        Pxx_ = std::make_unique<SpMatOpConstrainedBlock>(Axx_, data_.bc_ac, 1);
    if(data_.bc_theta != nullptr)
        Ptt_ = std::make_unique<SpMatOpConstrainedBlock>(Att_, data_.bc_theta, 1);

    if(data_.mesh == nullptr) {
        throw std::runtime_error("SpMatOpTASI error: mesh is null.");
    }

    // Gamma_I is the mesh's acoustic-elastic coupling surface and nothing else.
    // Resolve it once here rather than holding a copy that could drift; absent
    // means a mesh with no fluid-solid interface, which is a solid-only run
    // rather than an error.
    const auto it = data_.mesh->coupling_surfaces.find(TASICouplingData::COUPLING_SURFACE);
    if(it != data_.mesh->coupling_surfaces.end()) {
        faces_ = &it->second;
    }

    if(has_interface_() && Axx_ == nullptr) {
        throw std::runtime_error(
            std::string("SpMatOpTASI error: the mesh carries an '") +
            TASICouplingData::COUPLING_SURFACE + "' surface but no fluid block was "
            "given; Q_uchi couples the solid to the acoustic potential.");
    }

    // Every field a live term reads or writes needs its connectivity. Q_uchi is
    // live whenever the interface is, alpha_T or not.
    const bool conn_el_ok = data_.conn_el.extent(0) > 0;
    const bool conn_ac_ok = data_.conn_ac.extent(0) > 0;
    const bool conn_t_ok  = data_.conn_theta.extent(0) == static_cast<std::size_t>(data_.mesh->nelmnts);
    if((has_solid_() && !(conn_el_ok && conn_t_ok)) ||
       (has_fluid_() && !(conn_ac_ok && conn_t_ok)) ||
       (has_interface_() && !(conn_el_ok && conn_ac_ok)) ||
       (has_interface_() && has_thermal_() && !conn_t_ok)) {
        throw std::runtime_error(
            "SpMatOpTASI error: a coupling term is active but a connectivity it needs "
            "is missing; set conn_el and conn_ac to the solvers' conn, and conn_theta "
            "to the heat solver's (one row per mesh element).");
    }

    // With alpha_T given, every material array a live term reads must be there
    // too: a missing one would otherwise read an empty view out of bounds.
    if(has_thermal_()) {
        if(data_.alpha_T.extent(0) != static_cast<std::size_t>(data_.mesh->nelmnts)) {
            throw std::runtime_error(
                "SpMatOpTASI error: alpha_T has " +
                std::to_string(data_.alpha_T.extent(0)) + " elements but the mesh has " +
                std::to_string(data_.mesh->nelmnts) + "; it is indexed by mesh element.");
        }
        if(has_solid_() && data_.kappa_solid.extent(0) == 0) {
            throw std::runtime_error(
                "SpMatOpTASI error: alpha_T and a solid region are given but kappa_solid "
                "is empty; C_utheta needs gamma = 3*kappa*alpha.");
        }
        if(has_fluid_() && (data_.kappa_fluid.extent(0) == 0 || data_.rho_fluid.extent(0) == 0)) {
            throw std::runtime_error(
                "SpMatOpTASI error: alpha_T and a fluid region are given but kappa_fluid "
                "or rho_fluid is empty; C_thetachi needs both.");
        }
        if(has_interface_() && data_.kappa_fluid.extent(0) == 0) {
            throw std::runtime_error(
                "SpMatOpTASI error: alpha_T and a fluid-solid interface are given but "
                "kappa_fluid is empty; Q_theta_u needs gamma_f = 3*kappa_f*alpha.");
        }
    }

    // The diagonal blocks assemble their own output, and they fold in their mass
    // term afterwards, so a second pass over y would weight that mass by the
    // number of sharing ranks. The coupling terms therefore get their own
    // scratch: accumulate, assemble that alone, then add. Nothing to do on a
    // single rank, where every halo is null.
    needs_assembly_ = (data_.halo_el != nullptr) || (data_.halo_ac != nullptr) ||
                      (data_.halo_theta != nullptr);
    if(needs_assembly_) {
        coupl_ws_ = pool_.addDevice<Real>("SpMatOpTASI/coupl_ws", nrows);
    }
}

/**
 * @brief post the halo sends for all three rows of `v`
 *
 * The three fields have three different halos, but the sends are independent
 * -- each PhysicsHalo owns its own buffers and persistent requests -- so all
 * three can be in flight while the interior batch is assembled.
 */
void SpMatOpTASI::exchange_send_(View<Real,1> v) const
{
    using constants::NDIM;

    if(data_.halo_el != nullptr) {
        View<Real,2> vu(v.data_handle(), nu_ / NDIM, NDIM);
        data_.halo_el->async_send(vu);
    }
    if(data_.halo_ac != nullptr && nx_ > 0) {
        View<Real,2> vx(v.data_handle() + offset_x(), nx_, 1);
        data_.halo_ac->async_send(vx);
    }
    if(data_.halo_theta != nullptr) {
        View<Real,2> vt(v.data_handle() + offset_t(), nt_, 1);
        data_.halo_theta->async_send(vt);
    }
}

/** @brief wait on the sends of exchange_send_() and fold the received values in */
void SpMatOpTASI::exchange_recv_(View<Real,1> v) const
{
    using constants::NDIM;

    if(data_.halo_el != nullptr) {
        View<Real,2> vu(v.data_handle(), nu_ / NDIM, NDIM);
        data_.halo_el->async_update(vu);
    }
    if(data_.halo_ac != nullptr && nx_ > 0) {
        View<Real,2> vx(v.data_handle() + offset_x(), nx_, 1);
        data_.halo_ac->async_update(vx);
    }
    if(data_.halo_theta != nullptr) {
        View<Real,2> vt(v.data_handle() + offset_t(), nt_, 1);
        data_.halo_theta->async_update(vt);
    }
}

std::vector<SpMatOpBase*> SpMatOpTASI::diagonal_blocks() const
{
    std::vector<SpMatOpBase*> blocks;
    blocks.push_back(Puu_ ? Puu_.get() : Auu_);
    if(Axx_ != nullptr) blocks.push_back(Pxx_ ? Pxx_.get() : Axx_);
    blocks.push_back(Ptt_ ? Ptt_.get() : Att_);
    return blocks;
}


SpMatOpConstrainedBlock::SpMatOpConstrainedBlock(const SpMatOpBase *inner,
                                                 BCManager *bc, int ncomp)
    : inner_(inner), bc_(bc), ncomp_(ncomp)
{
    if(inner_ == nullptr || bc_ == nullptr) {
        throw std::runtime_error("SpMatOpConstrainedBlock error: null block or bc.");
    }
    nrows = inner_->nrows;
    ncols = inner_->ncols;
    is_symmetric_ = inner_->is_symmetric();
    xp_ = pool_.addDevice<Real>("SpMatOpConstrainedBlock/xp", ncols);

    // the inner block's rank weights: the constrained dofs are still shared dofs
    borrow_weights(inner_);
}

void SpMatOpConstrainedBlock::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    const int64_t ndof = ncols / ncomp_;
    // y = P A P x + (I - P) x
    detail::deep_copy(xp_, x, gpu::stream_compute);
    bc_->apply_constrained_zero(View<Real,2>(xp_.data_handle(), ndof, ncomp_));
    inner_->Adotx(View<const Real,1>(xp_.data_handle(), ncols), y);
    bc_->apply_identity(View<const Real,2>(x.data_handle(), ndof, ncomp_),
                        View<Real,2>(y.data_handle(), ndof, ncomp_));
}

void SpMatOpTASI::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    using constants::NDIM;

    if(x.extent(0) != static_cast<std::size_t>(ncols) ||
       y.extent(0) != static_cast<std::size_t>(nrows)) {
        throw std::runtime_error(
            "SpMatOpTASI::Adotx error: vector length does not match the block sizes (" +
            std::to_string(nrows) + ").");
    }

    // views onto the three blocks of the monolithic vector
    View<const Real,1> xu(x.data_handle(),               nu_);
    View<const Real,1> xx(x.data_handle() + offset_x(),  nx_);
    View<const Real,1> xt(x.data_handle() + offset_t(),  nt_);
    View<Real,1> yu(y.data_handle(),                     nu_);
    View<Real,1> yx(y.data_handle() + offset_x(),        nx_);
    View<Real,1> yt(y.data_handle() + offset_t(),        nt_);

    // the solid block is stored component-fastest, so the same memory reads as
    // (ndof, NDIM) for the kernels that want a vector field
    const int64_t ndof_el = nu_ / NDIM;
    View<const Real,2> xu2(x.data_handle(), ndof_el, NDIM);

    // --- diagonal blocks, heat.pdf (32) ---------------------------------------
    // these overwrite y, so they must run before anything accumulates into it
    Auu_->Adotx(xu, yu);
    if(Axx_ != nullptr) Axx_->Adotx(xx, yx);
    Att_->Adotx(xt, yt);

    // Where the coupling terms land: straight into y on one rank, into the
    // scratch when they have to be assembled first. See the constructor.
    Real *cb = needs_assembly_ ? coupl_ws_.data_handle() : y.data_handle();
    if(needs_assembly_) detail::fill(coupl_ws_, 0.0);
    View<Real,2> cu2(cb,              ndof_el, NDIM);
    View<Real,1> cx (cb + offset_x(), nx_);
    View<Real,1> ct (cb + offset_t(), nt_);

    // --- coupling terms, in two batches so the exchange overlaps --------------
    // Batch 0 is the MPI-boundary elements and every interface face; batch 1 is
    // the interior. On one rank both halos are null and the two calls are just
    // the same work split in two.
    this -> couple_(0, xu2, xx, xt, cu2, cx, ct);
    if(needs_assembly_) this -> exchange_send_(coupl_ws_);
    this -> couple_(1, xu2, xx, xt, cu2, cx, ct);

    if(needs_assembly_) {
        this -> exchange_recv_(coupl_ws_);
        kernels::spmat_axpy(Real(1), View<const Real,1>(coupl_ws_.data_handle(), nrows),
                            y, gpu::GPU_MODE);
    }

    // --- constrained dofs: identity rows, columns kept ------------------------
    // Last, so they override the blocks AND the coupling terms. See
    // TASICouplingData::bc_el.
    if(data_.bc_el != nullptr) {
        data_.bc_el->apply_identity(xu2, View<Real,2>(y.data_handle(), ndof_el, NDIM));
    }
    if(data_.bc_ac != nullptr && nx_ > 0) {
        data_.bc_ac->apply_identity(View<const Real,2>(xx.data_handle(), nx_, 1),
                                    View<Real,2>(yx.data_handle(), nx_, 1));
    }
    if(data_.bc_theta != nullptr) {
        data_.bc_theta->apply_identity(View<const Real,2>(xt.data_handle(), nt_, 1),
                                       View<Real,2>(yt.data_handle(), nt_, 1));
    }
}

void SpMatOpTASI::couple_(int batch,
                          View<const Real,2> xu2, View<const Real,1> xx,
                          View<const Real,1> xt,
                          View<Real,2> cu2, View<Real,1> cx, View<Real,1> ct) const
{
    const auto &d = data_;
    const bool gpu = gpu::GPU_MODE;


    // the leading `count_mpi` elements of a region touch the MPI boundary
    auto split = [batch](int start, int count, int count_mpi) {
        const int mpi_n = std::min(count_mpi, count);
        return (batch == 0) ? std::pair<int,int>{start, mpi_n}
                            : std::pair<int,int>{start + mpi_n, count - mpi_n};
    };

    // --- solid <-> thermal, C_utheta ------------------------------------------
    if(has_solid_()) {
        const auto [s0, sn] = split(d.solid_start, d.solid_count, d.solid_count_mpi);
        if(sn > 0) {
            // row 1: -C_utheta * Theta
            kernels::add_thermal_stress_force(
                xt, d.conn_theta, d.conn_el,
                d.mesh->d_jacodet, d.mesh->d_jacomat, d.kappa_solid, d.alpha_T,
                Real(-1), s0, sn, d.solid_offset, cu2, gpu);

            // row 3: +a1 * T_0 * C_utheta^T * U
            kernels::add_strain_rate_heat_solid(
                xu2, d.conn_el, d.conn_theta,
                d.mesh->d_jacodet, d.mesh->d_jacomat, d.kappa_solid, d.alpha_T,
                a1_ * T0_, s0, sn, d.solid_offset, ct, gpu);
        }
    }

    // --- fluid <-> thermal, C_chitheta and C_thetachi -------------------------
    if(has_fluid_()) {
        const auto [f0, fn] = split(d.fluid_start, d.fluid_count, d.fluid_count_mpi);
        if(fn > 0) {
            // row 2: +C_chitheta * Theta
            kernels::add_thermo_acoustic_coupling(
                xt, d.conn_theta, d.conn_ac,
                d.mesh->d_jacodet, d.alpha_T,
                Real(1), f0, fn, d.fluid_offset, cx, gpu);

            // row 3: -a1 * C_thetachi * X; the kernel leaves T_0 to the scale
            kernels::add_strain_rate_heat_fluid(
                xx, d.conn_ac, d.conn_theta,
                d.mesh->d_jacodet, d.mesh->d_jacomat, d.kappa_fluid, d.rho_fluid, d.alpha_T,
                -a1_ * T0_, f0, fn, d.fluid_offset, ct, gpu);
        }
    }

    // --- interface, Q_uchi and Q_theta_u --------------------------------------
    // All of it in batch 0: a face contribution can land on a shared dof, and
    // the exchange that follows batch 0 is the only one that will carry it.
    if(batch == 0 && has_interface_()) {
        // The mesh normal already points out of the fluid and into the solid --
        // heat.pdf's n -- because this surface's side 1 is the acoustic one and
        // compute_jacobianSF builds the normal from side 1. So it is used as it
        // comes, with no orientation factor. See TASICouplingData.
        const View<const Real,2> no_kappa{};  // Q_uchi carries no coefficient

        // straight off the mesh's coupling surface, no local copy. Each field
        // is read through its own side: side 1 is the fluid element (X, Theta),
        // side 2 the solid one (U), and the mesher matches the two point by point.
        const auto f = faces_;

        // row 1: +a0 * Q_uchi * X
        kernels::add_interface_normal_scatter(
            xx, f->d_face_ielem1, f->d_gll_nodes1, f->d_face_ielem2, f->d_gll_nodes2,
            f->d_norm, f->d_jacoSFw, d.conn_ac, d.fluid_offset, d.conn_el, d.solid_offset,
            no_kappa, {}, 0, a0_, cu2, gpu);

        // row 2: -Q_uchi^T * U
        kernels::add_interface_normal_gather(
            xu2, f->d_face_ielem1, f->d_gll_nodes1, f->d_face_ielem2, f->d_gll_nodes2,
            f->d_norm, f->d_jacoSFw, d.conn_ac, d.fluid_offset, d.conn_el, d.solid_offset,
            no_kappa, {}, 0, Real(-1), cx, gpu);

        // row 3: -a1 * Q_theta_u * U, gamma_f*T_0 with T_0 in the scale. Theta
        // is read on side 1 like gamma_f; conn_theta spans the mesh, so offset 0.
        if(has_thermal_()) {
            kernels::add_interface_normal_gather(
                xu2, f->d_face_ielem1, f->d_gll_nodes1, f->d_face_ielem2, f->d_gll_nodes2,
                f->d_norm, f->d_jacoSFw, d.conn_theta, 0, d.conn_el, d.solid_offset,
                d.kappa_fluid, d.alpha_T, d.fluid_offset, -a1_ * T0_, ct, gpu);
        }
    }
}

} // namespace WaveSem3D
