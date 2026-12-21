#include "solver/TASI/TASI.hpp"

#include "kernels/acoustic.hpp"
#include "kernels/elastic.hpp"
#include "kernels/heat_eq.hpp"
#include "kernels/spmat_blas.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"

#include <stdexcept>
#include <vector>

namespace WaveSem3D
{

namespace {

// inv_count for parallel_dot: 1/(number of ranks sharing this dof). A field of
// ones summed through the field's own halo counts them directly in the field's
// numbering; with no halo every dof is this rank's alone. `ncomp` wide, so a
// flattened vector field carries the right weight per entry.
/**
 * @brief 1 / (number of ranks sharing each dof), written into `dst`
 *
 * The exchange has to run on `dst`, i.e. on the DEVICE copy under gpu_mode:
 * PhysicsHalo::sync_data packs the field with a GPU kernel, so handing it a
 * host std::vector's pointer is an invalid device read. That fault does not
 * report here -- it is sticky, and surfaces as a std::bad_alloc out of the next
 * device allocation, which is a long way from the cause.
 *
 * The counting and the reciprocal stay on the host (there is no reciprocal
 * kernel, and this runs once at setup), so the price is three small copies.
 *
 * @param dst already-allocated, shape(ndof * ncomp); device under gpu_mode
 */
void build_inv_count(PhysicsHalo *halo, int64_t ndof, int ncomp, View<Real,1> dst)
{
    const int64_t n = ndof * ncomp;
    std::vector<Real> w((size_t)n, Real(1));
    if(halo != nullptr) {
        detail::deep_copy(dst, View<const Real,1>(w.data(), n));
        halo->sync_data(View<Real,2>(dst.data_handle(), ndof, ncomp));
        detail::deep_copy(View<Real,1>(w.data(), n), dst);
    }
    for(auto &v : w) v = Real(1) / v;
    detail::deep_copy(dst, View<const Real,1>(w.data(), n));
}

} // namespace


SpMatOpElasticBlock::SpMatOpElasticBlock(
    const Mesh *mesh, const MaterialSolid *mat,
    View<const int,2> conn, View<const Real,2> rmass,
    int elem_offset, int nspec_mpi, int nspec_inner,
    Real a0, PhysicsHalo *halo)
    : mesh_(mesh), mat_(mat), conn_(conn), rmass_(rmass),
      elem_offset_(elem_offset), nspec_mpi_(nspec_mpi), nspec_inner_(nspec_inner),
      a0_(a0), halo_(halo)
{
    if(mesh_ == nullptr || mat_ == nullptr) {
        throw std::runtime_error("SpMatOpElasticBlock error: null mesh or material.");
    }
    if(mat_->ATTENUATION) {
        throw std::runtime_error(
            "SpMatOpElasticBlock error: the material has attenuation. The viscoelastic "
            "law advances its memory variables while forming the stress, so applying it "
            "inside a Krylov solve would march them once per iteration on Krylov "
            "vectors. Use the elastic law, or extend this block to a form that keeps "
            "the memory variables outside the operator.");
    }

    const int64_t ndof = rmass_.extent(0);
    nrows = ncols = ndof * constants::NDIM;

    const int nspec = nspec_mpi_ + nspec_inner_;
    // N, not NGLLEM: an ELEMENT-shaped device array is padded, because the
    // kernels index it with the padded GLL stride (one thread per padded point).
    // Sizing it NGLLEM is right on the host and writes past the end of the
    // allocation on the device -- compute-sanitizer reported exactly that, one
    // byte past a 1000*6*125 buffer in compute_strain_el_kernel.
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : constants::NGLLEM;
    strain_  = pool_.addDevice<Real>("SpMatOpElasticBlock/strain", nspec, 6, N);
    mass_ws_ = pool_.addDevice<Real>("SpMatOpElasticBlock/mass_ws", ndof, constants::NDIM);

    inv_count_ = pool_.addDevice<Real>("SpMatOpElasticBlock/inv_count",
                                       ndof * constants::NDIM);
    build_inv_count(halo_, ndof, constants::NDIM, inv_count_);

    // a0*M + K with a symmetric K and a diagonal M
    is_symmetric_ = true;
}

void SpMatOpElasticBlock::apply_stiffness(View<const Real,1> x, View<Real,1> y) const
{
    using constants::NDIM;
    const int64_t ndof = rmass_.extent(0);

    View<const Real,2> x2(x.data_handle(), ndof, NDIM);
    View<Real,2>       y2(y.data_handle(), ndof, NDIM);

    detail::fill(y, 0.0, gpu::stream_compute);

    // Two batches so the halo exchange of the boundary contribution overlaps the
    // interior one, matching ElasticSolver::compute_forces. The discontinuity-BC
    // views are left empty: a driven boundary is a load, not part of the operator.
    const View<const int,1> no_elem_lookup{};
    const View<const int,2> no_conn_wd{};
    const View<const Real,3> no_displ_wd{};

    auto model = mat_->ANISOTROPY ? kernels::LinearElastic(mat_->d_xcij)
                                  : kernels::LinearElastic(mat_->d_xkappa, mat_->d_xmu);

    for(int batch = 0; batch < 2; ++batch) {
        const int start = (batch == 0) ? 0 : nspec_mpi_;
        const int count = (batch == 0) ? nspec_mpi_ : nspec_inner_;
        if(count > 0) {
            kernels::compute_strain_el(
                x2, mesh_->d_jacomat, conn_,
                no_elem_lookup, no_conn_wd, no_displ_wd,
                strain_, start, count, elem_offset_, gpu::GPU_MODE);
            kernels::compute_internal_force_from_strain_el(
                model, strain_, mesh_->d_jacodet, mesh_->d_jacomat, conn_,
                y2, start, count, elem_offset_, gpu::GPU_MODE);
        }
        if(batch == 0 && halo_ != nullptr) halo_->async_send(y2);
    }
    if(halo_ != nullptr) halo_->async_update(y2);

    // the force kernels accumulate -K u, so flip the sign to get +K u
    kernels::spmat_scal(Real(-1), y, gpu::GPU_MODE);
}

void SpMatOpElasticBlock::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    this->apply_stiffness(x, y);

    // ... then add a0*M u, with the lumped (diagonal) mass
    View<const Real,2> x2(x.data_handle(), rmass_.extent(0), constants::NDIM);
    detail::deep_copy(mass_ws_, x2, gpu::stream_compute);
    View<Real,1> mass_flat(mass_ws_.data_handle(), ncols);
    kernels::apply_massinv(mass_flat, View<const Real,1>(rmass_.data_handle(), ncols),
                           gpu::GPU_MODE);
    kernels::spmat_axpy(a0_, mass_flat, y, gpu::GPU_MODE);
}


SpMatOpAcousticBlock::SpMatOpAcousticBlock(
    const Mesh *mesh, const MaterialFluid *mat,
    View<const int,2> conn, View<const Real,1> rmass,
    int elem_offset, int nspec_mpi, int nspec_inner,
    Real a0, PhysicsHalo *halo)
    : mesh_(mesh), mat_(mat), conn_(conn), rmass_(rmass),
      elem_offset_(elem_offset), nspec_mpi_(nspec_mpi), nspec_inner_(nspec_inner),
      a0_(a0), halo_(halo)
{
    if(mesh_ == nullptr || mat_ == nullptr) {
        throw std::runtime_error("SpMatOpAcousticBlock error: null mesh or material.");
    }
    if(mat_->ATTENUATION) {
        throw std::runtime_error(
            "SpMatOpAcousticBlock error: the material has attenuation; its memory "
            "variables cannot be advanced from inside a Krylov solve. See "
            "SpMatOpElasticBlock for the same restriction.");
    }

    const int64_t ndof = rmass_.extent(0);
    nrows = ncols = ndof;

    const int nspec = nspec_mpi_ + nspec_inner_;
    // N, not NGLLEM -- see the note in SpMatOpElasticBlock's constructor
    const int N = gpu::GPU_MODE ? gpu::NGLL3PAD : constants::NGLLEM;
    displ_   = pool_.addDevice<Real>("SpMatOpAcousticBlock/displ", nspec,
                                     constants::NDIM, N);
    mass_ws_ = pool_.addDevice<Real>("SpMatOpAcousticBlock/mass_ws", ndof);

    inv_count_ = pool_.addDevice<Real>("SpMatOpAcousticBlock/inv_count", ndof);
    build_inv_count(halo_, ndof, 1, inv_count_);

    is_symmetric_ = true;
}

void SpMatOpAcousticBlock::apply_stiffness(View<const Real,1> x, View<Real,1> y) const
{
    detail::fill(y, 0.0, gpu::stream_compute);

    const View<const int,1> no_elem_lookup{};
    const View<const int,2> no_conn_wd{};
    const View<const Real,2> no_chi_wd{};

    View<Real,2> y2(y.data_handle(), ncols, 1);

    for(int batch = 0; batch < 2; ++batch) {
        const int start = (batch == 0) ? 0 : nspec_mpi_;
        const int count = (batch == 0) ? nspec_mpi_ : nspec_inner_;
        if(count > 0) {
            // displ here is grad(chi)/rho, the acoustic solver's intermediate
            kernels::compute_displ_ac(
                x, mat_->d_xrho, mesh_->d_jacomat, conn_,
                no_elem_lookup, no_conn_wd, no_chi_wd,
                displ_, start, count, elem_offset_, gpu::GPU_MODE);
            kernels::compute_internal_force_from_displ_ac(
                displ_, mesh_->d_jacodet, mesh_->d_jacomat, conn_,
                y, start, count, elem_offset_, gpu::GPU_MODE);
        }
        if(batch == 0 && halo_ != nullptr) halo_->async_send(y2);
    }
    if(halo_ != nullptr) halo_->async_update(y2);

    kernels::spmat_scal(Real(-1), y, gpu::GPU_MODE);
}

void SpMatOpAcousticBlock::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    this->apply_stiffness(x, y);

    detail::deep_copy(mass_ws_, x, gpu::stream_compute);
    kernels::apply_massinv(mass_ws_, rmass_, gpu::GPU_MODE);
    kernels::spmat_axpy(a0_, mass_ws_, y, gpu::GPU_MODE);
}


SpMatOpHeatBlock::SpMatOpHeatBlock(
    const Mesh *mesh, const MaterialDatabase *db, const uint8_t *enable_phys,
    View<const Real,1> rmass, Real b0, PhysicsHalo *halo)
    : mesh_(mesh), db_(db), enable_phys_(enable_phys), rmass_(rmass),
      b0_(b0), halo_(halo)
{
    if(mesh_ == nullptr || db_ == nullptr || enable_phys_ == nullptr) {
        throw std::runtime_error("SpMatOpHeatBlock error: null mesh, database or mask.");
    }
    if(db_->heat() == nullptr) {
        throw std::runtime_error(
            "SpMatOpHeatBlock error: the database carries no heat model. Add a `heat` "
            "entry to every region heat.materials selects in config.yaml.");
    }

    nrows = ncols = rmass_.extent(0);
    mass_ws_ = pool_.addDevice<Real>("SpMatOpHeatBlock/mass_ws", nrows);

    inv_count_ = pool_.addDevice<Real>("SpMatOpHeatBlock/inv_count", nrows);
    build_inv_count(halo_, nrows, 1, inv_count_);

    // b0*C + K with a symmetric K and a diagonal C
    is_symmetric_ = true;
}

void SpMatOpHeatBlock::apply_stiffness(View<const Real,1> x, View<Real,1> y) const
{
    detail::fill(y, 0.0, gpu::stream_compute);

    View<Real,2> y2(y.data_handle(), ncols, 1);

    // two batches, so the halo exchange of the boundary contribution overlaps
    // the interior one -- the shape HeatSolver::compute_forces uses
    accumulate_heat_stiffness(*mesh_, *db_, enable_phys_, x, y, 0, gpu::GPU_MODE);
    if(halo_ != nullptr) halo_->async_send(y2);
    accumulate_heat_stiffness(*mesh_, *db_, enable_phys_, x, y, 1, gpu::GPU_MODE);
    if(halo_ != nullptr) halo_->async_update(y2);

    // the conduction kernel accumulates -K theta, so flip the sign to get +K
    kernels::spmat_scal(Real(-1), y, gpu::GPU_MODE);
}

void SpMatOpHeatBlock::Adotx(View<const Real,1> x, View<Real,1> y) const
{
    this->apply_stiffness(x, y);

    // ... then add b0*C theta, with the lumped (diagonal) heat capacity
    detail::deep_copy(mass_ws_, x, gpu::stream_compute);
    kernels::apply_massinv(mass_ws_, rmass_, gpu::GPU_MODE);
    kernels::spmat_axpy(b0_, mass_ws_, y, gpu::GPU_MODE);
}

} // namespace WaveSem3D
