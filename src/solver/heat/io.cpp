#include "solver/heat/HeatSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"

#include <fmt/format.h>

#include <chrono>
#include <cmath>
#include <type_traits>
#include <filesystem>
#include <fstream>
#include <vector>

namespace WaveSem3D {

/**
 * @brief largest |theta| anywhere, reduced across ranks
 */
Real HeatSolver::
check_stability() const
{
    std::vector<Real> buf(ndof);
    auto h_theta = View<Real,1>(buf.data(), ndof);
    detail::deep_copy(h_theta, theta);

    Real local_max = 0;
    for(int i = 0; i < ndof; i ++) {
        local_max = std::max(local_max, std::abs(h_theta(i)));
    }

    Real global_max = 0;
    mpi::allreduce(&local_max, &global_max, 1, MPI_MAX);

    return global_max;
}

/**
 * @brief report the diffusion number and check the explicit stability limit
 *
 * The forward-Euler step of iterate_time() is stable only for
 *     alpha * dt / dx^2 <~ 1/2,   alpha = k / (rho cv),
 * and dx here is the *GLL* spacing, which is several times smaller than the
 * element size -- the limit is far more restrictive than the CFL condition the
 * wave solvers report. Crank-Nicolson is unconditionally stable, so it only gets
 * an informational line.
 */
void HeatSolver::
check_simu_parameters() const
{
    using namespace constants;

    const int myrank = mpi::rank();
    const auto *mat = mat_db_->heat();

    auto INDEX2GLL = [](int k,int j,int i) {
        return k * NGLLX * NGLLY + j * NGLLX + i;
    };

    // smallest node spacing and largest diffusivity over the active elements.
    // With an off-diagonal conductivity the largest diffusivity is bounded by
    // the Gershgorin row sum instead of the largest diagonal entry.
    const bool has_off = mat->has_offdiag();
    Real dx_min = std::numeric_limits<Real>::infinity();
    Real alpha_max = 0;
    const int nphys = static_cast<int>(MaterialType::SIZE);
    for(int iph = 0; iph < nphys; iph ++) {
        if(enable_phys[iph] == 0) continue;
        const auto &batch = mesh_->material_batches[iph];
        const int istart = batch.start_index;
        const int nspec  = batch.cnt_reg_mpi + batch.cnt_pml_mpi +
                           batch.cnt_reg_inner + batch.cnt_pml_inner;
        for(int ispec = istart; ispec < istart + nspec; ispec ++) {
            for(int q = 0; q < NGLLEM; q ++) {
                const Real rhocv = mat->Cvxrho(ispec,q);
                if(rhocv > 0) {
                    if(!has_off) {
                        for(int d = 0; d < NDIM; d ++) {
                            alpha_max = std::max(alpha_max, mat->xkappa_T(ispec,d,q) / rhocv);
                        }
                    }
                    else {
                        // full tensor: Gershgorin row sums bound its largest
                        // eigenvalue (conservative). k_off = (kxy, kxz, kyz)
                        const Real kxy = std::abs(mat->xkappa_T_off(ispec,0,q));
                        const Real kxz = std::abs(mat->xkappa_T_off(ispec,1,q));
                        const Real kyz = std::abs(mat->xkappa_T_off(ispec,2,q));
                        const Real row[NDIM] = {
                            std::abs(mat->xkappa_T(ispec,0,q)) + kxy + kxz,
                            std::abs(mat->xkappa_T(ispec,1,q)) + kxy + kyz,
                            std::abs(mat->xkappa_T(ispec,2,q)) + kxz + kyz };
                        for(int d = 0; d < NDIM; d ++) {
                            alpha_max = std::max(alpha_max, row[d] / rhocv);
                        }
                    }
                }
            }

            // node spacing along each edge of the element, from the global
            // coordinates of neighbouring GLL points
            for(int iz = 0; iz < NGLLZ; iz ++) {
            for(int iy = 0; iy < NGLLY; iy ++) {
            for(int ix = 0; ix < NGLLX; ix ++) {
                const int i0 = mesh_->conn(ispec, INDEX2GLL(iz,iy,ix));
                auto dist_to = [&](int jz,int jy,int jx) {
                    const int i1 = mesh_->conn(ispec, INDEX2GLL(jz,jy,jx));
                    Real d2 = 0;
                    for(int c = 0; c < NDIM; c ++) {
                        const Real dd = mesh_->globcoord(i0,c) - mesh_->globcoord(i1,c);
                        d2 += dd * dd;
                    }
                    if(d2 > 0) dx_min = std::min(dx_min, (Real)std::sqrt(d2));
                };
                if(ix + 1 < NGLLX) dist_to(iz,iy,ix+1);
                if(iy + 1 < NGLLY) dist_to(iz,iy+1,ix);
                if(iz + 1 < NGLLZ) dist_to(iz+1,iy,ix);
            }}}
        }
    }

    Real dx_glob = 0, alpha_glob = 0;
    mpi::allreduce(&dx_min, &dx_glob, 1, MPI_MIN);
    mpi::allreduce(&alpha_max, &alpha_glob, 1, MPI_MAX);

    if(dx_glob <= 0 || !std::isfinite(dx_glob) || alpha_glob <= 0) {
        if(myrank == 0) {
            fmt::print("\nHeatSolver::check_simu_parameters: no active heat "
                       "elements, nothing to check\n");
        }
        return;
    }

    const Real diff_number = alpha_glob * dt_ / (dx_glob * dx_glob);
    // Crank-Nicolson and the monolithic TASI step are both unconditionally
    // stable; only forward Euler and RK have a diffusion limit to respect.
    const bool explicit_scheme = (param_->TIME_SCHEME == TimeSchemeOption::NEWMARK ||
                                  param_->TIME_SCHEME == TimeSchemeOption::RK);

    if(myrank == 0) {
        fmt::print("\nHeat simulation parameters\n");
        fmt::print("  max diffusivity alpha = {:g}\n", alpha_glob);
        fmt::print("  min GLL spacing dx    = {:g}\n", dx_glob);
        fmt::print("  dt                    = {:g}\n", dt_);
        fmt::print("  diffusion number alpha*dt/dx^2 = {:g}\n", diff_number);
        fmt::print("  diffusion length sqrt(4*alpha*T) over the whole run = {:g}\n",
                   std::sqrt(4 * alpha_glob * dt_ * nstep));
    }

    // 1/2 in 1D, 1/(2*NDIM) for the 3D explicit operator
    const Real limit = (Real)0.5 / NDIM;
    if(explicit_scheme && diff_number > limit) {
        const Real dt_max = limit * dx_glob * dx_glob / alpha_glob;
        std::string info = fmt::format(
            "HeatSolver::check_simu_parameters: the explicit scheme is unstable "
            "here.\n  diffusion number {:g} exceeds the limit {:g}; use dt <= {:g}, "
            "or switch simulation.time_scheme to \"CrankNicolson\", which is "
            "unconditionally stable.",
            diff_number, limit, dt_max);
        mpi::abort(info);
    }
}

/**
 * @brief assemble a global element-wise field for snapshot output
 * @param name field name, "temperature"
 * @param glob_field output, shape(nelmnts,NGLLEM)
 */
void HeatSolver::
assemble_global_field(const std::string &name, Real *glob_field) const
{
    using namespace constants;

    if(name != "temperature") {
        mpi::abort("HeatSolver::assemble_global_field: only \"temperature\" is "
                   "supported, got " + name);
    }

    std::vector<Real> buf(ndof);
    auto h_theta = View<Real,1>(buf.data(), ndof);
    detail::deep_copy(h_theta, theta);

    const Real T0 = mat_db_->heat()->T0;
    for(int ispec = 0; ispec < mesh_->nelmnts; ispec ++) {
        for(int q = 0; q < NGLLEM; q ++) {
            // theta is the perturbation T - T0, snapshots carry the total
            glob_field[(size_t)ispec * NGLLEM + q] = T0 + h_theta(mesh_->conn(ispec,q));
        }
    }
}

/**
 * @brief write one snapshot of the temperature field
 * @param it current time step
 */
void HeatSolver::
write_snapshot(int it)
{
    using constants::NGLLEM;

    std::vector<Real> buffer_vec((size_t)mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);
    this->assemble_global_field("temperature", buffer.data_handle());

    const std::string app = fmt::format("{:0{}d}", it, IO::FORMATTED_SNAPSHOT_BASE);
    std::string basename = IO::OUTPUT_DIR + "/snap_" + IO::HEAT_SUFFIX + "_it" + app;

    if(param_->SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);
        vtkwriter.write_header_volume(filename, param_->SNAPSHOT_HIGH_RESOLUTION);
        vtkwriter.write_data_volume(buffer.data_handle(), "temperature",
                                    filename, param_->SNAPSHOT_HIGH_RESOLUTION);
    }
    else {
        const std::string filename = basename + ".h5";
        HDF5File fs(filename,"w");
        fs.put_var("temperature", buffer.data_handle(), {mesh_->nelmnts, NGLLEM});
        fs.close();
    }
}

/**
 * @brief write one receiver's time series as its own dataset, from rank 0 alone
 *
 * A plain independent HDF5 write: create_or_open_dataset() and H5Dwrite() carry
 * no MPI, unlike HDF5File::put_var(). Mirrors write_seismogram_h5() in
 * solver/elastic/seismograms.cpp, for the same reason.
 */
static void write_series_h5(HDF5File &fs, const std::string &dset,
                            const Real *data, int npts)
{
    hid_t h5type = std::is_same_v<Real,double> ? H5T_NATIVE_DOUBLE
                                               : H5T_NATIVE_FLOAT;

    hsize_t glob_dims[1] = {(hsize_t)npts};
    hid_t dset_id = fs.create_or_open_dataset(dset, 1, h5type, glob_dims);
    H5Dwrite(dset_id, h5type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
    H5Dclose(dset_id);
}

/**
 * @brief write the receiver time series to OUTPUT_FILES/seismograms_heat.h5
 *
 * One flat dataset "<net>.<sta>.T" per receiver, holding the whole run: a heat
 * run records a single scalar per receiver, so the buffer is small enough that
 * the chunked, restartable machinery the wave solvers use buys nothing here.
 *
 * Receivers are gathered to rank 0 and written there, as in
 * ElasticSolver::write_seismograms. Two rules follow from that, and getting
 * either wrong deadlocks the run rather than producing a bad file:
 *
 *  - open/create_group/put_attr/close carry an internal barrier, so EVERY rank
 *    must enter them, even one holding no receiver.
 *  - the per-receiver write must NOT go through HDF5File::put_var, which is
 *    collective too (get_slab_loc does an MPI_Allgather): rank 0 would call it
 *    once per receiver in the whole run while the others called it not at all.
 *    write_series_h5() below does the independent rank-0 write instead, exactly
 *    as ElasticSolver's write_seismogram_h5() does.
 */
void HeatSolver::
write_seismograms() const
{
    const int myrank = mpi::rank();
    const int nprocs = mpi::size();

    int nrecvs_glob = 0;
    mpi::sum_all(&nrecvs, &nrecvs_glob, 1);
    if(nrecvs_glob == 0) return;

    // pull the series back from the device
    std::vector<Real> buf((size_t)nstep * std::max(nrecvs,1));
    auto h_seismo = View<Real,3>(buf.data(), nstep, std::max(nrecvs,1), 1);
    if(nrecvs > 0) detail::deep_copy(h_seismo, seismo_theta);

    const Real T0 = mat_db_->heat()->T0;
    const std::string h5name = IO::OUTPUT_DIR + "/seismograms_" + IO::HEAT_SUFFIX + ".h5";

    HDF5File fs;
    fs.open(h5name,"w");
    fs.create_group("header");
    fs.put_attr("header/delta", &dt_, 1);
    fs.put_attr("header/t0", &t0_, 1);
    fs.put_attr("header/npts", &nstep, 1);
    fs.put_attr("header/nrecvs", &nrecvs_glob, 1);
    fs.put_attr("header/T0", &T0, 1);

    // the output carries theta = T - T0 itself, not the total temperature (T0 is
    // in header/T0): in single precision T0 + theta would round theta to the
    // spacing of floats near T0 (3e-5 at T0 = 300), which swamps a small theta and
    // any finite difference of it (tests/adjoint_fd). Snapshots still carry T.
    auto pack = [&](int ir, std::vector<Real> &out) {
        out.resize(nstep);
        for(int it = 0; it < nstep; it ++) out[it] = h_seismo(it,ir,0);
    };

    constexpr int TAG_N = 2000, TAG_LEN = 2001, TAG_NAME = 2002, TAG_DATA = 2003;

    if(myrank == 0) {
        std::vector<Real> series;
        for(int ir = 0; ir < nrecvs; ir ++) {
            pack(ir, series);
            write_series_h5(fs, recv_names[ir] + ".T", series.data(), nstep);
        }

        for(int src = 1; src < nprocs; src ++) {
            int rn = 0;
            mpi::recv(&rn,1,src,TAG_N);
            for(int ir = 0; ir < rn; ir ++) {
                int len = 0;
                mpi::recv(&len,1,src,TAG_LEN);
                std::string name(len,'\0');
                mpi::recv(name.data(),len,src,TAG_NAME);
                series.resize(nstep);
                mpi::recv(series.data(),nstep,src,TAG_DATA);
                write_series_h5(fs, name + ".T", series.data(), nstep);
            }
        }
    }
    else {
        std::vector<Real> series;
        mpi::send(&nrecvs,1,0,TAG_N);
        for(int ir = 0; ir < nrecvs; ir ++) {
            int len = (int)recv_names[ir].size();
            mpi::send(&len,1,0,TAG_LEN);
            mpi::send(recv_names[ir].data(),len,0,TAG_NAME);
            pack(ir, series);
            mpi::send(series.data(),nstep,0,TAG_DATA);
        }
    }

    fs.close();

    if(myrank == 0) {
        fmt::print("\nheat seismograms written to {}\n", h5name);
    }
}

void HeatSolver::
finalize()
{
    // a reconstruction ('C') or an adjoint run ('A') recorded nothing, and must not
    // overwrite the forward run's seismograms
    if(SIMU_TYPE == 'F') this->write_seismograms();
}

/**
 * @brief one time step, dispatching on the configured scheme
 */
void HeatSolver::
iterate_time_dispatch(int it,bool interp_seismograms)
{
    if(param_->TIME_SCHEME == TimeSchemeOption::CRANK_NICOLSON) {
        this->iterate_time_cn(it, interp_seismograms);
    }
    else {
        this->iterate_time(it, interp_seismograms);
    }
}

/**
 * @brief forward simulation: time loop, snapshots and progress reporting
 */
void HeatSolver::
run()
{
    const int nt = nstep;
    const int myrank = mpi::rank();
    auto start = std::chrono::steady_clock::now();

    if(myrank == 0) {
        fmt::print("\ntime scheme: {}, nt = {}, dt = {}\n",
                   param_->time_scheme_name(), nt, param_->dt);
    }

    for(int it = 0; it < nt; it ++) {
        this->iterate_time_dispatch(it, true);

        // save snapshot
        if(param_->SAVE_SNAPSHOT && ((it + 1) % param_->NT_SNAP == 0 || it == nt-1)) {
            this->write_snapshot(it);
        }

        // check stability and print info
        if(it == 4 || (it + 1) % param_->NT_CHECK == 0 || it == nt-1) {
            auto end = std::chrono::steady_clock::now();
            const Real maxnorm = this->check_stability();
            if(myrank == 0) {
                float time_elapsed = std::chrono::duration<float>(end-start).count();
                time_elapsed /= (it + 1);
                fmt::print("\nfinished {} out of {}: {:.2f}%\n",
                           it + 1, nt, it * 100. / (nt-1));
                fmt::print("average running time for each step is {} seconds\n",
                           time_elapsed);
                fmt::print("max |theta| = {}\n", maxnorm);
                if(param_->TIME_SCHEME == TimeSchemeOption::CRANK_NICOLSON) {
                    fmt::print("CG iterations on the last step = {}\n", cg_iters_last);
                }
            }
            if(!std::isfinite(maxnorm)) {
                mpi::abort("HeatSolver::run: the temperature field "
                           "has diverged, see check_simu_parameters()");
            }
        }
    }
}

/**
 * @brief SIMU_TYPE 'A': read the temperature adjoint sources into stf_adj
 *
 * OUTPUT_FILES/seismograms_adj_heat.h5 holds one dataset "<net>.<sta>.T" per
 * receiver, the layout of seismograms_heat.h5, forward in time; without the file
 * there is no temperature adjoint source (all zero). The adjoint run
 * starts at the end of the record, so sample g of the table is file sample
 * nstep-1-g. Each rank reads its own receivers with an independent (serial)
 * open of the file; nothing here is collective.
 *
 * The file holds dL/dtheta of a misfit integrated over physical time, with
 * theta as seismograms_heat.h5 records it, the solver's own theta (it is not
 * rescaled on output). The heat equation's time is the wave solvers' one,
 * physical / scale_t, so the load is the file's value times scale_t (see
 * ElasticSolver::adj_window_ for the displacement counterpart).
 */
void HeatSolver::
read_adjoint_sources_()
{
    const int n = std::max(nrecvs, 1);
    stf_adj = pool_.addDevice<Real>("HeatSolver/stf_adj", n, 1, nstep);
    detail::fill(stf_adj, 0.0);

    // temperature is rarely observed: without the file the run has no temperature
    // adjoint source, rather than failing
    const std::string h5name = IO::OUTPUT_DIR + "/seismograms_adj_" + IO::HEAT_SUFFIX + ".h5";
    if(!std::filesystem::exists(h5name)) {
        if(mpi::rank() == 0) {
            fmt::print("\nHeatSolver: no {}, no temperature adjoint sources\n", h5name);
        }
        return;
    }
    if(nrecvs == 0) return;

    std::vector<Real> table((size_t)nrecvs * nstep, Real(0));
    hid_t file = H5Fopen(h5name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if(file < 0) {
        mpi::abort_rank(mpi::rank(), "HeatSolver: cannot open adjoint source file " + h5name);
    }
    const hid_t h5type = std::is_same_v<Real,double> ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    std::vector<Real> trace(nstep);
    for(int ir = 0; ir < nrecvs; ir ++) {
        const std::string dset = recv_names[ir] + ".T";
        hid_t id = H5Dopen2(file, dset.c_str(), H5P_DEFAULT);
        if(id < 0) {
            mpi::abort_rank(mpi::rank(), "HeatSolver: " + h5name + " has no dataset " + dset);
        }
        hid_t space = H5Dget_space(id);
        const hssize_t npts = H5Sget_simple_extent_npoints(space);
        H5Sclose(space);
        if(npts != nstep) {
            mpi::abort_rank(mpi::rank(), "HeatSolver: " + dset + " in " + h5name + " has " +
                            std::to_string(npts) + " samples, the run has " +
                            std::to_string(nstep));
        }
        H5Dread(id, h5type, H5S_ALL, H5S_ALL, H5P_DEFAULT, trace.data());
        H5Dclose(id);
        for(int g = 0; g < nstep; g ++) {
            table[(size_t)ir * nstep + g] = trace[nstep - 1 - g];
        }
    }
    H5Fclose(file);

    const Real scale_t = mesh_->SCALE_LENGTH *
                         std::sqrt(mat_db_->SCALE_RHO / mat_db_->SCALE_MODULUS);
    for(auto &v : table) v *= scale_t;
    detail::deep_copy(stf_adj, View<const Real,3>(table.data(), nrecvs, 1, nstep));
}

} // namespace WaveSem3D
