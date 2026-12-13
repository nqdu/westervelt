#include "solver/heat/smooth.hpp"
#include "solver/heat/HeatSolver.hpp"
#include "database/database.hpp"
#include "kernels/utils.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>

namespace WaveSem3D
{
namespace pde_smooth
{

namespace {

// the domains a kernel file can carry, in frechet.h5 group order
constexpr int DOMAINS[] = {
    static_cast<int>(MaterialType::FLUID),
    static_cast<int>(MaterialType::SOLID),
    static_cast<int>(MaterialType::POROUS),
};

// |z_hat x r_hat| below this: the horizontal frame is undefined (pole)
constexpr double POLE_EPS = 1e-6;

int local_nspec(const Mesh &mesh, int iph)
{
    const auto &b = mesh.material_batches[iph];
    return b.cnt_reg_mpi + b.cnt_pml_mpi + b.cnt_reg_inner + b.cnt_pml_inner;
}

} // namespace

std::string check_options(const Options &opt)
{
    for(int k = 0; k < 3; k ++) {
        if(!std::isfinite(opt.sigma[k]) || opt.sigma[k] < 0) {
            return "xpde_smooth: the sigmas must be finite and >= 0";
        }
    }
#ifdef WSEM_USE_CURVSYS
    if(!opt.spherical) {
        return "xpde_smooth: this is a WSEM_USE_CURVSYS build, so the mesh is a spherical "
               "(cube2sph) one: pass --spherical and give the sigmas as "
               "SIGMA_R SIGMA_THETA SIGMA_PHI";
    }
#endif
    return "";
}

std::string describe_sigmas(const Options &opt)
{
    if(opt.spherical) {
        return fmt::format("sigmas (--spherical): SIGMA_R = {:g}, SIGMA_THETA = {:g}, "
                           "SIGMA_PHI = {:g} (r, north-south, east-west)",
                           opt.sigma[0], opt.sigma[1], opt.sigma[2]);
    }
    return fmt::format("sigmas (Cartesian): SIGMA_X = {:g}, SIGMA_Y = {:g}, SIGMA_Z = {:g}",
                       opt.sigma[0], opt.sigma[1], opt.sigma[2]);
}

Schedule make_schedule(double hmin, const std::array<double,3> &sigma_nondim)
{
    Schedule s;
    s.hmin = hmin;
    s.cmax = hmin * hmin / 9.0;
    const double smax = std::max({sigma_nondim[0], sigma_nondim[1], sigma_nondim[2]});
    if(smax <= 0 || s.cmax <= 0) {
        s.nt = 0;
        return s;
    }
    // the largest sigma takes cmax, rounded so that sigma_k^2 = 2 c_k nt exactly
    s.nt = static_cast<int>(std::ceil(smax * smax / (2.0 * s.cmax)));
    for(int k = 0; k < 3; k ++) {
        s.c[k] = sigma_nondim[k] * sigma_nondim[k] / (2.0 * s.nt);
    }
    return s;
}

bool diffusion_tensor(const double x[3], const double c[3], bool spherical, double D[6])
{
    if(!spherical) {
        D[0] = c[0]; D[1] = c[1]; D[2] = c[2];
        D[3] = D[4] = D[5] = 0;
        return true;
    }

    const double r = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
    if(r == 0) {
        // the centre: no radial direction, so only an isotropic D is defined
        const bool iso = (c[0] == c[1] && c[1] == c[2]);
        D[0] = D[1] = D[2] = iso ? c[0] : 0.;
        D[3] = D[4] = D[5] = 0;
        return iso;
    }
    const double rh[3] = {x[0] / r, x[1] / r, x[2] / r};

    // e_phi = z_hat x r_hat / |z_hat x r_hat|
    double ep[3] = {-rh[1], rh[0], 0.};
    const double pn = std::sqrt(ep[0]*ep[0] + ep[1]*ep[1]);

    auto set = [&](auto Dij) {
        D[0] = Dij(0,0); D[1] = Dij(1,1); D[2] = Dij(2,2);
        D[3] = Dij(0,1); D[4] = Dij(0,2); D[5] = Dij(1,2);
    };

    if(pn < POLE_EPS) {
        // pole: the horizontal frame is undefined, which does not matter for an
        // isotropic horizontal part, D = c_r r r^T + c_h (I - r r^T)
        if(c[1] != c[2]) {
            D[0] = D[1] = D[2] = D[3] = D[4] = D[5] = 0;
            return false;
        }
        const double ch = c[1];
        set([&](int i, int j) {
            return c[0] * rh[i] * rh[j] + ch * ((i == j ? 1. : 0.) - rh[i] * rh[j]);
        });
        return true;
    }
    ep[0] /= pn; ep[1] /= pn;

    // e_theta = e_phi x r_hat (points south, increasing colatitude)
    const double et[3] = {
        ep[1] * rh[2] - ep[2] * rh[1],
        ep[2] * rh[0] - ep[0] * rh[2],
        ep[0] * rh[1] - ep[1] * rh[0] };

    set([&](int i, int j) {
        return c[0] * rh[i] * rh[j] + c[1] * et[i] * et[j] + c[2] * ep[i] * ep[j];
    });
    return true;
}

double domain_min_spacing(const Mesh &mesh, int iph)
{
    using namespace constants;
    auto INDEX2GLL = [](int k,int j,int i) {
        return k * NGLLX * NGLLY + j * NGLLX + i;
    };

    // as HeatSolver::check_simu_parameters: the distance between neighbouring
    // GLL points along each element line
    double dx_min = std::numeric_limits<double>::infinity();
    const int istart = mesh.material_batches[iph].start_index;
    const int nspec = local_nspec(mesh, iph);
    for(int ispec = istart; ispec < istart + nspec; ispec ++) {
        for(int iz = 0; iz < NGLLZ; iz ++) {
        for(int iy = 0; iy < NGLLY; iy ++) {
        for(int ix = 0; ix < NGLLX; ix ++) {
            const int i0 = mesh.conn(ispec, INDEX2GLL(iz,iy,ix));
            auto dist_to = [&](int jz,int jy,int jx) {
                const int i1 = mesh.conn(ispec, INDEX2GLL(jz,jy,jx));
                double d2 = 0;
                for(int c = 0; c < NDIM; c ++) {
                    const double dd = (double)mesh.globcoord(i0,c) - (double)mesh.globcoord(i1,c);
                    d2 += dd * dd;
                }
                if(d2 > 0) dx_min = std::min(dx_min, std::sqrt(d2));
            };
            if(ix + 1 < NGLLX) dist_to(iz,iy,ix+1);
            if(iy + 1 < NGLLY) dist_to(iz,iy+1,ix);
            if(iz + 1 < NGLLZ) dist_to(iz+1,iy,ix);
        }}}
    }

    double dx_glob = 0;
    mpi::allreduce(&dx_min, &dx_glob, 1, MPI_MIN);
    return dx_glob;
}

int fill_conductivity(const Mesh &mesh, int iph, const std::array<double,3> &c,
                      bool spherical, MaterialHeat &heat)
{
    using namespace constants;
    if(spherical && !heat.has_offdiag()) heat.allocate_offdiag();

    int nbad = 0;
    const int istart = mesh.material_batches[iph].start_index;
    const int nspec = local_nspec(mesh, iph);
    for(int ispec = istart; ispec < istart + nspec; ispec ++) {
        for(int q = 0; q < NGLLEM; q ++) {
            const int inode = mesh.conn(ispec, q);
            const double x[3] = {(double)mesh.globcoord(inode,0),
                                 (double)mesh.globcoord(inode,1),
                                 (double)mesh.globcoord(inode,2)};
            double D[6];
            if(!diffusion_tensor(x, c.data(), spherical, D)) nbad ++;
            for(int d = 0; d < NDIM; d ++) {
                heat.xkappa_T(ispec, d, q) = (Real)D[d];
            }
            if(spherical) {
                for(int d = 0; d < 3; d ++) {
                    heat.xkappa_T_off(ispec, d, q) = (Real)D[3 + d];
                }
            }
        }
    }
    return nbad;
}

DomainReport smooth_domain(const Mesh &mesh, int iph, const Options &opt,
                           const std::vector<View<Real,2>> &kernels)
{
    using namespace constants;
    const std::string err = check_options(opt);
    if(!err.empty()) mpi::abort(err + "\n");

    const int myrank = mpi::rank();
    const bool talk = opt.verbose && myrank == 0;
    const std::string dname = IO::material_name(iph);
    const auto tstart = std::chrono::steady_clock::now();

    const int istart = mesh.material_batches[iph].start_index;
    const int nspec = local_nspec(mesh, iph);
    const int ndof = mesh.ndof;
    for(const auto &k : kernels) {
        if(k.extent(0) != (size_t)nspec || k.extent(1) != (size_t)NGLLEM) {
            mpi::abort(fmt::format("pde_smooth::smooth_domain: a {} kernel has shape ({},{}), "
                                   "expected ({},{})\n", dname, k.extent(0), k.extent(1),
                                   nspec, NGLLEM));
        }
    }

    DomainReport rep;

    // ---- schedule, in mesh units ---------------------------------------------
    const double L = mesh.SCALE_LENGTH;
    const std::array<double,3> sig = {opt.sigma[0] / L, opt.sigma[1] / L, opt.sigma[2] / L};
    const double hmin = domain_min_spacing(mesh, iph);
    if(!(hmin > 0) || !std::isfinite(hmin)) {
        mpi::abort(fmt::format("pde_smooth: the {} domain has no elements\n", dname));
    }
    rep.sched = make_schedule(hmin, sig);
    const Schedule &S = rep.sched;
    if(talk) {
        fmt::print("\n---- smoothing the {} domain ({} kernel{}) ----\n", dname,
                   kernels.size(), kernels.size() == 1 ? "" : "s");
        fmt::print("  hmin = {:g} (physical {:g}), cmax = hmin^2/9 = {:g}\n",
                   S.hmin, S.hmin * L, S.cmax);
        fmt::print("  nt = {}, dt = 1, c = ({:g}, {:g}, {:g}) [mesh units]\n",
                   S.nt, S.c[0], S.c[1], S.c[2]);
        fmt::print("  sigma = sqrt(2 c nt) = ({:g}, {:g}, {:g}) (physical)\n",
                   std::sqrt(2 * S.c[0] * S.nt) * L, std::sqrt(2 * S.c[1] * S.nt) * L,
                   std::sqrt(2 * S.c[2] * S.nt) * L);
    }

    // ---- the heat material: this domain only, rho*cv = 1, k = D -----------------
    auto heat = std::make_unique<MaterialHeat>();
    heat->initialize(mesh.nelmnts);
    detail::fill(heat->Cvxrho, 0.0);
    detail::fill(heat->xkappa_T, 0.0);
    detail::fill(heat->xalpha_T, 0.0);
    for(int ispec = istart; ispec < istart + nspec; ispec ++) {
        for(int q = 0; q < NGLLEM; q ++) heat->Cvxrho(ispec, q) = 1;
    }
    {
        const int nbad = fill_conductivity(mesh, iph, S.c, opt.spherical, *heat);
        int nbad_glob = 0;
        mpi::allreduce(&nbad, &nbad_glob, 1, MPI_SUM);
        if(nbad_glob > 0) {
            mpi::abort(fmt::format(
                "pde_smooth: {} GLL point(s) of the {} domain lie on the polar axis (or at "
                "the centre), where the (theta, phi) frame is undefined, and "
                "SIGMA_THETA != SIGMA_PHI. Use equal horizontal sigmas for this mesh.\n",
                nbad_glob, dname));
        }
    }
    heat->phys_mask.fill(0);
    heat->phys_mask[iph] = 1;
    heat->SCALE_LENGTH = L;
    heat->T0 = 0;
    heat->to_device();

    MaterialDatabase db;
    db.set_heat_material(std::move(heat));

    // ---- the solver: forward Euler, natural boundaries, no sources ---------------
    SolverConfig param{};
    param.nt = S.nt;
    param.dt = 1;
    param.TIME_SCHEME = TimeSchemeOption::NEWMARK; // HeatSolver::iterate_time, forward Euler
    param.NT_CHECK = opt.nt_check;
    param.SAVE_SNAPSHOT = false;

    HeatSolver solver;
    solver.build(&mesh, &db, param);
    solver.use_boundary_conditions = false;
    solver.initialize();
    if(S.nt > 0) solver.check_simu_parameters();  // the stability guard

    // ---- lumped mass of this domain (host), for the projection -------------------
    std::vector<Real> h_mass(ndof, 0);
    for(int ispec = istart; ispec < istart + nspec; ispec ++) {
        for(int q = 0; q < NGLLEM; q ++) {
            h_mass[mesh.conn(ispec, q)] += mesh.jacodet(ispec, q) * libgll::wgll_elem[q];
        }
    }
    mesh.synchronize(h_mass.data(), 1);

    // ---- absorbing-layer node mask (0 on every node an abs element touches) -------
    MemoryPool pool;
    View<Real,1> d_mask;
    bool use_mask = false;
    if(!opt.keep_abs) {
        int nabs = 0;
        if(mesh.is_abs.size() == (size_t)mesh.nelmnts) {
            for(int ispec = istart; ispec < istart + nspec; ispec ++) nabs += mesh.is_abs[ispec] != 0;
        }
        int nabs_glob = 0;
        mpi::allreduce(&nabs, &nabs_glob, 1, MPI_SUM);
        if(nabs_glob > 0) {
            use_mask = true;
            std::vector<Real> h_mask(ndof, 0);
            for(int ispec = istart; ispec < istart + nspec; ispec ++) {
                if(mesh.is_abs[ispec] == 0) continue;
                for(int q = 0; q < NGLLEM; q ++) h_mask[mesh.conn(ispec, q)] = 1;
            }
            mesh.synchronize(h_mask.data(), 1);
            for(int i = 0; i < ndof; i ++) h_mask[i] = h_mask[i] > 0 ? Real(0) : Real(1);
            d_mask = pool.addDevice<Real>("pde_smooth/mask", ndof);
            detail::deep_copy(d_mask, View<Real,1>(h_mask.data(), ndof));
            if(talk) {
                fmt::print("  {} absorbing-layer element(s): their nodes are set to 0 "
                           "after every step (--keep_abs to keep them)\n", nabs_glob);
            }
        }
    }

    // ---- each kernel: project, diffuse, gather back -----------------------------
    std::vector<Real> h_theta(ndof, 0);
    auto v_theta = View<Real,1>(h_theta.data(), ndof);
    auto minmax_all = [&](const View<Real,2> &k) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for(int i = 0; i < nspec; i ++) {
            for(int q = 0; q < NGLLEM; q ++) {
                lo = std::min(lo, (double)k(i, q));
                hi = std::max(hi, (double)k(i, q));
            }
        }
        double glo, ghi;
        mpi::allreduce(&lo, &glo, 1, MPI_MIN);
        mpi::allreduce(&hi, &ghi, 1, MPI_MAX);
        return std::array<double,2>{glo, ghi};
    };

    for(size_t ik = 0; ik < kernels.size(); ik ++) {
        const View<Real,2> &k = kernels[ik];
        const auto in = minmax_all(k);

        // mass-weighted projection: s_i = sum_e (k w J) / sum_e (w J)
        std::fill(h_theta.begin(), h_theta.end(), Real(0));
        for(int i = 0; i < nspec; i ++) {
            const int ispec = istart + i;
            for(int q = 0; q < NGLLEM; q ++) {
                h_theta[mesh.conn(ispec, q)] +=
                    k(i, q) * mesh.jacodet(ispec, q) * libgll::wgll_elem[q];
            }
        }
        mesh.synchronize(h_theta.data(), 1);
        for(int i = 0; i < ndof; i ++) {
            h_theta[i] = h_mass[i] > 0 ? h_theta[i] / h_mass[i] : Real(0);
        }
        detail::deep_copy(solver.theta, v_theta);

        for(int it = 0; it < S.nt; it ++) {
            solver.iterate_time(it);
            if(use_mask) kernels::apply_massinv(solver.theta, d_mask, gpu::GPU_MODE);

            if(opt.nt_check > 0 && ((it + 1) % opt.nt_check == 0 || it + 1 == S.nt)) {
                const Real m = solver.check_stability();   // collective
                if(!std::isfinite(m)) {
                    mpi::abort(fmt::format("pde_smooth: the {} smoothing diverged at step {}\n",
                                           dname, it + 1));
                }
                if(talk) {
                    fmt::print("  {} kernel {}: step {} / {}, max |s| = {:g}\n",
                               dname, ik, it + 1, S.nt, m);
                }
            }
        }

        if(gpu::GPU_MODE) gpu::sync_compute_stream();
        detail::deep_copy(v_theta, solver.theta);
        for(int i = 0; i < nspec; i ++) {
            const int ispec = istart + i;
            for(int q = 0; q < NGLLEM; q ++) {
                k(i, q) = h_theta[mesh.conn(ispec, q)];
            }
        }
        const auto out = minmax_all(k);
        rep.minmax.push_back({in[0], in[1], out[0], out[1]});
        if(talk) {
            fmt::print("  {} kernel {}: min/max before {:g} {:g}, after {:g} {:g}\n",
                       dname, ik, in[0], in[1], out[0], out[1]);
        }
    }

    rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tstart).count();
    if(talk) fmt::print("  {} domain done in {:.3g} s\n", dname, rep.seconds);
    return rep;
}

void run(const Mesh &mesh, const Options &opt, const std::vector<std::string> &names,
         const std::string &input, const std::string &output)
{
    using namespace constants;
    const int myrank = mpi::rank();
    const std::string err = check_options(opt);
    if(!err.empty()) mpi::abort(err + "\n");

    // ---- files ------------------------------------------------------------------
    int ok = 1;
    std::string msg;
    if(myrank == 0) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if(!fs::exists(input)) {
            ok = 0; msg = "xpde_smooth: INPUT_H5 " + input + " does not exist";
        }
        else if(fs::exists(output) && fs::equivalent(input, output, ec)) {
            ok = 0; msg = "xpde_smooth: OUTPUT_H5 must not be INPUT_H5 (" + input + ")";
        }
    }
    mpi::bcast(&ok, 1, 0);
    if(!ok) mpi::abort(msg + "\n");
    if(names.empty()) mpi::abort("xpde_smooth: no kernel name given\n");

    if(myrank == 0 && opt.verbose) {
        fmt::print("\nxpde_smooth: {}\n", describe_sigmas(opt));
        fmt::print("  physical length unit: mesh SCALE_LENGTH = {:g}\n", (double)mesh.SCALE_LENGTH);
        fmt::print("  absorbing layers: {}\n", opt.keep_abs ? "kept (--keep_abs)" : "zeroed every step");
        fmt::print("  kernels:");
        for(const auto &n : names) fmt::print(" {}", n);
        fmt::print("\n  {} -> {}\n", input, output);
    }

    // ---- which (domain, name) pairs the file has: one decision, on every rank -----
    const int ndom = sizeof(DOMAINS) / sizeof(DOMAINS[0]);
    const int nnames = names.size();
    HDF5File fin(input, "r");
    std::vector<int> present(ndom * nnames, 0);
    for(int d = 0; d < ndom; d ++) {
        std::vector<std::string> objs;
        fin.inquire_grp(IO::material_name(DOMAINS[d]), objs);
        for(int n = 0; n < nnames; n ++) {
            present[d * nnames + n] =
                std::find(objs.begin(), objs.end(), names[n]) != objs.end() ? 1 : 0;
        }
    }
    mpi::bcast(present.data(), (int64_t)present.size(), 0);
    for(int n = 0; n < nnames; n ++) {
        int any = 0;
        for(int d = 0; d < ndom; d ++) any |= present[d * nnames + n];
        if(!any) {
            mpi::abort("xpde_smooth: kernel '" + names[n] + "' is in none of the fluid/, "
                       "solid/, porous/ groups of " + input + "\n");
        }
    }

    // ---- read, collectively -------------------------------------------------------
    std::array<int,3> nspec{}, nspec_glob{};
    for(int d = 0; d < ndom; d ++) {
        nspec[d] = local_nspec(mesh, DOMAINS[d]);
        mpi::allreduce(&nspec[d], &nspec_glob[d], 1, MPI_SUM);
    }
    std::vector<std::vector<std::vector<Real>>> data(ndom, std::vector<std::vector<Real>>(nnames));
    for(int d = 0; d < ndom; d ++) {
        const std::string grp = IO::material_group(static_cast<MaterialType>(DOMAINS[d]));
        for(int n = 0; n < nnames; n ++) {
            if(!present[d * nnames + n]) continue;
            std::vector<hsize_t> dims;
            fin.has_var(grp + names[n], dims);
            if(dims.size() != 2 || dims[0] != (hsize_t)nspec_glob[d] || dims[1] != (hsize_t)NGLLEM) {
                std::string shape;
                for(auto v : dims) shape += (shape.empty() ? "" : ",") + std::to_string(v);
                mpi::abort(fmt::format(
                    "xpde_smooth: {}{} in {} has shape ({}), but this mesh has {} {} elements "
                    "of {} GLL points: the kernel file must come from the same mesh and "
                    "the same number of MPI ranks\n", grp, names[n], input, shape,
                    nspec_glob[d], IO::material_name(DOMAINS[d]), NGLLEM));
            }
            auto &buf = data[d][n];
            buf.assign(std::max<size_t>(1, (size_t)nspec[d] * NGLLEM), Real(0));
            fin.get_var(grp + names[n], buf.data(), {nspec[d], NGLLEM});
        }
    }
    fin.close();

    // ---- smooth, domain by domain ---------------------------------------------------
    for(int d = 0; d < ndom; d ++) {
        std::vector<View<Real,2>> views;
        for(int n = 0; n < nnames; n ++) {
            if(present[d * nnames + n]) {
                views.emplace_back(data[d][n].data(), (size_t)nspec[d], (size_t)NGLLEM);
            }
        }
        if(views.empty()) continue;
        if(myrank == 0 && opt.verbose) {
            fmt::print("\n{}: ", IO::material_name(DOMAINS[d]));
            for(int n = 0; n < nnames; n ++) {
                if(present[d * nnames + n]) fmt::print("{} ", names[n]);
            }
            fmt::print("\n");
        }
        smooth_domain(mesh, DOMAINS[d], opt, views);
    }

    // ---- write ------------------------------------------------------------------
    HDF5File fout(output, "w");
    const double sigma[3] = {opt.sigma[0], opt.sigma[1], opt.sigma[2]};
    const bool spherical = opt.spherical, keep_abs = opt.keep_abs;
    fout.put_attr("pde_smooth_sigma", sigma, 3);
    fout.put_attr("pde_smooth_spherical", &spherical, 1);
    fout.put_attr("pde_smooth_keep_abs", &keep_abs, 1);
    for(int d = 0; d < ndom; d ++) {
        bool any = false;
        for(int n = 0; n < nnames; n ++) any = any || present[d * nnames + n];
        if(!any) continue;
        const std::string grp = IO::material_group(static_cast<MaterialType>(DOMAINS[d]));
        fout.create_group(grp);
        int nel = nspec[d];
        fout.put_var(grp + "nelmnts", &nel, {1});
        for(int n = 0; n < nnames; n ++) {
            if(!present[d * nnames + n]) continue;
            fout.put_var(grp + names[n], data[d][n].data(), {nspec[d], NGLLEM});
        }
    }
    fout.close();
    if(myrank == 0 && opt.verbose) {
        fmt::print("\nsmoothed kernels written to {}\n", output);
    }
}

} // namespace pde_smooth
} // namespace WaveSem3D
