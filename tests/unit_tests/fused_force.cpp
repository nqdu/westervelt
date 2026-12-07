// The merged strain+force / displacement+force routines against the separate ones they
// replace in the solvers' compute_forces():
//   compute_internal_force_el      = compute_strain_el      + compute_internal_force_from_strain_el
//   compute_pml_internal_force_el  = compute_pml_strain_el  + compute_pml_internal_force_from_strain_el
//   compute_internal_force_ac       = compute_displ_ac       + compute_internal_force_from_displ_ac
//   compute_pml_internal_force_ac   = compute_pml_displ_ac   + compute_pml_internal_force_from_displ_ac
// Host: the merged loops run the same per-element bodies, so every output must be
// bit-identical. Device: one merged kernel against the two separate kernels; strain /
// displ and the PML memory variables are formed by the same arithmetic, the force only
// differs by the order of the atomic additions on element faces.
// Every case: nonzero offset, two launches, weak-discontinuity elements where the
// routine takes them; the PML cases also nonzero offset_pml, Newmark and RK.

#include "kernels/elastic.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/constituitive.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"
#include "tensor.hpp"

#include <gtest/gtest.h>
#include <fmt/base.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

using namespace WaveSem3D;
using constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;

namespace {

constexpr int NGLL2 = NGLL * NGLL;
#ifdef WSEM_USE_CURVSYS
constexpr int NRS = NDIM*NDIM, NRT = NDIM*NDIM*NDIM, NN_EL = NDIM*NDIM, NN_AC = NDIM*NDIM;
#else
constexpr int NRS = NDIM, NRT = NDIM, NN_EL = NDIM, NN_AC = NDIM;
#endif

// element ranges: regular [0, NREG), PML [NREG, NSPEC); jacomat/jacodet are indexed by
// ispec + OFFSET, the PML arrays by ispec - NREG
constexpr int NSPEC = 37, NREG = 13, NABS = NSPEC - NREG, OFFSET = 5, NGLOB_EL = NSPEC + OFFSET;

/**
 * @brief a chain of NSPEC elements along x sharing faces, random fields, with the
 *        trailing GLL extent N (NGLLEM on the host, NGLL3PAD on the device)
 */
struct Case {
    size_t N;
    int ndof, nwd = 0;
    std::vector<int> conn, lookup, conn_wd;
    std::vector<Real> jacomat, jacodet, kappa, mu, rho;
    std::vector<Real> displ, chi, displ_wd, chi_wd;
    std::vector<Real> coef, coef_rk, Rsum, Rtrans;
    // state: written or updated by the routines
    std::vector<Real> strain, el_grad, el_N, el_Nrhs, el_M, el_Mrhs, el_force;
    std::vector<Real> ac_displ, ac_grad, ac_N, ac_Nrhs, ac_M, ac_Mrhs, ac_force;

    explicit Case(size_t n) : N(n)
    {
        std::mt19937 rng(2468);
        auto fill = [&](std::vector<Real> &v, size_t sz, double lo, double hi) {
            std::uniform_real_distribution<double> U(lo, hi);
            v.resize(sz);
            for(auto &x : v) x = (Real)U(rng);
        };
        const int nx = NSPEC * (NGLL - 1) + 1;
        ndof = nx * NGLL * NGLL;
        conn.assign((size_t)NSPEC * N, 0);
        for(int e = 0; e < NSPEC; ++e) {
            for(int k = 0; k < NGLL; ++k) for(int j = 0; j < NGLL; ++j) for(int i = 0; i < NGLL; ++i)
                conn[e * N + (k * NGLL + j) * NGLL + i] = (k * NGLL + j) * nx + e * (NGLL - 1) + i;
            for(size_t q = NGLLEM; q < N; ++q) conn[e * N + q] = conn[e * N + NGLLEM - 1];
        }
        // weak discontinuity on every 4th element (regular and PML), on its k = 0 face
        lookup.assign(NSPEC, -1);
        for(int e = 0; e < NSPEC; ++e) if(e % 4 == 1) lookup[e] = nwd++;
        conn_wd.assign((size_t)nwd * N, -1);
        for(int w = 0; w < nwd; ++w) for(int q = 0; q < NGLL2; ++q) conn_wd[w * N + q] = w * NGLL2 + q;

        fill(jacomat, (size_t)NGLOB_EL * NDIM * NDIM * N, -0.2, 0.2);
        for(size_t e = 0; e < (size_t)NGLOB_EL; ++e)
        for(int a = 0; a < NDIM; ++a) for(size_t q = 0; q < N; ++q) jacomat[((e * NDIM + a) * NDIM + a) * N + q] += 1;
        fill(jacodet, (size_t)NGLOB_EL * N, 0.8, 1.2);
        fill(kappa, (size_t)NSPEC * N, 2.5, 3.5);
        fill(mu, (size_t)NSPEC * N, 0.7, 1.3);
        fill(rho, (size_t)NSPEC * N, 0.8, 1.2);
        fill(displ, (size_t)ndof * NDIM, -1, 1);
        fill(chi, (size_t)ndof, -1, 1);
        fill(displ_wd, (size_t)nwd * NGLL2 * NDIM, -0.2, 0.2);
        fill(chi_wd, (size_t)nwd * NGLL2, -0.2, 0.2);
        // Newmark (c0,c1,c2), shape(NABS,3,NDIM,N); RK beta, shape(NABS,1,NDIM,N)
        fill(coef, (size_t)NABS * 3 * NDIM * N, 0.0, 0.05);
        for(size_t e = 0; e < (size_t)NABS; ++e) for(int c = 0; c < NDIM; ++c) for(size_t q = 0; q < N; ++q)
            coef[((e * 3 + 0) * NDIM + c) * N + q] += 0.8;
        fill(coef_rk, (size_t)NABS * NDIM * N, 0.1, 0.5);
        fill(Rsum, (size_t)NABS * NRS * N, 0.9, 1.1);
        fill(Rtrans, (size_t)NABS * NRT * N, -0.1, 0.1);

        strain.assign((size_t)NSPEC * 6 * N, 0);
        fill(el_grad, (size_t)NABS * NDIM * NDIM * N, -0.1, 0.1);
        fill(el_N, (size_t)NABS * NDIM * NN_EL * N, -0.1, 0.1);
        el_Nrhs.assign(el_N.size(), 0);
        fill(el_M, (size_t)NABS * NDIM * NDIM * N, -0.1, 0.1);
        fill(el_Mrhs, el_M.size(), -0.1, 0.1);
        el_force.assign((size_t)ndof * NDIM, 0);
        ac_displ.assign((size_t)NSPEC * NDIM * N, 0);
        fill(ac_grad, (size_t)NABS * NDIM * N, -0.1, 0.1);
        fill(ac_N, (size_t)NABS * NN_AC * N, -0.1, 0.1);
        ac_Nrhs.assign(ac_N.size(), 0);
        fill(ac_M, (size_t)NABS * NDIM * N, -0.1, 0.1);
        fill(ac_Mrhs, ac_M.size(), -0.1, 0.1);
        ac_force.assign((size_t)ndof, 0);
    }
};

double relmax(const std::vector<Real> &a, const std::vector<Real> &b)
{
    double num = 0, den = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, (double)std::fabs(a[i] - b[i]));
        den = std::max(den, (double)std::fabs(b[i]));
    }
    return num / (den > 0 ? den : 1);
}

/**
 * @brief views over one Case's arrays: the host vectors themselves (P == NGLLEM) or
 *        their device copies (P == NGLL3PAD). Calls the separate or the merged routines
 *        on two launches each.
 */
struct Views {
    size_t P; int ndof, nwd;
    const int *conn, *lookup, *conn_wd;
    const Real *jacomat, *jacodet, *kappa, *mu, *rho, *displ, *chi, *displ_wd, *chi_wd;
    const Real *coef, *coef_rk, *Rsum, *Rtrans;
    Real *strain, *el_grad, *el_N, *el_Nrhs, *el_M, *el_Mrhs, *el_force;
    Real *ac_displ, *ac_grad, *ac_N, *ac_Nrhs, *ac_M, *ac_Mrhs, *ac_force;
    bool gpu;

    View<const Real,4> vcoef(bool rk) const
    { return rk ? View<const Real,4>(coef_rk, NABS, 1, NDIM, P) : View<const Real,4>(coef, NABS, 3, NDIM, P); }
    kernels::LinearElastic model() const
    { return kernels::LinearElastic(View<const Real,2>(kappa, NSPEC, P), View<const Real,2>(mu, NSPEC, P)); }

    // two launches over [a, b), split at a third
    template<class F> static void split(int a, int b, F f) { const int m = a + (b - a) / 3; f(a, m - a); f(m, b - m); }

    void elastic(bool merged) const
    {
        View<const Real,2> u(displ, ndof, NDIM);
        View<const Real,4> jm(jacomat, NGLOB_EL, NDIM, NDIM, P);
        View<const Real,2> jd(jacodet, NGLOB_EL, P);
        View<const int,2> cn(conn, NSPEC, P);
        View<const int,1> lk(lookup, NSPEC);
        View<const int,2> cw(conn_wd, nwd, P);
        View<const Real,3> uw(displ_wd, nwd, NGLL2, NDIM);
        View<Real,3> st(strain, NSPEC, 6, P);
        View<Real,2> f(el_force, ndof, NDIM);
        const auto m = model();
        split(0, NREG, [&](int s, int n) {
            if(merged) kernels::compute_internal_force_el(m, u, jd, jm, cn, lk, cw, uw, st, f, s, n, OFFSET, gpu);
            else {
                kernels::compute_strain_el(u, jm, cn, lk, cw, uw, st, s, n, OFFSET, gpu);
                kernels::compute_internal_force_from_strain_el(m, st, jd, jm, cn, f, s, n, OFFSET, gpu);
            }
        });
    }

    void elastic_pml(bool merged, bool rk) const
    {
        View<const Real,2> u(displ, ndof, NDIM);
        View<const Real,4> jm(jacomat, NGLOB_EL, NDIM, NDIM, P);
        View<const Real,2> jd(jacodet, NGLOB_EL, P);
        View<const int,2> cn(conn, NSPEC, P);
        View<const Real,3> rs(Rsum, NABS, NRS, P), rt(Rtrans, NABS, NRT, P);
        View<Real,3> st(strain, NSPEC, 6, P);
        View<Real,4> g(el_grad, NABS, NDIM, NDIM, P), Nv(el_N, NABS, NDIM, NN_EL, P), Nr(el_Nrhs, NABS, NDIM, NN_EL, P);
        View<Real,4> Mv(el_M, NABS, NDIM, NDIM, P), Mr(el_Mrhs, NABS, NDIM, NDIM, P);
        View<Real,2> f(el_force, ndof, NDIM);
        const auto m = model();
        const auto cf = vcoef(rk);
        split(NREG, NSPEC, [&](int s, int n) {
            if(merged) kernels::compute_pml_internal_force_el(m, u, jd, jm, cn, cf, rs, rt, st, g, Nv, Nr, Mv, Mr, f,
                                                            s, n, OFFSET, NREG, rk, gpu);
            else {
                kernels::compute_pml_strain_el(u, jm, cn, cf, rs, rt, st, g, Nv, Nr, s, n, OFFSET, NREG, rk, gpu);
                kernels::compute_pml_internal_force_from_strain_el(m, st, Mv, cf, rs, rt, Mr, jd, jm, cn, f, s, n, OFFSET, NREG, rk, gpu);
            }
        });
    }

    void acoustic(bool merged) const
    {
        View<const Real,1> c(chi, ndof);
        View<const Real,2> r(rho, NSPEC, P);
        View<const Real,4> jm(jacomat, NGLOB_EL, NDIM, NDIM, P);
        View<const Real,2> jd(jacodet, NGLOB_EL, P);
        View<const int,2> cn(conn, NSPEC, P);
        View<const int,1> lk(lookup, NSPEC);
        View<const int,2> cw(conn_wd, nwd, P);
        View<const Real,2> cwd(chi_wd, nwd, NGLL2);
        View<Real,3> d(ac_displ, NSPEC, NDIM, P);
        View<Real,1> f(ac_force, ndof);
        split(0, NREG, [&](int s, int n) {
            if(merged) kernels::compute_internal_force_ac(c, r, jd, jm, cn, lk, cw, cwd, d, f, s, n, OFFSET, gpu);
            else {
                kernels::compute_displ_ac(c, r, jm, cn, lk, cw, cwd, d, s, n, OFFSET, gpu);
                kernels::compute_internal_force_from_displ_ac(d, jd, jm, cn, f, s, n, OFFSET, gpu);
            }
        });
    }

    void acoustic_pml(bool merged, bool rk) const
    {
        View<const Real,1> c(chi, ndof);
        View<const Real,2> r(rho, NSPEC, P);
        View<const Real,4> jm(jacomat, NGLOB_EL, NDIM, NDIM, P);
        View<const Real,2> jd(jacodet, NGLOB_EL, P);
        View<const int,2> cn(conn, NSPEC, P);
        View<const int,1> lk(lookup, NSPEC);
        View<const int,2> cw(conn_wd, nwd, P);
        View<const Real,2> cwd(chi_wd, nwd, NGLL2);
        View<const Real,3> rs(Rsum, NABS, NRS, P), rt(Rtrans, NABS, NRT, P);
        View<Real,3> d(ac_displ, NSPEC, NDIM, P);
        View<Real,3> g(ac_grad, NABS, NDIM, P), Nv(ac_N, NABS, NN_AC, P), Nr(ac_Nrhs, NABS, NN_AC, P);
        View<Real,3> Mv(ac_M, NABS, NDIM, P), Mr(ac_Mrhs, NABS, NDIM, P);
        View<Real,1> f(ac_force, ndof);
        const auto cf = vcoef(rk);
        split(NREG, NSPEC, [&](int s, int n) {
            if(merged) kernels::compute_pml_internal_force_ac(c, r, jd, jm, cn, lk, cw, cwd, cf, rs, rt,
                                                           d, g, Nv, Nr, Mv, Mr, f, s, n, OFFSET, NREG, rk, gpu);
            else {
                kernels::compute_pml_displ_ac(c, r, jm, cn, lk, cw, cwd, cf, rs, rt, d, g, Nv, Nr,
                                              s, n, OFFSET, NREG, rk, gpu);
                kernels::compute_pml_internal_force_from_displ_ac(cf, rs, rt, jd, jm, cn, d, Mv, Mr, f, s, n, OFFSET, NREG, rk, gpu);
            }
        });
    }
};

Views host_views(Case &c)
{
    return Views{c.N, c.ndof, c.nwd, c.conn.data(), c.lookup.data(), c.conn_wd.data(),
                 c.jacomat.data(), c.jacodet.data(), c.kappa.data(), c.mu.data(), c.rho.data(),
                 c.displ.data(), c.chi.data(), c.displ_wd.data(), c.chi_wd.data(),
                 c.coef.data(), c.coef_rk.data(), c.Rsum.data(), c.Rtrans.data(),
                 c.strain.data(), c.el_grad.data(), c.el_N.data(), c.el_Nrhs.data(), c.el_M.data(),
                 c.el_Mrhs.data(), c.el_force.data(),
                 c.ac_displ.data(), c.ac_grad.data(), c.ac_N.data(), c.ac_Nrhs.data(), c.ac_M.data(),
                 c.ac_Mrhs.data(), c.ac_force.data(), false};
}

// the state arrays of one routine family, by name
using State = std::vector<std::pair<const char*, std::vector<Real> Case::*>>;
const State EL_STATE = {{"strain", &Case::strain}, {"force", &Case::el_force}};
const State EL_PML_STATE = {{"strain", &Case::strain}, {"pml_grad", &Case::el_grad}, {"pml_N", &Case::el_N},
                            {"pml_N_rhs", &Case::el_Nrhs}, {"pml_M", &Case::el_M},
                            {"pml_M_rhs", &Case::el_Mrhs}, {"force", &Case::el_force}};
const State AC_STATE = {{"displ", &Case::ac_displ}, {"force", &Case::ac_force}};
const State AC_PML_STATE = {{"displ", &Case::ac_displ}, {"pml_grad", &Case::ac_grad}, {"pml_N", &Case::ac_N},
                            {"pml_N_rhs", &Case::ac_Nrhs}, {"pml_M", &Case::ac_M},
                            {"pml_M_rhs", &Case::ac_Mrhs}, {"force", &Case::ac_force}};

// runs separate then merged from the same initial state; returns the per-array difference.
// `unwritten` names an array the run does not touch (pml_N_rhs under Newmark)
template<class Run>
std::vector<double> host_compare(const State &state, Run run, const char *unwritten = nullptr)
{
    Case ref(NGLLEM), mrg(NGLLEM);
    run(host_views(ref), false);
    run(host_views(mrg), true);
    std::vector<double> e;
    for(auto &[name, m] : state) {
        if(!unwritten || std::string(name) != unwritten) {
            EXPECT_GT(relmax(ref.*m, std::vector<Real>((ref.*m).size(), 0)), 0) << name << " never written";
        }
        e.push_back(relmax(mrg.*m, ref.*m));
    }
    return e;
}

} // namespace

TEST(FusedForce, HostElasticBitIdentical)
{
    auto e = host_compare(EL_STATE, [](const Views &v, bool m) { v.elastic(m); });
    for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << EL_STATE[i].first;
}

TEST(FusedForce, HostElasticPmlBitIdentical)
{
    for(int rk = 0; rk < 2; ++rk) {
        auto e = host_compare(EL_PML_STATE, [rk](const Views &v, bool m) { v.elastic_pml(m, rk); },
                              rk ? nullptr : "pml_N_rhs");
        for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << EL_PML_STATE[i].first << " rk=" << rk;
    }
}

TEST(FusedForce, HostAcousticBitIdentical)
{
    auto e = host_compare(AC_STATE, [](const Views &v, bool m) { v.acoustic(m); });
    for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << AC_STATE[i].first;
}

TEST(FusedForce, HostAcousticPmlBitIdentical)
{
    for(int rk = 0; rk < 2; ++rk) {
        auto e = host_compare(AC_PML_STATE, [rk](const Views &v, bool m) { v.acoustic_pml(m, rk); },
                              rk ? nullptr : "pml_N_rhs");
        for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << AC_PML_STATE[i].first << " rk=" << rk;
    }
}

// the weak-discontinuity jump must reach the result, or the tests above would not see it
TEST(FusedForce, HostWeakDiscontinuityIsExercised)
{
    Case a(NGLLEM), b(NGLLEM);
    std::fill(b.displ_wd.begin(), b.displ_wd.end(), 0);
    std::fill(b.chi_wd.begin(), b.chi_wd.end(), 0);
    host_views(a).elastic(true);  host_views(b).elastic(true);
    host_views(a).acoustic(true); host_views(b).acoustic(true);
    EXPECT_GT(relmax(a.strain, b.strain), 1e-3);
    EXPECT_GT(relmax(a.ac_displ, b.ac_displ), 1e-3);
}

#ifdef WSEM_USE_GPU
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

void init_device()
{
    static bool done = false;
    if(!done) { gpu::initialize(true); done = true; }
    gpu::GPU_MODE = true;
    libgll::to_device();
}

/// device copies of a Case (padded layout), freed on destruction
struct DeviceCase {
    Case &c;
    std::vector<void*> owned;

    template<class T> T *put(const std::vector<T> &h)
    {
        T *d = nullptr;
        gpuErrchk(gpu::allocate(d, std::max<size_t>(h.size(), 1)));
        if(!h.empty()) gpuErrchk(gpu::copy(d, h.data(), h.size(), 0));
        owned.push_back(d);
        return d;
    }
    template<class T> void get(std::vector<T> &h, const T *d) { gpuErrchk(gpu::copy(h.data(), d, h.size(), 1)); }

    Views v;
    explicit DeviceCase(Case &cs) : c(cs)
    {
        v = Views{c.N, c.ndof, c.nwd, put(c.conn), put(c.lookup), put(c.conn_wd),
                  put(c.jacomat), put(c.jacodet), put(c.kappa), put(c.mu), put(c.rho),
                  put(c.displ), put(c.chi), put(c.displ_wd), put(c.chi_wd),
                  put(c.coef), put(c.coef_rk), put(c.Rsum), put(c.Rtrans),
                  put(c.strain), put(c.el_grad), put(c.el_N), put(c.el_Nrhs), put(c.el_M),
                  put(c.el_Mrhs), put(c.el_force),
                  put(c.ac_displ), put(c.ac_grad), put(c.ac_N), put(c.ac_Nrhs), put(c.ac_M),
                  put(c.ac_Mrhs), put(c.ac_force), true};
    }
    ~DeviceCase() { for(void *p : owned) (void)gpu::free_device(p); }

    void download()
    {
        get(c.strain, v.strain); get(c.el_grad, v.el_grad); get(c.el_N, v.el_N);
        get(c.el_Nrhs, v.el_Nrhs); get(c.el_M, v.el_M); get(c.el_Mrhs, v.el_Mrhs);
        get(c.el_force, v.el_force);
        get(c.ac_displ, v.ac_displ); get(c.ac_grad, v.ac_grad); get(c.ac_N, v.ac_N);
        get(c.ac_Nrhs, v.ac_Nrhs); get(c.ac_M, v.ac_M); get(c.ac_Mrhs, v.ac_Mrhs);
        get(c.ac_force, v.ac_force);
    }
};

// the force sums element contributions with atomics in no fixed order; everything else
// is formed by the same arithmetic in both versions
constexpr double FORCE_TOL = sizeof(Real) == 4 ? 1e-5 : 1e-12;
constexpr double STATE_TOL = sizeof(Real) == 4 ? 1e-6 : 1e-14;

template<class Run>
void device_compare(const char *what, const State &state, Run run, const char *unwritten = nullptr)
{
    GpuModeGuard guard;
    init_device();
    Case ref(gpu::NGLL3PAD), mrg(gpu::NGLL3PAD);
    {
        DeviceCase d(ref);
        run(d.v, false);
        gpu::sync_compute_stream();
        d.download();
    }
    {
        DeviceCase d(mrg);
        run(d.v, true);
        gpu::sync_compute_stream();
        d.download();
    }
    for(auto &[name, m] : state) {
        const double e = relmax(mrg.*m, ref.*m);
        fmt::print("{}: {} max |merged - separate| / max |separate| = {:.3e}\n", what, name, e);
        if(!unwritten || std::string(name) != unwritten) {
            EXPECT_GT(relmax(ref.*m, std::vector<Real>((ref.*m).size(), 0)), 0) << name << " never written";
        }
        EXPECT_LE(e, std::string(name) == "force" ? FORCE_TOL : STATE_TOL) << what << " " << name;
    }
}

} // namespace

TEST(FusedForceDevice, Elastic)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("elastic", EL_STATE, [](const Views &v, bool m) { v.elastic(m); });
}

TEST(FusedForceDevice, ElasticPml)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("elastic PML Newmark", EL_PML_STATE, [](const Views &v, bool m) { v.elastic_pml(m, false); },
                   "pml_N_rhs");
    device_compare("elastic PML RK", EL_PML_STATE, [](const Views &v, bool m) { v.elastic_pml(m, true); });
}

TEST(FusedForceDevice, Acoustic)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("acoustic", AC_STATE, [](const Views &v, bool m) { v.acoustic(m); });
}

TEST(FusedForceDevice, AcousticPml)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("acoustic PML Newmark", AC_PML_STATE, [](const Views &v, bool m) { v.acoustic_pml(m, false); },
                   "pml_N_rhs");
    device_compare("acoustic PML RK", AC_PML_STATE, [](const Views &v, bool m) { v.acoustic_pml(m, true); });
}
#endif

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    libgll::initialize();      // the host GLL tables; GPU_MODE is off, so no device copy yet
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
