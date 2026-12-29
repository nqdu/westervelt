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

#include "database/database.hpp"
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
#include <cstdint>
#include <limits>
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
    std::vector<Real> strain, el_N, el_Nrhs, el_M, el_Mrhs, el_force;
    std::vector<Real> ac_displ, ac_N, ac_Nrhs, ac_M, ac_Mrhs, ac_force;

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
        fill(el_N, (size_t)NABS * NDIM * NN_EL * N, -0.1, 0.1);
        el_Nrhs.assign(el_N.size(), 0);
        fill(el_M, (size_t)NABS * NDIM * NDIM * N, -0.1, 0.1);
        el_Mrhs.assign(el_M.size(), 0);
        el_force.assign((size_t)ndof * NDIM, 0);
        ac_displ.assign((size_t)NSPEC * NDIM * N, 0);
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
    Real *strain, *el_N, *el_Nrhs, *el_M, *el_Mrhs, *el_force;
    Real *ac_displ, *ac_N, *ac_Nrhs, *ac_M, *ac_Mrhs, *ac_force;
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

    void elastic_pml(bool merged, bool rk, View<const uint8_t,1> mask = {}) const
    {
        View<const Real,2> u(displ, ndof, NDIM);
        View<const Real,4> jm(jacomat, NGLOB_EL, NDIM, NDIM, P);
        View<const Real,2> jd(jacodet, NGLOB_EL, P);
        View<const int,2> cn(conn, NSPEC, P);
        View<const Real,3> rs(Rsum, NABS, NRS, P), rt(Rtrans, NABS, NRT, P);
        View<Real,3> st(strain, NSPEC, 6, P);
        View<Real,4> Nv(el_N, NABS, NDIM, NN_EL, P), Mv(el_M, NABS, NDIM, NDIM, P);
        View<Real,4> Nr, Mr;
        if(rk) {
            Nr = View<Real,4>(el_Nrhs, NABS, NDIM, NN_EL, P);
            Mr = View<Real,4>(el_Mrhs, NABS, NDIM, NDIM, P);
        }
        View<Real,2> f(el_force, ndof, NDIM);
        const auto m = model();
        const auto cf = vcoef(rk);
        split(NREG, NSPEC, [&](int s, int n) {
            if(merged) kernels::compute_pml_internal_force_el(m, u, jd, jm, cn, cf, rs, rt, st, Nv, Nr, Mv, Mr, f,
                                                            s, n, OFFSET, NREG, rk, gpu, mask);
            else {
                kernels::compute_pml_strain_el(u, jm, cn, cf, rs, rt, st, Nv, Nr, s, n, OFFSET, NREG, rk, gpu);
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

    void acoustic_pml(bool merged, bool rk, View<const uint8_t,1> mask = {}) const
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
        View<Real,3> Nv(ac_N, NABS, NN_AC, P), Mv(ac_M, NABS, NDIM, P);
        View<Real,3> Nr, Mr;
        if(rk) {
            Nr = View<Real,3>(ac_Nrhs, NABS, NN_AC, P);
            Mr = View<Real,3>(ac_Mrhs, NABS, NDIM, P);
        }
        View<Real,1> f(ac_force, ndof);
        const auto cf = vcoef(rk);
        split(NREG, NSPEC, [&](int s, int n) {
            if(merged) kernels::compute_pml_internal_force_ac(c, r, jd, jm, cn, lk, cw, cwd, cf, rs, rt,
                                                           d, Nv, Nr, Mv, Mr, f, s, n, OFFSET, NREG, rk, gpu, mask);
            else {
                kernels::compute_pml_displ_ac(c, r, jm, cn, lk, cw, cwd, cf, rs, rt, d, Nv, Nr,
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
                 c.strain.data(), c.el_N.data(), c.el_Nrhs.data(), c.el_M.data(),
                 c.el_Mrhs.data(), c.el_force.data(),
                 c.ac_displ.data(), c.ac_N.data(), c.ac_Nrhs.data(), c.ac_M.data(),
                 c.ac_Mrhs.data(), c.ac_force.data(), false};
}

// the state arrays of one routine family, by name
using State = std::vector<std::pair<const char*, std::vector<Real> Case::*>>;
const State EL_STATE = {{"strain", &Case::strain}, {"force", &Case::el_force}};
const State EL_NEWMARK_STATE = {{"strain", &Case::strain}, {"pml_N", &Case::el_N},
                                {"pml_M", &Case::el_M}, {"force", &Case::el_force}};
const State EL_PML_STATE = {{"strain", &Case::strain}, {"pml_N", &Case::el_N},
                            {"pml_N_rhs", &Case::el_Nrhs}, {"pml_M", &Case::el_M},
                            {"pml_M_rhs", &Case::el_Mrhs}, {"force", &Case::el_force}};
const State AC_STATE = {{"displ", &Case::ac_displ}, {"force", &Case::ac_force}};
const State AC_NEWMARK_STATE = {{"displ", &Case::ac_displ}, {"pml_N", &Case::ac_N},
                                {"pml_M", &Case::ac_M}, {"force", &Case::ac_force}};
const State AC_PML_STATE = {{"displ", &Case::ac_displ}, {"pml_N", &Case::ac_N},
                            {"pml_N_rhs", &Case::ac_Nrhs}, {"pml_M", &Case::ac_M},
                            {"pml_M_rhs", &Case::ac_Mrhs}, {"force", &Case::ac_force}};

// the force sums element contributions with atomics in no fixed order; everything else
// is formed by the same arithmetic in both versions
constexpr double FORCE_TOL = sizeof(Real) == 4 ? 1e-5 : 1e-12;
constexpr double STATE_TOL = sizeof(Real) == 4 ? 1e-6 : 1e-14;

std::vector<uint8_t> make_pml_masks(Case &initial)
{
    std::vector<uint8_t> mask(NABS);
    // Change the sequence across launches so a block-local index would fail.
    constexpr int count = 1 << NDIM;
    const size_t block = (NRT/NDIM)*initial.N;
    for(int e = 0; e < NABS; ++e) {
        mask[e] = (e + e/count) % count;
        for(int l = 0; l < NDIM; ++l) {
            if(mask[e] & (1 << l)) continue;
            auto first = initial.Rtrans.begin() + (e*NDIM+l)*block;
            std::fill_n(first, block, Real(0));
        }
    }
    // Inactive M has zero forcing and starts at zero. Inactive N can carry
    // a nonzero history, even though its contribution to the physical fields vanishes.
    std::fill(initial.ac_M.begin(), initial.ac_M.end(), Real(0));
    std::fill(initial.el_M.begin(), initial.el_M.end(), Real(0));
    return mask;
}

void check_acoustic_mask(const Case &initial, const std::vector<uint8_t> &mask,
                         Case &ref, const Case &result, bool rk, bool skip_inactive)
{
    if(skip_inactive && !rk) {
        const size_t block = (NN_AC/NDIM)*initial.N;
        for(int e = 0; e < NABS; ++e)
        for(int l = 0; l < NDIM; ++l) {
            if(mask[e] & (1 << l)) continue;
            const size_t start = (e*NDIM+l)*block;
            auto first = initial.ac_N.begin()+start;
            EXPECT_TRUE(std::equal(first, first+block, result.ac_N.begin()+start)) << e << " " << l;
            std::copy_n(first, block, ref.ac_N.begin()+start);
        }
    }
    for(auto &[name, field] : (rk ? AC_PML_STATE : AC_NEWMARK_STATE)) {
        const double tolerance = std::string(name) == "force" ? FORCE_TOL : STATE_TOL;
        EXPECT_LE(relmax(result.*field, ref.*field), tolerance) << name;
    }
}

// CPU and CUDA/HIP Newmark leave inactive N untouched. Check that, then restore these
// slots in the reference so the comparison also covers every active slot.
void check_elastic_mask(const Case &initial, const std::vector<uint8_t> &mask,
                        Case &ref, const Case &result, bool rk, bool skip_inactive)
{
    if(skip_inactive && !rk) {
        for(int e = 0; e < NABS; ++e)
        for(int i = 0; i < NDIM; ++i)
        for(int j = 0; j < NN_EL; ++j) {
#ifdef WSEM_USE_CURVSYS
            const int l = i;
#else
            const int l = j;
#endif
            if(mask[e] & (1 << l)) continue;
            const size_t start = ((e*NDIM+i)*NN_EL+j)*initial.N;
            auto first = initial.el_N.begin()+start;
            EXPECT_TRUE(std::equal(first, first+initial.N, result.el_N.begin()+start)) << e << " " << l;
            std::copy_n(first, initial.N, ref.el_N.begin()+start);
        }
    }
    for(auto &[name, field] : (rk ? EL_PML_STATE : EL_NEWMARK_STATE)) {
        const double tolerance = std::string(name) == "force" ? FORCE_TOL : STATE_TOL;
        EXPECT_LE(relmax(result.*field, ref.*field), tolerance) << name;
    }
}

// runs separate then merged from the same initial state; returns the per-array difference.
template<class Run>
std::vector<double> host_compare(const State &state, Run run)
{
    Case ref(NGLLEM), mrg(NGLLEM);
    run(host_views(ref), false);
    run(host_views(mrg), true);
    std::vector<double> e;
    for(auto &[name, m] : state) {
        EXPECT_GT(relmax(ref.*m, std::vector<Real>((ref.*m).size(), 0)), 0) << name << " never written";
        e.push_back(relmax(mrg.*m, ref.*m));
    }
    return e;
}

} // namespace

// Compare each element law with the pointwise interface, including the last
// (partial SIMD) block, nonzero element offsets, and all attenuation state.
TEST(FusedForce, ElementStressMatchesPoints)
{
    constexpr int n = 3, e = 1, nsls = 3, N = NGLLEM;
    std::mt19937 rng(1818);
    auto field = [&](int size, Real base) {
        std::vector<Real> a(size);
        std::uniform_real_distribution<Real> random(-0.1, 0.1);
        for(auto& x : a) x = base + random(rng);
        return a;
    };
    auto k = field(n*N, 3), mu = field(n*N, 1), c = field(n*21*N, 0);
    for(int i : {0, 6, 11, 15, 18, 20})
        for(int q = 0; q < N; ++q) c[(e*21+i)*N+q] += (i < 15 ? 4 : 1);
    auto sk = field(n*N, 1), sm = field(n*N, 1);
    auto dk = field(n*nsls*N, 0), dm = field(n*nsls*N, 0);
    View<const Real,2> K(k.data(),n,N), M(mu.data(),n,N);
    View<const Real,3> C(c.data(),n,21,N);
    View<const Real,2> Sk(sk.data(),n,N), Sm(sm.data(),n,N);
    View<const Real,3> Dk(dk.data(),n,nsls,N), Dm(dm.data(),n,nsls,N);
    const Real tol = 32 * std::numeric_limits<Real>::epsilon();
    auto compare = [&](const auto& points, const auto& element) {
        auto strain = field(6*N, 0);
        ViewFixed<const Real,6,N> x(strain.data());
        Real stress[6][N];
        element.compute_stress_element(e, strain.data(), stress);
        for(int q = 0; q < N; ++q) {
            Real s[6];
            points.compute_stress(e, q, x(0,q), x(1,q), x(2,q), x(3,q), x(4,q), x(5,q),
                                  s[0], s[1], s[2], s[3], s[4], s[5]);
            for(int v = 0; v < 6; ++v)
                ASSERT_NEAR(stress[v][q], s[v], tol) << "q=" << q << " component=" << v;
        }
    };

    for(bool aniso : {false, true}) {
        SCOPED_TRACE(aniso ? "anisotropic" : "isotropic");
        auto linear = aniso ? kernels::LinearElastic(C) : kernels::LinearElastic(K,M);
        compare(linear, linear);
        for(bool rk : {false, true}) {
            SCOPED_TRACE(rk ? "RK" : "Newmark");
            auto state = field(n*nsls*6*N, 0), ref = state;
            std::vector<Real> rhs(rk ? state.size() : 0), ref_rhs = rhs;
            auto coef = field(nsls*(rk ? 1 : 3), Real(0.3));
            View<const Real,2> coeff(coef.data(),nsls,rk ? 1 : 3);
            auto law = [&](std::vector<Real>& a, std::vector<Real>& b) {
                View<Real,4> history(a.data(),n,nsls,6,N), rate;
                if(rk) rate = View<Real,4>(b.data(),n,nsls,6,N);
                return aniso ? kernels::ViscoElastic(Sk,Sm,C,Dk,Dm,history,rate,coeff,rk)
                             : kernels::ViscoElastic(Sk,Sm,K,M,Dk,Dm,history,rate,coeff,rk);
            };
            const auto points = law(ref,ref_rhs), element = law(state,rhs);
            for(int step = 0; step < 3; ++step) {
                compare(points, element);
                EXPECT_LE(relmax(state,ref), tol);
                if(rk) { EXPECT_LE(relmax(rhs,ref_rhs), tol); }
            }
        }
    }
}

TEST(FusedForce, HostElasticBitIdentical)
{
    auto e = host_compare(EL_STATE, [](const Views &v, bool m) { v.elastic(m); });
    for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << EL_STATE[i].first;
}

TEST(FusedForce, PmlDirectionMask)
{
    constexpr int count = 1 << NDIM;
    std::vector<Real> data(count*NRT*NGLLEM, Real(-0.0));
    MaterialDatabase db;
    db.Rtrans = View<Real,3>(data.data(), count, NRT, NGLLEM);
    // Each active block has just one nonzero coefficient at its last entry.
    for(int e = 0; e < count; ++e)
        for(int l = 0; l < NDIM; ++l)
            if(e & (1 << l))
                db.Rtrans(e, (l+1)*(NRT/NDIM)-1, NGLLEM-1) = -std::numeric_limits<Real>::min();

    db.compute_pml_direction_mask();
    ASSERT_EQ(db.pml_mask.size(), count);
    for(int e = 0; e < count; ++e)
        EXPECT_EQ(db.pml_mask(e), e);
}

TEST(FusedForce, HostElasticPmlBitIdentical)
{
    for(int rk = 0; rk < 2; ++rk) {
        const auto &state = rk ? EL_PML_STATE : EL_NEWMARK_STATE;
        auto e = host_compare(state, [rk](const Views &v, bool m) { v.elastic_pml(m, rk); });
        for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << state[i].first << " rk=" << rk;
    }
}

TEST(FusedForce, HostElasticPmlDirectionMask)
{
    Case initial(NGLLEM);
    const auto mask = make_pml_masks(initial);
    for(bool rk : {false, true}) {
        SCOPED_TRACE(rk ? "RK" : "Newmark");
        Case ref = initial, result = initial;
        host_views(ref).elastic_pml(true, rk);
        host_views(result).elastic_pml(true, rk, View<const uint8_t,1>(mask.data(), NABS));
        check_elastic_mask(initial, mask, ref, result, rk, true);
        // the skipped terms are exact zeros
        EXPECT_EQ(relmax(result.strain, ref.strain), 0.0);
        EXPECT_EQ(relmax(result.el_force, ref.el_force), 0.0);
    }
}

// With beta = 0 the RK kernels return the raw forcing g in each RHS slot.
// Use that to build an independent two-history Newmark reference, including
// the physical N used in strain and the physical M added to the force.
TEST(FusedForce, ElasticNewmarkPmlHistory)
{
    Case ref(NGLLEM);
    std::fill(ref.coef_rk.begin(), ref.coef_rk.end(), 0);
    std::fill(ref.el_N.begin(), ref.el_N.end(), 0);
    std::fill(ref.el_M.begin(), ref.el_M.end(), 0);
    Case shifted = ref;
    auto prevN = ref.el_N, prevM = ref.el_M;
    auto coef = host_views(ref).vcoef(false);
    auto advance = [&](auto &x, auto &prev, const auto &g, int width) {
        for(int e = 0; e < NABS; ++e)
        for(int i = 0; i < NDIM; ++i)
        for(int j = 0; j < width; ++j)
        for(int q = 0; q < NGLLEM; ++q) {
#ifdef WSEM_USE_CURVSYS
            const int l = i;
#else
            const int l = j;
#endif
            const int k = ((e * NDIM + i) * width + j) * NGLLEM + q;
            x[k] = coef(e,0,l,q)*x[k] + coef(e,1,l,q)*prev[k] + coef(e,2,l,q)*g[k];
            prev[k] = g[k];
        }
    };
    const double tol = sizeof(Real) == 4 ? 2e-6 : 1e-13;
    for(int step = 0; step < 4; ++step) {
        for(auto &x : ref.displ) x *= Real(-0.75);
        shifted.displ = ref.displ;
        host_views(ref).elastic_pml(false, true);
        advance(ref.el_N, prevN, ref.el_Nrhs, NN_EL);
        host_views(ref).elastic_pml(false, true);
        advance(ref.el_M, prevM, ref.el_Mrhs, NDIM);
        std::fill(ref.el_force.begin(), ref.el_force.end(), 0);
        std::fill(shifted.el_force.begin(), shifted.el_force.end(), 0);
        host_views(ref).elastic_pml(false, true);
        host_views(shifted).elastic_pml(true, false);
        EXPECT_LE(relmax(shifted.strain, ref.strain), tol) << step;
        EXPECT_LE(relmax(shifted.el_force, ref.el_force), tol) << step;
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
        const auto &state = rk ? AC_PML_STATE : AC_NEWMARK_STATE;
        auto e = host_compare(state, [rk](const Views &v, bool m) { v.acoustic_pml(m, rk); });
        for(size_t i = 0; i < e.size(); ++i) EXPECT_EQ(e[i], 0.0) << state[i].first << " rk=" << rk;
    }
}

// With beta = 0, RK gives the raw forcing for the original two-history recurrence.
// Reevaluate displacement with the updated physical N before deriving the M source.
TEST(FusedForce, AcousticNewmarkPmlHistory)
{
    Case ref(NGLLEM);
    std::fill(ref.coef_rk.begin(), ref.coef_rk.end(), 0);
    std::fill(ref.ac_N.begin(), ref.ac_N.end(), 0);
    std::fill(ref.ac_M.begin(), ref.ac_M.end(), 0);
    Case shifted = ref;
    auto prevN = ref.ac_N, prevM = ref.ac_M;
    auto expectedN = ref.ac_N, expectedM = ref.ac_M;
    const auto coef = host_views(ref).vcoef(false);
    auto advance = [&](std::vector<Real> &x, std::vector<Real> &prev, const std::vector<Real> &g,
                       std::vector<Real> &expected, int rows) {
        for(int e = 0; e < NABS; ++e)
        for(int i = 0; i < rows; ++i)
        for(int q = 0; q < NGLLEM; ++q) {
            const int l = i / (rows/NDIM);
            const int k = (e*rows+i)*NGLLEM + q;
            const Real c0 = coef(e,0,l,q), c1 = coef(e,1,l,q), c2 = coef(e,2,l,q);
            x[k] = c0*x[k] + c1*prev[k] + c2*g[k];
            prev[k] = g[k];
            expected[k] = c0*x[k] + c1*g[k];
        }
    };
    const double tol = sizeof(Real) == 4 ? 2e-6 : 1e-13;
    for(int step = 0; step < 4; ++step) {
        SCOPED_TRACE(step);
        for(auto &x : ref.chi) x *= Real(-0.75);
        shifted.chi = ref.chi;
        host_views(ref).acoustic_pml(false, true);
        advance(ref.ac_N, prevN, ref.ac_Nrhs, expectedN, NN_AC);
        host_views(ref).acoustic_pml(false, true);
        advance(ref.ac_M, prevM, ref.ac_Mrhs, expectedM, NDIM);
        std::fill(ref.ac_force.begin(), ref.ac_force.end(), 0);
        std::fill(shifted.ac_force.begin(), shifted.ac_force.end(), 0);
        host_views(ref).acoustic_pml(false, true);
        host_views(shifted).acoustic_pml(true, false);
        EXPECT_LE(relmax(shifted.ac_displ, ref.ac_displ), tol);
        EXPECT_LE(relmax(shifted.ac_force, ref.ac_force), tol);
        EXPECT_LE(relmax(shifted.ac_N, expectedN), tol);
        EXPECT_LE(relmax(shifted.ac_M, expectedM), tol);
    }
}

TEST(FusedForce, HostAcousticPmlDirectionMask)
{
    Case initial(NGLLEM);
    const auto mask = make_pml_masks(initial);
    for(bool rk : {false, true}) {
        SCOPED_TRACE(rk ? "RK" : "Newmark");
        Case ref = initial, result = initial;
        host_views(ref).acoustic_pml(true, rk);
        host_views(result).acoustic_pml(true, rk, View<const uint8_t,1>(mask.data(), NABS));
        check_acoustic_mask(initial, mask, ref, result, rk, true);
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
                  put(c.strain), put(c.el_N), put(c.el_Nrhs), put(c.el_M),
                  put(c.el_Mrhs), put(c.el_force),
                  put(c.ac_displ), put(c.ac_N), put(c.ac_Nrhs), put(c.ac_M),
                  put(c.ac_Mrhs), put(c.ac_force), true};
    }
    ~DeviceCase() { for(void *p : owned) (void)gpu::free_device(p); }

    void download()
    {
        get(c.strain, v.strain); get(c.el_N, v.el_N);
        get(c.el_Nrhs, v.el_Nrhs); get(c.el_M, v.el_M); get(c.el_Mrhs, v.el_Mrhs);
        get(c.el_force, v.el_force);
        get(c.ac_displ, v.ac_displ); get(c.ac_N, v.ac_N);
        get(c.ac_Nrhs, v.ac_Nrhs); get(c.ac_M, v.ac_M); get(c.ac_Mrhs, v.ac_Mrhs);
        get(c.ac_force, v.ac_force);
    }
};

template<class Run>
void device_compare(const char *what, const State &state, Run run)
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
        EXPECT_GT(relmax(ref.*m, std::vector<Real>((ref.*m).size(), 0)), 0) << name << " never written";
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
    device_compare("elastic PML Newmark", EL_NEWMARK_STATE, [](const Views &v, bool m) { v.elastic_pml(m, false); });
    device_compare("elastic PML RK", EL_PML_STATE, [](const Views &v, bool m) { v.elastic_pml(m, true); });
}

TEST(FusedForceDevice, ElasticPmlDirectionMask)
{
    ASSERT_GT(gpu::device_count(), 0);
    GpuModeGuard guard;
    init_device();
    Case initial(gpu::NGLL3PAD);
    const auto mask = make_pml_masks(initial);
    for(bool rk : {false, true}) {
        SCOPED_TRACE(rk ? "RK" : "Newmark");
        Case ref = initial, result = initial;
        DeviceCase full(ref), masked(result);
        full.v.elastic_pml(true, rk);
        masked.v.elastic_pml(true, rk, View<const uint8_t,1>(masked.put(mask), NABS));
        gpu::sync_compute_stream();
        full.download();
        masked.download();

#ifdef WSEM_GPU_METAL
        constexpr bool skip_inactive = false;
#else
        constexpr bool skip_inactive = true;
#endif
        check_elastic_mask(initial, mask, ref, result, rk, skip_inactive);
    }
}

TEST(FusedForceDevice, Acoustic)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("acoustic", AC_STATE, [](const Views &v, bool m) { v.acoustic(m); });
}

TEST(FusedForceDevice, AcousticPml)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    device_compare("acoustic PML Newmark", AC_NEWMARK_STATE, [](const Views &v, bool m) { v.acoustic_pml(m, false); });
    device_compare("acoustic PML RK", AC_PML_STATE, [](const Views &v, bool m) { v.acoustic_pml(m, true); });
}

TEST(FusedForceDevice, AcousticPmlDirectionMask)
{
    ASSERT_GT(gpu::device_count(), 0);
    GpuModeGuard guard;
    init_device();
    Case initial(gpu::NGLL3PAD);
    const auto mask = make_pml_masks(initial);
#ifdef WSEM_GPU_METAL
    constexpr bool skip_inactive = false;
#else
    constexpr bool skip_inactive = true;
#endif
    for(bool rk : {false, true}) {
        SCOPED_TRACE(rk ? "RK" : "Newmark");
        Case ref = initial, result = initial;
        DeviceCase full(ref), masked(result);
        full.v.acoustic_pml(true, rk);
        masked.v.acoustic_pml(true, rk, View<const uint8_t,1>(masked.put(mask), NABS));
        gpu::sync_compute_stream();
        full.download();
        masked.download();
        check_acoustic_mask(initial, mask, ref, result, rk, skip_inactive);
    }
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
