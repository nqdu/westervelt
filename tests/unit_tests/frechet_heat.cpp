// Thermal sensitivity kernels of the TASI adjoint (kernels/frechet_heat.hpp,
// heat.pdf (104)-(114)): the host routines against fields whose kernels are known in
// closed form, and the device routines (gpu/frechet_heat.cu) against the host ones.
// Own main (GTest::gtest) + MPI: the device cases call gpu::initialize(), which picks
// a device by mpi::rank().

#include <gtest/gtest.h>

#include "constants.hpp"
#include "kernels/frechet_heat.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "MemoryPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <tuple>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

constexpr int NEL = 2;   // mesh elements; the solid/fluid region is element 1 only

/**
 * Two elements under affine maps x = s_e A xi + c_e, A neither symmetric nor diagonal
 * (a transposed jacomat index would go unnoticed under a diagonal one). The heat field
 * has its own nodes per element (ielem*NGLLEM + q), the material-local region
 * (ispec 0 = mesh element 1) its own connectivity, so a kernel that reads the mesh
 * arrays at ispec, or the material arrays at ielem, reads the wrong row.
 */
struct Fixture {
    std::vector<int> conn_t_v, conn_x_v;
    std::vector<Real> jacomat_v, xyz_v;
    std::vector<Real> cvxrho_v, kappa_T_v, alpha_v, kappa_v;

    Fixture()
        : conn_t_v(NEL * NGLLEM), conn_x_v(NGLLEM), jacomat_v(NEL * NDIM * NDIM * NGLLEM),
          xyz_v(NEL * NGLLEM * NDIM), cvxrho_v(NEL * NGLLEM), kappa_T_v(NEL * NDIM * NGLLEM),
          alpha_v(NEL * NGLLEM), kappa_v(NGLLEM)
    {
        const Real A[NDIM][NDIM] = {{1.00, 0.30, 0.10}, {0.00, 0.80, 0.25}, {0.15, 0.00, 1.20}};
        const Real det = A[0][0]*(A[1][1]*A[2][2] - A[1][2]*A[2][1])
                       - A[0][1]*(A[1][0]*A[2][2] - A[1][2]*A[2][0])
                       + A[0][2]*(A[1][0]*A[2][1] - A[1][1]*A[2][0]);
        Real Ainv[NDIM][NDIM];
        Ainv[0][0] =  (A[1][1]*A[2][2] - A[1][2]*A[2][1]) / det;
        Ainv[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) / det;
        Ainv[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) / det;
        Ainv[1][0] = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]) / det;
        Ainv[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) / det;
        Ainv[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) / det;
        Ainv[2][0] =  (A[1][0]*A[2][1] - A[1][1]*A[2][0]) / det;
        Ainv[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) / det;
        Ainv[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) / det;

        const Real s[NEL] = {0.6, 1.3};
        auto jm = View<Real,4>(jacomat_v.data(), NEL, NDIM, NDIM, NGLLEM);
        auto xy = View<Real,3>(xyz_v.data(), NEL, NGLLEM, NDIM);
        for(int e = 0; e < NEL; ++e) {
            for(int k = 0; k < NGLL; ++k) {
            for(int j = 0; j < NGLL; ++j) {
            for(int i = 0; i < NGLL; ++i) {
                const int q = i + NGLL * (j + NGLL * k);
                conn_t_v[e * NGLLEM + q] = e * NGLLEM + q;
                const Real xi[NDIM] = {Real(libgll::knots[i]), Real(libgll::knots[j]),
                                       Real(libgll::knots[k])};
                for(int d = 0; d < NDIM; ++d) {
                    xy(e, q, d) = s[e] * (A[d][0]*xi[0] + A[d][1]*xi[1] + A[d][2]*xi[2]) + 2.0 * e;
                }
                // d(xi_a)/d(x_i) = Ainv(a,i) / s_e
                for(int a = 0; a < NDIM; ++a)
                    for(int ii = 0; ii < NDIM; ++ii) jm(e, a, ii, q) = Ainv[a][ii] / s[e];
                cvxrho_v[e * NGLLEM + q] = 0.8 + 0.01 * q + 0.5 * e;
                for(int d = 0; d < NDIM; ++d) {
                    kappa_T_v[(e * NDIM + d) * NGLLEM + q] = 1.0 + 0.2 * d + 0.003 * q + 0.1 * e;
                }
                alpha_v[e * NGLLEM + q] = 0.2 + 0.05 * (q % 5) + 0.3 * e;
            }}}
        }
        for(int q = 0; q < NGLLEM; ++q) {
            conn_x_v[q] = NGLLEM - 1 - q;          // a renumbering, not the identity
            kappa_v[q] = 1.5 + 0.02 * q;
        }
    }

    View<const int,2> conn_t() const { return View<const int,2>(conn_t_v.data(), NEL, NGLLEM); }
    View<const int,2> conn_x() const { return View<const int,2>(conn_x_v.data(), 1, NGLLEM); }
    View<const Real,4> jacomat() const { return View<const Real,4>(jacomat_v.data(), NEL, NDIM, NDIM, NGLLEM); }
    View<const Real,2> cvxrho() const { return View<const Real,2>(cvxrho_v.data(), NEL, NGLLEM); }
    View<const Real,3> kappa_T() const { return View<const Real,3>(kappa_T_v.data(), NEL, NDIM, NGLLEM); }
    View<const Real,2> alpha() const { return View<const Real,2>(alpha_v.data(), NEL, NGLLEM); }
    View<const Real,2> kappa() const { return View<const Real,2>(kappa_v.data(), 1, NGLLEM); }
    Real x(int e, int q, int d) const { return xyz_v[(e * NGLLEM + q) * NDIM + d]; }
};

std::vector<Real> random_vec(int n, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    std::vector<Real> v(n);
    for(auto &x : v) x = dist(rng);
    return v;
}

constexpr Real kTol = sizeof(Real) == 4 ? 2e-5 : 1e-11;

} // namespace

// K_h = -w h theta E. and K_k_d = -w k_d d_d(theta) d_d(E): with theta and E linear in x
// the GLL derivative is exact, so K_k_d = -w k_d g1_d g2_d at every point, whatever the
// element map. A wrong jacomat index, a hprime/hprimeT swap or a missing 1/s scale all
// break it.
TEST(FrechetHeat, HeatKernelsOfLinearFieldsAreExact)
{
    libgll::initialize();
    Fixture f;
    const Real g1[NDIM] = {0.7, -1.1, 0.4}, g2[NDIM] = {-0.3, 0.5, 1.6};
    const int nth = NEL * NGLLEM;
    std::vector<Real> bt(nth), at(nth), rate = random_vec(nth, 11);
    for(int e = 0; e < NEL; ++e)
        for(int q = 0; q < NGLLEM; ++q) {
            Real s1 = 0.2, s2 = -0.4;
            for(int d = 0; d < NDIM; ++d) { s1 += g1[d] * f.x(e,q,d); s2 += g2[d] * f.x(e,q,d); }
            bt[e * NGLLEM + q] = s1; at[e * NGLLEM + q] = s2;
        }

    const Real w = 0.37;
    std::vector<Real> h(nth, 0), k(NEL * NDIM * NGLLEM, 0);
    kernels::compute_heat_kl(w, View<const Real,1>(bt.data(), nth), View<const Real,1>(at.data(), nth),
        View<const Real,1>(rate.data(), nth), f.conn_t(), f.jacomat(), f.cvxrho(), f.kappa_T(),
        0, NEL, View<Real,2>(h.data(), NEL, NGLLEM), View<Real,3>(k.data(), NEL, NDIM, NGLLEM), false);

    for(int e = 0; e < NEL; ++e)
        for(int q = 0; q < NGLLEM; ++q) {
            const int i = e * NGLLEM + q;
            const Real hx = -w * f.cvxrho_v[i] * bt[i] * rate[i];
            EXPECT_NEAR(h[i], hx, kTol * std::max<Real>(1, std::abs(hx))) << "K_h at " << e << "," << q;
            for(int d = 0; d < NDIM; ++d) {
                const Real kx = -w * f.kappa_T_v[(e * NDIM + d) * NGLLEM + q] * g1[d] * g2[d];
                EXPECT_NEAR(k[(e * NDIM + d) * NGLLEM + q], kx, 1e2 * kTol * std::max<Real>(1, std::abs(kx)))
                    << "K_k component " << d << " at " << e << "," << q;
            }
        }
}

// The solid and fluid kernels read alpha_T and write alpha_kl at ielem = ispec + offset,
// the material arrays (kappa, strain, the kappa kernel) at ispec: with the region at
// mesh element 1, row 0 of the mesh-indexed arrays must stay untouched.
TEST(FrechetHeat, ThermoKernelsIndexMeshAndMaterialArraysApart)
{
    Fixture f;
    const int nth = NEL * NGLLEM;
    const auto bt = random_vec(nth, 21), rate = random_vec(nth, 22);
    const auto bs = random_vec(6 * NGLLEM, 23), as = random_vec(6 * NGLLEM, 24);
    const auto ddchi = random_vec(NGLLEM, 25), mu = random_vec(NGLLEM, 26);
    const Real w = 0.5, T0 = 3.0;

    std::vector<Real> akl(nth, 0), kkl(NGLLEM, 0);
    kernels::compute_thermo_solid_kl(w, View<const Real,3>(bs.data(), 1, 6, NGLLEM),
        View<const Real,3>(as.data(), 1, 6, NGLLEM), View<const Real,1>(bt.data(), nth),
        View<const Real,1>(rate.data(), nth), f.conn_t(), f.kappa(), f.alpha(), T0, 1, 1,
        View<Real,2>(akl.data(), NEL, NGLLEM), View<Real,2>(kkl.data(), 1, NGLLEM), false);
    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_EQ(akl[q], 0) << "solid alpha kernel wrote mesh element 0";
        const int it = NGLLEM + q;
        const Real bdiv = bs[q] + bs[NGLLEM + q] + bs[2 * NGLLEM + q];
        const Real adiv = as[q] + as[NGLLEM + q] + as[2 * NGLLEM + q];
        const Real K = w * 3 * f.kappa_v[q] * f.alpha_v[it] * (bt[it] * adiv - T0 * rate[it] * bdiv);
        EXPECT_NEAR(akl[it], K, kTol * std::max<Real>(1, std::abs(K)));
        EXPECT_NEAR(kkl[q], K, kTol * std::max<Real>(1, std::abs(K)));
    }

    std::fill(akl.begin(), akl.end(), 0); std::fill(kkl.begin(), kkl.end(), 0);
    kernels::compute_thermo_fluid_kl(w, View<const Real,1>(ddchi.data(), NGLLEM),
        View<const Real,1>(mu.data(), NGLLEM), f.conn_x(), View<const Real,1>(bt.data(), nth),
        View<const Real,1>(rate.data(), nth), f.conn_t(), f.kappa(), f.alpha(), T0, 1, 1,
        View<Real,2>(akl.data(), NEL, NGLLEM), View<Real,2>(kkl.data(), 1, NGLLEM), false);
    for(int q = 0; q < NGLLEM; ++q) {
        EXPECT_EQ(akl[q], 0) << "fluid alpha kernel wrote mesh element 0";
        const int it = NGLLEM + q, ix = f.conn_x_v[q];
        const Real a = f.alpha_v[it], kp = f.kappa_v[q];
        const Real Ka = w * (-3 * a * bt[it] * mu[ix] - 3 * a * T0 * (2 * 3 * kp * a * bt[it] + ddchi[ix]) * rate[it]);
        const Real Kk = w * 9 * a * a * kp * T0 * bt[it] * rate[it];
        EXPECT_NEAR(akl[it], Ka, kTol * std::max<Real>(1, std::abs(Ka)));
        EXPECT_NEAR(kkl[q], Kk, kTol * std::max<Real>(1, std::abs(Kk)));
    }
}

int main(int argc, char** argv) {
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}


#ifdef WSEM_USE_GPU
// ---------------------------------------------------------------------------
//  gpu/frechet_heat.cu against the host routines
// ---------------------------------------------------------------------------
// The device kernels are a second implementation (shared-memory gradients, padded
// element rows), and nothing but an xtasi --adjoint --gpu_mode run reaches them. Every
// element-shaped device array is padded to NGLL3PAD and filled with deep_copy2D; the
// kernels run with the region at mesh element 1, as in the host tests above.
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

// gpu::initialize() is not idempotent (a new copy stream per call): set up once
void ensure_gpu_initialized()
{
    static bool done = false;
    if(!done) { gpu::initialize(true); libgll::to_device(); done = true; }
    else      { gpu::GPU_MODE = true; }
}

Real peak(const std::vector<Real> &v)
{
    Real m = 0;
    for(Real x : v) m = std::max(m, std::abs(x));
    return m;
}

template <typename T, size_t R>
View<T,R> pad_copy(MemoryPool &pool, const char *name, View<const T,R> h)
{
    std::array<size_t,R> ext;
    for(size_t r = 0; r < R; ++r) ext[r] = h.extent(r);
    ext[R - 1] = gpu::NGLL3PAD;
    auto d = std::apply([&](auto... e) { return pool.addDevice<T>(name, e...); }, ext);
    detail::fill(View<T,1>(d.data_handle(), d.size()), T(0));
    detail::deep_copy2D(d, h);
    return d;
}

template <size_t R>
std::vector<Real> unpad(View<Real,R> d, std::array<size_t,R> ext)
{
    size_t n = 1;
    for(size_t e : ext) n *= e;
    std::vector<Real> h(n);
    auto hv = std::apply([&](auto... e) { return View<Real,R>(h.data(), e...); }, ext);
    detail::deep_copy2D(hv, View<const Real,R>(d));
    return h;
}

} // namespace

TEST(FrechetHeatDevice, KernelsMatchHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend";
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    libgll::initialize();

    Fixture f;
    const int nth = NEL * NGLLEM;
    const auto bt = random_vec(nth, 31), at = random_vec(nth, 32), rate = random_vec(nth, 33);
    const auto bs = random_vec(6 * NGLLEM, 34), as = random_vec(6 * NGLLEM, 35);
    const auto ddchi = random_vec(NGLLEM, 36), mu = random_vec(NGLLEM, 37);
    const Real w = -0.7, T0 = 2.5;   // w < 0 and != 1: a dropped or doubled weight shows

    // ---- host reference ----------------------------------------------------
    std::vector<Real> h(nth, 0), k(NEL * NDIM * NGLLEM, 0), akl(nth, 0);
    std::vector<Real> kkl_s(NGLLEM, 0), kkl_f(NGLLEM, 0);
    auto run = [&](View<const Real,1> b_t, View<const Real,1> a_t, View<const Real,1> r,
                   View<const Real,3> b_s, View<const Real,3> a_s, View<const Real,1> dd,
                   View<const Real,1> m, View<const int,2> ct, View<const int,2> cx,
                   View<const Real,4> jm, View<const Real,2> cv, View<const Real,3> kT,
                   View<const Real,2> al, View<const Real,2> kp,
                   View<Real,2> hk, View<Real,3> kk, View<Real,2> ak, View<Real,2> ks,
                   View<Real,2> kf, bool gpu) {
        kernels::compute_heat_kl(w, b_t, a_t, r, ct, jm, cv, kT, 0, NEL, hk, kk, gpu);
        kernels::compute_thermo_solid_kl(w, b_s, a_s, b_t, r, ct, kp, al, T0, 1, 1, ak, ks, gpu);
        kernels::compute_thermo_fluid_kl(w, dd, m, cx, b_t, r, ct, kp, al, T0, 1, 1, ak, kf, gpu);
    };
    using V1 = View<const Real,1>;
    run(V1(bt.data(), nth), V1(at.data(), nth), V1(rate.data(), nth),
        View<const Real,3>(bs.data(), 1, 6, NGLLEM), View<const Real,3>(as.data(), 1, 6, NGLLEM),
        V1(ddchi.data(), NGLLEM), V1(mu.data(), NGLLEM),
        f.conn_t(), f.conn_x(), f.jacomat(), f.cvxrho(), f.kappa_T(), f.alpha(), f.kappa(),
        View<Real,2>(h.data(), NEL, NGLLEM), View<Real,3>(k.data(), NEL, NDIM, NGLLEM),
        View<Real,2>(akl.data(), NEL, NGLLEM), View<Real,2>(kkl_s.data(), 1, NGLLEM),
        View<Real,2>(kkl_f.data(), 1, NGLLEM), false);

    // ---- device ------------------------------------------------------------
    GpuModeGuard guard;
    ensure_gpu_initialized();
    MemoryPool pool;
    auto nodal = [&](const char *name, const std::vector<Real> &v) {
        auto d = pool.addDevice<Real>(name, v.size());
        detail::deep_copy(d, View<const Real,1>(v.data(), v.size()));
        return d;
    };
    auto d_bt = nodal("fh/bt", bt), d_at = nodal("fh/at", at), d_rate = nodal("fh/rate", rate);
    auto d_dd = nodal("fh/ddchi", ddchi), d_mu = nodal("fh/mu", mu);
    auto d_bs = pad_copy<Real,3>(pool, "fh/bs", View<const Real,3>(bs.data(), 1, 6, NGLLEM));
    auto d_as = pad_copy<Real,3>(pool, "fh/as", View<const Real,3>(as.data(), 1, 6, NGLLEM));
    auto d_ct = pad_copy<int,2>(pool, "fh/conn_t", f.conn_t());
    auto d_cx = pad_copy<int,2>(pool, "fh/conn_x", f.conn_x());
    auto d_jm = pad_copy<Real,4>(pool, "fh/jacomat", f.jacomat());
    auto d_cv = pad_copy<Real,2>(pool, "fh/cvxrho", f.cvxrho());
    auto d_kT = pad_copy<Real,3>(pool, "fh/kappa_T", f.kappa_T());
    auto d_al = pad_copy<Real,2>(pool, "fh/alpha", f.alpha());
    auto d_kp = pad_copy<Real,2>(pool, "fh/kappa", f.kappa());
    std::vector<Real> z2(nth, 0), z3(NEL * NDIM * NGLLEM, 0), z1(NGLLEM, 0);
    auto d_h  = pad_copy<Real,2>(pool, "fh/h_kl", View<const Real,2>(z2.data(), NEL, NGLLEM));
    auto d_k  = pad_copy<Real,3>(pool, "fh/k_kl", View<const Real,3>(z3.data(), NEL, NDIM, NGLLEM));
    auto d_ak = pad_copy<Real,2>(pool, "fh/alpha_kl", View<const Real,2>(z2.data(), NEL, NGLLEM));
    auto d_ks = pad_copy<Real,2>(pool, "fh/kappa_kl_s", View<const Real,2>(z1.data(), 1, NGLLEM));
    auto d_kf = pad_copy<Real,2>(pool, "fh/kappa_kl_f", View<const Real,2>(z1.data(), 1, NGLLEM));

    run(d_bt, d_at, d_rate, d_bs, d_as, d_dd, d_mu, d_ct, d_cx, d_jm, d_cv, d_kT, d_al, d_kp,
        d_h, d_k, d_ak, d_ks, d_kf, true);
    gpu::sync_compute_stream();

    const auto g_h  = unpad<2>(d_h,  {(size_t)NEL, (size_t)NGLLEM});
    const auto g_k  = unpad<3>(d_k,  {(size_t)NEL, (size_t)NDIM, (size_t)NGLLEM});
    const auto g_ak = unpad<2>(d_ak, {(size_t)NEL, (size_t)NGLLEM});
    const auto g_ks = unpad<2>(d_ks, {1, (size_t)NGLLEM});
    const auto g_kf = unpad<2>(d_kf, {1, (size_t)NGLLEM});

    auto expect_same = [](const std::vector<Real> &ref, const std::vector<Real> &got,
                          const char *what) {
        const Real p = peak(ref);
        EXPECT_GT(p, 1e-3) << what << ": the host produced nothing to compare against";
        for(size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], 1e-5 * p) << what << " at " << i;
        }
    };
    expect_same(h, g_h, "K_h");
    expect_same(k, g_k, "K_k");
    expect_same(akl, g_ak, "K_alpha");
    expect_same(kkl_s, g_ks, "solid K_kappa (thermal part)");
    expect_same(kkl_f, g_kf, "fluid K_kappa (thermal part)");
}
#endif // WSEM_USE_GPU
