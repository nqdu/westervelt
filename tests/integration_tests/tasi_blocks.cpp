// Integration tests for the diagonal blocks of heat.pdf (32), A_uu and
// A_chichi, as built by SpMatOpElasticBlock / SpMatOpAcousticBlock.
//
// Both call the force kernels directly on the vector handed to Adotx, so what
// is under test is that the operator they present really is a0*M + K: symmetric,
// and annihilating the fields the stiffness must annihilate. Those two
// properties together are what BlockJacobiPrec relies on (it runs CG on these).

#include "solver/TASI/TASI.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "MemoryPool.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <random>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

std::vector<Real> random_vec(int64_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> dist(-1.0, 1.0);
    std::vector<Real> v(n);
    for(auto &x : v) x = dist(rng);
    return v;
}

// One sheared element. Sheared for the reason the kernel tests are: with a
// diagonal jacobian a transposed index is invisible.
struct OneElementMesh {
    Mesh mesh;
    std::vector<int> conn_v;
    std::vector<Real> jacodet_v, jacomat_v;

    OneElementMesh() : conn_v(NGLLEM), jacodet_v(NGLLEM), jacomat_v(NDIM*NDIM*NGLLEM, 0)
    {
        const Real A[NDIM][NDIM] = {{1.0, 0.3, 0.1}, {0.0, 0.8, 0.25}, {0.15, 0.0, 1.2}};
        const Real det = A[0][0]*(A[1][1]*A[2][2] - A[1][2]*A[2][1])
                       - A[0][1]*(A[1][0]*A[2][2] - A[1][2]*A[2][0])
                       + A[0][2]*(A[1][0]*A[2][1] - A[1][1]*A[2][0]);
        Real Ai[NDIM][NDIM];
        Ai[0][0] =  (A[1][1]*A[2][2] - A[1][2]*A[2][1]) / det;
        Ai[0][1] = -(A[0][1]*A[2][2] - A[0][2]*A[2][1]) / det;
        Ai[0][2] =  (A[0][1]*A[1][2] - A[0][2]*A[1][1]) / det;
        Ai[1][0] = -(A[1][0]*A[2][2] - A[1][2]*A[2][0]) / det;
        Ai[1][1] =  (A[0][0]*A[2][2] - A[0][2]*A[2][0]) / det;
        Ai[1][2] = -(A[0][0]*A[1][2] - A[0][2]*A[1][0]) / det;
        Ai[2][0] =  (A[1][0]*A[2][1] - A[1][1]*A[2][0]) / det;
        Ai[2][1] = -(A[0][0]*A[2][1] - A[0][1]*A[2][0]) / det;
        Ai[2][2] =  (A[0][0]*A[1][1] - A[0][1]*A[1][0]) / det;

        auto jm = View<Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
        for(int q = 0; q < NGLLEM; ++q) {
            conn_v[q] = q;
            jacodet_v[q] = det;
            for(int a = 0; a < NDIM; ++a)
                for(int i = 0; i < NDIM; ++i) jm(0, a, i, q) = Ai[a][i];
        }

        mesh.ndof    = NGLLEM;
        mesh.nelmnts = 1;
        // Mesh::to_device() copies is_inf_elem, so it has to be sized even
        // though nothing here uses infinite elements
        mesh.is_inf_elem.assign(1, 0);
        mesh.conn      = View<int,2>(conn_v.data(), 1, NGLLEM);
        mesh.jacodet   = View<Real,2>(jacodet_v.data(), 1, NGLLEM);
        mesh.jacomat   = View<Real,4>(jacomat_v.data(), 1, NDIM, NDIM, NGLLEM);
        // gpu::GPU_MODE is false throughout these tests, so the device mirrors
        // alias the host arrays -- the same thing MaterialBase::to_device() does
        mesh.d_conn    = mesh.conn;
        mesh.d_jacodet = mesh.jacodet;
        mesh.d_jacomat = mesh.jacomat;
    }
};

std::unique_ptr<MaterialSolid> make_solid(bool att)
{
    auto m = std::make_unique<MaterialSolid>();
    m->initialize(1, /*aniso*/false, att, /*spherical*/false, att ? 3 : 0);
    for(int q = 0; q < NGLLEM; ++q) {
        m->xrho(0, q)   = 2.7;
        m->xkappa(0, q) = 5.0 + 0.1 * (q % 4);   // heterogeneous, still SPD
        m->xmu(0, q)    = 2.0 + 0.05 * (q % 3);
    }
    m->to_device();
    return m;
}

std::unique_ptr<MaterialFluid> make_fluid(bool att)
{
    auto m = std::make_unique<MaterialFluid>();
    m->initialize(1, att, att ? 3 : 0);
    for(int q = 0; q < NGLLEM; ++q) {
        m->xrho(0, q)   = 1.03 + 0.01 * (q % 5);
        m->xkappa(0, q) = 2.3;
    }
    m->to_device();
    return m;
}

constexpr Real kA0 = 4.5;
constexpr Real kTol = sizeof(Real) == 4 ? 2e-3 : 1e-10;

Real dot(const std::vector<Real> &a, const std::vector<Real> &b) {
    double s = 0;
    for(size_t i = 0; i < a.size(); ++i) s += (double)a[i] * b[i];
    return (Real)s;
}

} // namespace


// a0*M + K must be symmetric: BlockJacobiPrec solves these blocks with CG, which
// is only valid if they are. A slip in the strain/force transpose pair shows up
// here and nowhere else.
TEST(TASIBlocks, ElasticBlockIsSymmetric)
{
    libgll::initialize();
    OneElementMesh m;
    auto mat = make_solid(false);

    std::vector<Real> rmass(NGLLEM * NDIM, 1.7);
    SpMatOpElasticBlock A(&m.mesh, mat.get(),
                          View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                          View<const Real,2>(rmass.data(), NGLLEM, NDIM),
                          0, 0, 1, kA0, nullptr);
    ASSERT_EQ(A.ncols, (int64_t)NGLLEM * NDIM);

    const auto u = random_vec(A.ncols, 1);
    const auto v = random_vec(A.ncols, 2);
    std::vector<Real> Au(A.ncols), Av(A.ncols);
    A.Adotx(View<const Real,1>(u.data(), A.ncols), View<Real,1>(Au.data(), A.ncols));
    A.Adotx(View<const Real,1>(v.data(), A.ncols), View<Real,1>(Av.data(), A.ncols));

    const Real vAu = dot(v, Au), uAv = dot(u, Av);
    EXPECT_GT(std::abs(vAu), 1e-2);
    EXPECT_NEAR(vAu, uAv, kTol * std::max<Real>(1.0, std::abs(vAu)));
}

// A rigid translation produces no strain, so K u = 0 and the operator must
// return exactly a0*M*u. This separates the two halves of a0*M + K: a stiffness
// that leaked a mass-like term, or a mass applied with the wrong factor, breaks
// it. It is also the property that makes A_uu positive semi-definite rather than
// definite when a0 = 0, which is why heat.pdf keeps a0*M in the block.
TEST(TASIBlocks, ElasticBlockAnnihilatesRigidTranslation)
{
    libgll::initialize();
    OneElementMesh m;
    auto mat = make_solid(false);

    std::vector<Real> rmass(NGLLEM * NDIM);
    for(int i = 0; i < NGLLEM * NDIM; ++i) rmass[i] = 1.3 + 0.01 * i;

    SpMatOpElasticBlock A(&m.mesh, mat.get(),
                          View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                          View<const Real,2>(rmass.data(), NGLLEM, NDIM),
                          0, 0, 1, kA0, nullptr);

    // u = the same vector at every node
    const Real t[NDIM] = {0.7, -1.2, 0.4};
    std::vector<Real> u(A.ncols);
    for(int q = 0; q < NGLLEM; ++q)
        for(int d = 0; d < NDIM; ++d) u[q*NDIM + d] = t[d];

    std::vector<Real> Au(A.ncols);
    A.Adotx(View<const Real,1>(u.data(), A.ncols), View<Real,1>(Au.data(), A.ncols));

    for(int64_t i = 0; i < A.ncols; ++i) {
        const Real want = kA0 * rmass[i] * u[i];
        EXPECT_NEAR(Au[i], want, kTol * std::max<Real>(1.0, std::abs(want))) << "entry " << i;
    }
}

// Symmetry and the rigid-body null space between them do NOT pin the sign of K:
// a0*M - K is symmetric too, and also annihilates a rigid translation. What
// distinguishes them is definiteness -- the elastic stiffness is positive
// semi-definite, so u.(K u) > 0 for any u that is not a rigid body motion. With
// a0 = 0 the operator is K alone, which makes this a direct test of the sign the
// force kernels are accumulated with. Without it, CG inside BlockJacobiPrec
// would be running on a negative-definite block.
TEST(TASIBlocks, ElasticStiffnessIsPositiveDefiniteOnStrainingFields)
{
    libgll::initialize();
    OneElementMesh m;
    auto mat = make_solid(false);

    std::vector<Real> rmass(NGLLEM * NDIM, 1.0);
    SpMatOpElasticBlock K(&m.mesh, mat.get(),
                          View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                          View<const Real,2>(rmass.data(), NGLLEM, NDIM),
                          0, 0, 1, /*a0*/0.0, nullptr);

    for(unsigned seed : {11u, 12u, 13u}) {
        const auto u = random_vec(K.ncols, seed);
        std::vector<Real> Ku(K.ncols);
        K.Adotx(View<const Real,1>(u.data(), K.ncols), View<Real,1>(Ku.data(), K.ncols));
        const Real energy = dot(u, Ku);
        EXPECT_GT(energy, 0.0) << "strain energy is not positive, seed " << seed;
    }
}

// The same argument for the acoustic Laplacian.
TEST(TASIBlocks, AcousticStiffnessIsPositiveDefiniteOnVaryingFields)
{
    libgll::initialize();
    OneElementMesh m;
    auto mat = make_fluid(false);

    std::vector<Real> rmass(NGLLEM, 1.0);
    SpMatOpAcousticBlock K(&m.mesh, mat.get(),
                           View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                           View<const Real,1>(rmass.data(), NGLLEM),
                           0, 0, 1, /*a0*/0.0, nullptr);

    for(unsigned seed : {21u, 22u, 23u}) {
        const auto a = random_vec(K.ncols, seed);
        std::vector<Real> Ka(K.ncols);
        K.Adotx(View<const Real,1>(a.data(), K.ncols), View<Real,1>(Ka.data(), K.ncols));
        EXPECT_GT(dot(a, Ka), 0.0) << "acoustic energy is not positive, seed " << seed;
    }
}

// The acoustic block is a scalar Laplacian plus a mass: symmetric, and it
// annihilates a constant potential (grad chi = 0).
TEST(TASIBlocks, AcousticBlockIsSymmetricAndAnnihilatesConstants)
{
    libgll::initialize();
    OneElementMesh m;
    auto mat = make_fluid(false);

    std::vector<Real> rmass(NGLLEM);
    for(int i = 0; i < NGLLEM; ++i) rmass[i] = 0.9 + 0.02 * i;

    SpMatOpAcousticBlock A(&m.mesh, mat.get(),
                           View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                           View<const Real,1>(rmass.data(), NGLLEM),
                           0, 0, 1, kA0, nullptr);
    ASSERT_EQ(A.ncols, (int64_t)NGLLEM);

    const auto a = random_vec(A.ncols, 3);
    const auto b = random_vec(A.ncols, 4);
    std::vector<Real> Aa(A.ncols), Ab(A.ncols);
    A.Adotx(View<const Real,1>(a.data(), A.ncols), View<Real,1>(Aa.data(), A.ncols));
    A.Adotx(View<const Real,1>(b.data(), A.ncols), View<Real,1>(Ab.data(), A.ncols));

    const Real bAa = dot(b, Aa), aAb = dot(a, Ab);
    EXPECT_GT(std::abs(bAa), 1e-2);
    EXPECT_NEAR(bAa, aAb, kTol * std::max<Real>(1.0, std::abs(bAa)));

    std::vector<Real> one(A.ncols, 2.5), Aone(A.ncols);
    A.Adotx(View<const Real,1>(one.data(), A.ncols), View<Real,1>(Aone.data(), A.ncols));
    for(int64_t i = 0; i < A.ncols; ++i) {
        const Real want = kA0 * rmass[i] * one[i];
        EXPECT_NEAR(Aone[i], want, kTol * std::max<Real>(1.0, std::abs(want))) << "entry " << i;
    }
}

// The scope restriction is enforced, not merely documented: a viscoelastic
// material must be refused rather than silently marching its memory variables
// once per Krylov iteration.
TEST(TASIBlocks, AttenuatingMaterialIsRefused)
{
    libgll::initialize();
    OneElementMesh m;
    auto solid = make_solid(true);
    auto fluid = make_fluid(true);

    std::vector<Real> rm_v(NGLLEM * NDIM, 1.0), rm_s(NGLLEM, 1.0);

    EXPECT_THROW({
        SpMatOpElasticBlock A(&m.mesh, solid.get(),
                              View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                              View<const Real,2>(rm_v.data(), NGLLEM, NDIM),
                              0, 0, 1, kA0, nullptr);
    }, std::runtime_error);

    EXPECT_THROW({
        SpMatOpAcousticBlock A(&m.mesh, fluid.get(),
                               View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                               View<const Real,1>(rm_s.data(), NGLLEM),
                               0, 0, 1, kA0, nullptr);
    }, std::runtime_error);
}

// End to end: the real blocks driving the monolithic operator and its own
// preconditioner. This is the first point at which every piece of the TASI
// machinery is exercised together.
TEST(TASIBlocks, MonolithicSolveWithRealDiagonalBlocks)
{
    libgll::initialize();
    OneElementMesh m;
    auto solid = make_solid(false);
    auto fluid = make_fluid(false);

    std::vector<Real> rm_v(NGLLEM * NDIM, 2.0), rm_s(NGLLEM, 1.5), rm_t(NGLLEM, 1.1);
    auto conn = View<const int,2>(m.conn_v.data(), 1, NGLLEM);

    SpMatOpElasticBlock Auu(&m.mesh, solid.get(), conn,
                            View<const Real,2>(rm_v.data(), NGLLEM, NDIM),
                            0, 0, 1, kA0, nullptr);
    SpMatOpAcousticBlock Axx(&m.mesh, fluid.get(), conn,
                             View<const Real,1>(rm_s.data(), NGLLEM),
                             0, 0, 1, kA0, nullptr);

    // a simple SPD thermal block; SpMatOpHeat needs a full HeatSolver to build
    struct DiagOp : SpMatOpBase {
        std::vector<Real> d;
        explicit DiagOp(std::vector<Real> dd) : d(std::move(dd)) {
            nrows = ncols = (int64_t)d.size(); is_symmetric_ = true;
        }
        void Adotx(View<const Real,1> x, View<Real,1> y) const override {
            for(int64_t i = 0; i < nrows; ++i) y(i) = d[i] * x(i);
        }
    } Att(rm_t);

    std::vector<Real> alpha(NGLLEM);
    for(int q = 0; q < NGLLEM; ++q) alpha[q] = 0.1 + 0.02 * (q % 4);

    // the same material arrays the diagonal blocks use
    TASICouplingData d;
    d.mesh = &m.mesh;
    d.alpha_T     = View<const Real,2>(alpha.data(), 1, NGLLEM);
    d.kappa_solid = View<const Real,2>(solid->xkappa.data_handle(), 1, NGLLEM);
    d.solid_count = 1;
    d.fluid_count = 1;
    d.conn_el = d.conn_ac = d.conn_theta = conn;

    // the forward step matrix, and its transpose (the adjoint step's)
    for(bool transpose : {false, true}) {
        SpMatOpTASI A(&Auu, &Axx, &Att, d, kA0, 1.4, 290.0, transpose);
        BlockJacobiPrec M(A.diagonal_blocks(), 1e-8, 500);

        const auto b = random_vec(A.ncols, 9);
        std::vector<Real> x(A.ncols, 0);
        gmres_preconditioned(A, M, View<const Real,1>(b.data(), A.ncols),
                             View<Real,1>(x.data(), A.ncols), 1e-5, 3000, 50);

        std::vector<Real> Ax(A.ncols);
        A.Adotx(View<const Real,1>(x.data(), A.ncols), View<Real,1>(Ax.data(), A.ncols));
        double rn = 0, bn = 0;
        for(int64_t i = 0; i < A.ncols; ++i) {
            const double r = (double)b[i] - Ax[i];
            rn += r * r; bn += (double)b[i] * b[i];
        }
        EXPECT_LT(std::sqrt(rn / bn), 1e-3) << "transpose = " << transpose;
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
//  the same blocks, on the device
// ---------------------------------------------------------------------------
// Everything above runs with GPU_MODE false, so the device mirrors alias the
// host arrays and not one line of the GPU path is exercised. That is the gap
// these cases close, and it is the gap that let a run of xtasi --gpu_mode get
// all the way to the time loop before dying: the blocks are what
// BlockJacobiPrec applies CG to, so a device-only defect here is invisible
// until the whole solver runs.
//
// Each case builds the SAME one-element problem twice -- once on the host for
// the reference, once with real device mirrors -- and compares.
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

// gpu::initialize() is not idempotent (it creates a fresh copy stream each call
// and leaks the handle), so do the real setup once and then only flip the flag.
void ensure_gpu_initialized()
{
    static bool done = false;
    if(!done) { gpu::initialize(true); libgll::to_device(); done = true; }
    else      { gpu::GPU_MODE = true; }
}

bool gpu_available() { return gpu::device_count() > 0; }

constexpr Real kGpuTol = 1e-4;   // float build, atomics, a different summation order

} // namespace

TEST(TASIBlocksDevice, ElasticBlockAdotxAndCgMatchHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "TASI is not on the Metal backend (plan 4.1)";
    ASSERT_TRUE(gpu_available()) << "no GPU device available";

    libgll::initialize();
    const int64_t n = (int64_t)NGLLEM * NDIM;
    const auto u = random_vec(n, 31);
    std::vector<Real> rmass_h(NGLLEM * NDIM, 1.7);

    // ---- host reference -----------------------------------------------------
    std::vector<Real> Au_host(n), cg_host(n, 0);
    int iters_host = 0;
    {
        OneElementMesh m;
        auto mat = make_solid(false);
        SpMatOpElasticBlock A(&m.mesh, mat.get(),
                              View<const int,2>(m.conn_v.data(), 1, NGLLEM),
                              View<const Real,2>(rmass_h.data(), NGLLEM, NDIM),
                              0, 0, 1, kA0, nullptr);
        A.Adotx(View<const Real,1>(u.data(), n), View<Real,1>(Au_host.data(), n));
        // CG on the block is exactly what BlockJacobiPrec::apply does
        iters_host = A.cg(View<const Real,1>(u.data(), n),
                          View<Real,1>(cg_host.data(), n), 1e-6, 200);
    }

    // ---- device -------------------------------------------------------------
    GpuModeGuard guard;
    ensure_gpu_initialized();

    OneElementMesh m;
    m.mesh.to_device();              // real padded device mirrors this time
    auto mat = make_solid(false);    // to_device() inside now allocates on device

    MemoryPool pool;
    auto d_rmass = pool.addDevice<Real>("blk/rmass", NGLLEM, NDIM);
    auto d_u     = pool.addDevice<Real>("blk/u", n);
    auto d_y     = pool.addDevice<Real>("blk/y", n);
    auto d_cg    = pool.addDevice<Real>("blk/cg", n);
    detail::deep_copy(d_rmass, View<const Real,2>(rmass_h.data(), NGLLEM, NDIM));
    detail::deep_copy(d_u, View<const Real,1>(u.data(), n));
    detail::fill(d_y, Real(0));
    detail::fill(d_cg, Real(0));

    SpMatOpElasticBlock A(&m.mesh, mat.get(),
                          m.mesh.d_conn,            // padded device connectivity
                          View<const Real,2>(d_rmass.data_handle(), NGLLEM, NDIM),
                          0, 0, 1, kA0, nullptr);

    A.Adotx(View<const Real,1>(d_u.data_handle(), n), d_y);
    gpu::sync_compute_stream();

    std::vector<Real> Au_gpu(n);
    detail::deep_copy(View<Real,1>(Au_gpu.data(), n),
                      View<const Real,1>(d_y.data_handle(), n));

    Real peak = 0;
    for(Real v : Au_host) peak = std::max(peak, std::abs(v));
    EXPECT_GT(peak, 1e-3) << "the host operator produced nothing to compare";
    for(int64_t i = 0; i < n; ++i) {
        EXPECT_NEAR(Au_gpu[i], Au_host[i], kGpuTol * peak) << "Adotx at " << i;
    }

    // and the CG solve on top of it -- the chain BlockJacobiPrec::apply drives
    const int iters_gpu = A.cg(View<const Real,1>(d_u.data_handle(), n), d_cg, 1e-6, 200);
    gpu::sync_compute_stream();

    std::vector<Real> cg_gpu(n);
    detail::deep_copy(View<Real,1>(cg_gpu.data(), n),
                      View<const Real,1>(d_cg.data_handle(), n));

    EXPECT_GT(iters_host, 0) << "the host CG did no work";
    EXPECT_LE(std::abs(iters_gpu - iters_host), 2)
        << "host took " << iters_host << " CG iterations, device " << iters_gpu;

    Real cg_peak = 0;
    for(Real v : cg_host) cg_peak = std::max(cg_peak, std::abs(v));
    EXPECT_GT(cg_peak, 1e-6) << "the host CG returned nothing";
    for(int64_t i = 0; i < n; ++i) {
        EXPECT_NEAR(cg_gpu[i], cg_host[i], kGpuTol * cg_peak) << "cg at " << i;
    }
}
#endif // WSEM_USE_GPU
