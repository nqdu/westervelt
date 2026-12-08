// compute_internal_force_from_displ_ac on the device against the host, and the numbers of
// the Metal go/no-go (gpu-portability plan 4.5, MT2): max relative error vs the
// host fp32 result, elements/s of device and host, and the cost of a launch
// followed by a sync (on Metal: a command-buffer commit + wait) against a launch
// batched with others. Runs on every GPU backend; the timings are printed, not
// checked.

#include "kernels/acoustic.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"
#include "tensor.hpp"

#include <gtest/gtest.h>
#include <fmt/base.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

using namespace WaveSem3D;
using constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;

#ifdef WSEM_USE_GPU
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

/**
 * @brief a chain of nspec elements along x sharing faces, with random geometry
 *        and a random field; host arrays in the NGLLEM layout, device arrays in
 *        the NGLL3PAD layout (padding zero)
 *
 * Only element faces are shared, as in a real mesh: the kernel writes interior
 * nodes without atomics.
 */
struct Chain {
    int nspec, ndof;
    std::vector<int> conn;               // (nspec, NGLLEM)
    std::vector<Real> displ, jacodet, jacomat;

    explicit Chain(int n) : nspec(n)
    {
        const int nx = nspec * (NGLL - 1) + 1;
        ndof = nx * NGLL * NGLL;
        conn.resize((size_t)nspec * NGLLEM);
        displ.resize((size_t)nspec * NDIM * NGLLEM);
        jacodet.resize((size_t)nspec * NGLLEM);
        jacomat.resize((size_t)nspec * NDIM * NDIM * NGLLEM);
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> u(-1.f, 1.f);
        for(int e = 0; e < nspec; ++e)
        for(int k = 0; k < NGLL; ++k) for(int j = 0; j < NGLL; ++j) for(int i = 0; i < NGLL; ++i) {
            const int q = (k * NGLL + j) * NGLL + i;
            conn[(size_t)e * NGLLEM + q] = (k * NGLL + j) * nx + e * (NGLL - 1) + i;
        }
        for(auto &x : displ) x = u(rng);
        for(auto &x : jacodet) x = 1.f + 0.2f * u(rng);
        for(size_t e = 0; e < (size_t)nspec; ++e)
        for(int a = 0; a < NDIM; ++a) for(int b = 0; b < NDIM; ++b) for(int q = 0; q < NGLLEM; ++q) {
            jacomat[((e * NDIM + a) * NDIM + b) * NGLLEM + q] = (a == b ? 1.f : 0.f) + 0.2f * u(rng);
        }
    }

    /// the host arrays repacked with a trailing extent of NGLL3PAD
    template <typename T>
    static std::vector<T> padded(const std::vector<T> &h)
    {
        const size_t rows = h.size() / NGLLEM;
        std::vector<T> d(rows * gpu::NGLL3PAD, T(0));
        for(size_t r = 0; r < rows; ++r)
            std::copy(h.begin() + r * NGLLEM, h.begin() + (r + 1) * NGLLEM, d.begin() + r * gpu::NGLL3PAD);
        return d;
    }
};

/// device copies of a Chain, freed on destruction
struct DeviceChain {
    Real *displ = nullptr, *jacodet = nullptr, *jacomat = nullptr, *force = nullptr;
    int *conn = nullptr;
    const Chain &c;

    explicit DeviceChain(const Chain &ch) : c(ch)
    {
        auto put = [](auto *&d, const auto &h) {
            gpuErrchk(gpu::allocate(d, h.size()));
            gpuErrchk(gpu::copy(d, h.data(), h.size(), 0));
        };
        put(displ, Chain::padded(c.displ));
        put(jacodet, Chain::padded(c.jacodet));
        put(jacomat, Chain::padded(c.jacomat));
        put(conn, Chain::padded(c.conn));
        gpuErrchk(gpu::allocate(force, (size_t)c.ndof));
    }
    ~DeviceChain()
    {
        (void)gpu::free_device(displ); (void)gpu::free_device(jacodet);
        (void)gpu::free_device(jacomat); (void)gpu::free_device(conn);
        (void)gpu::free_device(force);
    }

    void zero_force()
    {
        std::vector<Real> z(c.ndof, 0);
        gpuErrchk(gpu::copy(force, z.data(), z.size(), 0));
    }

    void launch(int ispec_start, int nspec_used)
    {
        const size_t P = gpu::NGLL3PAD, n = c.nspec;
        kernels::compute_internal_force_from_displ_ac(
            View<const Real,3>(displ, n, (size_t)NDIM, P), View<const Real,2>(jacodet, n, P),
            View<const Real,4>(jacomat, n, (size_t)NDIM, (size_t)NDIM, P), View<const int,2>(conn, n, P),
            View<Real,1>(force, (size_t)c.ndof), ispec_start, nspec_used, 0, true);
    }
};

void host_force(const Chain &c, std::vector<Real> &f)
{
    const size_t n = c.nspec, E = NGLLEM;
    f.assign(c.ndof, 0);
    kernels::compute_internal_force_from_displ_ac(
        View<const Real,3>(c.displ.data(), n, (size_t)NDIM, E), View<const Real,2>(c.jacodet.data(), n, E),
        View<const Real,4>(c.jacomat.data(), n, (size_t)NDIM, (size_t)NDIM, E),
        View<const int,2>(c.conn.data(), n, E), View<Real,1>(f.data(), f.size()), 0, c.nspec, 0, false);
}

// libgll::initialize() runs once in main(), before the host reference
void init_device()
{
    static bool done = false;
    if(!done) { gpu::initialize(true); done = true; }
    gpu::GPU_MODE = true;
    libgll::to_device();
}

double seconds_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

} // namespace

TEST(AcousticForceDevice, MatchesHostFp32)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    Chain c(37);
    std::vector<Real> h;
    host_force(c, h);

    init_device();
    DeviceChain d(c);
    d.zero_force();
    d.launch(0, 20);           // two launches, as the solver splits the element range
    d.launch(20, c.nspec - 20);
    std::vector<Real> g(c.ndof);
    gpuErrchk(gpu::copy(g.data(), d.force, g.size(), 1));

    double emax = 0, fmax = 0;
    for(int i = 0; i < c.ndof; ++i) {
        emax = std::max(emax, (double)std::fabs(g[i] - h[i]));
        fmax = std::max(fmax, (double)std::fabs(h[i]));
    }
    ASSERT_GT(fmax, 0.0);
    fmt::print("compute_internal_force_from_displ_ac: max |device - host| / max |host| = {:.3e}\n", emax / fmax);
    EXPECT_LT(emax / fmax, 1e-5);
}

TEST(AcousticForceDevice, ThroughputAndSyncCost)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    const int nspec = 32768, reps = 20, nsmall = 200;
    Chain c(nspec);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<Real> h;
    host_force(c, h);
    const double t_host = seconds_since(t0);

    init_device();
    DeviceChain d(c);
    d.zero_force();
    d.launch(0, nspec);                                   // warm-up (pipeline creation on Metal)
    gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));

    t0 = std::chrono::steady_clock::now();
    for(int r = 0; r < reps; ++r) d.launch(0, nspec);
    gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));
    const double t_dev = seconds_since(t0) / reps;

    // one element per launch: a sync after every launch, against one sync for all
    t0 = std::chrono::steady_clock::now();
    for(int r = 0; r < nsmall; ++r) {
        d.launch(r, 1);
        gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));
    }
    const double t_sync = seconds_since(t0) / nsmall;
    t0 = std::chrono::steady_clock::now();
    for(int r = 0; r < nsmall; ++r) d.launch(r, 1);
    gpuErrchk(gpu::stream_synchronize(gpu::stream_compute));
    const double t_batch = seconds_since(t0) / nsmall;

    fmt::print("compute_internal_force_from_displ_ac, {} elements (single precision):\n", nspec);
    fmt::print("  host:                     {:.3e} elements/s\n", nspec / t_host);
    fmt::print("  device:                   {:.3e} elements/s\n", nspec / t_dev);
    fmt::print("  launch + sync:            {:.1f} us\n", 1e6 * t_sync);
    fmt::print("  launch, batched:          {:.1f} us\n", 1e6 * t_batch);
    SUCCEED();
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
