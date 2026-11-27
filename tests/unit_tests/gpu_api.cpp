// The byte-level GPU API of share/gpu/gpu.hpp, the same checks on every backend
// (CUDA, HIP, Metal): allocation, 1-D and 2-D copies, events, pointer_kind on
// interior pointers (sub-views), and detail::fill on device memory. On Metal
// this is the first device suite to run (plan 4.4, MT2): it exercises the
// shared-buffer registry and the sync points of resource_metal.cpp without any
// kernel.

#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "MemoryPool.hpp"
#include "tensor.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <numeric>
#include <vector>

using namespace WaveSem3D;

#ifdef WSEM_USE_GPU
namespace {

// gpu::initialize sets the process-global GPU_MODE; put it back afterwards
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
}

std::vector<float> iota_vec(std::size_t n, float start)
{
    std::vector<float> v(n);
    std::iota(v.begin(), v.end(), start);
    return v;
}

} // namespace

TEST(GpuApiDevice, BackendMatchesTheBuild)
{
#if defined(WSEM_GPU_METAL)
    EXPECT_EQ(gpu::backend(), gpu::Backend::Metal);
#elif defined(WSEM_GPU_HIP)
    EXPECT_EQ(gpu::backend(), gpu::Backend::Hip);
#else
    EXPECT_EQ(gpu::backend(), gpu::Backend::Cuda);
#endif
}

TEST(GpuApiDevice, AllocCopyRoundTripAndPointerKind)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    init_device();

    const std::size_t n = 1000;
    const auto h = iota_vec(n, 1.f);
    float *d = nullptr, *d2 = nullptr, *p = nullptr;
    ASSERT_EQ(gpu::allocate(d, n), gpu::success);
    ASSERT_EQ(gpu::allocate(d2, n), gpu::success);
    ASSERT_EQ(gpu::allocateHost(p, n), gpu::success);

    EXPECT_EQ(gpu::pointer_kind(d), gpu::PointerKind::Device);
    EXPECT_EQ(gpu::pointer_kind(p), gpu::PointerKind::Pinned);
    EXPECT_EQ(gpu::pointer_kind(h.data()), gpu::PointerKind::Host);
    // an interior pointer (a sub-view) is still device memory
    EXPECT_EQ(gpu::pointer_kind(d + 517), gpu::PointerKind::Device);

    ASSERT_EQ(gpu::copy(d, h.data(), n, 0), gpu::success);
    ASSERT_EQ(gpu::memcpy(d2, d, n * sizeof(float), gpu::MemcpyKind::DeviceToDevice), gpu::success);
    ASSERT_EQ(gpu::copy(p, d2, n, 1), gpu::success);
    for(std::size_t i = 0; i < n; ++i) ASSERT_EQ(p[i], h[i]) << "i = " << i;

    // a copy at an offset inside both allocations (sub-views)
    std::vector<float> back(100, -1.f);
    ASSERT_EQ(gpu::copy(back.data(), d2 + 300, 100, 1), gpu::success);
    for(int i = 0; i < 100; ++i) ASSERT_EQ(back[i], h[300 + i]);

    EXPECT_EQ(gpu::free_device(d), gpu::success);
    EXPECT_EQ(gpu::free_device(d2), gpu::success);
    EXPECT_EQ(gpu::free_pinned(p), gpu::success);
}

TEST(GpuApiDevice, Copy2DWithPaddedDeviceRows)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    init_device();

    // host rows of 125 floats, device rows padded to 128 (the NGLL3PAD layout)
    const std::size_t rows = 7, w = 125, pad = gpu::NGLL3PAD;
    const auto h = iota_vec(rows * w, 0.5f);
    float *d = nullptr;
    ASSERT_EQ(gpu::allocate(d, rows * pad), gpu::success);
    std::vector<float> marker(rows * pad, -7.f);
    ASSERT_EQ(gpu::copy(d, marker.data(), rows * pad, 0), gpu::success);

    ASSERT_EQ(gpu::copy2D(d, pad * sizeof(float), h.data(), w * sizeof(float), w, rows, 0), gpu::success);

    // the padding is untouched, the rows land at their pitch
    std::vector<float> raw(rows * pad);
    ASSERT_EQ(gpu::copy(raw.data(), d, rows * pad, 1), gpu::success);
    for(std::size_t r = 0; r < rows; ++r) {
        for(std::size_t c = 0; c < w; ++c)   ASSERT_EQ(raw[r * pad + c], h[r * w + c]);
        for(std::size_t c = w; c < pad; ++c) ASSERT_EQ(raw[r * pad + c], -7.f);
    }

    std::vector<float> back(rows * w, 0.f);
    ASSERT_EQ(gpu::copy2DAsync(back.data(), w * sizeof(float), d, pad * sizeof(float), w, rows, 1,
                               gpu::stream_copy), gpu::success);
    ASSERT_EQ(gpu::stream_synchronize(gpu::stream_copy), gpu::success);
    EXPECT_EQ(back, h);
    EXPECT_EQ(gpu::free_device(d), gpu::success);
}

TEST(GpuApiDevice, AsyncCopiesOrderedByEvents)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    init_device();

    // the WavefieldIO pattern: work on the compute stream, an event, the copy
    // stream waits for it, an async copy back, then a host wait on a second event
    const std::size_t n = 4096;
    const auto h = iota_vec(n, 3.f);
    float *d = nullptr, *p = nullptr;
    ASSERT_EQ(gpu::allocate(d, n), gpu::success);
    ASSERT_EQ(gpu::allocateHost(p, n), gpu::success);

    gpu::Event done_compute, done_copy;
    ASSERT_EQ(gpu::event_create(done_compute), gpu::success);
    ASSERT_EQ(gpu::event_create(done_copy), gpu::success);
    EXPECT_TRUE(static_cast<bool>(done_compute));

    ASSERT_EQ(gpu::copyAsync(d, h.data(), n, 0, gpu::stream_compute), gpu::success);
    ASSERT_EQ(gpu::event_record(done_compute, gpu::stream_compute), gpu::success);
    ASSERT_EQ(gpu::stream_wait_event(gpu::stream_copy, done_compute), gpu::success);
    ASSERT_EQ(gpu::copyAsync(p, d, n, 1, gpu::stream_copy), gpu::success);
    ASSERT_EQ(gpu::event_record(done_copy, gpu::stream_copy), gpu::success);
    ASSERT_EQ(gpu::event_synchronize(done_copy), gpu::success);
    for(std::size_t i = 0; i < n; ++i) ASSERT_EQ(p[i], h[i]) << "i = " << i;

    EXPECT_EQ(gpu::event_destroy(done_compute), gpu::success);
    EXPECT_EQ(gpu::event_destroy(done_copy), gpu::success);
    EXPECT_FALSE(static_cast<bool>(done_compute));
    EXPECT_EQ(gpu::free_device(d), gpu::success);
    EXPECT_EQ(gpu::free_pinned(p), gpu::success);
}

TEST(GpuApiDevice, FillAndDeepCopyThroughMemoryPool)
{
    ASSERT_GT(gpu::device_count(), 0) << "no GPU device available";
    GpuModeGuard guard;
    init_device();

    // detail::fill on device memory (Thrust on CUDA/HIP, a host fill after a
    // sync on Metal) and deep_copy between device and host, on a sub-view
    MemoryPool pool;
    const std::size_t n = 513;
    auto dv = pool.addDevice<float>("gpu_api/dv", n);
    detail::fill(dv, 2.5f);
    detail::fill(View<float,1>(dv.data_handle() + 100, 50), -1.f, gpu::stream_compute);

    std::vector<float> h(n, 0.f);
    detail::deep_copy(View<float,1>(h.data(), n), View<const float,1>(dv.data_handle(), n));
    for(std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(h[i], (i >= 100 && i < 150) ? -1.f : 2.5f) << "i = " << i;
    }
}
#endif

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
