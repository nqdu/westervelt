#include <gtest/gtest.h>

#include "share/io/WavefieldIO.hpp"
#include "share/mpi/mpi.hpp"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <string>

using WaveSem3D::Real;
using WaveSem3D::View;
using WaveSem3D::WavefieldIO;
namespace detail = WaveSem3D::detail;

class MPIEnvironment : public ::testing::Environment {
public:
    void SetUp() override {
        int initialized;
        MPI_Initialized(&initialized);
        if(!initialized) {
            WaveSem3D::mpi::initialize(nullptr, nullptr);
        }
    }
    void TearDown() override {
        int finalized;
        MPI_Finalized(&finalized);
        if(!finalized) {
            WaveSem3D::mpi::finalize();
        }
    }
};

::testing::Environment *const mpi_env =
    ::testing::AddGlobalTestEnvironment(new MPIEnvironment);

namespace {

void fill_host(View<Real,1> v, Real val)
{
    for(std::size_t i = 0; i < v.size(); i++) v(i) = val;
}

double index_dot(View<Real,1> v)
{
    double dot = 0.;
    for(std::size_t i = 0; i < v.size(); i++) dot += static_cast<double>(i) * v(i);
    return dot;
}

// Collated layout: fill the one-step device buf; WavefieldIO stages it internally.
void fill_buf_collated(WavefieldIO &wf, Real val)
{
    auto h_buf = std::make_unique<Real[]>(wf.buffer().size());
    View<Real,1> h_view(h_buf.get(), wf.buffer().size());
    fill_host(h_view, val);
    detail::deep_copy(wf.buffer(), h_view);
}

double dot_buf_collated(WavefieldIO &wf)
{
    auto h_buf = std::make_unique<Real[]>(wf.buffer().size());
    View<Real,1> h_view(h_buf.get(), wf.buffer().size());
    detail::deep_copy(h_view, wf.buffer());
    return index_dot(h_view);
}

// Decimated layout: fill/read the device buf; write() copies buf→buf_cpu internally.
void fill_buf_decimated(WavefieldIO &wf, Real val)
{
    auto h_buf = std::make_unique<Real[]>(wf.buffer().size());
    View<Real,1> h_view(h_buf.get(), wf.buffer().size());
    fill_host(h_view, val);
    detail::deep_copy(wf.buffer(), h_view);
}

double dot_buf_decimated(WavefieldIO &wf)
{
    auto h_buf = std::make_unique<Real[]>(wf.buffer().size());
    View<Real,1> h_view(h_buf.get(), wf.buffer().size());
    detail::deep_copy(h_view, wf.buffer());
    return index_dot(h_view);
}

std::string unique_path(const char *tag)
{
    const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
    return std::string("/tmp/wsem_wfio_") + info->test_suite_name() + "_" +
           info->name() + "_" + tag + ".bin";
}

void remove_rank_file(const std::string &base)
{
    int myrank = WaveSem3D::mpi::rank();
    std::filesystem::remove(base + ".rank." + std::to_string(myrank));
}

} // namespace

TEST(WavefieldIO, DecimatedBackwardRoundTrip)
{
    constexpr int n = 8;
    constexpr int nt = 100;
    constexpr int nt_dump = 5;
    const int nsnap = nt / nt_dump;

    std::string fname = unique_path("decim");
    remove_rank_file(fname);

    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'w', 1);
        ASSERT_EQ(wf.num_blocks(), nsnap);
        for(int k = 0; k < nsnap; k++) {
            fill_buf_decimated(wf, static_cast<Real>(k + 1));
            wf.write();
        }
        wf.close();
    }

    double sum = 0.;
    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'r', 1, 'B');
        for(int c = 0; c < nsnap; c++) {
            wf.read();
            sum += dot_buf_decimated(wf);
        }
        wf.close();
    }

    double expected = 0.;
    for(int k = 0; k < nsnap; k++) expected += (k + 1) * (n * (n - 1) / 2.0);
    EXPECT_NEAR(sum, expected, 1e-2);

    remove_rank_file(fname);
}

TEST(WavefieldIO, CollatedBackwardRoundTripPartialTail)
{
    constexpr int n = 8;
    constexpr int nt = 102;
    constexpr int nt_dump = 5;

    std::string fname = unique_path("collB");
    remove_rank_file(fname);

    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'w', 0);
        ASSERT_EQ(wf.num_blocks(), (nt + nt_dump - 1) / nt_dump);
        ASSERT_EQ(wf.last_rows(), nt - (wf.num_blocks() - 1) * nt_dump);
        for(int it = 0; it < nt; it++) {
            fill_buf_collated(wf, static_cast<Real>(it));
            wf.write();
        }
        wf.close();
    }

    double sum = 0.;
    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'r', 0, 'B');
        for(int it = nt - 1; it >= 0; it--) {
            wf.read();
            sum += dot_buf_collated(wf);
        }
        wf.close();
    }

    double expected = 0.;
    for(int it = 0; it < nt; it++) expected += it * (n * (n - 1) / 2.0);
    EXPECT_NEAR(sum, expected, 1e-1);

    remove_rank_file(fname);
}

TEST(WavefieldIO, CollatedForwardRoundTripPartialTail)
{
    constexpr int n = 8;
    constexpr int nt = 102;
    constexpr int nt_dump = 5;

    std::string fname = unique_path("collF");
    remove_rank_file(fname);

    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'w', 0);
        for(int it = 0; it < nt; it++) {
            fill_buf_collated(wf, static_cast<Real>(it));
            wf.write();
        }
        wf.close();
    }

    double sum = 0.;
    {
        WavefieldIO wf;
        wf.open(n, fname, nt, nt_dump, 'r', 0, 'F');
        for(int it = 0; it < nt; it++) {
            wf.read();
            sum += dot_buf_collated(wf);
        }
        wf.close();
    }

    double expected = 0.;
    for(int it = 0; it < nt; it++) expected += it * (n * (n - 1) / 2.0);
    EXPECT_NEAR(sum, expected, 1e-1);

    remove_rank_file(fname);
}

// a job of a split run reads its own window of a longer collated file: rows
// row_offset .. row_offset + nt_win - 1, in either order, with a short last block
TEST(WavefieldIO, CollatedWindowAtRowOffset)
{
    constexpr int n = 8;
    constexpr int nt_file = 40;
    constexpr int nt_dump = 3;
    constexpr int row_offset = 13;
    constexpr int nt_win = 17;

    std::string fname = unique_path("window");
    remove_rank_file(fname);

    {
        WavefieldIO wf;
        wf.open(n, fname, nt_file, nt_dump, 'w', 0);
        for(int it = 0; it < nt_file; it++) {
            fill_buf_collated(wf, static_cast<Real>(it));
            wf.write();
        }
        wf.close();
    }

    const double row_dot = n * (n - 1) / 2.0;
    for(char order : {'F', 'B'}) {
        WavefieldIO wf;
        wf.open(n, fname, nt_win, nt_dump, 'r', 0, order, row_offset);
        for(int k = 0; k < nt_win; k++) {
            wf.read();
            const int row = (order == 'F') ? row_offset + k : row_offset + nt_win - 1 - k;
            EXPECT_DOUBLE_EQ(dot_buf_collated(wf), row * row_dot)
                << "order " << order << ", read " << k;
        }
        wf.close();
    }

    remove_rank_file(fname);
}

// a checkpoint replay reads a forward window segment by segment, last segment
// first, each from its own first step: seek() lands inside and at the edge of a
// block, in the short last block, and right after the previous segment was read
TEST(WavefieldIO, CollatedForwardSeekReplaysSegments)
{
    constexpr int n = 8;
    constexpr int nt_file = 40;
    constexpr int nt_dump = 4;
    constexpr int row_offset = 5;
    constexpr int nt_win = 29;     // 7 full blocks and a last one of 1 row
    constexpr int seg = 6;         // segment starts 0, 6, 12, ... cut across blocks

    std::string fname = unique_path("seek");
    remove_rank_file(fname);

    {
        WavefieldIO wf;
        wf.open(n, fname, nt_file, nt_dump, 'w', 0);
        for(int it = 0; it < nt_file; it++) {
            fill_buf_collated(wf, static_cast<Real>(it));
            wf.write();
        }
        wf.close();
    }

    const double row_dot = n * (n - 1) / 2.0;
    WavefieldIO wf;
    wf.open(n, fname, nt_win, nt_dump, 'r', 0, 'F', row_offset);
    // the prefetch open() started for block 0 is still in flight at the first seek
    for(int s0 = (nt_win - 1) / seg * seg; s0 >= 0; s0 -= seg) {
        wf.seek(s0);
        for(int s = s0; s < std::min(s0 + seg, nt_win); s++) {
            wf.read();
            EXPECT_DOUBLE_EQ(dot_buf_collated(wf), (row_offset + s) * row_dot)
                << "segment " << s0 << ", step " << s;
        }
    }
    // seek back after only part of a segment was read
    wf.seek(10);
    wf.read();
    wf.seek(3);
    for(int s = 3; s < 9; s++) {
        wf.read();
        EXPECT_DOUBLE_EQ(dot_buf_collated(wf), (row_offset + s) * row_dot) << "step " << s;
    }
    wf.close();

    remove_rank_file(fname);
}
