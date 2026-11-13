// unit_stf_window: the source time functions kept on the device one window at a time.
//   * the window AcousticSolver/ElasticSolver::stf_window() loads at it % NT_STF == 0,
//     NT_STF + 2 samples, covers the two samples every interpolation of the next NT_STF
//     steps reads, forward and backward,
//   * SeisOBS::get_stf_window() gives the same samples whatever window asks for them,
//   * the source kernels give the same field, bit for bit, from a window as from the
//     whole table,
//   * the GPU kernels give the host's field, with several sources sharing nodes, up to
//     the order atomicAdd sums them in (StfWindowDevice, make test-device).
#include "gtest/gtest.h"
#include "mesh/SeisOBS.hpp"
#include "mesh/MaterialType.hpp"
#include "share/mpi/mpi.hpp"
#include "kernels/sources.hpp"
#include "constants.hpp"
#include "tensor.hpp"
#include "MemoryPool.hpp"
#include "share/gpu/gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

using namespace WaveSem3D;
using constants::NDIM;
using constants::NGLLEM;

namespace {

// floor((t - t0)/dt), as kernels::stf_index computes it
int left_sample(Real t, Real t0, Real dt)
{
    const Real x = (t - t0) / dt;
    int it = static_cast<int>(x);
    if(static_cast<Real>(it) > x) --it;
    return it;
}

// first sample of the window stf_window() loads at step it0 (it0 % nt_chunk == 0),
// forward or for a backward walk
int window_g0(int it_begin, int nt, int it0, int nt_chunk, bool backward)
{
    return backward ? it_begin + nt - 2 - it0 - nt_chunk : it_begin + it0 - 1;
}

// LDDRK stage nodes of the examples
const Real kGamma[6] = {0.0, 0.032918605146, 0.249351723343, 0.466911705055,
                        0.582030414044, 0.847252983783};

} // namespace

// Every evaluation of a step, the Newmark node and every rk stage, finds both samples
// it interpolates in the window of nt_chunk + 2 samples loaded at the last step with
// it % nt_chunk == 0: forward, and for a backward walk (it_begin 0), whose step it
// evaluates at sample g = nt-2-it and the stages above it.
TEST(StfWindow, CoversEveryEvaluationOfTheJob)
{
    const Real t0 = -1.5f, dt = 0.013f;
    for(bool backward : {false, true}) {
    for(int it_begin : {0, 1, 57}) {
    if(backward && it_begin > 0) continue;
    for(int nt : {1, 10, 23}) {
    for(int nt_chunk : {1, 3, 7, nt}) {
        for(int it = 0; it < nt; it ++) {
            const int g = backward ? nt - 2 - it : it_begin + it;
            const Real t = t0 + (Real)g * dt;
            std::vector<Real> times{t};
            for(int s = 1; s < 6; s ++) {
                times.push_back(backward ? (t + dt) - kGamma[s] * dt : (t - dt) + kGamma[s] * dt);
            }
            const int g0 = window_g0(it_begin, nt, it / nt_chunk * nt_chunk, nt_chunk, backward);
            for(Real te : times) {
                const int il = left_sample(te, t0, dt);
                SCOPED_TRACE(::testing::Message() << (backward ? "backward" : "forward")
                             << " it_begin " << it_begin << " nt " << nt << " nt_chunk "
                             << nt_chunk << " step " << it << " t " << te);
                if(il < 0) continue;              // before the axis: the kernel gives 0
                EXPECT_GE(il, g0);
                EXPECT_LE(il + 1, g0 + nt_chunk + 1);
            }
        }
    }}}}
}

// Windows of the built-in wavelets agree with each other and with the whole axis.
TEST(StfWindow, SeisOBSWindowsAgreeOnTheirOverlap)
{
    SeisOBS obs;
    for(int type = 0; type <= 3; type ++) {
        SeismicSource src{};
        src.f0 = 0.7 + 0.1 * type;
        src.timeshift = 0.05 * type;
        src.wavelet_type = type;
        obs.seisrcs.push_back(src);
    }
    // all four on this rank, in element 0 of the solid
    obs.nevts = (int)obs.seisrcs.size();
    obs.evts_ranks.assign(obs.nevts, mpi::rank());
    obs.evts_map.assign(obs.nevts, 0);
    Mesh mesh;
    mesh.elem_offset.assign((int)MaterialType::SIZE, 0);
    mesh.elem_counts.assign((int)MaterialType::SIZE, 1);
    const int solid = (int)MaterialType::SOLID;
    const int ne = obs.nevts;

    // the earliest start, -1.2/f0 + timeshift for the ricker (type 3)
    Real want_t0 = 1e20f;
    for(const auto &s : obs.seisrcs) {
        Real tt = (s.wavelet_type == 3) ? -1.2 / s.f0 + s.timeshift : -1.5 / s.f0 + s.timeshift;
        want_t0 = std::min(want_t0, tt);
    }
    const Real t0 = obs.get_stf_t0();
    EXPECT_EQ(t0, want_t0);

    const Real dt = 0.011f;
    const int nall = 400;
    std::vector<Real> all_vec((size_t)ne * NDIM * nall);
    auto all = View(all_vec.data(), ne, NDIM, nall);
    obs.get_stf_window(mesh, solid, dt, t0, 0, nall, all);

    for(int g0 : {0, 5, 123, 390}) {
        const int len = (int)std::min(13, nall - g0);
        std::vector<Real> w_vec((size_t)ne * NDIM * len);
        auto w = View(w_vec.data(), ne, NDIM, len);
        obs.get_stf_window(mesh, solid, dt, t0, g0, len, w);
        for(int ie = 0; ie < ne; ie ++)
        for(int idim = 0; idim < NDIM; idim ++)
        for(int j = 0; j < len; j ++) {
            EXPECT_EQ(w(ie,idim,j), all(ie,idim,g0 + j)) << "event " << ie << " g " << g0 + j;
        }
    }

    // samples before the axis are 0
    std::vector<Real> neg_vec((size_t)ne * NDIM * 4);
    auto neg = View(neg_vec.data(), ne, NDIM, 4);
    obs.get_stf_window(mesh, solid, dt, t0, -2, 4, neg);
    for(int ie = 0; ie < ne; ie ++)
    for(int idim = 0; idim < NDIM; idim ++) {
        EXPECT_EQ(neg(ie,idim,0), 0);
        EXPECT_EQ(neg(ie,idim,1), 0);
        EXPECT_EQ(neg(ie,idim,2), all(ie,idim,0));
        EXPECT_EQ(neg(ie,idim,3), all(ie,idim,1));
    }
}

// The forward and adjoint kernels read a window exactly as they read the whole table.
TEST(StfWindow, KernelsGiveTheSameFieldFromAWindow)
{
    // two events/receivers in one element, every dof its own node
    const int ndof = NGLLEM, nev = 2, nt_all = 60;
    std::vector<int> conn_vec(NGLLEM);
    for(int q = 0; q < NGLLEM; q ++) conn_vec[q] = q;
    View<const int,2> conn(conn_vec.data(), 1, NGLLEM);
    std::vector<int> elem_vec(nev, 0);
    View<const int,1> elem(elem_vec.data(), nev);

    std::vector<Real> terms_vec((size_t)nev * NDIM * NGLLEM), rterms_vec((size_t)nev * NGLLEM);
    for(size_t i = 0; i < terms_vec.size(); i ++) terms_vec[i] = std::sin(0.37 * i);
    for(size_t i = 0; i < rterms_vec.size(); i ++) rterms_vec[i] = std::cos(0.21 * i);
    View<const Real,3> terms(terms_vec.data(), nev, NDIM, NGLLEM);
    View<const Real,2> rterms(rterms_vec.data(), nev, NGLLEM);

    std::vector<Real> table_vec((size_t)nev * NDIM * nt_all);
    for(size_t i = 0; i < table_vec.size(); i ++) table_vec[i] = std::sin(0.05 * i) + 0.1f * (i % 7);
    View<const Real,3> table(table_vec.data(), nev, NDIM, nt_all);

    const Real t0 = -0.4f, dt = 0.02f;
    const int nt_chunk = 7;
    for(int k = 0; k < nt_all - 1; k ++) {
        const Real t = t0 + (Real)k * dt;
        std::vector<Real> times{t};
        for(int s = 1; s < 6; s ++) times.push_back((t - dt) + kGamma[s] * dt);
        for(Real te : times) {
            // the window of step k, nt_chunk + 2 samples, zero outside the table
            const int g0 = window_g0(0, nt_all - 1, k / nt_chunk * nt_chunk, nt_chunk, false);
            const int len = nt_chunk + 2;
            std::vector<Real> win_vec((size_t)nev * NDIM * len, 0);
            for(int ie = 0; ie < nev; ie ++)
            for(int idim = 0; idim < NDIM; idim ++)
            for(int j = 0; j < len && g0 + j < nt_all; j ++)
                if(g0 + j >= 0) win_vec[((size_t)ie * NDIM + idim) * len + j] = table(ie,idim,g0 + j);
            View<const Real,3> win(win_vec.data(), nev, NDIM, len);

            std::vector<Real> fa((size_t)ndof * NDIM, 0), fb((size_t)ndof * NDIM, 0);
            kernels::add_forward_source(View<Real,2>(fa.data(), ndof, NDIM), conn, elem, terms,
                                        table, te, t0, dt, nt_all, 0);
            kernels::add_forward_source(View<Real,2>(fb.data(), ndof, NDIM), conn, elem, terms,
                                        win, te, t0, dt, nt_all, (int)g0);
            EXPECT_EQ(fa, fb) << "forward, t " << te;

            std::vector<Real> aa((size_t)ndof * NDIM, 0), ab((size_t)ndof * NDIM, 0);
            kernels::add_adjoint_source(View<Real,2>(aa.data(), ndof, NDIM), conn, elem, rterms,
                                        table, te, t0, dt, nt_all, 0);
            kernels::add_adjoint_source(View<Real,2>(ab.data(), ndof, NDIM), conn, elem, rterms,
                                        win, te, t0, dt, nt_all, (int)g0);
            EXPECT_EQ(aa, ab) << "adjoint, t " << te;
        }
    }
}

#ifdef WSEM_USE_GPU
// The GPU kernels give the host's field. Sources sharing a node are summed by atomicAdd
// in no fixed order, so they agree to rounding, not bit for bit.
TEST(StfWindowDevice, KernelsMatchTheHost)
{
    ASSERT_GT(gpu::device_count(), 0) << "no CUDA-capable device available";
    struct GpuModeGuard {
        bool saved;
        GpuModeGuard() : saved(gpu::GPU_MODE) {}
        ~GpuModeGuard() { gpu::GPU_MODE = saved; }
    } guard;
    gpu::initialize(true);

    // two elements sharing half their nodes; five events, three in element 0 and
    // two in element 1, so most nodes take several contributions
    const int half = NGLLEM / 2, ndof = NGLLEM + half, nel = 2, nev = 5, nsls = 3;
    std::vector<int> conn_vec(nel * NGLLEM);
    for(int q = 0; q < NGLLEM; q ++) { conn_vec[q] = q; conn_vec[NGLLEM + q] = half + q; }
    std::vector<int> elem_vec{0, 1, 0, 1, 0};
    std::vector<uint8_t> force_vec{0, 1, 0, 0, 1};

    auto fill = [](std::vector<Real> &v, double a) {
        for(size_t i = 0; i < v.size(); i ++) v[i] = (Real)(std::sin(a * (i + 1)) + 0.25 * std::cos(3 * a * i));
    };
    std::vector<Real> terms3((size_t)nev * NDIM * NGLLEM), terms2((size_t)nev * NGLLEM);
    std::vector<Real> table((size_t)nev * NDIM * 40), table_ac((size_t)nev * (nsls + 1) * 40);
    std::vector<Real> skappa((size_t)nel * NGLLEM), dfac((size_t)nel * nsls * NGLLEM);
    fill(terms3, 0.37); fill(terms2, 0.21); fill(table, 0.05); fill(table_ac, 0.07);
    fill(skappa, 0.11); fill(dfac, 0.13);
    std::vector<Real> base3((size_t)ndof * NDIM), base1(ndof);
    fill(base3, 0.017); fill(base1, 0.019);

    MemoryPool pool;
    auto up = [&](const std::string &n, auto &v, auto... dims) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        auto d = pool.addDevice<T>("stfdev/" + n, dims...);
        detail::deep_copy(View<T,1>(d.data_handle(), v.size()), View<T,1>(v.data(), v.size()));
        return d;
    };
    auto d_conn = up("conn", conn_vec, nel, NGLLEM);
    auto d_elem = up("elem", elem_vec, nev);
    auto d_force = up("force", force_vec, nev);
    auto d_terms3 = up("terms3", terms3, nev, NDIM, NGLLEM);
    auto d_terms2 = up("terms2", terms2, nev, NGLLEM);
    auto d_table = up("table", table, nev, NDIM, 40);
    auto d_table_ac = up("table_ac", table_ac, nev, nsls + 1, 40);
    auto d_skappa = up("skappa", skappa, nel, NGLLEM);
    auto d_dfac = up("dfac", dfac, nel, nsls, NGLLEM);

    View<const int,2> h_conn(conn_vec.data(), nel, NGLLEM);
    View<const int,1> h_elem(elem_vec.data(), nev);
    View<const uint8_t,1> h_force(force_vec.data(), nev);

    const Real t0 = -0.4f, dt = 0.02f;
    const int nt = 60, it_offset = 17;      // the tables hold samples 17 .. 56
    for(Real t : {t0 + 20 * dt, t0 + 20 * dt + 0.33f * dt, t0 + 35 * dt + 0.87f * dt}) {
        SCOPED_TRACE(::testing::Message() << "t " << t);

        // vector forward and adjoint sources
        for(int which = 0; which < 2; which ++) {
            std::vector<Real> h = base3;
            auto d = up(which ? "fa" : "ff", h, ndof, NDIM);
            View<Real,2> hv(h.data(), ndof, NDIM);
            if(which == 0) {
                kernels::add_forward_source(hv, h_conn, h_elem, View<const Real,3>(terms3.data(), nev, NDIM, NGLLEM),
                    View<const Real,3>(table.data(), nev, NDIM, 40), t, t0, dt, nt, it_offset, false);
                kernels::add_forward_source(d, d_conn, d_elem, d_terms3, d_table, t, t0, dt, nt, it_offset, true);
            }
            else {
                kernels::add_adjoint_source(hv, h_conn, h_elem, View<const Real,2>(terms2.data(), nev, NGLLEM),
                    View<const Real,3>(table.data(), nev, NDIM, 40), t, t0, dt, nt, it_offset, false);
                kernels::add_adjoint_source(d, d_conn, d_elem, d_terms2, d_table, t, t0, dt, nt, it_offset, true);
            }
            gpu::sync_compute_stream();
            std::vector<Real> g(h.size());
            detail::deep_copy(View<Real,1>(g.data(), g.size()), View<Real,1>(d.data_handle(), g.size()));
            for(size_t i = 0; i < h.size(); i ++) {
                EXPECT_NEAR(g[i], h[i], 1e-5f * std::max((Real)1, std::abs(h[i])))
                    << (which ? "adjoint" : "forward") << " at " << i;
            }
            pool.eraseDevice(which ? "stfdev/fa" : "stfdev/ff");
        }

        // viscoacoustic, pressure and force sources mixed
        std::vector<Real> h = base1;
        auto d = up("fv", h, ndof);
        kernels::add_forward_source_visco_ac(View<Real,1>(h.data(), ndof), h_conn, h_elem, h_force,
            View<const Real,2>(terms2.data(), nev, NGLLEM), View<const Real,3>(table_ac.data(), nev, nsls + 1, 40),
            View<const Real,2>(skappa.data(), nel, NGLLEM), View<const Real,3>(dfac.data(), nel, nsls, NGLLEM),
            t, t0, dt, nt, it_offset, false);
        kernels::add_forward_source_visco_ac(d, d_conn, d_elem, d_force, d_terms2, d_table_ac, d_skappa, d_dfac,
            t, t0, dt, nt, it_offset, true);
        gpu::sync_compute_stream();
        std::vector<Real> g(h.size());
        detail::deep_copy(View<Real,1>(g.data(), g.size()), View<Real,1>(d.data_handle(), g.size()));
        for(size_t i = 0; i < h.size(); i ++) {
            EXPECT_NEAR(g[i], h[i], 1e-5f * std::max((Real)1, std::abs(h[i])))
                << "viscoacoustic at " << i;
        }
        pool.eraseDevice("stfdev/fv");
    }
}
#endif // WSEM_USE_GPU

// own main: SeisOBS asks for the MPI rank
int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
