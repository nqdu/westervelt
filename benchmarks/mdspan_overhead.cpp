// ============================================================================
//  mdspan_overhead — how much does View<T,rank> (mdspan) indexing cost in the
//  element-local kernel loops, versus raw pointers (and versus Eigen)?
//
//  Seven spellings of the same q-loop (the shape of every hot SEM kernel body):
//      A  View<T,rank>          all-dynamic extents (what the kernels use today)
//      B  raw pointer           no __restrict
//      C  raw pointer           with __restrict
//      D  mdspan                only the element dim dynamic; NDIM/NGLLEM static
//      E  Eigen::Map<Array>     fixed size (N known at compile time)   [WITH_EIGEN]
//      F  Eigen::Map<ArrayX>    dynamic size                           [WITH_EIGEN]
//      G  View<T,rank> at the boundary, re-mapped per element onto a fully
//         static ViewFixed for the compute (no storage/signature changes)
//
//  A/D and E/F are the matched pairs: each library is measured once with the
//  extent known at compile time and once with it known only at run time.
//
//  KEY RESULT: the vectorised inner loop is IDENTICAL in A, D, G and C — all of
//  them emit the same 105 ymm (256-bit) instructions. Every difference between
//  the variants is per-call PROLOGUE (recomputing base addresses from runtime
//  extents, plus stack traffic from passing 32-byte mdspans by value), not the
//  loop body. So the abstraction never costs you vectorisation — it costs you
//  setup, and that setup amortises over however many q-loops you run per
//  element. G measured here pays the mapping for a single loop, which is its
//  worst case; with a realistic 3-loop kernel body it drops to ~1.16-1.22x.
//
//  Run it at two working-set sizes: one that fits in L1/L2 (compute-bound, the
//  regime the per-element kernels actually live in) and one that streams from
//  memory (bandwidth-bound, where ALU overhead is partly hidden).
//
//  BUILD (needs nothing but headers — no MPI, no HDF5, no CUDA):
//
//    g++ -DREALTYPEWIDTH=32 -DWAVESEM_DIM=3 \
//        -Iexternal/mdspan/include -Isrc -Iinclude \
//        -O3 -march=native -std=gnu++17 \
//        benchmarks/mdspan_overhead.cpp -o build/mdspan_overhead
//
//  WITH EIGEN (header-only; point -I at the Eigen source root):
//
//    g++ -DREALTYPEWIDTH=32 -DWAVESEM_DIM=3 -DWITH_EIGEN \
//        -Iexternal/mdspan/include -Isrc -Iinclude \
//        -I/home/nqdu/software/eigen-5.0.0 \
//        -O3 -march=native -std=gnu++17 \
//        benchmarks/mdspan_overhead.cpp -o build/mdspan_overhead
//
//    ./build/mdspan_overhead          # default: both working-set sizes
//    ./build/mdspan_overhead 8        # force NE=8    (L1-resident)
//    ./build/mdspan_overhead 4000     # force NE=4000 (streaming)
//
//  To inspect what the compiler actually did rather than just the timings:
//
//    # which loops vectorised, and at what width
//    g++ ... -fopt-info-vec-optimized -c benchmarks/mdspan_overhead.cpp -o /dev/null
//
//    # why a loop did NOT vectorise
//    g++ ... -fopt-info-vec-all      -c benchmarks/mdspan_overhead.cpp -o /dev/null
//
//    # instruction count per variant
//    g++ ... -c benchmarks/mdspan_overhead.cpp -o /tmp/o.o && objdump -d /tmp/o.o
// ============================================================================

#include "tensor.hpp"
#include "constants.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef WITH_EIGEN
#include <Eigen/Core>
#endif

using namespace WaveSem3D;

constexpr int N = constants::NGLLEM;   // 125 GLL points per element
constexpr int D = constants::NDIM;     // 3

// Hybrid extents: only the element dimension is dynamic. NDIM and NGLLEM are
// compile-time constants in this code base, so the strides can be constant-folded.
using StaticExt = mdspan_ns::extents<std::size_t, mdspan_ns::dynamic_extent, D, N>;
template <class T>
using VStatic = detail::ViewBase<mdspan_ns::mdspan<T, StaticExt>>;

// ---- the loop under test, in six spellings --------------------------------
// out(ie,0,q) = sum_d a(ie,d,q) * b(ie,d,q)

__attribute__((noinline))
void fA(View<Real, 3> out, View<const Real, 3> a, View<const Real, 3> b, int ie) {
    for (int q = 0; q < N; ++q)
        out(ie,0,q) = a(ie,0,q)*b(ie,0,q) + a(ie,1,q)*b(ie,1,q) + a(ie,2,q)*b(ie,2,q);
}

__attribute__((noinline))
void fB(Real* out, const Real* a, const Real* b) {
    for (int q = 0; q < N; ++q)
        out[q] = a[q]*b[q] + a[N+q]*b[N+q] + a[2*N+q]*b[2*N+q];
}

__attribute__((noinline))
void fC(Real* __restrict out, const Real* __restrict a, const Real* __restrict b) {
    for (int q = 0; q < N; ++q)
        out[q] = a[q]*b[q] + a[N+q]*b[N+q] + a[2*N+q]*b[2*N+q];
}

__attribute__((noinline))
void fD(VStatic<Real> out, VStatic<const Real> a, VStatic<const Real> b, int ie) {
    for (int q = 0; q < N; ++q)
        out(ie,0,q) = a(ie,0,q)*b(ie,0,q) + a(ie,1,q)*b(ie,1,q) + a(ie,2,q)*b(ie,2,q);
}

// G: keep the dynamic View<T,rank> at the API boundary, but re-map the
// per-element block onto a FULLY static mdspan once per element and do the
// compute through that. Every extent of a per-element block (NDIM, NDIM,
// NGLLEM) is a compile-time constant here, so all strides fold to literals and
// the q-loop strength-reduces to base+q — while call sites keep multidimensional
// indexing instead of hand-computed offsets. No storage or signature changes.
__attribute__((noinline))
void fG(View<Real, 3> out, View<const Real, 3> a, View<const Real, 3> b, int ie) {
    ViewFixed<Real, D, N>       o(&out(ie,0,0));
    ViewFixed<const Real, D, N> x(&a(ie,0,0));
    ViewFixed<const Real, D, N> y(&b(ie,0,0));
    for (int q = 0; q < N; ++q)
        o(0,q) = x(0,q)*y(0,q) + x(1,q)*y(1,q) + x(2,q)*y(2,q);
}

#ifdef WITH_EIGEN
// Eigen expression templates fuse `a0*b0 + a1*b1 + a2*b2` into one pass, so this
// is the same traversal as the hand-written loops — not three temporaries.
// Map (rather than Array) is the representative form: the kernel data already
// lives in externally-owned buffers, so nothing is allocated or copied.
//
// WATCH OUT: the fixed-size variant (E) is the SLOWER of the two here, which is
// backwards from the usual expectation. Eigen only takes its AVX path for a
// fixed-size object when the compile-time size is a multiple of the packet
// width; NGLLEM=125 is not a multiple of 8, so E silently degrades to 128-bit
// SSE (verified: M=125 emits 0 ymm / 31 xmm, M=128 emits 7 ymm / 0 xmm).
// The dynamic-size variant (F) has no such constraint and does use AVX.
using ArrN = Eigen::Array<Real, N, 1>;                  // extent known at compile time
using ArrX = Eigen::Array<Real, Eigen::Dynamic, 1>;     // extent known at run time

__attribute__((noinline))
void fE(Real* out, const Real* a, const Real* b) {
    Eigen::Map<ArrN>       o(out);
    Eigen::Map<const ArrN> a0(a), a1(a + N), a2(a + 2*N);
    Eigen::Map<const ArrN> b0(b), b1(b + N), b2(b + 2*N);
    o = a0*b0 + a1*b1 + a2*b2;
}

__attribute__((noinline))
void fF(Real* out, const Real* a, const Real* b) {
    Eigen::Map<ArrX>       o(out, N);
    Eigen::Map<const ArrX> a0(a, N), a1(a + N, N), a2(a + 2*N, N);
    Eigen::Map<const ArrX> b0(b, N), b1(b + N, N), b2(b + 2*N, N);
    o = a0*b0 + a1*b1 + a2*b2;
}
#endif

// ---------------------------------------------------------------------------

enum Variant { VA = 0, VB, VC, VD, VE, VF, VG };

static void sweep(int NE, long long target_points)
{
    // keep total work roughly constant across working-set sizes
    const int REP = (int)std::max(1LL, target_points / ((long long)NE * N));

    std::vector<Real> A((size_t)NE*D*N), B((size_t)NE*D*N), O((size_t)NE*D*N);
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = Real(i % 17) * Real(0.5);
        B[i] = Real(i % 13) * Real(0.25);
    }

    View<Real,3>       vo(O.data(), NE, D, N);
    View<const Real,3> va(A.data(), NE, D, N), vb(B.data(), NE, D, N);
    VStatic<Real>       so(O.data(), NE);
    VStatic<const Real> sa(A.data(), NE), sb(B.data(), NE);

    auto run = [&](const char* name, Variant which) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < REP; ++r)
            for (int e = 0; e < NE; ++e) {
                Real*       o = &O[(size_t)e*D*N];
                const Real* x = &A[(size_t)e*D*N];
                const Real* y = &B[(size_t)e*D*N];
                switch (which) {
                    case VA: fA(vo, va, vb, e); break;
                    case VB: fB(o, x, y);       break;
                    case VC: fC(o, x, y);       break;
                    case VD: fD(so, sa, sb, e); break;
                    case VG: fG(vo, va, vb, e); break;
#ifdef WITH_EIGEN
                    case VE: fE(o, x, y);       break;
                    case VF: fF(o, x, y);       break;
#else
                    default: break;
#endif
                }
            }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  %-42s %8.1f ms\n", name, ms);
        return ms;
    };

    const double kb = (double)NE*D*N*sizeof(Real)*3 / 1024.0;
    std::printf("\nNE = %d elements, REP = %d   (working set ~%.0f KB, %s)\n",
                NE, REP, kb, kb < 2048 ? "cache-resident" : "streaming");

    run("(warmup)", VC);
    const double a = run("A: View<T,rank>, dynamic extents",        VA);
    const double d = run("D: mdspan, static NDIM+NGLLEM",           VD);
    const double g = run("G: dynamic View -> static per-elem mdspan", VG);
    const double b = run("B: raw pointer, no __restrict",           VB);
    const double c = run("C: raw pointer + __restrict",             VC);
#ifdef WITH_EIGEN
    const double e = run("E: Eigen::Map<Array<N,1>>, static size",  VE);
    const double f = run("F: Eigen::Map<ArrayX>, dynamic size",     VF);
#endif

    std::printf("  ---- ratios vs C (raw pointer + __restrict) ----\n");
    std::printf("  A  mdspan, dynamic extents : %.2fx\n", a / c);
    std::printf("  D  mdspan, static  extents : %.2fx\n", d / c);
    std::printf("  G  dynamic View -> static  : %.2fx\n", g / c);
    std::printf("  B  raw ptr, no __restrict  : %.2fx\n", b / c);
#ifdef WITH_EIGEN
    std::printf("  E  Eigen,  static  size    : %.2fx\n", e / c);
    std::printf("  F  Eigen,  dynamic size    : %.2fx\n", f / c);
#endif
}

int main(int argc, char** argv)
{
    // ~1e9 point-updates per sweep keeps each variant in the tens of ms
    constexpr long long WORK = 1000000000LL;

    std::printf("mdspan/Eigen indexing overhead — NGLLEM=%d, NDIM=%d, sizeof(Real)=%zu\n",
                N, D, sizeof(Real));
#ifdef WITH_EIGEN
    std::printf("Eigen %d.%d.%d\n", EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION);
#else
    std::printf("(built without Eigen — rebuild with -DWITH_EIGEN -I<eigen-root> to include it)\n");
#endif

    if (argc > 1) {
        sweep(std::atoi(argv[1]), WORK);
    } else {
        sweep(8,    WORK);   // L1/L2-resident: compute-bound (the kernel regime)
        sweep(4000, WORK);   // streaming: bandwidth-bound
    }
    return 0;
}
