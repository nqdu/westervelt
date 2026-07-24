// ============================================================================
//  dudxi_batching — measure the NGLL=5 ceiling for the spectral-element
//  derivative before deciding whether to rewrite compute_dudxi_impl_ in mxm.hpp.
//
//  The operation (3 fields at once, on a NG x NG x NG element cube, node index
//  q = k*NG2 + j*NG + i, i the fast axis):
//
//    DIR=0:  du(i,j,k) = sum_p u(p,j,k) * h(i,p)   contract the FAST axis
//    DIR=1:  du(i,j,k) = sum_p u(i,p,k) * h(j,p)
//    DIR=2:  du(i,j,k) = sum_p u(i,j,p) * h(k,p)   contract the SLOW axis
//
//  "Spectators" = the two axes NOT being differentiated (NG2 = 25 of them).
//  Batching them = making the 25 spectators the innermost, unit-stride loop
//  instead of the 5-wide contraction, so AVX vectors fill.
//
//  Variants (all must produce identical output to the reference):
//    cur<DIR>     current manual 5-term unroll (baseline, from mxm.hpp)
//    batch2       DIR=2, spectators innermost, NO transpose (the clean case)
//    d0naive      == cur<0>, the strided worst case
//    d0trans      DIR=0 via transpose -> batch -> transpose back
//
//  BUILD:
//    g++ -DREALTYPEWIDTH=32 -DWAVESEM_DIM=3 \
//        -Iexternal/mdspan/include -Isrc -Iinclude \
//        -O3 -march=native -std=gnu++17 \
//        benchmarks/dudxi_batching.cpp -o build/dudxi_batching
//
//    # SIMD width actually used per variant:
//    g++ ... -fopt-info-vec-optimized -c benchmarks/dudxi_batching.cpp -o /dev/null
//
//  RESULT (gcc -O3 -march=native, AVX2; correctness maxdiff = 0 for all):
//      batch2  vs cur<2> : 1.78x SLOWER
//      d0trans vs cur<0> : 2.32x SLOWER
//  Spectator-batching LOSES here. cur<DIR> is fully unrolled (NG=5 is a compile-
//  time constant), so all 375 FMAs are register-resident and the 3 fields give
//  enough ILP to saturate both FMA units with no loop overhead and no intermediate
//  memory traffic. batch2 does use AVX (57 ymm vs cur's 0) and fewer static ops,
//  but its 5 read-modify-write accumulation passes over the output array serialise
//  on memory and cost more than the wider vectors save — the whole element already
//  fits in registers. Classic small-kernel outcome: unrolled scalar > vectorised.
//  CONCLUSION: do NOT rewrite compute_dudxi_impl_; it is already near-optimal at
//  NGLL=5. A real further win needs vectorisation over ELEMENTS (SIMD width = the
//  element batch, independent of NG), which is an architecture-wide change.
// ============================================================================

#include "constants.hpp"

#include <chrono>
#include <cstdio>
#include <cmath>
#include <vector>

using Real = float;
using WaveSem3D::constants::NGLL;      // 5
constexpr int NG  = NGLL;
constexpr int NG2 = NG * NG;           // 25 spectators
constexpr int NE  = NG2 * NG;          // 125 nodes per element

// ---- reference: the current mxm.hpp implementation --------------------------
template <int DIR>
__attribute__((noinline))
void cur(const Real* __restrict u1, const Real* __restrict u2, const Real* __restrict u3,
         const Real* __restrict h,
         Real* __restrict d1, Real* __restrict d2, Real* __restrict d3)
{
    constexpr int stride = (DIR == 0) ? 1 : (DIR == 1) ? NG : NG2;
    for (int k = 0; k < NG; ++k)
    for (int j = 0; j < NG; ++j)
    for (int i = 0; i < NG; ++i) {
        const int out = k * NG2 + j * NG + i;
        const Real* __restrict hp;
        int base;
        if constexpr (DIR == 0) { hp = h + i * NG; base = k * NG2 + j * NG; }
        else if constexpr (DIR == 1) { hp = h + j * NG; base = k * NG2 + i; }
        else { hp = h + k * NG; base = j * NG + i; }
        Real s1 = 0, s2 = 0, s3 = 0;
        for (int p = 0; p < NG; ++p) {
            const int idx = base + p * stride;
            s1 += u1[idx] * hp[p];
            s2 += u2[idx] * hp[p];
            s3 += u3[idx] * hp[p];
        }
        d1[out] = s1; d2[out] = s2; d3[out] = s3;
    }
}

// ---- batch2: DIR=2, spectators (i,j) innermost -----------------------------
// du(i,j,k) = sum_p u(i,j,p) * h(k,p);  node = k*NG2 + s, s = j*NG+i (the 25
// spectators are the low NG2 contiguous entries), u(i,j,p) = u[p*NG2 + s].
__attribute__((noinline))
void batch2(const Real* __restrict u1, const Real* __restrict u2, const Real* __restrict u3,
            const Real* __restrict h,
            Real* __restrict d1, Real* __restrict d2, Real* __restrict d3)
{
    for (int k = 0; k < NG; ++k) {
        Real* __restrict o1 = d1 + k * NG2;
        Real* __restrict o2 = d2 + k * NG2;
        Real* __restrict o3 = d3 + k * NG2;
        for (int s = 0; s < NG2; ++s) { o1[s] = 0; o2[s] = 0; o3[s] = 0; }
        for (int p = 0; p < NG; ++p) {
            const Real hkp = h[k * NG + p];
            const Real* __restrict a1 = u1 + p * NG2;
            const Real* __restrict a2 = u2 + p * NG2;
            const Real* __restrict a3 = u3 + p * NG2;
            for (int s = 0; s < NG2; ++s) {   // 25-wide, unit stride, hkp broadcast
                o1[s] += a1[s] * hkp;
                o2[s] += a2[s] * hkp;
                o3[s] += a3[s] * hkp;
            }
        }
    }
}

// ---- d0trans: DIR=0 via transpose so the contracted axis i becomes slow -----
// ut[i*NG2 + s'] = u[k*NG2 + j*NG + i], s' = k*NG + j  (i moved to the slow axis,
// the (k,j) spectators made contiguous). Then it is exactly the batch2 pattern:
//   dt(i',s') = sum_p ut(p,s') * h(i',p)
// and finally scatter back to node layout.
static inline void transpose_i_slow(const Real* __restrict u, Real* __restrict ut) {
    for (int k = 0; k < NG; ++k)
    for (int j = 0; j < NG; ++j)
    for (int i = 0; i < NG; ++i)
        ut[i * NG2 + (k * NG + j)] = u[k * NG2 + j * NG + i];
}
static inline void transpose_i_back(const Real* __restrict dt, Real* __restrict d) {
    for (int i = 0; i < NG; ++i)
    for (int k = 0; k < NG; ++k)
    for (int j = 0; j < NG; ++j)
        d[k * NG2 + j * NG + i] = dt[i * NG2 + (k * NG + j)];
}
__attribute__((noinline))
void d0trans(const Real* __restrict u1, const Real* __restrict u2, const Real* __restrict u3,
             const Real* __restrict h,
             Real* __restrict d1, Real* __restrict d2, Real* __restrict d3)
{
    Real t1[NE], t2[NE], t3[NE], r1[NE], r2[NE], r3[NE];
    transpose_i_slow(u1, t1); transpose_i_slow(u2, t2); transpose_i_slow(u3, t3);
    for (int ip = 0; ip < NG; ++ip) {           // output along i, batched over s'
        Real* __restrict o1 = r1 + ip * NG2;
        Real* __restrict o2 = r2 + ip * NG2;
        Real* __restrict o3 = r3 + ip * NG2;
        for (int s = 0; s < NG2; ++s) { o1[s] = 0; o2[s] = 0; o3[s] = 0; }
        for (int p = 0; p < NG; ++p) {
            const Real hip = h[ip * NG + p];
            const Real* __restrict a1 = t1 + p * NG2;
            const Real* __restrict a2 = t2 + p * NG2;
            const Real* __restrict a3 = t3 + p * NG2;
            for (int s = 0; s < NG2; ++s) {
                o1[s] += a1[s] * hip;
                o2[s] += a2[s] * hip;
                o3[s] += a3[s] * hip;
            }
        }
    }
    transpose_i_back(r1, d1); transpose_i_back(r2, d2); transpose_i_back(r3, d3);
}

// ---------------------------------------------------------------------------

static double maxdiff(const Real* a, const Real* b) {
    double m = 0;
    for (int i = 0; i < NE; ++i) m = std::fmax(m, std::fabs((double)a[i] - b[i]));
    return m;
}

int main()
{
    const int NBLK = 8;                              // elements kept hot in L1
    const long long WORK = 2000000000LL;
    const int REP = (int)(WORK / ((long long)NBLK * NE));

    std::vector<Real> U(NBLK * 3 * NE), D(NBLK * 3 * NE);
    std::vector<Real> h(NG * NG);
    for (size_t i = 0; i < U.size(); ++i) U[i] = Real((i * 7 + 3) % 19) * 0.13f;
    for (int i = 0; i < NG * NG; ++i)     h[i] = Real((i * 5 + 1) % 11) * 0.09f;

    auto blk = [&](std::vector<Real>& V, int e, int f) { return &V[(e*3 + f)*NE]; };

    // ---- correctness: every variant must match cur<DIR> exactly ----
    {
        Real ref1[NE], ref2[NE], ref3[NE], g1[NE], g2[NE], g3[NE];
        const Real *u1 = blk(U,0,0), *u2 = blk(U,0,1), *u3 = blk(U,0,2);
        cur<2>(u1,u2,u3,h.data(), ref1,ref2,ref3);
        batch2(u1,u2,u3,h.data(), g1,g2,g3);
        std::printf("correctness  batch2  vs cur<2> : maxdiff = %.2e\n",
                    std::fmax(maxdiff(ref1,g1), std::fmax(maxdiff(ref2,g2), maxdiff(ref3,g3))));
        cur<0>(u1,u2,u3,h.data(), ref1,ref2,ref3);
        d0trans(u1,u2,u3,h.data(), g1,g2,g3);
        std::printf("correctness  d0trans vs cur<0> : maxdiff = %.2e\n",
                    std::fmax(maxdiff(ref1,g1), std::fmax(maxdiff(ref2,g2), maxdiff(ref3,g3))));
    }

    auto run = [&](const char* name, void(*fn)(const Real*,const Real*,const Real*,const Real*,Real*,Real*,Real*)) {
        for (int e = 0; e < NBLK; ++e) fn(blk(U,e,0),blk(U,e,1),blk(U,e,2),h.data(),blk(D,e,0),blk(D,e,1),blk(D,e,2));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < REP; ++r)
            for (int e = 0; e < NBLK; ++e)
                fn(blk(U,e,0),blk(U,e,1),blk(U,e,2),h.data(),blk(D,e,0),blk(D,e,1),blk(D,e,2));
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        std::printf("  %-30s %8.1f ms\n", name, ms);
        return ms;
    };

    std::printf("\nNGLL=%d, %d elements hot, REP=%d\n", NG, NBLK, REP);
    run("(warmup)", cur<2>);
    const double c0 = run("cur<0>  (contract fast axis)",  cur<0>);
    const double c1 = run("cur<1>  (contract mid axis)",   cur<1>);
    const double c2 = run("cur<2>  (contract slow axis)",  cur<2>);
    const double b2 = run("batch2  (DIR=2 spectator)",     batch2);
    const double dt = run("d0trans (DIR=0 transpose)",     d0trans);

    std::printf("  ---- ratios (smaller is faster) ----\n");
    std::printf("  batch2  vs cur<2> : %.2fx\n", b2 / c2);
    std::printf("  d0trans vs cur<0> : %.2fx\n", dt / c0);
    std::printf("  (cur<0> vs cur<2> : %.2fx  — how much the fast-axis contraction already costs)\n", c0 / c2);
    (void)c1;
    return 0;
}
