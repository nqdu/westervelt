// GASI adjoint kernels (Elasto_Gravity.pdf Eqs. 155, 172-174, stage 4 of
// .claude/plans/gasi-adjoint.md) on the device: every device kernel against the host
// routine of kernels/gravity.cpp, and the dot-product identity <y, F x> = <F^T y, x>
// of each adjoint block against its forward kernel, evaluated on the device
// (.claude/plans/gasi-gpu-adjoint.md, section 3).
//
// The setting is a two-element patch rather than the single element of
// gravity_poisson.cpp, so that the parts a single element cannot see are exercised:
//   - the two elements share a face, so the nodal scatters of two blocks meet on the
//     same nodes (the atomic paths of the device kernels);
//   - the local elements sit at mesh offset 1 behind a dummy element, and the solver
//     (local) numbering is a permutation of the mesh numbering, so an ispec/ielem or a
//     conn/mesh_conn mix-up gives a wrong answer instead of a lucky one;
//   - three interface faces, two of them on one element (shared edge points), and
//     three receivers, two of them in one element;
//   - per-point jacobians and a non-zero rotation.
//
// The host suite (GasiAdjointPatch) runs the dot products on the host, the device
// suite (GasiAdjointPatchDevice) runs them on the device and compares every kernel
// with the host. Own main + MPI, like unit_tests/thermoelastic.cpp.

#include "gtest/gtest.h"

#include "constants.hpp"
#include "kernels/gravity.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "MemoryPool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace WaveSem3D;
using namespace constants;

namespace {

constexpr int NF   = 2;             // local (fluid or solid) elements
constexpr int OFF  = 1;             // their offset in the mesh order
constexpr int NM   = NF + OFF;      // mesh elements, element 0 a dummy
constexpr int NDOF = NGLLEM + (NGLL - 1) * NGLL * NGLL;
constexpr int NFACE = 3;
constexpr int NREC  = 3;

std::vector<Real> rnd(size_t n, unsigned seed, Real lo = -1, Real hi = 1)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<Real> d(lo, hi);
    std::vector<Real> v(n);
    for(auto &x : v) x = d(rng);
    return v;
}

inline int qidx(int i, int j, int k) { return i + NGLL * (j + NGLL * k); }
// solver numbering: a permutation of the mesh numbering
inline int perm(int n) { return NDOF - 1 - n; }

/**
 * @brief the patch: geometry, numbering, faces and receivers (host arrays)
 */
struct Patch {
    std::vector<int> mesh_conn, loc_conn, ig2local, faces, gll_nodes, relem;
    std::vector<Real> jacodet, jacomat, norm, jacow, terms;

    Patch() : mesh_conn(NM*NGLLEM), loc_conn(NF*NGLLEM), ig2local(NDOF),
              faces{OFF, OFF + 1, OFF}, gll_nodes(NFACE*NGLLSF), relem{0, 1, 0},
              jacodet(NM*NGLLEM), jacomat(NM*NDIM*NDIM*NGLLEM)
    {
        // element 1 (local 0) owns nodes 0..NGLLEM-1; element 2 (local 1) shares
        // its i = 0 face with element 1's i = NGLL-1 face
        for(int k = 0; k < NGLL; ++k)
        for(int j = 0; j < NGLL; ++j)
        for(int i = 0; i < NGLL; ++i) {
            const int q = qidx(i, j, k);
            mesh_conn[(OFF+0)*NGLLEM + q] = q;
            mesh_conn[(OFF+1)*NGLLEM + q] = (i == 0) ? qidx(NGLL-1, j, k)
                : NGLLEM + (i - 1) + (NGLL - 1) * (j + NGLL * k);
            mesh_conn[q] = q;   // the dummy: never read by a kernel at offset 1
        }
        for(int e = 0; e < NF; ++e)
            for(int q = 0; q < NGLLEM; ++q)
                loc_conn[e*NGLLEM + q] = perm(mesh_conn[(OFF+e)*NGLLEM + q]);
        for(int n = 0; n < NDOF; ++n) ig2local[n] = perm(n);

        // a different full matrix dxi/dx per element and point, J > 0 random
        const auto jd = rnd(NM*NGLLEM, 901, 0.5, 1.5);
        const auto jv = rnd(NM*NGLLEM, 902, -0.05, 0.05);
        for(int e = 0; e < NM; ++e) {
            const Real s = Real(1) + Real(0.15) * e;
            const Real Ai[NDIM][NDIM] = {{1.1f*s, 0.3f, -0.2f}, {0.15f, 0.9f*s, 0.25f},
                                         {-0.1f, 0.2f*s, 1.3f}};
            for(int q = 0; q < NGLLEM; ++q) {
                jacodet[e*NGLLEM + q] = jd[e*NGLLEM + q];
                for(int a = 0; a < NDIM; ++a)
                    for(int i = 0; i < NDIM; ++i)
                        jacomat[((e*NDIM + a)*NDIM + i)*NGLLEM + q] =
                            Ai[a][i] * (Real(1) + jv[e*NGLLEM + q] * (a + 1));
            }
        }

        // faces: element 1 at k = 0, element 2 at k = 0 (shares an edge with the
        // first), element 1 at j = 0 (shares an edge with the first)
        for(int b = 0; b < NGLL; ++b)
            for(int a = 0; a < NGLL; ++a) {
                gll_nodes[0*NGLLSF + a + NGLL*b] = qidx(a, b, 0);
                gll_nodes[1*NGLLSF + a + NGLL*b] = qidx(a, b, 0);
                gll_nodes[2*NGLLSF + a + NGLL*b] = qidx(a, 0, b);
            }
        norm = rnd(NFACE*NGLLSF*NDIM, 903);
        jacow = rnd(NFACE*NGLLSF, 904, 0.1, 1.0);
        terms = rnd(NREC*NGLLEM, 905);
    }
};

const Real kOmega[3] = {0.3f, -0.7f, 1.1f};
const Real kDt = 0.37f;

/**
 * @brief one backend's copies of the patch and of any field, through a MemoryPool:
 *        device memory with element rows padded to NGLL3PAD under GPU_MODE, plain
 *        host memory otherwise. Construct after GPU_MODE is set.
 */
struct Run {
    bool gpu;
    int N;
    MemoryPool pool;
    int cnt = 0;

    View<int,2> mc, lc;
    View<int,1> ig2l, faces, relem;
    View<int,2> gll;
    View<Real,2> jd, jw, terms;
    View<Real,4> jm;
    View<Real,3> norm;

    std::string nm() { return "gasi_dev/" + std::to_string(cnt++); }

    // element arrays: host (lead..., NGLLEM) -> (lead..., N)
    template<typename T, typename... E>
    View<T, sizeof...(E) + 1> elem(const std::vector<T> &h, E... lead)
    {
        auto d = pool.addDevice<T>(nm(), lead..., N);
        View<const T, sizeof...(E) + 1> hv(h.data(), lead..., NGLLEM);
        detail::deep_copy2D(d, hv);
        return d;
    }
    // flat arrays, same shape on both sides
    template<typename T, typename... E>
    View<T, sizeof...(E)> flat(const std::vector<T> &h, E... ext)
    {
        auto d = pool.addDevice<T>(nm(), ext...);
        detail::deep_copy(d, View<const T, sizeof...(E)>(h.data(), ext...));
        return d;
    }
    // back to a packed host vector
    template<typename T, size_t R>
    std::vector<T> get_elem(View<T,R> d) const
    {
        gpu::sync_compute_stream();
        std::array<size_t,R> ext;
        size_t n = 1;
        for(size_t r = 0; r < R; ++r) { ext[r] = d.extent(r); }
        ext[R-1] = NGLLEM;
        for(size_t r = 0; r < R; ++r) n *= ext[r];
        std::vector<T> h(n);
        detail::deep_copy2D(View<T,R>(h.data(), ext), d);
        return h;
    }
    template<typename T, size_t R>
    std::vector<T> get_flat(View<T,R> d) const
    {
        gpu::sync_compute_stream();
        std::vector<T> h(d.size());
        detail::deep_copy(View<T,1>(h.data(), h.size()), View<T,1>(d.data_handle(), d.size()));
        return h;
    }

    explicit Run(const Patch &p) : gpu(gpu::GPU_MODE), N(gpu::GPU_MODE ? gpu::NGLL3PAD : NGLLEM)
    {
        mc = elem(p.mesh_conn, NM);
        lc = elem(p.loc_conn, NF);
        ig2l = flat(p.ig2local, NDOF);
        faces = flat(p.faces, NFACE);
        relem = flat(p.relem, NREC);
        gll = flat(p.gll_nodes, NFACE, NGLLSF);
        jd = elem(p.jacodet, NM);
        jm = elem(p.jacomat, NM, NDIM, NDIM);
        norm = flat(p.norm, NFACE, NGLLSF, NDIM);
        jw = flat(p.jacow, NFACE, NGLLSF);
        terms = elem(p.terms, NREC);
    }
};

// the fields every kernel reads, random and fixed (seeded); host vectors
struct Fields {
    std::vector<Real> g, rho, kappa, kg, A, grad_p0, grad_psi, grad_phi, H;
    std::vector<Real> s, lam, veloc, accel, chi, eta, ddchi, q, mu, mu_dot, mu_ddot, u, r;
    Fields()
        : g(rnd(NDOF*NDIM, 1)), rho(rnd(NM*NGLLEM, 2, 0.5, 2.0)), kappa(rnd(NF*NGLLEM, 3, 1.0, 3.0)),
          kg(rnd(NF*NDIM*NGLLEM, 4)), A(rnd(NF*NDIM*NGLLEM, 5)), grad_p0(rnd(NM*NDIM*NGLLEM, 6)),
          grad_psi(rnd(NM*NDIM*NGLLEM, 7)), grad_phi(rnd(NM*NDIM*NGLLEM, 8)),
          H(rnd(NM*NDIM*NDIM*NGLLEM, 9)), s(rnd(NDOF*NDIM, 10)), lam(rnd(NDOF*NDIM, 11)),
          veloc(rnd(NDOF*NDIM, 12)), accel(rnd(NDOF*NDIM, 13)), chi(rnd(NDOF, 14)),
          eta(rnd(NDOF, 15)), ddchi(rnd(NDOF, 16)), q(rnd(NF*NDIM*NGLLEM, 17)),
          mu(rnd(NF*NDIM*NGLLEM, 18)), mu_dot(rnd(NF*NDIM*NGLLEM, 19)),
          mu_ddot(rnd(NF*NDIM*NGLLEM, 20)), u(rnd(NF*NDIM*NGLLEM, 21)), r{1.7f, -0.6f, 0.9f} {}
};

// the views of one backend
struct FieldViews {
    View<Real,2> g, rho, kappa, s, lam, veloc, accel;
    View<Real,3> kg, A, grad_p0, grad_psi, grad_phi, q, mu, mu_dot, mu_ddot, u;
    View<Real,4> H;
    View<Real,1> chi, eta, ddchi, r;
    FieldViews(Run &R, const Fields &f)
    {
        g = R.flat(f.g, NDOF, NDIM);
        rho = R.elem(f.rho, NM);
        kappa = R.elem(f.kappa, NF);
        s = R.flat(f.s, NDOF, NDIM);
        lam = R.flat(f.lam, NDOF, NDIM);
        veloc = R.flat(f.veloc, NDOF, NDIM);
        accel = R.flat(f.accel, NDOF, NDIM);
        kg = R.elem(f.kg, NF, NDIM);
        A = R.elem(f.A, NF, NDIM);
        grad_p0 = R.elem(f.grad_p0, NM, NDIM);
        grad_psi = R.elem(f.grad_psi, NM, NDIM);
        grad_phi = R.elem(f.grad_phi, NM, NDIM);
        q = R.elem(f.q, NF, NDIM);
        mu = R.elem(f.mu, NF, NDIM);
        mu_dot = R.elem(f.mu_dot, NF, NDIM);
        mu_ddot = R.elem(f.mu_ddot, NF, NDIM);
        u = R.elem(f.u, NF, NDIM);
        H = R.elem(f.H, NM, NDIM, NDIM);
        chi = R.flat(f.chi, NDOF);
        eta = R.flat(f.eta, NDOF);
        ddchi = R.flat(f.ddchi, NDOF);
        r = R.flat(f.r, NREC);
    }
};

// ---------------------------------------------------------------------------
//  Every kernel once, on one backend, its outputs as host vectors. Outputs start
//  from random values, so "+=" against "=" is checked too.
// ---------------------------------------------------------------------------
struct Outputs {
    std::vector<std::pair<std::string, std::vector<Real>>> v;
    void add(const std::string &n, std::vector<Real> x) { v.emplace_back(n, std::move(x)); }
};

// device-only caller: unused in a host build
[[maybe_unused]] Outputs run_all(const Patch &p, const Fields &f)
{
    Run R(p);
    FieldViews F(R, f);
    const bool gpu = R.gpu;
    Outputs out;
    const Real w = 0.83f;

    // adjoint step kernels
    {
        auto force = R.flat(rnd(NDOF*NDIM, 100), NDOF, NDIM);
        kernels::add_prestress_force_el_adjoint(F.lam, F.grad_p0, R.lc, R.jd, R.jm, force,
            0, NF, OFF, gpu);
        out.add("add_prestress_force_el_adjoint", R.get_flat(force));
    }
    {
        auto force = R.flat(rnd(NDOF*NDIM, 99), NDOF, NDIM);
        kernels::add_prestress_force_el(F.s, F.grad_p0, R.lc, R.jd, R.jm, force,
            0, NF, OFF, gpu);
        out.add("add_prestress_force_el", R.get_flat(force));
    }
    {
        auto force = R.flat(rnd(NDOF*NDIM, 101), NDOF, NDIM);
        kernels::add_interface_gravity_force_ac2el_adjoint(R.faces, R.gll, R.norm, R.jw, R.mc,
            R.ig2l, F.lam, F.rho, F.g, force, NFACE, gpu);
        out.add("add_interface_gravity_force_ac2el_adjoint", R.get_flat(force));
    }
    {
        auto a = R.elem(rnd(NF*NDIM*NGLLEM, 102), NF, NDIM);
        kernels::gasi_aux_adjoint_acceleration(F.eta, F.mu_dot, F.mu, F.kg, F.A, F.rho, F.g,
            F.grad_psi, R.lc, R.mc, R.jm, kOmega, kDt, a, OFF, NF, gpu);
        out.add("gasi_aux_adjoint_acceleration", R.get_elem(a));
    }
    {
        auto force = R.flat(rnd(NDOF, 103), NDOF);
        kernels::add_fluid_scalar_gravity_force_adjoint(F.eta, F.mu, F.mu_dot, F.mu_ddot,
            F.rho, F.kg, F.A, F.g, F.grad_psi, kOmega, R.lc, R.mc, R.jd, R.jm, force,
            0, NF, OFF, gpu);
        out.add("add_fluid_scalar_gravity_force_adjoint", R.get_flat(force));
    }
    {
        // as the solver calls it: once into mu_ddot, once into the scalar force
        auto force = R.flat(rnd(NDOF, 104), NDOF);
        auto a = R.elem(rnd(NF*NDIM*NGLLEM, 105), NF, NDIM);
        kernels::gasi_adjoint_pressure_load(F.r, R.relem, R.terms, F.g, R.lc, R.mc, R.jd, R.jm,
            kOmega, kDt, View<Real,1>(), a, OFF, gpu);
        kernels::gasi_adjoint_pressure_load(F.r, R.relem, R.terms, F.g, R.lc, R.mc, R.jd, R.jm,
            kOmega, kDt, force, View<Real,3>(), OFF, gpu);
        out.add("gasi_adjoint_pressure_load (mu_ddot)", R.get_elem(a));
        out.add("gasi_adjoint_pressure_load (force)", R.get_flat(force));
    }
    // kernel accumulators
    {
        auto kl = R.elem(rnd(NF*NGLLEM, 106), NF);
        kernels::gasi_kappa_kernel_ac(w, F.ddchi, F.q, F.eta, F.mu, F.rho, F.kappa, F.g,
            R.lc, R.mc, kl, OFF, NF, gpu);
        out.add("gasi_kappa_kernel_ac", R.get_elem(kl));
    }
    {
        auto kl = R.elem(rnd(NF*NGLLEM, 107), NF);
        kernels::gasi_rho_kernel_el(w, F.s, F.lam, F.veloc, F.accel, F.grad_phi, F.grad_psi,
            F.rho, F.H, R.lc, kOmega, kl, OFF, NF, gpu);
        out.add("gasi_rho_kernel_el", R.get_elem(kl));
    }
    {
        auto kl = R.elem(rnd(NF*NGLLEM, 108), NF);
        kernels::gasi_rho_kernel_ac(w, F.ddchi, F.q, F.eta, F.mu, F.grad_phi, F.rho, F.kappa,
            F.g, R.lc, R.mc, R.jd, R.jm, kl, OFF, NF, gpu);
        out.add("gasi_rho_kernel_ac", R.get_elem(kl));
    }
    {
        auto kl = R.elem(rnd(NF*NGLLEM, 109), NF);
        kernels::gasi_rho_kernel_interface(w, R.faces, R.gll, R.norm, R.jw, R.mc, R.ig2l,
            F.s, F.lam, F.rho, F.g, R.jd, kl, OFF, NFACE, gpu);
        out.add("gasi_rho_kernel_interface", R.get_elem(kl));
    }
    // the reference gravity gradient
    {
        auto HH = R.elem(rnd(NM*NDIM*NDIM*NGLLEM, 110), NM, NDIM, NDIM);
        auto inf = R.flat(std::vector<uint8_t>(NM, 0), NM);
        kernels::compute_gravity_gradient(F.g, R.mc, R.jm, inf, HH, OFF, NF, gpu);
        out.add("compute_gravity_gradient", R.get_elem(HH));
    }
    // stage 4 sensitivities
    {
        auto lH = R.elem(rnd(NF*NDIM*NDIM*NGLLEM, 111), NF, NDIM, NDIM);
        auto lP = R.elem(rnd(NF*NDIM*NGLLEM, 112), NF, NDIM);
        kernels::gasi_reference_sensitivity_el(w, F.s, F.lam, F.rho, R.lc, R.jd, R.jm,
            lH, lP, OFF, NF, gpu);
        out.add("gasi_reference_sensitivity_el (lam_H)", R.get_elem(lH));
        out.add("gasi_reference_sensitivity_el (lam_P)", R.get_elem(lP));
    }
    {
        auto lg = R.flat(rnd(NDOF*NDIM, 113), NDOF, NDIM);
        kernels::gasi_reference_sensitivity_ac(w, F.ddchi, F.q, F.eta, F.mu, F.rho, F.kappa,
            F.A, F.g, R.lc, R.mc, R.jd, lg, OFF, NF, gpu);
        out.add("gasi_reference_sensitivity_ac", R.get_flat(lg));
    }
    {
        auto lg = R.flat(rnd(NDOF*NDIM, 114), NDOF, NDIM);
        kernels::gasi_reference_sensitivity_interface(w, R.faces, R.gll, R.norm, R.jw, R.mc,
            R.ig2l, F.s, F.lam, F.rho, lg, NFACE, gpu);
        out.add("gasi_reference_sensitivity_interface", R.get_flat(lg));
    }
    {
        auto lg = R.flat(rnd(NDOF*NDIM, 115), NDOF, NDIM);
        kernels::gasi_reference_sensitivity_receivers(w, F.r, R.relem, R.terms, F.q, R.mc,
            lg, OFF, gpu);
        out.add("gasi_reference_sensitivity_receivers", R.get_flat(lg));
    }
    return out;
}

// ---------------------------------------------------------------------------
//  Dot products <y, F x> = <F^T y, x> on one backend. Each returns (lhs, rhs,
//  scale), the scale being sum |terms| for the tolerance.
// ---------------------------------------------------------------------------
struct Dot { double l = 0, r = 0, s = 0; };

double dotv(const std::vector<Real> &a, const std::vector<Real> &b, double *scale,
            const std::vector<Real> *w = nullptr)
{
    double d = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        const double t = double(a[i]) * b[i] * (w ? (*w)[i] : 1.0);
        d += t;
        if(scale) *scale += std::abs(t);
    }
    return d;
}

// J w of the local elements, per (fs, c, q): the fluid vector mass
std::vector<Real> vec_mass(const Patch &p)
{
    std::vector<Real> m(NF*NDIM*NGLLEM);
    for(int fs = 0; fs < NF; ++fs)
        for(int c = 0; c < NDIM; ++c)
            for(int q = 0; q < NGLLEM; ++q)
                m[(fs*NDIM + c)*NGLLEM + q] = p.jacodet[(OFF+fs)*NGLLEM + q] * libgll::wgll_elem[q];
    return m;
}

// q = grad(chi) + u per local element, on the host (the forward input)
std::vector<Real> host_q(const Patch &p, const std::vector<Real> &chi, const std::vector<Real> &u)
{
    std::vector<Real> gq(NF*NDIM*NGLLEM, 0.0);
    std::vector<uint8_t> fin(NF, 0);
    kernels::compute_scalar_gradient(View<const Real,1>(chi.data(), NDOF),
        View<const int,2>(p.loc_conn.data(), NF, NGLLEM),
        View<const Real,4>(p.jacomat.data() + OFF*NDIM*NDIM*NGLLEM, NF, NDIM, NDIM, NGLLEM),
        View<const uint8_t,1>(fin.data(), NF), View<Real,3>(gq.data(), NF, NDIM, NGLLEM),
        0, NF, false);
    for(size_t i = 0; i < gq.size(); ++i) gq[i] += u[i];
    return gq;
}

std::vector<Dot> run_dots(const Patch &p)
{
    Run R(p);
    const bool gpu = R.gpu;
    std::vector<Dot> res;
    const auto m = vec_mass(p);
    const std::vector<Real> z1(NDOF, 0.0), z3(NF*NDIM*NGLLEM, 0.0), zm(NM*NDIM*NGLLEM, 0.0);
    const Real no_rot[3] = {0, 0, 0};

    // Gamma_p,S against b_S
    {
        const auto gp0 = rnd(NM*NDIM*NGLLEM, 201), x = rnd(NDOF*NDIM, 203), y = rnd(NDOF*NDIM, 204);
        auto apply = [&](const std::vector<Real> &in, bool adjoint) {
            auto force = R.flat(std::vector<Real>(NDOF*NDIM, 0.0), NDOF, NDIM);
            (adjoint ? kernels::add_prestress_force_el_adjoint : kernels::add_prestress_force_el)(
                R.flat(in, NDOF, NDIM), R.elem(gp0, NM, NDIM), R.lc, R.jd, R.jm, force,
                0, NF, OFF, gpu);
            return R.get_flat(force);
        };
        Dot d;
        d.l = dotv(y, apply(x, false), &d.s);
        d.r = dotv(apply(y, true), x, &d.s);
        res.push_back(d);
    }
    // rho_F (n.s) g against rho_F (g.lam) n
    {
        const auto rho = rnd(NM*NGLLEM, 205, 0.5, 2.0), g = rnd(NDOF*NDIM, 206),
                   x = rnd(NDOF*NDIM, 207), y = rnd(NDOF*NDIM, 208);
        auto apply = [&](const std::vector<Real> &in, bool adjoint) {
            auto force = R.flat(std::vector<Real>(NDOF*NDIM, 0.0), NDOF, NDIM);
            (adjoint ? kernels::add_interface_gravity_force_ac2el_adjoint
                     : kernels::add_interface_gravity_force_ac2el)(
                R.faces, R.gll, R.norm, R.jw, R.mc, R.ig2l, R.flat(in, NDOF, NDIM),
                R.elem(rho, NM), R.flat(g, NDOF, NDIM), force, NFACE, gpu);
            return R.get_flat(force);
        };
        Dot d;
        d.l = dotv(y, apply(x, false), &d.s);
        d.r = dotv(apply(y, true), x, &d.s);
        res.push_back(d);
    }

    // the fluid blocks: the coefficients are random, A need not come from rho
    const auto rho = rnd(NM*NGLLEM, 210, 0.5, 2.0), kg = rnd(NF*NDIM*NGLLEM, 211),
               A = rnd(NF*NDIM*NGLLEM, 212), g = rnd(NDOF*NDIM, 213);
    auto d_rho = R.elem(rho, NM);
    auto d_kg = R.elem(kg, NF, NDIM);
    auto d_A = R.elem(A, NF, NDIM);
    auto d_g = R.flat(g, NDOF, NDIM);
    // forward aux acceleration of Eq. (169): dt = 0 (no Coriolis inverse)
    auto fwd_aux = [&](const std::vector<Real> &dchi, const std::vector<Real> &ddchi,
                       const std::vector<Real> &q, const Real *om) {
        auto a = R.elem(std::vector<Real>(NF*NDIM*NGLLEM, 0.0), NF, NDIM);
        kernels::gasi_aux_acceleration(R.flat(dchi, NDOF), R.flat(ddchi, NDOF), 0.0,
            R.elem(z3, NF, NDIM), R.elem(q, NF, NDIM), d_kg, d_A, d_rho, d_g,
            R.elem(zm, NM, NDIM), R.lc, R.mc, R.jm, om, 0.0, a, OFF, NF, gpu);
        return R.get_elem(a);
    };
    auto adj_aux = [&](const std::vector<Real> &eta, const std::vector<Real> &mu_dot,
                       const std::vector<Real> &mu, const Real *om) {
        auto a = R.elem(std::vector<Real>(NF*NDIM*NGLLEM, -999.0), NF, NDIM);
        kernels::gasi_aux_adjoint_acceleration(R.flat(eta, NDOF), R.elem(mu_dot, NF, NDIM),
            R.elem(mu, NF, NDIM), d_kg, d_A, d_rho, d_g, R.elem(zm, NM, NDIM), R.lc, R.mc,
            R.jm, om, 0.0, a, OFF, NF, gpu);
        return R.get_elem(a);
    };
    auto adj_scalar = [&](const std::vector<Real> &eta, const std::vector<Real> &mu,
                          const std::vector<Real> &mu_dot, const std::vector<Real> &mu_ddot,
                          const Real *om) {
        auto force = R.flat(std::vector<Real>(NDOF, 0.0), NDOF);
        kernels::add_fluid_scalar_gravity_force_adjoint(R.flat(eta, NDOF), R.elem(mu, NF, NDIM),
            R.elem(mu_dot, NF, NDIM), R.elem(mu_ddot, NF, NDIM), d_rho, d_kg, d_A, d_g,
            R.elem(zm, NM, NDIM), om, R.lc, R.mc, R.jd, R.jm, force, 0, NF, OFF, gpu);
        return R.get_flat(force);
    };

    // K_chi_chi (gravity part) + K_chi_u against the eta parts
    {
        const auto chi = rnd(NDOF, 220), u = rnd(NF*NDIM*NGLLEM, 221), eta = rnd(NDOF, 222);
        auto force = R.flat(std::vector<Real>(NDOF, 0.0), NDOF);
        kernels::add_fluid_scalar_gravity_force(R.flat(chi, NDOF), R.elem(u, NF, NDIM), d_rho,
            d_kg, R.lc, R.jd, R.jm, force, 0, NF, OFF, gpu);
        Dot d;
        d.l = dotv(eta, R.get_flat(force), &d.s);
        d.r = dotv(adj_scalar(eta, z3, z3, z3, no_rot), chi, &d.s)
            + dotv(adj_aux(eta, z3, z3, no_rot), u, &d.s, &m);
        res.push_back(d);
    }
    // K_u_chi + K_u_u: -g (A.q) against the mu parts
    {
        const auto chi = rnd(NDOF, 223), u = rnd(NF*NDIM*NGLLEM, 224), mu = rnd(NF*NDIM*NGLLEM, 225);
        Dot d;
        d.l = dotv(mu, fwd_aux(z1, z1, host_q(p, chi, u), no_rot), &d.s, &m);
        d.r = dotv(adj_scalar(z1, mu, z3, z3, no_rot), chi, &d.s)
            + dotv(adj_aux(z1, z3, mu, no_rot), u, &d.s, &m);
        res.push_back(d);
    }
    // C_u_chi: -2 Omega x grad(chi_dot) against +2 (Omega x mu_dot).grad
    {
        const auto x = rnd(NDOF, 226), y = rnd(NF*NDIM*NGLLEM, 227);
        Dot d;
        d.l = dotv(y, fwd_aux(x, z1, z3, kOmega), &d.s, &m);
        d.r = dotv(adj_scalar(z1, z3, y, z3, kOmega), x, &d.s);
        res.push_back(d);
    }
    // D_u_chi: -b g chi_ddot against -(rho kg . mu_ddot) psi
    {
        const auto x = rnd(NDOF, 228), y = rnd(NF*NDIM*NGLLEM, 229);
        Dot d;
        d.l = dotv(y, fwd_aux(z1, x, z3, no_rot), &d.s, &m);
        d.r = dotv(adj_scalar(z1, z3, z3, y, no_rot), x, &d.s);
        res.push_back(d);
    }
    // the q.g part of the Lagrangian-pressure receivers against its two loads
    {
        const auto chi = rnd(NDOF, 230), u = rnd(NF*NDIM*NGLLEM, 231);
        const std::vector<Real> r = {1.7f, -0.6f, 0.9f};
        auto qg = R.elem(std::vector<Real>(NF*NGLLEM, 0.0), NF, 1);
        kernels::gasi_fluid_observables(R.elem(host_q(p, chi, u), NF, NDIM), R.elem(u, NF, NDIM),
            d_rho, d_g, R.mc, qg, View<Real,3>(), OFF, NF, gpu);
        const auto hqg = R.get_elem(qg);
        Dot d;
        for(int ir = 0; ir < NREC; ++ir) {
            for(int qq = 0; qq < NGLLEM; ++qq) {
                const double t = double(r[ir]) * p.terms[ir*NGLLEM + qq] * hqg[p.relem[ir]*NGLLEM + qq];
                d.l += t; d.s += std::abs(t);
            }
        }
        auto force = R.flat(std::vector<Real>(NDOF, 0.0), NDOF);
        auto a = R.elem(std::vector<Real>(NF*NDIM*NGLLEM, 0.0), NF, NDIM);
        kernels::gasi_adjoint_pressure_load(R.flat(r, NREC), R.relem, R.terms, d_g, R.lc, R.mc,
            R.jd, R.jm, no_rot, 0.0, force, a, OFF, gpu);
        d.r = dotv(R.get_flat(force), chi, &d.s) + dotv(R.get_elem(a), u, &d.s, &m);
        res.push_back(d);
    }
    return res;
}

const char *kDotNames[] = {"Gamma_p,S", "rho_F s_n g", "K_chichi + K_chiu", "K_uchi + K_uu",
                           "C_uchi", "D_uchi", "receiver q.g"};

void check_dots(const std::vector<Dot> &dots, const std::string &backend)
{
    ASSERT_EQ(dots.size(), sizeof(kDotNames) / sizeof(kDotNames[0]));
    for(size_t i = 0; i < dots.size(); ++i) {
        const Dot &d = dots[i];
        const double tol = 2e-5 * d.s + 1e-12;
        EXPECT_NEAR(d.l, d.r, tol) << backend << " " << kDotNames[i] << ": <y,Fx> = " << d.l
                                   << ", <F^T y,x> = " << d.r;
        EXPECT_GT(std::abs(d.l), 1e-3 * d.s) << backend << " " << kDotNames[i] << ": degenerate";
        std::printf("[%s] %-20s <y,Fx> = %+.8e  <F^T y,x> = %+.8e  rel %.2e\n", backend.c_str(),
                    kDotNames[i], d.l, d.r, std::abs(d.l - d.r) / (d.s > 0 ? d.s : 1.0));
    }
}

} // namespace

// the identities on the host, on the patch (gravity_poisson.cpp has them on one element)
TEST(GasiAdjointPatch, DotProducts)
{
    libgll::initialize();
    const bool saved = gpu::GPU_MODE;
    gpu::GPU_MODE = false;
    Patch p;
    check_dots(run_dots(p), "host");
    gpu::GPU_MODE = saved;
}

#ifdef WSEM_USE_GPU
namespace {

struct GpuModeGuard {
    bool saved;
    GpuModeGuard() : saved(gpu::GPU_MODE) {}
    ~GpuModeGuard() { gpu::GPU_MODE = saved; }
};

// gpu::initialize() is not idempotent (unit_tests/thermoelastic.cpp): set up once,
// afterwards only flip the flag
void ensure_gpu_initialized()
{
    static bool done = false;
    if(!done) {
        gpu::initialize(true);
        libgll::to_device();
        done = true;
    }
    else {
        gpu::GPU_MODE = true;
    }
}

} // namespace

// every device kernel against the host routine, on the same inputs
TEST(GasiAdjointPatchDevice, KernelsMatchHost)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "GASI is not on the Metal backend";
    ASSERT_TRUE(gpu::device_count() > 0) << "no GPU device available";
    libgll::initialize();
    GpuModeGuard guard;

    Patch p;
    Fields f;
    gpu::GPU_MODE = false;
    const Outputs host = run_all(p, f);
    ensure_gpu_initialized();
    const Outputs dev = run_all(p, f);

    ASSERT_EQ(host.v.size(), dev.v.size());
    for(size_t k = 0; k < host.v.size(); ++k) {
        const auto &name = host.v[k].first;
        const auto &h = host.v[k].second;
        const auto &d = dev.v[k].second;
        ASSERT_EQ(h.size(), d.size()) << name;
        double peak = 0, diff = 0;
        for(size_t i = 0; i < h.size(); ++i) {
            peak = std::max(peak, std::abs(double(h[i])));
            diff = std::max(diff, std::abs(double(h[i]) - d[i]));
        }
        EXPECT_GT(peak, 1e-3) << name << " produced nothing";
        EXPECT_LE(diff, 1e-5 * peak) << name << ": max |device - host| = " << diff
                                     << ", peak " << peak;
        std::printf("[device vs host] %-45s max|d-h|/peak = %.2e\n", name.c_str(),
                    peak > 0 ? diff / peak : 0.0);
    }
}

// the dot-product identities with both sides on the device
TEST(GasiAdjointPatchDevice, DotProducts)
{
    if(gpu::backend() == gpu::Backend::Metal) GTEST_SKIP() << "GASI is not on the Metal backend";
    ASSERT_TRUE(gpu::device_count() > 0) << "no GPU device available";
    libgll::initialize();
    GpuModeGuard guard;
    ensure_gpu_initialized();
    Patch p;
    check_dots(run_dots(p), "device");
}
#endif // WSEM_USE_GPU

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int rc = RUN_ALL_TESTS();
    mpi::finalize();
    return rc;
}
