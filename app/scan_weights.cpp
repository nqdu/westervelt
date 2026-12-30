// xscan_weights: rough partition weights for this machine.
//
// Runs the kernels of one element of each type many times and compares the times: fluid
// and solid elements, regular and in a PML with 1, 2 or 3 damped directions, with and
// without attenuation and anisotropy, a gravity (Poisson) element, a heat element and a
// fluid-solid face. The ratios are printed as `partition` sections for mesh.yaml, one per
// kind of material, see docs/partition_weights.md.
//
// Nothing else of a time step is timed: no field update, no MPI, no iterative solver.
// With --gpu_mode one launch runs many copies of the element, because a launch with a
// single element would only measure the cost of launching.

#include "MemoryPool.hpp"
#include "constants.hpp"
#include "tensor.hpp"
#include "kernels/acoustic.hpp"
#include "kernels/constituitive.hpp"
#include "kernels/coupling_impl.hpp"
#include "kernels/elastic.hpp"
#include "kernels/gravity.hpp"
#include "kernels/heat_eq.hpp"
#include "share/gpu/gpu.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/libgrl.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace WaveSem3D;
using constants::NDIM;
using constants::NGLL;
using constants::NGLLEM;
using constants::NGLLSF;

namespace {

// entries per GLL point of Rsum, Rtrans and of the memory variable N (per component)
#ifdef WSEM_USE_CURVSYS
constexpr int NRSUM = NDIM * NDIM, NRTRANS = NDIM * NDIM * NDIM, NMEM = NDIM * NDIM;
#else
constexpr int NRSUM = NDIM, NRTRANS = NDIM, NMEM = NDIM;
#endif

/**
 * @brief `n` equal elements that share no node, with the arrays every kernel needs.
 *        The values are random numbers of order one: they do not affect the time.
 */
class Elements {
public:
    explicit Elements(int n_)
        : n(n_), P(gpu::GPU_MODE ? (int) gpu::NGLL3PAD : NGLLEM), ndof(n_ * NGLLEM)
    {
        jacomat = random("jacomat", -0.1, 0.1, n, NDIM, NDIM, P);
        jacodet = random("jacodet", 0.9, 1.1, n, P);

        std::vector<int> ids((size_t) n * P);
        for(int e = 0; e < n; e ++) {
            for(int q = 0; q < P; q ++) ids[(size_t) e * P + q] = e * NGLLEM + std::min(q, NGLLEM - 1);
        }
        conn = upload("conn", ids, n, P);
        no_jump = upload("no_jump", std::vector<int>(n, -1), n);
    }

    // a new array of random numbers in [lo, hi]
    template<typename... E>
    View<Real, sizeof...(E)> random(const std::string &name, double lo, double hi, E... ext)
    {
        std::uniform_real_distribution<double> value(lo, hi);
        std::vector<Real> a(((size_t) ext * ...));
        for(auto &x : a) x = (Real) value(rng_);
        return upload(name, a, ext...);
    }

    template<typename T, typename... E>
    View<T, sizeof...(E)> upload(const std::string &name, const std::vector<T> &a, E... ext)
    {
        auto view = pool_.addDevice<T>(name, ext...);
        detail::deep_copy(View<T,1>(view.data_handle(), a.size()),
                          View<const T,1>(a.data(), a.size()));
        return view;
    }

    const int n, P, ndof;
    View<Real,4> jacomat;       // shape(n,NDIM,NDIM,P)
    View<Real,2> jacodet;       // shape(n,P)
    View<int,2> conn;           // shape(n,P)
    View<int,1> no_jump;        // shape(n), no element touches an injection surface

private:
    MemoryPool pool_;
    std::mt19937 rng_{1234};
};

/// PML arrays in which the first `ndir` directions are damped
struct PmlArrays {
    PmlArrays(Elements &el, int ndir)
    {
        const int n = el.n, P = el.P;
        coef = el.random("coef", 0.1, 0.3, n, 3, NDIM, P);
        Rsum = el.random("Rsum", 0.9, 1.1, n, NRSUM, P);
        std::vector<Real> r((size_t) n * NRTRANS * P, 0);
        const size_t block = (size_t) (NRTRANS / NDIM) * P;     // the entries of one direction
        for(int e = 0; e < n; e ++) {
            std::fill_n(r.begin() + e * NDIM * block, ndir * block, Real(0.1));
        }
        Rtrans = el.upload("Rtrans", r, n, NRTRANS, P);
        mask = el.upload("mask", std::vector<uint8_t>(n, uint8_t((1 << ndir) - 1)), n);
    }
    View<Real,4> coef;
    View<Real,3> Rsum, Rtrans;
    View<uint8_t,1> mask;
};

/// arrays of `nsls` relaxation mechanisms, for the fluid and the solid
struct Attenuation {
    Attenuation(Elements &el, int nsls)
    {
        std::vector<Real> c;
        for(int p = 0; p < nsls; p ++) c.insert(c.end(), {Real(0.9), Real(0.05), Real(0.05)});
        mem_coef = el.upload("mem_coef", c, nsls, 3);
        Dfac_k = el.random("Dfac_k", 0.01, 0.02, el.n, nsls, el.P);
        Dfac_m = el.random("Dfac_m", 0.01, 0.02, el.n, nsls, el.P);
        scale_k = el.random("scale_k", 1.0, 1.1, el.n, el.P);
        scale_m = el.random("scale_m", 1.0, 1.1, el.n, el.P);
    }
    View<Real,2> mem_coef, scale_k, scale_m;
    View<Real,3> Dfac_k, Dfac_m;
};

/// the attenuation work of a fluid element, the same for a regular and a PML element:
/// the memory force and the Newmark update of the memory variables
struct FluidAttenuation {
    FluidAttenuation(Elements &el_, int nsls)
        : el(el_), att(el_, nsls),
          kappa(el_.random("kappa", 0.9, 1.1, el_.n, el_.P)),
          memory(el_.random("att_ddchi", 0, 0, el_.n, nsls, el_.P)),
          ddchi_prev(el_.random("ddchi_prev", -1, 1, el_.ndof)),
          ddchi(el_.random("ddchi", -1, 1, el_.ndof)) {}

    void run(View<Real,1> force) const
    {
        kernels::compute_att_force_ac(memory, ddchi_prev, att.mem_coef, att.Dfac_k, kappa,
                                      el.jacodet, el.conn, {}, {}, {}, force,
                                      0, el.n, 0, false, gpu::GPU_MODE);
        kernels::update_att_ddchi_ac(memory, ddchi_prev, ddchi, att.mem_coef, el.conn,
                                     {}, {}, {}, {}, gpu::GPU_MODE);
    }

    Elements &el;
    Attenuation att;
    View<Real,2> kappa;
    View<Real,3> memory;
    View<Real,1> ddchi_prev, ddchi;
};

/// elastic law with random moduli of order one, isotropic or with all 21 of them
kernels::LinearElastic elastic_law(Elements &el, bool aniso)
{
    if(aniso) return kernels::LinearElastic(el.random("c21", 0.9, 1.1, el.n, 21, el.P));
    return kernels::LinearElastic(el.random("kappa", 2.5, 3.5, el.n, el.P),
                                  el.random("mu", 0.9, 1.1, el.n, el.P));
}

/// time of one call of `run` in seconds: the fastest of 5 samples of `seconds` / 5 each
template<class F>
double time_call(double seconds, F run)
{
    auto sample = [&](int64_t count) {
        const auto start = std::chrono::steady_clock::now();
        for(int64_t i = 0; i < count; i ++) run();
        if(gpu::GPU_MODE) gpu::sync_compute_stream();
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const double target = seconds / 5;
    int64_t count = 1;
    double t = sample(count);       // also warms up the caches
    while((t = sample(count)) < target / 4) count *= 2;
    count = std::max<int64_t>(1, std::llround(count * target / t));
    double best = sample(count);
    for(int i = 1; i < 5; i ++) best = std::min(best, sample(count));
    return best / count;
}

// nsls: number of relaxation mechanisms, 0 without attenuation
double fluid_element(int n, double seconds, int nsls)
{
    Elements el(n);
    std::unique_ptr<FluidAttenuation> att;
    if(nsls > 0) att = std::make_unique<FluidAttenuation>(el, nsls);
    auto chi   = el.random("chi", -1, 1, el.ndof);
    auto rho   = el.random("rho", 0.9, 1.1, n, el.P);
    auto displ = el.random("displ", 0, 0, n, NDIM, el.P);
    auto force = el.random("force", 0, 0, el.ndof);
    return time_call(seconds, [&] {
        kernels::compute_internal_force_ac(chi, rho, el.jacodet, el.jacomat, el.conn,
                                           el.no_jump, {}, {}, displ, force,
                                           0, n, 0, gpu::GPU_MODE);
        if(att) att->run(force);
    });
}

double fluid_pml_element(int n, double seconds, int nsls, int ndir)
{
    Elements el(n);
    std::unique_ptr<FluidAttenuation> att;
    if(nsls > 0) att = std::make_unique<FluidAttenuation>(el, nsls);
    PmlArrays pml(el, ndir);
    auto chi   = el.random("chi", -1, 1, el.ndof);
    auto rho   = el.random("rho", 0.9, 1.1, n, el.P);
    auto displ = el.random("displ", 0, 0, n, NDIM, el.P);
    auto force = el.random("force", 0, 0, el.ndof);
    auto N = el.random("N", 0, 0, n, NMEM, el.P);
    auto M = el.random("M", 0, 0, n, NDIM, el.P);
    return time_call(seconds, [&] {
        kernels::compute_pml_internal_force_ac(chi, rho, el.jacodet, el.jacomat, el.conn,
                                               el.no_jump, {}, {}, pml.coef, pml.Rsum, pml.Rtrans,
                                               displ, N, {}, M, {}, force,
                                               0, n, 0, 0, false, gpu::GPU_MODE, pml.mask);
        if(att) att->run(force);
    });
}

double solid_element(int n, double seconds, bool aniso, int nsls)
{
    Elements el(n);
    auto displ  = el.random("displ", -1, 1, el.ndof, NDIM);
    auto strain = el.random("strain", 0, 0, n, 6, el.P);
    auto force  = el.random("force", 0, 0, el.ndof, NDIM);
    auto time_law = [&](const auto &law) {
        return time_call(seconds, [&] {
            kernels::compute_internal_force_el(law, displ, el.jacodet, el.jacomat, el.conn,
                                               el.no_jump, {}, {}, strain, force,
                                               0, n, 0, gpu::GPU_MODE);
        });
    };
    const kernels::LinearElastic elastic = elastic_law(el, aniso);
    if(nsls == 0) return time_law(elastic);

    const Attenuation att(el, nsls);
    auto memory = el.random("att_eps", 0, 0, n, nsls, 6, el.P);
    if(aniso) {
        return time_law(kernels::ViscoElastic(att.scale_k, att.scale_m, elastic.c21,
                                              att.Dfac_k, att.Dfac_m, memory, {},
                                              att.mem_coef, false));
    }
    return time_law(kernels::ViscoElastic(att.scale_k, att.scale_m, elastic.kappa, elastic.mu,
                                          att.Dfac_k, att.Dfac_m, memory, {},
                                          att.mem_coef, false));
}

/// the PML uses the elastic law also in an attenuating solid
double solid_pml_element(int n, double seconds, bool aniso, int ndir)
{
    Elements el(n);
    PmlArrays pml(el, ndir);
    auto displ  = el.random("displ", -1, 1, el.ndof, NDIM);
    auto strain = el.random("strain", 0, 0, n, 6, el.P);
    auto force  = el.random("force", 0, 0, el.ndof, NDIM);
    auto N = el.random("N", 0, 0, n, NDIM, NMEM, el.P);
    auto M = el.random("M", 0, 0, n, NDIM, NDIM, el.P);
    const kernels::LinearElastic model = elastic_law(el, aniso);
    return time_call(seconds, [&] {
        kernels::compute_pml_internal_force_el(model, displ, el.jacodet, el.jacomat, el.conn,
                                               pml.coef, pml.Rsum, pml.Rtrans, strain,
                                               N, {}, M, {}, force,
                                               0, n, 0, 0, false, gpu::GPU_MODE, pml.mask);
    });
}

double gravity_element(int n, double seconds)
{
    Elements el(n);
    auto phi    = el.random("phi", -1, 1, el.ndof);
    auto y      = el.random("y", 0, 0, el.ndof);
    auto is_inf = el.upload("is_inf", std::vector<uint8_t>(n, 0), n);
    return time_call(seconds, [&] {
        kernels::add_poisson_stiffness(phi, el.conn, el.jacodet, el.jacomat, is_inf, y,
                                       0, n, gpu::GPU_MODE);
    });
}

double heat_element(int n, double seconds)
{
    Elements el(n);
    auto theta = el.random("theta", -1, 1, el.ndof);
    auto cond  = el.random("cond", 0.9, 1.1, n, NDIM, el.P);
    auto force = el.random("force", 0, 0, el.ndof);
    return time_call(seconds, [&] {
        kernels::compute_forces_heat(theta, el.conn, el.jacodet, el.jacomat, cond, {},
                                     0, n, force, gpu::GPU_MODE);
    });
}

/// both coupling terms on one fluid-solid face outside the PML
double coupling_face(int n, double seconds)
{
    Elements el(n);
    std::vector<int> faces(n), nodes((size_t) n * NGLLSF), dofs(el.ndof);
    for(int e = 0; e < n; e ++) {
        faces[e] = e;
        for(int q = 0; q < NGLLSF; q ++) nodes[(size_t) e * NGLLSF + q] = q;
    }
    for(int i = 0; i < el.ndof; i ++) dofs[i] = i;
    auto face  = el.upload("face", faces, n);
    auto node  = el.upload("node", nodes, n, NGLLSF);
    auto dof   = el.upload("dof", dofs, el.ndof);
    auto norm  = el.random("norm", -1, 1, n, NGLLSF, NDIM);
    auto jaco  = el.random("jaco", 0.9, 1.1, n, NGLLSF);
    auto displ = el.random("displ", -1, 1, el.ndof, NDIM);
    auto ddchi = el.random("ddchi", -1, 1, el.ndof);
    auto force_ac = el.random("force_ac", 0, 0, el.ndof);
    auto force_el = el.random("force_el", 0, 0, el.ndof, NDIM);
    return time_call(seconds, [&] {
        kernels::add_coupling_forces_el2ac('F', face, node, norm, jaco, el.conn, dof, dof,
                                           {}, {}, {}, 0, false, {}, {}, {}, displ,
                                           {}, {}, {}, {}, {}, force_ac, false, gpu::GPU_MODE);
        kernels::add_coupling_forces_ac2el('F', face, node, norm, jaco, el.conn, dof, dof,
                                           {}, {}, {}, 0, false, {}, {}, {}, ddchi,
                                           {}, {}, {}, {}, {}, force_el, false, gpu::GPU_MODE);
    });
}

void usage(const char *name)
{
    fmt::print("Usage: {} [options]\n"
               "Time the kernels of one element of each type and suggest partition weights.\n"
               "Options:\n"
               "  --gpu_mode     time the GPU kernels\n"
               "  --nelem N      elements per kernel call (default 1, with --gpu_mode 20000)\n"
               "  --nsls N       relaxation mechanisms of attenuating materials (default 5)\n"
               "  --seconds T    time spent on each element type (default 0.5)\n"
               "  -h, --help     show this help message and exit\n", name);
}

} // namespace

int main(int argc, char **argv)
{
    mpi::initialize(&argc, &argv);
    const bool root = mpi::rank() == 0;

    bool gpu_mode = false, help = false, ok = true;
    int nelem = 0, nsls = 5;
    double seconds = 0.5;
    for(int i = 1; i < argc && ok; i ++) {
        const std::string arg = argv[i];
        char *end = nullptr;
        if(arg == "--gpu_mode") gpu_mode = true;
        else if(arg == "--help" || arg == "-h") help = true;
        else if(arg == "--nelem" && i + 1 < argc) {
            const long value = std::strtol(argv[++ i], &end, 10);
            ok = *end == '\0' && value >= 1 && value <= 1000000;
            nelem = (int) value;
        }
        else if(arg == "--nsls" && i + 1 < argc) {
            const long value = std::strtol(argv[++ i], &end, 10);
            ok = *end == '\0' && value >= 1 && value <= 20;
            nsls = (int) value;
        }
        else if(arg == "--seconds" && i + 1 < argc) {
            seconds = std::strtod(argv[++ i], &end);
            ok = *end == '\0' && seconds > 0 && seconds <= 60;
        }
        else ok = false;
        if(!ok && root) fmt::print("Bad argument: {}\n", argv[i]);
    }
    if(help || !ok) {
        if(root) usage(argv[0]);
        mpi::finalize();
        return ok ? 0 : 1;
    }

    {
        gpu::initialize(gpu_mode);
        libgll::initialize();
        libgrl::initialize();
        const int n = nelem > 0 ? nelem : (gpu_mode ? 20000 : 1);

        // seconds per element (or face), the mean over the ranks. All ranks time the same
        // element type at once, so that they share the node as in a real run.
        auto measure = [&](auto kernel, auto... args) {
            mpi::barrier_all();
            const double t = kernel(n, seconds, args...) / n;
            double sum = 0;
            mpi::sum_all(&t, &sum, 1);
            return sum / mpi::size();
        };

        if(root) {
#ifdef WSEM_USE_CURVSYS
            const char *build = "curvilinear";
#else
            const char *build = "Cartesian";
#endif
            fmt::print("Element costs: {} build, {}, {} rank(s), {} element(s) per call\n\n",
                       build, gpu_mode ? "GPU" : "CPU", mpi::size(), n);
            fmt::print("{:52s} {:>10s} {:>8s}\n", "element type", "ns", "weight");
        }

        const double fluid0 = measure(fluid_element, 0);
        auto report = [&](const std::string &name, double t) {
            if(root) fmt::print("{:52s} {:10.2f} {:8.1f}\n", name, 1e9 * t, 10 * t / fluid0);
        };
        auto report_pml = [&](const std::string &name, const double *t) {
            for(int d = 0; d < NDIM; d ++) {
                report(fmt::format("{}, PML in {} direction(s)", name, d + 1), t[d]);
            }
        };

        // indices: [with attenuation], [anisotropic], [damped directions - 1]
        double fluid[2] = {fluid0, 0}, fluid_pml[2][NDIM], solid[2][2], solid_pml[2][NDIM];
        for(int a = 0; a < 2; a ++) {
            if(a == 1) fluid[a] = measure(fluid_element, nsls);
            for(int d = 0; d < NDIM; d ++) {
                fluid_pml[a][d] = measure(fluid_pml_element, a * nsls, d + 1);
            }
            const std::string name = a ? "viscoacoustic fluid" : "fluid";
            report(name, fluid[a]);
            report_pml(name, fluid_pml[a]);
        }
        for(int c = 0; c < 2; c ++) {
            const std::string prefix = c ? "anisotropic " : "";
            for(int a = 0; a < 2; a ++) {
                solid[a][c] = measure(solid_element, c == 1, a * nsls);
                report(prefix + (a ? "viscoelastic solid" : "elastic solid"), solid[a][c]);
            }
            // there is no viscoelastic PML: the elastic one serves both
            for(int d = 0; d < NDIM; d ++) {
                solid_pml[c][d] = measure(solid_pml_element, c == 1, d + 1);
            }
            report_pml(prefix + "elastic solid", solid_pml[c]);
        }
        // the Metal backend has no gravity solver
        double gravity = 0;
        if(!gpu_mode || gpu::backend() != gpu::Backend::Metal) {
            gravity = measure(gravity_element);
            report("gravity, one Poisson product", gravity);
        }
        report("heat, one stiffness product", measure(heat_element));
        const double face = measure(coupling_face);
        report("fluid-solid face", face);

        if(root) {
            // most PML elements are damped in one direction, so that one sets the PML factor
            fmt::print("\nviscoacoustic, viscoelastic: {} relaxation mechanisms. A solid PML is always elastic.\n"
                       "\nThe same as a section for mesh.yaml (approximate). Copy the one that fits the run:\n",
                       nsls);
            for(int a = 0; a < 2; a ++) for(int c = 0; c < 2; c ++) {
                const double fl = fluid[a], so = solid[a][c];
                fmt::print("\n# {}, {}\n"
                           "partition:\n"
                           "  weights: {{fluid: 10, solid: {:.0f}",
                           a ? "with attenuation" : "no attenuation",
                           c ? "anisotropic solid" : "isotropic solid", 10 * so / fl);
                if(gravity > 0) fmt::print(", gravity: {:.0f}", std::max(1.0, 10 * gravity / fl));
                // the coupling factor multiplies the weights of both elements of a face
                fmt::print("}}\n"
                           "  pml_factor: {{fluid: {:.1f}, solid: {:.1f}}}\n"
                           "  coupling_factor: {:.2f}\n",
                           fluid_pml[a][0] / fl, solid_pml[c][0] / so, 1 + face / (fl + so));
            }
            fmt::print("\nThis compares kernels only. In full runs the best solid weight and solid PML\n"
                       "factor were lower: start here and try smaller values, see\n"
                       "docs/partition_weights.md.\n");
        }
    }

    mpi::finalize();
    return 0;
}
