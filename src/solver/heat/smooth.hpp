#ifndef _WSEM_HEAT_SMOOTH_H
#define _WSEM_HEAT_SMOOTH_H

/**
 * PDE smoothing of element-wise kernels with the heat solver (xpde_smooth).
 *
 * The kernel of each material domain (fluid / solid / porous) is projected onto
 * the mesh nodes and diffused with HeatSolver's forward-Euler step,
 * ds/dt = div(D grad s), natural (zero-flux) boundaries, one domain at a time:
 * a domain's interface with another domain is a zero-flux boundary of its own run.
 * The Gaussian width per direction is sigma^2 = 2 c T. Plan:
 * .claude/plans/pde-smooth.md; reference: specfem3d-cube2sph smooth_sem_sph_pde.F90.
 */

#include "mesh/Mesh.hpp"
#include "database/material.hpp"

#include <array>
#include <string>
#include <vector>

namespace WaveSem3D
{
namespace pde_smooth
{

struct Options {
    // Gaussian standard deviations in the mesh's PHYSICAL length unit (divided by
    // mesh.SCALE_LENGTH internally): (x, y, z), or (r, theta, phi) with spherical
    std::array<double,3> sigma{0., 0., 0.};

    // (r, theta, phi) frame from the geocentric node position; mandatory under
    // WSEM_USE_CURVSYS (see check_options)
    bool spherical = false;

    // false (default): the nodes of absorbing-layer elements are set to 0 after
    // every step, as the reference's ZERO_CPML
    bool keep_abs = false;

    // progress line every nt_check steps (rank 0)
    int nt_check = 100;

    // rank-0 diagnostics
    bool verbose = true;
};

// Empty when the options can run in this build, otherwise the message to abort
// with. Under WSEM_USE_CURVSYS --spherical is mandatory.
std::string check_options(const Options &opt);

// one line naming the sigma convention in use and the values
std::string describe_sigmas(const Options &opt);

/**
 * @brief time-step schedule of one domain
 *
 * cmax = hmin^2 / 9, nt = ceil(sigma_max^2 / (2 cmax)), dt = 1,
 * c_k = sigma_k^2 / (2 nt). All nondimensional (mesh units).
 */
struct Schedule {
    double hmin = 0, cmax = 0;
    int nt = 0;
    std::array<double,3> c{0., 0., 0.};
};
Schedule make_schedule(double hmin, const std::array<double,3> &sigma_nondim);

/**
 * @brief diffusion tensor at a node
 *
 * @param x node position (only its direction is used when spherical)
 * @param c diffusivities: (c_x, c_y, c_z), or (c_r, c_theta, c_phi) when spherical
 * @param spherical D = c_r r r^T + c_theta e_th e_th^T + c_phi e_ph e_ph^T with
 *        r_hat = x/|x|, e_phi = z_hat x r_hat / |z_hat x r_hat|, e_theta = e_phi x r_hat;
 *        otherwise D = diag(c)
 * @param D out: (Dxx, Dyy, Dzz, Dxy, Dxz, Dyz)
 * @return false where D is undefined: at the pole (|z_hat x r_hat| < 1e-6) with
 *         c_theta != c_phi, or at the centre (x = 0) with unequal c. At the pole
 *         with c_theta == c_phi, D = c_r r r^T + c_h (I - r r^T).
 */
bool diffusion_tensor(const double x[3], const double c[3], bool spherical, double D[6]);

// smallest GLL spacing over the elements of material iph, reduced (MIN) over
// ranks; the same measure as HeatSolver::check_simu_parameters. Collective.
double domain_min_spacing(const Mesh &mesh, int iph);

/**
 * @brief fill the conductivity of `heat` (initialized for mesh.nelmnts) over the
 *        elements of material iph with D(c); allocates xkappa_T_off when spherical
 * @return number of local GLL points where D is undefined (see diffusion_tensor);
 *         the caller aborts when the global count is nonzero
 */
int fill_conductivity(const Mesh &mesh, int iph, const std::array<double,3> &c,
                      bool spherical, MaterialHeat &heat);

struct DomainReport {
    Schedule sched;
    std::vector<std::array<double,4>> minmax; // per kernel: in min, in max, out min, out max
    double seconds = 0;
};

/**
 * @brief smooth the element-wise kernels of material iph, in place. Collective:
 *        every rank calls it, also with no local element of iph.
 * @param kernels host views, each shape(nspec_iph_local, NGLLEM), element i is
 *        mesh element mesh.elem_offset[iph] + i
 */
DomainReport smooth_domain(const Mesh &mesh, int iph, const Options &opt,
                           const std::vector<View<Real,2>> &kernels);

/**
 * @brief xpde_smooth: read `names` of every domain group of `input` (frechet.h5
 *        layout), smooth them domain by domain and write them to `output`.
 *        Collective. Aborts on errors.
 */
void run(const Mesh &mesh, const Options &opt, const std::vector<std::string> &names,
         const std::string &input, const std::string &output);

} // namespace pde_smooth
} // namespace WaveSem3D

#endif // _WSEM_HEAT_SMOOTH_H
