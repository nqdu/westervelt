#include "kernels/adjoint_ops.hpp"
#include "constants.hpp"
#include "kernels/mxm.hpp"
#include "share/quadrature/libgll.hpp"

namespace WaveSem3D
{
namespace kernels
{

using constants::NDIM;
using constants::NGLLEM;

// gpu declare: device counterparts live in gpu/adjoint_ops.cu. Without WSEM_USE_GPU
// these are no-op stubs so the host dispatch below can call them unconditionally.
void unshift_att_memory_el_gpu(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_displ_grad_el_gpu(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

void compute_displ_grad_elem_gpu(
    View<const Real,3> u,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds)
#ifndef WSEM_USE_GPU
{}
#else
;
#endif

/**
 * @brief att = b - (c1/c0) s, mechanism by mechanism, see adjoint_ops.hpp
 */
void unshift_att_memory_el(
    View<const Real,4> att_b,
    View<const Real,3> strain,
    View<const Real,2> mem_coef,
    View<Real,4> att,
    bool gpu_mode)
{
    const int nspec = static_cast<int>(att.extent(0));
    const int nsls = static_cast<int>(att.extent(1));
    if(nspec <= 0 || nsls <= 0) return;

    if(gpu_mode) {
        unshift_att_memory_el_gpu(att_b, strain, mem_coef, att);
        return;
    }

    for(int ispec = 0; ispec < nspec; ++ispec) {
    for(int p = 0; p < nsls; ++p) {
        const Real r = mem_coef(p,1) / mem_coef(p,0);
        for(int c = 0; c < 6; ++c) {
        for(int q = 0; q < NGLLEM; ++q) {
            att(ispec,p,c,q) = att_b(ispec,p,c,q) - r * strain(ispec,c,q);
        }}
    }}
}

/**
 * @brief G[m][n][q] = d u_m / d x_n of one element from its GLL values u[m][q]
 */
static void element_gradient(
    int ielem,
    const Real u[NDIM][NGLLEM],
    View<const Real,4> jacomat,
    Real G[NDIM][NDIM][NGLLEM])
{
    alignas(32) Real dudxi[NDIM][NDIM][NGLLEM];
    const Real* __restrict hp = libgll::hprime.data();
    for(int a = 0; a < NDIM; ++a) {
        detail::compute_dudxi_single(u[0], u[1], u[2], hp, a,
                                     dudxi[0][a], dudxi[1][a], dudxi[2][a]);
    }
    for(int m = 0; m < NDIM; ++m) {
    for(int n = 0; n < NDIM; ++n) {
        for(int q = 0; q < NGLLEM; ++q) {
            G[m][n][q] = dudxi[m][0][q] * jacomat(ielem,0,n,q)
                       + dudxi[m][1][q] * jacomat(ielem,1,n,q)
                       + dudxi[m][2][q] * jacomat(ielem,2,n,q);
        }
    }}
}

void compute_displ_grad_el(
    View<const Real,2> displ,
    View<const Real,4> jacomat,
    View<const int,2> conn,
    int offset,
    View<Real,4> ds,
    bool gpu_mode)
{
    const int nspec = static_cast<int>(ds.extent(0));
    if(nspec <= 0) return;

    if(gpu_mode) {
        compute_displ_grad_el_gpu(displ, jacomat, conn, offset, ds);
        return;
    }

    alignas(32) Real u[NDIM][NGLLEM], G[NDIM][NDIM][NGLLEM];
    for(int ispec = 0; ispec < nspec; ++ispec) {
        for(int q = 0; q < NGLLEM; ++q) {
            const int ig = conn(ispec,q);
            for(int m = 0; m < NDIM; ++m) u[m][q] = displ(ig,m);
        }
        element_gradient(ispec + offset, u, jacomat, G);
        for(int m = 0; m < NDIM; ++m) {
        for(int n = 0; n < NDIM; ++n) {
        for(int q = 0; q < NGLLEM; ++q) {
            ds(ispec,m,n,q) = G[m][n][q];
        }}}
    }
}

void compute_displ_grad_elem(
    View<const Real,3> u_elem,
    View<const Real,4> jacomat,
    int offset,
    View<Real,4> ds,
    bool gpu_mode)
{
    const int nspec = static_cast<int>(ds.extent(0));
    if(nspec <= 0) return;

    if(gpu_mode) {
        compute_displ_grad_elem_gpu(u_elem, jacomat, offset, ds);
        return;
    }

    alignas(32) Real u[NDIM][NGLLEM], G[NDIM][NDIM][NGLLEM];
    for(int ispec = 0; ispec < nspec; ++ispec) {
        for(int m = 0; m < NDIM; ++m) {
        for(int q = 0; q < NGLLEM; ++q) {
            u[m][q] = u_elem(ispec,m,q);
        }}
        element_gradient(ispec + offset, u, jacomat, G);
        for(int m = 0; m < NDIM; ++m) {
        for(int n = 0; n < NDIM; ++n) {
        for(int q = 0; q < NGLLEM; ++q) {
            ds(ispec,m,n,q) = G[m][n][q];
        }}}
    }
}

} // namespace kernels
} // namespace WaveSem3D
