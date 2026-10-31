#include "kernels/bc_impl.hpp"
#include "share/quadrature/libgll.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

namespace kernels
{

// ---------------------------------------------------------------------------
// GPU (device) counterparts. When compiled without WSEM_USE_GPU these are provided
// as no-op stubs in bc_impl.cpp so callers can invoke them unconditionally; the
// real device kernels live in the .cu build.
// ---------------------------------------------------------------------------
/**
 * @brief GPU counterpart of apply_dirichlet_zero(); see bc_impl.cpp for details.
 */
void apply_dirichlet_zero_gpu(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field);

/**
 *  GPU counterpart of apply_dirichlet_identity(); see bc_impl.cpp for details.
 */
void apply_dirichlet_identity_gpu(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field);

void apply_dirichlet_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field);

/**
 * @brief GPU counterpart of apply_roller_bc(); see bc_impl.cpp for details.
 */
void apply_roller_bc_gpu(
    int iface_start,int nfaces,int elem_offset,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field);

/**
 * @brief GPU counterpart of apply_traction_bc(); see bc_impl.cpp for details.
 */
void apply_traction_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field);

/**
 * @brief GPU counterpart of apply_discontinuity_bc(); see bc_impl.cpp for details.
 */
void apply_discontinuity_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> mass_wd,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field);


/**
 * @brief Apply homogeneous Dirichlet boundary condition on selected faces.
 *
 * Sets all components of `field(inode, d)` to zero for nodes mapped from the
 * provided boundary faces.
 *
 * @param fixed_bc_nodes Array of global node indices where Dirichlet condition is applied.
 * @param field Field to modify in place, shape (ndof, ncomp).
 */
void apply_dirichlet_zero(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field,bool gpu_mode)
{

    using namespace constants;

    const int ntotal = fixed_bc_nodes.extent(0);
    int ncomp = field.extent(1);
    if (ntotal <= 0) return;

    if(gpu_mode) {
        kernels::apply_dirichlet_zero_gpu(fixed_bc_nodes, field);
        return;
    }

    for (int idx = 0; idx < ntotal; ++idx) {
        int inode = fixed_bc_nodes(idx);
        for (int d = 0; d < ncomp; ++d) {
            field(inode, d) = 0.0;
        }
    }

}



/**
 * @brief Apply identity rows on constrained nodes for matrix-free operators.
 */
void apply_dirichlet_identity(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field,bool gpu_mode)
{
    const int ntotal = fixed_bc_nodes.extent(0);
    const int ncomp = field.extent(1);
    if (ntotal <= 0) return;

    if(gpu_mode) {
        kernels::apply_dirichlet_identity_gpu(fixed_bc_nodes, source, field);
        return;
    }

    for (int idx = 0; idx < ntotal; ++idx) {
        const int inode = fixed_bc_nodes(idx);
        for (int d = 0; d < ncomp; ++d) {
            field(inode, d) = source(inode, d);
        }
    }
}

/**
 * @brief Apply prescribed Dirichlet values on selected faces.
 *
 * Copies boundary values from `bc_field(iface0, igll2, d)` into
 * `field(ig, d)` for mapped face nodes.
 *
 * @param iface_start Starting index of the boundary faces to process.
 * @param nfaces Number of boundary faces to process for this physics
 * @param elem_offset Offset to subtract from face element indices to physics-local element index.
 * @param ncomp Number of vector components to set.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param conn Element-to-global connectivity for this physics
 * @param bc_field Prescribed boundary values, shape (nfaces, NGLLSF, ncomp).
 * @param field Field to modify in place, shape (nlocal, ncomp).
 */
void apply_dirichlet_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field,bool gpu_mode)
{
    if(gpu_mode) {
        kernels::apply_dirichlet_bc_gpu(
            iface_start, nfaces, elem_offset, ncomp,
            faces, gll_nodes, conn, bc_field, field
        );
        return;
    }

    using namespace constants;

    if (nfaces <= 0) return;

    for (int iface0 = 0; iface0 < nfaces; ++iface0) {
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int iface = iface_start + iface0;

            const int ielem = faces(iface);
            const int ispec = ielem - elem_offset;
            const int igll3 = gll_nodes(iface, igll2);

            const int ig = conn(ispec, igll3);

            // Copy boundary value component-wise.
            for (int d = 0; d < ncomp; ++d) {
                field(ig, d) = bc_field(iface0, igll2, d);
            }
        }
    }
}


/**
 * @brief Apply roller boundary condition by removing the normal component.
 *
 * Projects the field onto the tangent plane at each boundary point:
 * `u <- u - (u·n) n`.
 *
 * @param iface_start Starting index of the boundary faces to process.
 * @param nfaces Number of boundary faces to process for this physics
 * @param elem_offset Offset to subtract from face element indices to physics-local element index.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param conn Element-to-global connectivity for this physics
 * @param normal_vec Unit normal vector per boundary GLL point.
 * @param field Field to modify in place, shape (nlocal, ncomp).
 */
void
apply_roller_bc(
    int iface_start,int nfaces,int elem_offset,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field,bool gpu_mode)
{

    if(gpu_mode) {
        kernels::apply_roller_bc_gpu(
            iface_start, nfaces, elem_offset,
            faces, gll_nodes, conn, normal_vec, field
        );
        return;
    }

    using namespace constants;
    if (nfaces <= 0) return;


    int ncomp = normal_vec.extent(2);

    for (int iface0 = 0; iface0 < nfaces; ++iface0) {
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int iface = iface_start + iface0;
            const int ielem = faces(iface);
            const int ispec = ielem - elem_offset;
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = conn(ispec, igll3);

            // Compute the normal component v_n = u · n.
            Real v_n = 0.0;
            for (int d = 0; d < ncomp; ++d) {
                v_n += field(ig, d) * normal_vec(iface, igll2, d);
            } 

            for(int d = 0; d < ncomp; ++d) {
                field(ig, d) -= v_n * normal_vec(iface, igll2, d);
            }
        }
    }
}

/**
 * @brief Apply traction boundary condition as external acceleration load.
 *
 * Adds `traction_vec * jacoSF` on boundary-face GLL points to `accel` using
 * atomic accumulation, since multiple surface points may map to the same node.
 *
 * @param iface_start Starting index of the boundary faces to process.
 * @param nfaces Number of boundary faces to process for this physics
 * @param elem_offset Offset to subtract from face element indices to physics-local element index.
 * @param ncomp Number of vector components to accumulate.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param jacoSF Surface Jacobian/weight per face GLL point.
 * @param conn Element-to-global connectivity for this physics
 * @param traction_vec Prescribed traction vector on boundary points, shape (nfaces, NGLLSF, ncomp).
 * @param accel Acceleration field to update in place, shape (nlocal, ncomp).
 */
void
apply_traction_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field,bool gpu_mode)
{
    if(gpu_mode) {
        kernels::apply_traction_bc_gpu(
            iface_start, nfaces, elem_offset, ncomp,
            faces, gll_nodes, jacoSF, conn, traction_vec, field
        );
        return;
    }


    using namespace constants;
    if (nfaces <= 0) return;

    for (int iface0 = 0; iface0 < nfaces; ++iface0) {
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int iface = iface_start + iface0;
            const int ielem = faces(iface);
            const int ispec = ielem - elem_offset;
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = conn(ispec, igll3);

            for (int d = 0; d < ncomp; ++d) {
                field(ig, d) += traction_vec(iface0, igll2, d) * jacoSF(iface, igll2);
            }
        }
    }

}

/**
 * @brief Apply a discontinuity (internal interface) boundary condition.
 *
 * Accumulates onto `field` the surface contribution of a discontinuity, made of
 * an inertial (mass-weighted acceleration) term and a traction term:
 * `field(ig, d) += -mass_wd * accel_bc + trac_bc * jacoSF`. This is the
 * `DT_Gamma - M^- Dw..Gamma` load of CPML.pdf (8.14), and its viscoacoustic
 * counterpart in (8.17). Atomic accumulation is used because multiple surface
 * points may map to the same global node.
 *
 * @param iface_start Starting index of the boundary faces to process.
 * @param nfaces Number of boundary faces to process for this physics.
 * @param elem_offset Offset to subtract from face element indices to physics-local element index.
 * @param ncomp Number of vector components to accumulate.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param jacoSF Surface Jacobian/weight per face GLL point.
 * @param conn Element-to-global connectivity for this physics.
 * @param mass_wd Lumped mass weight at the interface points, shape (nfaces, NGLLSF):
 *        rho * jacodet * wgll3d for the solid, kappa^-1 * jacodet * wgll3d for the
 *        fluid, each including whatever the time scheme folds into the effective
 *        mass. Precomputed once by the solver, so this kernel needs no material or
 *        quadrature lookup and is keyed purely on the face.
 * @param accel_bc Prescribed acceleration on boundary points, shape (nfaces, NGLLSF, ncomp).
 * @param trac_bc Prescribed traction on boundary points, shape (nfaces, NGLLSF, ncomp).
 * @param field Acceleration field to update in place, shape (nlocal, ncomp).
 */
void apply_discontinuity_bc(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> mass_wd,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field,bool gpu_mode)
{
    if(gpu_mode) {
        kernels::apply_discontinuity_bc_gpu(
            iface_start, nfaces, elem_offset, ncomp,
            faces, gll_nodes, jacoSF, conn, mass_wd,
            accel_bc, trac_bc, field
        );
        return;
    }

    using namespace constants;

    if (nfaces <= 0) return;

    for (int iface0 = 0; iface0 < nfaces; ++iface0) {
        for(int igll2 = 0; igll2 < NGLLSF; ++igll2) {
            const int iface = iface_start + iface0;
            const int ielem = faces(iface);
            const int ispec = ielem - elem_offset;
            const int igll3 = gll_nodes(iface, igll2);
            const int ig = conn(ispec, igll3);

            // the lumped mass weight, precomputed per interface point
            Real mass = mass_wd(iface0, igll2);
            Real jacoSF_val = jacoSF(iface, igll2);
            
            for(int d = 0; d < ncomp; ++d) {
                // add acceleration and traction contributions
                Real contrib = -mass * accel_bc(iface0, igll2, d) + 
                                trac_bc(iface0, igll2, d) * jacoSF_val;
                field(ig, d) += contrib;
            }
        }
    }
}


// stub functions for GPU implementation
#ifndef WSEM_USE_GPU
void apply_dirichlet_zero_gpu(
    View<int,1> fixed_bc_nodes,
    View<Real,2> field)
{}

void apply_dirichlet_identity_gpu(
    View<int,1> fixed_bc_nodes,
    View<const Real,2> source,
    View<Real,2> field)
{}

void apply_dirichlet_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> bc_field,
    View<Real,2> field)
{
}

void apply_roller_bc_gpu(
    int iface_start,int nfaces,int elem_offset,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const int,2> conn,
    View<const Real,3> normal_vec,
    View<Real,2> field)
{}

void apply_traction_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,3> traction_vec,
    View<Real,2> field)
{}

void apply_discontinuity_bc_gpu(
    int iface_start,int nfaces,int elem_offset,int ncomp,
    View<const int,1> faces,
    View<const int,2> gll_nodes,
    View<const Real,2> jacoSF,
    View<const int,2> conn,
    View<const Real,2> mass_wd,
    View<const Real,3> accel_bc,
    View<const Real,3> trac_bc,
    View<Real,2> field)
{}
#endif // WSEM_USE_GPU

} // namespace kernels

} // namespace WaveSem3D
