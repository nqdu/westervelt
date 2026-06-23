#include "tensor.hpp"
#include "constants.hpp"

namespace WaveSem3D
{
namespace kernels
{

/**
 * @brief Apply homogeneous Dirichlet boundary condition on selected faces.
 *
 * Sets all components of `field(inode, d)` to zero for nodes mapped from the
 * provided boundary faces.
 *
 * @param ndim Number of vector components to clamp.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param conn Element-to-global connectivity.
 * @param ig2local_mat Global-to-local node map for the target material domain.
 * @param field Field to modify in place, shape (nlocal, ndim).
 */
void apply_dirichlet_zero(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        // Flattened (iface, igll2) traversal for contiguous work distribution.
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        const int ig = conn(ielem, igll3);
        const int inode = ig2local_mat(ig);
        // Negative local id indicates the node is not owned by this partition.
        if(inode < 0) continue;

        for (int d = 0; d < ndim; ++d) {
            field(inode, d) = Real(0);
        }
    }
}

/**
 * @brief Apply prescribed Dirichlet values on selected faces.
 *
 * Copies boundary values from `bc_field(ielem, igll3, d)` into
 * `field(inode, d)` for mapped face nodes.
 *
 * @param ndim Number of vector components to set.
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param conn Element-to-global connectivity.
 * @param ig2local_mat Global-to-local node map for the target material domain.
 * @param bc_field Prescribed boundary values, indexed by element and GLL node.
 * @param field Field to modify in place, shape (nlocal, ndim).
 */
void apply_dirichlet_bc(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> bc_field,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        // Decode flattened boundary-point index.
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        const int ig = conn(ielem, igll3);
        const int inode = ig2local_mat(ig);
        if(inode < 0) continue;

        // Copy boundary value component-wise.
        for (int d = 0; d < ndim; ++d) {
           field(inode, d) = bc_field(ielem, igll3, d);
        }
    }
}


/**
 * @brief Apply roller boundary condition by removing the normal component.
 *
 * Projects the field onto the tangent plane at each boundary point:
 * `u <- u - (u·n) n`.
 *
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param conn Element-to-global connectivity.
 * @param ig2local_mat Global-to-local node map for the target material domain.
 * @param normal_vec Unit normal vector per boundary GLL point.
 * @param field Field to modify in place, shape (nlocal, ndim).
 */
void
apply_roller_bc(
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> normal_vec,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    int ndim = static_cast<int>(normal_vec.extent(2));
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        // Decode flattened boundary-point index.
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        const int ig = conn(ielem, igll3);
        const int inode = ig2local_mat(ig);
        if(inode < 0) continue;

        // Compute the normal component v_n = u · n.
        Real v_n = 0.0;
        for (int d = 0; d < ndim; ++d) {
            v_n += field(inode, d) * normal_vec(ielem, igll3, d);
        }

        // Project out normal component: u <- u - (u·n) n.
        for (int d = 0; d < ndim; ++d) {
            field(inode, d) -= v_n * normal_vec(ielem, igll3, d);
        }
    }
}

/**
 * @brief Apply traction boundary condition as external acceleration load.
 *
 * Adds `traction_vec * jacoSF` on boundary-face GLL points to `accel` using
 * accumulation, since multiple surface points may map to the same node.
 *
 * @param faces Boundary-face element indices.
 * @param gll_nodes Surface GLL index map for each face.
 * @param jacoSF Surface Jacobian/weight per face GLL point.
 * @param conn Element-to-global connectivity.
 * @param ig2local_mat Global-to-local node map for the target material domain.
 * @param traction_vec Prescribed traction vector on boundary points.
 * @param accel Acceleration field to update in place, shape (nlocal, ndim).
 */
void
apply_traction_bc(
    int ndim,
    const View<int,1> faces,
    const View<int,2> gll_nodes,
    const View<Real,2> jacoSF,
    const View<int,2> conn,
    const View<int,1> ig2local_mat,
    const View<Real,3> traction_vec,
    View<Real,2> field)
{
    using namespace constants;

    const int nfaces = static_cast<int>(faces.extent(0));
    const int ntotal = nfaces * NGLLSF;
    if (ntotal <= 0) return;

    for(int idx = 0; idx < ntotal; ++idx) {
        // Decode flattened boundary-point index.
        const int iface = idx / NGLLSF;
        const int igll2 = idx - iface * NGLLSF;

        const int ielem = faces(iface);
        const int igll3 = gll_nodes(iface, igll2);

        const int ig = conn(ielem, igll3);
        const int inode = ig2local_mat(ig);
        if(inode < 0) continue;

        for (int d = 0; d < ndim; ++d) {
            field(inode, d) += traction_vec(ielem, igll2, d) * jacoSF(iface, igll2);
        }
    }
}

} // namespace kernels

} // namespace WaveSem3D
