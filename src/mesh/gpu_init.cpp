#include "mesh/Mesh.hpp"
#include "constants.hpp"

#include "share/gpu/gpu.hpp"

namespace WaveSem3D {


/**
 * @brief copy boundary faces data to device
 * 
 */
void BoundaryFaces::to_device()
{
    using constants::NGLLSF;
    if(gpu::GPU_MODE) {
        dm_dev_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Device);

        // create device mirrors
        d_gll_nodes = dm_dev_ptr->add<int>("gll_nodes", nfaces, NGLLSF);
        d_face_ielem = dm_dev_ptr->add<int>("face_ielem", nfaces);
        d_jacoSFw = dm_dev_ptr->add<Real>("jacoSFw", nfaces, NGLLSF);
        d_norm = dm_dev_ptr->add<Real>("norm", nfaces, NGLLSF, constants::NDIM);

        // copy data to device
        detail::deep_copy(d_gll_nodes, gll_nodes);
        detail::deep_copy(d_face_ielem, face_ielem);
        detail::deep_copy(d_jacoSFw, jacoSFw);
        detail::deep_copy(d_norm, norm);
    }
    else {
        // if not in GPU mode, just create device mirrors as host mirrors
        d_gll_nodes = gll_nodes;
        d_face_ielem = face_ielem;
        d_jacoSFw = jacoSFw;
        d_norm = norm;
    }

}

/**
 * @brief copy boundary nodes data to device
 *
 */
void BoundaryNodes::to_device()
{
    if(gpu::GPU_MODE) {
        dm_dev_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Device);

        // create device mirrors
        d_nodes_id = dm_dev_ptr->add<int>("nodes_id", npts, 2);

        // copy data to device
        detail::deep_copy(d_nodes_id, nodes_id);
    }
    else {
        // if not in GPU mode, just create device mirrors as host mirrors
        d_nodes_id = nodes_id;
    }
}

void CouplingFaces::to_device()
{
    using constants::NGLLSF;

    if(!gpu::GPU_MODE) {
        // if not in GPU mode, just create device mirrors as host mirrors
        d_gll_nodes1 = gll_nodes1;
        d_face_ielem1 = face_ielem1;
        d_gll_nodes2 = gll_nodes2;
        d_face_ielem2 = face_ielem2;
        d_jacoSFw = jacoSFw;
        d_norm = norm;
        return;
    }
    else{
        dm_dev_ptr = std::make_unique<detail::DataManager>(detail::MemorySpace::Device);
        // create device mirrors
        d_gll_nodes1 = dm_dev_ptr->add<int>("gll_nodes1", nfaces, NGLLSF);
        d_face_ielem1 = dm_dev_ptr->add<int>("face_ielem1", nfaces);
        d_gll_nodes2 = dm_dev_ptr->add<int>("gll_nodes2", nfaces, NGLLSF);
        d_face_ielem2 = dm_dev_ptr->add<int>("face_ielem2", nfaces);
        d_jacoSFw = dm_dev_ptr->add<Real>("jacoSFw", nfaces, NGLLSF);
        d_norm = dm_dev_ptr->add<Real>("norm", nfaces, NGLLSF, constants::NDIM);

        // deep copy data to device
        detail::deep_copy(d_gll_nodes1, gll_nodes1);
        detail::deep_copy(d_face_ielem1, face_ielem1);
        detail::deep_copy(d_gll_nodes2, gll_nodes2);
        detail::deep_copy(d_face_ielem2, face_ielem2);
        detail::deep_copy(d_jacoSFw, jacoSFw);
        detail::deep_copy(d_norm, norm);
    }
}

/**
 * @brief copy mesh data to device
 */
void Mesh::to_device()
{
    int N = constants::NGLLEM;

    if(!gpu::GPU_MODE) {
        // if not in GPU mode, just create device mirrors as host mirrors
        d_conn = conn;
        d_jacomat = jacomat;
        d_jacodet = jacodet;
        d_is_inf_elem = View<uint8_t,1>(is_inf_elem.data(), nelmnts);
    }
    else {
        // allocate device memory for mesh data
        N = gpu::NGLL3PAD; // padded number of GLL points per element (for GPU memory alignment)

        // create device mirrors
        d_conn = pool_.addDevice<int>("conn", nelmnts, N);
        d_jacomat = pool_.addDevice<Real>("jacomat", nelmnts, constants::NDIM, constants::NDIM, N);
        d_jacodet = pool_.addDevice<Real>("jacodet", nelmnts, N);
        d_is_inf_elem = pool_.addDevice<uint8_t>("is_inf_elem", nelmnts);

        // copy data to device
        detail::deep_copy2D(d_conn, conn);
        detail::deep_copy2D(d_jacomat, jacomat);
        detail::deep_copy2D(d_jacodet, jacodet);
        detail::deep_copy(d_is_inf_elem, View<const uint8_t,1>(is_inf_elem.data(), nelmnts));
    }

    // copy boudary faces, boundary nodes and coupling faces to device
    for(auto &[name,bdry] : boundary_surfaces) {
        bdry.to_device();
    }
    for(auto &[name,bdry] : boundary_nodes) {
        bdry.to_device();
    }
    for(auto &[name,bdry] : coupling_surfaces) {
        bdry.to_device();
    }

}

} // end namespace WaveSem3D