#include "mesh/Mesh.hpp"
#include "mesh/mesh_utils.hpp"
#include "constants.hpp"
#include "mesh/PhysicsType.hpp"

#include <tuple>


namespace WaveSem3D {

/**
 * @brief find absorbing boundary layer inner nodes
 * 
 */
void Mesh::
find_abs_inner_nodes()
{
    // load modules
    using namespace constants; 

    auto h_conn = View<int, 2>(conn.data(), nelmnts, NGLLEM);

    // mask pml nodes
    std::vector<uint8_t> mask_pml(this->ndof, 0);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
        if(this-> is_abs[ielem]){
            mask_pml[h_conn(ielem,igll3)] = true;
        }
    }}

    // find elements in the inner side of PML
    std::vector<uint8_t> is_abs_inner_elem(this->nelmnts, 0);
    std::vector<uint8_t> is_abs_inner_node(this->ndof, 0);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
    for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
        if(this->is_abs[ielem]){
            int inode = h_conn(ielem,igll3);
            if(mask_pml[inode]) {
                is_abs_inner_elem[ielem] = true;
                is_abs_inner_node[inode] = true;
            }
        }
    }}

    // ******* step2 get abs_inner_nodes *******
    const int num_elements = this->nelmnts;
    int nelmnts_in = 0;
    for(int ielem = 0; ielem < num_elements; ielem ++){
        if(is_abs_inner_elem[ielem]) nelmnts_in += 1;
    }
    std::vector<std::tuple<int,int>> pml_temp;
    pml_temp.reserve(nelmnts_in * NGLLSF * 6);
    for(int ielem = 0; ielem < nelmnts; ielem ++){
        if(!is_abs_inner_elem[ielem]) continue;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            if(is_abs_inner_node[inode])  pml_temp.push_back({ielem,igll3});
        }
    }
    std::sort(pml_temp.begin(),pml_temp.end());
    auto it = std::unique(pml_temp.begin(),pml_temp.end());
    pml_temp.resize(std::distance(pml_temp.begin(),it));
    this -> npts_abs_inner = pml_temp.size();
    this->abs_inner_nodes.resize(npts_abs_inner * 2);
    for(int ipt = 0; ipt < this -> npts_abs_inner; ipt ++){
        this -> abs_inner_nodes[ipt * 2 + 0] = std::get<0>(pml_temp[ipt]);
        this -> abs_inner_nodes[ipt * 2 + 1] = std::get<1>(pml_temp[ipt]);
    }
}


/**
 * @brief prepare PML physical boundary (outer boundary)
 * 
 */
void Mesh::prepare_pml_physical_bdry()
{
    using namespace constants;
    auto h_conn = View<int, 2>(conn.data(), nelmnts, NGLLEM);

    // mask pml boundary points 
    std::vector<uint8_t> mask_pml_bd(this->ndof, 0);
    for(int ipt = 0; ipt < npts_abs_outer; ipt ++){
        int ielem = abs_outer_nodes[ipt * 2 + 0];
        int igll3 = abs_outer_nodes[ipt * 2 + 1];
        mask_pml_bd[h_conn(ielem,igll3)] = true;
    }

    // find pml boundary elemnts
    std::vector<int> pml_bd_elmnts;
    pml_bd_elmnts.reserve(nelmnts);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
        if(! this -> is_abs[ielem]) continue;
        int count = 0;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            if(mask_pml_bd[inode]){
                count += 1;
            }
        }
        if(count >= NGLLSF-1){
            pml_bd_elmnts.push_back(ielem);
        }
    }

    // compute boundary elements 
    int ne_pml = pml_bd_elmnts.size();
    BoundaryFaces myfaces; myfaces.initialize(ne_pml*6);
    std::vector<uint8_t> mask_face_vec(nelmnts_abs * 6, 0);
    auto mask_face = View<uint8_t, 2>(mask_face_vec.data(), nelmnts_abs, 6);

    // loop again to compute the gll index on 6 faces
    int nfaces = 0;
    for(int ie = 0; ie < ne_pml; ie++ ){
        int ielem = pml_bd_elmnts[ie];
        for(int i = 0; i < 6; i ++) { // loop around six faces 
            int iface = ie * 6 + i;
            
            myfaces.face_ielem[iface] = ielem;

            // find gll range
            int xid[2] = {0,NGLLX-1}, yid[2] = {0,NGLLY-1};
            int zid[2] = {0,NGLLZ-1};
            detail::find_surface_index_ranges(i,xid,yid,zid,false);

            // add all nodes in this face
            int n = 0, n1 = 0;
            for(int iz = zid[0]; iz <= zid[1]; iz ++){
            for(int iy = yid[0]; iy <= yid[1]; iy ++){
            for(int ix = xid[0]; ix <= xid[1]; ix ++){
                int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;
                myfaces.gll_nodes[iface * NGLLSF + n] = igll3;
                n += 1;
                if(mask_pml_bd[h_conn(ielem,igll3)]){
                    n1 += 1;
                }
            }}}
            if(n1 >= NGLLSF - 1){
                
                int ielem_pml = g2abs_map[ielem];
                mask_face(ielem_pml,i) = true;
                nfaces += 1;
            }
        }
    }

    // compute jacobians and normal vector
    this-> compute_jacobianSF(myfaces.nfaces,myfaces.face_ielem,myfaces.gll_nodes,
                                myfaces.jacoSFw,myfaces.norm);
    
    // find the overlap between myfaces and free_surface, we only keep them
    // free surface is in boundary_faces
    std::vector<uint8_t> mask_free_sfs_vec(nelmnts * NGLLEM, 0);
    auto mask_free_surfaces = View<uint8_t, 2>(mask_free_sfs_vec.data(), nelmnts, NGLLEM);
    if(boundary_surfaces.find("free") != boundary_surfaces.end()){ // we have free surface
        auto &free_surface = boundary_surfaces["free"];
        printf("number of free surface faces: %d\n", free_surface.nfaces);
        for(int iface = 0; iface < free_surface.nfaces; iface ++){
            int ielem = free_surface.face_ielem[iface];
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                int igll3 = free_surface.gll_nodes[iface * NGLLSF + igll2];
                mask_free_surfaces(ielem,igll3) = true;
            }
        }
    }

    // copy jacobians to the target class
    boundary_surfaces["pml_phy"] = BoundaryFaces();
    auto &bdry_pml = boundary_surfaces["pml_phy"];
    bdry_pml.initialize(nfaces);
    int n = 0;
    for(int ie = 0; ie < ne_pml; ie++ ){
    for(int i = 0; i < 6; i ++) { // loop around six faces 
        int ic = ie * 6 + i;
        int ielem = myfaces.face_ielem[ic];
        int ielem_pml = g2abs_map[ielem];

        // check if it's free surface node, if yes we don't put it in pml physical boundary
        bool is_free = true;
        for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
            int igll3 = myfaces.gll_nodes[ic * NGLLSF + igll2];
            is_free = is_free && mask_free_surfaces(ielem,igll3);
        }

        if(mask_face(ielem_pml,i) && is_free){ // this face is in pml physical boundary and also in free surface
            bdry_pml.face_ielem[n] = ielem;
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                bdry_pml.gll_nodes[n * NGLLSF + igll2] = myfaces.gll_nodes[ic * NGLLSF + igll2];
                bdry_pml.jacoSFw[n * NGLLSF + igll2] = myfaces.jacoSFw[ic * NGLLSF + igll2];
            }
            memcpy(&bdry_pml.norm[n * NDIM * NGLLSF],&myfaces.norm[ic * NDIM * NGLLSF],sizeof(Real) * NDIM * NGLLSF);
            n += 1;
        }
    }}
    printf("number of pml physical boundary faces: %d\n", n);
    bdry_pml.nfaces = n;

    // sort
    bdry_pml.sort(elem_counts.data(),elem_offset.data(),(int)PhysicsType::SIZE);
}

} // namespace WaveSem3D