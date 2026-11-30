#include "mesh/Mesh.hpp"
#include "mesh/mesh_utils.hpp"
#include "constants.hpp"
#include "mesh/MaterialType.hpp"
#include "share/io/IO.hpp"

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

    // tag nodes of local regular elements, then halo-sum so that a rank
    // holding only the PML element at a shared node sees the regular side
    std::vector<Real> reg_tag(this->ndof, 0);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
        if(this->is_abs[ielem]) continue;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            reg_tag[conn(ielem,igll3)] = 1;
        }
    }
    this->synchronize(reg_tag.data(), 1);

    // PML-inner: a node of a PML element that also belongs to a regular one.
    // Halo-sum again so that a rank holding only regular elements there knows
    std::vector<Real> cnt(this->ndof, 0);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
        if(!this->is_abs[ielem]) continue;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = conn(ielem,igll3);
            if(reg_tag[inode] > 0) cnt[inode] = 1;
        }
    }
    this->synchronize(cnt.data(), 1);

    // list each PML-inner node once per physics, from any local element of
    // that physics (PML or regular). A fluid-solid interface node is one node
    // of conn but a dof of both solvers, so each physics lists it
    std::vector<uint8_t> flag(this->ndof, 0);
    for(int inode = 0; inode < this->ndof; inode ++){
        flag[inode] = cnt[inode] > 0;
    }
    std::vector<std::tuple<int,int>> temp;
    temp.reserve(nelmnts_abs*NGLLEM);
    for(int iphy = 0; iphy < (int)MaterialType::SIZE; iphy ++){
        std::vector<uint8_t> todo = flag;
        for(int ielem = elem_offset[iphy]; ielem < elem_offset[iphy] + elem_counts[iphy]; ielem ++){
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
                int inode = conn(ielem,igll3);
                if(todo[inode]) {
                    temp.push_back({ielem,igll3});
                    todo[inode] = 0;
                }
            }
        }
    }

    // save into boundary_nodes["abs_inner"]
    std::sort(temp.begin(),temp.end());
    auto it = std::unique(temp.begin(),temp.end());
    temp.resize(std::distance(temp.begin(),it));
    int npts_abs_inner = temp.size();
    boundary_nodes["abs_inner"] = BoundaryNodes();
    auto &bdry_inner = boundary_nodes["abs_inner"];
    bdry_inner.initialize(npts_abs_inner);
    for(int ipt = 0; ipt < npts_abs_inner; ipt ++){
        bdry_inner.nodes_id(ipt, 0) = std::get<0>(temp[ipt]);
        bdry_inner.nodes_id(ipt, 1) = std::get<1>(temp[ipt]);
    }
    bdry_inner.sort(elem_counts.data(),elem_offset.data(),(int)MaterialType::SIZE);
}

/**
 * @brief split boundary surface into sub-surfaces for each physics type, e.g. free => free_ac/el/poro/heat
 * @param name name of the boundary surface
 * @param bdry 
 */
void Mesh::
split_bdry_surface(const std::string &name, BoundaryFaces &bdry)
{
    // load module
    using namespace constants;

    // sort the faces by element index
    bdry.sort(elem_counts.data(),elem_offset.data(),(int)MaterialType::SIZE);

    // now split the faces into sub-surfaces for each physics type
    auto &face_ptr = bdry.face_ptr;
    for(int iphy = 0; iphy < (int)MaterialType::SIZE; iphy ++){
        int istart = face_ptr[iphy];
        int iend = face_ptr[iphy+1];
        if(iend == istart) continue; // no faces for this physics type

        // new name
        std::string key = name + "_" + IO::PHYSICS_SUFFIX[iphy];
        boundary_surfaces[key] = BoundaryFaces();
        auto &bdry_phy = boundary_surfaces[key];
        int nfaces_phy = iend - istart;
        bdry_phy.initialize(nfaces_phy);

        // copy data
        for(int iface = 0; iface < nfaces_phy; iface ++){
            int ic = istart + iface;
            bdry_phy.face_ielem[iface] = bdry.face_ielem[ic];
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                bdry_phy.gll_nodes(iface,igll2) = bdry.gll_nodes(ic,igll2);
                bdry_phy.jacoSFw(iface,igll2) = bdry.jacoSFw(ic,igll2);
                for(int idim = 0; idim < NDIM; idim ++){
                    bdry_phy.norm(iface,igll2,idim) = bdry.norm(ic,igll2,idim);
                }
            }
        }
    }
}


/**
 * @brief prepare PML physical boundary (outer boundary)
 * 
 */
void Mesh::prepare_pml_physical_bdry()
{
    using namespace constants;

    // mask pml boundary points
    auto &bdry_outer = boundary_nodes.at("abs_outer");
    std::vector<uint8_t> mask_pml_bd(this->ndof, 0);
    for(int ipt = 0; ipt < bdry_outer.npts; ipt ++){
        int ielem = bdry_outer.nodes_id(ipt,0);
        int igll3 = bdry_outer.nodes_id(ipt,1);
        mask_pml_bd[conn(ielem,igll3)] = true;
    }

    // find pml boundary elemnts
    std::vector<int> pml_bd_elmnts;
    pml_bd_elmnts.reserve(nelmnts);
    for(int ielem = 0; ielem < this->nelmnts; ielem ++){
        if(! this -> is_abs[ielem]) continue;
        int count = 0;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = conn(ielem,igll3);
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
                myfaces.gll_nodes(iface,n) = igll3;
                n += 1;
                if(mask_pml_bd[conn(ielem,igll3)]){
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
        for(int iface = 0; iface < free_surface.nfaces; iface ++){
            int ielem = free_surface.face_ielem[iface];
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                int igll3 = free_surface.gll_nodes(iface,igll2);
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
            int igll3 = myfaces.gll_nodes(ic,igll2);
            is_free = is_free && mask_free_surfaces(ielem,igll3);
        }
        // debug
        is_free = true; // we don't care about free surface, we keep all pml physical boundary

        if(mask_face(ielem_pml,i) && is_free){ // this face is in pml physical boundary and also in free surface
            bdry_pml.face_ielem[n] = ielem;
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                bdry_pml.gll_nodes(n,igll2) = myfaces.gll_nodes(ic,igll2);
                bdry_pml.jacoSFw(n,igll2) = myfaces.jacoSFw(ic,igll2);
            }
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++){
                for(int idim = 0; idim < NDIM; idim++){
                    bdry_pml.norm(n,igll2,idim) = myfaces.norm(ic,igll2,idim);
                }
            }
            n += 1;
        }
    }}

    bdry_pml.nfaces = n;

    // sort
    bdry_pml.sort(elem_counts.data(),elem_offset.data(),(int)MaterialType::SIZE);
}

} // namespace WaveSem3D