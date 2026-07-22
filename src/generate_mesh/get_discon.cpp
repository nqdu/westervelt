#include "generate_mesh/MeshParams.hpp"
#include "generate_mesh/metis_interface.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "mesh/MaterialType.hpp"
#include "mesh/mesh_utils.hpp"
#include "constants.hpp"

#include <fmt/core.h>

namespace WaveSem3D {

/**
 * @brief get contact faces for element 1 and 2
 * @param ielem1/2 element index for each element
 * @param ibool_skel skeleton global index 
 * @param x/y/z contact face min and max index (gll) x/y/z, shape(2)
 */
static void
get_contact_faces(int ielem1,int ielem2,View<const int,2> ibool_skel,
                  int *x1, int *y1, int *z1,
                  int *x2, int *y2, int *z2)
{
    using namespace constants;
    const int n3 = NCTRL * NCTRL * NCTRL, n2 = NCTRL * NCTRL;

    // initialize x/y/z
    x1[0] = n2; x1[1] = -1; x2[0] = n2; x2[1] = -1;
    y1[0] = n2; y1[1] = -1; y2[0] = n2; y2[1] = -1;
    z1[0] = n2; z1[1] = -1; z2[0] = n2; z2[1] = -1;

    // loop every anchor points to find the 
    for(int ipt1 = 0; ipt1 < n3; ipt1 ++) {
        int inode1 = ibool_skel(ielem1,ipt1);
        for(int ipt2 = 0; ipt2 < n3; ipt2 ++) {
            int inode2 = ibool_skel(ielem2,ipt2);
            if(inode1 == inode2){
                // in ielem_1
                int iz = ipt1 / (NCTRL * NCTRL);
                int ixy = ipt1 % (NCTRL * NCTRL);
                int iy = ixy / NCTRL;
                int ix = ixy % NCTRL;
                x1[0] = std::min(ix,x1[0]);
                x1[1] = std::max(ix,x1[1]);
                y1[0] = std::min(iy,y1[0]);
                y1[1] = std::max(iy,y1[1]);
                z1[0] = std::min(iz,z1[0]);
                z1[1] = std::max(iz,z1[1]);

                // in ielem_2
                iz = ipt2 / (NCTRL * NCTRL);
                ixy = ipt2 % (NCTRL * NCTRL);
                iy = ixy / NCTRL;
                ix = ixy % NCTRL;
                x2[0] = std::min(ix,x2[0]);
                x2[1] = std::max(ix,x2[1]);
                y2[0] = std::min(iy,y2[0]);
                y2[1] = std::max(iy,y2[1]);
                z2[0] = std::min(iz,z2[0]);
                z2[1] = std::max(iz,z2[1]);
                break;
            }
        }
    }

    // return to min and max gll index
    for(int i = 0; i < 2; i ++){
        x1[i] =  (x1[i] == NCTRL-1) ? NGLLX -1 : 0;
        y1[i] =  (y1[i] == NCTRL-1) ? NGLLY -1 : 0;
        z1[i] =  (z1[i] == NCTRL-1) ? NGLLZ -1 : 0;
        x2[i] =  (x2[i] == NCTRL-1) ? NGLLX -1 : 0;
        y2[i] =  (y2[i] == NCTRL-1) ? NGLLY -1 : 0;
        z2[i] =  (z2[i] == NCTRL-1) ? NGLLZ -1 : 0;
    }
}

/**
 * @brief get all discontinuities based on imaterial_index
 * @param mesh 
 */
void MeshParams::  
get_coupling_surfaces(Mesh &mesh) const
{

   // mpi 
    int myrank = mpi::rank();
    if(myrank == 0){
        fmt::print("\ngetting discontinuities and coupling surfaces ...\n");
    }
    using namespace constants;

    // first determine how many discons in the media
    int nmat_ids = material_types.size();
    if(nmat_ids == 1) return;

    // physics names
    const std::vector<std::string> &phy_names = IO::PHYSICS_NAMES;
    if(phy_names.size() != (size_t)MaterialType::SIZE) {
        mpi::abort(fmt::format("phy_names.size() != MaterialType::SIZE: {} {}\n",
                    phy_names.size(),(size_t)MaterialType::SIZE));
    }

    // loop all discon elements to find the number of ac_el and el_el faces
    int nphys = (int)MaterialType::SIZE;
    std::vector<std::vector<std::tuple<int,int>>> coupl_elms(nphys * (nphys+1)/2);
    int ns = static_cast<int>(discon_elems.extent(0));
    for(int i = 0; i < ns; i ++) {
        int ielem1 = discon_elems(i,0);
        int ielem2 = discon_elems(i,1);
        if(eparts[ielem1]!= eparts[ielem2]){
            mpi::abort(fmt::format("not in the same rank: {} {} {} {}\n",
                        ielem1, ielem2, eparts[ielem1], eparts[ielem2]));
        }

        // only count the discon faces in this proc
        int irank = eparts[ielem1];
        if(irank != myrank) continue;

        // get the material type for each element
        int itype1 = elem_mat_type[ielem1];
        int itype2 = elem_mat_type[ielem2];
        if(itype1 > itype2) {
            std::swap(itype1,itype2);
            std::swap(ielem1,ielem2);
        }
        int idx = itype1 * nphys - itype1 * (itype1 - 1) / 2 + (itype2 - itype1);
        coupl_elms[idx].push_back(std::make_tuple(ielem1,ielem2));
    }

    auto INDEX2GLL = [](int k, int j, int i){
        return k * constants::NGLLY * constants::NGLLX + j * constants::NGLLX + i;
    };

    // now we have the number of discon faces for each proc
    // add coupling surfaces for mpi_sum(nfaces[idx]) > 0
    for(int iphy1 = 0; iphy1 < nphys; iphy1 ++) {
    for(int iphy2 = iphy1; iphy2 < nphys; iphy2 ++) {
        int idx = iphy1 * nphys - iphy1 * (iphy1 - 1) / 2 + (iphy2 - iphy1);
        int nfaces = coupl_elms[idx].size();
        int nfaces_all = 0;
        mpi::allreduce(&nfaces,&nfaces_all,1,MPI_SUM);
        if(nfaces_all == 0) continue;

        // add coupling surface for this type
        std::string name1 = phy_names[iphy1];
        std::string name2 = phy_names[iphy2];
        if(myrank == 0) {
            fmt::print("preparing coupling surface for {}-{}, {} faces\n",name1,name2,nfaces_all);
        }

        // get boundary from coupling_surfaces
        const std::string name = name1 + "_" + name2;
        mesh.coupling_surfaces.insert({name,CouplingFaces()});
        auto &bdry = mesh.coupling_surfaces[name];
        bdry.initialize(nfaces);
        CouplingFaces *discon = &bdry;

        // loop around the faces to get the gll index and element index for each face
        for(int iface = 0; iface < nfaces; iface ++) {
            int ielemg1 = std::get<0>(coupl_elms[idx][iface]);
            int ielemg2 = std::get<1>(coupl_elms[idx][iface]);
            
            // find contact faces/ielem/igll3 
            int ix1[2],iy1[2],iz1[2];
            int ix2[2],iy2[2],iz2[2];
            get_contact_faces(ielemg1,ielemg2,ibool_skel,
                             ix1,iy1,iz1,ix2,iy2,iz2);

            // save in mesh for ielem_1
            auto locit = std::find(ielem_index_global.begin(),
                                ielem_index_global.end(),ielemg1);
            int ielem_in = locit - ielem_index_global.begin();
            discon->face_ielem1[iface] = ielem_in;
            int n1{};
            for(int k = iz1[0]; k <= iz1[1]; k ++){
            for(int j = iy1[0]; j <= iy1[1]; j ++){
            for(int i = ix1[0]; i <= ix1[1]; i ++){
                discon->gll_nodes1(iface,n1) = INDEX2GLL(k,j,i);
                n1 += 1;
            }}}
            if(n1 != NGLLSF) {
                mpi::abort(fmt::format(
                    "coupling surface {}: side-1 face has {} GLL nodes, expected {} "
                    "(iface={}, ielemg1={})\n", name, n1, NGLLSF, iface, ielemg1));
            }

            locit = std::find(ielem_index_global.begin(),
                              ielem_index_global.end(),ielemg2);
            int ielem_out = locit - ielem_index_global.begin();
            discon->face_ielem2[iface] = ielem_out;

            // Collect the side-2 face nodes in element-2's own local order, then
            // reorder them so gll_nodes2(iface,igll2) is the SAME physical point as
            // gll_nodes1(iface,igll2). Two GLL nodes coincide iff they share a global
            // (assembled) dof: conn merges coincident GLL points (see
            // get_mesh_structrue -> get_unique), so equal conn index is an exact
            // same-point test. The abort below is the sanity check that the interface
            // is conforming and its nodes were actually assembled together.
            int cand2[NGLLSF]; int ncand = 0;
            for(int k = iz2[0]; k <= iz2[1]; k ++){
            for(int j = iy2[0]; j <= iy2[1]; j ++){
            for(int i = ix2[0]; i <= ix2[1]; i ++){
                cand2[ncand] = INDEX2GLL(k,j,i);
                ncand += 1;
            }}}
            if(ncand != NGLLSF) {
                mpi::abort(fmt::format(
                    "coupling surface {}: side-2 face has {} GLL nodes, expected {} "
                    "(iface={}, ielemg2={})\n", name, ncand, NGLLSF, iface, ielemg2));
            }

            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                int ig1 = mesh.conn(ielem_in, discon->gll_nodes1(iface,igll2));
                int match = -1;
                for(int c = 0; c < ncand; c ++) {
                    if(mesh.conn(ielem_out, cand2[c]) == ig1) { match = cand2[c]; break; }
                }
                if(match < 0) {
                    mpi::abort(fmt::format(
                        "coupling surface {}: side-1 and side-2 GLL nodes do not share a "
                        "global dof at iface={}, igll2={} (ielemg1={}, ielemg2={}); the "
                        "interface is non-conforming or its nodes were not assembled.\n",
                        name, iface, igll2, ielemg1, ielemg2));
                }
                discon->gll_nodes2(iface,igll2) = match;
            }
        }

        // compute jacobian and normal vector for each face
        mesh.compute_jacobianSF(
            discon->nfaces,
            discon->face_ielem1,
            discon->gll_nodes1,
            discon->jacoSFw,
            discon->norm
        );
    }}

    // // get #of discon faces
    // int nfaces_ac_el = 0,nfaces_el_el = 0;
    // std::vector<int> face_ac_el, face_el_el;
    // std::vector<int> rank_ac_el, rank_el_el;
    // const int FLUID = (int)MaterialType::FLUID;
    // if(myrank == 0){
    //     // find how many faces for ac/el and el/el
    //     int nfaces = static_cast<int>(discon_elems.extent(0));
    //     for(int i = 0; i < nfaces; i ++) {
    //         int ielem1 = discon_elems(i,0);
    //         int ielem2 = discon_elems(i,1);
    //         if(eparts[ielem1]!= eparts[ielem2]){
    //             mpi::abort(fmt::format("not in the same rank: {} {} {} {}\n",
    //                         ielem1, ielem2, eparts[ielem1], eparts[ielem2]));
    //         }
    //         int itype1 = elem_mat_type[ielem1];
    //         int itype2 = elem_mat_type[ielem2];

    //         // make sure itype1 is always acoustic
    //         if(itype1 != FLUID && itype2 == FLUID){ 
    //             std::swap(itype2,itype1);
    //         }

    //         // count nfaces_ac_el and nfaces_el_el
    //         if(itype1 == FLUID && itype2 != FLUID){
    //             nfaces_ac_el += 1;
    //         }
    //         else{
    //             nfaces_el_el += 1;
    //         }
    //     }

    //     // resize
    //     face_ac_el.resize(nfaces_ac_el * 2);
    //     face_el_el.resize(nfaces_el_el * 2);
    //     rank_ac_el.resize(nfaces_ac_el);
    //     rank_el_el.resize(nfaces_el_el);

    //     // loop again to find all elements
    //     int n1 = 0,n2 = 0;
    //     for(int i = 0; i < nfaces; i ++) {
    //         int ielem1 = discon_elems(i,0);
    //         int ielem2 = discon_elems(i,1);
    //         int itype1 = elem_mat_type[ielem1];
    //         int itype2 = elem_mat_type[ielem2];
            

    //         // make sure itype1 is always acoustic
    //         if(itype1 != FLUID && itype2 == FLUID){ 
    //             std::swap(itype2,itype1);
    //             std::swap(ielem1,ielem2);
    //         }

    //         // count nfaces_ac_el and nfaces_el_el
    //         if(itype1 == FLUID && itype2 != FLUID){
    //             face_ac_el[n1*2] = ielem1;
    //             face_ac_el[n1*2+1] = ielem2;
    //             rank_ac_el[n1] = eparts[ielem1];
    //             n1 += 1;
    //         }
    //         else{
    //             face_el_el[n2*2] = ielem1;
    //             face_el_el[n2*2+1] = ielem2;
    //             rank_el_el[n2] = eparts[ielem1];
    //             n2 += 1;
    //         }
    //     }
        
    // }

    // // send arrays to other procs if required
    // mpi::bcast_from_root(mpi::GLOB_COMM,nfaces_ac_el,nfaces_el_el);
    // if(myrank !=0){
    //     face_ac_el.resize(nfaces_ac_el * 2);
    //     face_el_el.resize(nfaces_el_el * 2);
    //     rank_ac_el.resize(nfaces_ac_el);
    //     rank_el_el.resize(nfaces_el_el);
    // }
    // mpi::bcast(face_ac_el.data(),static_cast<int>(face_ac_el.size()),0);
    // mpi::bcast(face_el_el.data(),static_cast<int>(face_el_el.size()),0);
    // mpi::bcast(rank_ac_el.data(),static_cast<int>(rank_ac_el.size()),0);
    // mpi::bcast(rank_el_el.data(),static_cast<int>(rank_el_el.size()),0);
    // if(myrank == 0){
    //     fmt::print("# of elemnts for ac_el el_el {}  {}\n",nfaces_ac_el,nfaces_el_el);
    // }
    // // now determine # of faces in each proc
    // int nf_ae_loc = 0;
    // int nf_ee_loc = 0;
    // for(size_t i = 0; i < rank_ac_el.size(); ++i) {
    //     nf_ae_loc += (rank_ac_el[i] == myrank) ? 1 : 0;
    // }
    // for(size_t i = 0; i < rank_el_el.size(); ++i) {
    //     nf_ee_loc += (rank_el_el[i] == myrank) ? 1 : 0;
    // }
    // auto &bdry_ac_el = mesh.coupling_surfaces[static_cast<size_t>(CouplingSurfaceType::AC_EL)];
    // auto &bdry_el_el = mesh.coupling_surfaces[static_cast<size_t>(CouplingSurfaceType::EL_EL)];
    // bdry_ac_el.initialize(nf_ae_loc);
    // bdry_el_el.initialize(nf_ee_loc);



    // // loop around boundary (ac/el and el/el) elements
    // for(int istage = 0; istage < 2; istage ++ ){
    //     CouplingFaces *discon;
    //     const int *myface,*rank_type;
    //     int nfaces{};
    //     if(istage == 0){
    //         discon = &bdry_ac_el;
    //         myface = face_ac_el.data();
    //         nfaces = nfaces_ac_el;
    //         rank_type = rank_ac_el.data();
    //     }
    //     else{
    //         discon = &bdry_el_el;
    //         myface = face_el_el.data();
    //         nfaces = nfaces_el_el;
    //         rank_type = rank_el_el.data();
    //     }
    //     int n = 0;
    //     for(int iface = 0; iface < nfaces; iface ++){
    //         if(rank_type[iface] != myrank) continue;
    //         int ielemg1 = myface[iface*2];
    //         int ielemg2 = myface[iface*2+1];
            
    //         // find contact faces/ielem/igll3 
    //         int ix1[2],iy1[2],iz1[2];
    //         int ix2[2],iy2[2],iz2[2];
    //         get_contact_faces(ielemg1,ielemg2,ibool_skel,
    //                          ix1,iy1,iz1,ix2,iy2,iz2);

    //         // save in mesh for ielem_1
    //         auto locit = std::find(ielem_index_global.begin(),
    //                             ielem_index_global.end(),ielemg1);
    //         int ielem_in = locit - ielem_index_global.begin();
    //         discon->face_ielem1[n] = ielem_in;
    //         int n1{};
    //         for(int k = iz1[0]; k <= iz1[1]; k ++){
    //         for(int j = iy1[0]; j <= iy1[1]; j ++){
    //         for(int i = ix1[0]; i <= ix1[1]; i ++){
    //             discon->gll_nodes1(n,n1) = INDEX2GLL(k,j,i);
    //             n1 += 1;
    //         }}}

    //         locit = std::find(ielem_index_global.begin(),
    //                           ielem_index_global.end(),ielemg2);
    //         int ielem_out = locit - ielem_index_global.begin();
    //         discon->face_ielem2[n] = ielem_out;
    //         n1 = 0;
    //         for(int k = iz2[0]; k <= iz2[1]; k ++){
    //         for(int j = iy2[0]; j <= iy2[1]; j ++){
    //         for(int i = ix2[0]; i <= ix2[1]; i ++){
    //             discon->gll_nodes2(n,n1) = INDEX2GLL(k,j,i);
    //             n1 += 1;
    //         }}}
            
    //         // counter 
    //         n += 1;
    //     }

    //     // compute jacobians
    //     mesh.compute_jacobianSF(discon->nfaces,discon->face_ielem1,discon->gll_nodes1,
    //                 discon->jacoSFw,discon->norm);

    //     discon = nullptr; // avoid misuse in next stage
    // }

    mpi::barrier_all();
}

/**
 * @brief get surface from (ielem,iside) to (GLL nodes)
 * @param mesh Mesh class
 */
void MeshParams::
get_boundary_surfaces(Mesh &mesh) const
{
    using namespace constants;
    int myrank = mpi::rank();

    if(myrank == 0){
        fmt::print("\ncreating boundary surfaces ...\n");
    }

    // loop all the surfaces and add it to mesh
    for(auto &it : surface_map) {
        auto key = it.first;
        auto &usr_sf = it.second;

        // find local faces 
        int num_sfs = static_cast<int>(usr_sf.size());
        int num_sfs_loc = 0;
        for(int iface = 0; iface < num_sfs; iface ++){
            int ielemg = std::get<0>(usr_sf[iface]);
            if(eparts[ielemg] == myrank){
                num_sfs_loc += 1;
            }
        }

        // get no. of surface in total
        int num_sfs_all = 0;
        mpi::allreduce(&num_sfs_loc,&num_sfs_all,1,MPI_SUM);
        if(num_sfs_all == 0) continue;
        
        mesh.boundary_surfaces.insert({key, BoundaryFaces{}});
        auto &bdry_sf = mesh.boundary_surfaces[key];

        bdry_sf.initialize(num_sfs_loc);


        if(myrank == 0){
            fmt::print("processing boundary surface {} with {} faces\n",key,num_sfs_all);
        }

        // add surfaces
        int iface = 0;
        for(int iface1 = 0; iface1 < num_sfs; iface1 ++){
            const auto &t = usr_sf[iface1];
            int ielemg = std::get<0>(t);
            int iside = std::get<1>(t);
            if(eparts[ielemg] != myrank) continue;

            // make sure this element is in current rank
            auto locit = std::find(ielem_index_global.begin(),
                                ielem_index_global.end(),ielemg);
            int ielem = locit - ielem_index_global.begin();
            bdry_sf.face_ielem[iface] = ielem;

            // get center IGLL3
            int zid[2],yid[2],xid[2];
            detail::find_surface_index_ranges(iside,xid,yid,zid,false);
            int igll2 = 0;
            for(int iz = zid[0]; iz <= zid[1]; iz ++ ) {
            for(int iy = yid[0]; iy <= yid[1]; iy ++ ) {
            for(int ix = xid[0]; ix <= xid[1]; ix ++) {
                int igll3 = iz * NGLLSF + iy * NGLLX + ix;
                bdry_sf.gll_nodes(iface,igll2) = igll3;
                igll2 += 1;
            }}}
            iface += 1;
        }

        // compute jacobian2D
        mesh.compute_jacobianSF(
            num_sfs_loc,
            bdry_sf.face_ielem,
            bdry_sf.gll_nodes,
            bdry_sf.jacoSFw,
            bdry_sf.norm
        );

        // sort boundary surfaces
        bdry_sf.sort(mesh.elem_counts.data(),mesh.elem_offset.data(),(int)MaterialType::SIZE);
    }

    mpi::barrier_all();
}

} //end WaveSem3D
