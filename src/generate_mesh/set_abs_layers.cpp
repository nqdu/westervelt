#include "generate_mesh/MeshParams.hpp"

#include <fmt/core.h>
#include <iostream>

#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D {
/**
 * @brief compute the distance to the PML inner boundary for cartesian coordinates
 * 
 * @param mesh Mesh class
 * @param prof_x/y/z  distance from one point to PML inner boundary
 * @return dmax: max thickness of PML element
 */
std::array<Real,6> MeshParams::
compute_pml_profiles(
    const Mesh &mesh,View<Real,2> prof_x1,
    View<Real,2> prof_x2,
    View<Real,2> prof_y1,View<Real,2> prof_y2,
    View<Real,2> prof_z1,View<Real,2> prof_z2,
    std::vector<std::tuple<int,int>> &abs_outer_nodes)
{
    // init distance array
    using namespace constants;
    std::array<Real,6> dist = std::array<Real,6> {-1.,-1,-1,-1,-1,-1};
    std::array<double,2> Lx{},Ly{},Lz{};

    auto row_min = [](View<const double, 2> view, int row) {
        double value = view(row, 0);
        for(size_t i = 1; i < view.extent(1); ++i) {
            value = std::min(value, view(row, i));
        }
        return value;
    };
    auto row_max = [](View<const double, 2> view, int row) {
        double value = view(row, 0);
        for(size_t i = 1; i < view.extent(1); ++i) {
            value = std::max(value, view(row, i));
        }
        return value;
    };

    // get mesh coordinates
    auto xmesh = View(xmesh0.data(), nelmnts, NCTRLEM);
    auto ymesh = View(ymesh0.data(), nelmnts, NCTRLEM);
    auto zmesh = View(zmesh0.data(), nelmnts, NCTRLEM);

    // get PML inner boundary
    double pml_x0 = XMIN, pml_x1 = XMAX;
    double pml_y0 = YMIN, pml_y1 = YMAX;
    double pml_z0 = ZMIN, pml_z1 = ZMAX; 
    for (int ielemg = 0; ielemg < nelmnts; ielemg ++){
        if(!is_abs[ielemg]) continue;

        if(is_abs_xmin[ielemg]){
            pml_x0 = std::max(pml_x0, row_max(xmesh, ielemg));
        }

        if(is_abs_xmax[ielemg]){
            pml_x1 = std::min(pml_x1, row_min(xmesh, ielemg));
        }

        if(is_abs_ymin[ielemg]) {
            pml_y0 = std::max(pml_y0, row_max(ymesh, ielemg));
        }

        if(is_abs_ymax[ielemg]){
            pml_y1 = std::min(pml_y1, row_min(ymesh, ielemg));
        }

        if(is_abs_zmin[ielemg]) {
            pml_z0 = std::max(pml_z0, row_max(zmesh, ielemg));
        }

        if(is_abs_zmax[ielemg]) {
            pml_z1 = std::min(pml_z1, row_min(zmesh, ielemg));
        }
    }

    // get PML thickness
    Lx[0] = pml_x0 - XMIN; Ly[0] = pml_y0 - YMIN; Lz[0] = pml_z0 - ZMIN;
    Lx[1] = XMAX - pml_x1; Ly[1] = YMAX - pml_y1; Lz[1] = ZMAX - pml_z1;
    dist = {(Real)Lx[0],(Real)Lx[1],
            (Real)Ly[0],(Real)Ly[1],
            (Real)Lz[0],(Real)Lz[1]};

    // make sure ratio is between [0,1]
    auto setlim =[](double a){
        a = a < 0 ? 0: a;
        a = a > 1 ? 1 : a;
        return a;
    };

    auto h_conn = View(mesh.conn.data(), mesh.nelmnts, NGLLEM);
    auto globcoord = View(mesh.globcoord.data(), mesh.globcoord.size() / NDIM, NDIM);

    // compute profile
    abs_outer_nodes.reserve(mesh.nelmnts_abs * NGLLEM);
    const Real thredx = 1.0e-4, thredy = thredx,thredz = thredx;
    for (int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(!mesh.is_abs[ielem]) continue;
        int ielemg = ielem_index_global[ielem]; // global element index
        int ielem_pml = mesh.g2abs_map[ielem];
        
        if(is_abs_xmin[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = -globcoord(inode,0) + pml_x0;
            prof_x1(ielem_pml,igll3) = setlim(d / Lx[0]);
            if(1 - prof_x1(ielem_pml,igll3) < thredx){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }

        if(is_abs_xmax[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = globcoord(inode,0) - pml_x1;
            prof_x2(ielem_pml,igll3) = setlim(d / Lx[1]);
            if(1 - prof_x2(ielem_pml,igll3) < thredx){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }

        if(is_abs_ymin[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = -globcoord(inode,1) + pml_y0;
            prof_y1(ielem_pml,igll3) = setlim(d / Ly[0]);
            if(1 - prof_y1(ielem_pml,igll3) < thredy){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }

        if(is_abs_ymax[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = globcoord(inode,1) - pml_y1;
            prof_y2(ielem_pml,igll3) = setlim(d / Ly[1]);
            if(1 - prof_y2(ielem_pml,igll3) < thredy){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }

        if(is_abs_zmin[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = -globcoord(inode,2) + pml_z0;
            prof_z1(ielem_pml,igll3) = setlim(d / Lz[0]);
            if(1 - prof_z1(ielem_pml,igll3) < thredz){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }

        if(is_abs_zmax[ielemg])
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            Real d = globcoord(inode,2) - pml_z1;
            prof_z2(ielem_pml,igll3) = setlim(d / Lz[1]);
            if(1 - prof_z2(ielem_pml,igll3) < thredz){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }
    }

    // add all outer nodes (at outer edges) to the list
    for(int ielem = 0; ielem < mesh.nelmnts; ielem ++){
        if(!mesh.is_abs[ielem]) continue;
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++){
            int inode = h_conn(ielem,igll3);
            double x = globcoord(inode,0);
            double y = globcoord(inode,1);
            double z = globcoord(inode,2);
            if(x - XMIN < thredx || XMAX - x < thredx ||
               y - YMIN < thredy || YMAX - y < thredy ||
               z - ZMIN < thredz || ZMAX - z < thredz){
                abs_outer_nodes.push_back({ielem,igll3});
            }
        }
    }

    return dist;
}

/**
 * @brief set PML layers
 * @param mesh Mesh class
 */
void MeshParams::
set_abs_parameters(Mesh &mesh)
{
    int myrank = mpi::rank();
    if(myrank == 0){
        fmt::print("\nSetting Absorbing layers ...\n");
    }

    // get pml local to global index
    int idx = 0;
    mesh.g2abs_map.resize(mesh.nelmnts);
    mesh.abs_map.resize(mesh.nelmnts_abs);
    for(int ielem = 0; ielem < mesh.nelmnts;ielem++) {
        if(mesh.is_abs[ielem]){
            mesh.g2abs_map[ielem] = idx;
            mesh.abs_map[idx] = ielem;
            idx += 1;
        } 
        else{
            mesh.g2abs_map[ielem] = -1;
        }
    }
    
    // first resize all PML arrays
    using constants::NGLLEM;
    std::vector<std::tuple<int,int>> abs_inner_nodes,abs_outer_nodes;
    abs_inner_nodes.reserve(mesh.nelmnts_abs * NGLLEM);

    // compute PML profiles
    std::vector<Real> prof_x1_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    std::vector<Real> prof_x2_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    std::vector<Real> prof_y1_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    std::vector<Real> prof_y2_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    std::vector<Real> prof_z1_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    std::vector<Real> prof_z2_vec(mesh.nelmnts_abs * NGLLEM,0.0);
    auto prof_x1 = View(prof_x1_vec.data(), mesh.nelmnts_abs, NGLLEM);
    auto prof_x2 = View(prof_x2_vec.data(), mesh.nelmnts_abs, NGLLEM);
    auto prof_y1 = View(prof_y1_vec.data(), mesh.nelmnts_abs, NGLLEM);
    auto prof_y2 = View(prof_y2_vec.data(), mesh.nelmnts_abs, NGLLEM);
    auto prof_z1 = View(prof_z1_vec.data(), mesh.nelmnts_abs, NGLLEM);
    auto prof_z2 = View(prof_z2_vec.data(), mesh.nelmnts_abs, NGLLEM);
    std::array<Real,6> 
    dist = this->compute_pml_profiles(mesh,prof_x1,prof_x2,prof_y1,
                                prof_y2,prof_z1,prof_z2,abs_outer_nodes);

    // print some useful debug information
    if(myrank == 0){
        const char *name = "";
        if(mesh.ENABLE_PML) {
            name = "PML";
        }
        if(mesh.ENABLE_SPONGE) {
            name = "Sponge";
        }

        if(ABS_TYPE > 0) {
            
            // scale 
            for(int i = 0; i < 6; i ++){
                dist[i] *= SCALE_LENGTH;
            }

            fmt::print("{} layer max thickness in x = {}\n",name,std::max(dist[0],dist[1]));
            fmt::print("{} layer max thickness in y = {}\n",name,std::max(dist[2],dist[3]));
            fmt::print("{} layer max thickness in z = {}\n",name,std::max(dist[4],dist[5]));

            // scale back
            for(int i = 0; i < 6; i ++){
                dist[i] /= SCALE_LENGTH;
            }
        }
    }
    mpi::barrier_all();


    // # of nodes 
    std::sort(abs_outer_nodes.begin(),abs_outer_nodes.end());
    auto it = std::unique(abs_outer_nodes.begin(),abs_outer_nodes.end());
    abs_outer_nodes.resize(std::distance(abs_outer_nodes.begin(),it));
    mesh.npts_abs_outer = abs_outer_nodes.size();
    mesh.abs_outer_nodes.resize(mesh.npts_abs_outer*2);
    for(int ipt = 0; ipt < mesh.npts_abs_outer; ipt ++){
        mesh.abs_outer_nodes[ipt*2] = std::get<0>(abs_outer_nodes[ipt]);
        mesh.abs_outer_nodes[ipt*2+1] = std::get<1>(abs_outer_nodes[ipt]);
    }

    // preparing boundaries
    if(myrank == 0) fmt::print("\npreparing ABS inner/outer boundaries ...\n");
    mesh.find_abs_inner_nodes();  // preprare ABS inner nodes

    // compute PML/Sponge
    // mesh.abs_damping_x = HostArray<Real, 2>("mesh/abs_damping_x", mesh.nelmnts_abs, NGLLEM);
    // mesh.abs_damping_y = HostArray<Real, 2>("mesh/abs_damping_y", mesh.nelmnts_abs, NGLLEM);
    // mesh.abs_damping_z = HostArray<Real, 2>("mesh/abs_damping_z", mesh.nelmnts_abs, NGLLEM);
    
    // set damping profiles
    for(int ielem = 0; ielem < mesh.nelmnts_abs; ++ielem) {
        for(int igll3 = 0; igll3 < NGLLEM; ++igll3) {
            size_t idx = ielem * NGLLEM + igll3;
            mesh.abs_damping_x[idx] = prof_x1(ielem, igll3) + prof_x2(ielem, igll3);
            mesh.abs_damping_y[idx] = prof_y1(ielem, igll3) + prof_y2(ielem, igll3);
            mesh.abs_damping_z[idx] = prof_z1(ielem, igll3) + prof_z2(ielem, igll3);
        }
    }

    // set max thickness
    mesh.abs_thickness_x = std::max(dist[0],dist[1]);
    mesh.abs_thickness_y = std::max(dist[2],dist[3]);
    mesh.abs_thickness_z = std::max(dist[4],dist[5]);

    if(mesh.ENABLE_PML) {
        // prepare pml physical boundary
        mesh.prepare_pml_physical_bdry();
        if(myrank == 0) fmt::print("\npreparing PML physical boundary ...\n");
    }

    // // now compute all arrays in PML/Sponge
    // Real alpha_max = PML_MAIN_FREQ * M_PI;
    // if(mesh.ENABLE_PML) {
    //     // pml_alpha
    //     dx = prof_x1 + prof_x2;
    //     dy = prof_y1 + prof_y2;
    //     dz = prof_z1 + prof_z2;
    //     mesh.pml_alpha_x = 1. - dx;  
    //     mesh.pml_alpha_y = 1. - dy; 
    //     mesh.pml_alpha_z = 1. - dz;
    //     mesh.pml_alpha_x *= alpha_max * 0.99; // make sure alpha_x/y/z are slightly different
    //     mesh.pml_alpha_y *= alpha_max * 1.0;
    //     mesh.pml_alpha_z *= alpha_max * 1.01;

    //     // compute pml_kappa_i
    //     mesh.pml_kappa_x = K0 + K1 * dx; mesh.pml_kappa_y = K0 + K1 * dy;
    //     mesh.pml_kappa_z = K0 + K1 * dz;

    //     // compute d_i
    //     Real dmax_x = std::max(dist[0],dist[1]);
    //     Real dmax_y = std::max(dist[2],dist[3]);
    //     Real dmax_z = std::max(dist[4],dist[5]);
    //     const Real d0 = -(PML_ORDER + 1.) * cpmax * 0.5 * std::log(0.001);
    //     dx = d0 / dmax_x * dx.pow((Real)PML_ORDER);
    //     dy = d0 / dmax_y * dy.pow((Real)PML_ORDER); 
    //     dz = d0 / dmax_z * dz.pow((Real)PML_ORDER);
    //     mesh.pml_beta_x = mesh.pml_alpha_x + dx / mesh.pml_kappa_x;
    //     mesh.pml_beta_y = mesh.pml_alpha_y + dy / mesh.pml_kappa_y;
    //     mesh.pml_beta_z = mesh.pml_alpha_z + dz / mesh.pml_kappa_z;

    //     // pml physical
    //     mesh.prepare_pml_physical_bdry();
    // }
    
    // if(mesh.ENABLE_SPONGE) {
    //     // taper prof_x/y/z
    //     dx = alpha_max * (prof_x1 + prof_x2).pow((Real)PML_ORDER);
    //     dy = alpha_max * (prof_y1 + prof_y2).pow((Real)PML_ORDER);
    //     dz = alpha_max * (prof_z1 + prof_z2).pow((Real)PML_ORDER);
    //     rmat2 t = dx + dy + dz;
    //     dx *= 2.0 / (1. + t / alpha_max);
    //     dy *= 2.0 / (1. + t / alpha_max);
    //     dz *= 2.0 / (1. + t / alpha_max);
    //     t = dx + dy + dz;
    //     mesh.sponge_taper = (-0.1 * t * t).exp();
    // }

    mpi::barrier_all();
}

}