#include "generate_mesh/MeshParams.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "mesh/PhysicsType.hpp"

#include "yaml-cpp/yaml.h"

#include <fmt/core.h>
#include <iostream>
#include <fstream>

namespace WaveSem3D {

#ifndef WSEM_USE_QUADRATIC_ELEMENT
static const int HEX_GMSH_TABLE[] = {0,1,3,2,4,5,7,6};
#else 
static const int HEX_GMSH_TABLE[] = {
    // k = 0 (Bottom Plane)
     0,  8,  1,  // j=0
    11, 20,  9,  // j=1
     3, 10,  2,  // j=2

    // k = 1 (Middle Plane)
    16, 22, 17,  // j=0
    25, 26, 23,  // j=1
    19, 24, 18,  // j=2

    // k = 2 (Top Plane)
     4, 12,  5,  // j=0
    15, 21, 13,  // j=1
     7, 14,  6   // j=2
};
#endif


// the external mesh should include :
/**
 1. nelemnts ntypes # of elements  and  # of media type
    2. this -> initialize(nelmnts,ntypes)
    3. read xmesh/ymesh/zmesh shape (nelemnts,8)
    4. read pml region flag is_abs_xmin/xmax is_abs_ymin/ymax is_abs_zmin/zmax  shape(nelmnts)
    5. read material type imaterial_index shape(nelemnts)
        material_type shape (ntypes) =0 for acoustic, = 1 for iso ...
    6. read tomo_files, shape(ntypes)
*/
void MeshParams:: 
read_external_mesh()
{
    auto minmax = [](View<const double, 2> view) {
        double vmin = view(0,0);
        double vmax = view(0,0);
        for(size_t i = 0; i < view.extent(0); ++i) {
            for(size_t j = 0; j < view.extent(1); ++j) {
                vmin = std::min(vmin, view(i,j));
                vmax = std::max(vmax, view(i,j));
            }
        }
        return std::make_pair(vmin, vmax);
    };

    int myrank = mpi::rank();

    // open to read nelments and npts
    std::string filename = "external_mesh.dat";
    std::ifstream fio(filename);
    if(!fio.is_open()) {
        if(myrank == 0) {
            fmt::print("Cannot open external mesh file: {}\n",filename);
        }
        mpi::abort();
    }

    // read no. of elements and points
    int npts;
    fio >> nelmnts >> npts;
    this -> initialize(nelmnts);

    // read points
    std::vector<double> xx(npts), yy(npts), zz(npts);
    for(int i = 0; i < npts; i ++) {
        fio >> xx[i] >> yy[i] >> zz[i];
    }
    
    // read skeleton
    using constants::NCTRLEM;
    ibool_skel.resize(nelmnts * NCTRLEM);
    auto ibool_sk = View(ibool_skel.data(), nelmnts, NCTRLEM);
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        for(int ictrl = 0; ictrl < NCTRLEM; ictrl ++) {
            int ip = HEX_GMSH_TABLE[ictrl];
            fio >> ibool_sk(ielem,ip);
        }
    }

    // copy to xmesh/ymesh/zmesh
    xmesh0.resize(nelmnts * NCTRLEM);
    ymesh0.resize(nelmnts * NCTRLEM);
    zmesh0.resize(nelmnts * NCTRLEM);
    auto xmesh = View(xmesh0.data(), nelmnts, NCTRLEM);
    auto ymesh = View(ymesh0.data(), nelmnts, NCTRLEM);
    auto zmesh = View(zmesh0.data(), nelmnts, NCTRLEM);
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        for(int ictrl = 0; ictrl < NCTRLEM; ictrl ++) {
            int ipt = ibool_sk(ielem,ictrl);
            xmesh0[ielem * NCTRLEM + ictrl] = xx[ipt];
            ymesh0[ielem * NCTRLEM + ictrl] = yy[ipt];
            zmesh0[ielem * NCTRLEM + ictrl] = zz[ipt];

        }
    }
    fio.close();

    // get statistics
    std::tie(XMIN, XMAX) = minmax(xmesh);
    std::tie(YMIN, YMAX) = minmax(ymesh);
    std::tie(ZMIN, ZMAX) = minmax(zmesh);
    if(myrank == 0 ) {
        fmt::print("\nMesh Information:\n");
        fmt::print("xmin = {} xmax = {}\n",XMIN,XMAX);
        fmt::print("ymin = {} ymax = {}\n",YMIN,YMAX);
        fmt::print("zmin = {} zmax = {}\n",ZMIN,ZMAX);
    }
    mpi::barrier_all();

    // read material flags
    filename = "external_material.dat";
    fio.open(filename);
    if(!fio.is_open()) {
        if(myrank == 0) {
            fmt::print("Cannot open external material file: {}\n",filename);
        }
        mpi::abort();
    }
    int nmaterial;
    domain_phy_type.clear();
    fio >> nmaterial;
    for(int i = 0; i < nmaterial; i ++) {
        int matid, type;
        fio >> matid >> type;

        if(matid < 0 || matid >= nmaterial){
            std::string info = "material id " + std::to_string(matid) + " is invalid!\n";
            mpi::abort(info);
        }

        // check type
        if(type < 0 || type > (int)PhysicsType::SIZE){
            std::string info = "material type " + std::to_string(type) + " is invalid!\n";
            mpi::abort(info);
        }
        domain_phy_type[matid] = type;
    }

    // read element material index
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        int matid,dummy;
        fio >> matid >> dummy;

        if(dummy != ielem){
            std::string info = "element index mismatch: " + std::to_string(dummy) + " vs " + std::to_string(ielem) + "!\n";
            mpi::abort(info);
        }

        if(matid < 0 || matid >= nmaterial){
            std::string info = "element " + std::to_string(ielem) + " has invalid material id " + std::to_string(matid) + "!\n";
            mpi::abort(info);
        }
        elem_mat_id[ielem] = matid;
        elem_phy_type[ielem] = domain_phy_type[matid];
    }
    fio.close();

    // read important boundary surfaces
    for(const auto &surface_name: IO::VALID_BC_NAMES) {
        filename = "external_" + surface_name + "_surface.dat";
        if(IO::sys_inquire(filename)) {
            std::vector<std::tuple<int, int>> surface;
            surface.clear();
            fio.open(filename);
            if(fio.is_open()) {
                int nsurface;
                fio >> nsurface;
                for(int i = 0; i < nsurface; i ++) {
                    int ielem, iside;
                    fio >> ielem >> iside;
                    surface.push_back({ielem,iside});
                }
                fio.close();
            }

            if(myrank == 0) {
                fmt::print("find external surface file: {}\n",filename);
                fmt::print("number of faces on this surface = {}\n",surface.size());
            }

            // add this surface to mesh
            surface_map[surface_name] = surface;
        }
    }
    mpi::barrier_all();

    // read PML flags
    filename = "external_abs.dat";
    if(IO::sys_inquire(filename) == false) {
        if(myrank == 0) {
            fmt::print("No external ABS file: {}\n",filename);
            fmt::print("Assuming no ABS region.\n");
        }
        ABS_TYPE = 0;
    }
    else {
        fio.open(filename);
        int nelmnts_abs;
        fio >> ABS_TYPE >> nelmnts_abs;

        for(int ielem = 0; ielem < nelmnts_abs; ielem ++) {
            int iel;
            int flag_xmin,flag_xmax,flag_ymin,flag_ymax,flag_zmin,flag_zmax;
            fio >> iel >> flag_xmin >> flag_xmax 
                >> flag_ymin >> flag_ymax 
                >> flag_zmin >> flag_zmax;
            is_abs_xmin[iel] = (flag_xmin != 0);
            is_abs_xmax[iel] = (flag_xmax != 0);
            is_abs_ymin[iel] = (flag_ymin != 0);
            is_abs_ymax[iel] = (flag_ymax != 0);
            is_abs_zmin[iel] = (flag_zmin != 0);
            is_abs_zmax[iel] = (flag_zmax != 0);

            // overall flag
            is_abs[iel] = is_abs_xmin[iel] || is_abs_xmax[iel] ||
                            is_abs_ymin[iel] || is_abs_ymax[iel] ||
                            is_abs_zmin[iel] || is_abs_zmax[iel];
        }
        fio.close();

        // make sure ABS_TYPE is valid
        if(ABS_TYPE < 1 || ABS_TYPE > 2) {
            if(myrank == 0) {
                fmt::print("Invalid ABS_TYPE = {} from external PML file!\n",ABS_TYPE);
            }
            mpi::abort(); 
        }
        else if(ABS_TYPE == 2) {
            if(myrank == 0) {
                fmt::print("CPML layer elements at each direction:\n"); 
            }
        }
        else {
            if(myrank == 0) {
                fmt::print("Sponge layer elements at each direction:\n"); 
            }
        }
    }

    // rescale mesh if needed
    // open file with yaml 
    YAML::Node config = YAML::LoadFile(IO::MESH_PAR_FILE);
    const auto grid = config["grid"];
    SCALE_LENGTH = grid["scaling_length"].as<double>();
    if(SCALE_LENGTH <= 0.0) {
        double scale_x = 0.5 * (XMAX - XMIN);
        double scale_y = 0.5 * (YMAX - YMIN);
        double scale_z = 0.5 * (ZMAX - ZMIN);

        SCALE_LENGTH = (scale_x + scale_y + scale_z) / 3.0;
    }   
    if (myrank == 0){
        fmt::print("\nSCALE_LENGTH for mesh = {}\n",SCALE_LENGTH);
    }
    for(size_t ielem = 0; ielem < xmesh.extent(0); ++ielem) {
        for(size_t ictrl = 0; ictrl < xmesh.extent(1); ++ictrl) {
            xmesh(ielem, ictrl) /= SCALE_LENGTH;
            ymesh(ielem, ictrl) /= SCALE_LENGTH;
            zmesh(ielem, ictrl) /= SCALE_LENGTH;
        }
    }

    XMIN /= SCALE_LENGTH; XMAX /= SCALE_LENGTH;
    YMIN /= SCALE_LENGTH; YMAX /= SCALE_LENGTH;
    ZMIN /= SCALE_LENGTH; ZMAX /= SCALE_LENGTH;
}

} // namespace WaveSem3D
