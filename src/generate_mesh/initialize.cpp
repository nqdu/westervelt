#include "generate_mesh/MeshParams.hpp"
#include "share/mpi/mpi.hpp"
#include "share/misc/transform.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "mesh/mesh_utils.hpp"
#include "mesh/MaterialType.hpp"

#include <fmt/format.h>
#include <yaml-cpp/yaml.h>

#include <fstream>
#include <set>

namespace WaveSem3D {

static int 
find_face_side(int iz,int iy,int ix,int ilayer,int ielem,int nelemx,
                    int nelemy,int nlayers,int nz,
                    const std::array<int, 6> &NESIDE)
{
    using namespace constants;
    int iface = -1;

    // x side
    if(NESIDE[0] == 0 && ix == 0) iface = 0;
    if(NESIDE[1] == 0 && ix == nelemx - 1) iface = 1;
    if(NESIDE[2] == 0 && iy == 0) iface = 2;
    if(NESIDE[3] == 0 && iy == nelemy - 1) iface = 3;
    if(NESIDE[4] == 0 && ilayer == 0 && iz == 0) iface = 4;
    if(NESIDE[5] == 0 && ilayer == nlayers - 1 && iz == nz-1) iface = 5;

    return iface;
}

void MeshParams::
read_interfaces_and_init_()
{
    int myrank = mpi::rank();
    auto config = YAML::LoadFile(IO::MESH_PAR_FILE);

    // add interface for the bottom line
    {
        Interface intf; 
        intf.set_boundary(XMIN,XMAX,YMIN,YMAX,2,2);
        intf.set_constant_z(ZMIN);
        interfaces.push_back(intf);
    }
    // get each interface
    const auto &layers = config["layers"];
    bool use_dblayer = layers["enable_doubling"].as<bool>();
    int nlayers = layers["list"].size();
    this->use_doubling_layer = (use_dblayer) && (nlayers > 1);
    if(myrank == 0){
        fmt::print("\nreading interfaces ...\n");
        fmt::print("# of interfaces = {}\n",nlayers);
        if(this->use_doubling_layer){
            fmt::print("doubling layers are enabled\n");
        }
    }
    nelemz_per_layer.resize(nlayers);
    for(int ii = 0; ii < nlayers; ii++){
        const auto &layer = layers["list"][ii];
        std::string interf_path = layer["interface_file"].as<std::string>();
        nelemz_per_layer[ii] = layer["nz"].as<int>();

        // read interface from file
        Interface intf(interf_path);
        interfaces.push_back(intf);

        // print min/max of this interface
        if(myrank == 0){
            Real zmin = 1.0e10, zmax = -1.0e10;
            for(int iy = 0; iy < intf.ny; iy++){
            for(int ix = 0; ix < intf.nx; ix++){
                Real z = intf.zctrol[iy*intf.nx + ix];
                zmin = std::min(zmin,z);
                zmax = std::max(zmax,z);
            }}
            fmt::print("\ninterface {}\n", ii );
            fmt::print("    file = {}\n", interf_path);
            fmt::print("    nx = {}, ny = {},\n", intf.nx,intf.ny);
            fmt::print("    no. of elements in this layer = {}\n", nelemz_per_layer[ii]);
            fmt::print("    min/max height zmin = {}, zmax = {}\n", zmin,zmax);
        }
    }

    // get # of elements for all 
    std::vector<int> dble_elem_index;
    int nspec = 0;
    int nelemz = 0;
    if(use_doubling_layer) {
        for (int i = 0; i < nlayers; i ++) {
            int idx = nelemz_per_layer[i] - 2;
           dble_elem_index.push_back(idx);
           nspec += dble_elem_index[i] * nelemx * nelemy; // not accurate
        }
    }
    else{
        for (int i = 0; i < nlayers; i ++) nelemz += nelemz_per_layer[i];
        nspec = nelemx * nelemy * nelemz;
    }

    // initialize mesh parameters
    this -> initialize(nspec);
}

void MeshParams::
create_coordinates_()
{
    // not implemented yet
    int myrank = mpi::rank();
    using constants::NCTRL;

    if(myrank == 0) fmt::print("\ncomputing skeleton coordinates ...\n");

    // double layer is not implemented yet
    if(use_doubling_layer) {
        if(myrank == 0) {
            fmt::print("Doubling layer is not implemented yet, please set use_doubling_layer to false.\n");
        }
        mpi::abort();
    }

    int nlayers = interfaces.size() - 1;

    // allocate space for x/y and top bottom interface
    std::vector<double> x1D_vec(nelemx * NCTRL);
    std::vector<double> y1D_vec(nelemy * NCTRL);
    auto x1D = View(x1D_vec.data(), nelemx, NCTRL);
    auto y1D = View(y1D_vec.data(), nelemy, NCTRL);
    double dy = (YMAX - YMIN) / nelemy;
    double dx = (XMAX - XMIN) / nelemx;
    for(int iy = 0; iy < nelemy; iy++){
    for(int i = 0; i < NCTRL; i ++) {
        y1D(iy,i) = YMIN + iy * dy + dy / (NCTRL-1) * i;
    }}
    for(int ix = 0; ix < nelemx; ix++){
    for(int i = 0; i < NCTRL; i ++) {
        x1D(ix,i) = XMIN + ix * dx + dx / (NCTRL-1) * i;
    }}
    
    // get z 
    int icount = 0;
    for(int ilayer = 0; ilayer < nlayers; ilayer++){
        int nz = nelemz_per_layer[ilayer];
        // get top and bottom z coordinates
        std::vector<double> ztop_vec(nelemy * nelemx * NCTRL * NCTRL);
        std::vector<double> zbot_vec(nelemy * nelemx * NCTRL * NCTRL);
        auto ztop = View(ztop_vec.data(), nelemy * nelemx, NCTRL * NCTRL);
        auto zbot = View(zbot_vec.data(), nelemy * nelemx, NCTRL * NCTRL);
        for(int iy = 0; iy < nelemy; iy ++){
        for(int ix = 0; ix < nelemx; ix++){
        for(int j = 0; j < NCTRL; j ++) {
        for(int i = 0; i < NCTRL; i++)  {
            int idx = j * NCTRL + i;
            interfaces[ilayer].interpolate(&x1D(ix,i),&y1D(iy,j),
                                            &zbot(iy*nelemx+ix,idx),1);
            interfaces[ilayer+1].interpolate(&x1D(ix,i),&y1D(iy,j),
                                            &ztop(iy*nelemx+ix,idx),1);
        }}}}
        
        // compute coodinates/material flag
        for(int iz = 0; iz < nz; iz++){
        for(int iy = 0; iy < nelemy; iy++){
        for(int ix = 0; ix < nelemx; ix++){
            int idx = icount + iz * nelemy * nelemx + iy * nelemx + ix;

            // x y coordinates
            for(int k = 0; k < NCTRL; k ++) {
            for(int j = 0; j < NCTRL; j ++) {
            for(int i = 0; i < NCTRL; i++)  {
                int idx2 = j * NCTRL + i;
                int idx3 = k * NCTRL * NCTRL + idx2;
                xmesh(idx,idx3) = x1D(ix,i);
                ymesh(idx,idx3) = y1D(iy,j);
                double dz = (ztop(iy*nelemx+ix,idx2) - zbot(iy*nelemx+ix,idx2)) /nz;
                zmesh(idx,idx3) = zbot(iy*nelemx+ix,idx2) + iz * dz + dz / (NCTRL-1) * k;

                // force case k == NCTRL - 1 zmesh = ztop
                //if(k == NCTRL - 1) zmesh(idx,idx3) = ztop(iy*nelemx+ix,idx2);
            }}}
        }}}

        icount += nelemx * nelemy * nz;
    }

    // get zmax
    using constants::NCTRLEM;
    ZMAX = zmesh(0,0);
    for(int ielem = 0; ielem < nelmnts; ++ielem) {
        for(int ictrl = 0; ictrl < NCTRLEM; ++ictrl) {
            ZMAX = std::max(ZMAX, zmesh(ielem, ictrl));
        }
    }


    // get scale of length if requested
    if(SCALE_LENGTH <= 0.0) {
        double scale_x = 0.5 * (XMAX - XMIN);
        double scale_y = 0.5 * (YMAX - YMIN);
        double scale_z = 0.5 * (ZMAX - ZMIN);

        SCALE_LENGTH = (scale_x + scale_y + scale_z) / 3.0;
    }
    if (myrank == 0){
        fmt::print("\nSCALE_LENGTH for mesh = {}\n",SCALE_LENGTH);
    }

    // scale all parameters
    for(int ielem = 0; ielem < nelmnts; ++ielem) {
        for(int ictrl = 0; ictrl < NCTRLEM; ++ictrl) {
            xmesh(ielem, ictrl) /= SCALE_LENGTH;
            ymesh(ielem, ictrl) /= SCALE_LENGTH;
            zmesh(ielem, ictrl) /= SCALE_LENGTH;
        }
    }
    XMIN /= SCALE_LENGTH; XMAX /= SCALE_LENGTH;
    YMIN /= SCALE_LENGTH; YMAX /= SCALE_LENGTH;
    ZMIN /= SCALE_LENGTH; ZMAX /= SCALE_LENGTH;

}

void MeshParams::
find_abs_elements_()
{
    using namespace constants;
    int myrank = mpi::rank();
    if(use_doubling_layer) {
        // not implemented yet
        if(myrank == 0) {
            fmt::print("abs elements in doubling layer is not implemented yet\n");
        }
        mpi::abort();
    }


    auto config = YAML::LoadFile(IO::MESH_PAR_FILE);

    // read ABC information
    const auto &bdry = config["boundaries"];
    if(myrank == 0) fmt::print("\nreading CPML/Sponge information ...\n");
    std::string abc_type = bdry["abc_type"].as<std::string>();
    if(abc_type == "PML") {
        ABS_TYPE = 2;
    }
    else if(abc_type == "Sponge") {
        ABS_TYPE = 1;
    }
    else {
        ABS_TYPE = 0;
    }
    NESIDE[0] = bdry["abs_thickness"]["x"][0].as<int>();
    NESIDE[1] = bdry["abs_thickness"]["x"][1].as<int>();
    NESIDE[2] = bdry["abs_thickness"]["y"][0].as<int>();
    NESIDE[3] = bdry["abs_thickness"]["y"][1].as<int>();
    NESIDE[4] = bdry["abs_thickness"]["z"][0].as<int>();
    NESIDE[5] = bdry["abs_thickness"]["z"][1].as<int>();
    if(myrank == 0){
        if(ABS_TYPE == 2) {
            fmt::print("CPML layer elements at each direction:\n"); 
        }
        else if(ABS_TYPE == 1) {
            fmt::print("Sponge layer elements at each direction:\n"); 
        }
        else {
            fmt::print("absorbing layers are disabled!\n");
        }

        if(ABS_TYPE) {
            fmt::print("xmin side = {}, xmax side = {}\n",NESIDE[0],NESIDE[1]);
            fmt::print("ymin side = {}, ymax side = {}\n",NESIDE[2],NESIDE[3]);
            fmt::print("zmin side = {}, zmax side = {}\n",NESIDE[4],NESIDE[5]);
        }
    }

    int icount = 0;
    int izcount = 0;
    int nelemz = nelmnts / (nelemx * nelemy);
    int nlayers = interfaces.size() - 1;
    for(int ilayer = 0; ilayer < nlayers; ilayer ++){
        int nz = nelemz_per_layer[ilayer];
        for(int iz = 0; iz < nz; iz ++) {
        for(int iy = 0; iy < nelemy; iy ++) {
        for(int ix = 0; ix < nelemx; ix ++) {
            int ielem = icount + iz * nelemy * nelemx + iy * nelemx + ix;
            int iz1 = iz + izcount;
            if(ix < NESIDE[0] || ix >= nelemx - NESIDE[1] ||
                iy < NESIDE[2] || iy >= nelemy - NESIDE[3] || 
                iz1 < NESIDE[4] || iz1 >= nelemz - NESIDE[5]) {
                is_abs[ielem] = true;
                if(ix < NESIDE[0]) is_abs_xmin[ielem] = true;
                if(ix >= nelemx - NESIDE[1]) is_abs_xmax[ielem] = true;
                if(iy < NESIDE[2]) is_abs_ymin[ielem] = true;
                if(iy >= nelemy - NESIDE[3]) is_abs_ymax[ielem] = true;
                if(iz1 < NESIDE[4]) is_abs_zmin[ielem] = true;
                if(iz1 >= nelemz - NESIDE[5]) is_abs_zmax[ielem] = true;
            }
        }}}
        izcount += nz;
        icount += nz * nelemx * nelemy;
    }

    // mask all is_abs if not enabled
    if(ABS_TYPE == 0) {
        std::fill(is_abs.begin(), is_abs.end(), 0);
        std::fill(is_abs_xmax.begin(), is_abs_xmax.end(), 0);
        std::fill(is_abs_xmin.begin(), is_abs_xmin.end(), 0);
        std::fill(is_abs_ymax.begin(), is_abs_ymax.end(), 0);
        std::fill(is_abs_ymin.begin(), is_abs_ymin.end(), 0);
        std::fill(is_abs_zmax.begin(), is_abs_zmax.end(), 0);
        std::fill(is_abs_zmin.begin(), is_abs_zmin.end(), 0);
    }
}


void MeshParams::
find_free_surface_()
{    
    using namespace constants;
    int myrank = mpi::rank();
    if(use_doubling_layer) {
        // not implemented yet
        if(myrank == 0) {
            fmt::print("abs elements in doubling layer is not implemented yet\n");
        }
        mpi::abort();
    }

    // get ABC/FREE surface flag
    int nlayers = interfaces.size() - 1;
    std::vector<std::tuple<int,int>> free_surface; // pair of element index and face side

    int icount = 0;
    for(int ilayer = 0; ilayer < nlayers; ilayer ++){
        int nz = nelemz_per_layer[ilayer];
        for(int iz = 0; iz < nz; iz ++) {
        for(int iy = 0; iy < nelemy; iy ++) {
        for(int ix = 0; ix < nelemx; ix ++) {
            int ielem = icount + iz * nelemy * nelemx + iy * nelemx + ix;

            // add flags for free surface 
            int iside = find_face_side(iz,iy,ix,ilayer,ielem,
                                    nelemx,nelemy,nlayers,nz,NESIDE);
            if(iside >=0) {
                free_surface.push_back({ielem,iside});
            }

        }}}
        icount += nz * nelemx * nelemy;
    }

    // find unique free surface nodes and add to surface map
    std::sort(free_surface.begin(), free_surface.end());
    auto it = std::unique(free_surface.begin(), free_surface.end());
    free_surface.resize(std::distance(free_surface.begin(), it));

    surface_map["free"] = free_surface; // add free surface to surface map
}

/**
 * @brief build the wavefield discontinuity surface from mesh.yaml
 *
 * The settings live in physical_groups/discontinuity:
 *
 *   physical_groups:
 *     discontinuity:
 *       enabled: true
 *       location:              # elements from each edge of the mesh to the box
 *         x: [4, 4]
 *         y: [4, 4]
 *         z: [4, 4]
 *       extrapolation: false
 *
 * `location` counts elements from the edge of the mesh inwards, so the surface is
 * the outer boundary of the element box
 *
 *   ix in [x[0], nelemx - x[1]),  iy in [y[0], nelemy - y[1]),
 *   iz in [z[0], nelemz - z[1])   (both ends inclusive in element indices below)
 *
 * Each face is stored as the (element, side) pair whose *element* owns it, and
 * compute_jacobianSF() always orients a normal out of that element. Taking the
 * faces from the elements inside the box therefore gives normals pointing out of
 * the box; `extrapolation: true` instead names the same faces through the
 * neighbouring elements outside the box, whose outward normals point into the
 * box -- that is the normal reversal.
 *
 * Faces that the free surface already owns are dropped, so the two surfaces stay
 * disjoint (they would otherwise be applied twice). That is why this runs after
 * find_free_surface_().
 */
void MeshParams::
find_discontinuity_surface_()
{
    using namespace constants;
    int myrank = mpi::rank();

    // pick the discontinuity entry of physical_groups. a missing key anywhere in
    // the chain yields an undefined (falsy) node, so this needs no extra guard
    auto config = YAML::LoadFile(IO::MESH_PAR_FILE);
    const YAML::Node discon = config["physical_groups"]["discontinuity"];
    if(!discon || !discon["enabled"] || !discon["enabled"].as<bool>()) {
        if(myrank == 0) fmt::print("\nwavefield discontinuity is disabled, skip ...\n");
        return;
    }

    if(use_doubling_layer) {
        // not implemented yet
        if(myrank == 0) {
            fmt::print("discontinuity surface in doubling layer is not implemented yet\n");
        }
        mpi::abort();
    }

    // read the box location and the normal convention
    const auto &loc = discon["location"];
    if(!loc) {
        mpi::abort("discontinuity is enabled but its location is missing in " +
                   IO::MESH_PAR_FILE + "!\n");
    }
    const bool extrapolation = discon["extrapolation"] &&
                               discon["extrapolation"].as<bool>();

    // the box in element indices, both ends inclusive, per direction (x,y,z)
    const int nelemz = nelmnts / (nelemx * nelemy);
    const int nelem[3] = {nelemx, nelemy, nelemz};
    int lo[3], hi[3];
    const char *dir_name[3] = {"x", "y", "z"};
    for(int d = 0; d < 3; d ++) {
        lo[d] = loc[dir_name[d]][0].as<int>();
        hi[d] = nelem[d] - loc[dir_name[d]][1].as<int>() - 1;
        if(lo[d] < 0 || hi[d] >= nelem[d] || lo[d] > hi[d]) {
            mpi::abort(fmt::format(
                "discontinuity: location {} = [{},{}] leaves no element in a mesh of {} "
                "elements in that direction!\n",
                dir_name[d], loc[dir_name[d]][0].as<int>(),
                loc[dir_name[d]][1].as<int>(), nelem[d]));
        }
    }

    if(myrank == 0) {
        fmt::print("\nreading wavefield discontinuity information ...\n");
        fmt::print("discontinuity box (element index, both ends included):\n");
        for(int d = 0; d < 3; d ++) {
            fmt::print("{} from {} to {}\n", dir_name[d], lo[d], hi[d]);
        }
        fmt::print("normal vector points {} the box\n",
                   extrapolation ? "into" : "out of");
    }

    // faces the free surface already owns: the two surfaces must stay disjoint
    std::set<std::tuple<int,int>> free_faces;
    if(auto it = surface_map.find("free"); it != surface_map.end()) {
        free_faces.insert(it->second.begin(), it->second.end());
    }

    auto elem_id = [&](const int *idx) {
        return idx[2] * nelemy * nelemx + idx[1] * nelemx + idx[0];
    };

    // walk the box and keep the faces that sit on its shell
    std::vector<std::tuple<int,int>> discon_surface;
    int idx[3];
    for(idx[2] = lo[2]; idx[2] <= hi[2]; idx[2] ++) {
    for(idx[1] = lo[1]; idx[1] <= hi[1]; idx[1] ++) {
    for(idx[0] = lo[0]; idx[0] <= hi[0]; idx[0] ++) {
        // sides are ordered xmin,xmax,ymin,ymax,zmin,zmax
        for(int iside = 0; iside < 6; iside ++) {
            const int d = iside / 2;
            const bool at_min = (iside % 2) == 0;
            if(idx[d] != (at_min ? lo[d] : hi[d])) continue; // not on the shell

            // the face as seen from inside the box, i.e. normal pointing outwards
            const int ielem_in = elem_id(idx);
            if(free_faces.count({ielem_in, iside})) continue; // the free surface owns it

            if(!extrapolation) {
                discon_surface.push_back({ielem_in, iside});
                continue;
            }

            // extrapolation: name the same face through the element on the other
            // side, so that its outward normal points into the box instead
            int nbr[3] = {idx[0], idx[1], idx[2]};
            nbr[d] += at_min ? -1 : 1;
            if(nbr[d] < 0 || nbr[d] >= nelem[d]) continue; // box face is on the mesh edge
            discon_surface.push_back({elem_id(nbr), at_min ? iside + 1 : iside - 1});
        }
    }}}

    // find unique discontinuity faces and add to surface map
    std::sort(discon_surface.begin(), discon_surface.end());
    auto it = std::unique(discon_surface.begin(), discon_surface.end());
    discon_surface.resize(std::distance(discon_surface.begin(), it));

    // make sure the discon_surface is not in PML
    for(auto &face : discon_surface) {
        const int ielem = std::get<0>(face);
        if(is_abs[ielem]) {
            mpi::abort(fmt::format(
                "discontinuity surface includes element {} which is in the absorbing layer!\n",
                ielem));
        }
    }

    if(myrank == 0) {
        fmt::print("number of faces on the discontinuity surface = {}\n",
                   discon_surface.size());
    }

    surface_map["discontinuity"] = discon_surface;
}

/**
 * @brief allocate space for all variables
 * 
 */
void MeshParams::
initialize(int nspec_in)
{

    // copy input variables
    nelmnts = nspec_in;
    
    // allocate space
    elem_mat_type.resize(nelmnts,-1);
    elem_mat_id.resize(nelmnts,-1);
    eparts.resize(nelmnts);
    is_abs.resize(nelmnts);
    is_inf_elem.assign(nelmnts, 0);
    is_abs_xmax.resize(nelmnts);
    is_abs_xmin.resize(nelmnts);
    is_abs_ymax.resize(nelmnts);
    is_abs_ymin.resize(nelmnts);
    is_abs_zmax.resize(nelmnts);
    is_abs_zmin.resize(nelmnts);
    ielem_index_global.resize(0);

    is_inner_elemnts.resize(nelmnts);

    // pml flag
    std::fill(is_abs.begin(), is_abs.end(), false);
    std::fill(is_abs_xmax.begin(), is_abs_xmax.end(), false);
    std::fill(is_abs_xmin.begin(), is_abs_xmin.end(), false);
    std::fill(is_abs_ymax.begin(), is_abs_ymax.end(), false);
    std::fill(is_abs_ymin.begin(), is_abs_ymin.end(), false);
    std::fill(is_abs_zmax.begin(), is_abs_zmax.end(), false);
    std::fill(is_abs_zmin.begin(), is_abs_zmin.end(), false);

    // resize x/y/z mesh coordiate system
    using constants:: NCTRLEM;
    xmesh_store_.resize(nelmnts * NCTRLEM);
    ymesh_store_.resize(nelmnts * NCTRLEM);
    zmesh_store_.resize(nelmnts * NCTRLEM);
    xmesh = View(xmesh_store_.data(), nelmnts, NCTRLEM);
    ymesh = View(ymesh_store_.data(), nelmnts, NCTRLEM);
    zmesh = View(zmesh_store_.data(), nelmnts, NCTRLEM);
}

/**
 * @brief create material tables from mesh.yaml
 */
void MeshParams::
create_material_tables_()
{
    int myrank = mpi::rank();
    auto config = YAML::LoadFile(IO::MESH_PAR_FILE);

    // read material files
    const auto &materials = config["materials"];
    int nmaterial = materials.size();
    material_types.resize(nmaterial);
    if(myrank == 0) {
        fmt::print("\nreading material IDs ...\n");
        fmt::print("\nNMATERIALS = {}\n",nmaterial);
    }
    int type;
    for(int i = 0; i < nmaterial; i ++) {
        const auto &matdef = materials[i];
        type = matdef["type"].as<int>();

        // check type
        if(type < 0 || type >= (int)MaterialType::SIZE){
            std::string info = "material type " + std::to_string(type) + " is invalid!\n";
            mpi::abort(info);
        }
        material_types[i] = type;
        std::string name = IO::material_name(type);
        if(myrank == 0) fmt::print("material {} id type  = {} ({})\n",i,type,name);
    }

    // read elements/domain id for each region
    int nelem_read = 0;
    int nregions = 0;
    const auto &domain = config["domain"];
    nregions = domain.size();
    std::vector<int> regfg_vec(nregions * 7);
    auto regfg = View(regfg_vec.data(), nregions, 7);
    for(int i = 0; i < nregions; i ++) {
        regfg(i,6) = domain[i]["material_tag"].as<int>();
        if(regfg(i,6) < 0 || regfg(i,6) >= nmaterial) {
            std::string info = "material tag " + std::to_string(regfg(i,6)) + " is invalid!\n";
            mpi::abort(info);
        }
        regfg(i,0) = domain[i]["index_range"]["x"][0].as<int>();
        regfg(i,1) = domain[i]["index_range"]["x"][1].as<int>();
        regfg(i,2) = domain[i]["index_range"]["y"][0].as<int>();
        regfg(i,3) = domain[i]["index_range"]["y"][1].as<int>();
        regfg(i,4) = domain[i]["index_range"]["z"][0].as<int>();
        regfg(i,5) = domain[i]["index_range"]["z"][1].as<int>();
        nelem_read += (regfg(i,1) - regfg(i,0) + 1) * 
                      (regfg(i,3) - regfg(i,2) + 1) * 
                      (regfg(i,5) - regfg(i,4) + 1);
    }
    if(myrank == 0) {
        fmt::print("\nModel Domain id by elements:\n");
        fmt::print("x_begin x_end y_begin y_end z_begin z_end domain_id \n");
        for(int i = 0; i < nregions; ++i) {
            fmt::print("{} {} {} {} {} {} {}\n",
                regfg(i,0), regfg(i,1), regfg(i,2), regfg(i,3),
                regfg(i,4), regfg(i,5), regfg(i,6));
        }
    }

    // check if all elements are read
    if(nelem_read != nelmnts) {
        std::string info = "number of elements read from domain definition " + std::to_string(nelem_read) + " does not match total number of elements " + std::to_string(nelmnts) + "!\n";
        mpi::abort(info);
    }

    // get coordinates for each anchor point
    if(!use_doubling_layer){
        // allocate space for x/y and top bottom interface
        using constants::NCTRL;
        std::vector<double> x1D_vec(nelemx * NCTRL);
        std::vector<double> y1D_vec(nelemy * NCTRL);
        auto x1D = View(x1D_vec.data(), nelemx, NCTRL);
        auto y1D = View(y1D_vec.data(), nelemy, NCTRL);
        double dy = (YMAX - YMIN) / nelemy;
        double dx = (XMAX - XMIN) / nelemx;
        for(int iy = 0; iy < nelemy; iy++){
        for(int i = 0; i < NCTRL; i ++) {
            y1D(iy,i) = YMIN + iy * dy + dy / (NCTRL-1) * i;
        }}
        for(int ix = 0; ix < nelemx; ix++){
        for(int i = 0; i < NCTRL; i ++) {
            x1D(ix,i) = XMIN + ix * dx + dx / (NCTRL-1) * i;
        }}

        // set elem_mat_id
        int nlayers = interfaces.size() - 1; 
        int icount = 0;
        for(int ilayer = 0; ilayer < nlayers; ilayer++){
            int nz = nelemz_per_layer[ilayer];
            
            // compute coodinates/material flag
            for(int iz = 0; iz < nz; iz++){
            for(int iy = 0; iy < nelemy; iy++){
            for(int ix = 0; ix < nelemx; ix++){
                int idx = icount + iz * nelemy * nelemx + iy * nelemx + ix;


                // get material flag for this element
                for(int ireg = 0; ireg < nregions; ireg ++) {
                    const int *flag = &regfg(ireg,0);
                    int iz1 = idx / (nelemx * nelemy);
                    if(ix >= flag[0] && ix <= flag[1] && 
                        iy >= flag[2] && iy <= flag[3] &&
                        iz1 >= flag[4] && iz1 <=flag[5]) 
                    {
                        elem_mat_id[idx] = flag[6];
                    }
                }
            }}}

            icount += nelemx * nelemy * nz;
        }
    }
    else{
        // TODO
    }

    // set flags 
    // get material type for each element
    if(myrank == 0){
        fmt::print("\ndetermining the material type ...\n");
    }
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        int matid = elem_mat_id[ielem];
        if(matid < 0 || matid >= nmaterial) {
            std::string info = "material id " + std::to_string(matid) + " is invalid!\n";
            mpi::abort(info);
        }
        elem_mat_type[ielem] = material_types[matid];
    }
}

/**
 * @brief read mesh file
 * 
 * @param filename 
 */
void MeshParams::
read_mesh_file()
{
    // open file
    std::string filename = IO::MESH_PAR_FILE;
    std::ifstream infile;
    infile.open(filename);
    if(!infile.is_open()){
        std::string info = "file " + filename + " donnt exist!\n"; 
        mpi::abort(info);
    }
    infile.close();

    // mpi rank
    int myrank = mpi::rank();

    // open file with yaml 
    YAML::Node config = YAML::LoadFile(filename);
    
    // check if we use external mesh
    is_external = config["external"].as<bool>();
    try {
        partition_weights = PartitionWeights::from_yaml(config,is_external);
    }
    catch(const std::exception &e) {
        mpi::abort(std::string(e.what()) + "\n");
    }
    if(is_external){
        this -> read_external_mesh();
        return;
    }

    // read model boundary
    const auto grid = config["grid"];
    XMIN = grid["bounds"]["x_min"].as<double>();
    XMAX = grid["bounds"]["x_max"].as<double>();
    YMIN = grid["bounds"]["y_min"].as<double>();
    YMAX = grid["bounds"]["y_max"].as<double>();
    ZMIN = grid["bounds"]["z_min"].as<double>();
    SCALE_LENGTH = grid["scaling_length"].as<double>();

    // read elements in X/Y direction
    nelemx = grid["elements"]["nx"].as<int>();
    nelemy = grid["elements"]["ny"].as<int>();

    if(myrank == 0 ) {
        fmt::print("\nMesh Information:\n");
        fmt::print("xmin = {} xmax = {}\n",XMIN,XMAX);
        fmt::print("ymin = {} ymax = {}\n",YMIN,YMAX);
        fmt::print("zmin = {}\n",ZMIN);
        fmt::print("no. of elements in X,Y = {} {}\n",nelemx,nelemy);
    }

    // read interfaces and get z coordinates for each element and control point
    this -> read_interfaces_and_init_();

    // create coordinate for each element and control point
    this -> create_coordinates_();

    // compute skeleton connectivity and index
    using constants::NCTRLEM;
    ibool_skel_store_.resize(nelmnts * NCTRLEM);
    ibool_skel = View(ibool_skel_store_.data(), nelmnts, NCTRLEM);
    if(myrank == 0){
        get_unique(xmesh.data_handle(),ymesh.data_handle(),zmesh.data_handle(),
                    ibool_skel.data_handle(),nelmnts*NCTRLEM);
        get_indirect_connectivity(ibool_skel.data_handle(),nelmnts,NCTRLEM);
    }
    mpi::bcast(ibool_skel.data_handle(),static_cast<int>(ibool_skel.size()),0);

    // create material tables
    this -> create_material_tables_();

    // create absorbing layer flags
    this -> find_abs_elements_();

    // find important surfaces. the discontinuity surface excludes whatever the
    // free surface already owns, so it has to come second
    this -> find_free_surface_();
    this -> find_discontinuity_surface_();

    // sync all procs
    mpi::barrier_all();
}

} // end WaveSem3D
