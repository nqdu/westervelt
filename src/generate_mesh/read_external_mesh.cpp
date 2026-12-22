#include "generate_mesh/MeshParams.hpp"
#include "generate_mesh/hex_gmsh_table.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "mesh/MaterialType.hpp"

#include "yaml-cpp/yaml.h"

#include <fmt/base.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <limits>
#include <cmath>
#include <algorithm>

namespace WaveSem3D {

namespace {

/**
 * @brief path of one external mesh file, IO::EXTERNAL_MESH_DIR + name
 *
 * The files used to sit in the working directory. One that is missing from
 * MESH/ but still present there aborts with a message saying so, rather than
 * being read from either place or, for the optional ones, silently skipped: a
 * stale mesh left beside DATA/ must not be picked up, nor half of one dropped.
 */
std::string mesh_path(const std::string &name)
{
    const std::string path = IO::EXTERNAL_MESH_DIR + name;
    if(!IO::sys_inquire(path) && IO::sys_inquire(name)) {
        mpi::abort("external mesh file " + name + " is in the working directory; "
                   "it must now be in " + IO::EXTERNAL_MESH_DIR + " (move every "
                   "external_*.dat there)\n");
    }
    return path;
}

} // namespace

/**
 * @brief Load every boundary surface listed in MESH/external_boundary_groups.dat
 *
 * The mesher does not guess surface file names: the group file lists them, one
 * per line (a leading count line, as in the other external files, is optional;
 * blank lines and '#' comments are ignored):
 *
 *   external_dirichlet_surface.dat
 *   external_dirichlet_top_surface.dat
 *   external_neumann_side_surface.dat
 *
 * Each entry must be named external_<kind>_surface.dat or
 * external_<kind>_<tag>_surface.dat, where <kind> is one of IO::VALID_BC_NAMES.
 * The surface is registered under the name between those two fixed parts, e.g.
 * external_dirichlet_top_surface.dat becomes the surface "dirichlet_top". That
 * is what lets one mesh carry several surfaces of the same kind: the solver
 * (BCManager) picks up "<kind>" and every "<kind>_*" as separate boundary
 * conditions of that kind.
 *
 * The entries are bare file names; they are read from MESH/ like the group
 * file itself.
 *
 * Without a group file nothing is loaded, and the mesh simply has no boundary
 * surface.
 *
 * The surfaces must be disjoint, and nothing here enforces it: a face
 * (ielem,iside) listed on two surfaces is applied twice. The accumulating
 * kinds (neumann, discontinuity) then add their surface integral twice, i.e.
 * they double the load with no error; the assigning kinds (dirichlet, fixed)
 * instead let whichever surface the solver applies last win. Surfaces that
 * only touch along an edge are fine -- shared GLL points there are ordinary
 * assembly, it is a duplicated face that is the bug.
 */
void MeshParams::
read_boundary_surfaces_()
{
    const int myrank = mpi::rank();
    const std::string group_file = mesh_path("external_boundary_groups.dat");

    if(!IO::sys_inquire(group_file)) {
        if(myrank == 0) {
            fmt::print("No external boundary group file: {}\n", group_file);
            fmt::print("Assuming no boundary surface.\n");
        }
        return;
    }

    // read the list of surface files
    std::vector<std::string> surface_files;
    {
        std::ifstream fio(group_file);
        if(!fio.is_open()) {
            mpi::abort("Cannot open boundary group file: " + group_file + "\n");
        }
        std::string line;
        while(std::getline(fio, line)) {
            // drop a trailing comment, then the surrounding blanks
            const size_t icomment = line.find('#');
            if(icomment != std::string::npos) line.erase(icomment);
            const size_t ibeg = line.find_first_not_of(" \t\r\n");
            if(ibeg == std::string::npos) continue; // blank line
            const size_t iend = line.find_last_not_of(" \t\r\n");
            std::string name = line.substr(ibeg, iend - ibeg + 1);

            // tolerate a leading count line, as used by the other external files
            if(surface_files.empty() &&
               name.find_first_not_of("0123456789") == std::string::npos) {
                continue;
            }
            surface_files.push_back(name);
        }
        fio.close();
    }

    // load each surface, deriving its name from the file name
    const std::string prefix = "external_", postfix = "_surface.dat";
    for(const auto &sf_file : surface_files) {
        // strip external_ ... _surface.dat to get the surface name
        if(sf_file.size() <= prefix.size() + postfix.size() ||
           sf_file.compare(0, prefix.size(), prefix) != 0 ||
           sf_file.compare(sf_file.size() - postfix.size(), postfix.size(), postfix) != 0) {
            mpi::abort("boundary surface file " + sf_file + " listed in " + group_file +
                       " must be named " + prefix + "<name>" + postfix + "!\n");
        }
        std::string surface_name = sf_file.substr(
            prefix.size(), sf_file.size() - prefix.size() - postfix.size());

        // the name must be one of the supported kinds, either alone
        // ("dirichlet") or tagged ("dirichlet_top")
        bool is_valid = false;
        for(const auto &kind : IO::VALID_BC_NAMES) {
            if(surface_name == kind ||
               surface_name.compare(0, kind.size() + 1, kind + "_") == 0) {
                is_valid = true;
                break;
            }
        }
        if(!is_valid) {
            std::string info = "boundary surface " + surface_name + " (from " + sf_file +
                               ") is not a valid boundary condition, it should be one of:\n";
            for(const auto &kind : IO::VALID_BC_NAMES) {
                info += "  " + kind + " or " + kind + "_<tag>\n";
            }
            mpi::abort(info);
        }

        // two files cannot claim the same surface name
        if(surface_map.find(surface_name) != surface_map.end()) {
            mpi::abort("boundary surface " + surface_name + " is listed twice in " +
                       group_file + "!\n");
        }

        // the group file asked for this surface, so it must be there
        const std::string sf_path = IO::EXTERNAL_MESH_DIR + sf_file;
        if(!IO::sys_inquire(sf_path)) {
            mpi::abort("Cannot find boundary surface file " + sf_path +
                       " listed in " + group_file + "!\n");
        }

        // read the (ielem,iside) pairs
        std::vector<std::tuple<int, int>> surface;
        std::ifstream fio(sf_path);
        if(!fio.is_open()) {
            mpi::abort("Cannot open boundary surface file: " + sf_file + "\n");
        }
        int nsurface;
        fio >> nsurface;
        if(nsurface < 0) {
            mpi::abort("boundary surface file " + sf_file + " has a negative face count!\n");
        }
        surface.reserve(nsurface);
        for(int i = 0; i < nsurface; i ++) {
            int ielem, iside;
            fio >> ielem >> iside;
            if(fio.fail()) {
                mpi::abort("boundary surface file " + sf_file + " ends after " +
                           std::to_string(i) + " of " + std::to_string(nsurface) + " faces!\n");
            }
            if(ielem < 0 || ielem >= nelmnts) {
                mpi::abort("boundary surface file " + sf_file + ": element " +
                           std::to_string(ielem) + " is out of range!\n");
            }
            if(iside < 0 || iside >= 6) {
                mpi::abort("boundary surface file " + sf_file + ": side " +
                           std::to_string(iside) + " is not in [0,6)!\n");
            }
            surface.push_back({ielem,iside});
        }
        fio.close();

        if(myrank == 0) {
            fmt::print("find external surface file: {}\n", sf_path);
            fmt::print("surface name = {}, number of faces on this surface = {}\n",
                       surface_name, surface.size());
        }

        // add this surface to mesh
        surface_map[surface_name] = surface;
    }
}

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
    std::string filename = mesh_path("external_mesh.dat");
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
    ibool_skel_store_.resize(nelmnts * NCTRLEM);
    ibool_skel = View(ibool_skel_store_.data(), nelmnts, NCTRLEM);
    // One element per line. The node count is checked line by line: read as a
    // stream, a 27-node mesh in an 8-node build (or the reverse) would be
    // parsed without complaint into a scrambled skeleton.
    {
        std::string line;
        std::getline(fio, line);    // rest of the last coordinate line
        for(int ielem = 0; ielem < nelmnts; ielem ++) {
            do {
                if(!std::getline(fio, line)) {
                    if(myrank == 0) {
                        fmt::print("{}: {} elements announced, the file ends after {}\n",
                                   filename, nelmnts, ielem);
                    }
                    mpi::abort();
                }
            } while(line.find_first_not_of(" \t\r") == std::string::npos);

            std::istringstream iss(line);
            int ids[NCTRLEM + 1];
            int n = 0;
            while(n < NCTRLEM + 1 && (iss >> ids[n])) n ++;
            if(n != NCTRLEM) {
                if(myrank == 0) {
                    fmt::print("{}: element {} has {}{} nodes, this build expects {}. {}\n",
                               filename, ielem, n, n > NCTRLEM ? " or more" : "", NCTRLEM,
                               NCTRLEM == 8
                               ? "A 27-node mesh needs a build with -DWSEM_USE_LINEAR_ELEMENT=OFF."
                               : "An 8-node mesh needs a build with -DWSEM_USE_LINEAR_ELEMENT=ON "
                                 "and WSEM_USE_CURVSYS off.");
                }
                mpi::abort();
            }
            for(int ictrl = 0; ictrl < NCTRLEM; ictrl ++) {
                ibool_skel(ielem, HEX_GMSH_TABLE[ictrl]) = ids[ictrl];
            }
        }
    }

    // copy to xmesh/ymesh/zmesh
    xmesh_store_.resize(nelmnts * NCTRLEM);
    ymesh_store_.resize(nelmnts * NCTRLEM);
    zmesh_store_.resize(nelmnts * NCTRLEM);
    xmesh = View(xmesh_store_.data(), nelmnts, NCTRLEM);
    ymesh = View(ymesh_store_.data(), nelmnts, NCTRLEM);
    zmesh = View(zmesh_store_.data(), nelmnts, NCTRLEM);
    for(int ielem = 0; ielem < nelmnts; ielem ++) {
        for(int ictrl = 0; ictrl < NCTRLEM; ictrl ++) {
            int ipt = ibool_skel(ielem,ictrl);
            xmesh(ielem,ictrl) = xx[ipt];
            ymesh(ielem,ictrl) = yy[ipt];
            zmesh(ielem,ictrl) = zz[ipt];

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
    filename = mesh_path("external_material.dat");
    fio.open(filename);
    if(!fio.is_open()) {
        if(myrank == 0) {
            fmt::print("Cannot open external material file: {}\n",filename);
        }
        mpi::abort();
    }
    int nmaterial;
    fio >> nmaterial;
    material_types.resize(nmaterial);
    for(int i = 0; i < nmaterial; i ++) {
        int type;
        fio >> type;

        // check type
        if(type < 0 || type >= (int)MaterialType::SIZE){
            std::string info = "material type " + std::to_string(type) + " is invalid!\n";
            mpi::abort(info);
        }
        material_types[i] = type;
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
        elem_mat_type[ielem] = material_types[matid];
    }
    fio.close();

    // read important boundary surfaces, see read_boundary_surfaces_()
    this -> read_boundary_surfaces_();
    mpi::barrier_all();

    // Derive the infinite-element flags from the outer Dirichlet far-field
    // surface: every element owning one of its faces is an infinite gravity
    // element (the outermost radial layer). Absent the surface, no element is
    // flagged and the mesh is a plain Robin-truncated one.
    {
        const auto it_sf = surface_map.find("fixed_gravity");
        if(it_sf != surface_map.end()) {
            int nflag = 0;
            for(const auto &t : it_sf->second) {
                const int ielem = std::get<0>(t);
                if(ielem < 0 || ielem >= nelmnts) {
                    mpi::abort("fixed_gravity surface: element " +
                               std::to_string(ielem) + " is out of range!\n");
                }
                is_inf_elem[ielem] = 1;
                nflag += 1;
            }
            if(myrank == 0) {
                fmt::print("found {} infinite gravity elements from the "
                           "fixed_gravity surface\n", nflag);
            }
        }
    }

    // read PML flags
    filename = mesh_path("external_abs.dat");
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

    // Buffer-zone radius R_in: the inner face of the infinite layer, which is
    // the smallest skeleton radius the flagged elements touch. The infinite
    // radial map r(zeta) = 2 R_in / (1 - zeta) is anchored on it, so it is
    // stored in the same scaled units as the skeleton. Reduced over all ranks
    // because the surface is only read where its elements live.
    inf_inner_radius = 0.0;
    {
        double r_in_loc = std::numeric_limits<double>::max();
        for(int ielem = 0; ielem < nelmnts; ielem ++) {
            if(is_inf_elem[ielem] == 0) continue;
            for(int ictrl = 0; ictrl < constants::NCTRLEM; ictrl ++) {
                const double r = std::sqrt(xmesh(ielem,ictrl)*xmesh(ielem,ictrl) +
                                           ymesh(ielem,ictrl)*ymesh(ielem,ictrl) +
                                           zmesh(ielem,ictrl)*zmesh(ielem,ictrl));
                r_in_loc = std::min(r_in_loc, r);
            }
        }
        mpi::min_all(&r_in_loc, &inf_inner_radius, 1);
        if(inf_inner_radius == std::numeric_limits<double>::max()) {
            inf_inner_radius = 0.0; // no infinite elements anywhere
        }
        else if(myrank == 0) {
            fmt::print("infinite layer: buffer-zone radius R_in = {:.6g} "
                       "(scaled), r(zeta) = 2 R_in / (1 - zeta)\n",
                       inf_inner_radius);
        }
    }
}

} // namespace WaveSem3D
