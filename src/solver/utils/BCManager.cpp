#include "solver/utils/BCManager.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "mesh/MaterialType.hpp"
#include "kernels/bc_impl.hpp"

#include "share/gpu/gpu.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/core.h>
#include <filesystem>
#include <algorithm>

namespace WaveSem3D
{

void BoundaryBCBase ::
initialize(const std::string &name_in, const BoundaryFaces &bdry_in,
            int physics_id, int ncomp_in, int nt, int nt_dump)
{
    // read nt/nt_dump from for this boundary condition
    using namespace constants;

    // backup
    name = name_in;
    nt_ = nt;
    nt_dump_ = nt_dump;
    bdry_ptr = &bdry_in;
    face_start = bdry_in.face_ptr[physics_id];
    nfaces = bdry_in.face_ptr[physics_id + 1] - face_start;
    int nfaces_all = 0;
    mpi::allreduce(&nfaces, &nfaces_all, 1, MPI_SUM);

    if(nfaces_all > 0) {
        is_enabled = true;
    } else {
        is_enabled = false;
    }

    // initialize WavefieldIO object for this boundary condition
    io_ptr = std::make_unique<WavefieldIO>();

    // save number of components
    ncomp = ncomp_in;

}

/**
 * @brief Collect every boundary surface of one kind, i.e. named "<base>" or "<base>_*"
 * @param base  base boundary condition name, e.g. "dirichlet"
 * @return sorted list of surface names present in the mesh
 *
 * The names are sorted so that all ranks walk the surfaces in the same order:
 * BoundaryBCBase::initialize() is collective (it allreduces the face count), and
 * Mesh::boundary_surfaces is an unordered_map whose iteration order is not
 * guaranteed to match across ranks.
 */
std::vector<std::string> BCManager::
collect_bc_names_(const std::string &base) const
{
    const std::string prefix = base + "_";
    std::vector<std::string> names;
    for(const auto &[name, bdry] : mesh_->boundary_surfaces) {
        if(name == base || name.compare(0, prefix.size(), prefix) == 0) {
            names.push_back(name);
        }
    }
    std::sort(names.begin(), names.end());

    return names;
}

/**
 * @brief Initialize the boundary condition manager
 * @param mesh          Mesh object
 * @param physics_id    Physics id for this boundary condition
 * @param simu_type_in  Simulation type, 'F' for forward, 'B' for backward and 'A' for adjoint
 * @param save_fwd_in   Whether to save forward wavefield for backward simulation
 * @param ncomp_in      Number of components for this boundary condition, e.g., 3 for 3D vector field
 */
void BCManager::
initialize(const Mesh &mesh,int physics_id,char simu_type_in, bool save_fwd_in,int ncomp_in)
{
    // load module 
    using namespace constants;

    // save a copy of input mesh pointer
    mesh_ = &mesh;
    simu_type_ = simu_type_in;
    save_fwd_ = save_fwd_in;
    ncomp_ = ncomp_in;
    physics_id_ = physics_id;

    // print info
    int myrank = mpi::rank();

    // check gpu mode
    gpu_mode_ = gpu::GPU_MODE;

    // read nt/nt_dump from config.yaml
    YAML::Node param =  YAML::LoadFile(IO::CONFIG_PAR_FILE);
    nt_ = param["simulation"]["nstep"].as<int>();
    nt_dump_ = param["simulation"]["boundary_fields"]["nt_dump"].as<int>();


    // get suffix for current physics_id, and get the filename for boundary condition fields
    std::string suffix = "_" + IO::PHYSICS_SUFFIX[physics_id_];

    // get flag if we need to open the file
    bool need_open_file = false;
    if(simu_type_ == 'F') {
        need_open_file = true; // we always need to open the file for forward simulation, as we need to read the boundary condition fields
    } 
    else if (simu_type_ == 'B') {
        if(!save_fwd_) {
            need_open_file = true; // we need to open the file for backward simulation if we don't save the forward wavefield, as we need to read the boundary condition fields
        }
        else {
            need_open_file = false; // we don't need to open the file for backward simulation if we save the forward wavefield, as we can read the boundary condition fields from the saved forward wavefield
        }
    } 
    else {
        need_open_file = false; // we don't need to open the file for adjoint simulation, as we don't need to read the boundary condition fields
    }
    need_external_file_ = need_open_file; // save the flag for later use

    // warp a function to check if the file exists and has the correct size
    auto check_file_ = [&](const std::string &filename, int64_t nelemnts,
                           std::unique_ptr<WavefieldIO> &io_ptr) {
        // is anything stored for this boundary condition at all? decided
        // collectively, so that every rank takes the same branch below
        int64_t nelemnts_all = 0;
        mpi::allreduce(&nelemnts, &nelemnts_all, 1, MPI_SUM);
        if(nelemnts_all == 0) return;

        // WavefieldIO gives every rank a private file holding exactly one record
        // per step (nt_dump only sets how many steps it buffers per transfer, it
        // does not pad the file). A rank owning no face of this surface has no
        // file at all.
        if(nelemnts > 0) {
            const std::string rank_file = filename + ".rank." + mpi::rankstr();
            const size_t expected_size = static_cast<size_t>(nelemnts) * sizeof(Real) *
                                         static_cast<size_t>(nt_);
            if(!std::filesystem::exists(rank_file)) {
                mpi::abort_rank(mpi::rank(),
                    fmt::format("Error: BC file {} does not exist!", rank_file));
            }
            size_t actual_size = std::filesystem::file_size(rank_file);
            if (actual_size != expected_size) {
                mpi::abort_rank(mpi::rank(),
                    fmt::format("Error: BC file {} size mismatch! Expected: {}, Actual: {}",
                                rank_file, expected_size, actual_size));
            }
        }

        // open the file for reading. Boundary fields are always collated
        // (every step saved); a forward run replays them in time order, a
        // backward (adjoint) run consumes them back to front.
        char order = (simu_type_ == 'F') ? 'F' : 'B';
        io_ptr->open(nelemnts, filename, nt_, nt_dump_, 'r', 0, order);
    };

    // initialize boundary conditions. every surface named "<kind>" or "<kind>_*" is
    // one boundary condition of that kind; a surface holding no face of this physics
    // (e.g. "dirichlet_el" seen by the acoustic solver) is silently dropped.
    auto &bs_all = mesh.boundary_surfaces;

    // dirichlet
    for(const auto &bc_name : this->collect_bc_names_("dirichlet")) {
        auto &bdry = bs_all.at(bc_name);

        // init
        DirichletBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_);
        if(!bc.is_enabled) continue; // no face of this physics on that surface

        // get filename and check if the file exists
        if(need_open_file) {
            std::string filename = IO::DATA_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_ *  3; // 3 for u,v,a
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.u = pool_.addDevice<Real>(bc_name + "_u", nfaces,NGLLSF,ncomp_);
            bc.v = pool_.addDevice<Real>(bc_name + "_v", nfaces,NGLLSF,ncomp_);
            bc.a = pool_.addDevice<Real>(bc_name + "_a", nfaces,NGLLSF,ncomp_);
        }

        if(myrank == 0) fmt::print("Dirichlet BC enabled on surface {} ...\n", bc_name);
        dirichlet_bcs.push_back(std::move(bc));
    }
    if(dirichlet_bcs.empty() && myrank == 0) {
        fmt::print("No Dirichlet BC enabled, skip ...\n");
    }

    // neumann
    for(const auto &bc_name : this->collect_bc_names_("neumann")) {
        auto &bdry = bs_all.at(bc_name);

        // init
        NeumannBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_);
        if(!bc.is_enabled) continue;

        if(need_open_file) {
            std::string filename = IO::DATA_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for traction
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.traction = pool_.addDevice<Real>(bc_name + "_traction", nfaces,NGLLSF,ncomp_);
        }

        if(myrank == 0) fmt::print("Neumann BC enabled on surface {} ...\n", bc_name);
        neumann_bcs.push_back(std::move(bc));
    }
    if(neumann_bcs.empty() && myrank == 0) {
        fmt::print("No Neumann BC enabled, skip ...\n");
    }

    // discontinuity
    for(const auto &bc_name : this->collect_bc_names_("discontinuity")) {
        auto &bdry = bs_all.at(bc_name);

        // init
        DiscontinuityBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_);
        if(!bc.is_enabled) continue;

        if(need_open_file) {
            std::string filename = IO::DATA_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_ * 3; // 3 for u,a,traction
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.u = pool_.addDevice<Real>(bc_name + "_u", nfaces,NGLLSF,ncomp_);
            bc.a = pool_.addDevice<Real>(bc_name + "_a", nfaces,NGLLSF,ncomp_);
            bc.traction = pool_.addDevice<Real>(bc_name + "_traction", nfaces,NGLLSF,ncomp_);
        }

        if(myrank == 0) fmt::print("Discontinuity BC enabled on surface {} ...\n", bc_name);
        discontinuity_bcs.push_back(std::move(bc));
    }
    if(discontinuity_bcs.empty() && myrank == 0) {
        fmt::print("No Discontinuity BC enabled, skip ...\n");
    }

    // the strain/displacement kernels take a single weak discontinuity record
    // (see BCManager::weak_discontinuity()), so several of them cannot be
    // combined yet -- bail out instead of silently dropping all but the first.
    if(discontinuity_bcs.size() > 1) {
        mpi::abort("Error: only one discontinuity boundary surface is supported, found " +
                   std::to_string(discontinuity_bcs.size()) + "!\n");
    }
}

/**
 * @brief Prepare the fixed boundary condition nodes
 * @param h_conn    Host view of the connectivity array for a given physics, shape(nspec,NGLLEM)
 */
void BCManager:: 
prepare_fixed_bc_(View<const int,2> h_conn)
{
    using namespace constants;

    // find max in h_conn to get the number of nodes
    int offset = mesh_->elem_offset[physics_id_];
    int nspec = mesh_->elem_counts[physics_id_];
    if(physics_id_ > (int)MaterialType::POROUS) { 
        // heat covers the whole mesh, so we need to use the whole mesh to find the max in h_conn
        offset = 0;
        nspec = mesh_->nelmnts;
    }
    int ndof = 0;
    for(int i = 0; i < nspec; i ++) {
        for(int j = 0; j < NGLLEM; j ++) {
            if(h_conn(i,j) > ndof) {
                ndof = h_conn(i,j);
            }
        }
    }
    ndof += 1; // as h_conn is 0-based

    // initialize a temporary array to mark fixed nodes, 1 for fixed, 0 for free
    std::vector<uint8_t> temp(ndof, 0);

    // loop fixed boundary condition faces and mark the nodes in temp
    const auto &bs_all = mesh_->boundary_surfaces;
    if(need_external_file_) {
        std::string bc_name = "fixed";
        if(physics_id_ == (int)MaterialType::FLUID) {
            bc_name = "free"; 
        }

        // get boundary faces for this physics and mark the nodes in temp. every
        // surface named "<bc_name>" or "<bc_name>_*" counts, which covers both the
        // per-physics split ("fixed_el") and user named surfaces ("fixed_bottom")
        for(const auto &name : this->collect_bc_names_(bc_name)) {
            auto &bdry = bs_all.at(name);
            for(int iface = 0; iface < bdry.nfaces; iface ++) {
                int ielem = bdry.face_ielem(iface);
                if(ielem < offset || ielem >= offset + nspec) {
                    continue; // skip if the element is not in this physics batch
                }
                int ispec = ielem - offset;
                for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                    int igll3 = bdry.gll_nodes(iface,igll2);
                    int ig = h_conn(ispec,igll3);
                    temp[ig] = 1; // mark this node as fixed
                }
            }
        }
    }

    // PML outter edges are also fixed, so we need to mark them as fixed
    // add dirichlet condition to PML outside boundary
    if(mesh_->ENABLE_PML) {
        // force Dirichlet BC
        auto &bdry_outer = mesh_->boundary_nodes.at("abs_outer");
        for(int inode_pml = 0; inode_pml < bdry_outer.npts; inode_pml++){
            int ielem = bdry_outer.nodes_id(inode_pml,0);
            int igll3 = bdry_outer.nodes_id(inode_pml,1);
            if(ielem < offset || ielem >= offset + nspec) {
                continue; // skip if the element is not in this physics batch
            }
            int ispec = ielem - offset;
            int inode = h_conn(ispec,igll3);
            temp[inode] = 1; // mark this node as fixed
        }
    }

    // count the number of fixed nodes
    int npts_fixed = 0;
    for(int i = 0; i < ndof; i ++) {
        if(temp[i] == 1) npts_fixed ++;
    }

    // allocate fixed_bc array
    std::vector<int> h_fixed_bc_vec(npts_fixed);
    View<int,1> h_fixed_bc(h_fixed_bc_vec.data(), npts_fixed);
    int idx = 0;
    for(int i = 0; i < ndof; i ++) {
        if(temp[i] == 1) {
            h_fixed_bc[idx] = i;
            idx ++;
        }
    }
    fixed_bc_nodes = pool_.addDevice<int>("BCManager/fixed_bc_nodes", npts_fixed);
    detail::deep_copy(fixed_bc_nodes, h_fixed_bc);

    int ndoes_all = 0;
    mpi::allreduce(&npts_fixed, &ndoes_all, 1, MPI_SUM);
    if(mpi::rank() == 0) {
        fmt::print("Fixed BC enabled, total fixed nodes = {}\n", ndoes_all);
    }
}


void BCManager::
prepare_discontinuity_bc_(View<const int,2> h_conn)
{
    using namespace constants;

    if(!need_external_file_) {
        return; // if we don't need to read from external file, we don't need to prepare discontinuity bc
    }


    // initialize a temporary array to mark discontinuity nodes, 1 for discontinuity, 0 for free
    std::vector<uint8_t> temp(mesh_->ndof, 0);

    // create index map for adding displ to field
    int offset = mesh_->elem_offset[physics_id_];
    int nspec = mesh_->elem_counts[physics_id_];

    for(auto &bc : discontinuity_bcs) {
        const auto &bdry = *bc.bdry_ptr;

        // allocate lookup arrays
        std::vector<int> h_elem_lookup_vec(nspec);
        View<int,1> h_elem_lookup(h_elem_lookup_vec.data(), nspec);
        for(int ispec = 0; ispec < nspec; ispec ++) {
            h_elem_lookup[ispec] = -1; // initialize to -1
        }

        // zero out temp
        for(int i = 0; i < mesh_->ndof; i ++) {
            temp[i] = 0;
        }

        // loop all faces
        int nspec_wd = 0; // counter for weak discontinuity elements
        for(int iface0 = 0; iface0 < bc.nfaces; iface0 ++) {
            int iface = iface0 + bc.face_start;
            int ielem = bdry.face_ielem(iface);
            if(ielem < offset || ielem >= offset + nspec) {
                continue; // skip if the element is not in this physics batch
            }
            int ispec = ielem - offset;
            if(h_elem_lookup[ispec] == -1) {
                h_elem_lookup[ispec] = nspec_wd; // map from ispec to nspec_wd
                nspec_wd ++;
            }
        }

        // allocate conn_wd
        std::vector<int> h_conn_wd_vec(nspec_wd * NGLLEM, -1);
        View<int,2> h_conn_wd(h_conn_wd_vec.data(), nspec_wd, NGLLEM);

        // loop all faces again to fill conn_wd
        for(int iface0 = 0; iface0 < bc.nfaces; iface0 ++) {
            int iface = iface0 + bc.face_start;
            int ielem = bdry.face_ielem(iface);
            if(ielem < offset || ielem >= offset + nspec) {
                continue; // skip if the element is not in this physics batch
            }

            int ispec = ielem - offset;
            int ispec_wd = h_elem_lookup[ispec];
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                int igll3 = bdry.gll_nodes(iface,igll2);
                int ig = mesh_->conn(ielem,igll3);
                if(temp[ig] == 0) {
                    temp[ig] = 1; // mark this node as on the weak discontinuity
                    h_conn_wd(ispec_wd,igll3) = iface0 * NGLLSF + igll2; // map to weak discontinuity node index
                }
            }
        }

        // copy h_elem_lookup and h_conn_wd to device
        bc.elem_lookup = pool_.addDevice<int>("BCManager/" + bc.name + "_elem_lookup", nspec);
        detail::deep_copy(bc.elem_lookup, h_elem_lookup);
        bc.conn = pool_.addDevice<int>("BCManager/" + bc.name + "_conn_wd", nspec_wd, NGLLEM);
        detail::deep_copy(bc.conn, h_conn_wd);
    }
}

// void BCManager::prepare_pml_phy_bc_(View<const int,2> h_conn)
// {
//     // for backward simulation, do not include PML
//     if(simu_type_ == 'B') {
//         return;
//     }

//     using namespace constants;

//     // This function is a placeholder for preparing PML physical boundary conditions
//     // Currently, it does nothing, but it can be implemented in the future if needed
//     auto &bdry_pml = mesh_->boundary_surfaces.at("pml_phy");
//     int cnt_reg_mpi_ = mesh_->material_batches[physics_id_].cnt_reg_mpi;
//     int cnt_pml_mpi_ = mesh_->material_batches[physics_id_].cnt_pml_mpi;
//     int cnt_reg_inner_ = mesh_->material_batches[physics_id_].cnt_reg_inner;
//     int cnt_pml_inner_ = mesh_->material_batches[physics_id_].cnt_pml_inner;
//     int nspec = mesh_->elem_counts[physics_id_];
//     int elem_offset_ = mesh_->elem_offset[physics_id_];
//     int myrank = mpi::rank();

//     // get how many abs elements
//     int nspec_abs = cnt_pml_mpi_ + cnt_pml_inner_;
//     std::vector<int> h_elem_lookup_vec(nspec_abs, -1); // initialize to -1
//     View<int,1> h_elem_lookup(h_elem_lookup_vec.data(), nspec_abs);

//     // loop all faces
//     int nspec_phy = 0; // counter for weak discontinuity elements
//     pml_phy_bc.initialize(bdry_pml, physics_id_, ncomp_, nt_, nt_dump_);
//     for(int iface0 = 0; iface0 < pml_phy_bc.nfaces; iface0 ++) {
//         int iface = iface0 + pml_phy_bc.face_start;
//         int ielem = bdry_pml.face_ielem(iface);
//         if(ielem < elem_offset_ || ielem >= elem_offset_ + nspec) {
//             continue; // skip if the element is not in this physics batch
//         }
//         int ispec = ielem - elem_offset_;

//         // get ispec_abs
//         int ispec_abs = 0;
//         if( ispec < cnt_reg_mpi_ + cnt_pml_mpi_) {
//             ispec_abs = ispec - cnt_reg_mpi_;
//         }
//         else if(ispec >= cnt_reg_mpi_ + cnt_pml_mpi_ + cnt_reg_inner_) {
//             ispec_abs = ispec - cnt_reg_mpi_ - cnt_reg_inner_ - cnt_pml_mpi_;
//         }
//         else {
//             mpi::abort_rank(0,"Error in preparing PML arrays: cannot find corresponding ispec_abs for ispec " + std::to_string(ispec) + " in rank " + std::to_string(myrank));
//         }

//         if(h_elem_lookup[ispec_abs] == -1) {
//             h_elem_lookup[ispec_abs] = nspec_phy; // map from ispec_abs to nspec_phy
//             nspec_phy ++;
//         }
//     }

//     // allocate conn_phy
//     std::vector<int> h_conn_phy_vec(nspec_phy * NGLLEM, -1);
//     View<int,2> h_conn_phy(h_conn_phy_vec.data(), nspec_phy, NGLLEM);

//     for(int iface0 = 0; iface0 < pml_phy_bc.nfaces; iface0 ++) {
//         int iface = iface0 + pml_phy_bc.face_start;
//         int ielem = bdry_pml.face_ielem(iface);
//         if(ielem < elem_offset_ || ielem >= elem_offset_ + nspec) {
//             continue; // skip if the element is not in this physics batch
//         }
//         int ispec = ielem - elem_offset_;

//         // get ispec_abs
//         int ispec_abs = 0;
//         if( ispec < cnt_reg_mpi_ + cnt_pml_mpi_) {
//             ispec_abs = ispec - cnt_reg_mpi_;
//         }
//         else {
//             ispec_abs = ispec - cnt_reg_mpi_ - cnt_reg_inner_ - cnt_pml_mpi_;
//         }
//         int ispec_phy = h_elem_lookup[ispec_abs];
//         for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
//             int igll3 = bdry_pml.gll_nodes(iface,igll2);
//             h_conn_phy(ispec_phy,igll3) = iface * NGLLSF + igll2; // map to weak discontinuity node index
//         }
//     }

//     // copy h_elem_lookup and h_conn_phy to device
//     pml_phy_bc.elem_lookup = pool_.addDevice<int>("BCManager/pml_phy_elem_lookup", nspec_abs);
//     detail::deep_copy(pml_phy_bc.elem_lookup, h_elem_lookup);
//     pml_phy_bc.conn = pool_.addDevice<int>("BCManager/pml_phy_conn_phy", nspec_phy, NGLLEM);
//     detail::deep_copy(pml_phy_bc.conn, h_conn_phy);

//     // get pml physical surfaces
//     std::vector<int> h_pml2faces_vec(nspec_abs * 6, -1); // 6 faces for each element, value is the face index in bdry_pml
//     auto h_pml2faces = View<int,2>(h_pml2faces_vec.data(), nspec_abs, 6); // 6 faces for each element, value is the face index in bdry_pml
//     int nfaces_used = 0;
//     for(int iface0 = 0; iface0 < pml_phy_bc.nfaces; iface0 ++) {
//         int iface = iface0 + pml_phy_bc.face_start;
//         int ielem = bdry_pml.face_ielem(iface);
//         if(ielem < elem_offset_ || ielem >= elem_offset_ + nspec) {
//             continue; // skip if the element is not in this physics batch
//         }
//         int ispec = ielem - elem_offset_;

//         // get ispec_abs
//         int ispec_abs = 0;
//         if( ispec < cnt_reg_mpi_ + cnt_pml_mpi_) {
//             ispec_abs = ispec - cnt_reg_mpi_;
//         }
//         else {
//             ispec_abs = ispec - cnt_reg_mpi_ - cnt_reg_inner_ - cnt_pml_mpi_;
//         }

//         // check if this face is visited
//         for(int j = 0; j < 6; j ++) {
//             if(h_pml2faces(ispec_abs,j) == -1) {
//                 h_pml2faces(ispec_abs,j) = iface;
//                 nfaces_used ++;
//                 break;
//             }
//         }
//     }
//     pml_phy_bc.face_lookup = pool_.addDevice<int>("BCManager/pml_phy_face_lookup", nspec_abs, 6);
//     detail::deep_copy(pml_phy_bc.face_lookup, h_pml2faces);

//     int ndoes_all = 0;
//     mpi::allreduce(&nfaces_used, &ndoes_all, 1, MPI_SUM);
//     if(mpi::rank() == 0) {
//         if(ndoes_all > 0) {
//             fmt::print("PML Physical BC enabled, total physical faces = {}\n", ndoes_all);
//         } else {
//             fmt::print("No PML Physical BC enabled, skip ...\n");
//         }
//     }
// }

void BCManager::prepare_arrays(View<const int,2> h_conn)
{
    using namespace constants;

    // fixed bc
    this -> prepare_fixed_bc_(h_conn);

    // discontinuity bc
    this -> prepare_discontinuity_bc_(h_conn);

    // // PML physical bc
    // this -> prepare_pml_phy_bc_(h_conn);
}

void BCManager::read()
{
    using constants::NGLLSF;

    // the fields only live on disk when an external file was opened in initialize()
    if(!need_external_file_) return;

    // read boundary condition fields from file if the boundary condition has non-zero faces
    for(auto &bc : dirichlet_bcs) {
        if(!bc.is_enabled) continue;
        int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for u,v,a
        bc.io_ptr->read();
        detail::deep_copy(
            View(bc.u.data_handle(), n),
            View(bc.io_ptr->buf.data_handle(), n)
        );
        detail::deep_copy(
            View(bc.v.data_handle(), n),
            View(bc.io_ptr->buf.data_handle() + n, n)
        );
        detail::deep_copy(
            View(bc.a.data_handle(), n),
            View(bc.io_ptr->buf.data_handle() + 2 * n, n)
        );
    }
    for(auto &bc : neumann_bcs) {
        if(!bc.is_enabled) continue;
        bc.io_ptr->read();
        int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for traction
        detail::deep_copy(
            View(bc.traction.data_handle(), n),
            View(bc.io_ptr->buf.data_handle(), n)
        );
    }
    for(auto &bc : discontinuity_bcs) {
        if(!bc.is_enabled) continue;
        bc.io_ptr->read();
        int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for u,a,traction
        detail::deep_copy(
            View(bc.u.data_handle(), n),
            View(bc.io_ptr->buf.data_handle(), n)
        );
        detail::deep_copy(
            View(bc.a.data_handle(), n),
            View(bc.io_ptr->buf.data_handle() + n, n)
        );
        detail::deep_copy(
            View(bc.traction.data_handle(), n),
            View(bc.io_ptr->buf.data_handle() + 2 * n, n)
        );
    }
}


void BCManager::
apply_dirichlet(
    View<Real,2> field, View<const int,2> conn,
    int deriv)
{
    // get offset
    int offset = mesh_->elem_offset[physics_id_];

    // apply every dirichlet boundary condition to the field
    for(const auto &bc : dirichlet_bcs) {
        if(bc.nfaces <= 0) continue; // nothing on this rank
        auto &bdry = *bc.bdry_ptr;

        kernels::apply_dirichlet_bc(
            bc.face_start, bc.nfaces, offset,
            ncomp_, bdry.face_ielem,
            bdry.gll_nodes, conn,
            (deriv == 0) ? bc.u : (deriv == 1) ? bc.v : bc.a,
            field,
            gpu::GPU_MODE
        );
    }
}

void BCManager::
apply_neumann(
    View<Real,2> field, View<const int,2> conn)
{
    // get offset
    int offset = mesh_->elem_offset[physics_id_];

    // apply every neumann boundary condition to the field
    for(const auto &bc : neumann_bcs) {
        if(bc.nfaces <= 0) continue; // nothing on this rank
        auto &bdry = *bc.bdry_ptr;

        kernels::apply_traction_bc(
            bc.face_start, bc.nfaces, offset,
            ncomp_, bdry.d_face_ielem,
            bdry.d_gll_nodes, bdry.d_jacoSFw, conn,
            bc.traction,
            field,
            gpu::GPU_MODE
        );
    }
}

void BCManager::
apply_fixed(
    View<Real,2> field, View<const int,2> conn)
{
    if(fixed_bc_nodes.extent(0) <= 0) return ; // no fixed boundary condition

    kernels::apply_dirichlet_zero(
        fixed_bc_nodes,
        field,
        gpu::GPU_MODE
    );
}

void BCManager::
apply_discontinuity_force(
    View<const Real,2> xrho,
    View<Real,2> field, View<const int,2> conn)
{
    // get offset
    int offset = mesh_->elem_offset[physics_id_];

    // apply every discontinuity boundary condition to the field
    for(const auto &bc : discontinuity_bcs) {
        if(bc.nfaces <= 0) continue; // nothing on this rank
        auto &bdry = *bc.bdry_ptr;

        kernels::apply_discontinuity_bc(
            bc.face_start, bc.nfaces, offset,
            ncomp_, bdry.d_face_ielem,
            bdry.d_gll_nodes, bdry.d_jacoSFw, conn,
            mesh_->d_jacodet, xrho,
            bc.a, bc.traction,
            field,
            gpu::GPU_MODE
        );
    }
}

} // namespace WaveSem3D