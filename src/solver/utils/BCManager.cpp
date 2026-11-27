#include "solver/utils/BCManager.hpp"
#include "share/io/IO.hpp"
#include "constants.hpp"
#include "mesh/MaterialType.hpp"
#include "kernels/bc_impl.hpp"

#include "share/gpu/gpu.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/format.h>
#include <filesystem>
#include <algorithm>
#include <unordered_set>

namespace WaveSem3D
{

void BoundaryBCBase ::
initialize(const std::string &name_in, const BoundaryFaces &bdry_in,
            int physics_id, int ncomp_in, int nt, int nt_dump,
            const uint8_t *enable_phys)
{
    // read nt/nt_dump from for this boundary condition
    using namespace constants;

    // backup
    name = name_in;
    nt_ = nt;
    nt_dump_ = nt_dump;
    bdry_ptr = &bdry_in;
    face_ranges.clear();
    nfaces = 0;
    if(physics_id == PHYSICS_ID_GLOBAL) {
        // this solver spans every enabled material type rather than one of them,
        // so its faces are the union of theirs
        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; ++iph) {
            if(enable_phys != nullptr && enable_phys[iph] == 0) continue;
            const int start = bdry_in.face_ptr[iph];
            const int count = bdry_in.face_ptr[iph + 1] - start;
            if(count > 0) {
                face_ranges.emplace_back(start, count);
                nfaces += count;
            }
        }
        face_start = face_ranges.empty() ? 0 : face_ranges.front().first;
    } else {
        face_start = bdry_in.face_ptr[physics_id];
        nfaces = bdry_in.face_ptr[physics_id + 1] - face_start;
        if(nfaces > 0) face_ranges.emplace_back(face_start, nfaces);
    }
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
 * @param param         run config: nt, it_begin (the global step of the first row read),
 *                      and SAVE_STATE (a subsampled forward field needs no bc to rebuild it)
 * @param physics_id    Physics id for this boundary condition
 * @param simu_type_in  Simulation type, 'F' for forward, 'C' for reconstruction and 'A' for adjoint
 * @param ncomp_in      Number of components for this boundary condition, e.g., 3 for 3D vector field
 * @param enable_phys   Material types this solver spans, nullptr for those of the mesh
 * @param nstages_in    read() calls per time step, rk_ptr->nstages under RK and 1 otherwise
 */
void BCManager::
initialize(const Mesh &mesh,const SolverConfig &param_in,int physics_id,char simu_type_in,
           int ncomp_in,const uint8_t *enable_phys, int nstages_in)
{
    // load module 
    using namespace constants;

    // save a copy of input mesh pointer
    mesh_ = &mesh;
    simu_type_ = simu_type_in;
    ncomp_ = ncomp_in;
    nstages_ = nstages_in;
    nread_ = 0;
    physics_id_ = physics_id;
    for(size_t i = 0; i < enable_phys_.size(); ++i) {
        enable_phys_[i] = enable_phys != nullptr ? enable_phys[i] : mesh.has_material[i];
    }

    // print info
    int myrank = mpi::rank();

    // check gpu mode
    gpu_mode_ = gpu::GPU_MODE;

    // this job's steps, and the I/O block length and disabled surfaces from config.yaml
    nt_ = param_in.nt;
    it_begin_ = param_in.it_begin;
    YAML::Node param =  YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &bc_node = param["simulation"]["boundary_conditions"];
    nt_dump_ = bc_node["nt_dump"].as<int>();

    // surfaces the user switched off, no boundary condition is built on them
    std::unordered_set<std::string> disabled_bcs;
    if(bc_node["disabled_bcs"].IsDefined()) {
        auto names = bc_node["disabled_bcs"].as<std::vector<std::string>>();
        disabled_bcs.insert(names.begin(), names.end());
    }
    auto is_disabled = [&](const std::string &bc_name) {
        if(disabled_bcs.count(bc_name) == 0) return false;
        if(myrank == 0) fmt::print("BC on surface {} disabled by config, skip ...\n", bc_name);
        return true;
    };


    // get suffix for current physics_id, and get the filename for boundary condition fields.
    // PHYSICS_ID_GLOBAL is not indexable into PHYSICS_SUFFIX -- it spans every type
    // rather than being one of them -- so it carries its own name.
    std::string suffix = "_" + (physics_id_ == PHYSICS_ID_GLOBAL
                                    ? IO::HEAT_SUFFIX
                                    : IO::PHYSICS_SUFFIX[physics_id_]);

    // get flag if we need to open the file
    bool need_open_file = false;
    if(simu_type_ == 'F') {
        need_open_file = true; // we always need to open the file for forward simulation, as we need to read the boundary condition fields
    } 
    else if (simu_type_ == 'C') {
        // the forward wavefield was saved as a whole, so no bc is needed to rebuild it
        const bool save_fwd = param_in.SAVE_STATE == CheckpointOption::SUBSAMPLE;
        if(!save_fwd) {
            need_open_file = true; // we need to open the file for reconstruction if we don't save the forward wavefield, as we need to read the boundary condition fields
        }
        else {
            need_open_file = false; // we don't need to open the file for reconstruction if we save the forward wavefield, as we can read the boundary condition fields from the saved forward wavefield
        }
    } 
    else {
        need_open_file = false; // we don't need to open the file for adjoint simulation, as we don't need to read the boundary condition fields
    }
    need_external_file_ = need_open_file; // save the flag for later use
    rows_forward_ = simu_type_ == 'F' || param_in.SAVE_STATE == CheckpointOption::CKPOINTING;

    // warp a function to check if the file exists and has the correct size
    auto check_file_ = [&](const std::string &filename, int64_t nelemnts,
                           std::unique_ptr<WavefieldIO> &io_ptr) {
        // is anything stored for this boundary condition at all? decided
        // collectively, so that every rank takes the same branch below
        int64_t nelemnts_all = 0;
        mpi::allreduce(&nelemnts, &nelemnts_all, 1, MPI_SUM);
        if(nelemnts_all == 0) return;

        // WavefieldIO gives every rank a private file holding one record per stage,
        // see read() (nt_dump only sets how many steps it buffers per transfer, it
        // does not pad the file). The file may cover a longer run than this job: the
        // job reads its own rows it_begin*nstages .. (it_begin + nt)*nstages - 1. A
        // rank owning no face of this surface has no file at all.
        if(nelemnts > 0) {
            const std::string rank_file = filename + ".rank." + mpi::rankstr();
            const size_t record_size = static_cast<size_t>(nelemnts) * sizeof(Real);
            const size_t nrecords_needed = static_cast<size_t>(it_begin_ + nt_) *
                                           static_cast<size_t>(nstages_);
            if(!std::filesystem::exists(rank_file)) {
                mpi::abort_rank(mpi::rank(),
                    fmt::format("Error: BC file {} does not exist!", rank_file));
            }
            size_t actual_size = std::filesystem::file_size(rank_file);
            if (actual_size % record_size != 0 || actual_size / record_size < nrecords_needed) {
                mpi::abort_rank(mpi::rank(),
                    fmt::format("Error: BC file {} holds {} bytes, {} records of {} bytes; "
                                "this job needs at least {} records ((it_begin + nstep) * nstages)!",
                                rank_file, actual_size, actual_size / record_size,
                                record_size, nrecords_needed));
            }
        }

        // open the file for reading. Boundary fields are always collated
        // (every stage saved); a forward run and a checkpoint replay read them
        // in time order, a backward run consumes them back to front.
        char order = rows_forward_ ? 'F' : 'B';
        io_ptr->open(nelemnts, filename, nt_ * nstages_, nt_dump_ * nstages_, 'r', 0, order,
                     static_cast<int64_t>(it_begin_) * nstages_);
    };

    // initialize boundary conditions. every surface named "<kind>" or "<kind>_*" is
    // one boundary condition of that kind; a surface holding no face of this physics
    // (e.g. "dirichlet_el" seen by the acoustic solver) is silently dropped.
    auto &bs_all = mesh.boundary_surfaces;

    // dirichlet
    for(const auto &bc_name : this->collect_bc_names_("dirichlet")) {
        // if disabled or adjoint simulation, as dirichlet BC is fixed in adjoint simulation, we skip it
        if(is_disabled(bc_name) || simu_type_ == 'A') continue;
        auto &bdry = bs_all.at(bc_name);

        // init
        DirichletBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_, enable_phys_.data());
        if(!bc.is_enabled) continue; // no face of this physics on that surface

        // get filename and check if the file exists
        if(need_open_file) {
            std::string filename = IO::BCFIELD_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_ *  3; // 3 for u,v,a
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.u = pool_.addDevice<Real>(bc_name + "_u", nfaces,NGLLSF,ncomp_);
            bc.v = pool_.addDevice<Real>(bc_name + "_v", nfaces,NGLLSF,ncomp_);
            bc.a = pool_.addDevice<Real>(bc_name + "_a", nfaces,NGLLSF,ncomp_);
            detail::fill(bc.u, 0);
            detail::fill(bc.v, 0);
            detail::fill(bc.a, 0);
        }

        if(myrank == 0) fmt::print("Dirichlet BC enabled on surface {} ...\n", bc_name);
        dirichlet_bcs.push_back(std::move(bc));
    }
    if(dirichlet_bcs.empty() && myrank == 0) {
        fmt::print("No Dirichlet BC enabled, skip ...\n");
    }

    // neumann
    for(const auto &bc_name : this->collect_bc_names_("neumann")) {
        // if disabled or adjoint simulation, as neumann BC is free in adjoint simulation, we skip it
        if(is_disabled(bc_name) || simu_type_ == 'A') continue;
        auto &bdry = bs_all.at(bc_name);

        // init
        NeumannBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_, enable_phys_.data());
        if(!bc.is_enabled) continue;

        if(need_open_file) {
            std::string filename = IO::BCFIELD_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for traction
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.traction = pool_.addDevice<Real>(bc_name + "_traction", nfaces,NGLLSF,ncomp_);
            detail::fill(bc.traction, 0);
        }

        if(myrank == 0) fmt::print("Neumann BC enabled on surface {} ...\n", bc_name);
        neumann_bcs.push_back(std::move(bc));
    }
    if(neumann_bcs.empty() && myrank == 0) {
        fmt::print("No Neumann BC enabled, skip ...\n");
    }

    // discontinuity
    for(const auto &bc_name : this->collect_bc_names_("discontinuity")) {
        // if disabled or adjoint simulation, as discontinuity BC is fixed in adjoint simulation, we skip it
        if(is_disabled(bc_name) || simu_type_ == 'A') continue;
        auto &bdry = bs_all.at(bc_name);

        // init
        DiscontinuityBC bc;
        bc.initialize(bc_name, bdry, physics_id_, ncomp_, nt_, nt_dump_, enable_phys_.data());
        if(!bc.is_enabled) continue;

        // the strain/displacement kernels take a single weak discontinuity record
        // (see BCManager::discontinuity_bc), so several of them cannot be
        // combined yet -- bail out instead of silently dropping all but the first.
        if(discontinuity_bc.is_enabled) {
            mpi::abort("Error: only one discontinuity boundary surface is supported, found "
                       + discontinuity_bc.name + " and " + bc_name + "!\n");
        }

        if(need_open_file) {
            std::string filename = IO::BCFIELD_DIR + bc_name + suffix + ".bin";
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_ * 3; // 3 for u,a,traction
            check_file_(filename, n, bc.io_ptr);

            // resize the boundary condition fields
            int nfaces = bc.nfaces;
            bc.u = pool_.addDevice<Real>(bc_name + "_u", nfaces,NGLLSF,ncomp_);
            bc.a = pool_.addDevice<Real>(bc_name + "_a", nfaces,NGLLSF,ncomp_);
            bc.traction = pool_.addDevice<Real>(bc_name + "_traction", nfaces,NGLLSF,ncomp_);
            detail::fill(bc.u, 0);
            detail::fill(bc.a, 0);
            detail::fill(bc.traction, 0);
        }

        if(myrank == 0) fmt::print("Discontinuity BC enabled on surface {} ...\n", bc_name);
        discontinuity_bc = std::move(bc);
    }
    if(!discontinuity_bc.is_enabled && myrank == 0) {
        fmt::print("No Discontinuity BC enabled, skip ...\n");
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
    const bool is_global = (physics_id_ == PHYSICS_ID_GLOBAL);
    int offset = is_global ? 0 : mesh_->elem_offset[physics_id_];
    int nspec = is_global ? mesh_->nelmnts : mesh_->elem_counts[physics_id_];
    auto is_active_element = [&](int ielem) {
        if(!is_global) {
            return ielem >= offset && ielem < offset + nspec;
        }
        // spans every enabled material type, so an element is active if any of
        // them owns it
        const int nphys = static_cast<int>(MaterialType::SIZE);
        for(int iph = 0; iph < nphys; ++iph) {
            if(enable_phys_[iph] == 0) continue;
            const int start = mesh_->elem_offset[iph];
            const int count = mesh_->elem_counts[iph];
            if(ielem >= start && ielem < start + count) return true;
        }
        return false;
    };

    int ndof = 0;
    for(int i = 0; i < nspec; i ++) {
        for(int j = 0; j < NGLLEM; j ++) {
            if(h_conn(i,j) > ndof) {
                ndof = h_conn(i,j);
            }
        }
    }
    ndof += 1; // as h_conn is 0-based

    // mark the nodes of every face of the named surfaces
    const auto &bs_all = mesh_->boundary_surfaces;
    auto mark_surface = [&](const std::string &name, std::vector<uint8_t> &mark) {
        auto &bdry = bs_all.at(name);
        for(int iface = 0; iface < bdry.nfaces; iface ++) {
            int ielem = bdry.face_ielem(iface);
            if(!is_active_element(ielem)) {
                continue;
            }
            int ispec = ielem - offset;
            for(int igll2 = 0; igll2 < NGLLSF; igll2 ++) {
                int igll3 = bdry.gll_nodes(iface,igll2);
                mark[h_conn(ispec,igll3)] = 1;
            }
        }
    };

    // ---- fixed nodes: clamped to zero by apply_fixed -------------------------
    // "fixed" (or "free" in a fluid) surfaces. every surface named "<kind>" or
    // "<kind>_*" counts, which covers both the per-physics split ("fixed_el") and
    // user named surfaces ("fixed_bottom"). A Dirichlet surface is NOT a fixed one
    // in a forward/backward run -- it carries its own values -- but the adjoint
    // run drops the Dirichlet BCs (see initialize()) and holds those surfaces at
    // zero instead, so there they join the fixed nodes.
    std::vector<uint8_t> temp(ndof, 0);
    std::vector<std::string> bc_names = {"fixed"};
    if(physics_id_ == (int)MaterialType::FLUID) {
        bc_names = {"free"};
    }
    if(simu_type_ == 'A') {
        bc_names.push_back("dirichlet");
    }
    for(const auto &bc_name : bc_names) {
        for(const auto &name : this->collect_bc_names_(bc_name)) {
            mark_surface(name, temp);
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

    // ---- constrained nodes: fixed plus the enabled Dirichlet BCs -------------
    // every dof whose value is prescribed, i.e. an identity row of an implicit
    // operator (apply_identity). Only the BCs initialize() kept, so a disabled
    // Dirichlet surface is left free, exactly as apply_dirichlet leaves it.
    std::vector<uint8_t> temp_con = temp;
    for(const auto &bc : dirichlet_bcs) {
        mark_surface(bc.name, temp_con);
    }

    // node lists, host -> device
    auto build_list = [&](const std::vector<uint8_t> &mark, const std::string &key) {
        std::vector<int> ids;
        for(int i = 0; i < ndof; i ++) {
            if(mark[i] == 1) ids.push_back(i);
        }
        const int npts = static_cast<int>(ids.size());
        View<int,1> list = pool_.addDevice<int>(key, npts);
        detail::deep_copy(list, View<const int,1>(ids.data(), npts));
        return list;
    };
    fixed_bc_nodes       = build_list(temp,     "BCManager/fixed_bc_nodes");
    constrained_bc_nodes = build_list(temp_con, "BCManager/constrained_bc_nodes");

    int nfixed_loc = static_cast<int>(fixed_bc_nodes.extent(0));
    int ncon_loc   = static_cast<int>(constrained_bc_nodes.extent(0));
    int nfixed_all = 0, ncon_all = 0;
    mpi::allreduce(&nfixed_loc, &nfixed_all, 1, MPI_SUM);
    mpi::allreduce(&ncon_loc, &ncon_all, 1, MPI_SUM);
    if(mpi::rank() == 0) {
        fmt::print("Fixed BC enabled, total fixed nodes = {}, "
                   "constrained (fixed + Dirichlet) nodes = {}\n", nfixed_all, ncon_all);
    }
}


void BCManager::
prepare_discontinuity_bc_(View<const int,2> h_conn)
{
    using namespace constants;

    if(!need_external_file_) {
        return; // if we don't need to read from external file, we don't need to prepare discontinuity bc
    }

    // create index map for adding displ to field
    int offset = mesh_->elem_offset[physics_id_];
    int nspec = mesh_->elem_counts[physics_id_];

    if(discontinuity_bc.is_enabled) {
        auto &bc = discontinuity_bc;
        const auto &bdry = *bc.bdry_ptr;

        // allocate lookup arrays
        std::vector<int> h_elem_lookup_vec(nspec);
        View<int,1> h_elem_lookup(h_elem_lookup_vec.data(), nspec);
        for(int ispec = 0; ispec < nspec; ispec ++) {
            h_elem_lookup[ispec] = -1; // initialize to -1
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
                h_conn_wd(ispec_wd,igll3) = iface0 * NGLLSF + igll2; // map to weak discontinuity node index
            }
        }

        int N = NGLLEM;
        if(gpu::GPU_MODE) {
            N = gpu::NGLL3PAD; // pad to 32 for GPU
        }

        // copy h_elem_lookup and h_conn_wd to device
        bc.elem_lookup = pool_.addDevice<int>("BCManager/" + bc.name + "_elem_lookup", nspec);
        detail::deep_copy(bc.elem_lookup, h_elem_lookup);
        bc.conn = pool_.addDevice<int>("BCManager/" + bc.name + "_conn_wd", nspec_wd, N);
        detail::deep_copy2D(bc.conn, h_conn_wd);
    }
}

void BCManager::prepare_arrays(View<const int,2> h_conn)
{
    using namespace constants;

    // fixed bc
    this -> prepare_fixed_bc_(h_conn);

    // discontinuity bc
    this -> prepare_discontinuity_bc_(h_conn);
}

bool BCManager::next_row_(BoundaryBCBase &bc)
{
    // backward: stepping state f to f-1 needs row f-1. So the last row only
    // duplicates the final state, and the state before the first step has no row
    if(!rows_forward_) {
        if(nread_ == 0) bc.io_ptr->read();
        if(nread_ == nt_ - 1) return false;
        bc.io_ptr->read();
        return true;
    }

    bc.io_ptr->read();
    return true;
}

/**
 * @brief restart the boundary fields at step `it` of this job (0 <= it < nt)
 *
 * A checkpointing reconstruction replays its segments last to first, each one
 * forward from its checkpoint, so before replaying the segment that starts at step
 * `it` the files go back to row it*nstages. The next read() then loads the first
 * stage of step `it`, as in the forward run.
 */
void BCManager::seek(int it)
{
    if(!need_external_file_) return;
    if(!rows_forward_) {
        mpi::abort("BCManager::seek() needs the boundary files read in time order "
                   "(a forward run or a checkpointing reconstruction)\n");
    }
    const int row = it * nstages_;
    for(auto &bc : dirichlet_bcs) {
        if(bc.is_enabled) bc.io_ptr->seek(row);
    }
    for(auto &bc : neumann_bcs) {
        if(bc.is_enabled) bc.io_ptr->seek(row);
    }
    if(discontinuity_bc.is_enabled) discontinuity_bc.io_ptr->seek(row);
    nread_ = row;
}

/**
 * @brief load the boundary fields of the next stage, once per stage
 *
 * Row it*nstages + istage of a file holds the fields at the END of that stage,
 *
 *     t0 + (it-1)*dt + gamma[istage+1]*dt,   gamma[nstages] = 1
 *
 * Newmark (nstages = 1, row `it` at t0 + it*dt) is the plain case. Under RK the
 * rows start just after t0 - dt and end at t0 + (nt-1)*dt. A run starts from rest
 * at t0 - dt, so every boundary field has to vanish there and has no row.
 *
 * Both schemes call this at the top of each stage, before its update: the stage
 * moves the state to the time of the row, rk_update() / newmark_update() impose its
 * u and v there, and the forces that follow use its a, traction and discontinuity
 * fields.
 *
 * A job of a split run (simulation.it_begin > 0) starts at row it_begin*nstages of the
 * same files. Nothing is carried over: the first stage reads its own row, and under
 * RK the loads of the previous evaluation are inside the restored y_rhs.
 */
void BCManager::read()
{
    using constants::NGLLSF;

    // the fields only live on disk when an external file was opened in initialize()
    if(!need_external_file_) return;

    // read boundary condition fields from file if the boundary condition has non-zero faces
    for(auto &bc : dirichlet_bcs) {
        if(!bc.is_enabled) continue;
        int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for u,v,a
        if(!this->next_row_(bc)) {
            detail::fill(bc.u, 0);
            detail::fill(bc.v, 0);
            detail::fill(bc.a, 0);
            continue;
        }
        const auto buf = bc.io_ptr->buffer();
        detail::deep_copy(
            View(bc.u.data_handle(), n),
            View(buf.data_handle(), n)
        );
        detail::deep_copy(
            View(bc.v.data_handle(), n),
            View(buf.data_handle() + n, n)
        );
        detail::deep_copy(
            View(bc.a.data_handle(), n),
            View(buf.data_handle() + 2 * n, n)
        );
    }
    for(auto &bc : neumann_bcs) {
        if(!bc.is_enabled) continue;
        if(!this->next_row_(bc)) {
            detail::fill(bc.traction, 0);
            continue;
        }
        const auto buf = bc.io_ptr->buffer();
        int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for traction
        detail::deep_copy(
            View(bc.traction.data_handle(), n),
            View(buf.data_handle(), n)
        );
    }
    if(discontinuity_bc.is_enabled) {
        auto &bc = discontinuity_bc;
        if(!this->next_row_(bc)) {
            detail::fill(bc.u, 0);
            detail::fill(bc.a, 0);
            detail::fill(bc.traction, 0);
        }
        else {
            const auto buf = bc.io_ptr->buffer();
            int64_t n = static_cast<int64_t>(bc.nfaces) * NGLLSF * ncomp_; // 3 for u,a,traction
            detail::deep_copy(
                View(bc.u.data_handle(), n),
                View(buf.data_handle(), n)
            );
            detail::deep_copy(
                View(bc.a.data_handle(), n),
                View(buf.data_handle() + n, n)
            );
            detail::deep_copy(
                View(bc.traction.data_handle(), n),
                View(buf.data_handle() + 2 * n, n)
            );
        }
    }
    nread_ += 1;
}


void BCManager::
apply_dirichlet(
    View<Real,2> field, View<const int,2> conn,
    int deriv)
{
    // a global-domain solver indexes its field over the whole mesh, so no offset
    int offset = physics_id_ == PHYSICS_ID_GLOBAL ? 0 : mesh_->elem_offset[physics_id_];

    for(const auto &bc : dirichlet_bcs) {
        if(bc.nfaces <= 0) continue;
        auto &bdry = *bc.bdry_ptr;
        const auto bc_field = (deriv == 0) ? bc.u : (deriv == 1) ? bc.v : bc.a;

        int bc_face_offset = 0;
        for(const auto &range : bc.face_ranges) {
            const int face_start = range.first;
            const int nfaces = range.second;
            if(nfaces <= 0) continue;
            View<const Real,3> bc_view(
                bc_field.data_handle() + static_cast<int64_t>(bc_face_offset) * constants::NGLLSF * ncomp_,
                nfaces, constants::NGLLSF, ncomp_);
            // the DEVICE mirrors, as apply_neumann and apply_discontinuity_force
            // already use: under gpu_mode the kernel dereferences these on the
            // device, and handing it bdry.face_ielem / bdry.gll_nodes (host
            // allocations) faults with an illegal-address error. Outside gpu_mode
            // BoundaryFaces::to_device aliases d_* to the host views, so this is
            // the same array there.
            kernels::apply_dirichlet_bc(
                face_start, nfaces, offset,
                ncomp_, bdry.d_face_ielem,
                bdry.d_gll_nodes, conn,
                bc_view,
                field,
                gpu::GPU_MODE
            );
            bc_face_offset += nfaces;
        }
    }
}

void BCManager::
apply_neumann(
    View<Real,2> field, View<const int,2> conn)
{
    // a global-domain solver indexes its field over the whole mesh, so no offset
    int offset = physics_id_ == PHYSICS_ID_GLOBAL ? 0 : mesh_->elem_offset[physics_id_];

    for(const auto &bc : neumann_bcs) {
        if(bc.nfaces <= 0) continue;
        auto &bdry = *bc.bdry_ptr;

        int bc_face_offset = 0;
        for(const auto &range : bc.face_ranges) {
            const int face_start = range.first;
            const int nfaces = range.second;
            if(nfaces <= 0) continue;
            View<const Real,3> traction_view(
                bc.traction.data_handle() + static_cast<int64_t>(bc_face_offset) * constants::NGLLSF * ncomp_,
                nfaces, constants::NGLLSF, ncomp_);
            kernels::apply_traction_bc(
                face_start, nfaces, offset,
                ncomp_, bdry.d_face_ielem,
                bdry.d_gll_nodes, bdry.d_jacoSFw, conn,
                traction_view,
                field,
                gpu::GPU_MODE
            );
            bc_face_offset += nfaces;
        }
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

/**
 * @brief identity rows: field = source at every constrained dof (fixed and Dirichlet)
 */
void BCManager::
apply_identity(View<const Real,2> source, View<Real,2> field)
{
    if(constrained_bc_nodes.extent(0) <= 0) return;

    kernels::apply_dirichlet_identity(
        constrained_bc_nodes,
        source,
        field,
        gpu::GPU_MODE
    );
}

/**
 * @brief zero every constrained dof (fixed and Dirichlet), the P of a symmetric elimination
 */
void BCManager::
apply_constrained_zero(View<Real,2> field)
{
    if(constrained_bc_nodes.extent(0) <= 0) return;

    kernels::apply_dirichlet_zero(
        constrained_bc_nodes,
        field,
        gpu::GPU_MODE
    );
}

void BCManager::
apply_discontinuity_force(
    View<const Real,2> mass_wd,
    View<Real,2> field, View<const int,2> conn)
{
    // get offset
    int offset = mesh_->elem_offset[physics_id_];

    // apply the discontinuity boundary condition to the field
    if(discontinuity_bc.nfaces > 0) { // nothing on this rank otherwise
        const auto &bc = discontinuity_bc;
        auto &bdry = *bc.bdry_ptr;

        kernels::apply_discontinuity_bc(
            bc.face_start, bc.nfaces, offset,
            ncomp_, bdry.d_face_ielem,
            bdry.d_gll_nodes, bdry.d_jacoSFw, conn,
            mass_wd,
            bc.a, bc.traction,
            field,
            gpu::GPU_MODE
        );
    }
}

} // namespace WaveSem3D