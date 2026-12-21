#include "solver/gravity/GravitySolver.hpp"
#include "constants.hpp"
#include "share/mpi/mpi.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/gpu/gpu.hpp"
#include "share/io/VTKWriter.hpp"

#include <fmt/base.h>
#include <fmt/format.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace WaveSem3D
{

// How the reference field of a file was computed, its `reference_scheme` attribute.
// 2: symmetric H (Elasto_Gravity.pdf Eq. 79) and the two-stage reference pressure, the
// fluid first (Eqs. 82-90). Files without the attribute hold a pressure fitted to the
// fluid and the solid at once, whose fluid part is not hydrostatic in 3-D models.
static constexpr int REFERENCE_SCHEME = 2;

/**
 * @brief The gravity fields a snapshot can carry.
 *
 * The [snapshots] fields list is shared by every solver, so each one writes only
 * the names it owns and ignores the rest; that is what lets a single list drive
 * a coupled run.
 */
bool GravitySolver::
has_snapshot_field(const std::string &name)
{
    return name == "phi0"  || name == "p0"   || name == "phi"  || name == "rho0"
        || name == "g_x"   || name == "g_y"  || name == "g_z"  || name == "g_norm";
}

/**
 * @brief Gather one field onto the element-wise buffer the writers take,
 *        shape(mesh->nelmnts, NGLLEM).
 *
 * The gravity physics spans every element -- solid, fluid and vacuum alike --
 * so there is no element offset and no masking: unlike the mechanical solvers,
 * every element has a value here.
 */
void GravitySolver::
assemble_global_field(const std::string &name, Real *glob_field) const
{
    using namespace constants;

    for(int ispec = 0; ispec < mesh_->nelmnts; ispec ++) {
    for(int igll = 0; igll < NGLLEM; igll ++) {
        const size_t idx = static_cast<size_t>(ispec) * NGLLEM + igll;
        const int inode = mesh_->conn(ispec, igll);
        Real value;
        if(name == "phi0") {
            value = h_phi0(inode);
        }
        else if(name == "p0") {
            value = h_p0(inode);
        }
        else if(name == "phi") {
            value = h_phi(inode);
        }
        else if(name == "rho0") {
            value = h_rho_elem_(ispec, igll);
        }
        else if(name == "g_x") {
            value = h_g_node(inode, 0);
        }
        else if(name == "g_y") {
            value = h_g_node(inode, 1);
        }
        else if(name == "g_z") {
            value = h_g_node(inode, 2);
        }
        else if(name == "g_norm") {
            value = std::sqrt(h_g_node(inode,0) * h_g_node(inode,0) +
                              h_g_node(inode,1) * h_g_node(inode,1) +
                              h_g_node(inode,2) * h_g_node(inode,2));
        }
        else {
            value = std::numeric_limits<Real>::quiet_NaN();
        }
        glob_field[idx] = value;
    }}
}

/**
 * @brief Pull the fields a snapshot needs from the device onto their host
 *        mirrors. A no-op without a GPU, where the mirrors are the arrays.
 */
void GravitySolver::
sync_snapshot()
{
    if(!gpu::GPU_MODE) return;

    for(const auto &name : param_->SNAPSHOT_FIELDS) {
        if(name == "phi0")  detail::deep_copy(h_phi0, phi0);
        if(name == "p0")    detail::deep_copy(h_p0, p0);
        if(name == "phi")   detail::deep_copy(h_phi, phi);
        if(name.rfind("g_", 0) == 0) detail::deep_copy(h_g_node, g_node);
    }
}

/**
 * @brief Write the selected gravity fields for step `it`, .vtkhdf or .h5 per
 *        [snapshots].save_type. The file name matches the mechanical solvers'
 *        so a viewer sees one series, with "_grav" to keep them apart.
 */
void GravitySolver::
write_snapshot(int it)
{
    using constants::NGLLEM;

    if(!enabled_) return;

    // only the names this solver owns
    std::vector<std::string> fields;
    for(const auto &name : param_->SNAPSHOT_FIELDS) {
        if(has_snapshot_field(name)) fields.push_back(name);
    }
    if(fields.empty()) return;

    this->sync_snapshot();

    std::vector<Real> buffer_vec(static_cast<size_t>(mesh_->nelmnts) * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    const std::string app = fmt::format("{:0{}d}", it, IO::FORMATTED_SNAPSHOT_BASE);
    const std::string basename = IO::OUTPUT_DIR + "/snap_grav_it" + app;

    if(param_->SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);
        vtkwriter.write_header_volume(filename, param_->SNAPSHOT_HIGH_RESOLUTION);
        for(const auto &name : fields) {
            this->assemble_global_field(name, buffer.data_handle());
            vtkwriter.write_data_volume(buffer.data_handle(), name, filename,
                                        param_->SNAPSHOT_HIGH_RESOLUTION);
        }
    }
    else {
        const std::string filename = basename + ".h5";
        HDF5File fs(filename, "w");
        for(const auto &name : fields) {
            this->assemble_global_field(name, buffer.data_handle());
            fs.put_var(name, buffer.data_handle(), {mesh_->nelmnts, NGLLEM});
        }
        fs.close();
    }
}

/**
 * @brief Save the reference field to the single HDF5 file
 *        "<base>.h5". HDF5File::put_var() concatenates the local arrays of
 *        every rank along axis 0, so all ranks must call this and the mesh
 *        partition must match between the writing and the reading run.
 *
 * HDF5 only sees host memory, so the file is written straight out of the h_
 * mirrors. Without a GPU those alias the solver's own arrays and nothing is
 * copied; with one, the device arrays are staged onto them first. deep_copy2D
 * maps the NGLLEM-wide host rows of H onto its (NGLL3PAD-wide) device rows.
 */
void GravitySolver::
sync_reference_host() const
{
    if(!gpu::GPU_MODE) return;
    detail::deep_copy(h_phi0, phi0);
    detail::deep_copy(h_g_node, g_node);
    detail::deep_copy(h_p0, p0);
    detail::deep_copy2D(h_H, H);
}

void GravitySolver::
write_reference(const std::string &base) const
{
    const std::string fname = IO::OUTPUT_DIR + base + ".h5";

    this->sync_reference_host();

    HDF5File fs(fname, "w");
    fs.put_attr("four_pi_G", &four_pi_G_, 1);
    fs.put_attr("OMEGA", OMEGA_, 3);
    fs.put_attr("reference_scheme", &REFERENCE_SCHEME, 1);
    fs.put_var("phi0", h_phi0.data_handle(), {ndof_});
    fs.put_var("g", h_g_node.data_handle(), {ndof_, constants::NDIM});
    fs.put_var("p0", h_p0.data_handle(), {ndof_});
    fs.put_var("H", h_H.data_handle(),
               {nspec_, constants::NDIM*constants::NDIM, constants::NGLLEM});
    fs.close();

    if(mpi::rank() == 0) {
        fmt::print("GravitySolver: wrote reference field {}.h5\n", base);
    }
}

/**
 * @brief Load the reference field written by write_reference(). All ranks
 *        participate: HDF5File::get_var() scatters each rank's slab back out
 *        of the single file.
 *
 * Reads directly into the h_ mirrors, which without a GPU ARE the solver's
 * arrays; with a GPU they are pushed to the device afterwards.
 */
void GravitySolver::
read_reference(const std::string &base)
{
    const std::string fname = IO::OUTPUT_DIR + base + ".h5";

    if(!IO::sys_inquire(fname)) {
        mpi::abort("GravitySolver::read_reference: missing " + fname +
                   "; run the reference stage (xfwd_grav0) first, or set "
                   "[gravity].reference_file.\n");
    }

    HDF5File fs(fname, "r");
    int scheme = 0;
    if(fs.has_attr("reference_scheme")) fs.get_attr("reference_scheme", &scheme, 1);
    if(scheme != REFERENCE_SCHEME) {
        mpi::abort("GravitySolver::read_reference: " + fname + " holds a reference "
                   "field of scheme " + std::to_string(scheme) + ", this version needs " +
                   std::to_string(REFERENCE_SCHEME) + " (the reference pressure and the "
                   "gravity gradient are computed differently). Rerun xfwd_grav0.\n");
    }
    // The global dataset dimensions are the sum of the local ones, so a run with
    // a different partition or rank count is rejected by get_var() itself.
    fs.get_attr("four_pi_G", &four_pi_G_, 1);
    fs.get_attr("OMEGA", OMEGA_, 3);
    fs.get_var("phi0", h_phi0.data_handle(), {ndof_});
    fs.get_var("g", h_g_node.data_handle(), {ndof_, constants::NDIM});
    fs.get_var("p0", h_p0.data_handle(), {ndof_});
    fs.get_var("H", h_H.data_handle(),
               {nspec_, constants::NDIM*constants::NDIM, constants::NGLLEM});
    fs.close();

    if(gpu::GPU_MODE) {
        detail::deep_copy(phi0, h_phi0);
        detail::deep_copy(g_node, h_g_node);
        detail::deep_copy(p0, h_p0);
        detail::deep_copy2D(H, h_H);
    }

    if(mpi::rank() == 0) {
        fmt::print("GravitySolver: read reference field {}.h5\n", base);
    }
}

} // namespace WaveSem3D
