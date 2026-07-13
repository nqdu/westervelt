#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"

#include <fmt/core.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D {

void AcousticSolver::read_adj_source()
{
    using namespace constants;

    if(nrecvs <= 0 || param.nt <= 0) {
        return;
    }

    View<Real,3> h_stf_adj;
    if(gpu_mode_) {
        h_stf_adj = dm_host_.add<Real>("AcousticSolver/h_stf_adj", nrecvs, NDIM, param.nt);
    } else {
        h_stf_adj = View(stf_adj.data_handle(), nrecvs, NDIM, param.nt);
    }
    detail::memset(h_stf_adj, 0);

    if(!param.SEISMO_FORMAT_AS_H5) {
        std::vector<Real> buffer(param.nt * 2, (Real)0.0);
        const std::vector<char> comp{'X','Y','Z'};
        for(int ir = 0; ir < nrecvs; ++ir) {
            const std::string filename = IO::OUTPUT_DIR + "/" + recv_names[ir] + ".BXP.adj.bin";
            std::ifstream fp(filename, std::ios::binary);
            if(!fp.is_open()) {
                throw std::runtime_error("AcousticSolver::read_adj_source cannot open " + filename);
            }
            fp.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size() * sizeof(Real)));
            fp.close();

            for(int it = 0; it < param.nt; ++it) {
                h_stf_adj(ir, 0, it) = buffer[it * 2 + 1];
            }
        }

        detail::deep_copy(stf_adj, h_stf_adj);
        if(gpu_mode_) dm_host_.erase("AcousticSolver/h_stf_adj");
        return;
    }

    const int nprocs = mpi::size();
    const int myrank = mpi::rank();
    HDF5File fs(IO::SEISMO_ADJ_H5_FILE, "r");
    for(int irank = 0; irank < nprocs; ++irank) {
        if(myrank == irank) {
            for(int ir = 0; ir < nrecvs; ++ir) {
                fs.get_var(recv_names[ir] + "/BXP", &h_stf_adj(ir, 0, 0), {param.nt, 1}, myrank);
            }
        }
        mpi::barrier_all();
    }
    fs.close();
    detail::deep_copy(stf_adj, h_stf_adj);
    if(gpu_mode_) dm_host_.erase("AcousticSolver/h_stf_adj");
}

void AcousticSolver::assemble_global_field(const std::string &name, Real *glob_field) const
{
    using constants::NGLLEM;

    for(int ispec = 0; ispec < nspec; ++ispec) {
        for(int igll = 0; igll < NGLLEM; ++igll) {
            const size_t idx_glob = static_cast<size_t>(ispec + elem_offset_) * NGLLEM + igll;
            const int inode = h_conn(ispec, igll);

            Real value = std::numeric_limits<Real>::quiet_NaN();
            if(name == "displ_x") {
                value = h_displ_(ispec, 0, igll);
            } else if(name == "displ_y") {
                value = h_displ_(ispec, 1, igll);
            } else if(name == "displ_z") {
                value = h_displ_(ispec, 2, igll);
            } else if(name == "displ_norm") {
                const Real ux = h_displ_(ispec, 0, igll);
                const Real uy = h_displ_(ispec, 1, igll);
                const Real uz = h_displ_(ispec, 2, igll);
                value = std::sqrt(ux * ux + uy * uy + uz * uz);
            } else if(name == "pressure") {
                value = -h_ddchi_(inode);
            } else if(name.find("veloc") != std::string::npos ||
                      name.find("accel") != std::string::npos ||
                      name.find("strain") != std::string::npos) {
                value = (Real)0.0;
            }

            glob_field[idx_glob] = value;
        }
    }
}

void AcousticSolver::write_snapshot(int it)
{
    using constants::NGLLEM;

    if(!param.SAVE_SNAPSHOT) {
        return;
    }

    bool need_ddchi = false;
    bool need_displ = false;
    for(const auto &field_name : param.SNAPSHOT_FIELDS) {
        if(field_name == "pressure") {
            need_ddchi = true;
        }
        if(field_name.find("displ") != std::string::npos) {
            need_displ = true;
        }
    }

    if(need_ddchi) {
        detail::deep_copy(h_ddchi_, ddchi);
    }
    if(need_displ) {
        detail::deep_copy2D(h_displ_, displ);
    }

    std::vector<Real> buffer_vec(mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    int num = static_cast<int>(std::pow(10, 6)) + it;
    std::string app = std::to_string(num).erase(0, 1);
    const std::string basename = IO::OUTPUT_DIR + "/snap_it" + app;

    if(param.SAVE_SNAP_AS_VTK) {
        const std::string filename = basename + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);
        vtkwriter.write_header_volume(filename, param.SNAPSHOT_HIGH_RESOLUTION);

        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            this->assemble_global_field(field_name, buffer.data_handle());
            vtkwriter.write_data_volume(buffer.data_handle(), field_name, filename, param.SNAPSHOT_HIGH_RESOLUTION);
        }
    } else {
        const std::string filename = basename + ".h5";
        HDF5File fs(filename, "w");
        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            this->assemble_global_field(field_name, buffer.data_handle());
            fs.put_var(field_name, buffer.data_handle(), {mesh_->nelmnts, NGLLEM});
        }
        fs.close();
    }
}

void AcousticSolver::write_final_slice() const
{
    const std::string filename = IO::OUTPUT_DIR + "/TMP/final.fl.h5";
    HDF5File fs(filename, "w");

    detail::deep_copy(h_chi_, chi);
    detail::deep_copy(h_dchi_, dchi);
    detail::deep_copy(h_ddchi_, ddchi);

    fs.put_var("chi", h_chi_.data_handle(), {ndof});
    fs.put_var("dchi", h_dchi_.data_handle(), {ndof});
    fs.put_var("ddchi", h_ddchi_.data_handle(), {ndof});
    fs.close();
}

void AcousticSolver::read_final_slice()
{
    const std::string filename = IO::OUTPUT_DIR + "/TMP/final.fl.h5";
    HDF5File fs(filename, "r");

    fs.get_var("chi", h_chi_.data_handle(), {ndof});
    fs.get_var("dchi", h_dchi_.data_handle(), {ndof});
    fs.get_var("ddchi", h_ddchi_.data_handle(), {ndof});
    fs.close();

    detail::deep_copy(chi, h_chi_);
    detail::deep_copy(dchi, h_dchi_);
    detail::deep_copy(ddchi, h_ddchi_);
}

void AcousticSolver::finalize()
{
    if(param.SAVE_ABS_FIELD) {
        this->write_final_slice();
    }
    if(wfio_ptr) {
        wfio_ptr->close();
    }
}

void AcousticSolver::sync_host()
{
    detail::deep_copy(h_chi_, chi);
    detail::deep_copy(h_dchi_, dchi);
    detail::deep_copy(h_ddchi_, ddchi);
    detail::deep_copy2D(h_displ_, displ);

    if(param.SAVE_SEISMO_DISPL) {
        detail::deep_copy(h_seismo_d_, seismo_d);
    }
    if(param.SAVE_SEISMO_PRESSURE) {
        detail::deep_copy(h_seismo_p_, seismo_p);
    }
}

} // namespace WaveSem3D
