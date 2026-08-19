#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "kernels/acoustic.hpp"
#include "share/gpu/gpu.hpp"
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
    if(gpu::GPU_MODE) {
        h_stf_adj = pool_.addHost<Real>("AcousticSolver/h_stf_adj", nrecvs, NDIM, param.nt);
    } else {
        h_stf_adj = View(stf_adj.data_handle(), nrecvs, NDIM, param.nt);
    }
    detail::fill(h_stf_adj, 0);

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
        if(gpu::GPU_MODE) pool_.eraseHost("AcousticSolver/h_stf_adj");
        return;
    }

    const int nprocs = mpi::size();
    const int myrank = mpi::rank();
    int phyid = static_cast<int>(MaterialType::FLUID);
    std::string adjname = IO::OUTPUT_DIR + "/seismograms_adj_" + IO::PHYSICS_SUFFIX[phyid] + ".h5";
    HDF5File fs(adjname, "r");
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
    if(gpu::GPU_MODE) pool_.eraseHost("AcousticSolver/h_stf_adj");
}

void AcousticSolver::write_final_slice() const
{
    const std::string filename = IO::OUTPUT_DIR + "/TMP/final.fl.h5";
    HDF5File fs(filename, "w");

    detail::deep_copy(h_chi, chi);
    detail::deep_copy(h_dchi, dchi);
    detail::deep_copy(h_ddchi, ddchi);

    fs.put_var("chi", h_chi.data_handle(), {ndof});
    fs.put_var("dchi", h_dchi.data_handle(), {ndof});
    fs.put_var("ddchi", h_ddchi.data_handle(), {ndof});
    fs.close();
}

void AcousticSolver::read_final_slice()
{
    const std::string filename = IO::OUTPUT_DIR + "/TMP/final.fl.h5";
    HDF5File fs(filename, "r");

    fs.get_var("chi", h_chi.data_handle(), {ndof});
    fs.get_var("dchi", h_dchi.data_handle(), {ndof});
    fs.get_var("ddchi", h_ddchi.data_handle(), {ndof});
    fs.close();

    detail::deep_copy(chi, h_chi);
    detail::deep_copy(dchi, h_dchi);
    detail::deep_copy(ddchi, h_ddchi);
}

void AcousticSolver::finalize()
{
    if(param.SAVE_STATE == CheckpointOption::BACKWARD) {
        this->write_final_slice();
    }
    if(wfio_ptr) {
        wfio_ptr->close();
    }
}

void AcousticSolver::sync_host()
{
    detail::deep_copy(h_chi, chi);
    detail::deep_copy(h_dchi, dchi);
    detail::deep_copy(h_ddchi, ddchi);
    detail::deep_copy2D(h_displ, displ);

    if(param.SAVE_SEISMO_DISPL) {
        detail::deep_copy(h_seismo_d, seismo_d);
    }
    if(param.SAVE_SEISMO_PRESSURE) {
        detail::deep_copy(h_seismo_p, seismo_p);
    }
}

} // namespace WaveSem3D
