#include "solver/acoustic/AcousticSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "kernels/acoustic.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace WaveSem3D {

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
    if(SIMU_TYPE == 'F' && param_->SAVE_STATE == CheckpointOption::BACKWARD) {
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

    if(param_->SAVE_SEISMO_DISPL) {
        detail::deep_copy(h_seismo_d, seismo_d);
    }
    if(param_->SAVE_SEISMO_PRESSURE) {
        detail::deep_copy(h_seismo_p, seismo_p);
    }
}

} // namespace WaveSem3D
