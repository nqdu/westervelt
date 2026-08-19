#ifndef FK_COUPLING_FK_MODEL_HPP
#define FK_COUPLING_FK_MODEL_HPP

#include "fk_injection.hpp"

namespace fk {

// reads the FK model input file (Fortran ReadFKModelInput)
void ReadFKModelInput();

// determines the sizes of the FK working arrays (Fortran
// find_size_of_working_arrays)
void find_size_of_working_arrays(Real deltat, Real freq_sampling_fk,
                                 Real& tmax_fk, int& NF_FOR_STORING,
                                 int& NF_FOR_FFT, int& NPOW_FOR_INTERP,
                                 int& NP_RESAMP, Real& DF_FK);

} // namespace fk

#endif
