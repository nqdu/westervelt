#ifndef FK_COUPLING_FK_UTILS_HPP
#define FK_COUPLING_FK_UTILS_HPP

#include <string>

namespace fk {

// flushes pending output on stdout (Fortran flush_stdout)
void flush_stdout();

// prints an error message and aborts, using MPI_Abort when MPI is initialized
// (Fortran exit_MPI_without_rank)
[[noreturn]] void exit_mpi_without_rank(const std::string& error_msg);

// prints an error message and throws std::runtime_error (Fortran stop);
// the Python bindings translate it into a Python exception
[[noreturn]] void fk_stop(const std::string& msg);

} // namespace fk

#endif
