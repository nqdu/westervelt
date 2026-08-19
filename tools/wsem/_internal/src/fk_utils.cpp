#include "fk_coupling/fk_utils.hpp"

#include "fk_coupling/fk_injection.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

#ifdef FK_USE_MPI
#include <mpi.h>
#endif

namespace fk {

void flush_stdout() {
  // checks default stdout unit
  std::cout << std::flush;
  std::fflush(stdout);
}

void exit_mpi_without_rank(const std::string& error_msg) {
  // write error message to screen
  std::cout << error_msg << std::endl;
  std::cout << "Error detected, aborting MPI..." << std::endl;

  // flushes possible left-overs from print-statements
  flush_stdout();

  // abort execution
#ifdef FK_USE_MPI
  if (mpi_initialized) {
    MPI_Abort(MPI_COMM_WORLD, 30);
  }
#else
  (void)mpi_initialized;
#endif
  std::abort();
}

void fk_stop(const std::string& msg) {
  std::cerr << msg << std::endl;
  std::cerr.flush();
  std::fflush(stderr);
  throw std::runtime_error(msg);
}

} // namespace fk
