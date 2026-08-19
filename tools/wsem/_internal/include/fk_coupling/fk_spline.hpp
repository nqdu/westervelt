#ifndef FK_COUPLING_FK_SPLINE_HPP
#define FK_COUPLING_FK_SPLINE_HPP

#include "fk_injection.hpp"

#include <vector>

namespace fk {

// computes the causal/anti-causal spline coefficients of Sig
// (Fortran compute_spline_coef_to_store); tmp_c is a work array of npts
// double-precision entries
void compute_spline_coef_to_store(const std::vector<Real>& Sig, int npts,
                                  std::vector<Real>& spline_coeff,
                                  std::vector<double>& tmp_c);

} // namespace fk

#endif
