#include "fk_coupling/fk_spline.hpp"

#include <cmath>

namespace fk {

// computes the causal/anti-causal spline coefficients of Sig (in double
// precision internally, stored back in CUSTOM_REAL precision)
void compute_spline_coef_to_store(const std::vector<Real>& Sig, int npts,
                                  std::vector<Real>& spline_coeff,
                                  std::vector<double>& tmp_c) {
  if (npts < 2) {
    if (npts == 1) spline_coeff[0] = Sig[0];
    return;
  }
  const double z1 = std::sqrt(3.0) - 2.0;
  for (int i = 0; i < npts; ++i)
    tmp_c[i] = static_cast<double>(Sig[i]) * (1.0-z1) * (1.0-1.0/z1);

  // Exact causal and anti-causal initialization for mirror boundaries.
  // The old causal loop counted sample zero twice and omitted sample n_init.
  const double end = std::pow(z1, npts-1);
  double sum = tmp_c[0] + end * tmp_c[npts-1];
  double power = z1;
  for (int i = 1; i < npts-1 && i <= 48; ++i) {
    sum += (power + std::pow(z1, 2*(npts-1)-i)) * tmp_c[i];
    power *= z1;
  }
  tmp_c[0] = sum / (1.0 - end*end);
  for (int i = 1; i < npts; ++i) tmp_c[i] += z1*tmp_c[i-1];
  tmp_c[npts-1] = z1/(z1*z1-1.0)*(z1*tmp_c[npts-2]+tmp_c[npts-1]);
  for (int i = npts-2; i >= 0; --i) tmp_c[i] = z1*(tmp_c[i+1]-tmp_c[i]);

  // store spline coeff in CUSTOM_REAL precision
  for (int i = 0; i < npts; ++i) spline_coeff[i] = static_cast<Real>(tmp_c[i]);
}

} // namespace fk
