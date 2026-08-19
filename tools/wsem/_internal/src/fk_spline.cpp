#include "fk_coupling/fk_spline.hpp"

#include <cmath>

namespace fk {

// computes the causal/anti-causal spline coefficients of Sig (in double
// precision internally, stored back in CUSTOM_REAL precision)
void compute_spline_coef_to_store(const std::vector<Real>& Sig, int npts,
                                  std::vector<Real>& spline_coeff,
                                  std::vector<double>& tmp_c) {
  const double error = 1.e-24;
  const double z1 = std::sqrt(3.0) - 2.0;

  // compute pole value
  for (int i = 0; i < npts; ++i)
    tmp_c[i] = static_cast<double>(Sig[i]) * (1.0 - z1) * (1.0 - 1.0 / z1);

  // initialisation causal filter
  int n_init = static_cast<int>(std::ceil(std::log(error) / std::log(std::abs(z1))));

  // check limits: by default is n_init == 42, for very short test simulations
  // this might be larger than npts
  if (n_init > npts) n_init = npts;

  double sumc = tmp_c[0];
  double zn = z1;
  for (int i = 1; i <= n_init; ++i) {
    sumc = sumc + zn * tmp_c[i - 1];
    zn = zn * z1;
  }
  tmp_c[0] = sumc;

  // causal filter
  for (int i = 2; i <= npts; ++i) tmp_c[i - 1] = tmp_c[i - 1] + z1 * tmp_c[i - 2];

  // initialisation anti-causal filter
  tmp_c[npts - 1] = (z1 / (z1 - 1.0)) * tmp_c[npts - 1];
  for (int i = npts - 1; i >= 1; --i) tmp_c[i - 1] = z1 * (tmp_c[i] - tmp_c[i - 1]);

  // store spline coeff in CUSTOM_REAL precision
  for (int i = 0; i < npts; ++i) spline_coeff[i] = static_cast<Real>(tmp_c[i]);
}

} // namespace fk
