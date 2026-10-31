#include "fk_coupling/fk_propagator.hpp"

#include "fk_coupling/fk_utils.hpp"

#include <cmath>
#include <iostream>

namespace fk {

// propagator matrix of an elastic layer, Tong et al. (2014) appendix (A8)
void fk_propagator_psv(Cplx om, Cplx eta_alpha, Cplx eta_beta, Real rho, Cplx vs,
                       Real H, Real ray_p, Cplx gamma1, Mat4& Pmat) {
  // ca = (exp(c1) + exp(-c1))/2 and sa = (exp(c1) - exp(-c1))/2 are exactly
  // cosh(c1) and sinh(c1); using them halves the number of complex exp() calls
  const Cplx c1 = om * eta_alpha * H;
  const Cplx ca = std::cosh(c1);
  const Cplx sa = std::sinh(c1); // imaginary part
  const Cplx xa = eta_alpha * sa / ray_p;
  const Cplx ya = ray_p * sa / eta_alpha;
  const Cplx c2 = om * eta_beta * H;
  const Cplx cb = std::cosh(c2); // cos(nu_s h)
  const Cplx sb = std::sinh(c2); // sin(nu_s h) imaginary part
  const Cplx xb = eta_beta * sb / ray_p;
  const Cplx yb = ray_p * sb / eta_beta;

  // layer factors
  const Cplx g1 = gamma1;
  const Cplx mul = rho * vs * vs;
  const Cplx g1_sq = g1 * g1;
  const Cplx two_mul = 2.0 * mul;

  // Tong et al. (2014), appendix (A8)
  // propagation matrix P_n
  Pmat(0, 0) = ca - g1 * cb;
  Pmat(0, 1) = xb - g1 * ya;
  Pmat(0, 2) = (ya - xb) / two_mul;
  Pmat(0, 3) = (cb - ca) / two_mul;
  Pmat(1, 0) = xa - g1 * yb;
  Pmat(1, 1) = cb - g1 * ca;
  Pmat(1, 2) = (ca - cb) / two_mul;
  Pmat(1, 3) = (yb - xa) / two_mul;
  Pmat(2, 0) = two_mul * (xa - g1_sq * yb);
  Pmat(2, 1) = two_mul * g1 * (cb - ca);
  Pmat(2, 2) = ca - g1 * cb;
  Pmat(2, 3) = g1 * yb - xa;
  Pmat(3, 0) = two_mul * g1 * (ca - cb);
  Pmat(3, 1) = two_mul * (xb - g1_sq * ya);
  Pmat(3, 2) = g1 * ya - xb;
  Pmat(3, 3) = cb - g1 * ca;
}

// propagator matrix of an acoustic (fluid) layer
void fk_propagator_ac(Cplx om, Cplx eta_alpha, Real rho, Real H, Real ray_p,
                      Mat4& Qmat) {
  // The cached chains use 4x4 multiplication even though this state is 2x2.
  Qmat.fill(Cplx(0.));
  const Cplx c1 = om * eta_alpha * H;
  const Cplx ca = std::cosh(c1);
  const Cplx sa = std::sinh(c1); // imaginary part
  Qmat(0, 0) = ca;
  Qmat(1, 1) = ca;
  Qmat(0, 1) = sa * eta_alpha * ray_p / rho; // state is (u_z, P / (omega*p))
  Qmat(1, 0) = sa * rho / (ray_p * eta_alpha);
}

// full elastic medium matrix, Tong et al. (2014) appendix
// assumes that height = 0 is the bottom interface
void compute_N_Rayleigh(const std::vector<Real>& alpha, const std::vector<Real>& beta,
                        const std::vector<Real>& mu, const std::vector<Real>& H,
                        int nlayer, Real om, Real ray_p, Real height, Mat4& N_mat) {
  if (nlayer < 1) fk_stop("nlayer has to be larger than or equal to 1");

  // note: vertical incident (p=0) is not handled in Tong et al. explanations.
  if (std::abs(ray_p) < 1.e-15f)
    fk_stop("Invalid ray parameter p (cannot be zero) in compute_N_Rayleigh() routine");

  std::vector<Cplx> eta_alpha(nlayer), eta_beta(nlayer), nu_al(nlayer), nu_be(nlayer);
  std::vector<Real> gamma0(nlayer), gamma1(nlayer), hh(nlayer);

  // vertical wavenumbers, pre-computes factors
  for (int i = 1; i <= nlayer; ++i) {
    const Real alphal = alpha[i - 1]; // vp
    const Real betal = beta[i - 1];   // vs

    // safety check: zero shear velocity case not handled yet
    if (std::abs(betal) < 1.e-15f)
      fk_stop("Invalid shear velocity in compute_N_Rayleigh() routine");

    // P: eta_alpha = -i sqrt(1/alpha^2 - p^2), nu_al = om * eta_alpha
    eta_alpha[i - 1] = Cplx(0.0, -1.0) * std::sqrt(1.0f / (alphal * alphal) - ray_p * ray_p);
    nu_al[i - 1] = om * eta_alpha[i - 1];

    // SV: eta_beta = -i sqrt(1/beta^2 - p^2), nu_be = om * eta_beta
    eta_beta[i - 1] = Cplx(0.0, -1.0) * std::sqrt(1.0f / (betal * betal) - ray_p * ray_p);
    nu_be[i - 1] = om * eta_beta[i - 1];

    // auxiliary variables
    gamma0[i - 1] = 2.0f * betal * betal * ray_p * ray_p;
    gamma1[i - 1] = 1.0f - 1.0f / gamma0[i - 1];
  }

  Mat4 E_mat{};
  // Tong et al. (2014), appendix (A10) E_0: E_mat is not omega dependent
  E_mat(0, 0) = eta_beta[nlayer - 1] / ray_p;
  E_mat(0, 1) = -E_mat(0, 0);
  E_mat(0, 2) = Cplx(1.0, 0.0);
  E_mat(0, 3) = Cplx(1.0, 0.0);

  E_mat(1, 0) = Cplx(1.0, 0.0);
  E_mat(1, 1) = Cplx(1.0, 0.0);
  E_mat(1, 2) = eta_alpha[nlayer - 1] / ray_p;
  E_mat(1, 3) = -E_mat(1, 2);

  // pre-computed factor for half-space (layer with index nlayer)
  const Real mul = mu[nlayer - 1];
  const Real two_mul = 2.0f * mul;

  E_mat(2, 0) = two_mul * gamma1[nlayer - 1];
  E_mat(2, 1) = E_mat(2, 0);
  E_mat(2, 2) = two_mul * eta_alpha[nlayer - 1] / ray_p;
  E_mat(2, 3) = -E_mat(2, 2);
  E_mat(3, 0) = two_mul * eta_beta[nlayer - 1] / ray_p;
  E_mat(3, 1) = -E_mat(3, 0);
  E_mat(3, 2) = E_mat(2, 0);
  E_mat(3, 3) = E_mat(2, 0);

  Real ztop = 0.0f;
  for (int i = 1; i <= nlayer - 1; ++i) ztop += H[i - 1];
  if (height > ztop) {
    std::cout << "FK error: rank " << myrank << std::endl;
    std::cout << "  Z point is located in the air above the surface rather than in the solid!"
              << std::endl;
    std::cout << "  current z : " << height << " max z allowed : " << ztop << std::endl;
    fk_stop("FK invalid height");
  }

  Mat4 G_mat{};
  if (height <= 0.0f) {
    // in lower half space
    // incident, up-going S-wave
    G_mat(0, 0) = std::exp(nu_be[nlayer - 1] * height);
    // reflected, down-going S-wave
    G_mat(1, 1) = std::exp(-nu_be[nlayer - 1] * height);
    // incident, up-going P-wave
    G_mat(2, 2) = std::exp(nu_al[nlayer - 1] * height);
    // reflected, down-going P-wave
    G_mat(3, 3) = std::exp(-nu_al[nlayer - 1] * height);

    // resulting matrix
    matmul(E_mat, G_mat, N_mat);
  } else {
    // in layers
    // determines layer in which the point (given by height) lies
    int ilayer = nlayer;
    for (int j = nlayer - 1; j >= 1; --j) {
      Real s = 0.0f;
      for (int kk = j; kk <= nlayer - 1; ++kk) s += H[kk - 1];
      if (height <= s) {
        ilayer = j;
        break;
      }
    }

    // updates point's layer thicknesses
    for (int i = 0; i < nlayer; ++i) hh[i] = H[i];
    for (int j = ilayer + 1; j <= nlayer - 1; ++j) hh[j - 1] = H[j - 1];
    Real s = 0.0f;
    for (int j = ilayer + 1; j <= nlayer - 1; ++j) s += H[j - 1];
    hh[ilayer - 1] = height - s;

    if (hh[ilayer - 1] < 0.0f) {
      std::cout << "Error: rank " << myrank << " has invalid point height " << hh[ilayer - 1]
                << " at layer " << ilayer << std::endl;
      fk_stop("Error setting layer thickness");
    }

    // compute propagation matrices
    N_mat = E_mat;

    Mat4 tmp;
    for (int j = nlayer - 1; j >= ilayer; --j) {
      // matrix variables (see comments in the Fortran source)
      const Cplx c1 = nu_al[j - 1] * hh[j - 1];
      const Cplx ca = (std::exp(c1) + std::exp(-c1)) / 2.0;
      const Cplx sa = (std::exp(c1) - std::exp(-c1)) / 2.0; // imaginary part
      const Cplx xa = eta_alpha[j - 1] * sa / ray_p;
      const Cplx ya = ray_p * sa / eta_alpha[j - 1];

      const Cplx c2 = nu_be[j - 1] * hh[j - 1];
      const Cplx cb = (std::exp(c2) + std::exp(-c2)) / 2.0;
      const Cplx sb = (std::exp(c2) - std::exp(-c2)) / 2.0;
      const Cplx xb = eta_beta[j - 1] * sb / ray_p;
      const Cplx yb = ray_p * sb / eta_beta[j - 1];

      // layer factors
      const Cplx g1 = gamma1[j - 1];
      const Cplx mul_c = mu[j - 1];
      const Cplx g1_sq = g1 * g1;
      const Cplx two_mul_c = 2.0 * mul_c;

      Mat4 P_layer{};
      P_layer(0, 0) = ca - g1 * cb;
      P_layer(0, 1) = xb - g1 * ya;
      P_layer(0, 2) = (ya - xb) / two_mul_c;
      P_layer(0, 3) = (cb - ca) / two_mul_c;
      P_layer(1, 0) = xa - g1 * yb;
      P_layer(1, 1) = cb - g1 * ca;
      P_layer(1, 2) = (ca - cb) / two_mul_c;
      P_layer(1, 3) = (yb - xa) / two_mul_c;
      P_layer(2, 0) = two_mul_c * (xa - g1_sq * yb);
      P_layer(2, 1) = two_mul_c * g1 * (cb - ca);
      P_layer(2, 2) = ca - g1 * cb;
      P_layer(2, 3) = g1 * yb - xa;
      P_layer(3, 0) = two_mul_c * g1 * (ca - cb);
      P_layer(3, 1) = two_mul_c * (xb - g1_sq * ya);
      P_layer(3, 2) = g1 * ya - xb;
      P_layer(3, 3) = cb - g1 * ca;

      // resulting matrix
      matmul(P_layer, N_mat, tmp);
      scale(tmp, gamma0[j - 1]);
      N_mat = tmp;
    }
  }
}

} // namespace fk
