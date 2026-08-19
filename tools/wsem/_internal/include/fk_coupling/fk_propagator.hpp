#ifndef FK_COUPLING_FK_PROPAGATOR_HPP
#define FK_COUPLING_FK_PROPAGATOR_HPP

#include "fk_injection.hpp"

namespace fk {

// propagator matrix of an elastic layer, Tong et al. (2014) appendix (A8)
// om may be complex (complex-frequency damping, see sigma0 in fk_core)
void fk_propagator_psv(Cplx om, Cplx eta_alpha, Cplx eta_beta, Real rho, Real vs,
                       Real H, Real ray_p, Cplx gamma1, Mat4& Pmat);

// propagator matrix of an acoustic (fluid) layer
void fk_propagator_ac(Cplx om, Cplx eta_alpha, Real rho, Real H, Real ray_p,
                      Mat4& Qmat);

// full elastic medium matrix (kept for completeness; unused by the current
// FK routine, which inlines the same algebra)
void compute_N_Rayleigh(const std::vector<Real>& alpha, const std::vector<Real>& beta,
                        const std::vector<Real>& mu, const std::vector<Real>& H,
                        int nlayer, Real om, Real ray_p, Real height, Mat4& N_mat);

// Fortran matmul semantics; C must not alias A or B
inline void matmul(const Mat4& A, const Mat4& B, Mat4& C) {
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      Cplx s = 0.0;
      for (int k = 0; k < 4; ++k) s += A(i, k) * B(k, j);
      C(i, j) = s;
    }
  }
}

inline void matmul(const Mat4& A, const Vec4& b, Vec4& c) {
  for (int i = 0; i < 4; ++i) {
    Cplx s = 0.0;
    for (int k = 0; k < 4; ++k) s += A(i, k) * b(k);
    c(i) = s;
  }
}

// element-wise scaling (Fortran: M * gamma0)
inline void scale(Mat4& M, Cplx s) {
  for (auto& e : M.v) e *= s;
}
inline void scale(Mat4& M, Real s) {
  for (auto& e : M.v) e *= static_cast<double>(s);
}

} // namespace fk

#endif
