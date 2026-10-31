#ifndef FK_COUPLING_FK_INJECTION_HPP
#define FK_COUPLING_FK_INJECTION_HPP

#include <complex>
#include <cstddef>
#include <string>
#include <vector>

namespace fk {

// mirrors the Fortran module fk_injection
using Real = float;                // CUSTOM_REAL = 4
using Cplx = std::complex<double>; // CUSTOM_CMPLX = 8

constexpr int CUSTOM_REAL = 4;
constexpr int IMAIN = 6;
constexpr int NGLLSQUARE = 25;
constexpr double PI = 3.141592653589793;
constexpr double TINYVAL = 1.e-9;

// 4x4 complex matrix with flat, contiguous storage (row-major); no nested
// containers, so the compiler can keep it in registers / SIMD lanes
struct Mat4 {
  Cplx v[16];

  Cplx& operator()(int i, int j) { return v[i * 4 + j]; }
  const Cplx& operator()(int i, int j) const { return v[i * 4 + j]; }

  void fill(Cplx val) {
    for (int i = 0; i < 16; ++i) v[i] = val;
  }
  void set_identity() {
    fill(Cplx(0.0, 0.0));
    v[0] = v[5] = v[10] = v[15] = Cplx(1.0, 0.0);
  }
};

// complex 4-vector
struct Vec4 {
  Cplx v[4];

  Cplx& operator()(int i) { return v[i]; }
  const Cplx& operator()(int i) const { return v[i]; }

  void fill(Cplx val) {
    for (int i = 0; i < 4; ++i) v[i] = val;
  }
};

// mixed-precision arithmetic helpers: std::complex<double> does not
// accept float operands directly, while the Fortran code freely mixes
// real*4 values with complex*8 expressions
inline Cplx operator*(Cplx lhs, Real rhs) {
  return lhs * static_cast<double>(rhs);
}
inline Cplx operator*(Real lhs, Cplx rhs) {
  return static_cast<double>(lhs) * rhs;
}
inline Cplx operator/(Cplx lhs, Real rhs) {
  return lhs / static_cast<double>(rhs);
}
inline Cplx operator/(Real lhs, Cplx rhs) {
  return static_cast<double>(lhs) / rhs;
}

// 3-D array with Fortran 1-based indexing on the first two axes and explicit
// Fortran bounds on the slowest (k) axis, matching declarations such as
//   displ_FK(THREE, np, -NP_RESAMP:NF_FOR_STORING+NP_RESAMP)
// The layout is column-major (i fastest), as in Fortran.
class FArray3 {
 public:
  FArray3() = default;

  // n1, n2: first two (1-based) dimensions; klo, khi: Fortran bounds of the
  // slowest axis (e.g. -NP_RESAMP and NF_FOR_STORING+NP_RESAMP)
  void resize(int n1, int n2, int klo, int khi);
  void fill(Real v);

  int n1() const { return n1_; }
  int n2() const { return n2_; }
  int klo() const { return klo_; }
  int khi() const { return khi_; }

  // i, j are 1-based; k must lie in [klo, khi]
  Real& operator()(int i, int j, int k);
  const Real& operator()(int i, int j, int k) const;

  const std::vector<Real>& data() const { return data_; }
  std::vector<Real>& data() { return data_; }
  std::size_t size() const { return data_.size(); }

 private:
  std::size_t index(int i, int j, int k) const {
    return (static_cast<std::size_t>(k - klo_) * n2_ + (j - 1)) * n1_ + (i - 1);
  }

  int n1_ = 0, n2_ = 0, klo_ = 0, khi_ = 0;
  std::vector<Real> data_;
};

// ---------------------------------------------------------------------------
// module state (as in the Fortran module fk_injection)
// ---------------------------------------------------------------------------

extern int myrank;
extern int NSTEP;
extern Real deltat;
extern std::string FKMODEL_FILE;

// FK elastic
extern int nlayer;
extern int NF_FOR_STORING, NF_FOR_FFT, NPOW_FOR_FFT, NP_RESAMP, NPOW_FOR_INTERP;
extern int NPTS_STORED, NPTS_INTERP;

extern Real Z_REF_for_FK;

// source
extern int type_kpsv_fk; // incident wave type: 1 == P-wave, 2 == SV-wave
extern Real xx0, yy0, zz0, ff0, tt0, tmax_fk, freq_sampling_fk, amplitude_fk;
extern Real phi_FK, theta_FK;

// model
extern std::vector<Real> alpha_FK, beta_FK, rho_FK, mu_FK, h_FK;

// Optional intrinsic attenuation; empty quality-factor arrays mean lossless.
// Kjartansson constant Q is the default; finite-SLS spectra remain selectable.
// SLS frequencies are angular (rad/s); tau arrays are positive Q=1 fits.
struct Attenuation {
  std::string model = "kjartansson";
  std::vector<double> qkappa, qmu, w_solid, tau_solid, w_fluid, tau_fluid;
  double freq_ref = 1., fmin = .01, fmax = 1.;
  void set_model(std::string name);
  void validate(int layers) const;
  Cplx response(Cplx om, double q, bool compliance) const;
};
extern Attenuation attenuation;

// FK output fields
extern FArray3 displ_FK, Tract_FK, pressure_FK, accel_FK;

// complex-frequency damping (sigma0) state
extern Real sigma0_bak;
extern std::vector<Real> Tdelay_vec;

// work arrays / material parameters at the discontinuity points
extern std::vector<Real> xx, yy, zz, xi1, xim, bdlambdamu;

// face normals
extern std::vector<Real> nmx, nmy, nmz;

// console output: when false, the FK solver and model reader stay silent
extern bool verbose;

// optional per-point elastic/fluid classification; when its size equals the
// number of points, FK uses it instead of the internal per-point layer scan
extern std::vector<char> is_point_el_override;

// optional per-point layer override; when its size equals the number of
// points and point_loc_override[ipt] > 0, FK uses it directly as ilayer
// instead of scanning for the layer from the point's z coordinate
extern std::vector<int> point_loc_override;

// set to true right after MPI_Init (used by exit_mpi_without_rank)
extern bool mpi_initialized;

} // namespace fk

#endif
