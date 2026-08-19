#include "fk_coupling/fk_injection.hpp"

namespace fk {

// ---------------------------------------------------------------------------
// module state (as in the Fortran module fk_injection)
// ---------------------------------------------------------------------------

int myrank = 0;
int NSTEP = 0;
Real deltat = 0.0f;
std::string FKMODEL_FILE = "fk_model";

int nlayer = 0;
int NF_FOR_STORING = 0, NF_FOR_FFT = 0, NPOW_FOR_FFT = 0, NP_RESAMP = 0,
    NPOW_FOR_INTERP = 0;
int NPTS_STORED = 0, NPTS_INTERP = 0;

Real Z_REF_for_FK = 0.0f;

int type_kpsv_fk = 0;
Real xx0 = 0.0f, yy0 = 0.0f, zz0 = 0.0f, ff0 = 0.0f, tt0 = 0.0f,
     tmax_fk = 0.0f, freq_sampling_fk = 0.0f, amplitude_fk = 0.0f;
Real phi_FK = 0.0f, theta_FK = 0.0f;

std::vector<Real> alpha_FK, beta_FK, rho_FK, mu_FK, h_FK;

FArray3 displ_FK, Tract_FK, pressure_FK;

Real sigma0_bak = 0.0f;
std::vector<Real> Tdelay_vec;

std::vector<Real> xx, yy, zz, xi1, xim, bdlambdamu;

std::vector<Real> nmx, nmy, nmz;

bool verbose = true;
std::vector<char> is_point_el_override;
std::vector<int> point_loc_override;

bool mpi_initialized = false;

// ---------------------------------------------------------------------------
// FArray3
// ---------------------------------------------------------------------------

void FArray3::resize(int n1, int n2, int klo, int khi) {
  n1_ = n1;
  n2_ = n2;
  klo_ = klo;
  khi_ = khi;
  data_.assign(static_cast<std::size_t>(n1) * n2 * (khi - klo + 1), 0.0f);
}

void FArray3::fill(Real v) { std::fill(data_.begin(), data_.end(), v); }

Real& FArray3::operator()(int i, int j, int k) { return data_[index(i, j, k)]; }

const Real& FArray3::operator()(int i, int j, int k) const {
  return data_[index(i, j, k)];
}

} // namespace fk
