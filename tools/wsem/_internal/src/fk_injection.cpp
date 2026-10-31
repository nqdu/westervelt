#include "fk_coupling/fk_injection.hpp"

#include <cmath>
#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace fk {

Attenuation attenuation;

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

FArray3 displ_FK, Tract_FK, pressure_FK, accel_FK;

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

namespace fk {
void Attenuation::set_model(std::string name) {
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if(name != "kjartansson" && name != "sls")
    throw std::invalid_argument("FK attenuation: model must be 'kjartansson' or 'sls'");
  model = name;
}
void Attenuation::validate(int layers) const {
  if(model != "kjartansson" && model != "sls")
    throw std::invalid_argument("FK attenuation: model must be 'kjartansson' or 'sls'");
  for(const auto* q : {&qkappa,&qmu}) {
    if(!q->empty() && q->size()!=static_cast<size_t>(layers))
      throw std::invalid_argument("FK attenuation: Q arrays must have nlayer entries");
    for(double v:*q) if(!(v>0.)) throw std::invalid_argument("FK attenuation: Q must be positive or infinity");
  }
  if(!(std::isfinite(freq_ref) && freq_ref>0.))
    throw std::invalid_argument("FK attenuation: reference frequency must be finite and positive");
  if(model == "kjartansson") return;
  if(!(std::isfinite(fmin) && std::isfinite(fmax) && fmin>0. && fmax>=fmin))
    throw std::invalid_argument("FK attenuation: invalid SLS frequency band");
  for(int fluid=0; fluid<2; ++fluid) {
    const auto& w=fluid?w_fluid:w_solid;
    const auto& t=fluid?tau_fluid:tau_solid;
    if(w.size()!=t.size()) throw std::invalid_argument("FK attenuation: spectrum sizes differ");
    for(size_t p=0;p<w.size();++p)
      if(!(std::isfinite(w[p]) && w[p]>0. && std::isfinite(t[p]) && t[p]>=0.) || (p && w[p]<=w[p-1]))
        throw std::invalid_argument("FK attenuation: require positive increasing frequencies and nonnegative strengths");
  }
}
Cplx Attenuation::response(Cplx om, double q, bool compliance) const {
  if(!(q>0.)) throw std::invalid_argument("FK attenuation: Q must be positive or infinity");
  if(std::isinf(q)) return 1.;
  if(model == "kjartansson") {
    // exp(+i omega t): M/M0 = (i omega/omega0)^alpha / cos(pi alpha/2),
    // alpha = 2 atan(1/Q)/pi. M0 is the real storage modulus at omega0.
    // The principal power is analytic on the FK contour omega-i*sigma:
    // i*(omega-i*sigma) lies in the right half-plane for sigma > 0.
    const double alpha = 2.*std::atan(1./q)/PI;
    const Cplx modulus = std::pow(Cplx(0.,1.)*om/(2.*PI*freq_ref),alpha)
                        / std::cos(.5*PI*alpha);
    return compliance ? Cplx(1.)/modulus : modulus;
  }
  const auto& w=compliance?w_fluid:w_solid;
  const auto& t=compliance?tau_fluid:tau_solid;
  if(w.empty()) throw std::invalid_argument("FK attenuation: finite Q requires an SLS spectrum");
  const double wc=2.*PI*std::sqrt(fmin*fmax);
  double delta=1., previous=0., band=1., sum=1.;
  Cplx response=1.;
  for(size_t p=0;p<w.size();++p) {
    const double tau=(compliance?-1.:1.)*t[p]/q, half=.5*tau;
    if(!(1.-half>0.)) throw std::invalid_argument("FK attenuation: nonpassive strength correction");
    delta *= (1.+previous)/(1.-half);
    const double strength=delta*tau;
    previous=half;
    band += strength*wc*wc/(w[p]*w[p]+wc*wc);
    sum += strength;
    const Cplx iw=Cplx(0.,1.)*om;
    response += strength*iw/(w[p]+iw);
  }
  const double disp=1.+2./(PI*q)*std::log(std::sqrt(fmin*fmax)/freq_ref);
  if(!(disp>0. && band>0. && sum>0.)) throw std::invalid_argument("FK attenuation: nonpositive material response");
  return response*(compliance?1./disp:disp)/band;
}
} // namespace fk
