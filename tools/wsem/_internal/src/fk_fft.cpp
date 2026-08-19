#include "fk_coupling/fk_fft.hpp"

#include "fk_coupling/fk_utils.hpp"

#include <cmath>

namespace fk {

namespace {
constexpr Real TWO_PI = PI * 2.0f;
} // namespace

// Fourier transform
// This inputs AND outputs a complex function.
// The convention is FFT --> e^(-iwt)
// numerical factor for Plancherel theorem: planch_fac = dble(NPT * dt * dt)
void fft(int npow, Cplx* xi, Real zign, Real dtt, const std::vector<int>& mpow,
         const std::vector<std::vector<Cplx>>& wks) {
  // hardwired maximum of 30 levels
  if (npow > 30) fk_stop("error: the FK FFT routine has a hardwired maximum of 30 levels");

  const int lx = 1 << npow;

  for (int l = 1; l <= npow; ++l) {
    const int nblock = 1 << (l - 1);
    const int lblock = lx / nblock;
    const int lbhalf = lblock / 2;

    const std::vector<Cplx>& wks_l = wks[l];
    for (int iblock = 1; iblock <= nblock; ++iblock) {
      // - sign: MATLAB convention: forward e^{-i om t}
      // + sign: engineering convention: forward e^{i om t}
      const Cplx wk = wks_l[iblock - 1]; // precomputed twiddle factor
      const int istart = lblock * (iblock - 1);

      for (int i = 1; i <= lbhalf; ++i) {
        const int j = istart + i;
        const int jh = j + lbhalf;
        const Cplx q = xi[jh - 1] * wk;
        xi[jh - 1] = xi[j - 1] - q;
        xi[j - 1] = xi[j - 1] + q;
      }
    }
  }

  int k = 0;
  for (int j = 1; j <= lx; ++j) {
    if (k < j) {
      const Cplx hold = xi[j - 1];
      xi[j - 1] = xi[k];
      xi[k] = hold;
    }

    int ii;
    for (ii = 1; ii <= npow; ++ii) {
      if (k < mpow[ii]) break;
      k = k - mpow[ii];
    }
    if (ii > npow) ii = npow; // loop completed without break
    k = k + mpow[ii];
  }

  // final steps deal with dt factors
  if (zign > 0.0f) {
    // FORWARD FFT
    for (int i = 0; i < lx; ++i) xi[i] = xi[i] * dtt; // multiplication by dt
  } else {
    // REVERSE FFT
    const Real flx = static_cast<Real>(lx) * dtt;
    const Real inv_of_flx = 1.0f / flx;
    for (int i = 0; i < lx; ++i) xi[i] = xi[i] * inv_of_flx; // division by dt
  }
}

// precomputes the twiddle factors for all (level, block) pairs of the FFT
void build_fft_table(int npow, Real zign, const std::vector<int>& mpow,
                     std::vector<std::vector<Cplx>>& wks) {
  const Real lx = static_cast<Real>(1 << npow);
  wks.assign(npow + 1, std::vector<Cplx>());
  for (int l = 1; l <= npow; ++l) {
    const int nblock = 1 << (l - 1);
    std::vector<Cplx>& w = wks[l];
    w.resize(nblock);

    int k = 0;
    for (int iblock = 1; iblock <= nblock; ++iblock) {
      const Real v = static_cast<Real>(zign * TWO_PI * k / lx); // Fourier convention
      w[iblock - 1] = Cplx(std::cos(v), -std::sin(v)); // sign change to -sin(v) or sin(v)

      int ii;
      for (ii = 2; ii <= npow; ++ii) {
        if (k < mpow[ii]) break;
        k = k - mpow[ii];
      }
      if (ii > npow) ii = npow; // loop completed without break
      k = k + mpow[ii];
    }
  }
}

// inverse Fourier transform -- calls fft
void fft_inv(int npow, Cplx* s, Real zign, Real dtt, Real* r,
             const std::vector<int>& mpow, const std::vector<std::vector<Cplx>>& wks) {
  const int nsmp = 1 << npow;
  const int nhalf = nsmp / 2;

  rspec(s, nhalf);                  // restructuring
  fft(npow, s, zign, dtt, mpow, wks); // Fourier transform

  for (int i = 0; i < nsmp; ++i) r[i] = static_cast<Real>(s[i].real()); // take the real part
}

void rspec(Cplx* s, int np2) {
  const int n1 = np2 + 1;

  s[n1 - 1] = Cplx(0.0, 0.0);
  s[0] = Cplx(s[0].real(), 0.0);

  for (int i = 1; i <= np2; ++i) {
    s[np2 + i - 1] = std::conj(s[np2 + 2 - i - 1]);
  }
}

} // namespace fk
