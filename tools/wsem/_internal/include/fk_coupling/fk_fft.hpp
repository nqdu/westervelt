#ifndef FK_COUPLING_FK_FFT_HPP
#define FK_COUPLING_FK_FFT_HPP

#include "fk_injection.hpp"

#include <vector>

namespace fk {

// Fourier transform, convention FFT --> e^(-i w t)
// inputs AND outputs a complex function (in place, on the buffer pointed to
// by xi); mpow holds the precomputed bit-reversal powers (1-based indexing,
// mpow[i] = 2^(npow-i), i = 1..npow, exact powers of two stored as ints);
// wks are the precomputed twiddle factors per (level, block), see
// build_fft_table
void fft(int npow, Cplx* xi, Real zign, Real dtt, const std::vector<int>& mpow,
         const std::vector<std::vector<Cplx>>& wks);

// inverse Fourier transform -- calls fft then takes the real part
void fft_inv(int npow, Cplx* s, Real zign, Real dtt, Real* r,
             const std::vector<int>& mpow, const std::vector<std::vector<Cplx>>& wks);

// precomputes the twiddle factors wk = (cos(v), -sin(v)) with
// v = zign * 2 pi * FK / lx for every (level, block) of the FFT; the
// factors depend only on npow and zign, so they can be shared by all FFT
// calls of the same size
void build_fft_table(int npow, Real zign, const std::vector<int>& mpow,
                     std::vector<std::vector<Cplx>>& wks);

// restructuring of the spectrum before/after the FFT (Fortran rspec)
void rspec(Cplx* s, int np2);

} // namespace fk

#endif
