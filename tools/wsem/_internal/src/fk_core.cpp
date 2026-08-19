#include "fk_coupling/fk_core.hpp"

#include "fk_coupling/fk_fft.hpp"
#include "fk_coupling/fk_propagator.hpp"
#include "fk_coupling/fk_spline.hpp"
#include "fk_coupling/fk_utils.hpp"

#include <cmath>
#include <iostream>

namespace fk {

namespace {
constexpr Real zign_neg = -1.0f;
constexpr Real THRESHOLD_VS = 1.0e-6f;
constexpr int taper_nlength = 20;
} // namespace

// FK elastic + acoustic solver
void FK(const std::vector<Real>& vp, const std::vector<Real>& vs,
        const std::vector<Real>& rho, const std::vector<Real>& H,
        int nlayer, Real Tg, Real ray_p, Real phi, Real x0, Real y0, Real z0,
        Real t0, Real dt, int npts, int npt, int kpsv, int& NF_FOR_STORING,
        int& NPOW_FOR_FFT, int NP_RESAMP, Real DF_FK, bool comp_stress) {
  constexpr int nvar = 5;

  // initializations: time domain resampling
  const Real df = DF_FK;
  const int nf2 = NF_FOR_STORING + 1; // number of positive frequency sample points
  const int nf = 2 * NF_FOR_STORING;  // number of total frequencies after symmetrisation
  int npts2 = nf;                     // number of samples in time series

  int npow = static_cast<int>(std::ceil(std::log(static_cast<double>(npts2)) /
                                        std::log(2.0)));
  npts2 = 1 << npow;
  NPOW_FOR_FFT = npow;

  // number of points for resampled vector
  const int npoints2 = NP_RESAMP * (npts2 - 1) + 1;

  const Real dt_fk = 1.0f / (df * (npts2 - 1));
  const Real f_Nyquist = 1.0f / (2.0f * dt); // Nyquist frequency of specfem time series

  // user output
  if (myrank == 0 && verbose) {
    std::cout << "\n"
              << "  Entering the FK synthetics program:\n"
              << "    Number of samples stored for FK solution = " << NF_FOR_STORING << "\n"
              << "    Number of points used for FFT            = " << npts2 << "\n"
              << "    Total time length used for FK            = "
              << t0 + (npts2 - 1) * dt_fk << " (s)\n"
              << "\n"
              << "    simulation Nyquist frequency             = " << f_Nyquist << " (Hz)\n"
              << "    FK time step                             = " << dt_fk << "\n"
              << "    FK frequency step                        = " << df << "\n"
              << "    power of 2 for FFT                       = " << npow << "\n";
    flush_stdout();
  }

  std::vector<Real> fvec(nf2, 0.0f);
  for (int ii = 1; ii <= nf2; ++ii) fvec[ii - 1] = (ii - 1) * df;

  // pulsation and apodization window per frequency (shared by all points)
  std::vector<Real> omvec(nf2), stf_apod(nf2);
  for (int ii = 1; ii <= nf2; ++ii) {
    omvec[ii - 1] = static_cast<Real>(2.0 * PI * fvec[ii - 1]);
    const Real x = omvec[ii - 1] * Tg / 2.0f;
    stf_apod[ii - 1] = std::exp(-x * x);
  }

  std::vector<Cplx> coeff(2 * nf2, Cplx(0.0, 0.0));
  std::vector<Cplx> field_f(static_cast<std::size_t>(nf) * nvar, Cplx(0.0, 0.0));
  std::vector<Real> field(static_cast<std::size_t>(npts2) * nvar, 0.0f);
  std::vector<Real> dtmp(npts, 0.0f);

  std::vector<Real> tmp_t1(npts2, 0.0f);
  std::vector<Real> tmp_t2(npts2, 0.0f);
  std::vector<double> tmp_c(npts2, 0.0);

  NPTS_STORED = npts2;
  NPTS_INTERP = npoints2;

  const int nn = static_cast<int>(-t0 / dt);

  // bit-reversal powers, mpow[i] = 2^(npow-i), i = 1..npow (1-based);
  // exact powers of two, kept as integers for the FFT
  std::vector<int> mpow(32, 0);
  for (int i = 1; i <= npow; ++i) mpow[i] = 1 << (npow - i);

  // twiddle factors of the FFT (identical for every point and column)
  std::vector<std::vector<Cplx>> wks;
  build_fft_table(npow, zign_neg, mpow, wks);

  // check if top layers are in fluid material
  int ilayer_ac = 0;
  bool have_fluid_layer = false;
  for (int j = nlayer; j >= 1; --j) {
    if (vs[j - 1] < THRESHOLD_VS) {
      ilayer_ac = j;
      have_fluid_layer = true;
      break;
    }
  }

  // check no elastic layers for ilayer < ilayer_ac
  if (have_fluid_layer && ilayer_ac > 1) {
    Real vs_sum = 0.0f;
    for (int j = 1; j <= ilayer_ac; ++j) vs_sum += vs[j - 1];
    if (vs_sum / ilayer_ac > THRESHOLD_VS) {
      if (myrank == 0 && verbose)
        std::cout
            << "Also check the FK model, make sure fluid layers are on the top of elastic layers\n";
      fk_stop("FK: invalid model");
    }
  }

  // check location of each point (an external classification overrides the
  // internal per-point layer scan, e.g. a surface-level el/ac decision)
  std::vector<char> is_point_el(npt, 1);
  if (is_point_el_override.size() == static_cast<std::size_t>(npt)) {
    is_point_el = is_point_el_override;
  } else {
    const bool have_point_loc_override =
        point_loc_override.size() == static_cast<std::size_t>(npt);
    for (int ipt = 1; ipt <= npt; ++ipt) {
      int ilayer;
      if (have_point_loc_override && point_loc_override[ipt - 1] > 0) {
        ilayer = point_loc_override[ipt - 1];
      } else {
        ilayer = nlayer;
        for (int j = nlayer - 1; j >= 1; --j) {
          Real s = 0.0f;
          for (int k = j; k <= nlayer - 1; ++k) s += H[k - 1];
          if (zz[ipt - 1] <= s) {
            ilayer = j;
            break;
          }
        }
      }
      if (ilayer <= ilayer_ac) is_point_el[ipt - 1] = 0;
    }
  }

  if (have_fluid_layer) {
    if (myrank == 0 && verbose) std::cout << "FK simulation: acoustic + elastic\n";
  } else {
    if (myrank == 0 && verbose) std::cout << "FK simulation: elastic\n";
  }

  // compute temporary variables
  std::vector<Cplx> eta_alpha(nlayer), eta_beta(nlayer), gamma0(nlayer), gamma1(nlayer);
  for (int i = 1; i <= nlayer; ++i) {
    eta_alpha[i - 1] =
        Cplx(0.0, -1.0) * std::sqrt(1.0f / (vp[i - 1] * vp[i - 1]) - ray_p * ray_p);
    gamma0[i - 1] = 2.0f * vs[i - 1] * vs[i - 1] * ray_p * ray_p;
    if (vs[i - 1] < THRESHOLD_VS) {
      gamma1[i - 1] = Cplx(0.0, 0.0);
      eta_beta[i - 1] = Cplx(0.0, 0.0);
    } else {
      gamma1[i - 1] = Cplx(1.0, 0.0) - Cplx(1.0, 0.0) / gamma0[i - 1];
      eta_beta[i - 1] =
          Cplx(0.0, -1.0) * std::sqrt(1.0f / (vs[i - 1] * vs[i - 1]) - ray_p * ray_p);
    }
  }

  if (myrank == 0 && verbose) {
    std::cout << "    starting from " << nn << " points before time 0\n";
    flush_stdout();
  }

  // amplitude in half space
  Cplx C_3(0.0, 0.0);
  Real C_1 = 0.0f;
  Cplx eta_p(0.0, 0.0), eta_s(0.0, 0.0);
  if (kpsv == 1) { // P-SV
    C_3 = amplitude_fk * Cplx(0.0, 1.0) * ray_p * vp[nlayer - 1]; // amp. of incoming P in the bot. layer
    eta_p = std::sqrt(1.0f / (vp[nlayer - 1] * vp[nlayer - 1]) - ray_p * ray_p); // vertical slowness
    if (myrank == 0 && verbose)
      std::cout << "  Incoming P : C_3,  ray_p, eta = " << C_3 << ", " << ray_p << ", "
                << eta_p << "\n";
  } else { // SV-wave
    // for C_2 = sin(inc) (u=[cos(inc), sin(inc)])
    C_1 = amplitude_fk * ray_p * vs[nlayer - 1]; // amp. of incoming S in the bot. layer
    eta_s = std::sqrt(1.0f / (vs[nlayer - 1] * vs[nlayer - 1]) - ray_p * ray_p); // vertical slowness
    if (myrank == 0 && verbose)
      std::cout << "  Incoming S :  C_1,  ray_p, eta = " << C_1 << ", " << ray_p << ", "
                << eta_s << "\n";
  }

  // E matrix, Tong et al. (2014) appendix (A10) E_0
  // note: E_mat is not omega dependent
  const Real two_mul = 2.0f * rho[nlayer - 1] * vs[nlayer - 1] * vs[nlayer - 1];
  Mat4 E_mat;
  E_mat.fill(Cplx(1.0, 0.0));

  E_mat(0, 0) = eta_beta[nlayer - 1] / ray_p;
  E_mat(0, 1) = -E_mat(0, 0);
  E_mat(1, 2) = eta_alpha[nlayer - 1] / ray_p;
  E_mat(1, 3) = -E_mat(1, 2);
  E_mat(2, 0) = two_mul * gamma1[nlayer - 1];
  E_mat(2, 1) = E_mat(2, 0);
  E_mat(2, 2) = two_mul * eta_alpha[nlayer - 1] / ray_p;
  E_mat(2, 3) = -E_mat(2, 2);
  E_mat(3, 0) = two_mul * eta_beta[nlayer - 1] / ray_p;
  E_mat(3, 1) = -E_mat(3, 0);
  E_mat(3, 2) = E_mat(2, 0);
  E_mat(3, 3) = E_mat(2, 0);

  // -------------------------------------------------------------------------
  // precompute the per-frequency propagation chains, shared by all points
  //
  // el_chain[ii][L] = product_{j=L}^{nlayer-1} gamma0(j) * P_j(om, H(j)),
  //                   L = 1..nlayer, with el_chain[ii][nlayer] = identity
  // ac_chain[ii][L] = product_{j=L+1}^{ilayer_ac} Q_j(om, H(j)),
  //                   L = 1..ilayer_ac, with ac_chain[ii][ilayer_ac] = identity
  // (only allocated when the model has fluid layers)
  // -------------------------------------------------------------------------
  const int nchain = nlayer;
  std::vector<Mat4> el_chain(static_cast<std::size_t>(nf2) * nchain);
  std::vector<Mat4> ac_chain;
  if (have_fluid_layer) ac_chain.assign(static_cast<std::size_t>(nf2) * ilayer_ac, Mat4{});

  // complex-frequency damping to avoid the singularity at omega == 0 and to
  // stabilize the propagator matrices: om -> om - i*sigma0, compensated by an
  // exponential taper in the time domain (see below)
  const Real sigma0 = 4.0f / (dt_fk * nf);
  sigma0_bak = sigma0;
  if (myrank == 0 && verbose) {
    std::cout << "sigma0 = " << sigma0 << "\n";
    flush_stdout();
  }

  Mat4 Pmat, Qmat, tmp;
  for (int ii = 1; ii <= nf2; ++ii) {
    const Cplx om(omvec[ii - 1], -sigma0);

    Mat4 C;
    C.set_identity();
    el_chain[(ii - 1) * nchain + (nchain - 1)] = C; // L = nlayer
    for (int L = nchain - 1; L >= 1; --L) {
      fk_propagator_psv(om, eta_alpha[L - 1], eta_beta[L - 1], rho[L - 1], vs[L - 1],
                        H[L - 1], ray_p, gamma1[L - 1], Pmat);
      matmul(Pmat, C, tmp);
      C = tmp;
      scale(C, gamma0[L - 1]);
      el_chain[(ii - 1) * nchain + (L - 1)] = C;
    }

    if (have_fluid_layer) {
      Mat4 C2;
      C2.set_identity();
      ac_chain[(ii - 1) * ilayer_ac + (ilayer_ac - 1)] = C2; // L = ilayer_ac
      for (int L = ilayer_ac - 1; L >= 1; --L) {
        // propagator of layer L+1
        fk_propagator_ac(om, eta_alpha[L], rho[L], H[L], ray_p, Qmat);
        matmul(Qmat, C2, tmp);
        C2 = tmp;
        ac_chain[(ii - 1) * ilayer_ac + (L - 1)] = C2;
      }
    }
  }

  // now loop every frequency to determine coefs in half space
  Mat4 N_mat, N1_mat;
  for (int ii = 1; ii <= nf2; ++ii) {
    const Cplx om(omvec[ii - 1], -sigma0);

    // apply propagation matrix in elastic layers:
    // N_mat = (product over elastic layers) * E_mat, from the cached chain
    const int ilayer_start = have_fluid_layer ? ilayer_ac + 1 : 1;
    if (ilayer_start <= nlayer - 1) {
      matmul(el_chain[(ii - 1) * nchain + (ilayer_start - 1)], E_mat, N_mat);
    } else {
      N_mat = E_mat; // no elastic layers above the half space
    }

    // apply propagation matrix in acoustic layers:
    // Qmat_full = Q_1 * ac_chain[1]  (product over j = ilayer_ac..1)
    Mat4 Qmat_full;
    if (have_fluid_layer) {
      fk_propagator_ac(om, eta_alpha[0], rho[0], H[0], ray_p, Qmat);
      matmul(Qmat, ac_chain[(ii - 1) * ilayer_ac + 0], tmp);
      Qmat_full = tmp;
    }

    // determine coefs in half space
    if (!have_fluid_layer) {
      // inverse matrix
      const Cplx a = N_mat(2, 1), b = N_mat(2, 3), c = N_mat(3, 1), d = N_mat(3, 3);
      const Cplx delta_mat = a * d - b * c;
      if (std::abs(delta_mat) > TINYVAL) {
        if (kpsv == 1) {
          coeff[(ii - 1) * 2 + 0] = -(d * N_mat(2, 2) - b * N_mat(3, 2)) / delta_mat * C_3;
          coeff[(ii - 1) * 2 + 1] = -(-c * N_mat(2, 2) + a * N_mat(3, 2)) / delta_mat * C_3;
        } else {
          coeff[(ii - 1) * 2 + 0] = -(d * N_mat(2, 0) - b * N_mat(3, 0)) / delta_mat * C_1;
          coeff[(ii - 1) * 2 + 1] = -(-c * N_mat(2, 0) + a * N_mat(3, 0)) / delta_mat * C_1;
        }
      } else {
        coeff[(ii - 1) * 2 + 0] = Cplx(0.0, 0.0);
        coeff[(ii - 1) * 2 + 1] = Cplx(0.0, 0.0);
      }
    } else {
      N1_mat(0, 0) = N_mat(2, 1);
      N1_mat(0, 1) = N_mat(2, 3);
      Cplx MM;
      N1_mat(1, 0) = Qmat_full(1, 0) * N_mat(1, 1) - Qmat_full(1, 1) * N_mat(3, 1);
      N1_mat(1, 1) = Qmat_full(1, 0) * N_mat(1, 3) - Qmat_full(1, 1) * N_mat(3, 3);
      if (kpsv == 1) {
        MM = Qmat_full(1, 0) * N_mat(1, 2) - Qmat_full(1, 1) * N_mat(3, 2);
      } else {
        MM = Qmat_full(1, 0) * N_mat(1, 0) - Qmat_full(1, 1) * N_mat(3, 0);
      }
      const Cplx a = N1_mat(0, 0), b = N1_mat(0, 1), c = N1_mat(1, 0), d = N1_mat(1, 1);
      const Cplx delta_mat = a * d - b * c;
      if (std::abs(delta_mat) > TINYVAL) {
        if (kpsv == 1) {
          coeff[(ii - 1) * 2 + 0] = -(d * N_mat(2, 2) - b * MM) / delta_mat * C_3;
          coeff[(ii - 1) * 2 + 1] = -(-c * N_mat(2, 2) + a * MM) / delta_mat * C_3;
        } else {
          coeff[(ii - 1) * 2 + 0] = -(d * N_mat(2, 0) - b * MM) / delta_mat * C_1;
          coeff[(ii - 1) * 2 + 1] = -(-c * N_mat(2, 0) + a * MM) / delta_mat * C_1;
        }
      } else {
        coeff[(ii - 1) * 2 + 0] = Cplx(0.0, 0.0);
        coeff[(ii - 1) * 2 + 1] = Cplx(0.0, 0.0);
      }
    }
  }

  // loop every point to calculate stress/velocity
  for (int ipt = 1; ipt <= npt; ++ipt) {
    Mat4 Pmat, Qmat, tmp; // scratch
    Vec4 tmp_v;

    // initializes
    std::fill(field_f.begin(), field_f.end(), Cplx(0.0, 0.0));

    // time delay with respect to top of lower half-space (set to be at z==0)
    const Real Tdelay = ray_p * (xx[ipt - 1] - x0) * std::cos(phi) +
                        ray_p * (yy[ipt - 1] - y0) * std::sin(phi) +
                        static_cast<Real>((eta_p * (0.0f - z0)).real());
    Tdelay_vec[ipt - 1] = Tdelay;

    const bool pel = (is_point_el[ipt - 1] != 0);
    const Real zzi = zz[ipt - 1];

    // layer determination, hoisted out of the frequency loop
    // (it depends only on the point location, not on the frequency)
    const bool halfspace = pel && (zzi <= 0.0f);
    int ilayer = -1;
    Real height = 0.0f;
    const bool has_point_loc_override =
        point_loc_override.size() == static_cast<std::size_t>(npt) &&
        point_loc_override[ipt - 1] > 0;
    if (!halfspace) {
      if (pel) {
        if (has_point_loc_override) {
          ilayer = point_loc_override[ipt - 1];
        } else {
          ilayer = nlayer;
          for (int j = nlayer - 1; j >= 1; --j) {
            Real s = 0.0f;
            for (int k = j; k <= nlayer - 1; ++k) s += H[k - 1];
            if (zzi <= s) {
              ilayer = j;
              break;
            }
          }
        }
        if (have_fluid_layer && ilayer <= ilayer_ac) {
          std::cout << "points cannot in acoustic domain\n";
          Real s = 0.0f;
          for (int k = ilayer_ac + 1; k <= nlayer - 1; ++k) s += H[k - 1];
          std::cout << zzi + Z_REF_for_FK << ", " << zzi << ", " << s << std::endl;
          fk_stop("FK: invalid point location");
        }
        Real s = 0.0f;
        for (int k = ilayer + 1; k <= nlayer - 1; ++k) s += H[k - 1];
        height = zzi - s;
      } else {
        if (has_point_loc_override) {
          ilayer = point_loc_override[ipt - 1];
        } else {
          ilayer = ilayer_ac + 1;
          for (int j = ilayer_ac + 1; j >= 1; --j) {
            Real s = 0.0f;
            for (int k = j; k <= nlayer - 1; ++k) s += H[k - 1];
            if (zzi <= s) {
              ilayer = j;
              break;
            }
          }
        }
        Real s = 0.0f;
        for (int k = ilayer + 1; k <= nlayer - 1; ++k) s += H[k - 1];
        height = zzi - s;
        if (height < 0.0f) {
          std::cout << "please check, some points is in the air\n";
          std::cout << zzi << ", " << zzi + Z_REF_for_FK << ", " << s << std::endl;
          fk_stop("FK: point in the air");
        }
      }
    }

    for (int ii = 1; ii <= nf2; ++ii) {
      const Cplx om(omvec[ii - 1], -sigma0); // pulsation with damping

      // the apodization window and the phase delay use the real frequency
      // (the imaginary part is compensated by the exponential taper below)
      const Cplx stf_coeff =
          stf_apod[ii - 1] * std::exp(Cplx(0.0, -1.0) * omvec[ii - 1] * Tdelay);

      // bottom vector
      Vec4 bot_vec;
      bot_vec.fill(Cplx(0.0, 0.0));
      if (kpsv == 1) {
        bot_vec(1) = coeff[(ii - 1) * 2 + 0];
        bot_vec(2) = C_3;
        bot_vec(3) = coeff[(ii - 1) * 2 + 1];
      } else {
        bot_vec(0) = C_1;
        bot_vec(2) = coeff[(ii - 1) * 2 + 0];
        bot_vec(3) = coeff[(ii - 1) * 2 + 1];
      }

      if (pel) {
        if (halfspace) {
          // in lower half space: bot_vec = E_mat * G_mat * bot_vec with the
          // diagonal Gamma factors folded in (16 products, no matrix build)
          const Cplx G00 = std::exp(om * eta_beta[nlayer - 1] * zzi);
          const Cplx G11 = std::exp(-om * eta_beta[nlayer - 1] * zzi);
          const Cplx G22 = std::exp(om * eta_alpha[nlayer - 1] * zzi);
          const Cplx G33 = std::exp(-om * eta_alpha[nlayer - 1] * zzi);
          Vec4 r;
          for (int i = 0; i < 4; ++i) {
            r(i) = E_mat(i, 0) * G00 * bot_vec(0) + E_mat(i, 1) * G11 * bot_vec(1) +
                   E_mat(i, 2) * G22 * bot_vec(2) + E_mat(i, 3) * G33 * bot_vec(3);
          }
          bot_vec = r;
        } else {
          // in layers: bot_vec = gamma0(ilayer) P_ilayer(height) *
          //             el_chain[ilayer+1] * E_mat * bot_vec
          matmul(E_mat, bot_vec, tmp_v);
          if (ilayer < nlayer) {
            Mat4 N = el_chain[(ii - 1) * nchain + ilayer]; // L = ilayer+1
            fk_propagator_psv(om, eta_alpha[ilayer - 1], eta_beta[ilayer - 1],
                              rho[ilayer - 1], vs[ilayer - 1], height, ray_p,
                              gamma1[ilayer - 1], Pmat);
            matmul(Pmat, N, tmp);
            N = tmp;
            scale(N, gamma0[ilayer - 1]);
            matmul(N, tmp_v, bot_vec);
          } else {
            bot_vec = tmp_v; // above all layers: N = E_mat
          }
        }

        // zz(ipt) is the height of point with respect to the lower layer
        const Cplx dx_f = bot_vec(0); // y_1
        const Cplx dz_f = bot_vec(1); // y_3

        // keep displ
        field_f[(ii - 1) + 0 * nf] = stf_coeff * dx_f * Cplx(0.0, -1.0);
        field_f[(ii - 1) + 1 * nf] = stf_coeff * dz_f;

        // stress
        if (comp_stress) {
          const Cplx txz_f = bot_vec(2); // tilde{y}_4
          const Cplx tzz_f = bot_vec(3); // tilde{y}_6

          field_f[(ii - 1) + 2 * nf] =
              stf_coeff * om * ray_p * (xi1[ipt - 1] * tzz_f - 4.0f * xim[ipt - 1] * dx_f); // T_xx
          field_f[(ii - 1) + 3 * nf] =
              stf_coeff * om * ray_p * txz_f * Cplx(0.0, -1.0); // T_xz
          field_f[(ii - 1) + 4 * nf] = stf_coeff * om * ray_p * tzz_f; // T_zz
        }
      } else {
        // acoustic: in this case, points should be in fluid layers
        // elastic part below the fluid layers:
        // bot_vec = el_chain[ilayer_ac+1] * E_mat * bot_vec
        matmul(E_mat, bot_vec, tmp_v);
        if (ilayer_ac <= nlayer - 2) {
          matmul(el_chain[(ii - 1) * nchain + ilayer_ac], tmp_v, bot_vec);
        } else {
          bot_vec = tmp_v; // no elastic layers below the fluid
        }
        bot_vec(3) = -bot_vec(3); // P = - sigma_zz
        bot_vec(0) = bot_vec(1);  // uz
        bot_vec(1) = bot_vec(3);  // P / k

        // Q = Q_ilayer(height) * ac_chain[ilayer] applied to the (uz, P/k)
        // part of the vector
        if (ilayer <= ilayer_ac) {
          fk_propagator_ac(om, eta_alpha[ilayer - 1], rho[ilayer - 1], height, ray_p, Qmat);
          matmul(Qmat, ac_chain[(ii - 1) * ilayer_ac + (ilayer - 1)], tmp);
          Qmat = tmp;
          const Cplx b0 = bot_vec(0), b1 = bot_vec(1);
          bot_vec(0) = Qmat(0, 0) * b0 + Qmat(0, 1) * b1;
          bot_vec(1) = Qmat(1, 0) * b0 + Qmat(1, 1) * b1;
        }

        // make sure free boundary condition is satisfied
        if (std::abs(height - H[0]) < 1.0e-6f * H[0]) bot_vec(1) = Cplx(0.0, 0.0);

        // for acoustic wave we cache dchi/displ
        // ux/uz
        const Cplx dz_f = bot_vec(0);                                          // uz
        const Cplx dx_f = Cplx(0.0, -1.0) * ray_p * ray_p / rho[ilayer - 1] * bot_vec(1); // ux = -ik P / (rho om^2)

        // keep displ
        field_f[(ii - 1) + 0 * nf] = stf_coeff * dx_f; // u_x
        field_f[(ii - 1) + 1 * nf] = stf_coeff * dz_f; // u_z

        // pressure
        // we set 3:5 the same value to match the api: FFTINV
        const Cplx pres = bot_vec(1) * om * ray_p * stf_coeff;
        field_f[(ii - 1) + 2 * nf] = pres;
        field_f[(ii - 1) + 3 * nf] = pres;
        field_f[(ii - 1) + 4 * nf] = pres;
      }
    }

    // pad negative f, and convert to time series
    for (int ii = 2; ii <= nf2 - 1; ++ii) {
      for (int j = 0; j < nvar; ++j) {
        field_f[(nf + 2 - ii - 1) + j * nf] = std::conj(field_f[(ii - 1) + j * nf]);
      }
    }

    // inverse fast fourier transform
    std::fill(field.begin(), field.end(), 0.0f);
    for (int j = 1; j <= nvar; ++j) {
      // inverse FFT
      fft_inv(npow, &field_f[(j - 1) * nf], zign_neg, dt, &field[(j - 1) * npts2], mpow, wks);

      // wrap around to start from t0: here one has to be careful if t0/dt is
      // not exactly an integer, assume nn > 0
      Real* fcol = &field[(j - 1) * npts2];
      if (nn > 0) {
        for (int k = 0; k < nn; ++k) dtmp[k] = fcol[npts2 - nn + k];
        for (int k = 0; k < npts2 - nn; ++k) fcol[nn + k] = fcol[k];
        for (int k = 0; k < nn; ++k) fcol[k] = dtmp[k];
      } else if (nn < 0) {
        // faithful port of the Fortran descending-section copies
        const int cnt = 1 - nn + 1;
        for (int k = 0; k < cnt; ++k) dtmp[k] = fcol[(1 - k) - 1];
        for (int k = 0; k < npts - nn; ++k) fcol[(nn + 1) + k - 1] = fcol[(1 + k) - 1];
        for (int k = 0; k < cnt; ++k) fcol[(npts - nn + 1 - k) - 1] = dtmp[k];
      }
    }

    // exponential taper compensating the imaginary frequency shift -i*sigma0:
    // it restores the physical amplitude and removes the pre-arrival onset
    // noise (the wavefront reaches the point at t = t0 + Tdelay)
    for (int ii = 1; ii <= npts2; ++ii) {
      const Real taper = std::exp(sigma0 * ((ii - 1) * dt_fk - t0 - Tdelay));
      for (int j = 0; j < nvar; ++j) field[(ii - 1) + j * npts2] *= taper;
    }

    // store undersampled version of displacement FK solution
    {
      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[0 * npts2 + i] * std::cos(phi);
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int k = 1; k <= NF_FOR_STORING; ++k) displ_FK(1, ipt, k) = tmp_t2[k - 1];

      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[0 * npts2 + i] * std::sin(phi);
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int k = 1; k <= NF_FOR_STORING; ++k) displ_FK(2, ipt, k) = tmp_t2[k - 1];

      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[1 * npts2 + i];
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int k = 1; k <= NF_FOR_STORING; ++k) displ_FK(3, ipt, k) = tmp_t2[k - 1];

      if (!pel) {
        // acoustic: pressure
        for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[2 * npts2 + i];
        compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
        for (int k = 1; k <= NF_FOR_STORING; ++k) pressure_FK(1, ipt, k) = tmp_t2[k - 1];
      }
    }

    // compute traction
    if (comp_stress && pel) {
      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) {
        const Real sigma_rr = field[(lpts - 1) + 2 * npts2];
        const Real sigma_rz = field[(lpts - 1) + 3 * npts2];
        const Real sigma_zz = field[(lpts - 1) + 4 * npts2];
        const Real sigma_tt = bdlambdamu[ipt - 1] * (sigma_rr + sigma_zz);

        const Real Txx_tmp =
            sigma_rr * std::cos(phi) * std::cos(phi) + sigma_tt * std::sin(phi) * std::sin(phi);
        const Real Txy_tmp = std::cos(phi) * std::sin(phi) * (sigma_rr - sigma_tt);
        const Real Txz_tmp = sigma_rz * std::cos(phi);
        const Real Tyy_tmp =
            sigma_rr * std::sin(phi) * std::sin(phi) + sigma_tt * std::cos(phi) * std::cos(phi);
        const Real Tyz_tmp = sigma_rz * std::sin(phi);
        const Real Tzz_tmp = sigma_zz;

        // store directly the traction
        Tract_FK(1, ipt, lpts) =
            Txx_tmp * nmx[ipt - 1] + Txy_tmp * nmy[ipt - 1] + Txz_tmp * nmz[ipt - 1];
        Tract_FK(2, ipt, lpts) =
            Txy_tmp * nmx[ipt - 1] + Tyy_tmp * nmy[ipt - 1] + Tyz_tmp * nmz[ipt - 1];
        Tract_FK(3, ipt, lpts) =
            Txz_tmp * nmx[ipt - 1] + Tyz_tmp * nmy[ipt - 1] + Tzz_tmp * nmz[ipt - 1];
      }

      // store undersampled version of tractions FK solution
      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) tmp_t1[lpts - 1] = Tract_FK(1, ipt, lpts);
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) Tract_FK(1, ipt, lpts) = tmp_t2[lpts - 1];

      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) tmp_t1[lpts - 1] = Tract_FK(2, ipt, lpts);
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) Tract_FK(2, ipt, lpts) = tmp_t2[lpts - 1];

      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) tmp_t1[lpts - 1] = Tract_FK(3, ipt, lpts);
      compute_spline_coef_to_store(tmp_t1, npts2, tmp_t2, tmp_c);
      for (int lpts = 1; lpts <= NF_FOR_STORING; ++lpts) Tract_FK(3, ipt, lpts) = tmp_t2[lpts - 1];
    }

    // user output
    if (myrank == 0 && verbose && npt > 1000) {
      if (ipt % (npt / 10) == 0) {
        std::cout << "  done " << ipt / (npt / 10) * 10 << "% points out of " << npt << "\n";
        flush_stdout();
      }
    }
  }

  // taper
  if (NF_FOR_STORING > 2 * taper_nlength) {
    for (int i = 1; i <= taper_nlength; ++i) {
      // cosine taper, otherwise using a constant (1.0) instead
      const Real taper = (1.0f - std::cos(PI * (i - 1) / taper_nlength)) * 0.5f; // between [0,1[

      // tapers traces
      for (int j = 1; j <= displ_FK.n2(); ++j)
        for (int c = 1; c <= displ_FK.n1(); ++c) displ_FK(c, j, i) = taper * displ_FK(c, j, i);
      for (int j = 1; j <= pressure_FK.n2(); ++j)
        pressure_FK(1, j, i) = taper * pressure_FK(1, j, i);
      if (comp_stress) {
        for (int j = 1; j <= Tract_FK.n2(); ++j)
          for (int c = 1; c <= Tract_FK.n1(); ++c) Tract_FK(c, j, i) = taper * Tract_FK(c, j, i);
      }
    }
  }

  // user output
  if (myrank == 0 && verbose) {
    std::cout << "\n"
              << "  FK computing passed \n";
    flush_stdout();
  }
}

} // namespace fk
