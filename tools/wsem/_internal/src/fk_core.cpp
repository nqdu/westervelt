#include "fk_coupling/fk_core.hpp"

#include "fk_coupling/fk_fft.hpp"
#include "fk_coupling/fk_propagator.hpp"
#include "fk_coupling/fk_spline.hpp"
#include "fk_coupling/fk_utils.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <limits>

namespace fk {

namespace {
constexpr Real zign_neg = -1.0f;
constexpr Real THRESHOLD_VS = 1.0e-6f;
} // namespace

// FK elastic + acoustic solver
void FK(const std::vector<Real>& vp, const std::vector<Real>& vs,
        const std::vector<Real>& rho, const std::vector<Real>& H,
        int nlayer, Real Tg, Real ray_p, Real phi, Real x0, Real y0, Real z0,
        Real t0, Real dt, int npts, int npt, int kpsv, int& NF_FOR_STORING,
        int& NPOW_FOR_FFT, int NP_RESAMP, Real DF_FK, bool comp_stress) {
  constexpr int nvar = 8;
  accel_FK.resize(3, npt, displ_FK.klo(), displ_FK.khi());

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

  const Real dt_fk = 1.0f / (df * npts2);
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
  std::vector<Real> omvec(nf2);
  for (int ii = 1; ii <= nf2; ++ii) {
    omvec[ii - 1] = static_cast<Real>(2.0 * PI * fvec[ii - 1]);
  }

  std::vector<Cplx> coeff(2 * nf2, Cplx(0.0, 0.0));
  std::vector<Cplx> field_f(static_cast<std::size_t>(nf) * nvar, Cplx(0.0, 0.0));
  std::vector<Real> field(static_cast<std::size_t>(npts2) * nvar, 0.0f);

  std::vector<Real> tmp_t1(npts2, 0.0f);

  NPTS_STORED = npts2;
  NPTS_INTERP = npoints2;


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

  attenuation.validate(nlayer);
  // The horizontal slowness and delay use the supplied reference velocities.
  // Incident amplitude is normalized at the top of the lower half-space.
  const double incident_velocity = kpsv == 1 ? vp.back() : vs.back();
  const double vertical_slowness = std::sqrt(std::max(0.,
      1. / (incident_velocity * incident_velocity) - double(ray_p) * ray_p));
  struct FrequencyMaterial {
    std::vector<Cplx> eta_alpha, eta_beta, gamma0, gamma1, beta, xi1, xim, transverse;
    Mat4 E;
    Cplx C_3, C_1;
  };
  auto material_at = [&](Cplx om) {
    FrequencyMaterial m;
    for (auto* a : {&m.eta_alpha, &m.eta_beta, &m.gamma0, &m.gamma1,
                    &m.beta, &m.xi1, &m.xim, &m.transverse}) a->resize(nlayer);
    Cplx alpha_bottom;
    for (int j=0; j<nlayer; ++j) {
      const double density = rho[j];
      const double mu0 = density*vs[j]*vs[j];
      const double k0 = density*(vp[j]*vp[j] - 4./3.*vs[j]*vs[j]);
      const double qk = attenuation.qkappa.empty() ? INFINITY : attenuation.qkappa[j];
      const double qm = attenuation.qmu.empty() ? INFINITY : attenuation.qmu[j];
      const bool fluid = vs[j] < THRESHOLD_VS;
      const Cplx k = fluid ? k0 / attenuation.response(om,qk,true)
                           : k0 * attenuation.response(om,qk,false);
      const Cplx mu = fluid ? Cplx(0.) : mu0 * attenuation.response(om,qm,false);
      const Cplx alpha2 = (k+4./3.*mu)/density;
      const Cplx beta2 = mu/density;
      // Principal square root gives upward waves decaying in passive media.
      m.eta_alpha[j] = Cplx(0.,-1.)*std::sqrt(1./alpha2-double(ray_p)*ray_p);
      m.beta[j] = std::sqrt(beta2);
      m.gamma0[j] = 2.*beta2*double(ray_p)*ray_p;
      m.gamma1[j] = fluid ? Cplx(0.) : 1.-1./m.gamma0[j];
      m.eta_beta[j] = fluid ? Cplx(0.) : Cplx(0.,-1.)*std::sqrt(1./beta2-double(ray_p)*ray_p);
      m.xi1[j] = 1.-2.*mu/(k+4./3.*mu);
      m.xim[j] = (1.-mu/(k+4./3.*mu))*mu;
      m.transverse[j] = (3.*k-2.*mu)/(6.*k+2.*mu);
      if(j==nlayer-1) alpha_bottom=std::sqrt(alpha2);
    }
    m.C_3 = amplitude_fk*Cplx(0.,1.)*ray_p*alpha_bottom;
    m.C_1 = amplitude_fk*ray_p*m.beta.back();
    const Cplx two_mu=2.*double(rho.back())*m.beta.back()*m.beta.back();
    Mat4& E=m.E;
    E.fill(1.);
    E(0,0)=m.eta_beta.back()/ray_p; E(0,1)=-E(0,0);
    E(1,2)=m.eta_alpha.back()/ray_p; E(1,3)=-E(1,2);
    E(2,0)=two_mu*m.gamma1.back(); E(2,1)=E(2,0);
    E(2,2)=two_mu*m.eta_alpha.back()/ray_p; E(2,3)=-E(2,2);
    E(3,0)=two_mu*m.eta_beta.back()/ray_p; E(3,1)=-E(3,0);
    E(3,2)=E(2,0); E(3,3)=E(2,0);
    return m;
  };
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

  std::vector<FrequencyMaterial> materials;
  materials.reserve(nf2);
  for (int ii=0; ii<nf2; ++ii) materials.push_back(material_at(Cplx(omvec[ii],-sigma0)));
  Mat4 Pmat, Qmat, tmp;
  for (int ii = 1; ii <= nf2; ++ii) {
    const Cplx om(omvec[ii - 1], -sigma0);
    const auto& fm = materials[ii-1];
    const auto& eta_alpha=fm.eta_alpha; const auto& eta_beta=fm.eta_beta;
    const auto& gamma0=fm.gamma0; const auto& gamma1=fm.gamma1;


    Mat4 C;
    C.set_identity();
    el_chain[(ii - 1) * nchain + (nchain - 1)] = C; // L = nlayer
    for (int L = nchain - 1; L >= (have_fluid_layer ? ilayer_ac + 1 : 1); --L) {
      fk_propagator_psv(om, eta_alpha[L - 1], eta_beta[L - 1], rho[L - 1], fm.beta[L - 1],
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
    const auto& fm = materials[ii-1];
    const auto& eta_alpha=fm.eta_alpha;
    const auto& E_mat=fm.E;
    const Cplx C_3=fm.C_3, C_1=fm.C_1;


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
                        static_cast<Real>(vertical_slowness * (0.0 - z0));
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
      const Cplx om(omvec[ii - 1], -sigma0);
    const auto& fm = materials[ii-1];
    const auto& eta_alpha=fm.eta_alpha; const auto& eta_beta=fm.eta_beta;
    const auto& gamma0=fm.gamma0; const auto& gamma1=fm.gamma1;
    const auto& E_mat=fm.E;
    const Cplx C_3=fm.C_3, C_1=fm.C_1;
 // pulsation with damping

      // t0 is the physical start of the returned time window. Apply its
      // fractional delay spectrally, on the same shifted contour as the
      // constitutive response. This avoids in-place circular copies entirely.
      const Cplx source_argument = om * (0.5 * double(Tg));
      const Cplx stf_coeff = std::exp(-source_argument * source_argument) *
          std::exp(Cplx(0., -1.) * om * double(Tdelay - t0));

      // bottom vector
      Vec4 bot_vec;
      bot_vec.fill(Cplx(0.0, 0.0));
      if (kpsv == 1) {
        bot_vec(1) = coeff[(ii - 1) * 2 + 0];
        bot_vec(2) = C_3;
        bot_vec(3) = coeff[(ii - 1) * 2 + 1];
      } else {
        bot_vec(0) = C_1;
        // The solved unknowns are the downward SV (column 1) and downward
        // P (column 3) amplitudes, also for an incident SV wave. Column 2 is
        // the upward P wave and must stay zero in this branch.
        bot_vec(1) = coeff[(ii - 1) * 2 + 0];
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
                              rho[ilayer - 1], fm.beta[ilayer - 1], height, ray_p,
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
              stf_coeff * om * ray_p * (fm.xi1[halfspace ? nlayer-1 : ilayer-1] * tzz_f - 4.0f * fm.xim[halfspace ? nlayer-1 : ilayer-1] * dx_f); // T_xx
          field_f[(ii - 1) + 3 * nf] =
              stf_coeff * om * ray_p * txz_f * Cplx(0.0, -1.0); // T_xz
          field_f[(ii - 1) + 4 * nf] = stf_coeff * om * ray_p * tzz_f; // T_zz
          field_f[(ii - 1) + 5 * nf] = fm.transverse[halfspace ? nlayer-1 : ilayer-1] *
              (field_f[(ii - 1) + 2 * nf] + field_f[(ii - 1) + 4 * nf]);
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
        if (ilayer == 1 && std::abs(height - H[0]) < 1.0e-6f * H[0]) bot_vec(1) = Cplx(0.0, 0.0);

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
      // Differentiate on the same contour as displacement. Finite differences
      // of float32 displacement amplify quantization by dt^-2 and make the
      // injected acceleration depend on the SEM sampling interval.
      field_f[(ii-1)+6*nf] = -om*om*field_f[(ii-1)+0*nf];
      field_f[(ii-1)+7*nf] = -om*om*field_f[(ii-1)+1*nf];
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
      // The DFT normalization uses the stored FK interval, not the SEM dt.
      fft_inv(npow, &field_f[(j - 1) * nf], zign_neg, dt_fk,
              &field[(j - 1) * npts2], mpow, wks);
    }
    // Invert the Laplace contour shift. Source and propagation delays already
    // include their exp(-sigma * delay) factors in the spectral domain.
    for (int ii = 0; ii < npts2; ++ii) {
      const double taper = std::exp(double(sigma0) * ii * dt_fk);
      for (int j = 0; j < nvar; ++j) field[ii + j * npts2] *= taper;
    }

    auto store_spline = [&](FArray3& output, int component) {
      // The contour-damped inverse FFT is periodic. Extend it before filtering
      // so a nonzero first sample keeps its physical slope rather than an
      // artificial mirror boundary. Undo/redo exp(sigma*t) across the wrap.
      constexpr int padding = 32;
      std::vector<Real> extended(npts2 + 2*padding), coefficients(extended.size());
      std::vector<double> scratch(extended.size());
      for (int i = -padding; i < npts2+padding; ++i) {
        int wrapped = (i % npts2 + npts2) % npts2;
        extended[i+padding] = tmp_t1[wrapped] *
            std::exp(double(sigma0) * (i-wrapped) * dt_fk);
      }
      compute_spline_coef_to_store(extended, int(extended.size()), coefficients, scratch);
      // Cubic interpolation only reads coefficient 0 through N+2. Include
      // both endpoint halos even when the FK and SEM intervals are identical.
      for (int k = 0; k <= NF_FOR_STORING+2; ++k)
        output(component, ipt, k) = coefficients[k-1+padding];
    };

    // store undersampled version of displacement FK solution
    {
      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[0 * npts2 + i] * std::cos(phi);
      store_spline(displ_FK, 1);

      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[0 * npts2 + i] * std::sin(phi);
      store_spline(displ_FK, 2);

      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[1 * npts2 + i];
      store_spline(displ_FK, 3);

      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[6*npts2+i]*std::cos(phi);
      store_spline(accel_FK, 1);
      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[6*npts2+i]*std::sin(phi);
      store_spline(accel_FK, 2);
      for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[7*npts2+i];
      store_spline(accel_FK, 3);

      if (!pel) {
        // acoustic: pressure
        for (int i = 0; i < npts2; ++i) tmp_t1[i] = field[2 * npts2 + i];
        store_spline(pressure_FK, 1);
      }
    }

    // Reconstruct the entire traction signal before spline filtering. The
    // previous implementation filled only half of tmp_t1 and reused stale tail
    // values from another field, which contaminated the boundary histories.
    if (comp_stress && pel) {
      for (int component = 0; component < 3; ++component) {
        const double cp = std::cos(phi), sp = std::sin(phi);
        for (int i = 0; i < npts2; ++i) {
          const double rr = field[i + 2*npts2], rz = field[i + 3*npts2];
          const double zzs = field[i + 4*npts2], tt = field[i + 5*npts2];
          const double xy = cp*sp*(rr-tt), xz = cp*rz, yz = sp*rz;
          if (component == 0)
            tmp_t1[i] = (rr*cp*cp+tt*sp*sp)*nmx[ipt-1]+xy*nmy[ipt-1]+xz*nmz[ipt-1];
          else if (component == 1)
            tmp_t1[i] = xy*nmx[ipt-1]+(rr*sp*sp+tt*cp*cp)*nmy[ipt-1]+yz*nmz[ipt-1];
          else
            tmp_t1[i] = xz*nmx[ipt-1]+yz*nmy[ipt-1]+zzs*nmz[ipt-1];
        }
        store_spline(Tract_FK, component+1);
      }
    }

    // user output
    if (myrank == 0 && verbose && npt > 1000) {
      if (ipt % (npt / 10) == 0) {
        std::cout << "  done " << ipt / (npt / 10) * 10 << "% points out of " << npt << "\n";
        flush_stdout();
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
