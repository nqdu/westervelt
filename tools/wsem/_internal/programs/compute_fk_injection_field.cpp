// compute_fk_injection_field: computes the FK wavefield at the mesh
// discontinuity points and faces and writes the injection field to
// DATABASES_MPI/procNNNNNN_wavefield_discontinuity.bin
// (C++ port of compute_fk_injection_field.f90)
//
// NOTE on the Fortran original: that program did not compile, since the
// arrays displ/accel/traction had been renamed displ_FK/Tract_FK/pressure_FK
// in the module and were never filled. In this port they are wired to the
// module output arrays:
//   displ    <- displ_FK    (computed by the first FK call on the points)
//   traction <- Tract_FK    (computed by the second FK call on the faces)
//   accel    <- second time derivative of displ (central finite differences
//               in time, dt = NP_RESAMP * deltat; the FK routine itself does
//               not compute acceleration)
//
// The binary file is written as gfortran-compatible sequential unformatted
// records (4-byte record markers) so that specfem3D can read it back with
// read(IFILE) displ_wd / accel_wd / traction_wd.

#include <fk_coupling/fk_core.hpp>
#include <fk_coupling/fk_injection.hpp>
#include <fk_coupling/fk_model.hpp>
#include <fk_coupling/fk_utils.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <mpi.h>

using namespace fk;

namespace {

// writes one gfortran-compatible unformatted sequential record
void write_record(std::ofstream& out, const float* data, std::size_t n) {
  const std::int32_t nbytes = static_cast<std::int32_t>(n * sizeof(float));
  out.write(reinterpret_cast<const char*>(&nbytes), sizeof(nbytes));
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(nbytes));
  out.write(reinterpret_cast<const char*>(&nbytes), sizeof(nbytes));
}

} // namespace

int main(int argc, char** argv) {
  constexpr int THREE = 3;
  constexpr int NGLLMID = (NGLLSQUARE + 1) / 2;

  MPI_Init(&argc, &argv);
  mpi_initialized = true;
  MPI_Comm_rank(MPI_COMM_WORLD, &myrank);

  std::vector<Real> xp, yp, zp;
  std::vector<Real> xb, yb, zb, nxb, nyb, nzb;

  char fn[512];
  std::string line;

  // points
  std::snprintf(fn, sizeof(fn), "DATABASES_MPI/proc%06d_wavefield_discontinuity_points", myrank);
  std::ifstream in(fn);
  if (!in.is_open()) fk_stop("error opening file: " + std::string(fn));
  int nlines = 0;
  while (std::getline(in, line)) ++nlines;
  in.close();

  const int np = nlines;
  xp.resize(np);
  yp.resize(np);
  zp.resize(np);

  in.open(fn);
  for (int ip = 0; ip < np; ++ip) in >> xp[ip] >> yp[ip] >> zp[ip];
  in.close();

  // faces
  std::snprintf(fn, sizeof(fn), "DATABASES_MPI/proc%06d_wavefield_discontinuity_faces", myrank);
  in.open(fn);
  if (!in.is_open()) fk_stop("error opening file: " + std::string(fn));
  nlines = 0;
  while (std::getline(in, line)) ++nlines;
  in.close();

  const int nb = nlines / NGLLSQUARE;
  xb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  yb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  zb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  nxb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  nyb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  nzb.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);

  in.open(fn);
  for (int ip = 0; ip < nb * NGLLSQUARE; ++ip) {
    in >> xb[ip] >> yb[ip] >> zb[ip] >> nxb[ip] >> nyb[ip] >> nzb[ip];
  }
  in.close();

  ReadFKModelInput();

  // converts origin point Z to reference framework depth for FK,
  // where top of lower half-space has to be at z==0
  zz0 = zz0 - Z_REF_for_FK;

  // converts to rad
  phi_FK = phi_FK * static_cast<Real>(PI / 180.0);   // azimuth
  theta_FK = theta_FK * static_cast<Real>(PI / 180.0); // take-off

  // ray parameter p (according to Snell's law)
  Real ray_p = 0.0f;
  if (type_kpsv_fk == 1) {
    // P-wave
    ray_p = std::sin(theta_FK) / alpha_FK[nlayer - 1]; // for vp (i.e., alpha)
  } else if (type_kpsv_fk == 2) {
    // SV-wave
    ray_p = std::sin(theta_FK) / beta_FK[nlayer - 1]; // for vs (i.e., beta)
  }

  constexpr Real TOL_ZERO_TAKEOFF = 1.e-14f;
  if (std::abs(ray_p) < TOL_ZERO_TAKEOFF) ray_p = std::copysign(TOL_ZERO_TAKEOFF, ray_p);

  // maximum period
  const Real Tg = 1.0f / ff0;

  Real DF_FK = 0.0f;
  find_size_of_working_arrays(deltat, freq_sampling_fk, tmax_fk, NF_FOR_STORING,
                              NF_FOR_FFT, NPOW_FOR_INTERP, NP_RESAMP, DF_FK);

  // user output
  if (myrank == 0) {
    std::cout << "  computed FK parameters:\n"
              << "    frequency sampling rate        = " << freq_sampling_fk << " (Hz)\n"
              << "    number of frequencies to store = " << NF_FOR_STORING << "\n"
              << "    number of frequencies for FFT  = " << NF_FOR_FFT << "\n"
              << "    power of 2 for FFT             = " << NPOW_FOR_INTERP << "\n"
              << "\n"
              << "    simulation time step           = " << deltat << " (s)\n"
              << "    total simulation length        = " << NSTEP * deltat << " (s)\n"
              << "\n"
              << "    FK time resampling rate        = " << NP_RESAMP << "\n"
              << "    new time step for F-K          = " << NP_RESAMP * deltat << " (s)\n"
              << "    new time window length         = " << tmax_fk << " (s)\n"
              << "\n"
              << "    frequency step for F-K         = " << DF_FK << " (Hz)\n";
    flush_stdout();
  }

  // safety check with number of simulation time steps
  if (NSTEP / NP_RESAMP > NF_FOR_STORING + NP_RESAMP) {
    if (myrank == 0) {
      std::cout << "Error: FK time window length " << tmax_fk << " and NF_for_storing "
                << NF_FOR_STORING << std::endl;
      std::cout << "       are too small for chosen simulation length with NSTEP = " << NSTEP
                << std::endl;
      std::cout << std::endl;
      std::cout << "       you could use a smaller NSTEP <= " << NF_FOR_STORING * NP_RESAMP
                << std::endl;
      std::cout << "       or" << std::endl;
      std::cout << "       increase FK window length larger than "
                << (NSTEP / NP_RESAMP - NP_RESAMP) * NP_RESAMP * deltat << std::endl;
      std::cout << "       to have a NF for storing  larger than "
                << (NSTEP / NP_RESAMP - NP_RESAMP) << std::endl;
    }
    fk_stop("Invalid FK setting");
  }

  // safety check
  if (NP_RESAMP == 0) {
    if (myrank == 0) {
      std::cout << "Error: FK resampling rate " << NP_RESAMP
                << " is invalid for frequency sampling rate " << freq_sampling_fk << std::endl;
      std::cout << "       and the chosen simulation DT = " << deltat << std::endl;
      std::cout << std::endl;
      std::cout << "       you could use a higher frequency sampling rate> " << 1.0f / deltat
                << std::endl;
      std::cout << "       (or increase the time stepping size DT if possible)" << std::endl;
    }
    fk_stop("Invalid FK setting");
  }

  // limits resampling sizes
  if (NP_RESAMP > 10000) {
    if (myrank == 0) {
      std::cout << "Error: FK resampling rate " << NP_RESAMP
                << " is too high for frequency sampling rate " << freq_sampling_fk << std::endl;
      std::cout << "       and the chosen simulation DT = " << deltat << std::endl;
      std::cout << std::endl;
      std::cout << "       you could use a higher frequency sampling rate> " << 1.0f / (10000 * deltat)
                << std::endl;
      std::cout << "       (or increase the time stepping size DT if possible)" << std::endl;
    }
    fk_stop("Invalid FK setting");
  }

  // material parameters at each face block (kept per GLL point of the block)
  xi1.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  xim.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  bdlambdamu.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  for (int ib = 1; ib <= nb; ++ib) {
    const Real zmid = zb[(ib - 1) * NGLLSQUARE + NGLLMID - 1];
    Real ztop = 0.0f;
    int ilayer = 1;
    for (ilayer = 1; ilayer <= nlayer - 1; ++ilayer) {
      ztop = ztop - h_FK[ilayer - 1];
      if (ztop < zmid) break;
    }
    if (ztop > zmid) ilayer = nlayer;

    const Real rho_tmp = rho_FK[ilayer - 1];
    const Real alpha_tmp = alpha_FK[ilayer - 1];
    const Real beta_tmp = beta_FK[ilayer - 1];
    const Real kappa_tmp =
        rho_tmp * (alpha_tmp * alpha_tmp - 4.0f / 3.0f * beta_tmp * beta_tmp);
    const Real mu_tmp = rho_tmp * beta_tmp * beta_tmp;
    const Real xi = mu_tmp / (kappa_tmp + 4.0f / 3.0f * mu_tmp);
    for (int igll = 0; igll < NGLLSQUARE; ++igll) {
      xi1[(ib - 1) * NGLLSQUARE + igll] = 1.0f - 2.0f * xi;
      xim[(ib - 1) * NGLLSQUARE + igll] = (1.0f - xi) * mu_tmp;
      bdlambdamu[(ib - 1) * NGLLSQUARE + igll] =
          (3.0f * kappa_tmp - 2.0f * mu_tmp) / (6.0f * kappa_tmp + 2.0f * mu_tmp);
    }
  }

  const int klo = -NP_RESAMP;
  const int khi = NF_FOR_STORING + NP_RESAMP;

  // first FK run: displacement at the discontinuity points
  displ_FK.resize(THREE, np, klo, khi);
  Tract_FK.resize(THREE, np, klo, khi);
  Tdelay_vec.resize(np);
  pressure_FK.resize(1, np, klo, khi);
  displ_FK.fill(0.0f);
  Tract_FK.fill(0.0f);
  pressure_FK.fill(0.0f);

  xx.assign(xp.begin(), xp.end());
  yy.assign(yp.begin(), yp.end());
  zz.resize(np);
  for (int i = 0; i < np; ++i) zz[i] = zp[i] - Z_REF_for_FK;

  // note: the Fortran original passed mu_FK here; rho_FK is the physically
  // correct argument (the receiver program does the same), and mu_FK would
  // make the acoustic-layer formulas singular (rho = 0 in fluid layers)
  FK(alpha_FK, beta_FK, rho_FK, h_FK, nlayer, Tg, ray_p, phi_FK, xx0, yy0, zz0,
     tt0, deltat, NSTEP, np, type_kpsv_fk, NF_FOR_STORING, NPOW_FOR_FFT, NP_RESAMP,
     DF_FK, false);

  // local buffers for the injection field, at the FK (resampled) time grid
  FArray3 displ, accel, traction;
  displ.resize(THREE, np, klo, khi);
  accel.resize(THREE, np, klo, khi);
  traction.resize(THREE, nb * NGLLSQUARE, klo, khi);
  displ.fill(0.0f);
  accel.fill(0.0f);
  traction.fill(0.0f);

  // copy the point displacement and compute the acceleration as the second
  // time derivative (central finite differences) of the displacement
  const Real dt_fk = static_cast<Real>(NP_RESAMP) * deltat;
  const Real inv_dt2 = 1.0f / (dt_fk * dt_fk);
  for (int c = 1; c <= THREE; ++c) {
    for (int ip = 1; ip <= np; ++ip) {
      for (int k = 1; k <= NF_FOR_STORING; ++k) {
        const Real d = displ_FK(c, ip, k);
        displ(c, ip, k) = d;
        // central differences; samples 0 and NF_FOR_STORING+1 are zero-padding
        accel(c, ip, k) =
            (displ_FK(c, ip, k + 1) - 2.0f * d + displ_FK(c, ip, k - 1)) * inv_dt2;
      }
    }
  }

  // second FK run: displacement and traction at the discontinuity faces
  displ_FK.resize(THREE, nb * NGLLSQUARE, klo, khi);
  Tract_FK.resize(THREE, nb * NGLLSQUARE, klo, khi);
  Tdelay_vec.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  pressure_FK.resize(1, nb * NGLLSQUARE, klo, khi);
  displ_FK.fill(0.0f);
  Tract_FK.fill(0.0f);
  pressure_FK.fill(0.0f);

  xx.assign(xb.begin(), xb.end());
  yy.assign(yb.begin(), yb.end());
  zz.resize(static_cast<std::size_t>(nb) * NGLLSQUARE);
  for (int i = 0; i < nb * NGLLSQUARE; ++i) zz[i] = zb[i] - Z_REF_for_FK;
  nmx.assign(nxb.begin(), nxb.end());
  nmy.assign(nyb.begin(), nyb.end());
  nmz.assign(nzb.begin(), nzb.end());

  FK(alpha_FK, beta_FK, rho_FK, h_FK, nlayer, Tg, ray_p, phi_FK, xx0, yy0, zz0,
     tt0, deltat, NSTEP, nb * NGLLSQUARE, type_kpsv_fk, NF_FOR_STORING,
     NPOW_FOR_FFT, NP_RESAMP, DF_FK, true);

  // copy the face traction
  for (int c = 1; c <= THREE; ++c) {
    for (int ip = 1; ip <= nb * NGLLSQUARE; ++ip) {
      for (int k = 1; k <= NF_FOR_STORING; ++k) traction(c, ip, k) = Tract_FK(c, ip, k);
    }
  }

  // writes the injection field, one record per quantity and time step
  std::snprintf(fn, sizeof(fn), "DATABASES_MPI/proc%06d_wavefield_discontinuity.bin", myrank);
  std::ofstream out(fn, std::ios::binary);
  if (!out.is_open()) fk_stop("error opening output file: " + std::string(fn));

  std::ofstream inj_displ;
  if (myrank == 0) inj_displ.open("injection_displ");

  for (int it_tmp = 1; it_tmp <= NSTEP; ++it_tmp) {
    // FK coupling
    // find indices
    const int ii = (it_tmp + NP_RESAMP - 1) / NP_RESAMP;
    const int kk = it_tmp - (ii - 1) * NP_RESAMP;
    const Real w = static_cast<Real>(kk - 1) / static_cast<Real>(NP_RESAMP);

    // Cubic spline values
    const Real cs4 = w * w * w / 6.0f;
    const Real cs1 = 1.0f / 6.0f + w * (w - 1.0f) / 2.0f - cs4;
    const Real cs3 = w + cs1 - 2.0f * cs4;
    const Real cs2 = 1.0f - cs1 - cs3 - cs4;

    // interpolation indices
    const int iim1 = ii - 1; // 0,..
    const int iip1 = ii + 1; // 2,..
    const int iip2 = ii + 2; // 3,..

    // cubic-spline interpolation of displ, accel and traction
    std::vector<Real> rec_d(static_cast<std::size_t>(THREE) * np, 0.0f);
    std::vector<Real> rec_a(static_cast<std::size_t>(THREE) * np, 0.0f);
    std::vector<Real> rec_t(static_cast<std::size_t>(THREE) * nb * NGLLSQUARE, 0.0f);
    for (int ip = 1; ip <= np; ++ip) {
      for (int c = 1; c <= THREE; ++c) {
        rec_d[(ip - 1) * THREE + (c - 1)] =
            cs1 * displ(c, ip, iim1) + cs2 * displ(c, ip, ii) +
            cs3 * displ(c, ip, iip1) + cs4 * displ(c, ip, iip2);
        rec_a[(ip - 1) * THREE + (c - 1)] =
            cs1 * accel(c, ip, iim1) + cs2 * accel(c, ip, ii) +
            cs3 * accel(c, ip, iip1) + cs4 * accel(c, ip, iip2);
      }
    }
    for (int ip = 1; ip <= nb * NGLLSQUARE; ++ip) {
      for (int c = 1; c <= THREE; ++c) {
        rec_t[(ip - 1) * THREE + (c - 1)] =
            cs1 * traction(c, ip, iim1) + cs2 * traction(c, ip, ii) +
            cs3 * traction(c, ip, iip1) + cs4 * traction(c, ip, iip2);
      }
    }

    write_record(out, rec_d.data(), rec_d.size());
    write_record(out, rec_a.data(), rec_a.size());
    write_record(out, rec_t.data(), rec_t.size());

    // time
    if (myrank == 0) {
      const Real time_t = (it_tmp - 1) * deltat - tt0;
      const Real zdisp =
          cs1 * displ(3, 1, iim1) + cs2 * displ(3, 1, ii) +
          cs3 * displ(3, 1, iip1) + cs4 * displ(3, 1, iip2);
      inj_displ << time_t << " " << zdisp << "\n";
    }
  }
  out.close();
  if (myrank == 0) inj_displ.close();

  MPI_Finalize();
  return 0;
}
