// compute_fk_receiver: computes FK synthetics at receiver stations listed in
// DATA/STATIONS and writes them to OUTPUT_FILES (C++ port of
// compute_fk_receiver.f90)

#include <fk_coupling/fk_core.hpp>
#include <fk_coupling/fk_injection.hpp>
#include <fk_coupling/fk_model.hpp>
#include <fk_coupling/fk_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <charconv>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace fk;

int main() {
  constexpr int THREE = 3;

  std::string fn, line;
  const char* char_comp = "XYZ";

  std::vector<Real> xp, yp, zp;
  std::vector<std::string> nt_name, sta_name;

  Real ray_p = 0.0f, Tg = 0.0f, DF_FK = 0.0f;
  Real dummy = 0.0f;

  // counts the number of stations
  fn = "DATA/STATIONS";
  std::ifstream in(fn.c_str());
  if (!in.is_open()) fk_stop("error opening file: " + fn);
  int nlines = 0;
  while (std::getline(in, line)) ++nlines;
  in.close();

  const int np = nlines;
  xp.resize(np);
  yp.resize(np);
  zp.resize(np);
  nt_name.resize(np);
  sta_name.resize(np);

  in.open(fn.c_str());
  for (int ip = 0; ip < np; ++ip) {
    // sta_name, nt_name, y, x, dummy, z (note: y before x, as in STATIONS)
    in >> sta_name[ip] >> nt_name[ip] >> yp[ip] >> xp[ip] >> dummy >> zp[ip];
  }
  in.close();

  ReadFKModelInput();

  // converts origin point Z to reference framework depth for FK,
  // where top of lower half-space has to be at z==0
  zz0 = zz0 - Z_REF_for_FK;

  // converts to rad
  phi_FK = phi_FK * static_cast<Real>(PI / 180.0);  // azimuth
  theta_FK = theta_FK * static_cast<Real>(PI / 180.0); // take-off

  // ray parameter p (according to Snell's law: sin(theta1)/v1 == sin(theta2)/v2)
  if (type_kpsv_fk == 1) {
    // P-wave
    ray_p = std::sin(theta_FK) / alpha_FK[nlayer - 1]; // for vp (i.e., alpha)
  } else if (type_kpsv_fk == 2) {
    // SV-wave
    ray_p = std::sin(theta_FK) / beta_FK[nlayer - 1]; // for vs (i.e., beta)
  }

  // note: vertical incident (theta==0 -> p==0) is not handled.
  //       here, it limits ray parameter p to a very small value to handle
  //       the calculations
  constexpr Real TOL_ZERO_TAKEOFF = 1.e-14f;
  if (std::abs(ray_p) < TOL_ZERO_TAKEOFF) ray_p = std::copysign(TOL_ZERO_TAKEOFF, ray_p);

  // maximum period
  Tg = 1.0f / ff0;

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

  const int klo = -std::max(NP_RESAMP, 2);
  const int khi = NF_FOR_STORING + std::max(NP_RESAMP, 2);
  displ_FK.resize(THREE, np, klo, khi);
  Tract_FK.resize(THREE, np, klo, khi);
  pressure_FK.resize(1, np, klo, khi);
  Tdelay_vec.resize(np);
  displ_FK.fill(0.0f);
  Tract_FK.fill(0.0f);
  pressure_FK.fill(0.0f);

  xx.resize(np);
  yy.resize(np);
  zz.resize(np);
  for (int i = 0; i < np; ++i) {
    xx[i] = xp[i];
    yy[i] = yp[i];
    zz[i] = zp[i] - Z_REF_for_FK;
  }

  FK(alpha_FK, beta_FK, rho_FK, h_FK, nlayer, Tg, ray_p, phi_FK, xx0, yy0, zz0,
     tt0, deltat, NSTEP, np, type_kpsv_fk, NF_FOR_STORING, NPOW_FOR_FFT, NP_RESAMP,
     DF_FK, false);

  // writes one station/component file as two columns: time and value
  auto write_trace = [](const std::string& path, FArray3& seismogram, int ic, int ip,
                        Real tt0, Real deltat, int nstep) {
    std::ofstream out(path.c_str(), std::ios::out);
    if (!out.is_open()) fk_stop("error opening output file: " + path);

    // fast formatting with std::to_chars (locale-independent, much faster
    // than iostream or snprintf for millions of values); the whole trace is
    // formatted into memory and written in one shot
    std::string s;
    s.reserve(static_cast<std::size_t>(nstep) * 40);
    char tbuf[32], vbuf[32];
    for (int it_tmp = 1; it_tmp <= nstep; ++it_tmp) {
      const Real time_t = (it_tmp - 1) * deltat + tt0;
      const Real val = seismogram(ic, ip, it_tmp);
      const auto tr = std::to_chars(tbuf, tbuf + sizeof(tbuf), time_t,
                                    std::chars_format::scientific, 8);
      const auto vr = std::to_chars(vbuf, vbuf + sizeof(vbuf), val,
                                    std::chars_format::scientific, 8);
      s.append(tbuf, tr.ptr);
      s.push_back(' ');
      s.append(vbuf, vr.ptr);
      s.push_back('\n');
    }
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    out.close();
  };

  // cubic-spline interpolation from the FK sampling to the simulation time
  // steps, followed by the output, per station
  for (int ip = 1; ip <= np; ++ip) {
    FArray3 sd, sp;
    sd.resize(THREE, 1, 1, NSTEP);
    sp.resize(1, 1, 1, NSTEP);

    for (int it_tmp = 1; it_tmp <= NSTEP; ++it_tmp) {
      // FK coupling
      // find indices
      // example:
      //   np_resamp = 1 and it = 1,2,3,4,5,6, ..
      //   --> ii = 1,2,3,4,5,6,..
      //   np_resamp = 2 and it = 1,2,3,4,5,6, ..
      //   --> ii = 1,1,2,2,3,3,..
      const int ii = (it_tmp + NP_RESAMP - 1) / NP_RESAMP;
      // example:
      //       kk = 1,2,1,2,1,2,..
      const int kk = it_tmp - (ii - 1) * NP_RESAMP;
      // example:
      //       w = 0,1/2,0,1/2,..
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

      for (int c = 1; c <= THREE; ++c) {
        sd(c, 1, it_tmp) = cs1 * displ_FK(c, ip, iim1) + cs2 * displ_FK(c, ip, ii) +
                           cs3 * displ_FK(c, ip, iip1) + cs4 * displ_FK(c, ip, iip2);
      }
      sp(1, 1, it_tmp) = cs1 * pressure_FK(1, ip, iim1) + cs2 * pressure_FK(1, ip, ii) +
                         cs3 * pressure_FK(1, ip, iip1) + cs4 * pressure_FK(1, ip, iip2);
    }

    std::string fn;
    for (int ic = 0; ic < THREE; ++ic) {
      fn = "OUTPUT_FILES/" + nt_name[ip - 1] + "." + sta_name[ip - 1] + "." +
           std::string(1, char_comp[ic]) + ".fkd";
      write_trace(fn, sd, ic + 1, 1, tt0, deltat, NSTEP);
    }
    fn = "OUTPUT_FILES/" + nt_name[ip - 1] + "." + sta_name[ip - 1] + ".Z.fkp";
    write_trace(fn, sp, 1, 1, tt0, deltat, NSTEP);
  }

  return 0;
}
