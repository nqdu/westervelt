// pybind11 bindings for the FK coupling solver.
// Exposes the low-level fk_core() function: flat point geometry plus an
// explicit per-point elastic/fluid classification. The Python package
// (fk_coupling/__init__.py) builds the user-facing fk() and fk_bc() APIs on
// top of it.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <fk_coupling/fk_core.hpp>
#include <fk_coupling/fk_injection.hpp>
#include <fk_coupling/fk_model.hpp>
#include <fk_coupling/fk_utils.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

// numpy array type that accepts any numeric dtype (float32, float64, ...) and
// non-contiguous input: pybind11 forcecasts to a contiguous double array
using F64Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BoolArray = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using I32Array = py::array_t<int, py::array::c_style | py::array::forcecast>;

// reads a 1-D buffer as a contiguous std::vector<Real> (float32)
std::vector<fk::Real> to_real_vec(const F64Array& a, const char* name) {
  const auto buf = a.request();
  if (buf.ndim != 1) throw std::runtime_error(std::string(name) + ": expected a 1-D array");
  std::vector<fk::Real> v(static_cast<std::size_t>(buf.shape[0]));
  const double* p = static_cast<const double*>(buf.ptr);
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = static_cast<fk::Real>(p[i]);
  return v;
}

// copies a (C, npt, nstep) column-major buffer into a (nstep, npt, C)
// row-major numpy array
void transpose_to_3d(py::array_t<float>& arr, const std::vector<float>& data, int nstep,
                     int npt, int C) {
  float* p = static_cast<float*>(arr.request().ptr);
  for (int it = 0; it < nstep; ++it)
    for (int ip = 0; ip < npt; ++ip)
      for (int c = 0; c < C; ++c)
        p[(static_cast<long>(it) * npt + ip) * C + c] = data[(c * npt + ip) * nstep + it];
}

} // namespace

PYBIND11_MODULE(libfk, m) {
  m.doc() = "FK coupling solver (C++ core)";

  m.def(
      "fk_core",
      [](const F64Array& x, const F64Array& y, const F64Array& z, const F64Array& norm,
         const F64Array& rho, const F64Array& vp, const F64Array& vs, const F64Array& h,
         const BoolArray& is_point_el, const I32Array& point_loc, int incident,
         double phi_deg, double theta_deg, double x0, double y0, double z0, double t0,
         double dt, int nstep, double freq_max, double freq_sampling, double time_window,
         double amplitude, double z_ref, bool disp, const py::dict& att, bool derivatives) -> py::tuple {
        using namespace fk;

        if (x.ndim() != 1 || y.ndim() != 1 || z.ndim() != 1 || is_point_el.ndim() != 1)
          throw std::invalid_argument("fk_core: point arrays must be one dimensional");
        if (!(std::isfinite(dt) && dt > 0. && nstep > 1 &&
              std::isfinite(freq_max) && freq_max > 0. &&
              std::isfinite(freq_sampling) && freq_sampling > 0. &&
              std::isfinite(time_window) && time_window > 0. &&
              std::isfinite(t0) && std::isfinite(theta_deg) && std::abs(theta_deg) < 90.))
          throw std::invalid_argument("fk_core: invalid time/frequency sampling or takeoff angle");
        if (incident != 1 && incident != 2)
          throw std::invalid_argument("fk_core: incident must be P (1) or SV (2)");
        const int npt = static_cast<int>(x.request().shape[0]);
        if (y.request().shape[0] != npt || z.request().shape[0] != npt)
          throw std::runtime_error("fk_core: x, y, z must have the same length");
        if (norm.request().ndim != 2 || norm.request().shape[0] != npt ||
            norm.request().shape[1] != 3)
          throw std::runtime_error("fk_core: norm must have shape (npt, 3)");
        if (is_point_el.request().shape[0] != npt)
          throw std::runtime_error("fk_core: is_point_el must have length npt");

        verbose = disp;

        // model
        alpha_FK = to_real_vec(vp, "vp");
        beta_FK = to_real_vec(vs, "vs");
        rho_FK = to_real_vec(rho, "rho");
        h_FK = to_real_vec(h, "h");
        nlayer = static_cast<int>(alpha_FK.size());
        if (beta_FK.size() != alpha_FK.size() || rho_FK.size() != alpha_FK.size() ||
            h_FK.size() != alpha_FK.size())
          throw std::runtime_error("fk_core: rho, vp, vs, h must have the same length");
        if (nlayer == 0 || beta_FK.back() <= 0.)
          throw std::invalid_argument("fk_core: the incident half-space must be solid");
        for (int j = 0; j < nlayer; ++j) {
          if (!(std::isfinite(alpha_FK[j]) && alpha_FK[j] > 0. &&
                std::isfinite(beta_FK[j]) && beta_FK[j] >= 0. &&
                std::isfinite(rho_FK[j]) && rho_FK[j] > 0. &&
                std::isfinite(h_FK[j]) && h_FK[j] >= 0. &&
                alpha_FK[j]*alpha_FK[j] > 4./3.*beta_FK[j]*beta_FK[j]))
            throw std::invalid_argument("fk_core: invalid layer density, velocity or thickness");
        }
        mu_FK.assign(nlayer, 0.0f);
        for (int i = 0; i < nlayer; ++i) mu_FK[i] = rho_FK[i] * beta_FK[i] * beta_FK[i];

        // Reset module state on every call, including lossless calls.
        attenuation = Attenuation{};
        if(att.contains("model")) attenuation.set_model(py::cast<std::string>(att["model"]));
        auto read_vector = [&](const char* key, std::vector<double>& target) {
          if(att.contains(key)) target=py::cast<std::vector<double>>(att[key]);
        };
        read_vector("qkappa",attenuation.qkappa); read_vector("qmu",attenuation.qmu);
        read_vector("w_solid",attenuation.w_solid); read_vector("tau_solid",attenuation.tau_solid);
        read_vector("w_fluid",attenuation.w_fluid); read_vector("tau_fluid",attenuation.tau_fluid);
        if(att.contains("freq_ref")) attenuation.freq_ref=py::cast<double>(att["freq_ref"]);
        if(att.contains("freq_range")) {
          auto band=py::cast<std::vector<double>>(att["freq_range"]);
          if(band.size()!=2) throw std::invalid_argument("freq_range needs two entries");
          attenuation.fmin=band[0]; attenuation.fmax=band[1];
        }
        attenuation.validate(nlayer);

        // source parameters (as in ReadFKModelInput + compute_fk_receiver)
        type_kpsv_fk = incident; // 1 == P-wave, 2 == SV-wave
        phi_FK = static_cast<Real>(phi_deg * PI / 180.0);
        theta_FK = static_cast<Real>(theta_deg * PI / 180.0);
        xx0 = static_cast<Real>(x0);
        yy0 = static_cast<Real>(y0);
        zz0 = static_cast<Real>(z0 - z_ref);
        tt0 = static_cast<Real>(t0);
        deltat = static_cast<Real>(dt);
        NSTEP = nstep;
        ff0 = static_cast<Real>(freq_max);
        freq_sampling_fk = static_cast<Real>(freq_sampling);
        tmax_fk = static_cast<Real>(time_window);
        amplitude_fk = static_cast<Real>(amplitude);
        Z_REF_for_FK = static_cast<Real>(z_ref);

        // ray parameter p (according to Snell's law)
        Real ray_p = 0.0f;
        if (type_kpsv_fk == 1) {
          ray_p = std::sin(theta_FK) / alpha_FK[nlayer - 1];
        } else {
          ray_p = std::sin(theta_FK) / beta_FK[nlayer - 1];
        }
        constexpr Real TOL_ZERO_TAKEOFF = 1.e-14f;
        if (std::abs(ray_p) < TOL_ZERO_TAKEOFF)
          ray_p = std::copysign(TOL_ZERO_TAKEOFF, ray_p);

        // maximum period
        const Real Tg = 1.0f / ff0;

        Real DF_FK = 0.0f;
        find_size_of_working_arrays(deltat, freq_sampling_fk, tmax_fk, NF_FOR_STORING,
                                    NF_FOR_FFT, NPOW_FOR_INTERP, NP_RESAMP, DF_FK);

        if (NSTEP / NP_RESAMP > NF_FOR_STORING + NP_RESAMP)
          fk_stop("Invalid FK setting: time window too small for NSTEP");
        if (NP_RESAMP > 10000) fk_stop("Invalid FK setting: NP_RESAMP too large");

        // geometry
        const int klo = -std::max(NP_RESAMP, 2);
        const int khi = NF_FOR_STORING + std::max(NP_RESAMP, 2);
        displ_FK.resize(3, npt, klo, khi);
        Tract_FK.resize(3, npt, klo, khi);
        pressure_FK.resize(1, npt, klo, khi);
        displ_FK.fill(0.0f);
        Tract_FK.fill(0.0f);
        pressure_FK.fill(0.0f);
        Tdelay_vec.resize(npt);

        xx = to_real_vec(x, "x");
        yy = to_real_vec(y, "y");
        zz = to_real_vec(z, "z");
        for (auto& v : zz) v -= Z_REF_for_FK;

        // optional per-point layer override; points left unset (an empty
        // input array, or point_loc[i] <= 0) are filled in below from the
        // depth scan, so point_loc_vec ends up fully populated and FK() can
        // reuse it instead of repeating the scan itself
        std::vector<int> point_loc_vec(npt, 0);
        if (point_loc.request().size != 0) {
          if (point_loc.request().ndim != 1 || point_loc.request().shape[0] != npt)
            throw std::runtime_error("fk_core: point_loc must have length npt");
          const int* p = static_cast<const int*>(point_loc.request().ptr);
          for (int i = 0; i < npt; ++i) point_loc_vec[i] = p[i];
        }

        // material parameters per point (used by the elastic traction path),
        // taken from the layer the point lies in, as in the injection program
        xi1.resize(npt);
        xim.resize(npt);
        bdlambdamu.resize(npt);
        for (int i = 0; i < npt; ++i) {
          // find the layer of this point (same scan as inside FK)
          int ilayer;
          if (point_loc_vec[i] > 0) {
            ilayer = point_loc_vec[i];
          } else {
            ilayer = nlayer;
            for (int j = nlayer - 1; j >= 1; --j) {
              Real s = 0.0f;
              for (int k = j; k <= nlayer - 1; ++k) s += h_FK[k - 1];
              if (zz[i] <= s) {
                ilayer = j;
                break;
              }
            }
            point_loc_vec[i] = ilayer;
          }
          if (ilayer < 1 || ilayer > nlayer)
            throw std::runtime_error("fk_core: point_loc must be in [1, nlayer]");
          const Real rho_tmp = rho_FK[ilayer - 1];
          const Real alpha_tmp = alpha_FK[ilayer - 1];
          const Real beta_tmp = beta_FK[ilayer - 1];
          const Real kappa_tmp =
              rho_tmp * (alpha_tmp * alpha_tmp - 4.0f / 3.0f * beta_tmp * beta_tmp);
          const Real mu_tmp = rho_tmp * beta_tmp * beta_tmp;
          const Real xi = mu_tmp / (kappa_tmp + 4.0f / 3.0f * mu_tmp);
          xi1[i] = 1.0f - 2.0f * xi;
          xim[i] = (1.0f - xi) * mu_tmp;
          bdlambdamu[i] = (3.0f * kappa_tmp - 2.0f * mu_tmp) /
                          (6.0f * kappa_tmp + 2.0f * mu_tmp);
        }

        nmx.resize(npt);
        nmy.resize(npt);
        nmz.resize(npt);
        {
          const auto nb = norm.request();
          const double* p = static_cast<const double*>(nb.ptr);
          for (int i = 0; i < npt; ++i) {
            nmx[i] = static_cast<Real>(p[i * 3 + 0]);
            nmy[i] = static_cast<Real>(p[i * 3 + 1]);
            nmz[i] = static_cast<Real>(p[i * 3 + 2]);
          }
        }

        // per-point elastic/fluid classification (the surface-level decision
        // is made on the Python side and passed down here)
        is_point_el_override.assign(npt, 1);
        {
          const auto ib = is_point_el.request();
          const bool* p = static_cast<const bool*>(ib.ptr);
          for (int i = 0; i < npt; ++i) is_point_el_override[i] = p[i] ? 1 : 0;
        }

        point_loc_override = point_loc_vec;

        // solve (fk_stop throws std::runtime_error -> translated to a Python
        // exception by pybind11)
        FK(alpha_FK, beta_FK, rho_FK, h_FK, nlayer, Tg, ray_p, phi_FK, xx0, yy0, zz0,
           tt0, deltat, NSTEP, npt, type_kpsv_fk, NF_FOR_STORING, NPOW_FOR_FFT,
           NP_RESAMP, DF_FK, true);

        is_point_el_override.clear();
        point_loc_override.clear();

        // cubic-spline interpolation from the FK sampling to the simulation
        // time steps (displ_FK/Tract_FK/pressure_FK hold the spline
        // coefficients computed by FK); internal storage is (C, npt, nstep)
        const int ncomp = 3;
        std::vector<float> out_d(static_cast<std::size_t>(ncomp) * npt * NSTEP, 0.0f);
        std::vector<float> out_a(static_cast<std::size_t>(ncomp) * npt * NSTEP, 0.0f);
        std::vector<float> out_t(static_cast<std::size_t>(ncomp) * npt * NSTEP, 0.0f);
        std::vector<float> out_p(static_cast<std::size_t>(npt) * NSTEP, 0.0f);

        for (int ip = 1; ip <= npt; ++ip) {
          for (int it = 1; it <= NSTEP; ++it) {
            const int ii = (it + NP_RESAMP - 1) / NP_RESAMP;
            const int kk = it - (ii - 1) * NP_RESAMP;
            const Real w = static_cast<Real>(kk - 1) / static_cast<Real>(NP_RESAMP);
            const Real cs4 = w * w * w / 6.0f;
            const Real cs1 = 1.0f / 6.0f + w * (w - 1.0f) / 2.0f - cs4;
            const Real cs3 = w + cs1 - 2.0f * cs4;
            const Real cs2 = 1.0f - cs1 - cs3 - cs4;
            const int iim1 = ii - 1, iip1 = ii + 1, iip2 = ii + 2;

            const long base = (static_cast<long>(ip) - 1) * NSTEP + (it - 1);
            for (int c = 1; c <= 3; ++c) {
              out_d[(c - 1) * npt * NSTEP + base] =
                  cs1 * displ_FK(c, ip, iim1) + cs2 * displ_FK(c, ip, ii) +
                  cs3 * displ_FK(c, ip, iip1) + cs4 * displ_FK(c, ip, iip2);
              out_a[(c - 1) * npt * NSTEP + base] =
                  cs1 * accel_FK(c, ip, iim1) + cs2 * accel_FK(c, ip, ii) +
                  cs3 * accel_FK(c, ip, iip1) + cs4 * accel_FK(c, ip, iip2);
              out_t[(c - 1) * npt * NSTEP + base] =
                  cs1 * Tract_FK(c, ip, iim1) + cs2 * Tract_FK(c, ip, ii) +
                  cs3 * Tract_FK(c, ip, iip1) + cs4 * Tract_FK(c, ip, iip2);
            }
            out_p[base] = cs1 * pressure_FK(1, ip, iim1) + cs2 * pressure_FK(1, ip, ii) +
                          cs3 * pressure_FK(1, ip, iip1) + cs4 * pressure_FK(1, ip, iip2);
          }
        }

        // row-major (nstep, npt, C) numpy arrays
        std::vector<py::ssize_t> shape3 = {nstep, npt, 3};
        std::vector<py::ssize_t> shape1 = {nstep, npt, 1};
        py::array_t<float> displ(shape3);
        py::array_t<float> traction(shape3);
        py::array_t<float> pressure(shape1);
        transpose_to_3d(displ, out_d, nstep, npt, 3);
        transpose_to_3d(traction, out_t, nstep, npt, 3);
        transpose_to_3d(pressure, out_p, nstep, npt, 1);

        if (derivatives) {
          py::array_t<float> acceleration(shape3);
          transpose_to_3d(acceleration, out_a, nstep, npt, 3);
          return py::make_tuple(displ, traction, pressure, sigma0_bak, acceleration);
        }
        return py::make_tuple(displ, traction, pressure, sigma0_bak);
      },
      py::arg("x"), py::arg("y"), py::arg("z"), py::arg("norm"), py::arg("rho"),
      py::arg("vp"), py::arg("vs"), py::arg("h"), py::arg("is_point_el"),
      py::arg("point_loc") = I32Array(0), py::arg("incident"), py::arg("phi_deg"),
      py::arg("theta_deg"), py::arg("x0"), py::arg("y0"), py::arg("z0"), py::arg("t0"),
      py::arg("dt"), py::arg("nstep"), py::arg("freq_max"), py::arg("freq_sampling"),
      py::arg("time_window"), py::arg("amplitude"), py::arg("z_ref"), py::arg("disp"), py::arg("attenuation") = py::dict(), py::arg("derivatives") = false);
}
