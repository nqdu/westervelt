#include "fk_coupling/fk_model.hpp"

#include "fk_coupling/fk_utils.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fk {

void find_size_of_working_arrays(Real deltat, Real freq_sampling_fk,
                                 Real& tmax_fk, int& NF_FOR_STORING,
                                 int& NF_FOR_FFT, int& NPOW_FOR_INTERP,
                                 int& NP_RESAMP, Real& DF_FK) {
  // sampling frequency to store fk solution
  const Real Frq_ech_Fk = freq_sampling_fk;

  // sampling time step to store fk solution
  Real dt_min_fk = 1.0f / Frq_ech_Fk;

  // compute resampling rate
  NP_RESAMP = static_cast<int>(std::floor(dt_min_fk / deltat));

  // checks sampling rate
  if (NP_RESAMP == 0) NP_RESAMP = 1;

  // update dt for fk with respect to integer np_resampling
  dt_min_fk = static_cast<Real>(NP_RESAMP) * deltat; // FK storage time step

  // Keep the requested background window even for a short SEM record. A
  // short output does not imply a short-period source spectrum; clipping the
  // window could make sigma so large that the shifted Gaussian overflowed.
  // Also retain enough stored samples for every requested output time.
  const Real tmax_use = std::max(tmax_fk, static_cast<Real>(NSTEP) * deltat);

  // compute number of time steps to store
  NF_FOR_STORING = static_cast<int>(std::ceil(tmax_use / dt_min_fk));

  // in power of two
  NF_FOR_STORING = static_cast<int>(std::ceil(std::log(static_cast<Real>(NF_FOR_STORING)) /
                                              std::log(2.0f)));

  // multiply by 2 in order to do an inverse FFT
  NF_FOR_FFT = 1 << (NF_FOR_STORING + 1);

  NPOW_FOR_INTERP = NF_FOR_STORING + 1;
  NF_FOR_STORING = 1 << NF_FOR_STORING;

  // now we have this new time window
  tmax_fk = dt_min_fk * NF_FOR_FFT;

  // step in frequency for fk
  DF_FK = 1.0f / tmax_fk;
}

void ReadFKModelInput() {
  // set default values
  tt0 = 0.0f;       // origin time
  tmax_fk = 128.0f; // time window length

  ff0 = 0.1f;            // frequency maximum in Hz
  freq_sampling_fk = 10.0f; // frequency sampling rate in Hz
  amplitude_fk = 1.0f;   // amplitude factor

  type_kpsv_fk = 1; // 1 == P-wave / 2 == SV-wave

  // READING input file
  std::ifstream in(FKMODEL_FILE.c_str());
  if (!in.is_open()) fk_stop("error opening FK model file: " + FKMODEL_FILE);

  attenuation = Attenuation{};
  std::vector<Real> rho_fk_input, vp_fk_input, vs_fk_input, ztop_fk_input;
  std::vector<int> ilayer_fk_input;

  std::string line;
  while (std::getline(in, line)) {
    if (line.size() < 1 || line[0] == '#') continue;

    std::istringstream iss(line);
    std::string keyword, keyvalue;
    iss >> keyword >> keyvalue;
    if (iss.fail()) continue;

    if (keyword == "NLAYER") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> nlayer;

      alpha_FK.assign(nlayer, 0.0f);
      beta_FK.assign(nlayer, 0.0f);
      rho_FK.assign(nlayer, 0.0f);
      mu_FK.assign(nlayer, 0.0f);
      h_FK.assign(nlayer, 0.0f);

      rho_fk_input.assign(nlayer, 0.0f);
      vp_fk_input.assign(nlayer, 0.0f);
      vs_fk_input.assign(nlayer, 0.0f);
      ztop_fk_input.assign(nlayer + 1, 0.0f);
      ilayer_fk_input.assign(nlayer + 1, -1);
    } else if (keyword == "LAYER") {
      std::string keyword_tmp;
      int ilayer;
      Real rho_layer, vp_layer, vs_layer, ztop_layer;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> ilayer >> rho_layer >> vp_layer >> vs_layer >> ztop_layer;

      ilayer_fk_input[ilayer - 1] = ilayer;
      rho_fk_input[ilayer - 1] = rho_layer;
      vp_fk_input[ilayer - 1] = vp_layer;
      vs_fk_input[ilayer - 1] = vs_layer;
      ztop_fk_input[ilayer - 1] = ztop_layer;
    } else if (keyword == "ATTENUATION_MODEL") {
      attenuation.set_model(keyvalue);
    } else if (keyword == "QKAPPA" || keyword == "QMU" ||
               keyword == "W_SOLID" || keyword == "TAU_SOLID" ||
               keyword == "W_FLUID" || keyword == "TAU_FLUID") {
      auto& values = keyword=="QKAPPA" ? attenuation.qkappa : keyword=="QMU" ? attenuation.qmu :
                     keyword=="W_SOLID" ? attenuation.w_solid : keyword=="TAU_SOLID" ? attenuation.tau_solid :
                     keyword=="W_FLUID" ? attenuation.w_fluid : attenuation.tau_fluid;
      std::istringstream data(line.substr(line.find_first_of(" \t")));
      double value;
      while(data >> value) values.push_back(value);
    } else if (keyword == "FREQ_REF") {
      attenuation.freq_ref = std::stod(keyvalue);
    } else if (keyword == "FREQ_RANGE") {
      std::istringstream data(line);
      data >> keyword >> attenuation.fmin >> attenuation.fmax;
    } else if (keyword == "INCIDENT_WAVE") {
      std::string keyword_tmp, incident_wave;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> incident_wave;

      if (incident_wave == "p" || incident_wave == "P") {
        type_kpsv_fk = 1;
      } else if (incident_wave == "sv" || incident_wave == "SV") {
        type_kpsv_fk = 2;
      } else {
        type_kpsv_fk = 1;
      }
    } else if (keyword == "BACK_AZIMUTH") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> phi_FK;
      phi_FK = -phi_FK - 90.0f;
    } else if (keyword == "AZIMUTH") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> phi_FK;
      phi_FK = 90.0f - phi_FK;
    } else if (keyword == "TAKE_OFF") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> theta_FK;
    } else if (keyword == "ORIGIN_WAVEFRONT") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> xx0 >> yy0 >> zz0;
    } else if (keyword == "ORIGIN_TIME") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> tt0;
    } else if (keyword == "NSTEP") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> NSTEP;
    } else if (keyword == "deltat") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> deltat;
    } else if (keyword == "FREQUENCY_MAX") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> ff0;
    } else if (keyword == "FREQUENCY_SAMPLING") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> freq_sampling_fk;
    } else if (keyword == "TIME_WINDOW") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> tmax_fk;
    } else if (keyword == "AMPLITUDE") {
      std::string keyword_tmp;
      std::istringstream iss2(line);
      iss2 >> keyword_tmp >> amplitude_fk;
    }
  }

  if (!ilayer_fk_input.empty()) {
    // the bottom half-space layer shares the properties of the last layer
    ilayer_fk_input[nlayer] = ilayer_fk_input[nlayer - 1];
    ztop_fk_input[nlayer] = ztop_fk_input[nlayer - 1];

    // Z coordinate reference for top of lower-halfspace (last layer input)
    Z_REF_for_FK = ztop_fk_input[nlayer - 1];

    for (int ilayer = 1; ilayer <= nlayer; ++ilayer) {
      alpha_FK[ilayer - 1] = vp_fk_input[ilayer - 1];
      beta_FK[ilayer - 1] = vs_fk_input[ilayer - 1];
      rho_FK[ilayer - 1] = rho_fk_input[ilayer - 1];

      mu_FK[ilayer - 1] = rho_fk_input[ilayer - 1] * vs_fk_input[ilayer - 1] *
                          vs_fk_input[ilayer - 1];
      h_FK[ilayer - 1] = ztop_fk_input[ilayer - 1] - ztop_fk_input[ilayer];

      // checks if layer has values
      if (ilayer_fk_input[ilayer - 1] == -1) {
        std::cout << " ERROR READING FK INPUT FILE " << std::endl;
        std::cout << " MISSING LAYER " << ilayer << std::endl;
        fk_stop("Missing layer in FK model");
      }

      // checks vp,rho are strictly positive
      if (alpha_FK[ilayer - 1] <= 0.0f || rho_FK[ilayer - 1] <= 0.0f) {
        std::cout << "Error: invalid elastic material for FK coupling in layer " << ilayer
                  << std::endl;
        std::cout << "  vp = " << alpha_FK[ilayer - 1] << " vs = " << beta_FK[ilayer - 1]
                  << " rho = " << rho_FK[ilayer - 1] << std::endl;
        std::cout << "vp & rho must be strictly positive" << std::endl;
        fk_stop("Invalid material for FK coupling found in ReadFKModelInput() routine");
      }

      // checks if vs is strictly positive for SV coupling
      if (type_kpsv_fk == 2) {
        if (beta_FK[ilayer - 1] <= 0.0f) {
          std::cout << "Error: invalid elastic material for FK coupling in layer " << ilayer
                    << std::endl;
          std::cout << "  vp = " << alpha_FK[ilayer - 1] << " vs = " << beta_FK[ilayer - 1]
                    << " rho = " << rho_FK[ilayer - 1] << std::endl;
          std::cout << "vp, vs & rho must be strictly positive (in particular vs must be > 0) "
                       "for SV incident wave"
                    << std::endl;
          fk_stop("Invalid elastic material for FK coupling found in ReadFKModelInput() routine");
        }
      }
    }
  } else {
    std::cout << " ERROR READING FK INPUT FILE " << std::endl;
    std::cout << " NOT BE ABLE TO READ MODEL PROPERTIES " << std::endl;
    fk_stop("Error reading FK input file");
  }

  // user output
  if (myrank == 0 && verbose) {
    std::cout << "\n"
              << "**********************************************\n"
              << "         USING FK INJECTION TECHNIQUE         \n"
              << "**********************************************\n"
              << "\n"
              << "  Model : " << nlayer << " layers \n"
              << "\n";
    for (int ilayer = 1; ilayer <= nlayer; ++ilayer) {
      std::cout << "   layer " << ilayer << " rho = " << rho_FK[ilayer - 1]
                << " vp  = " << alpha_FK[ilayer - 1] << " vs  = " << beta_FK[ilayer - 1]
                << " Height = " << h_FK[ilayer - 1] << std::endl;
    }
    std::cout << "\n"
              << "  FK (azimuth) angle phi   = " << phi_FK << " (deg)\n"
              << "  FK  take-off angle theta = " << theta_FK << " (deg)\n"
              << "\n"
              << "  Origin wavefront point FK           : " << xx0 << " " << yy0 << " " << zz0
              << "\n"
              << "  Time shift  FK                      : " << tt0 << "\n"
              << "  Time discretization in SEM          : " << deltat << "\n"
              << "  Number of steps in SEM              : " << NSTEP << "\n"
              << "  Z reference for FK routine          : " << Z_REF_for_FK << "\n"
              << "\n"
              << "  Time window for FK computing        : " << tmax_fk << "\n"
              << "  Frequency max                       : " << ff0 << "\n"
              << "  Frequency sampling rate             : " << freq_sampling_fk << "\n"
              << "  Amplitude factor                    : " << amplitude_fk << "\n"
              << "\n"
              << "  Type of incoming wave (1=P), (2=SV) : " << type_kpsv_fk << "\n";
    flush_stdout();
  }
}

} // namespace fk
