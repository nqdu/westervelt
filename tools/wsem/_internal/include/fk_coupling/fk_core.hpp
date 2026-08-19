#ifndef FK_COUPLING_FK_CORE_HPP
#define FK_COUPLING_FK_CORE_HPP

#include "fk_injection.hpp"

#include <vector>

namespace fk {

// main FK solver (Fortran subroutine FK)
// writes the computed wavefields into the module arrays displ_FK,
// Tract_FK and pressure_FK; geometry is taken from the module arrays
// xx, yy, zz (points) plus xi1/xim/bdlambdamu and nmx/nmy/nmz (faces)
void FK(const std::vector<Real>& vp, const std::vector<Real>& vs,
        const std::vector<Real>& rho, const std::vector<Real>& H,
        int nlayer, Real Tg, Real ray_p, Real phi, Real x0, Real y0, Real z0,
        Real t0, Real dt, int npts, int npt, int kpsv, int& NF_FOR_STORING,
        int& NPOW_FOR_FFT, int NP_RESAMP, Real DF_FK, bool comp_stress);

} // namespace fk

#endif
