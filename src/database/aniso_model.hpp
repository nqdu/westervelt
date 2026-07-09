#ifndef _WAVESEM_MODEL_ANISO_H
#define _WAVESEM_MODEL_ANISO_H
#include "numerical.hpp"

namespace WaveSem3D {

void rotate_cijkl_model(
        Real *__restrict c21,
        Real x,Real y,Real z,
        bool radial2glob);

void rotate_cijkl_model(
        Real *__restrict c21,
        const Real *rot_mat,
        bool radial2glob);

void voigt_model(Real *cij, double &kappa, double &mu, bool cij2lame = true);

} // namespace WaveSem3D

#endif