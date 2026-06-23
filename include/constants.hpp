#ifndef _WAVESEM_CONSTANTS_H
#define _WAVESEM_CONSTANTS_H
#include "numerical.hpp"

// constants namespace
namespace WaveSem3D {

/**
 * @brief constants defined
 * 
 */
namespace constants {

// wavesem dim
#ifndef WAVESEM_DIM
#define WAVESEM_DIM 3
#endif

#if WAVESEM_DIM == 3
constexpr int NDIM = 3;
#elif WAVESEM_DIM == 2
constexpr int NDIM = 2;
#else 
#error "Only Debug builds are supported"
constexpr int NDIM = 2;
#endif

// Lagrange polynomial
constexpr int NPOL = 4; // Larange Polynomial order  

// mesh
constexpr int NGLL = NPOL + 1; // no. of points in each direction 

#ifndef WSEM_USE_QUADRATIC_ELEMENT
constexpr int NCTRL = 2; // control points for each side of an each element
#else 
constexpr int NCTRL = 3; // control points for each side of an each element
#endif

#if WAVESEM_DIM == 3
constexpr int NGLLX = NGLL, NGLLY = NGLL, NGLLZ = NGLL;
constexpr int NGLLSF = NGLL * NGLL, NGLLEM = NGLLSF * NGLL;
constexpr int NCTRLSF = NCTRL * NCTRL, NCTRLEM = NCTRLSF * NCTRL;

#else 
constexpr int NGLLSF = NGLL, NGLLEM = NGLLSURF * NGLL;
constexpr int NCTRLSF = NCTRL, NCTRLEM = NCTRLSF * NCTRL;
#endif


}// end of constants



} // end of WaveSEM2D


#endif