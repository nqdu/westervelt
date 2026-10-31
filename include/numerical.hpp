#ifndef _WSEM_NUMERICAL_H
#define _WSEM_NUMERICAL_H

namespace WaveSem3D {

#ifdef WSEM_USE_DOUBLE
using Real = double;
#else
using Real = float;
#endif
// restrict keyword
}

#endif 
