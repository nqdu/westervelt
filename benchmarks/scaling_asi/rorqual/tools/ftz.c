/*
 * ftz.c -- set flush-to-zero and denormals-are-zero (MXCSR) when a process
 * starts. A DIAGNOSTIC for the profiling runs only, to measure how much of the
 * CPU step time is denormal arithmetic: the solver code does not, and must not,
 * enable FTZ/DAZ (its CG/GMRES solves need gradual underflow).
 *
 *   gcc -O2 -shared -fPIC -o libftz.so ftz.c
 *   mpirun -x LD_PRELOAD=$PWD/libftz.so ... xasi
 */
#include <pmmintrin.h>
#include <xmmintrin.h>

__attribute__((constructor)) static void wsem_diag_ftz_daz(void)
{
    _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
    _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
}
