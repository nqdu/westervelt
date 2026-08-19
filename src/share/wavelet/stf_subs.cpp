
#include <cmath>

namespace WaveSem3D {

namespace detail {

/**
 * @brief pseudo-heaviside function
 * 
 * @param t current time
 * @param f0 main frequency
 * @return double 
 */
double heaviside(double t,double f0)
{
    double hdur = 1.0 / (M_PI * f0);
    double out = 0.5 *(1.0 + std::erf(t / hdur));

    return out;
}

/**
 * @brief Gaussian Funtion
 * 
 * @param t  current time
 * @param f0 main frequency
 */
double gaussian(double t,double f0)
{
    double hdur_decay = 1.0 / f0;
    double a = 1. / (hdur_decay * hdur_decay);
    double out = std::exp(-a * t * t) / (std::sqrt(M_PI) * hdur_decay);
    return out;
}

/**
 * @brief first derivative of Gaussian Funtion
 * 
 * @param t  current time
 * @param f0 main frequency
 */
double gauss_deriv(double t,double f0){

    double a = std::pow(M_PI * f0,2);
    double out = t * exp(-a * t * t);
    return out; 
}


/**
 * @brief second derivative of Gaussian Funtion
 * 
 * @param t  current time
 * @param f0 main frequency
 */
double
ricker(double t,double f0)
{
    double a = std::pow(M_PI * f0,2) * t * t;
    
    double c = (1.0 - 2.0 * a) * std::exp(-a);
    return c;
}

} // end namespace detail

} // end namespace WaveSem3D