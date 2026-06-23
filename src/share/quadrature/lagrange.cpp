namespace WaveSem3D {
/**
 * @brief compute the Lagrange interpolants based upon the interpolation points   
 * 
 * @param xi current location,
 * @param nctrl no. of control points 
 * @param xctrl control nodes, shape (nctrl) 
 * @param h polynomial value, shape (nctrl)
 * @param hprime derivative, shape (nctrl)
 */
void lagrange_poly(double xi,int nctrl,const double *xctrl,
                double * __restrict h,double* __restrict hprime)
{
    //! note: this routine is hit pretty hard by the mesher, optimizing the loops here will be beneficial
    for(int dgr = 0;dgr<nctrl;dgr++){
        double prod1 = 1., prod2 = 1.;

        // lagrangian interpolants
        double x0 = xctrl[dgr];
        for(int i=0;i< nctrl;i++){
            if(i != dgr){
                double x = xctrl[i];
                prod1 = prod1*(xi-x);
                prod2 = prod2*(x0-x);
            }
        }

        //! takes inverse to avoid additional divisions
        //! (multiplications are cheaper than divisions)
        double prod2_inv = 1. / prod2;
        h[dgr] = prod1 * prod2_inv;

        // first derivatives
        double sum = 0.0;
        for(int i=0;i<nctrl;i++){
            if (i != dgr){
                double prod3 = 1.0;
                for(int j=0;j<nctrl;j++){
                    if (j != dgr && j != i) prod3 = prod3*(xi-xctrl[j]);
                }
                sum = sum + prod3;
            }
        }

        hprime[dgr] = sum * prod2_inv;

    }

}

/**
 * @brief compute the Lagrange interpolants based upon the interpolation points 
 * 
 * @param xi current location,
 * @param nctrl no. of control points 
 * @param xctrl grid points, shape (nctrl) 
 * @param h polynomial value, shape (nctrl)
 */
void lagrange_term(double xi,int nctrl,const double *xctrl,
                double * __restrict h)
{
    //! note: this routine is hit pretty hard by the mesher, optimizing the loops here will be beneficial
    for(int dgr = 0;dgr<nctrl;dgr++){
        double prod1 = 1., prod2 = 1.;

        // lagrangian interpolants
        double x0 = xctrl[dgr];
        for(int i=0;i< nctrl;i++){
            if(i != dgr){
                double x = xctrl[i];
                prod1 = prod1*(xi-x);
                prod2 = prod2*(x0-x);
            }
        }

        //! takes inverse to avoid additional divisions
        //! (multiplications are cheaper than divisions)
        double prod2_inv = 1. / prod2;
        h[dgr] = prod1 * prod2_inv;
    }

}

} // end wavesem2d