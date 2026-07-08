#include "constants.hpp"
#include "share/mpi/mpi.hpp"

namespace WaveSem3D {

namespace detail {

/**
 * @brief find side id for a given gll index at the center of the surface
 * @param igll3_cent gll id at the center of the surface
 * @return side id (0-5)
 */
int find_surface_iside(int igll3_cent)
{
    using namespace constants;
    int iz = igll3_cent / NGLLSF;
    int iy = (igll3_cent % NGLLSF) / NGLLX;
    int ix = (igll3_cent % NGLLSF) % NGLLX;

    int iside = -1;
    if(iz == 0) { // bottom
        iside = 4;
    }
    else if (iz == NGLLZ-1){ // top
        iside = 5;
    }
    else if(iy == 0) { // front
        iside = 2;
    }
    else if(iy == NGLLY-1){ // back
        iside = 3;
    }
    else if(ix == 0){ // left
        iside = 0;
    }
    else if(ix == NGLLX-1){ // right
        iside = 1;
    }
    return iside;
}

/**
 * @brief  find the gll index for a given face side, for example, for free surface, we need to find the gll index for each face of the free surface to set the free surface boundary condition
 * @param iside the face side, 0-5 for x/y/z min/max
 * @param xid x index range for this face, shape(2)
 * @param yid y index range for this face, shape(2)
 * @param zid z index range for this face, shape(2)
 * @param skeleton if true, xid is from [0,NCTRL-1], else [0,NGLLX-1]
 */
void find_surface_index_ranges(int iside,int* xid,int* yid,int *zid,
                     bool skeleton=false)
{
    using namespace constants;
    auto INDEX2GLL = [](int iz,int iy,int ix) {
        return iz * NGLLY * NGLLX + iy * NGLLX + ix;
    };

    int igll3_cent = 0;
    switch (iside)
    {
    case 0: // x == 0
        igll3_cent = INDEX2GLL(NGLLZ/2,NGLLY/2,0);
        break;
    case 1: // x == NGLLX-1
        igll3_cent = INDEX2GLL(NGLLZ/2,NGLLY/2,NGLLX-1);
        break;
    case 2:
        igll3_cent = INDEX2GLL(NGLLZ/2,0,NGLLX-1);
        break;
    case 3:
        igll3_cent =  INDEX2GLL(NGLLZ/2,NGLLY-1,NGLLX/2);
        break;
    case 4:
        igll3_cent = INDEX2GLL(0,NGLLY/2,NGLLX/2);
        break; 
    case 5:
        igll3_cent = INDEX2GLL(NGLLZ-1,NGLLY/2,NGLLX/2);
        break;

    default:
        std::string info = "iside = " + std::to_string(iside) + " should be in [0,5]!\n";
        mpi::abort(info);
        break;
    }
    int iz = igll3_cent / NGLLSF; 
    int iy = (igll3_cent % NGLLSF) / NGLLX;
    int ix = (igll3_cent % NGLLSF) % NGLLX;

    // max of x/y/z is NGLLX/Y/Z-1, but for skeleton, it is NCTRL-1
    int MAXX = skeleton ? NCTRL - 1 : NGLLX - 1;
    int MAXY = skeleton ? NCTRL - 1 : NGLLY - 1;
    int MAXZ = skeleton ? NCTRL - 1 : NGLLZ - 1;

    // set the init index range for this face
    xid[0] = 0; xid[1] = MAXX;
    yid[0] = 0; yid[1] = MAXY;
    zid[0] = 0; zid[1] = MAXZ;

    // now check which face the point is in 
    if(iz == 0) { // bottom
        zid[1] = 0;
    }
    else if (iz == NGLLZ-1){ // top
        zid[0] = MAXZ;
    }
    else if(iy == 0) { // front
        yid[1] = 0;
    }
    else if(iy == NGLLY-1){ // back
        yid[0] = MAXY;
    }
    else if(ix == 0){ // left
        xid[1] = 0;
    }
    else{ // right
        xid[0] = MAXX;
    }
}

} // namespace detail

} // namespace WaveSem3D