#include <metis.h>
#include <vector>

#include <fmt/base.h>

#include "tensor.hpp"
#include "constants.hpp"

namespace WaveSem3D
{

static idx_t max_host_value(View<const int, 2> view)
{
    idx_t max_value = 0;
    for(size_t row = 0; row < view.extent(0); ++row) {
        for(size_t col = 0; col < view.extent(1); ++col) {
            max_value = std::max<idx_t>(max_value, view(row, col));
        }
    }
    return max_value;
}


// Function to find the smallest color that can be assigned to an element
static int 
findminColor(int ielem, const idx_t *xadj, const idx_t *adjncy,
            const std::vector<int>& colors) 
{
    int nc = colors.size();
    std::vector<bool> available(nc, false);  // Track available colors

    // mark the colors of adjacent elements as unavailable
    int istart =  xadj[ielem];
    int iend = xadj[ielem + 1];
    for(int ii = istart; ii < iend; ii ++){ 
        int ielem_n = adjncy[ii];
        if (colors[ielem_n] != -1) {
            available[colors[ielem_n]] = true;
        }
    }

    // Find the first available color
    int ic = 0;
    for (; ic < nc; ic ++) {
        if (!available[ic]) break;
    }

    // Reset the available colors for the next node
    for (int ii = istart; ii < iend; ii ++) {
        int ielem_n = adjncy[ii];
        if (colors[ielem_n] != -1) {
            available[colors[ielem_n]] = false;
        }
    }

    return ic;  // Default color if all others are taken (shouldn't happen in typical cases)
}

// Greedy algorithm for mesh coloring based on the adjacency list
static void 
create_coloring(int nelmnts,const idx_t *xadj,const idx_t *adjncy, int *color_out) 
{
    std::vector<int> colors(nelmnts, -1);  // Initialize all elements with no color (-1)

    // Color the first element
    colors[0] = 0;

    // Color the rest of the elements
    for (int iel = 1; iel < nelmnts; ++iel) {
        // Find the smallest available color for the current element
        int color = findminColor(iel, xadj,adjncy,colors);
        colors[iel] = color;
    }

    // Output the coloring result
    memcpy(color_out,colors.data(),nelmnts*sizeof(int));
}


/**
 * @brief create mesh coloring
 * 
 * @param ibool connectivity matrix, shape(nelmnts,NPTS)
 * @param colors arrays to save colors, shape(nelmnts)
 * @param maxcolors maximum colors in this mesh
 */
int create_mesh_coloring(View<const int, 2> ibool, int *colors)
{
    // load control points 

    // get # of elements and # of nodes
    idx_t nelems = static_cast<idx_t>(ibool.extent(0));
    idx_t nctrlcube = static_cast<idx_t>(ibool.extent(1));
    idx_t npointot = max_host_value(ibool) + 1;
    
    // store mesh in the csr data structure
    idx_t *eptr = new idx_t [nelems + 1]();
    idx_t *eind = new idx_t [nelems * nctrlcube]();
    eptr[0] = 0;
    for(idx_t ielem = 0; ielem < nelems; ielem++){
        idx_t istart = eptr[ielem];
        eptr[ielem + 1] = istart + nctrlcube;
        for(idx_t ipt = 0; ipt < nctrlcube; ipt++) {
            eind[istart + ipt] = ibool(ielem,ipt);
        }
    }

    // convert mesh to dual graph
    idx_t *xadj,*adjncy;
    idx_t ncomm = 1; // two neighbor elements must share a point
    idx_t numflags = 0;
    int status = METIS_MeshToDual(&nelems,&npointot,eptr,eind,&ncomm,
                                   &numflags,&xadj,&adjncy);
    if (status != METIS_OK) {
        fmt::print("\n***METIS returned with an error.\n");
        exit(1);
    }
    
    // get coloring using greedy algorithm
    create_coloring(nelems,xadj,adjncy,colors);

    // find maxcolors
    int maxcolors = -1;
    for(int i = 0; i < nelems; i ++) {
        maxcolors = std::max(maxcolors,colors[i]);
    }

    // free space
    delete[] eptr; delete[] eind;
    METIS_Free(xadj); METIS_Free(adjncy);

    return maxcolors + 1;
}


} // namespace WaveSem3D
