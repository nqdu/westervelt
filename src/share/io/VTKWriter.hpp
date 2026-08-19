#ifndef _WAVESEM_VTKWRITER_H
#define _WAVESEM_VTKWRITER_H

#include "constants.hpp"
#include "tensor.hpp"

#include <string>

namespace WaveSem3D {

class VTKWriter {
private:
    int nelmnts_;                        // no. of elements
    int ndof_;                           // no. of unique points (nptstot)
    const int *conn_ptr_ = nullptr;      // connectivity, shape (nelmnts, NGLLEM)
    const Real *globcoords_ptr_ = nullptr; // node coordinates, shape (ndof, NDIM)
    Real scale_length_ = 1.0;            // coordinate scaling factor

    // running count of surface blocks written into the collection, used as the
    // per-block "Index"; mutable so the const write_data_surface can bump it.
    mutable int surf_nblocks_ = 0;

public:
    VTKWriter(int nelmnts, int ndof,
              const int *conn, const Real *globcoords, Real scale_length)
        : nelmnts_(nelmnts), ndof_(ndof),
          conn_ptr_(conn), globcoords_ptr_(globcoords),
          scale_length_(scale_length) {}

    ~VTKWriter() = default;

    void write_header_volume(
        const std::string &vtkfile,
        bool high_resolution=false) const;

    void write_data_volume(
        const Real *data,
        const std::string &name,
        const std::string &vtkfile,
        bool high_resolution=false) const;

    void write_header_surface(
        const std::string &vtkfile) const;

    void write_data_surface(
        const int nfaces,
        const int *face_ielem,
        const int *gll_nodes,
        const std::string &name,
        const std::string &vtkfile,
        bool high_resolution=false) const;

};

} // namespace WaveSem3D

#endif
