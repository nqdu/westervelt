#ifndef _WAVESEM_VTKWRITER_H
#define _WAVESEM_VTKWRITER_H

#include "mesh/Mesh.hpp"
#include "constants.hpp"

namespace WaveSem3D {

class VTKWriter {
private:
    const Mesh &mesh_;

public:
    VTKWriter(const Mesh& mesh)
        : mesh_(mesh) {}

    ~VTKWriter() = default;

    void write_header(
        const std::string &vtkfile,
        bool high_resolution=false) const;

    void write_elemwise_dataset(
        const Real *data,
        const std::string &name,
        const std::string &vtkfile,
        bool high_resolution=false) const;
    
    void write_elemwise_data(
        const Real *data,
        const std::string &name,
        const std::string &vtkfile,
        bool high_resolution=false) const;

};

} // namespace WaveSem3D

#endif