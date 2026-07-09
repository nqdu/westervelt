#ifndef _WAVESEM_DATBASES_H
#define _WAVESEM_DATBASES_H


#include "numerical.hpp"
#include "tensor.hpp"
#include "mesh/PhysicsType.hpp"
#include "mesh/Mesh.hpp"
#include "database/material.hpp"
#include "DataManager.hpp"

#include <memory>
#include <map>
#include <string>

namespace WaveSem3D
{

class MaterialDatabase {
public:
    void add_material(std::unique_ptr<MaterialBase> material) {
        int mat_id = static_cast<int>(material->type);
        if(map_.find(mat_id) != map_.end()) {
            throw std::runtime_error("MaterialLibrary::add_material error: material id already exists!");
        }
        
        // make sure the mat_id is less than SIZE
        if(mat_id < 0 || mat_id >= static_cast<int>(PhysicsType::SIZE)) {
            throw std::runtime_error("MaterialLibrary::add_material error: material id is out of range!");
        }

        map_[mat_id] = std::move(material);
    }

    size_t size() const {
        return map_.size();
    }

    // iterator support 
    auto begin() { return map_.begin(); }
    auto end() { return map_.end(); }
    auto begin() const { return map_.begin(); }
    auto end() const { return map_.end(); }


    const MaterialBase*  get (PhysicsType mat_type) const {
        return get_material_by_id_(mat_type);
    }

    MaterialBase*  get (PhysicsType mat_type) {
        int mat_id = static_cast<int>(mat_type);
        if(map_.count(mat_id) == 0) {
            throw std::runtime_error("MaterialLibrary::get_material error: material id does not exist!");
        }
        return map_.at(mat_id).get();
    }

    bool check_material_exists(PhysicsType mat_type) const {
        int mat_id = static_cast<int>(mat_type);
        return (map_.count(mat_id) > 0);
    }

    void write_gll() const {
        for(const auto &item : map_) {
            item.second->write_gll();
        }
    }

    void read_gll() {
        for(auto &item : map_) {
            item.second->read_gll();
        }
    }

    // vtk io
    void write_vtk(
        const Mesh &mesh,
        const std::string &vtkfile,
        const std::vector<std::string> &mat_names,
        bool high_resolution=false) const;

    // database I/O
    void write();
    void read();

    void 
    assemble_global_property(
        const std::string &name,
        const Mesh &mesh,
        Real *glob_data) const;


    void to_device() {
        for(auto &item : map_) {
            item.second->to_device();
        }

        // if(HAS_ATT && h_tau_ref_sls.size() > 0 && h_w_sls.size() > 0) {
        //     using HostConstSLS = Kokkos::View<const Real[NSLS], Kokkos::HostSpace,
        //                                       Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        //     HostConstSLS h_tau_ref(h_tau_ref_sls.data());
        //     HostConstSLS h_w_ref(h_w_sls.data());

        //     tau_ref_sls = Kokkos::create_mirror_view_and_copy(
        //         typename decltype(tau_ref_sls)::memory_space(),
        //         h_tau_ref
        //     );
        //     w_sls = Kokkos::create_mirror_view_and_copy(
        //         typename decltype(w_sls)::memory_space(),
        //         h_w_ref
        //     );
        // }
    }

    // build database from mesh and parameter file
    void build(
        const Mesh &mesh);

    // PML data, shape(nelmnts_abs,NDIM,NGLLEM)
    int ABS_TYPE;
    View<Real,3> pml_alpha;
    View<Real,3> pml_kappa;
    View<Real,3> pml_beta; // shape(nelmnts_abs,NDIM,NGLLEM) beta_i for i = x,y,z, used for both time and spatial convolution in PML

    // curvilinear transformation data
    View<Real,4> Rtrans; // shape(nelmnts_abs,NDIM,NDIM*NDIM,NGLLEM) Rtrans(k,i,j) = (alpha_k - beta_k) / kappa_k R^{-1}_{ik} R{kj} 
    View<Real,4> Rsum; // shape(nelmnts_abs,NDIM,NDIM,NGLLEM) Rsum_{i,j} = \sum_{k} 1/kappa_k R^{-1}_{ik} R{kj}

    // sponge data
    View<Real,2> sponge_taper; // shape(nelmnts_abs,NGLLEM)
    void compute_abs_aux_profiles(const Mesh &mesh);

    // attention reference arrays 
    bool HAS_ATT;
    static constexpr int NSLS = MaterialBase::NSLS;
    std::array<Real,NSLS> tau_ref_sls;
    std::array<Real,NSLS> w_sls;
    void compute_global_att_ref(const Mesh &mesh);
    void create_attenuation_arrays();

    // scale factors
    Real SCALE_RHO, SCALE_MODULUS;

private:
    // core storage, key = PhysicsType id
    std::map<int,std::unique_ptr<MaterialBase>> map_;

    int to_int_(PhysicsType mat_type) const {
        return static_cast<int>(mat_type);
    }

   // retrieve material by type
    const MaterialBase*  
    get_material_by_id_(PhysicsType mat_type) const{
        int mat_id = static_cast<int>(mat_type);
        if(map_.count(mat_id) == 0) {
            throw std::runtime_error("MaterialLibrary::get_material error: material id does not exist!");
        }
        return map_.at(mat_id).get();
    }

    // interpolate functions
    void interp_from_external_file(
        const Mesh &mesh,
        const std::string &filename,
        const bool* interp_me,
        int intp_flag
    );

    DataManager dm_ = DataManager(detail::MemorySpace::Host);

};
    
} // namespace WaveSem3D

#endif // _WAVESEM_DATBASES_H
