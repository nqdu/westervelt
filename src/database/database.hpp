#ifndef _WSEM_DATBASES_H
#define _WSEM_DATBASES_H


#include "numerical.hpp"
#include "tensor.hpp"
#include "mesh/MaterialType.hpp"
#include "mesh/Mesh.hpp"
#include "database/material.hpp"
#include "database/model_source.hpp"
#include "MemoryPool.hpp"

#include <cstdint>
#include <memory>
#include <array>
#include <string>
#include <utility>

namespace WaveSem3D
{

class MaterialDatabase {
public:
    // maximum number of materials, the material id is used as the storage index
    static constexpr int NMAT_MAX = static_cast<int>(MaterialType::SIZE);

    void add_material(std::unique_ptr<MaterialBase> material) {
        int mat_id = static_cast<int>(material->type);

        // make sure the mat_id is less than SIZE
        if(mat_id < 0 || mat_id >= NMAT_MAX) {
            throw std::runtime_error("MaterialLibrary::add_material error: material id is out of range!");
        }

        if(map_[mat_id] != nullptr) {
            throw std::runtime_error("MaterialLibrary::add_material error: material id already exists!");
        }

        map_[mat_id] = std::move(material);
    }

    size_t size() const {
        size_t n = 0;
        for(const auto &mat : map_) {
            if(mat != nullptr) n += 1;
        }
        return n;
    }

    // iterator support, note the entries are indexed by material id and
    // may be nullptr if that material does not exist
    auto begin() { return map_.begin(); }
    auto end() { return map_.end(); }
    auto begin() const { return map_.begin(); }
    auto end() const { return map_.end(); }


    const MaterialBase*  get (MaterialType mat_type) const {
        return get_material_by_id_(mat_type);
    }

    MaterialBase*  get (MaterialType mat_type) {
        return const_cast<MaterialBase*>(get_material_by_id_(mat_type));
    }

    bool check_material_exists(MaterialType mat_type) const {
        int mat_id = static_cast<int>(mat_type);
        return (mat_id >= 0 && mat_id < NMAT_MAX && map_[mat_id] != nullptr);
    }

    // ---- heat --------------------------------------------------------------
    // Heat conduction owns no elements (see mesh/MaterialType.hpp), so its
    // material is not one of the exclusive per-element types in map_ and is not
    // reachable through get()/check_material_exists(). It is a single
    // whole-domain object, present only when the user enables heat, and its
    // arrays span every local element regardless of which regions the heat
    // operator is actually applied over.
    void set_heat_material(std::unique_ptr<MaterialHeat> material) {
        heat_ = std::move(material);
    }

    bool has_heat_material() const { return heat_ != nullptr; }

    const MaterialHeat* heat() const {
        if(heat_ == nullptr) {
            throw std::runtime_error("MaterialDatabase::heat error: no heat material exists!");
        }
        return heat_.get();
    }

    MaterialHeat* heat() {
        return const_cast<MaterialHeat*>(std::as_const(*this).heat());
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

    // check database
    void check(const Mesh &mesh) const;

    void 
    assemble_global_property(
        const std::string &name,
        const Mesh &mesh,
        Real *glob_data) const;


    void to_device();

    // build database from mesh and parameter file
    void build(
        const Mesh &mesh);

    // PML data, shape(nelmnts_abs,NDIM,NGLLEM)
    int ABS_TYPE;
    // View<Real,3> pml_alpha;
    // View<Real,3> pml_kappa;
    View<Real,3> pml_beta; // shape(nelmnts_abs,NDIM,NGLLEM) beta_i for i = x,y,z, used for both time and spatial convolution in PML

    // // curvilinear transformation data
    // View<Real,4> Rtrans; // shape(nelmnts_abs,NDIM,NDIM*NDIM,NGLLEM) Rtrans(k,i,j) = (alpha_k - beta_k) / kappa_k R^{-1}_{ik} R{kj} 
    // View<Real,4> Rsum; // shape(nelmnts_abs,NDIM,NDIM,NGLLEM) Rsum_{i,j} = \sum_{k} 1/kappa_k R^{-1}_{ik} R{kj}
    
    View<Real,3> Rtrans; // shape(nelmnts_abs,NDIM/NDIM^3,NGLLEM) Rtrans1(k,i,j) = (alpha_k - beta_k) / kappa_k R^{-1}_{ik} R{kj}
    View<Real,3> Rsum; // shape(nelmnts_abs,NDIM/NDIM^2,NGLLEM) Rsum1_{i,j} = \sum_{k} 1/kappa_k R^{-1}_{ik} R{kj}

    // Bit l records whether any Rtrans coefficient of mechanism l is nonzero.
    // Both masks use the local mesh's absorbing-element order.
    View<uint8_t,1> pml_mask;
    void compute_pml_direction_mask();

    // device mirror
    View<uint8_t,1> d_pml_mask;
    View<Real,3> d_Rtrans; // shape(nelmnts_abs,NDIM/NDIM^3,NGLL3PAD) Rtrans(k,i,j) = (alpha_k - beta_k) / kappa_k R^{-1}_{ik} R{kj}
    View<Real,3> d_Rsum; // shape(nelmnts_abs,NDIM/NDIM^2,NGLL3PAD) Rsum_{i,j} = \sum_{k} 1/kappa_k R^{-1}_{ik} R{kj}

    // sponge data
    View<Real,2> sponge_taper; // shape(nelmnts_abs,NGLLEM)
    void compute_abs_aux_profiles(const Mesh &mesh);

    // attenuation. The reference SLS model itself (nsls_att, tau_ref_sls,
    // w_sls) is owned by MaterialSolid / MaterialFluid; the database only
    // derives it and hands the same model to every attenuating material.
    bool HAS_ATT;
    void compute_global_att_ref(const Mesh &mesh);
    void create_attenuation_arrays();

    // apply fn(mat) to every attenuating material, mat being the concrete
    // MaterialSolid / MaterialFluid. The reference SLS model lives on those
    // types, which share no base holding it, so the dispatch is spelled out
    // once here; fn is normally a generic lambda taking auto&. nsls_att is per
    // material: solid and fluid need not use the same number of mechanisms.
    template <class F>
    void for_each_att_material(F &&fn) {
        for(int mat_id = 0; mat_id < NMAT_MAX; mat_id ++) {
            if(map_[mat_id] == nullptr) continue;

            if(mat_id == static_cast<int>(MaterialType::SOLID)) {
                auto *mat = dynamic_cast<MaterialSolid*>(map_[mat_id].get());
                if(mat -> ATTENUATION) fn(*mat);
            }
            else if(mat_id == static_cast<int>(MaterialType::FLUID)) {
                auto *mat = dynamic_cast<MaterialFluid*>(map_[mat_id].get());
                if(mat -> ATTENUATION) fn(*mat);
            }
        }
    }

    // scale factors
    Real SCALE_RHO, SCALE_MODULUS;

private:
    // core storage, index = MaterialType id
    std::array<std::unique_ptr<MaterialBase>,NMAT_MAX> map_{};

    // whole-domain heat material, outside map_ because heat is not an exclusive
    // per-element type. nullptr unless heat is enabled.
    std::unique_ptr<MaterialHeat> heat_{};

    int to_int_(MaterialType mat_type) const {
        return static_cast<int>(mat_type);
    }

   // retrieve material by type
    const MaterialBase*
    get_material_by_id_(MaterialType mat_type) const{
        int mat_id = static_cast<int>(mat_type);
        if(mat_id < 0 || mat_id >= NMAT_MAX || map_[mat_id] == nullptr) {
            throw std::runtime_error("MaterialLibrary::get_material error: material id does not exist!");
        }
        return map_[mat_id].get();
    }

    // interpolate functions
    void interp_from_external_file(
        const Mesh &mesh,
        const ModelSource &filename,
        const bool* interp_me,
        int intp_flag
    );

    // Interpolate heat properties from one ".heat" tomography file. Collective:
    // the header and model are read on rank 0 and broadcast, so every rank must
    // call this for the same file in the same order, whether or not it owns any
    // element of the region. Densities come from whichever mechanical material
    // owns the element, so this must run after the mechanical interpolation.
    void interp_heat_from_external_file(
        const Mesh &mesh,
        const ModelSource &filename,
        const bool* interp_me
    );

    // Interpolate a 1-D radial profile (rows "r rho vp vs [Qkappa Qmu]") onto the flagged
    // elements, in radius. `physics_type` picks the target material:
    // FLUID kappa = rho vp^2; SOLID mu = rho vs^2, kappa = rho vp^2 - 4/3 mu.
    void interp_radial_from_file(
        const Mesh &mesh,
        const ModelSource &filename,
        const bool* interp_me,
        int physics_type
    );

    // Before cube2sph, the first NDIM rows of Rtrans are scalar profiles.
    // A database loaded for solving has the full directional blocks.
    bool scalar_pml_profiles_ = false;
    MemoryPool pool_;

};
    
} // namespace WaveSem3D

#endif // _WSEM_DATBASES_H
