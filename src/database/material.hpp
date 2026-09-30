#ifndef _WAVESEM_MAT_BASE_H
#define _WAVESEM_MAT_BASE_H

#include "numerical.hpp"
#include "MemoryPool.hpp"
#include "mesh/MaterialType.hpp"
#include "share/misc/scaling.hpp"

#include <array>
#include <memory>
#include <map>
#include <string>
#include <vector>

namespace WaveSem3D
{

// MaterialScaling, HeatScaling, read_scaling_from_config() and heat_scales()
// live in share/misc/scaling.hpp, included above: the source machinery in `mesh`
// needs them too, and mesh cannot depend on database.

struct MaterialBase {
    // functions
    MaterialBase(MaterialType mat_type) : type(mat_type) {}
    virtual ~MaterialBase() {}

    // Material type id, and the index into MaterialDatabase::map_. Heat is the
    // one material with no exclusive per-element type, so it carries
    // MaterialType::SIZE here and is stored outside map_; add_material()
    // rejects it on that basis.
    MaterialType type;
    int nelmnts; // number of elements for this material

    virtual void read_gll() = 0;
    virtual void write_gll() const = 0;

    // cpu/gpu transfer functions
    virtual void to_device() = 0;

    virtual void 
    assemble_global_properties(
        int elem_offset,
        const std::string &name,
       Real *__restrict glob_data)  = 0;

    // get info 
    virtual std::map<std::string, double>
    get_info(bool disp) const = 0;

    // rescale material properties using factors from config.yaml [scaling].
    // to_nodim=true: physical -> nondimensional; false: nondimensional -> physical.
    virtual void rescale(bool to_nodim = true) = 0;

    // data manager for memory management
protected:
    MemoryPool pool_;
};


struct MaterialSolid : public MaterialBase {

public:
    bool ANISOTROPY, ATTENUATION;
    bool SPHERICAL{false}; // is spherical coordinates

    // reference SLS model, empty unless ATTENUATION. tau_ref_sls holds the
    // Q-independent coefficients tau'_p fitted at Q = 1, w_sls the relaxation
    // frequencies in rad/s, ascending. See database/attenuation_table.hpp.
    int nsls_att{0};
    std::vector<Real> tau_ref_sls; // shape(nsls_att)
    std::vector<Real> w_sls;       // shape(nsls_att)
    Real f_ref_att{1.};            // frequency [Hz] at which xkappa/xmu are
                                   // defined, omega_0 in eq. (6.37)
    Real fmin_att{0}, fmax_att{0}; // absorption band [Hz] the model is fitted
                                   // over; its centre is omega_c in eq. (6.37)

    // elastic material
    View<Real,2> xrho,xkappa,xmu; // shape(nelmnts,NGLLEM)

    // anisotropic media
    View<Real,3> xcij; // stiffness tensor, shape(nelmnts,21,NGLLEM)
    View<Real,3> rot_matrix; // rotation matrix for anisotropic media, shape(nelmnts,9,NGLLEM)

    // memory variable is defined as :
    // \dot{M^p}_ij = -M^p_ij * tauinv_p + e_ij * dfactor_p 
    View<Real,2> xQkinv,xQminv; // Qkappa^{-1} and Qmu^{-1}, shape(nelmnts,NGLLEM)    
    View<Real,2> scale_kappa,scale_mu; // scale factor for modulus, shape(nelmnts,NGLLEM)
    View<Real,3> Dfactor_k,Dfactor_m; // scale factor for memory variables, shape(nelmnts,nsls_att,NGLLEM)

    // device mirror
    View<Real,2> d_xrho,d_xkappa,d_xmu; // deivce mirror, shape(nelmnts,NGLL3PAD)
    View<Real,3> d_xcij; // device stiffness tensor, shape(nelmnts,21,NGLL3PAD)
    View<Real,3> d_rot_matrix; // device rotation matrix for anisotropic media, shape(nelmnts,9,NGLL3PAD)
    View<Real,2> d_xQkinv,d_xQminv; // device Qkappa^{-1} and Qmu^{-1}, shape(nelmnts,NGLL3PAD)
    View<Real,2> d_scale_kappa,d_scale_mu; // device scale factor for modulus, shape(nelmnts,NGLL3PAD)
    View<Real,3> d_Dfactor_k,d_Dfactor_m; // device scale factor for memory variables, shape(nelmnts,nsls_att,NGLL3PAD)

    MaterialSolid() : MaterialBase(MaterialType::SOLID) {}

    // overloaded virtual functions
    virtual void read_gll() override;
    virtual void write_gll() const override;
    virtual void to_device() override;
    virtual std::map<std::string, double> get_info(bool disp) const override;
    virtual void assemble_global_properties(
        int elem_offset,const std::string &name,
       Real *__restrict glob_data)  override;

    void initialize(int nelmnts_in,bool aniso,bool att,
                    bool spherical,int nsls);

    // scale function
    virtual void rescale(bool to_nodim = true) override;
    void get_quantity_scale(Real &scale_rho, 
                   Real &scale_modulus) const;

    // rotate stiffness tensor between local and global coordinate systems
    void rotate_cijkl(View<Real,3> c21, bool to_global) const;
    void create_voigt_average();

    // compute attenuation model, tauinv, scale_factor and Dfactor, from the
    // reference model held in tau_ref_sls / w_sls
    void compute_att_model();

};

struct MaterialFluid : public MaterialBase {

public:
    bool ATTENUATION;
    bool NONLINEAR{false}; // is nonlinear fluid

    // reference SLS model, see MaterialSolid
    int nsls_att{0};
    std::vector<Real> tau_ref_sls; // shape(nsls_att)
    std::vector<Real> w_sls;       // shape(nsls_att)
    Real f_ref_att{1.};            // frequency [Hz] at which xkappa/xmu are
                                   // defined, omega_0 in eq. (6.37)
    Real fmin_att{0}, fmax_att{0}; // absorption band [Hz] the model is fitted
                                   // over; its centre is omega_c in eq. (6.37)

    // acoustic parametesr
    View<Real,2> xrho,xkappa; // shape(nelmnts,NGLLEM)
    View<Real,2> xQkinv; // attenuation factor shape(nelmnts,NGLLEM)
    View<Real,2> scale_kappa; // scale factor for modulus, shape(nelmnts,NGLLEM)
    View<Real,3> Dfactor_k; // scale factor for memory variables, shape(nelmnts,nsls_att,NGLLEM)

    // nonlinear beta parameter
    View<Real,2> xbeta; // shape(nelmnts,NGLLEM), beta = 1 + B/(2A) for nonlinear fluid, where B/A is the nonlinearity parameter

    // device mirror
    View<Real,2> d_xrho,d_xkappa; // shape(nelmnts,NGLL3PAD)
    View<Real,2> d_xQkinv; // attenuation factor shape(nelmnts,NGLL3PAD)
    View<Real,2> d_scale_kappa; // scale factor for modulus, shape(nelmnts,NGLL3PAD)
    View<Real,3> d_Dfactor_k; // scale factor for memory variables, shape(nelmnts,nsls_att,NGLL3PAD)

    MaterialFluid() : MaterialBase(MaterialType::FLUID) {};

    void initialize(int nelmnts_in,bool att,int nsls);

    // overloaded virtual functions
    virtual void read_gll() override;
    virtual void write_gll() const override;
    virtual void to_device() override;
    virtual std::map<std::string, double> get_info(bool disp) const override;
    virtual void assemble_global_properties(int elem_offset,const std::string &name,
       Real *__restrict glob_data)  override;

    // scale function);
    virtual void rescale(bool to_nodim = true) override; 
    void get_quantity_scale(Real &scale_rho, 
                   Real &scale_modulus) const;

    // compute attenuation model, tauinv, scale_factor and Dfactor, from the
    // reference model held in tau_ref_sls / w_sls
    void compute_att_model();
};

// Gravity-only (vacuum) material.
//
// This MATERIAL is only the exterior/vacuum region: it stores NOTHING (no
// arrays, no HDF5 group), its density is zero and other properties are NaN. It
// is an exclusive per-element type so the element loops can visit the exterior,
// but note that the gravity PHYSICS (the potential and its Poisson operator) is
// solved over ALL element types, not just this batch.
struct MaterialGravity : public MaterialBase {
public:
    MaterialGravity() : MaterialBase(MaterialType::GRAVITY) {}

    void initialize(int nelmnts_in);

    // overloaded virtual functions
    virtual void read_gll() override;
    virtual void write_gll() const override;
    virtual void to_device() override;
    virtual std::map<std::string, double> get_info(bool disp) const override;
    virtual void assemble_global_properties(int elem_offset,const std::string &name,
       Real *__restrict glob_data) override;

    virtual void rescale(bool to_nodim = true) override;
};

// Heat conduction properties.
//
// Unlike the mechanical materials, heat owns no elements: the heat operator is
// applied over whichever mechanical regions the user selects at run time, so
// these arrays always span every local element (nelmnts_all) and the unselected
// ones simply stay zero. It is stored in MaterialDatabase::heat_, not in map_.
struct MaterialHeat : public MaterialBase {
public:
    // note the heat covers the whole domain (nelments_all)
    View<Real,2> Cvxrho; // specific heat capacity * times density, shape(nelmnts_all,NGLLEM)
    View<Real,3> xkappa_T; // thermal conductivity, shape(nelmnts_all,3,NGLLEM), anisotropic thermal conductivity
    View<Real,2> xalpha_T; // linear thermal expansion coefficient alpha (1/K), shape(nelmnts_all,NGLLEM);
                           // the thermoelastic coupling of heat.pdf (5) is gamma = 3*kappa*alpha


    // device mirror
    View<Real,2> d_Cvxrho; // specific heat capacity * times density, shape(nelmnts_all,NGLL3PAD)
    View<Real,3> d_xkappa_T; // thermal conductivity, shape(nelmnts_all,3,NGLL3PAD),
    View<Real,2> d_xalpha_T; // thermal expansion coefficient, shape(nelmnts_all,NGLL3PAD)

    // average temperature for each element
    Real T0 = 0; // reference temperature

    // mesh.SCALE_LENGTH, needed by rescale() to derive the conductivity scale.
    // Held here (and persisted) because it can be derived from the mesh extent
    // rather than read from mesh.yaml, so it is not recoverable from config.
    Real SCALE_LENGTH = 1;

    // Which mechanical regions the heat operator runs over (config.yaml
    // heat.physics), shape(MaterialType::SIZE). Carried on the material and
    // persisted so the solver cannot disagree with the regions the database was
    // actually built for.
    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> phys_mask{};

    // MaterialType::SIZE = "not an exclusive per-element type"
    MaterialHeat() : MaterialBase(MaterialType::SIZE) {}

    void initialize(int nelmnts_in);

    // overloaded virtual functions
    virtual void read_gll() override;
    virtual void write_gll() const override;
    virtual void to_device() override;
    virtual std::map<std::string, double> get_info(bool disp) const override;
    virtual void assemble_global_properties(int elem_offset,const std::string &name,
       Real *__restrict glob_data) override;

    // physical <-> nondimensional, using the derived factors of heat_scales()
    virtual void rescale(bool to_nodim = true) override;
};

    
} // namespace WaveSem3D


#endif