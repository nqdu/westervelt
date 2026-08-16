#ifndef _WAVESEM_MAT_BASE_H
#define _WAVESEM_MAT_BASE_H

#include "numerical.hpp"
#include "MemoryPool.hpp"
#include "mesh/MaterialType.hpp"

#include <memory>
#include <map>
#include <string>
#include <vector>

namespace WaveSem3D
{

// Nondimensionalization factors, read from config.yaml [scaling].
struct MaterialScaling {
    Real density = 1;   // SCALE_RHO
    Real modulus = 1;   // SCALE_MODULUS
    Real force   = 1;   // SCALE_FORCE
    Real cv      = 1;   // specific heat capacity (temperature scaling)
    Real k       = 1;   // thermal conductivity (temperature scaling), W/m/K
    Real alpha_T = 1;   // thermal expansion coefficient (temperature scaling)
};

// Load the [scaling] block from config.yaml. A missing file or missing key
// falls back to unit (no-op) scaling, so callers never need to guard.
MaterialScaling read_scaling_from_config();

struct MaterialBase {
    // functions
    MaterialBase(MaterialType mat_type) : type(mat_type) {}
    virtual ~MaterialBase() {}

    MaterialType type; // material type id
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

// temperature-dependent material properties
struct MaterialHeat : public MaterialBase {
public:
    // note the heat covers the whole domain (nelments_all)
    View<Real,2> Cvxrho; // specific heat capacity * times density, shape(nelmnts_all,NGLLEM)
    View<Real,3> xkappa_T; // thermal conductivity, shape(nelmnts_all,3,NGLLEM), anisotropic thermal conductivity


    // device mirror
    View<Real,2> d_Cvxrho; // specific heat capacity * times density, shape(nelmnts_all,NGLL3PAD)
    View<Real,3> d_xkappa_T; // thermal conductivity, shape(nelmnts_all,3,NGLL3PAD),

    // average temperature for each element
    Real T0; // reference temperature

    MaterialHeat() : MaterialBase(MaterialType::HEAT) {}

    void initialize(int nelmnts_in);

    // overloaded virtual functions
    virtual void read_gll() override;
    virtual void write_gll() const override;
    virtual void to_device() override;
    virtual std::map<std::string, double> get_info(bool disp) const override;
    virtual void assemble_global_properties(int elem_offset,const std::string &name,
       Real *__restrict glob_data) override;

    // heat properties are stored dimensionally; rescale is a no-op for now
    virtual void rescale(bool to_nodim = true) override;
};

    
} // namespace WaveSem3D


#endif