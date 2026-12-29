#include "database/database.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/VTKWriter.hpp"
#include <fmt/base.h>

#include <algorithm>

// macros for writing
#define NAME(var) group_name + # var
#define WRITE_EL(var,scale,name) { \
   for(int i = 0; i < nelmnts; i++) { \
       for(int j = 0; j < NGLLEM; j++) { \
           buffer(i,j) = var(i,j) * (Real)(1.); \
       } \
   } \
   fs.put_var(group_name + name, buffer.data_handle(), {nelmnts, NGLLEM}); \
}

// macros for reading
#define READ_EL(var,scale,name) { \
   fs.get_var(group_name + name, buffer.data_handle(), {nelmnts, NGLLEM}); \
   for(int i = 0; i < nelmnts; i++) { \
       for(int j = 0; j < NGLLEM; j++) { \
           var(i,j) = buffer(i,j) / (Real)(1.0); \
       } \
   } \
}

namespace WaveSem3D
{

/**
 * @brief Write GLL type material to a HDF5 file, default path is OUTPUT_DIR + "/model.h5"
 * @param filename The name of the file to write to
 */
void MaterialSolid:: 
write_gll() const
{
    using IO::DATABASE_FILE;
    using namespace constants;

    // check if file exists and open it
    const std::string filename = DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"rw");
    }
    else {
        fs.open(filename,"w");
    }

    // check if the group is existing
    const std::string group_name = IO::material_group(MaterialType::SOLID);
    std::vector<std::string> obj_names;
    fs.inquire_grp(group_name, obj_names);
    if(obj_names.size() > 0) {
        fs.delete_group(group_name);
    }
    fs.create_group(group_name.c_str());
    
    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM);

    // write flags into it
    fs.put_attr("ANISOTROPY", &ANISOTROPY, 1,group_name);
    fs.put_attr("ATTENUATION", &ATTENUATION, 1,group_name);
    fs.put_attr("SPHERICAL", &SPHERICAL, 1,group_name);
    fs.put_var(NAME(nelmnts), &nelmnts, {1});

    // write reference sls model
    fs.put_attr("nsls_att", &nsls_att, 1, group_name);
    if(ATTENUATION) {
        fs.put_attr("f_ref_att", &f_ref_att, 1, group_name);
        fs.put_attr("fmin_att", &fmin_att, 1, group_name);
        fs.put_attr("fmax_att", &fmax_att, 1, group_name);
        fs.put_attr("tau_ref_sls", tau_ref_sls.data(), nsls_att, group_name);
        fs.put_attr("w_sls", w_sls.data(), nsls_att, group_name);
        fs.put_var(NAME(Qkinv), xQkinv.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(Qminv), xQminv.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(scale_kappa), scale_kappa.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(scale_mu), scale_mu.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(Dfactor_k), Dfactor_k.data_handle(), {nelmnts, nsls_att, NGLLEM});
        fs.put_var(NAME(Dfactor_m), Dfactor_m.data_handle(), {nelmnts, nsls_att, NGLLEM});
    }

    // write elastic model
    WRITE_EL(xrho,1.,"rho");
    if(ANISOTROPY) {
        std::vector<Real> cij_vec(nelmnts * 21 * NGLLEM);
        View<Real,3> cij(cij_vec.data(), nelmnts, 21, NGLLEM);
        std::copy(xcij.data_handle(), xcij.data_handle() + xcij.size(), cij.data_handle());
        if(SPHERICAL) {
            this -> rotate_cijkl(cij, false);

            // write rotation matrix
            fs.put_var(NAME(rot_matrix), rot_matrix.data_handle(), {nelmnts, NDIM*NDIM, NGLLEM});

        }
        fs.put_var(NAME(cij), cij.data_handle(), {nelmnts, 21, NGLLEM});
    }
    else {
        WRITE_EL(xmu,SCALE_MODULUS,"mu");
        WRITE_EL(xkappa,SCALE_MODULUS,"kappa");
    }


    // close file
    fs.close();
}

/**
 * @brief Write GLL type material to a HDF5 file, default path is OUTPUT_DIR + "/model.h5"
 */
void MaterialFluid::write_gll() const
{

    using IO::OUTPUT_DIR;
    using namespace constants;

    // check if file exists and open it
    const std::string filename = IO::DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"rw");
    }
    else {
        fs.open(filename,"w");
    }

    // check if the group is existing
    const std::string group_name = IO::material_group(MaterialType::FLUID);
    std::vector<std::string> obj_names;
    fs.inquire_grp(group_name, obj_names);
    if(obj_names.size() > 0) {
        fs.delete_group(group_name);
    }
    fs.create_group(group_name.c_str());

    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM);

    // write flags into it
    fs.put_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    fs.put_var(NAME(nelmnts), &nelmnts, {1});

    // write reference sls model
    fs.put_attr("nsls_att", &nsls_att, 1, group_name);
    if(ATTENUATION) {
        fs.put_attr("f_ref_att", &f_ref_att, 1, group_name);
        fs.put_attr("fmin_att", &fmin_att, 1, group_name);
        fs.put_attr("fmax_att", &fmax_att, 1, group_name);
        fs.put_attr("tau_ref_sls", tau_ref_sls.data(), nsls_att, group_name);
        fs.put_attr("w_sls", w_sls.data(), nsls_att, group_name);

        // arrays
        fs.put_var(NAME(Qkinv), xQkinv.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(scale_kappa), scale_kappa.data_handle(), {nelmnts, NGLLEM});
        fs.put_var(NAME(Dfactor_k), Dfactor_k.data_handle(), {nelmnts, nsls_att, NGLLEM});

        // power law: the model choice, its exponent and alpha0. Written only for
        // the power law, so a constant-Q database is byte-for-byte what it was;
        // read_gll() takes the presence of the alpha0 dataset as the flag.
        if(att_model == FluidAttModel::POWER_LAW) {
            const int model_id = static_cast<int>(att_model);
            fs.put_attr("att_model", &model_id, 1, group_name);
            fs.put_attr("y0_att", &y0_att, 1, group_name);
            fs.put_attr("SCALE_LENGTH", &SCALE_LENGTH, 1, group_name);
            WRITE_EL(xalpha0,1.,"alpha0");
        }
    }

    // write fluid model
    WRITE_EL(xrho,SCALE_DENSITY,"rho");
    WRITE_EL(xkappa,SCALE_MODULUS,"kappa");

    // nonlinear parameter, only when nonzero somewhere (NONLINEAR is global)
    if(NONLINEAR) {
        WRITE_EL(xbeta,1.,"beta");
    }

    // close file
    fs.close();
}

/**
 * @brief The gravity (vacuum) material stores nothing: no HDF5 group is written.
 */
void MaterialGravity::
write_gll() const
{
}

/**
 * @brief The gravity (vacuum) material stores nothing: nothing to read.
 */
void MaterialGravity::read_gll()
{
    // rho = 0 by construction; there is no stored group and no data.
    nelmnts = 0;
}

/**
 * @brief Write GLL-type heat material to the HDF5 database (default IO::DATABASE_FILE).
 *        Heat covers the whole domain, so nelmnts here is nelmnts_all.
 */
void MaterialHeat::write_gll() const
{
    using namespace constants;

    // check if file exists and open it
    const std::string filename = IO::DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"rw");
    }
    else {
        fs.open(filename,"w");
    }

    // (re)create the group
    const std::string group_name = "./heat/";
    std::vector<std::string> obj_names;
    fs.inquire_grp(group_name, obj_names);
    if(obj_names.size() > 0) {
        fs.delete_group(group_name);
    }
    fs.create_group(group_name.c_str());

    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM);

    // scalars
    fs.put_attr("T0", &T0, 1, group_name);
    fs.put_attr("SCALE_LENGTH", &SCALE_LENGTH, 1, group_name);
    fs.put_attr("phys_mask", phys_mask.data(), (int)phys_mask.size(), group_name);
    fs.put_var(NAME(nelmnts), &nelmnts, {1});

    // heat capacity * density, shape(nelmnts,NGLLEM)
    WRITE_EL(Cvxrho, 1., "Cvxrho");

    // anisotropic thermal conductivity, shape(nelmnts,NDIM,NGLLEM)
    fs.put_var(NAME(xkappa_T), xkappa_T.data_handle(), {nelmnts, NDIM, NGLLEM});

    // thermal expansion coefficient, shape(nelmnts,NGLLEM)
    WRITE_EL(xalpha_T, 1., "xalpha_T");

    // close file
    fs.close();
}

/**
 * @brief Read GLL-type heat material from the HDF5 database.
 */
void MaterialHeat::read_gll()
{
    using namespace constants;

    // open file
    const std::string filename = IO::DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"r");
    }
    else {
        throw std::runtime_error("File not found: " + filename);
    }

    const std::string group_name = "./heat/";

    // scalars
    fs.get_attr("T0", &T0, 1, group_name);
    fs.get_attr("SCALE_LENGTH", &SCALE_LENGTH, 1, group_name);
    fs.get_attr("phys_mask", phys_mask.data(), (int)phys_mask.size(), group_name);
    fs.get_var(NAME(nelmnts), &nelmnts, {1});

    // allocate arrays
    this -> initialize(nelmnts);

    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM);

    // heat capacity * density
    READ_EL(Cvxrho, 1., "Cvxrho");

    // anisotropic thermal conductivity, shape(nelmnts,NDIM,NGLLEM)
    fs.get_var(NAME(xkappa_T), xkappa_T.data_handle(), {nelmnts, NDIM, NGLLEM});

    // thermal expansion coefficient
    READ_EL(xalpha_T, 1., "xalpha_T");

    fs.close();

    // get material info
    this -> get_info(true);
}

/**
 * @brief Read GLL type material from a HDF5 file
 * @param filename The name of the file to read from
 */
void MaterialSolid::read_gll()
{
    using IO::OUTPUT_DIR;
    using namespace constants;

    // open file
    const std::string filename = IO::DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"r");
    }
    else {
        throw std::runtime_error("File not found: " + filename);
    }

    // read data here
    const std::string group_name = IO::material_group(MaterialType::SOLID);

    // read flags
    fs.get_attr("ANISOTROPY", &ANISOTROPY, 1, group_name);
    fs.get_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    fs.get_attr("SPHERICAL", &SPHERICAL, 1, group_name);
    fs.get_attr("nsls_att", &nsls_att, 1, group_name);
    fs.get_var(group_name + "nelmnts", &nelmnts, {1});

    // initialize arrays
    this -> initialize(nelmnts,ANISOTROPY,ATTENUATION,SPHERICAL,nsls_att);

    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM);

    // read model
    READ_EL(xrho,SCALE_DENSITY,"rho");
    if(ANISOTROPY) {
        fs.get_var(NAME(cij), xcij.data_handle(), {nelmnts, 21, NGLLEM});
        this -> create_voigt_average();
        if(SPHERICAL) { 
            // read rotation matrix and rotate
            fs.get_var(NAME(rot_matrix), rot_matrix.data_handle(), {nelmnts, NDIM*NDIM, NGLLEM});
            std::vector<Real> cij_vec(nelmnts * 21 * NGLLEM);
            View<Real,3> cij(cij_vec.data(), nelmnts, 21, NGLLEM);
            std::copy(xcij.data_handle(), xcij.data_handle() + xcij.size(), cij.data_handle());
            this -> rotate_cijkl(cij, true);
            std::copy(cij.data_handle(), cij.data_handle() + cij.size(), xcij.data_handle());
        }
    }
    else {
        READ_EL(xmu,SCALE_MODULUS,"mu");
        READ_EL(xkappa,SCALE_MODULUS,"kappa");
    }


    // attenuation
    if(ATTENUATION) {
        fs.get_attr("f_ref_att", &f_ref_att, 1, group_name);
        fs.get_attr("fmin_att", &fmin_att, 1, group_name);
        fs.get_attr("fmax_att", &fmax_att, 1, group_name);
        fs.get_attr("tau_ref_sls", tau_ref_sls.data(), nsls_att, group_name);
        fs.get_attr("w_sls", w_sls.data(), nsls_att, group_name);
        fs.get_var(NAME(Qkinv), xQkinv.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(Qminv), xQminv.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(scale_kappa), scale_kappa.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(scale_mu), scale_mu.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(Dfactor_k), Dfactor_k.data_handle(), {nelmnts, nsls_att, NGLLEM});
        fs.get_var(NAME(Dfactor_m), Dfactor_m.data_handle(), {nelmnts, nsls_att, NGLLEM});
    }

    fs.close();

    // get material info
    this -> get_info(true);
}

/**
 * @brief Read GLL type material from a HDF5 file
 */
void MaterialFluid::read_gll() 
{
    using IO::OUTPUT_DIR;
    using namespace constants;

    // open file
    const std::string filename = IO::DATABASE_FILE;
    HDF5File fs;
    if(IO::sys_inquire(filename)) {
        fs.open(filename,"r");
    }
    else {
        throw std::runtime_error("File not found: " + filename);
    }

    // read data here
    const std::string group_name = IO::material_group(MaterialType::FLUID);

    // read flags
    fs.get_attr("ATTENUATION", &ATTENUATION, 1, group_name);
    fs.get_attr("nsls_att", &nsls_att, 1, group_name);
    fs.get_var(NAME(nelmnts), &nelmnts, {1});

    // optional datasets: alpha0 only for the power law, beta only for a nonlinear
    // fluid, so databases written before either existed still read back. Looked
    // up in the group listing rather than with has_var(), whose failed H5Dopen
    // prints an HDF5 error stack on every linear run; inquire_grp() broadcasts
    // its listing, so every rank takes the same branch.
    std::vector<std::string> obj_names;
    fs.inquire_grp(group_name, obj_names);
    auto has_obj = [&](const std::string &name) {
        return std::find(obj_names.begin(), obj_names.end(), name) != obj_names.end();
    };
    const bool power_law = ATTENUATION && has_obj("alpha0");
    NONLINEAR = has_obj("beta");

    // initialize arrays
    this -> initialize(nelmnts,ATTENUATION,nsls_att,
                       power_law ? FluidAttModel::POWER_LAW : FluidAttModel::CONSTANT_Q);

    std::vector<Real> buffer_vec(nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), nelmnts, NGLLEM); 

    // read model
    READ_EL(xrho,SCALE_DENSITY,"rho");
    READ_EL(xkappa,SCALE_MODULUS,"kappa");
    if(NONLINEAR) {
        READ_EL(xbeta,1.,"beta");
    }

    // attenuation
    if(ATTENUATION) {
        fs.get_attr("f_ref_att", &f_ref_att, 1, group_name);
        fs.get_attr("fmin_att", &fmin_att, 1, group_name);
        fs.get_attr("fmax_att", &fmax_att, 1, group_name);
        fs.get_attr("tau_ref_sls", tau_ref_sls.data(), nsls_att, group_name);
        fs.get_attr("w_sls", w_sls.data(), nsls_att, group_name);
        fs.get_var(NAME(Qkinv), xQkinv.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(scale_kappa), scale_kappa.data_handle(), {nelmnts, NGLLEM});
        fs.get_var(NAME(Dfactor_k), Dfactor_k.data_handle(), {nelmnts, nsls_att, NGLLEM});

        if(power_law) {
            int model_id = -1;
            fs.get_attr("att_model", &model_id, 1, group_name);
            if(model_id != static_cast<int>(FluidAttModel::POWER_LAW)) {
                // the stored factors belong to another calibration (see FluidAttModel),
                // while the kernels differentiate the present one
                throw std::runtime_error(
                    "MaterialFluid::read_gll error: the power-law fluid of " + filename +
                    " has att_model = " + std::to_string(model_id) + ", this version needs " +
                    std::to_string(static_cast<int>(FluidAttModel::POWER_LAW)) +
                    ". The database was written by another version of the code, with another "
                    "calibration of the power-law attenuation: rerun xgen_database (the mesh "
                    "and DATA/config.yaml stay valid)");
            }
            fs.get_attr("y0_att", &y0_att, 1, group_name);
            fs.get_attr("SCALE_LENGTH", &SCALE_LENGTH, 1, group_name);
            READ_EL(xalpha0,1.,"alpha0");
        }
    }

    fs.close();

    // get material info
    this -> get_info(true);

}

/**
 * @brief Write the material database to a HDF5 file
 */
void MaterialDatabase::
write()
{
    int myrank = mpi::rank();
    if(myrank == 0) {
        fmt::print("\nWriting material database...\n");
    }

    // clear previous database file
    using IO::DATABASE_FILE;
    if(IO::sys_inquire(DATABASE_FILE)) {
        if(myrank == 0) {
            std::remove(DATABASE_FILE.c_str());
        }
    }
    mpi::barrier_all();

    // write materials that exists in the database
    int max_size_mat = static_cast<int>(MaterialType::SIZE);
    bool *has_mat = new bool[max_size_mat]();
    for(int i = 0; i < max_size_mat; i ++) {
        has_mat[i] = false;
    }

    // write databases
    for(int mat_id = 0; mat_id < NMAT_MAX; mat_id ++){
        auto &mat = map_[mat_id];
        if(mat == nullptr) continue;

        // rescale to physical units before writing
        mat->rescale(false);
        mat->write_gll();

        // rescale back to non-dimensional units
        mat->rescale(true);

        // check material type
        has_mat[mat_id] = true;
    }

    // heat is not one of the exclusive per-element types, so it is written
    // separately and flagged separately
    const bool has_heat = (heat_ != nullptr);
    if(has_heat) {
        heat_->rescale(false);
        heat_->write_gll();
        heat_->rescale(true);
    }
    mpi::barrier_all();

    // open file
    using namespace constants;
    HDF5File fs;
    fs.open(DATABASE_FILE,"rw");

    // write material existence flags
    fs.put_attr("has_material", has_mat, max_size_mat);
    fs.put_attr("has_heat", &has_heat, 1);
    delete [] has_mat;

    // write scale factors
    fs.put_attr("SCALE_RHO", &SCALE_RHO, 1);
    fs.put_attr("SCALE_MODULUS", &SCALE_MODULUS, 1);

    // the reference SLS model itself is written per material, in write_gll()
    fs.put_attr("HAS_ATT", &HAS_ATT, 1);

    // write PML profiles
    fs.put_attr("ABS_TYPE", &ABS_TYPE, 1);
    int nelmnts_abs = 0;
    if(ABS_TYPE == 2 && pml_beta.size() > 0) {
        nelmnts_abs = pml_beta.extent(0);
    }
    else if(ABS_TYPE == 1 && sponge_taper.size() > 0) {
        nelmnts_abs = sponge_taper.extent(0);
    }
    fs.put_var("nelmnts_abs", &nelmnts_abs, {1});
    if(ABS_TYPE == 2) { // PML
        // fs.put_var("./pml_alpha", pml_alpha.data_handle(), {nelmnts_abs, NDIM, NGLLEM});
        // fs.put_var("./pml_kappa", pml_kappa.data_handle(), {nelmnts_abs, NDIM, NGLLEM});
        fs.put_var("./pml_beta", pml_beta.data_handle(), {nelmnts_abs, NDIM, NGLLEM});
    
        fs.put_var("Rtrans",Rtrans.data_handle(),{nelmnts_abs,(int)Rtrans.extent(1),NGLLEM});
        fs.put_var("Rsum",Rsum.data_handle(),{nelmnts_abs,(int)Rsum.extent(1),NGLLEM});
        // Rebuild on every write, including after cube2sph changes Rtrans.
        compute_pml_direction_mask();
        fs.put_var("pml_mask", pml_mask.data_handle(), {nelmnts_abs});
    }
    else if (ABS_TYPE == 1) { // sponge
        int nelmnts_abs = sponge_taper.extent(0);
        fs.put_var("./sponge_taper", sponge_taper.data_handle(), {nelmnts_abs, NGLLEM});
    }
    else {
        // do nothing
    }

    // close 
    fs.close();
}

/**
 * @brief Read the material database from a HDF5 file
 */
void MaterialDatabase::
read()
{
    using IO::DATABASE_FILE;
    using namespace constants;

    int myrank = mpi::rank();
    if(myrank == 0) {
        fmt::print("\nReading material database...\n");
    }
    mpi::barrier_all();

    // read tags
    HDF5File fs;
    if(IO::sys_inquire(DATABASE_FILE)) {
        fs.open(DATABASE_FILE,"r");
    }
    else {
        throw std::runtime_error("MaterialDatabase::read error: file not found " + DATABASE_FILE);
    }

    // the reference SLS model itself is read per material, in read_gll()
    fs.get_attr("HAS_ATT", &HAS_ATT, 1);

    using namespace constants;

    // read PML profiles
    std::vector<hsize_t> dims;
    fs.get_attr("ABS_TYPE", &ABS_TYPE, 1);
    int nelmnts_abs;
    fs.get_var("nelmnts_abs", &nelmnts_abs, {1});
    if(ABS_TYPE == 2) { // PML  
        // pml_alpha = pool_.addHost<Real>("MaterialDatabase/pml_alpha", nelmnts_abs, NDIM, NGLLEM);
        // pml_kappa = pool_.addHost<Real>("MaterialDatabase/pml_kappa", nelmnts_abs, NDIM, NGLLEM);
        pml_beta = pool_.addHost<Real>("MaterialDatabase/pml_beta", nelmnts_abs, NDIM, NGLLEM);
        // fs.get_var("./pml_alpha", pml_alpha.data_handle(), {nelmnts_abs, NDIM, NGLLEM});
        // fs.get_var("./pml_kappa", pml_kappa.data_handle(), {nelmnts_abs, NDIM, NGLLEM});
        fs.get_var("./pml_beta", pml_beta.data_handle(), {nelmnts_abs, NDIM, NGLLEM});

        int dim1 = NDIM, dim2 = NDIM;
#ifdef WSEM_USE_CURVSYS
        dim1 = NDIM * NDIM; dim2 = NDIM * NDIM * NDIM;
#endif
        // read transform matrix
        Rtrans = pool_.addHost<Real>("MaterialDatabase/Rtrans", nelmnts_abs, dim2, NGLLEM);
        Rsum = pool_.addHost<Real>("MaterialDatabase/Rsum", nelmnts_abs, dim1, NGLLEM);
        fs.get_var("Rtrans", Rtrans.data_handle(), {nelmnts_abs, dim2,NGLLEM});
        fs.get_var("Rsum", Rsum.data_handle(), {nelmnts_abs,dim1,NGLLEM});
        scalar_pml_profiles_ = false;
        if(fs.has_var("pml_mask", dims)) {
            pml_mask = pool_.addHost<uint8_t>("MaterialDatabase/pml_mask", nelmnts_abs);
            fs.get_var("pml_mask", pml_mask.data_handle(), {nelmnts_abs});
        }
        else {
            // Older databases contain only the transform coefficients.
            compute_pml_direction_mask();
        }

    }
    else if (ABS_TYPE == 1) { // sponge
        sponge_taper = pool_.addHost<Real>("MaterialDatabase/sponge_taper", nelmnts_abs, NGLLEM);
        fs.get_var("./sponge_taper", sponge_taper.data_handle(), {nelmnts_abs, NGLLEM});
    }
    else {
        
    }

    // read material existence flags
    const int max_size_mat = static_cast<int>(MaterialType::SIZE);
    bool *has_mat = new bool[max_size_mat]();
    fs.get_attr("has_material", has_mat, max_size_mat);
    bool has_heat = false;
    fs.get_attr("has_heat", &has_heat, 1);

    // read scale factors
    fs.get_attr("SCALE_RHO", &SCALE_RHO, 1);
    fs.get_attr("SCALE_MODULUS", &SCALE_MODULUS, 1);

    fs.close();

    // if material exists, create material object
    for(int i = 0; i < max_size_mat; i ++) {
        if(has_mat[i]) {
            switch (i)
            {
            case static_cast<int>(MaterialType::FLUID):
                {
                    auto mat = std::make_unique<MaterialFluid>();
                    this -> add_material(std::move(mat));
                    break;
                }

            case static_cast<int>(MaterialType::SOLID):
                {
                    auto mat = std::make_unique<MaterialSolid>();
                    this -> add_material(std::move(mat));
                }
                break;
            case static_cast<int>(MaterialType::POROUS):
                {
                    // porous material not implemented yet
                }
                break;
            case static_cast<int>(MaterialType::GRAVITY):
                {
                    auto mat = std::make_unique<MaterialGravity>();
                    this -> add_material(std::move(mat));
                }
                break;
            default:
                break;
            }
        }
    }

    // heat lives outside map_, read_gll() reads nelmnts from the file and allocates
    if(has_heat) {
        this -> set_heat_material(std::make_unique<MaterialHeat>());
    }

    // read gll model
    for(auto &mat : map_){
        if(mat == nullptr) continue;
        mat->read_gll();

        // what we've read is in physical units, rescale to non-dimensional units
        mat->rescale(true);
    }
    if(heat_ != nullptr) {
        heat_->read_gll();
        heat_->rescale(true);
    }
    
    // clean up
    delete [] has_mat;

    // barrier
    mpi::barrier_all();
}

/**
 * @brief Write the material database to a VTK file
 * @param vtkfile The name of the VTK file
 * @param mat_names The names of the materials
 * @param high_resolution Whether to write high resolution data
 */
void MaterialDatabase::
write_vtk(
    const Mesh &mesh,
    const std::string &vtkfile,
    const std::vector<std::string> &mat_names,
    bool high_resolution) const
{
    VTKWriter vtkwriter(mesh.nelmnts, mesh.ndof,
                        mesh.conn.data_handle(),
                        mesh.globcoord.data_handle(),
                        mesh.SCALE_LENGTH);
    vtkwriter.write_header_volume(
        vtkfile,
        high_resolution
    );

    std::vector<Real> buffer(mesh.nelmnts * constants::NGLLEM);
    for(const auto &name : mat_names) {
        this->assemble_global_property(
            name,
            mesh,
            buffer.data()
        );
        vtkwriter.write_data_volume(
            buffer.data(),
            name,
            vtkfile,
            false
        );
    }
}

#undef NAME
#undef WRITE_EL
#undef READ_EL

}  // namespace WaveSem3D
