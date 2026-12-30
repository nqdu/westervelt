#include "database/database.hpp"
#include "database/radial_profile.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"

#include "yaml-cpp/yaml.h"

#include <sstream>
#include <fstream>
#include <fmt/base.h>
#include <fmt/format.h>
#include <cmath>
#include <cctype>
#include <type_traits>

namespace WaveSem3D
{

/**
 * @brief check if the model contains attenuation/anisotropy information
 *
 * Works the same for a tomography file and for an inline constant model: the
 * latter is expanded to the same header shape by ModelSource, so only the
 * stream differs.
 *
 * @param src model source (file or inline property string)
 * @param att output, true if contains attenuation info
 * @param aniso output, true if contains anisotropy info
 */
static void
check_model(
    const ModelSource &src,
    bool &att,bool &aniso,
    int &intp_flag
)
{
    const std::string filename = src.label();
    auto fpp = src.open();
    if(!fpp) {
        throw std::runtime_error("MaterialDatabase::check_model error: cannot open file " + filename);
    }
    std::istream &fp = *fpp;

    // read line by line
    double dummy_db;
    int dummy_int;
    for(int i = 0; i < 6; i ++) {
        if(!(fp >> dummy_db)) {
            throw std::runtime_error("MaterialDatabase::check_model error: file " + filename + " has invalid format.");
        }
    }
    for(int i = 0; i < 3; i ++) {
        if(!(fp >> dummy_int)) {
            throw std::runtime_error("MaterialDatabase::check_model error: file " + filename + " has invalid format.");
        }
    }

    // next is tag
    int tag_mat, tag_att;
    if(!(fp >> tag_mat >> tag_att)) {
        throw std::runtime_error("MaterialDatabase::check_model error: file " + filename + " has invalid format.");
    }

    // A heat model (tag 3) reuses the same header shape but its second slot is an
    // anisotropy flag for the conductivity, not attenuation, and it says nothing
    // about the mechanical model. Reject it here so it can never be handed to
    // `fileorstr` and silently flip the global aniso/att flags.
    if(tag_mat == 3) {
        throw std::runtime_error(
            "MaterialDatabase::check_model error: " + filename + " is a heat model "
            "(tag 3), which cannot be a mechanical model. Heat properties belong to "
            "the domain entry's 'heat' key."
        );
    }
    if(tag_mat < 0 || tag_mat > 2) {
        throw std::runtime_error(
            "MaterialDatabase::check_model error: " + filename +
            " has unknown material tag " + std::to_string(tag_mat)
        );
    }

    // check now
    if(tag_mat == 0 || tag_mat == 1) {
        aniso = false;
    }
    else {
        aniso = true;
    }
    intp_flag = tag_mat;

    // att
    att = (tag_att == 1);
}

/**
 * @brief check that a heat source really is a heat model
 *
 * read_tomo_header() discards the material tag, so without this a mechanical
 * model handed to the `heat` key would be read as heat with its attenuation
 * flag reinterpreted as the conductivity anisotropy flag -- wrong properties,
 * no complaint. Mirrors check_model() on the other key.
 *
 * @param src heat model source (file or inline property string)
 */
static void
check_heat_model(const ModelSource &src)
{
    const std::string filename = src.label();
    auto fpp = src.open();
    if(!fpp) {
        throw std::runtime_error(
            "MaterialDatabase::check_heat_model error: cannot open file " + filename);
    }
    std::istream &fp = *fpp;

    double dummy_db;
    int dummy_int;
    for(int i = 0; i < 6; i ++) {
        if(!(fp >> dummy_db)) {
            throw std::runtime_error(
                "MaterialDatabase::check_heat_model error: file " + filename +
                " has invalid format.");
        }
    }
    for(int i = 0; i < 3; i ++) {
        if(!(fp >> dummy_int)) {
            throw std::runtime_error(
                "MaterialDatabase::check_heat_model error: file " + filename +
                " has invalid format.");
        }
    }

    int tag_mat, aniso_k;
    if(!(fp >> tag_mat >> aniso_k)) {
        throw std::runtime_error(
            "MaterialDatabase::check_heat_model error: file " + filename +
            " has invalid format.");
    }
    if(tag_mat != 3) {
        throw std::runtime_error(
            "MaterialDatabase::check_heat_model error: " + filename + " has material "
            "tag " + std::to_string(tag_mat) + ", but a heat model must be tag 3."
        );
    }
    if(aniso_k != 0 && aniso_k != 1) {
        throw std::runtime_error(
            "MaterialDatabase::check_heat_model error: " + filename + " has aniso_k = " +
            std::to_string(aniso_k) + "; expected 0 (rhocv k alpha) or 1 "
            "(rhocv kx ky kz alpha)."
        );
    }

    // Column count of the first data row. read_model_tomo() reads a fixed number
    // of values per row and never checks the stream, so a row with a column too
    // few does not fail: every later row shifts by one and the properties come
    // out quietly wrong. That is exactly what a heat file written before the
    // thermal expansion column existed looks like, so refuse it here, by name.
    std::string rest_of_header, row;
    std::getline(fp, rest_of_header);
    while(std::getline(fp, row)) {
        if(row.find_first_not_of(" \t\r") != std::string::npos) break;
    }
    std::istringstream row_ss(row);
    int ncols = 0;
    for(double v; row_ss >> v; ) ncols ++;

    const int nprops = ModelSource::expected_nprops(3, aniso_k);
    if(ncols != 3 + nprops) {
        const std::string layout = aniso_k ? "x y z rhocv kx ky kz alpha"
                                           : "x y z rhocv k alpha";
        std::string hint;
        if(ncols == 2 + nprops) {
            hint = " It is one column short, which is what a heat model written "
                   "before the thermal expansion coefficient was added looks like: "
                   "append alpha (1/K) as the last column.";
        }
        throw std::runtime_error(
            "MaterialDatabase::check_heat_model error: " + filename + " has " +
            std::to_string(ncols) + " columns per row; aniso_k = " +
            std::to_string(aniso_k) + " expects " + std::to_string(3 + nprops) +
            " (" + layout + ")." + hint
        );
    }
}

/**
 * @brief which materials the heat operator acts on, from config.yaml
 *
 *     heat:
 *       materials: ["fluid", "solid"]   # absent or empty => heat disabled
 *
 * The names are those of IO::MATERIAL_TYPE_NAMES (fluid, solid, porous), nothing
 * else. The selection is a run-time property, not a mesh one: a plain heat run or
 * a TASI coupling takes every material, while using heat as a smoothing operator
 * often takes just one. See mesh/MaterialType.hpp.
 *
 * @param config parsed config.yaml
 * @param enable_heat output, true if any material is selected
 * @return mask over MaterialType, shape(MaterialType::SIZE)
 */
static std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)>
read_heat_materials(const YAML::Node &config, bool &enable_heat)
{
    std::array<uint8_t, static_cast<size_t>(MaterialType::SIZE)> mask{};
    enable_heat = false;

    const auto node = config["heat"];
    if(!node) return mask;

    // the key was heat.physics; left in place it would silently disable heat
    if(node["physics"]) {
        throw std::runtime_error(
            "MaterialDatabase::build error: heat.physics is now heat.materials, "
            "with material names (fluid, solid, porous)"
        );
    }
    if(!node["materials"]) return mask;

    const auto names = node["materials"].as<std::vector<std::string>>();
    for(const auto &name : names) {
        const int itype = IO::material_type(name);
        if(itype < 0 || itype == static_cast<int>(MaterialType::GRAVITY)) {
            throw std::runtime_error(
                "MaterialDatabase::build error: heat.materials has unknown material '" +
                name + "', expected one of fluid/solid/porous"
            );
        }
        mask[itype] = 1;
        enable_heat = true;
    }

    return mask;
}

/**
 * @brief number of SLS mechanisms configured for one material
 *
 * Read from the material's own sub-block of materials.attenuation, e.g.
 *
 *     attenuation:
 *       user_att: true
 *       freq_ref: 1.
 *       solid:
 *         w_sls:   [...]   # user_att, nsls follows the list length
 *         tau_sls: [...]
 *       fluid:
 *         nsls: 3          # otherwise, mechanisms for the automatic fit
 *
 * @param key "solid" or "fluid"
 */
static int
read_att_nsls(const YAML::Node &node_att,const std::string &key,bool user_att)
{
    const int nsls_default = 5;
    const auto node = node_att[key];
    if(!node) {
        if(user_att) {
            throw std::runtime_error(
                "MaterialDatabase::build error: materials.attenuation." + key +
                " is required when user_att is set"
            );
        }
        return nsls_default;
    }

    if(user_att) {
        if(!node["w_sls"]) {
            throw std::runtime_error(
                "MaterialDatabase::build error: materials.attenuation." + key +
                ".w_sls is required when user_att is set"
            );
        }
        return static_cast<int>(node["w_sls"].size());
    }

    return node["nsls"] ? node["nsls"].as<int>() : nsls_default;
}

/**
 * @brief absorption band for one material, from freq_range: [fmin, fmax] in Hz
 *
 * Only meaningful for a user-provided model: the automatic fit derives its band
 * from the mesh instead, in compute_global_att_ref(). Taken from the material's
 * own sub-block if it has one, otherwise from the shared
 * materials.attenuation.freq_range, and left at zero when neither is given.
 *
 * @param key "solid" or "fluid"
 */
static void
read_att_band(const YAML::Node &node_att,const std::string &key,
              Real &fmin,Real &fmax)
{
    // note assigning to a YAML::Node writes through to the document rather than
    // rebinding the handle, so the node has to be picked before it is bound
    const auto node_mat = node_att[key];
    const bool has_override = node_mat && node_mat["freq_range"];
    const YAML::Node node_range = has_override ? node_mat["freq_range"]
                                               : node_att["freq_range"];
    if(!node_range) return;

    const auto range = node_range.as<std::vector<double>>();
    if(range.size() != 2) {
        throw std::runtime_error(
            "MaterialDatabase::build error: freq_range must be [fmin, fmax]"
        );
    }
    if(!(range[0] > 0.) || !(range[1] > range[0])) {
        throw std::runtime_error(
            "MaterialDatabase::build error: freq_range must satisfy 0 < fmin < fmax"
        );
    }

    fmin = static_cast<Real>(range[0]);
    fmax = static_cast<Real>(range[1]);
}

/**
 * @brief which law the fluid's SLS series represents, and its exponent y0
 *
 *     attenuation:
 *       user_att: true                # required for power_law
 *       freq_ref: 1.0e6               # w0 of Westervelt.pdf (7)
 *       fluid:
 *         model: power_law            # constant_q (default) | power_law
 *         y0: 1.1                     # power_law only, (0, 2]
 *         freq_range: [2.0e5, 5.0e6]  # or the shared one; centre = w_c of (20)
 *         w_sls:   [...]              # poles (13), from fit_powerlaw.py
 *         tau_sls: [...]              # a_l^0(y0) of (18), from fit_powerlaw.py
 *         fit_inputs: {freq_ref: 1.0e6, freq_range: [2.0e5, 5.0e6], y0: 1.1}
 *
 * Only what can be decided before the materials exist is checked here (the model
 * fixes whether MaterialFluid allocates alpha0); fit_inputs is compared against
 * the band and freq_ref in check_powerlaw_fit_inputs(), once those are read.
 *
 * @param node_att materials.attenuation (may be null)
 * @param att attenuation is on (every model sets tag_att = 1)
 * @param user_att materials.attenuation.user_att
 * @param y0 (out) the exponent, power_law only
 */
static FluidAttModel
read_fluid_att_model(const YAML::Node &node_att,bool att,bool user_att,Real &y0)
{
    const std::string where = "MaterialDatabase::build error: materials.attenuation.fluid";
    const YAML::Node node = node_att ? node_att["fluid"] : YAML::Node();

    std::string name = "constant_q";
    if(node && node["model"]) {
        name = node["model"].as<std::string>();
        for(auto &c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    if(name == "constant_q") {
        // a power-law key under a constant-Q model is a config mistake, not a no-op
        if(node && (node["y0"] || node["fit_inputs"])) {
            throw std::runtime_error(
                where + ".y0 / .fit_inputs are only read with model: power_law; the fluid "
                "model is constant_q (the default)"
            );
        }
        return FluidAttModel::CONSTANT_Q;
    }
    if(name != "power_law") {
        throw std::runtime_error(
            where + ".model = '" + name + "' is unknown; expected constant_q or power_law"
        );
    }

    if(!att) {
        throw std::runtime_error(
            where + ".model is power_law, but attenuation is off: every model in "
            "materials.domain must set tag_att = 1 (for the power-law fluid its Qk column "
            "is not used, and alpha0 comes from the extra column)"
        );
    }
    if(!user_att) {
        throw std::runtime_error(
            where + ".model: power_law needs user_att: true. The poles and strengths are "
            "computed outside the code, tools/wsem/attenuation/fit_powerlaw.py, and pasted "
            "into fluid.w_sls / fluid.tau_sls; nothing is fitted in xgen_database"
        );
    }
    if(!node["y0"]) {
        throw std::runtime_error(where + ".y0 is required with model: power_law");
    }
    y0 = node["y0"].as<Real>();
    if(!(y0 > 0) || !(y0 <= 2)) {
        throw std::runtime_error(
            where + ".y0 = " + std::to_string(y0) + " is outside (0, 2]"
        );
    }
    if(!node["w_sls"] || !node["tau_sls"]) {
        throw std::runtime_error(
            where + ".w_sls and .tau_sls are both required with model: power_law "
            "(from fit_powerlaw.py)"
        );
    }
    if(!node["fit_inputs"]) {
        throw std::runtime_error(
            where + ".fit_inputs is required with model: power_law. It is printed by "
            "fit_powerlaw.py with the block to paste, and records the freq_ref, freq_range "
            "and y0 the strengths were fitted for"
        );
    }
    return FluidAttModel::POWER_LAW;
}

/**
 * @brief the guard of plan D3: the pasted strengths must belong to this config
 *
 * a_l^0 of Westervelt.pdf (18) depend on w0 (through (w/w0)^(y0-1)), on the band
 * (through w_c, the sample grid and the poles) and on y0, none of which can be
 * read off the numbers themselves. fit_powerlaw.py prints the values it used as
 * fit_inputs; each must match the config's own to 1e-6, relatively.
 *
 * @param node_fluid materials.attenuation.fluid
 * @param freq_ref,fmin,fmax,y0 what the database is about to use
 */
static void
check_powerlaw_fit_inputs(const YAML::Node &node_fluid,
                          Real freq_ref,Real fmin,Real fmax,Real y0)
{
    const std::string where =
        "MaterialDatabase::build error: materials.attenuation.fluid.fit_inputs";
    const YAML::Node fit = node_fluid["fit_inputs"];
    if(!fit["freq_ref"] || !fit["freq_range"] || !fit["y0"]) {
        throw std::runtime_error(where + " must give freq_ref, freq_range and y0");
    }
    const auto range = fit["freq_range"].as<std::vector<double>>();
    if(range.size() != 2) {
        throw std::runtime_error(where + ".freq_range must be [fmin, fmax]");
    }

    const double REL_TOL = 1.0e-6;
    auto check = [&](const std::string &key, double used, double fitted) {
        if(!(std::abs(used - fitted) <= REL_TOL * std::abs(used))) {
            throw std::runtime_error(
                where + "." + key + " = " + fmt::format("{:.10g}", fitted) +
                ", but the config uses " + fmt::format("{:.10g}", used) + ". The "
                "strengths in fluid.tau_sls were fitted for other inputs: re-run "
                "fit_powerlaw.py with this config's freq_ref, freq_range and y0"
            );
        }
    };
    check("freq_ref", freq_ref, fit["freq_ref"].as<double>());
    check("freq_range[0]", fmin, range[0]);
    check("freq_range[1]", fmax, range[1]);
    check("y0", y0, fit["y0"].as<double>());
}

/**
 * @brief build material database from mesh and parameter file
 * @param mesh Mesh class
 * @param filename Parameter file name, like config.yaml
 */
void MaterialDatabase::
build(
    const Mesh &mesh)
{
    using namespace constants;

    // mpi info
    int myrank = mpi::rank();
    if (myrank == 0) {

        fmt::print("\nbuilding material database...\n");
        fmt::print("====================================\n\n");
    }

    // read parameter file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &node = config["materials"]["domain"];

    // read scaling factors
    SCALE_RHO = config["scaling"]["density"].as<Real>();
    SCALE_MODULUS = config["scaling"]["modulus"].as<Real>();

    // which regions, if any, the heat operator runs over
    bool enable_heat = false;
    const auto heat_phys = read_heat_materials(config, enable_heat);

    // first check all material file, let me know if it contains att/aniso
    int nmat_ids = mesh.mat_id_list.size();
    std::map<int,ModelSource> tomo_files;
    std::map<int,ModelSource> heat_files;   //!< only for tags carrying a `heat` key
    std::map<int,int> tomo_intp_flags;
    std::set<int> radial_tags; // tags whose model is a 1-D radial profile
    // attenuation needs Q in every model. One anisotropic solid makes the whole solid
    // anisotropic: the isotropic models are then stored as cij too, and a fluid has no say
    bool att = true, aniso = false;

    // Physics type of every tag, reduced across ranks: a rank owning no element
    // of a tag cannot see its type locally, but the collective interpolation
    // loops below must agree on which tags carry a model and which are gravity
    // (vacuum) regions. -1 marks a tag with no local element anywhere.
    std::vector<int> tag_type(nmat_ids, -1), tag_type_all(nmat_ids, -1);
    for(int i = 0; i < nmat_ids; i ++) {
        const int mat_id = mesh.mat_id_list[i];
        for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
            if(mesh.elem_mat_id[ielem] == mat_id) {
                tag_type[i] = mesh.elem_mat_type[ielem];
                break;
            }
        }
    }
    mpi::allreduce(tag_type.data(), tag_type_all.data(), nmat_ids, MPI_MAX);

    for(int i = 0; i < nmat_ids; i ++) {
        int mat_id = mesh.mat_id_list[i];

        // Each domain entry gives `fileorstr`: either a path to a tomography
        // file, or an inline "tag_mat tag_att p1 p2 ..." property string that
        // sets one constant material over every element carrying this tag.
        // ModelSource tells the two apart and presents both as the same
        // tomography-format stream. The required `type` key says which form
        // the entry is: "tomo", "str", or "auto" to infer it from the entry.
        //
        // A gravity (vacuum) tag is the exception: it has no model at all, so
        // its entry states type "gravity" and carries no `fileorstr`. Its
        // density is zero by construction (MaterialGravity).
        const bool is_gravity =
            (tag_type_all[i] == static_cast<int>(MaterialType::GRAVITY));
        bool has_file = false;
        ModelSource src;
        for(const auto &item : node) {
            int tag = item["tag"].as<int>();
            if(tag == mat_id) {
                if(!item["type"]) {
                    throw std::runtime_error(
                        "MaterialDatabase::build error: materials.domain entry for tag " +
                        std::to_string(mat_id) + " has no 'type' key. It is required: "
                        "use \"tomo\" for a tomography file, \"str\" for a property "
                        "string, \"gravity\" for a vacuum gravity region, or \"auto\" "
                        "to decide from the entry itself.");
                }
                try {
                    const auto kind = ModelSource::parse_kind(item["type"].as<std::string>());

                    // gravity regions carry no model; keep them out of the
                    // attenuation/anisotropy flags and of tomo_files entirely
                    if(kind == ModelSource::Kind::GRAVITY) {
                        if(!is_gravity) {
                            throw std::runtime_error(
                                "type \"gravity\" but the mesh material assigned to tag " +
                                std::to_string(mat_id) + " is not a gravity material "
                                "(check mesh.yaml materials[] and domain[]).");
                        }
                        if(item["fileorstr"]) {
                            throw std::runtime_error(
                                "a gravity (vacuum) region has no material model, so its "
                                "entry must not carry a 'fileorstr' key.");
                        }
                        if(item["heat"]) {
                            throw std::runtime_error(
                                "a gravity (vacuum) region cannot carry a 'heat' model.");
                        }
                        has_file = true;
                        break;
                    }
                    if(is_gravity) {
                        throw std::runtime_error(
                            "the mesh material assigned to tag " + std::to_string(mat_id) +
                            " is gravity, so its domain entry must have type \"gravity\" "
                            "and no 'fileorstr'.");
                    }

                    if(!item["fileorstr"]) {
                        throw std::runtime_error(
                            "materials.domain entry has no 'fileorstr' key (it was renamed "
                            "from 'filename'; it now accepts a path OR a property string).");
                    }
                    src = ModelSource::from_config(item["fileorstr"].as<std::string>(),
                                                   IO::DATA_DIR, kind);

                    // `heat` is the same pair of keys for the heat model, and is
                    // read here for every entry that carries one. Whether it was
                    // needed is decided further down, once the regions selected
                    // by heat.materials are known.
                    if(item["heat"]) {
                        if(!item["heat_type"]) {
                            throw std::runtime_error(
                                "ModelSource error: a 'heat' key needs a 'heat_type' "
                                "key beside it: \"tomo\" for a tomography file, "
                                "\"str\" for a property string, or \"auto\".");
                        }
                        const auto hkind =
                            ModelSource::parse_kind(item["heat_type"].as<std::string>());
                        heat_files[mat_id] = ModelSource::from_config(
                            item["heat"].as<std::string>(), IO::DATA_DIR, hkind,
                            ModelSource::Role::HEAT);
                    }
                    else if(item["heat_type"]) {
                        throw std::runtime_error(
                            "ModelSource error: 'heat_type' is set but 'heat' is not.");
                    }
                }
                catch (const std::exception &e) {
                    // name the offending region: the message alone does not say
                    // which domain entry it came from
                    throw std::runtime_error(
                        std::string(e.what()) + " (materials.domain entry for tag " +
                        std::to_string(mat_id) + ")");
                }
                has_file = true;
                break;
            }
        }
        if(!has_file) {
            throw std::runtime_error("MaterialDatabase::build error: material id " + std::to_string(mat_id) + " not found in config file.");
        }

        // gravity tags have no model: nothing to interpolate, nothing to check
        if(is_gravity) {
            continue;
        }

        tomo_files[mat_id] = src;

        // A 1-D radial model is isotropic, and carries attenuation only when
        // its rows have the two Q columns; its physics type (from the mesh)
        // picks the target material later.
        if(src.radial) {
            int has_q = 0;
            if(myrank == 0) {
                std::ifstream fio(src.path);
                if(!fio.is_open()) {
                    throw std::runtime_error("MaterialDatabase::build error: cannot open " + src.path);
                }
                RadialProfile prof;
                prof.read(fio, src.path);
                has_q = prof.has_q ? 1 : 0;
            }
            mpi::bcast(&has_q, 1, 0);
            att = att && (has_q != 0);
            radial_tags.insert(mat_id);
            continue;
        }

        // check the model
        bool att1, aniso1;
        int intp_flag;
        check_model(src,att1,aniso1,intp_flag);
        att = att && att1;
        aniso = aniso || aniso1;
        tomo_intp_flags[mat_id] = intp_flag;
    }
    HAS_ATT = att;

    // number of SLS mechanisms, needed before the materials are allocated.
    // Solid and fluid are configured independently, in their own sub-blocks of
    // materials.attenuation, and need not use the same number of mechanisms.
    const auto node_att = config["materials"]["attenuation"];
    const bool user_att = att && node_att && node_att["user_att"] &&
                          node_att["user_att"].as<bool>();

    int nsls_solid = 5, nsls_fluid = 5;
    if(att && node_att) {
        nsls_solid = read_att_nsls(node_att, IO::material_name(MaterialType::SOLID), user_att);
        nsls_fluid = read_att_nsls(node_att, IO::material_name(MaterialType::FLUID), user_att);
    }
    if(att && (nsls_solid < 1 || nsls_fluid < 1)) {
        throw std::runtime_error("MaterialDatabase::build error: nsls must be >= 1");
    }

    // the fluid's attenuation law, needed before the fluid is allocated
    Real y0_fluid = 0;
    const FluidAttModel fluid_model = read_fluid_att_model(node_att, att, user_att, y0_fluid);
    if(fluid_model == FluidAttModel::POWER_LAW) {
        // The attenuation path pairs the relaxation frequencies (rad/s) with the
        // nondimensional dt, here as for constant Q, so its time unit has to be the
        // second. eps0 = alpha0 c0 / w0 of the power law is formed in the same units.
        const double scale_t = mesh.SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);
        if(!(std::abs(scale_t - 1.) <= 1.0e-6)) {
            throw std::runtime_error(
                "MaterialDatabase::build error: materials.attenuation.fluid.model: "
                "power_law needs the time unit SCALE_LENGTH * sqrt(scaling.density / "
                "scaling.modulus) to be 1 s, it is " + fmt::format("{:.6g}", scale_t) +
                " s. The SLS frequencies w_sls (rad/s) are used with the nondimensional "
                "time step unscaled; choose the scaling so that the time unit is 1 s"
            );
        }
    }

    // create material objects and add to database
    for(int imat = 0; imat < static_cast<int>(MaterialType::SIZE); imat ++) {
        if(mesh.has_material[imat]) {
            if(myrank == 0) {
                std::string mat_name = IO::material_name(imat);
                fmt::print("MaterialDatabase::build info: material type {} ({}) will be created.\n",imat, mat_name);
            }

            switch (imat)
            {
            case static_cast<int>(MaterialType::FLUID):
                {
                    int nelmnts_ac = mesh.elem_counts[imat];
                    auto mat = std::make_unique<MaterialFluid>();
                    mat->SCALE_LENGTH = mesh.SCALE_LENGTH;
                    mat->initialize(nelmnts_ac,att,nsls_fluid,fluid_model);
                    mat->y0_att = y0_fluid;
                    this -> add_material(std::move(mat));
                }
                break;
            case static_cast<int>(MaterialType::SOLID):
                {
                    int nelmnts_el = mesh.elem_counts[imat];
                    auto mat = std::make_unique<MaterialSolid>();
                    mat->initialize(nelmnts_el,aniso,att,mesh.is_spherical,nsls_solid);
                    this -> add_material(std::move(mat));
                }
                break;

            case static_cast<int>(MaterialType::POROUS):
                throw std::runtime_error("MaterialDatabase::build error: POROUS material not implemented yet.");
                break;

            case static_cast<int>(MaterialType::GRAVITY):
                {
                    int nelmnts_gr = mesh.elem_counts[imat];
                    auto mat = std::make_unique<MaterialGravity>();
                    mat->initialize(nelmnts_gr);
                    this -> add_material(std::move(mat));
                }
                break;

            default:
                throw std::runtime_error("MaterialDatabase::build error: unknown material type " + std::to_string(imat));
                break;
            }
        }
    }

    // now loop every domain
    if(myrank == 0) {
        fmt::print("\nMaterialDatabase::build info: material attenuation = {}, anisotropy = {}\n",
            att, aniso);
        fmt::print("\ninterpolating material parameters from external files...\n");
    }
    mpi::barrier_all();

    // interpolate
    for(int i = 0; i < nmat_ids; i ++) {
        int mat_id = mesh.mat_id_list[i];

        // gravity (vacuum) tags have no model to interpolate
        if(tag_type_all[i] == static_cast<int>(MaterialType::GRAVITY)) {
            continue;
        }
        const ModelSource &filename = tomo_files[mat_id];

        // mask elements
        bool *interp_me = new bool[mesh.nelmnts];
        for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
            interp_me[ielem] = false;
        }
        for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
            if(mesh.elem_mat_id[ielem] == mat_id) {
                interp_me[ielem] = true;
            }
        }

        // interpolate
        if(radial_tags.count(mat_id) != 0) {
            this -> interp_radial_from_file(
                mesh, filename, interp_me, tag_type_all[i]);
        }
        else {
            this -> interp_from_external_file(
                mesh,filename,
                interp_me,
                tomo_intp_flags[mat_id]
            );
        }

        // free memory
        delete[] interp_me;
    }
    mpi::barrier_all();

    // kappa and mu of an anisotropic solid, once every region has its cij
    if(this->check_material_exists(MaterialType::SOLID)) {
        static_cast<MaterialSolid*>(get(MaterialType::SOLID))->create_voigt_average();
    }

    // beta comes in with the model; NONLINEAR is global so that the database
    // write, which is collective, agrees on every rank
    if(this->check_material_exists(MaterialType::FLUID)) {
        auto *mat = static_cast<MaterialFluid*>(get(MaterialType::FLUID));
        mat->update_nonlinear_flag();
        if(myrank == 0 && mat->NONLINEAR) {
            fmt::print("\nMaterialDatabase::build info: the fluid is nonlinear (beta != 0)\n");
        }
    }

    // ------------------------------------------------------------------
    // heat. Runs after the mechanical loop above: heat owns no elements of
    // its own, so it is built over whichever materials heat.materials selects,
    // reading one "<mechanical file>.heat" sibling per selected region.
    // ------------------------------------------------------------------
    if(enable_heat) {
        if(myrank == 0) {
            fmt::print("\nMaterialDatabase::build info: heat enabled over region(s)");
            for(int iph = 0; iph < static_cast<int>(MaterialType::SIZE); iph ++) {
                if(heat_phys[iph]) fmt::print(" {}", IO::material_name(iph));
            }
            fmt::print("\n");
        }

        auto mat_heat = std::make_unique<MaterialHeat>();
        mat_heat->initialize(mesh.nelmnts);
        mat_heat->SCALE_LENGTH = mesh.SCALE_LENGTH;
        mat_heat->phys_mask = heat_phys;
        const auto node_heat = config["materials"]["heat"];
        if(node_heat && node_heat["T0"]) {
            mat_heat->T0 = node_heat["T0"].as<Real>();
        }
        this -> set_heat_material(std::move(mat_heat));

        // The material type of each tag is already reduced across ranks in
        // tag_type_all, computed before the model loop, because the model loop
        // must know which tags are gravity and have no model.
        for(int i = 0; i < nmat_ids; i ++) {
            const int mat_id = mesh.mat_id_list[i];
            const int itype = tag_type_all[i];
            if(itype < 0 || heat_phys[itype] == 0) continue;

            // Every region the heat operator runs over states its own heat
            // model: regions of one physics can differ in rhocv and k, so there
            // is nothing global to fall back on.
            const auto it_heat = heat_files.find(mat_id);
            if(it_heat == heat_files.end()) {
                throw std::runtime_error(
                    "MaterialDatabase::build error: heat.materials selects " +
                    IO::material_name(itype) + ", so the materials.domain entry for "
                    "tag " + std::to_string(mat_id) + " needs a 'heat' key (with its "
                    "'heat_type'): a \"3 aniso_k rhocv k ... alpha\" property string, or a "
                    "heat tomography file."
                );
            }
            const ModelSource &heat_src = it_heat->second;
            check_heat_model(heat_src);

            bool *interp_me = new bool[mesh.nelmnts];
            for(int ielem = 0; ielem < mesh.nelmnts; ielem ++) {
                interp_me[ielem] = (mesh.elem_mat_id[ielem] == mat_id);
            }
            this -> interp_heat_from_external_file(
                mesh, heat_src, interp_me);
            delete[] interp_me;
        }
    }
    mpi::barrier_all();

    // rescale materials
    if (myrank == 0) {
        fmt::print("\nMaterialDatabase::build info: rescaling material parameters with SCALE_RHO = {}, SCALE_MODULUS = {}\n",
            SCALE_RHO, SCALE_MODULUS);
    }
    for(auto &mat : map_){
        if(mat == nullptr) continue;
        mat->rescale(); // physical -> nondimensional, factors from config.yaml
    }
    if(heat_ != nullptr) {
        heat_->rescale();
    }

    // read attenutaion model if exists
    if(att) {
        // omega_0 of eq. (6.37): the frequency the tomography moduli refer to.
        // 1 Hz is the usual convention for seismic velocity models.
        Real freq_ref = 1.;
        if(node_att && node_att["freq_ref"]) {
            freq_ref = node_att["freq_ref"].as<Real>();
        }
        if(freq_ref <= 0) {
            throw std::runtime_error("MaterialDatabase::build error: freq_ref must be > 0");
        }

        if(myrank == 0) {
            fmt::print("\nMaterialDatabase::build info: using {} attenuation model...\n",
                       user_att ? "user-provided" : "automatic");
        }

        this -> for_each_att_material([&](auto &mat) { mat.f_ref_att = freq_ref; });

        if(!user_att) {
            // the automatic model fits over the band the mesh actually
            // resolves, so freq_range does not apply here
            this -> compute_global_att_ref(mesh);
        }

        // solid and fluid each carry their own reference model, read from their
        // own sub-block of materials.attenuation
        this -> for_each_att_material([&](auto &mat) {
            if(!user_att) return;

            const std::string &key = IO::material_name(mat.type);
            const auto node = node_att[key];

            // omega_c of eq. (6.37) is the centre of this band
            read_att_band(node_att, key, mat.fmin_att, mat.fmax_att);

            // the power law has no fallback band: its strengths were fitted for
            // one, and fit_inputs must say which
            if constexpr (std::is_same_v<std::decay_t<decltype(mat)>, MaterialFluid>) {
                if(mat.att_model == FluidAttModel::POWER_LAW) {
                    if(!(mat.fmin_att > 0)) {
                        throw std::runtime_error(
                            "MaterialDatabase::build error: the power-law fluid needs "
                            "freq_range (shared, or under materials.attenuation.fluid)"
                        );
                    }
                    check_powerlaw_fit_inputs(node, freq_ref, mat.fmin_att,
                                              mat.fmax_att, mat.y0_att);
                }
            }

            const auto w_sls_vec = node["w_sls"].as<std::vector<double>>();
            const auto tau_sls_vec = node["tau_sls"].as<std::vector<double>>();
            if((int)w_sls_vec.size() != mat.nsls_att ||
               (int)tau_sls_vec.size() != mat.nsls_att) {
                throw std::runtime_error(
                    "MaterialDatabase::build error: size of materials.attenuation." +
                    key + ".w_sls and .tau_sls do not match"
                );
            }

            for(int i = 0; i < mat.nsls_att; i ++) {
                mat.w_sls[i] = w_sls_vec[i];
                mat.tau_ref_sls[i] = tau_sls_vec[i];
            }

            // with no freq_range given, take the band the mechanisms span
            if(!(mat.fmin_att > 0)) {
                const Real two_pi = 2. * M_PI;
                mat.fmin_att = mat.w_sls[0] / two_pi;
                mat.fmax_att = mat.w_sls[mat.nsls_att - 1] / two_pi;
            }
        });

        // set sls model to materials
        this -> create_attenuation_arrays();
    }

    // create abs profile
    this -> compute_abs_aux_profiles(mesh);

    // scale the materials
}

void MaterialDatabase::
check(const Mesh &mesh) const
{
    int myrank = mpi::rank();

    if(myrank == 0) {
        fmt::print("\nMaterialDatabase::check info: checking material database...\n");
    }

    // first get mesh resolution
    Real dmax,dmin;
    Real elsize_min,elsize_max;
    mesh.check_distance(dmin,dmax);
    mesh.check_elemsize(elsize_min,elsize_max);

    // get min velocity in the mesh, for fluid
    Real vmin,vmax;
    Real vmin_fl, vmax_fl;
    bool HAS_FLUID = this->check_material_exists(MaterialType::FLUID);
    bool HAS_SOLID = this->check_material_exists(MaterialType::SOLID);
    if(HAS_FLUID == false){
        vmin_fl = std::numeric_limits<Real>::max();
        vmax_fl = 0.0;
    }
    else {
        const auto mat_fluid_ = dynamic_cast<const MaterialFluid*>(this->get(MaterialType::FLUID));
        auto info = mat_fluid_->get_info(false);
        vmin_fl = info["min_vp"];
        vmax_fl = info["max_vp"];
    }

    // get min velocity in the mesh, for solid
    Real vmin_so, vmax_so;
    if(HAS_SOLID == false){
        vmin_so = std::numeric_limits<Real>::max();
        vmax_so = 0.0;
    }
    else {
        const auto mat_solid_ = dynamic_cast<const MaterialSolid*>(this->get(MaterialType::SOLID));
        auto info_so = mat_solid_->get_info(false);
        vmin_so = info_so["min_vs"];
        vmax_so = info_so["max_vp"];
    }

    // get overall min/max velocity
    vmin = std::min(vmin_fl, vmin_so);
    vmax = std::max(vmax_fl, vmax_so);

    // The PML runs the ELASTIC law even when attenuation is on, because the C-PML here
    // is derived for an elastic medium: the force routine is handed the coordinate-
    // STRETCHED strain, so driving memory variables off it would not be the viscoelastic
    // C-PML but an underived mixture. That approximation is only accurate where the model
    // has tapered Q up before the layer. Check that it did, at database-build time so the
    // problem surfaces before anyone runs a simulation. Warn rather than abort: accepting
    // the reflection is a legitimate choice, it just should not be a silent one.
    if(mesh.ENABLE_PML) {
        // assemble Qk/Qm over the whole domain, the same way vp is assembled for the
        // CPML damping profile. Materials without attenuation report Q = inf, so they
        // simply never lower the minimum.
        using constants::NGLLEM;
        std::vector<Real> qbuf((size_t)mesh.nelmnts * NGLLEM,
                               std::numeric_limits<Real>::infinity());
        auto qview = View<Real,2>(qbuf.data(), mesh.nelmnts, NGLLEM);

        Real qmin_loc = std::numeric_limits<Real>::infinity();
        for(const auto &name : {"Qk", "Qm"}) {
            for(int id = 0; id < NMAT_MAX; id ++) {
                auto &mat = map_[id];
                if(mat == nullptr) continue;
                mat->assemble_global_properties(mesh.elem_offset[id], name, qbuf.data());
            }

            // smallest Q anywhere in the absorbing layer -- the worst case for the
            // elastic-PML approximation
            for(int e = 0; e < mesh.nelmnts; e ++) {
                if(!mesh.is_abs[e]) continue;
                for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                    const Real qv = qview(e, igll3);
                    if(qv > 0 && qv < qmin_loc) qmin_loc = qv;
                }
            }
        }

        Real qmin = 0;
        mpi::min_all(&qmin_loc, &qmin, 1);

        // |R| ~ 1/(4Q) off the interface, against a well-tuned C-PML floor of ~1e-3
        const Real Q_TOL = (Real)250.;
        if(myrank == 0 && qmin < Q_TOL) {
            fmt::print(
                "\nWARNING: attenuation is not tapered out before the PML.\n"
                "  min(Q) over absorbing elements = {:.4g} (Q^-1 = {:.3e})\n"
                "  The PML uses the elastic law there, so this leaves a spurious\n"
                "  interface reflection of order 1/(4Q) = {:.1e}, comparable to or\n"
                "  larger than the PML's own floor (~1e-3). Taper Q up to 9999 (the\n"
                "  database's own no-attenuation value) over a couple of elements before\n"
                "  the layer to remove it.\n\n",
                qmin, 1.0 / qmin, 0.25 / qmin
            );
        }
    }

    // get scale factors
    const auto SCALE_MODULUS = this->SCALE_MODULUS;
    const auto SCALE_RHO = this->SCALE_RHO;

    if(myrank == 0){
        std::string info = "";
        for(int i = 0; i < static_cast<int>(MaterialType::SIZE); i ++) {
            if(map_[i] != nullptr) {
                info += IO::material_name(i) + " + ";
            }
        }
        if(heat_ != nullptr) {
            info += IO::HEAT_NAME + " + ";
        }
        // remove last " + "
        if(info.size() > 3) {
            info = info.substr(0, info.size() - 3);
        }
        else {
            info = "no physics";
        }

        // print simulation informations (CFL, max frequency)
        fmt::print("{} Simulation\n", info);

        // print dt/nt/t0 in physical unit
        double scale_t = mesh.SCALE_LENGTH * std::sqrt(SCALE_RHO / SCALE_MODULUS);

        // get recommended dt
        double dt_recommend = dmin / vmax * 0.5 * scale_t;

        // compute the minimum period resolved
        using constants::NGLLX;
        double avg_size = elsize_max / (NGLLX - 1);
        double pmax = avg_size / vmin * 5;
        double maxf = 1. / pmax;
        maxf /= scale_t;
        fmt::print("Maximum Frequency Resolved {:g}\n", maxf);
        fmt::print("Recommended Time Step {:g} with CFL = 0.5\n", dt_recommend);
    }

    mpi::barrier_all();
}

} // namespace WaveSem3D
