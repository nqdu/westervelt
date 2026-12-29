#include "database/database.hpp"
#include "constants.hpp"
#include "tensor.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"

#include "yaml-cpp/yaml.h"

#include <algorithm>
#include <cmath>
#include <fmt/base.h>

namespace WaveSem3D
{

/**
 * @brief Compute auxiliary absorption profiles for the mesh
 * @param mesh The mesh object containing element and PML information
 */
void MaterialDatabase::
compute_abs_aux_profiles(const Mesh &mesh)
{
    int myrank = mpi::rank();
    if(myrank == 0) {
        fmt::print("\nComputing auxiliary absorption profiles...\n");
    }

    using namespace constants;

    // check ABS type
    if(mesh.ENABLE_PML) {
        ABS_TYPE = 2;
    }
    else if(mesh.ENABLE_SPONGE) {
        ABS_TYPE = 1;
    }
    else {
        ABS_TYPE = 0;
    }

    // load file 
    using IO::DATA_DIR;
    const std::string filename = IO::CONFIG_PAR_FILE;
    YAML::Node config = YAML::LoadFile(filename);
    const auto &sponge_node = config["materials"]["sponge"];
    Real main_freq = sponge_node["f0"].as<Real>();
    Real order = sponge_node["order"].as<Real>(); 

    // f0 is given in Hz; the solver's time unit is t_s = L sqrt(rho/M)
    // (see acoustic/initialize.cpp: dt_ = dt / scale_t), so a physical
    // frequency f becomes f * t_s in solver units.
    Real scale_velo = std::sqrt(SCALE_MODULUS / SCALE_RHO);
    Real freq_scale = mesh.SCALE_LENGTH / scale_velo;  // = t_s, f0 [Hz] -> solver units
    main_freq *= freq_scale;

    // compute alpha_max 
    Real alpha_max = M_PI * main_freq; 
    if(mesh.ENABLE_SPONGE) {

        sponge_taper = pool_.addHost<Real>("MaterialDatabase/sponge_taper", mesh.nelmnts_abs,NGLLEM);

        // taper profiles
        for(int ielem = 0; ielem < mesh.nelmnts_abs; ielem ++) {
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                Real dx = alpha_max * std::pow(mesh.abs_damping_x(ielem,igll3), order);
                Real dy = alpha_max * std::pow(mesh.abs_damping_y(ielem,igll3), order);
                Real dz = alpha_max * std::pow(mesh.abs_damping_z(ielem,igll3), order);
                Real t = dx + dy + dz;
                Real factor = 2.0 / (1. + t / alpha_max);
                dx *= factor;
                dy *= factor;
                dz *= factor;
                t = dx + dy + dz;
                sponge_taper(ielem,igll3) = std::exp(-0.1 * t * t);
            }
        }

        return;
    }

    // assemble global properties
    std::vector<Real> vp_mesh(mesh.nelmnts * NGLLEM);
    auto vp = View(vp_mesh.data(),mesh.nelmnts,NGLLEM);
    // this -> assemble_global_property("vp",mesh,vp.data_handle());

    // read PML parameters
    const auto &pml_node = config["materials"]["pml"];
    order = pml_node["order"].as<Real>();
    main_freq = pml_node["f0"].as<Real>() * freq_scale;
    // PML frequency shifts must use the PML configuration, independently of
    // the sponge profile computed above, with the same frequency scaling.
    alpha_max = M_PI * main_freq;
    Real k0 = pml_node["k0"].as<Real>();
    Real k1 = pml_node["k1"].as<Real>();

    // find vpmax *per material* in the PML region. The CPML damping d0 ~ vp must
    // use the local medium speed: a single global vpmax over-damps slow domains
    // (e.g. a water layer sitting next to a fast solid), which can destabilize the
    // PML. Assemble each material's vp separately and take a per-material max.
    const int NMAT = static_cast<int>(mesh.elem_offset.size());
    std::vector<Real> vpmax_mat(NMAT, 0.0), vpmax_mat_glob(NMAT, 0.0);
    for(int id = 0; id < NMAT_MAX; id ++) {
        auto &mat = map_[id];
        if(mat == nullptr) continue;

        // assemble this material's vp into its element range
        mat->assemble_global_properties(mesh.elem_offset[id], "vp", vp.data_handle());
        Real vmax = 0.0;
        for(int e = mesh.elem_offset[id]; e < mesh.elem_offset[id] + mesh.elem_counts[id]; e++) {
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                Real vptmp = vp(e, igll3);
                if(vptmp > vmax) vmax = vptmp;
            }
        }
        vpmax_mat[id] = vmax;
    }
    mpi::allreduce(vpmax_mat.data(), vpmax_mat_glob.data(), NMAT, MPI_MAX);

    // per-element vpmax = the element's own material max vp
    std::vector<Real> vpmax_elem(mesh.nelmnts, 0.0);
    for(int id = 0; id < NMAT; id ++) {
        for(int e = mesh.elem_offset[id]; e < mesh.elem_offset[id] + mesh.elem_counts[id]; e++) {
            vpmax_elem[e] = vpmax_mat_glob[id];
        }
    }

    Real vpmax = 0.0;
    for(int idx = 0; idx < mesh.nelmnts_abs; idx ++) {
        int ielem = mesh.abs_map[idx];
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            Real vptmp = vp(ielem,igll3);
            if(vptmp > vpmax) {
                vpmax = vptmp;
            }
        }
    }
    Real vpmax_glob = 0.0;
    mpi::allreduce(&vpmax,&vpmax_glob,1,MPI_MAX);
    vpmax = vpmax_glob;

    // compute profiles 
    if(mesh.ENABLE_PML) {
        // allocate space
        std::vector<Real> h_pml_alpha_vec(mesh.nelmnts_abs * NDIM * NGLLEM, (Real)0.0);
        std::vector<Real> h_pml_kappa_vec(mesh.nelmnts_abs * NDIM * NGLLEM, (Real)0.0);
        auto pml_alpha = View(h_pml_alpha_vec.data(), mesh.nelmnts_abs, NDIM, NGLLEM);
        auto pml_kappa = View(h_pml_kappa_vec.data(), mesh.nelmnts_abs, NDIM, NGLLEM);
        pml_beta = pool_.addHost<Real>("MaterialDatabase/pml_beta", mesh.nelmnts_abs, NDIM, NGLLEM);
        for(int ielem = 0; ielem < mesh.nelmnts_abs; ielem ++) {
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                pml_alpha(ielem,0,igll3) = (1. - mesh.abs_damping_x(ielem,igll3)) * alpha_max;
                pml_alpha(ielem,1,igll3) = (1. - mesh.abs_damping_y(ielem,igll3)) * alpha_max * 1.;
                pml_alpha(ielem,2,igll3) = (1. - mesh.abs_damping_z(ielem,igll3)) * alpha_max * 1.;

                pml_kappa(ielem,0,igll3) = k0 + k1 * mesh.abs_damping_x(ielem,igll3);
                pml_kappa(ielem,1,igll3) = k0 + k1 * mesh.abs_damping_y(ielem,igll3);
                pml_kappa(ielem,2,igll3) = k0 + k1 * mesh.abs_damping_z(ielem,igll3);
            }
        }

        // compute beta (per-element d0 from the element's own material vp). The
        // profile p = abs_damping is normalized by the thickness L of the side the
        // element sits in, so d = d0 / L * p^n integrates to the same R on every side
        // (mesh.abs_thick holds that L per direction, 0 where there is no layer).
        const double R_PML = 1e-3;
        for(int ielem = 0; ielem < mesh.nelmnts_abs; ielem ++) {
            double d0 = -(order + 1) * vpmax_elem[mesh.abs_map[ielem]] * std::log(R_PML) / (2.0);
            //double d0 = -(order + 1) * vpmax * std::log(R_PML) / (2.0);
            const double Lx = mesh.abs_thick(ielem,0);
            const double Ly = mesh.abs_thick(ielem,1);
            const double Lz = mesh.abs_thick(ielem,2);
            for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
                double dx = Lx > 0 ? d0 / Lx * std::pow(mesh.abs_damping_x(ielem,igll3), order) : 0.;
                double dy = Ly > 0 ? d0 / Ly * std::pow(mesh.abs_damping_y(ielem,igll3), order) : 0.;
                double dz = Lz > 0 ? d0 / Lz * std::pow(mesh.abs_damping_z(ielem,igll3), order) : 0.;
                pml_beta(ielem,0,igll3) = pml_alpha(ielem,0,igll3) + dx / pml_kappa(ielem,0,igll3);
                pml_beta(ielem,1,igll3) = pml_alpha(ielem,1,igll3) + dy / pml_kappa(ielem,1,igll3);
                pml_beta(ielem,2,igll3) = pml_alpha(ielem,2,igll3) + dz / pml_kappa(ielem,2,igll3);
            }
        }

        int dim1 = NDIM, dim2 = NDIM;
#ifdef WSEM_USE_CURVSYS
        dim1 = NDIM * NDIM; dim2 = NDIM * NDIM * NDIM;
#endif
        Rtrans = pool_.addHost<Real>("MaterialDatabase/Rtrans", mesh.nelmnts_abs,dim2,NGLLEM);
        Rsum = pool_.addHost<Real>("MaterialDatabase/Rsum", mesh.nelmnts_abs,dim1,NGLLEM);
        // The curvilinear build stores the scalar profiles in the first NDIM
        // rows until cube2sph expands them. Initialize the unused rows too.
        scalar_pml_profiles_ = true;
        detail::fill(Rtrans, 0);
        detail::fill(Rsum, 0);
        
        for(int ielem_abs = 0; ielem_abs < mesh.nelmnts_abs; ielem_abs ++) {
        for(int igll3 = 0; igll3 < NGLLEM; igll3 ++) {
            double kappa[NDIM] = {
                pml_kappa(ielem_abs,0,igll3),
                pml_kappa(ielem_abs,1,igll3),
                pml_kappa(ielem_abs,2,igll3)
            };
            double alpha[NDIM] = {
                pml_alpha(ielem_abs,0,igll3),
                pml_alpha(ielem_abs,1,igll3),
                pml_alpha(ielem_abs,2,igll3)
            };
            double beta[NDIM] = {
                pml_beta(ielem_abs,0,igll3),
                pml_beta(ielem_abs,1,igll3),
                pml_beta(ielem_abs,2,igll3)
            };

            // compute Rtrans and Rsum
            for(int i = 0; i < NDIM; i ++) {
                Rtrans(ielem_abs,i,igll3) = (alpha[i] - beta[i]) / kappa[i];
                Rsum(ielem_abs,i,igll3) = 1.0 / kappa[i];
            }
        }}
    }
}

void MaterialDatabase::compute_pml_direction_mask()
{
    using namespace constants;
    if(pml_mask.size() == 0 && Rtrans.extent(0) > 0) {
        pml_mask = pool_.addHost<uint8_t>("MaterialDatabase/pml_mask", Rtrans.extent(0));
    }
    // One scalar per direction before the transform, a full matrix per
    // direction afterwards. Test only real GLL points.
    const int ncomp = scalar_pml_profiles_ ? 1 : static_cast<int>(Rtrans.extent(1)) / NDIM;
    for(size_t e = 0; e < Rtrans.extent(0); ++e) {
        uint8_t active = 0;
        for(int l = 0; l < NDIM; ++l) {
            for(int c = 0; c < ncomp; ++c) {
                const Real* row = &Rtrans(e, l*ncomp + c, 0);
                if(std::any_of(row, row + NGLLEM, [](Real x) { return x != Real(0); })) {
                    active |= 1u << l;
                    break;
                }
            }
        }
        pml_mask(e) = active;
    }
}

} // namespace WaveSem3D
