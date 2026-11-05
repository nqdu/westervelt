#include "mesh/SeisOBS.hpp"
#include "share/misc/scaling.hpp"
#include "constants.hpp"
#include "share/io/IO.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "share/quadrature/PolyTools.hpp"
#include "share/wavelet/stf_subs.hpp"
#include "mesh/MaterialType.hpp"

#include <yaml-cpp/yaml.h>
#include <fmt/base.h>
#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cmath>

namespace WaveSem3D {

constexpr double SOURCE_DECAY_MIMIC_TRIANGLE = 1.628;

void SeisOBS:: read()
{
    // load module
    using constants::NDIM;

   // load from yaml file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &src_node = config["source"];
    const auto &recv_node = config["receivers"]; 

    // external source time functions, read by get_stf_window()
    user_stf_ = src_node["use_external_stf"].as<bool>();
    if(user_stf_) {
        stf_file_ = IO::DATA_DIR + src_node["stf_file"].as<std::string>();
    }

    // read seismic sources
    std::string source_file = IO::DATA_DIR + src_node["filename"].as<std::string>();
    if(mpi::rank() == 0) printf("reading seismic sources from %s ...\n", source_file.c_str());
    std::string format_src = src_node["format"].as<std::string>();
    if(format_src != "h5" && format_src != "ascii") {
        throw std::runtime_error("SeisOBS::read error: unknown source format " + format_src);
    }
    format_src_ = format_src;
    std::vector<double> factors;
    if(format_src == "h5") {
        HDF5File fs(source_file,"r");
        fs.get_attr("nevts",&nevts,1);
        factors.resize(nevts);
        
        // read each source
        seisrcs.resize(nevts);
        for(int ie = 0; ie < nevts; ie ++) {
            auto &src = seisrcs[ie];
            std::string group_name = std::to_string(ie) + "/";
            fs.get_attr("f0",&src.f0,1,group_name);
            fs.get_attr("timeshift",&src.timeshift,1,group_name);
            fs.get_attr("factor",&factors[ie],1,group_name);
            fs.get_attr("xs",&src.xs,1,group_name);
            fs.get_attr("ys",&src.ys,1,group_name);
            fs.get_attr("zs",&src.zs,1,group_name);
            fs.get_attr("type",&src.type,1,group_name);
            if(src.type == 1) {
                fs.get_attr("fx",&src.fx,1,group_name);
                fs.get_attr("fy",&src.fy,1,group_name);
                fs.get_attr("fz",&src.fz,1,group_name);
            }
            else if(src.type == 2) {
                fs.get_attr("Mxx",&src.Mxx,1,group_name);
                fs.get_attr("Mxy",&src.Mxy,1,group_name);
                fs.get_attr("Mxz",&src.Mxz,1,group_name);
                fs.get_attr("Myy",&src.Myy,1,group_name);
                fs.get_attr("Myz",&src.Myz,1,group_name);
                fs.get_attr("Mzz",&src.Mzz,1,group_name);
            }
            else if(src.type == 0) {
                fs.get_attr("pressure",&src.pressure,1,group_name);
            }
            else if(src.type == 3) {
                fs.get_attr("heat_rate",&src.heat_rate,1,group_name);
            }
            else {
                throw std::runtime_error("SeisOBS::read error: unknown source type!");
            }

            // stf
            fs.get_attr("wavelet_type",&src.wavelet_type,1,group_name);
        }

        // close file
        fs.close();
    }
    else { // ascii format
        using IO::read_file_param;

        // open file
        std::ifstream infile(source_file);
        if(!infile) {
            throw std::runtime_error("SeisOBS::read error: cannot open source file " + source_file);
        }

        // read number of events
        read_file_param(infile,nevts);
        seisrcs.resize(nevts);
        factors.resize(nevts);

        // loop each events
        for(int ie = 0; ie < nevts; ie ++) {
            auto &src = seisrcs[ie];
            read_file_param(infile,src.xs,src.ys,src.zs);
            read_file_param(infile,src.f0);
            read_file_param(infile,src.timeshift);
            read_file_param(infile,factors[ie]);
            read_file_param(infile,src.type);
            if(src.type == 1) {
                read_file_param(infile,src.fx,src.fy,src.fz);
            }
            else if(src.type == 2) {
                read_file_param(infile,src.Mxx,src.Myy,src.Mzz,src.Myz,src.Mxz,src.Mxy);
            }
            else if(src.type == 0) {
                read_file_param(infile,src.pressure);
            }
            else if(src.type == 3) {
                // scalar heat injection rate Q [W]
                read_file_param(infile,src.heat_rate);
            }
            else {
                throw std::runtime_error("SeisOBS::read error: unknown source type!");
            }

            // stf
            read_file_param(infile,src.wavelet_type);
        }
        infile.close();
    }

    // now apply factor to force
    for(int ie = 0; ie < nevts; ie ++) {
        auto &src = seisrcs[ie];
        double factor = factors[ie];
        if(src.type == 1) {
            double norm = std::sqrt(src.fx * src.fx + src.fy * src.fy + src.fz * src.fz);
            if(norm > 0.) {
                src.fx *= 1. / norm * factor;
                src.fy *= 1. / norm * factor;
                src.fz *= 1. / norm * factor;
            }
        }
        else if(src.type ==2) {
            src.Mxx *= factor;
            src.Mxy *= factor;
            src.Mxz *= factor;
            src.Myy *= factor;
            src.Myz *= factor;
            src.Mzz *= factor;
        }
        else if(src.type == 3) {
            src.heat_rate *= factor;
        }
        else {
            src.pressure *= factor;
        }
    }

    mpi::barrier_all();

    // read receivers
    std::string format_recv = recv_node["format"].as<std::string>();
    std::string recv_file = IO::DATA_DIR + recv_node["filename"].as<std::string>();
    if(mpi::rank() == 0) printf("reading receivers from %s ...\n", recv_file.c_str());
    if(format_recv != "h5" && format_recv != "ascii") {
        throw std::runtime_error("SeisOBS::read error: unknown receiver format " + format_recv);
    }
    format_recv_ = format_recv;
    if(format_recv == "h5") {
        // implement later
        throw std::runtime_error("SeisOBS::read error: h5 receiver format not implemented yet!");
    }
    else { // ascii format
        using IO::read_file_param;

        // open file
        std::ifstream infile(recv_file);
        if(!infile) {
            throw std::runtime_error("SeisOBS::read error: cannot open receiver file " + recv_file);
        }

        // read number of receivers
        read_file_param(infile,nrecvs);
        recv_locs.resize(nrecvs * NDIM);
        network.resize(nrecvs);
        staname.resize(nrecvs);

        // loop each receiver
        for(int ir = 0; ir < nrecvs; ir ++) {
            read_file_param(infile,network[ir],staname[ir],
                            recv_locs[ir *NDIM +0],
                            recv_locs[ir *NDIM +1],
                            recv_locs[ir *NDIM +2]);
            // printf("receiver %d: %s %s %.17g %.17g %.17g\n", ir, network[ir].c_str(), staname[ir].c_str(),
            //        recv_locs[ir *NDIM +0], recv_locs[ir *NDIM +1], recv_locs[ir *NDIM +2]);
        }
        infile.close();
    }
}

/**
 * @brief Write seismic sources and receivers to files
 */
void SeisOBS:: 
write() const
{
    // load module
    using constants::NDIM;

   // load from yaml file
    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    const auto &src_node = config["source"];
    const auto &recv_node = config["receivers"]; 

    // read seismic sources
    std::string source_file = IO::DATA_DIR + src_node["filename"].as<std::string>();

    // write source file
    if(format_src_ == "h5") {
        std::runtime_error("SeisOBS::write error: h5 source format not implemented yet!");
    }
    else { // ascii
        // write number of events
        FILE *fp = fopen(source_file.c_str(),"w");
        if(!fp) {
            throw std::runtime_error("SeisOBS::write error: cannot open source file " + source_file);
        }
        
        fprintf(fp, "%d\n", nevts);
        
        // loop each event
        for(int ie = 0; ie < nevts; ie++) {
            const auto &src = seisrcs[ie];
            
            // write location
            fprintf(fp, "%.17g %.17g %.17g\n", src.xs, src.ys, src.zs);

            // compute factor
            double factor = 1.0;
            if(src.type == 1) {
                double norm = std::sqrt(src.fx * src.fx + src.fy * src.fy + src.fz * src.fz);
                if(norm > 0.) {
                    factor = norm;
                }
            } 
            else if(src.type == 2) {
                factor = std::max({std::abs(src.Mxx), std::abs(src.Myy), std::abs(src.Mzz),
                                       std::abs(src.Mxy), std::abs(src.Mxz), std::abs(src.Myz)});
            }
            else if(src.type == 3) {
                factor = std::abs(src.heat_rate);
            }
            else {
                factor = std::abs(src.pressure);
            }
            
            // write f0, timeshift, factor
            fprintf(fp, "%.17g\n", src.f0);
            fprintf(fp, "%.17g\n", src.timeshift);
            fprintf(fp, "%.17g\n", factor);
            
            // write type
            fprintf(fp, "%d\n", src.type);
            
            // write force/moment tensor
            if(src.type == 1) {
                fprintf(fp, "%.17g %.17g %.17g\n", src.fx / factor, src.fy / factor, src.fz / factor);
            } else if(src.type == 2) {
                fprintf(fp, "%.17g %.17g %.17g %.17g %.17g %.17g\n", 
                src.Mxx / factor, src.Myy / factor, src.Mzz / factor, src.Myz / factor, src.Mxz / factor, src.Mxy / factor);
            } else if(src.type == 3) {
                fprintf(fp, "%.17g\n", src.heat_rate / factor);
            } else {
                fprintf(fp, "%.17g\n", src.pressure / factor);
            }
            
            // write wavelet type
            fprintf(fp, "%d\n", src.wavelet_type);
        }
        
        fclose(fp);
    }

    // write receivers
    std::string recv_file = IO::DATA_DIR + recv_node["filename"].as<std::string>();
    if(format_recv_ == "h5") {
        std::runtime_error("SeisOBS::write error: h5 receiver format not implemented yet!");
    }
    else { // ascii
        // write number of receivers
        FILE *fp = fopen(recv_file.c_str(),"w");
        if(!fp) {
            throw std::runtime_error("SeisOBS::write error: cannot open receiver file " + recv_file);
        }

        fprintf(fp, "%d\n", nrecvs);
        for(int ir = 0; ir < nrecvs; ir++) {
            fprintf(fp, "%s %s %.17g %.17g %.17g\n", network[ir].c_str(), staname[ir].c_str(),
                    recv_locs[ir * NDIM + 0], recv_locs[ir * NDIM + 1], recv_locs[ir * NDIM + 2]);
        }

        fclose(fp);
    }
}

namespace {

// FNV-1a 64-bit: a fixed, fully specified hash (unlike std::hash, which is
// implementation-defined and may change across compilers/library versions).
// Values are folded in sequentially so the result depends on order and content,
// avoiding the cancellation of plain XOR combining.
constexpr uint64_t FNV_OFFSET_BASIS = 14695981039346656037ULL;
constexpr uint64_t FNV_PRIME        = 1099511628211ULL;

inline void hash_bytes(uint64_t &h, const void *data, std::size_t n)
{
    const unsigned char *p = static_cast<const unsigned char*>(data);
    for(std::size_t i = 0; i < n; i++) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= FNV_PRIME;
    }
}

inline void hash_double(uint64_t &h, double v)
{
    if(v == 0.0) v = 0.0; // normalize -0.0 to +0.0 so they hash identically
    hash_bytes(h, &v, sizeof(v));
}

inline void hash_int(uint64_t &h, int v)
{
    hash_bytes(h, &v, sizeof(v));
}

inline void hash_string(uint64_t &h, const std::string &s)
{
    uint64_t len = s.size();
    hash_bytes(h, &len, sizeof(len)); // length-prefix so "a"+"bc" != "ab"+"c"
    hash_bytes(h, s.data(), s.size());
}

} // namespace

/**
 * @brief get a hash value for the seismic observation system, based on the source and receiver parameters
 *
 * Uses FNV-1a so the value is deterministic across runs/compilers and can be
 * safely persisted and compared (see read/write of the "hash" attribute).
 *
 * @return hash value
 */
uint64_t SeisOBS::get_hash() const
{
    using constants::NDIM;
    uint64_t hash = FNV_OFFSET_BASIS;

    int nevts = static_cast<int>(seisrcs.size());
    hash_int(hash, nevts);
    for(int ie = 0; ie < nevts; ie++) {
        const auto &src = seisrcs[ie];
        hash_double(hash, src.xs);
        hash_double(hash, src.ys);
        hash_double(hash, src.zs);
        hash_double(hash, src.f0);
        hash_double(hash, src.timeshift);
        hash_int(hash, src.type);
        if(src.type == 1) {
            hash_double(hash, src.fx);
            hash_double(hash, src.fy);
            hash_double(hash, src.fz);
        } else if(src.type == 2) {
            hash_double(hash, src.Mxx);
            hash_double(hash, src.Mxy);
            hash_double(hash, src.Mxz);
            hash_double(hash, src.Myy);
            hash_double(hash, src.Myz);
            hash_double(hash, src.Mzz);
        } else if(src.type == 3) {
            hash_double(hash, src.heat_rate);
        } else {
            hash_double(hash, src.pressure);
        }
        hash_int(hash, src.wavelet_type);
    }

    hash_int(hash, nrecvs);
    for(int ir = 0; ir < nrecvs; ir++) {
        hash_string(hash, network[ir]);
        hash_string(hash, staname[ir]);
        hash_double(hash, recv_locs[ir * NDIM + 0]);
        hash_double(hash, recv_locs[ir * NDIM + 1]);
        hash_double(hash, recv_locs[ir * NDIM + 2]);
    }

    return hash;
}

/**
 * @brief locate sources and receivers in the mesh, and compute the corresponding element indices and local coordinates 
 * 
 * @param mesh Mesh class
 * @param print_info if true, print the location info for each source and receiver
 */
void SeisOBS::locate(const Mesh &mesh,bool print_info)
{
    // before calling location functions, let us check if the info is already computed
    using namespace constants;
    bool need_compute = true;
    std::string filename = IO::OUTPUT_DIR + "seis_obs_info.h5";
    if(std::filesystem::exists(filename)) {
        // open file and read info
        HDF5File fs;
        fs.open(filename,"r");

        // read hash value
        uint64_t hash_file;
        uint64_t hash_current = this -> get_hash();
        fs.get_attr("hash",&hash_file,1);
        if(hash_file == hash_current) {
            need_compute = false;

            // read source info
            int nevts = static_cast<int>(seisrcs.size());
            fs.get_attr("evts_ranks",evts_ranks.data(),nevts);
            fs.get_attr("evts_map",evts_map.data(),nevts);
            fs.get_attr("evts_terms",evts_terms.data(),nevts * NDIM * NGLLEM);
            
            // read receiver info
            int nrecvs = static_cast<int>(recv_locs.size() / NDIM);
            fs.get_attr("recv_ranks",recv_ranks.data(),nrecvs);
            fs.get_attr("recvs_map",recvs_map.data(),nrecvs);
            fs.get_attr("recv_terms",recv_terms.data(),nrecvs * NGLLEM);

            // close file
            fs.close();
        }
    }

    // locate if required
    if(need_compute) {
        this -> locate_sources_(mesh,print_info);
        this -> locate_receivers_(mesh,print_info);

        // write to file if >= 1000 sources or receivers
        if(nevts >= 1000 || nrecvs >= 1000) {
            HDF5File fs;
            fs.open(filename,"w");

            // write hash value
            uint64_t hash_current = this -> get_hash();
            fs.put_attr("hash",&hash_current,1);

            // write source info
            int nevts = static_cast<int>(seisrcs.size());
            fs.put_attr("evts_ranks",evts_ranks.data(),nevts);
            fs.put_attr("evts_map",evts_map.data(),nevts);
            fs.put_attr("evts_terms",evts_terms.data(),nevts * NDIM * NGLLEM);

            // write receiver info
            int nrecvs = static_cast<int>(recv_locs.size() / NDIM);
            fs.put_attr("recv_ranks",recv_ranks.data(),nrecvs);
            fs.put_attr("recvs_map",recvs_map.data(),nrecvs);
            fs.put_attr("recv_terms",recv_terms.data(),nrecvs * NGLLEM);

            // close file
            fs.close();
        }
    }
}

/**
 * @brief read seismic observation system from config file
 * 
 */

static int INDEX2GLL(int iz,int iy,int ix) {
    using namespace constants;
    int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;

    return igll3;
}

/**
 * @brief compute single force contributions for a source term_n^{ij} = f_n l_i(xi_s) l_j(gama_s) 
 * 
 * @param NDIM dimension
 * @param loc xi/eta/gama source local coordinates in x/y/z
 * @param f fx/y/z force component in x/y/z
 * @param term termx/y/z source term in x/y/z, shape[NDIM][NGLLEM]
 */
static void 
add_single_force(int ndim,const double *loc,
                const double *f,double * __restrict term)
{
    using constants::NGLLEM, constants::NGLLX, constants::NGLLY, constants::NGLLZ;
    using libgll::knots;

    // interpolated at this point
    double polytermx[NGLLX],polytermy[NGLLY],polytermz[NGLLZ];
    lagrange_term(loc[0],NGLLX,knots.data(),polytermx);
    lagrange_term(loc[1],NGLLY,knots.data(),polytermy);
    lagrange_term(loc[2],NGLLZ,knots.data(),polytermz);

    // add source term
    for(int iz = 0; iz < NGLLZ; iz++){
    for(int iy = 0; iy < NGLLY; iy++){
    for(int ix = 0; ix < NGLLX; ix++){
        int idx = INDEX2GLL(iz,iy,ix);
        double temp = polytermz[iz] * polytermy[iy] * polytermx[ix];
        for(int idim = 0; idim < ndim; idim ++){
            term[idim * NGLLEM + idx] = f[idim] * temp;
        }
    }}}
}

/**
 * @brief compute Moment tensor contributions for a source term_n^{ij} = f_n l_i(xi_s) l_j(gama_s) 
 * 
 * @param xi/eta/gama source local coordinates in x/y/z
 * @param Mij Moment tensor component in x/y/z
 * @param termx/y/z source term in x/y/z, shape[NDIM][NGLLEM]
 */
static void 
add_moment_tensor(int ielem,const double* loc,double Mxx,
                double Mxy,double Mxz,double Myy,double Myz,
                double Mzz,const Mesh &mesh,double* __restrict term)
{
    using libgll::wgll, libgll::hprime_wgllT, libgll::knots;
    using namespace constants;

    // interpolated at this point
    double polyx[NGLLX],polyy[NGLLY],polyz[NGLLZ];
    lagrange_term(loc[0],NGLLX,knots.data(),polyx);
    lagrange_term(loc[1],NGLLY,knots.data(),polyy);
    lagrange_term(loc[2],NGLLZ,knots.data(),polyz);

    // mapping mesh derivatives 
    const Real *xix = &mesh.jacomat(ielem,0,0,0);
    const Real *xiy = &mesh.jacomat(ielem,0,1,0);
    const Real *xiz = &mesh.jacomat(ielem,0,2,0);
    const Real *etax = &mesh.jacomat(ielem,1,0,0);
    const Real *etay = &mesh.jacomat(ielem,1,1,0);
    const Real *etaz = &mesh.jacomat(ielem,1,2,0);
    const Real *gamax = &mesh.jacomat(ielem,2,0,0);
    const Real *gamay = &mesh.jacomat(ielem,2,1,0);
    const Real *gamaz = &mesh.jacomat(ielem,2,2,0);
    const Real *jaco = &mesh.jacodet(ielem,0);

    // delta function coefs 
    // (Fichtner, A., 2010. Full seismic waveform modelling and inversion. 
    // Springer Science & Business Media. Formula 4.82)
    std::array<double, NGLLEM> delta;
    for(int iz = 0; iz < NGLLZ; iz++){
    for(int iy = 0; iy < NGLLY; iy++){
    for(int ix = 0; ix < NGLLX; ix++){
        const int idx = INDEX2GLL(iz,iy,ix);
        delta[idx] = polyx[ix] * polyy[iy] * polyz[iz] / 
                    (wgll[ix] * wgll[iy] * wgll[iz] * jaco[idx]);
    }}}

    // compute all terms
    for(int iz = 0; iz < NGLLZ; iz++){
    for(int iy = 0; iy < NGLLY; iy++){
    for(int ix = 0; ix < NGLLX; ix++){
        int igll3 = INDEX2GLL(iz,iy,ix);
        double tempx{},tempy{},tempz{};
        double wgllxy = wgll[ix] * wgll[iy];
        double wgllxz = wgll[ix] * wgll[iz];
        double wgllyz = wgll[iy] * wgll[iz];
        for(int p = 0; p < NGLLX; p++){ // utilize NGLLX=NGLLY=NGLLZ
            int idx = INDEX2GLL(iz,iy,p);
            int idy = INDEX2GLL(iz,p,ix);
            int idz = INDEX2GLL(p,iy,ix);
            double tx = hprime_wgllT[ix*NGLL+p] * delta[idx] * wgllyz;
            double ty = hprime_wgllT[iy*NGLL+p] * delta[idy] * wgllxz;
            double tz = hprime_wgllT[iz*NGLL+p] * delta[idz] * wgllxy;
            tempx += tx * xix[idx] + ty * etax[idy] + tz * gamax[idz]; 
            tempy += tx * xiy[idx] + ty * etay[idy] + tz * gamay[idz]; 
            tempz += tx * xiz[idx] + ty * etaz[idy] + tz * gamaz[idz];
        }

        term[igll3 + NGLLEM * 0] = Mxx * tempx + Mxy * tempy + Mxz * tempz;
        term[igll3 + NGLLEM * 1] = Mxy * tempx + Myy * tempy + Myz * tempz;
        term[igll3 + NGLLEM * 2] = Mxz * tempx + Myz * tempy + Mzz * tempz;
    }}}
}

/**
 * @brief the reference time of the source time functions, t0
 *
 * The earliest start over every source of the run: -1.5/f0 + timeshift, or -1.2/f0 +
 * timeshift for a Ricker wavelet; 0 for an external stf file or a run without sources.
 * seisrcs is the same on every rank, so so is the result, and no communication is
 * needed. Physical units, like dt in get_stf_window().
 */
Real SeisOBS::get_stf_t0() const
{
    if(user_stf_ || seisrcs.empty()) {
        return 0.;
    }

    Real tshift = 1.0e20;
    for(const auto &src : seisrcs) {
        Real tt = -1.5 / src.f0 + src.timeshift;
        if(src.wavelet_type == 3) { // ricker wavelet
            tt = -1.2 / src.f0 + src.timeshift;
        }
        tshift = std::min(tshift,tt);
    }
    return tshift;
}

/**
 * @brief samples of an external stf file (source.stf_file), 0 without one
 *
 * Every dataset has the length of event 0's, inquired here. COLLECTIVE.
 */
int SeisOBS::get_external_stf_nt() const
{
    using constants::NDIM;
    if(!user_stf_ || seisrcs.empty()) return 0;

    HDF5File fs(stf_file_,"r");
    std::vector<hsize_t> dims;
    if(!fs.has_var("0", dims) || dims.size() != 2 || dims[1] != (hsize_t)NDIM) {
        mpi::abort("stf file " + stf_file_ +
                   ": dataset \"0\" missing or not of shape (nt, " + std::to_string(NDIM) + ")");
    }
    fs.close();
    return (int)dims[0];
}

/**
 * @brief samples g0 .. g0+len-1 of the source time functions of the local events of
 *        a material
 *
 * Sample g is at t = t0 + g*dt on the run's global axis, so any window of it can be
 * asked for, in any order, and two overlapping windows agree on their overlap. The
 * solvers keep one window (chunk) of it on the device at a time.
 *
 * Built-in wavelets are evaluated at those times. An external file
 * (source.use_external_stf) holds one dataset per event, of shape (nt_file, NDIM),
 * starting at g = 0, and samples past its end are 0 (that the file covers a job is
 * checked against get_external_stf_nt() at setup). Samples with g < 0 are 0.
 *
 * Reading an external file is COLLECTIVE: every rank calls get_var() for every event,
 * in the same order, with the event's owner as the reading rank (the others ask for 0
 * rows). The built-in wavelets
 * need no communication.
 *
 * @param mesh, media_type, heat_sources  the local events, in the order of
 *             locate_sources_in_material(): those of this rank in elements of media_type,
 *             heat sources (type 3) or the others
 * @param dt   time step, physical
 * @param t0   reference time, get_stf_t0()
 * @param g0   global index of the first sample
 * @param len  number of samples
 * @param stf  output, shape(nevts_loc,NDIM,len)
 */
void SeisOBS::get_stf_window(const Mesh &mesh, int media_type, Real dt, Real t0, int g0, int len,
                             View<Real,3> stf, bool heat_sources) const
{
    using constants::NDIM;
    const int myrank = mpi::rank();
    const int offset = mesh.elem_offset[media_type];
    const int nelem_media = mesh.elem_counts[media_type];
    const int nt_file = user_stf_ ? get_external_stf_nt() : 0;
    std::vector<Real> buffer((size_t)NDIM * nt_file);
    HDF5File fs;
    if(user_stf_) fs.open(stf_file_,"r");

    int ieloc = 0;
    for(int ie = 0; ie < nevts; ie ++) {
        if((seisrcs[ie].type == 3) != heat_sources) continue;

        // get_var is collective: every rank reads every event, for its owner
        if(user_stf_) {
            const int owner = evts_ranks[ie];
            fs.get_var(std::to_string(ie), buffer.data(),
                       {owner == myrank ? nt_file : 0, NDIM}, owner);
        }

        // a local event of this material
        if(evts_ranks[ie] != myrank) continue;
        if(evts_map[ie] < offset || evts_map[ie] >= offset + nelem_media) continue;

        if(user_stf_) {
            for(int idim = 0; idim < NDIM; ++idim) {
                for(int j = 0; j < len; ++j) {
                    const int g = g0 + j;
                    stf(ieloc,idim,j) = (g >= 0 && g < nt_file) ? buffer[(size_t)g * NDIM + idim] : 0;
                }
            }
            ieloc ++;
            continue;
        }

        const auto &src = seisrcs[ie];
        double hdur = 1. / src.f0;
        if(hdur < 5 * dt) { // very small source duration, use 5 time steps
            hdur = 5  * dt;
        }
        const double f0 = 1. / hdur;
        const double f0_gauss = f0 * SOURCE_DECAY_MIMIC_TRIANGLE;
        const int type = src.wavelet_type;
        if(type < 0 || type > 3) {
            mpi::abort_rank(mpi::rank(), "stf type should be one of [-1,0,1,2,3]!");
        }

        for(int j = 0; j < len; j ++) {
            const int g = g0 + j;
            Real stf_val = 0.;
            if(g >= 0) {
                const Real t = t0 + g * dt;
                if(type == 0) {
                    stf_val = detail::heaviside(t,f0_gauss);
                }
                else if(type == 1) {
                    stf_val = detail::gaussian(t,f0_gauss);
                }
                else if(type == 2) {
                    stf_val = detail::gauss_deriv(t,f0);
                }
                else {
                    stf_val = detail::ricker(t,f0);
                }
            }
            for(int idim = 0; idim < NDIM; ++idim) {
                stf(ieloc,idim,j) = stf_val;
            }
        }
        ieloc ++;
    }
    if(user_stf_) fs.close();
}

/**
 * @brief locate all sources in the SEM mesh and compute the smoothing terms
 *
 * Fills the member arrays evts_ranks (owning rank), evts_map (global element
 * index on the owning rank) and evts_terms (shape nevts,NDIM,NGLLEM). The term
 * of each source is computed according to the material type of the element it
 * falls in (force/moment for solid, pressure for fluid).
 *
 * @param mesh Mesh class
 * @param print_info whether to print source info into output files
 */
void SeisOBS::
locate_sources_(const Mesh &mesh,bool print_info)
{
    using namespace constants;
    int myrank = mpi::rank();

    if(myrank == 0) {
        fmt::print("\nlocating sources ...\n");
    }

    // allocate member arrays
    evts_ranks.resize(nevts);
    evts_map.resize(nevts);
    evts_terms.resize((size_t)nevts * NDIM * NGLLEM);
    std::fill(evts_ranks.begin(), evts_ranks.end(), -1);
    std::fill(evts_map.begin(), evts_map.end(), -1);
    std::fill(evts_terms.begin(), evts_terms.end(), 0.0);

    YAML::Node config = YAML::LoadFile(IO::CONFIG_PAR_FILE);
    double SCALE_FORCE = config["scaling"]["force"].as<double>();

    // keep local coordinates/distance for printing
    std::vector<double> coords(NDIM * nevts, 0.0);
    for(int ie = 0; ie < nevts; ie ++) {
        coords[0*nevts + ie] = seisrcs[ie].xs;
        coords[1*nevts + ie] = seisrcs[ie].ys;
        coords[2*nevts + ie] = seisrcs[ie].zs;
    }
    auto evtsinfo_vec = mesh.locate_points(
        &coords[0],
        &coords[nevts],
        &coords[2*nevts],
        nevts
    );
    View<double, 2> evtinfo(evtsinfo_vec.data(), nevts, 6);

    for(int ie = 0; ie < nevts; ie ++) {
        int ielem_src = (int)evtinfo(ie,0);
        int rank_src = (int)evtinfo(ie,1);
        evts_ranks[ie] = rank_src;
        evts_map[ie] = ielem_src;

        // make sure source is in model region
        if(ielem_src == -1){ // source is not in this region
            mpi::abort("The source is not in the model region!");
        }
        if(myrank == rank_src && mesh.is_abs[ielem_src]){
            mpi::abort("The source is in absorbing region!");
        }

        // only the owning rank computes the term
        if(myrank != rank_src) continue;

        // material type of the element containing this source
        int phy_type = mesh.elem_mat_type[ielem_src];
        int type = seisrcs[ie].type;

        // A heat source (type 3) is a scalar injection into the temperature
        // equation, which is solved over whichever mechanical regions the user
        // selects, so it is legal in any element type and skips the mechanical
        // checks below. The mechanical solvers reject it in turn.
        const bool is_heat = (type == 3);
        if(!is_heat) {
            if(phy_type == static_cast<int>(MaterialType::FLUID) && type > 1) {
                mpi::abort_rank(myrank,"acoustic source can only with pressure/force source type");
            }
            if(phy_type == static_cast<int>(MaterialType::SOLID) && (type != 1) && (type != 2) ) {
                std::string info = "elastic source can only with force/moment source type, now type = "
                                    + std::to_string(type);
                mpi::abort_rank(myrank,info);
            }
        }

        std::array<double,NGLLEM*NDIM> temp{};
        if(type == 1) {
            // use scaled force
            double fx = seisrcs[ie].fx / SCALE_FORCE;
            double fy = seisrcs[ie].fy / SCALE_FORCE;
            double fz = seisrcs[ie].fz / SCALE_FORCE;
            std::array<double,NDIM> ff{fx,fy,fz};
            add_single_force(NDIM,&evtinfo(ie,2),ff.data(),temp.data());
        }
        else if(type == 2){
            // use scaled moment tensor
            double scale_moment = SCALE_FORCE * mesh.SCALE_LENGTH;
            double Mxx = seisrcs[ie].Mxx / scale_moment;
            double Mxy = seisrcs[ie].Mxy / scale_moment;
            double Mxz = seisrcs[ie].Mxz / scale_moment;
            double Myy = seisrcs[ie].Myy / scale_moment;
            double Myz = seisrcs[ie].Myz / scale_moment;
            double Mzz = seisrcs[ie].Mzz / scale_moment;
            add_moment_tensor(
                ielem_src,&evtinfo(ie,2),Mxx,Mxy,
                Mxz,Myy,Myz,Mzz,
                mesh,temp.data()
            );
        }
        else if(type == 3) {
            // Scalar heat injection rate Q [W]. The weight is Q*l_q(x_s), the
            // discrete delta -- the same shape as the pressure source but with
            // no sign flip, since the heat solver's force_ already holds the
            // full right-hand side -K*theta + F. SCALE_Q is derived, not
            // configured, see share/misc/scaling.hpp.
            const HeatScaling hs = heat_scales(read_scaling_from_config(),
                                               mesh.SCALE_LENGTH);
            double q = seisrcs[ie].heat_rate / hs.Q;
            add_single_force(1,&evtinfo(ie,2),&q,temp.data());
        }
        else {
            // pressure source
            double scale_pressure = SCALE_FORCE * mesh.SCALE_LENGTH;
            double p = -seisrcs[ie].pressure / scale_pressure;
            add_single_force(1,&evtinfo(ie,2),&p,temp.data());
        }

        // copy to evts_terms member
        for(int idim = 0; idim < NDIM; idim ++){
        for(int igll = 0; igll < NGLLEM; igll ++){
            evts_terms[((size_t)ie * NDIM + idim) * NGLLEM + igll] = temp[idim * NGLLEM + igll];
        }}
    }
    mpi::barrier_all();

    // merge evts_terms across ranks
    mpi::sum_all(evts_terms.data(), evts_terms.data(), (int64_t)nevts * NDIM * NGLLEM, MPI_COMM_WORLD);
    
    // print first 1000 sources of each material into output files
    if(print_info) {
        for(int media_type = 0; media_type < (int)mesh.elem_counts.size(); media_type ++) {
            // must gate on the GLOBAL has_material, not the per-rank elem_counts:
            // the loop below contains a collective (mpi::bcast), so all ranks have
            // to take the same branch or the collective deadlocks.
            if(!mesh.has_material[media_type]) continue;

            std::string postfix = IO::PHYSICS_SUFFIX[media_type];
            std::string outfile = IO::OUTPUT_DIR + "output_sources_" + postfix + ".dat";

            int ic = 0;
            for(int irank = 0; irank < mpi::size(); irank ++) {
                if(irank == myrank) {
                    FILE *fp = fopen(outfile.c_str(), myrank == 0 ? "w" : "a");
                    for(int ie = 0; ie < nevts; ie ++) {
                        if(evts_ranks[ie] != myrank) continue;
                        if(mesh.elem_mat_type[evts_map[ie]] != media_type) continue;
                        if(ic >= 1000) { ic += 1; continue; }

                        fmt::print(fp, "\nsource no. = {}\n", ic);
                        fmt::print(fp, "source location xs = {} ys = {} zs = {}\n",
                                   seisrcs[ie].xs, seisrcs[ie].ys, seisrcs[ie].zs);
                        fmt::print(fp, "source rank/element is {} {}\n",
                                   static_cast<int>(evtinfo(ie,1)), static_cast<int>(evtinfo(ie,0)));
                        fmt::print(fp, "source local coordinates {} {} {}\n",
                                   evtinfo(ie,2), evtinfo(ie,3), evtinfo(ie,4));
                        fmt::print(fp, "distance to expected source point: {}\n", evtinfo(ie,5));

                        if(seisrcs[ie].type == 1) {
                            fmt::print(fp, "source is single force\n");
                            fmt::print(fp, "components: fx = {} fy = {} fz = {}\n",
                                       seisrcs[ie].fx, seisrcs[ie].fy, seisrcs[ie].fz);
                        }
                        else if(seisrcs[ie].type == 2) {
                            fmt::print(fp, "source is moment tensor\n");
                            fmt::print(fp, "components: Mxx = {} Mxy = {} Mxz = {} Myy = {} Myz = {} Mzz = {}\n",
                                       seisrcs[ie].Mxx, seisrcs[ie].Mxy, seisrcs[ie].Mxz,
                                       seisrcs[ie].Myy, seisrcs[ie].Myz, seisrcs[ie].Mzz);
                        }
                        else if(seisrcs[ie].type == 3) {
                            fmt::print(fp, "source is heat source\n");
                            fmt::print(fp, "component: heat rate = {} W\n", seisrcs[ie].heat_rate);
                        }
                        else {
                            fmt::print(fp, "source is pressure source\n");
                            fmt::print(fp, "component: pressure = {}\n", seisrcs[ie].pressure);
                        }
                        fmt::print(fp, "\n");

                        ic += 1;
                    }
                    fclose(fp);
                }

                // propagate ic from the writing rank so source numbering stays
                // globally sequential across the appended output (also acts as the
                // per-rank write barrier). Collective: every rank must reach it.
                mpi::bcast(&ic,1,irank);
            }
        }
    }

    mpi::barrier_all();
}

/**
 * @brief locate all receivers in the SEM mesh and compute the smoothing terms
 *
 * Fills the member arrays recv_ranks (owning rank), recvs_map (global element
 * index on the owning rank) and recv_terms (shape nrecvs,NGLLEM).
 *
 * @param mesh Mesh class
 * @param print_info whether to print receiver info into output files
 */
void SeisOBS::
locate_receivers_(const Mesh &mesh,bool print_info)
{
    using namespace constants;
    int myrank = mpi::rank();

    if(myrank == 0) {
        fmt::print("\nlocating receivers ...\n");
    }

    // allocate member arrays
    recv_ranks.resize(nrecvs);
    recvs_map.resize(nrecvs);
    recv_terms.resize((size_t)nrecvs * NGLLEM);
    std::fill(recv_ranks.begin(), recv_ranks.end(), -1);
    std::fill(recvs_map.begin(), recvs_map.end(), -1);
    std::fill(recv_terms.begin(), recv_terms.end(), 0.0);

    // keep local coordinates/distance for printing
    // copy x/y/z coordinates
    std::vector<double> coords_vec(NDIM*nrecvs, 0.0);
    for(int ir = 0; ir < nrecvs; ir ++) {
        for(int idim = 0; idim < NDIM; idim ++) {
            coords_vec[idim*nrecvs + ir] = recv_locs[ir*NDIM + idim];
        }
    }

    auto recvinfo_vec = mesh.locate_points(
        coords_vec.data(),
        &coords_vec[nrecvs],
        &coords_vec[2*nrecvs],
        nrecvs
    );
    View<double, 2> recvinfo(recvinfo_vec.data(), nrecvs, 6);
    for(int ir = 0; ir < nrecvs; ir ++) {
        int ielem = recvinfo(ir,0);
        int rrank = recvinfo(ir,1);
        recv_ranks[ir] = rrank;
        recvs_map[ir] = ielem;

        // check if this receiver is in model region
        if(ielem == -1){
            std::string info = "receiver " + std::to_string(ir)
                                + ": net = " + network[ir] + " name = " +
                                staname[ir] + " is not in model region!";
            mpi::abort(info);
        }

        // check if this receiver is in PML region
        if(rrank == myrank && mesh.is_abs[ielem]){
            fmt::print("receiver {}: net = {} name = {} is in PML region!\n coordinates = {} {} {}, local coordinates = {} {} {} {}\n",
                        ir, network[ir], staname[ir], recv_locs[ir*NDIM +0], recv_locs[ir*NDIM +1], recv_locs[ir*NDIM +2],
                    recvinfo(ir,2), recvinfo(ir,3), recvinfo(ir,4), recvinfo(ir,5));
            // std::string info = "receiver " + std::to_string(ir) + " " + network[ir]
            //                     + ": net = " + network[ir] + " name = " +
            //                     staname[ir] + " is in PML region!";
            mpi::abort();
        }

        // only the owning rank computes the term
        if(myrank != rrank) continue;

        double f = 1.;
        std::array<double,NGLLEM> temp{};
        add_single_force(1,&recvinfo(ir,2),&f,temp.data());
        for(int igll = 0; igll < NGLLEM; igll ++){
            recv_terms[(size_t)ir * NGLLEM + igll] = temp[igll];
        }
    }
    mpi::barrier_all();

    // merge recv_terms across ranks
    mpi::sum_all(recv_terms.data(), recv_terms.data(), (int64_t)nrecvs * NGLLEM, MPI_COMM_WORLD);

    // print first 1000 receivers of each material into output files
    if(print_info) {
        for(int media_type = 0; media_type < (int)mesh.elem_counts.size(); media_type ++) {
            // global has_material, not per-rank elem_counts: the mpi::bcast below is
            // collective, so all ranks must take the same branch (else deadlock).
            if(!mesh.has_material[media_type]) continue;
            std::string postfix = IO::PHYSICS_SUFFIX[media_type];
            std::string outfile = IO::OUTPUT_DIR + "output_receivers_" + postfix + ".dat";

            int ic = 0;
            for(int irank = 0; irank < mpi::size(); irank ++) {
                if(irank == myrank) {
                    FILE *fp = fopen(outfile.c_str(), myrank == 0 ? "w" : "a");
                    for(int ir = 0; ir < nrecvs; ir ++) {
                        if(recv_ranks[ir] != myrank) continue;
                        if(mesh.elem_mat_type[recvs_map[ir]] != media_type) continue;
                        if(ic >= 1000) { ic += 1; continue; }

                        fmt::print(fp, "\nstation no. = {}\n", ic);
                        fmt::print(fp, "station location xs = {} ys = {} zs = {}\n",
                                   recv_locs[ir*NDIM+0], recv_locs[ir*NDIM+1], recv_locs[ir*NDIM+2]);
                        fmt::print(fp, "station rank/element is {} {}\n",
                                   static_cast<int>(recvinfo(ir,1)), static_cast<int>(recvinfo(ir,0)));
                        fmt::print(fp, "station local coordinates {} {} {}\n",
                                   recvinfo(ir,2), recvinfo(ir,3), recvinfo(ir,4));
                        fmt::print(fp, "distance to expected source point: {}\n", recvinfo(ir,5));
                        fmt::print(fp, "\n");

                        ic += 1;
                    }
                    fclose(fp);
                }
                mpi::bcast(&ic,1,irank);
            }
        }
    }

    mpi::barrier_all();

    // print a newline
    if(myrank == 0) {
        fmt::print("\n");
    }
}

/**
 * @brief get the number of local events in a given material type
 * 
 * @param mesh Mesh class
 * @param media_type = 0 ac, = 1 el
 * @return int number of local events in this material
 */
int SeisOBS::
get_local_evts_count(const Mesh &mesh,int media_type,bool heat_sources) const
{
    int myrank = mpi::rank();

    // get offset and element counts
    int offset = mesh.elem_offset[media_type];
    int nelem_media = mesh.elem_counts[media_type];

    // collect local events of this material
    int nevts_loc = 0;
    for(int ie = 0; ie < nevts; ie ++) {
        if(evts_ranks[ie] != myrank) continue;
        if((seisrcs[ie].type == 3) != heat_sources) continue;
        int ielem = evts_map[ie];
        bool is_in_media = (ielem >= offset) && (ielem < offset + nelem_media);
        if(!is_in_media) continue;
        nevts_loc += 1;
    }

    return nevts_loc;
}

int SeisOBS::
get_local_recvs_count(const Mesh &mesh,int media_type) const
{
    int myrank = mpi::rank();

    // get offset and element counts
    int offset = mesh.elem_offset[media_type];
    int nelem_media = mesh.elem_counts[media_type];

    // collect local receivers of this material
    int nrecvs_loc = 0;
    for(int ir = 0; ir < nrecvs; ir ++) {
        if(recv_ranks[ir] != myrank) continue;
        int ielem = recvs_map[ir];
        bool is_in_media = (ielem >= offset) && (ielem < offset + nelem_media);
        if(!is_in_media) continue;
        nrecvs_loc += 1;
    }

    return nrecvs_loc;
}

/**
 * @brief subslice the precomputed source terms for a single material type, Views should be allocated before calling this function
 *
 * The source time functions are not tabulated here: get_stf_window() gives any
 * window of them, for the same events in the same order.
 *
 * @param mesh Mesh class
 * @param media_type = 0 ac, = 1 el
 * @param evts_map_out material element index for all local events, shape(nevts_loc)
 * @param evts_terms_out source smoothing terms, shape(nevts_loc,NDIM,NGLLEM)
 * @return int number of local events in this material
 */
int SeisOBS::
locate_sources_in_material(
    const Mesh &mesh,int media_type,
    View<int,1> evts_map_out,
    View<Real, 3> evts_terms_out,
    bool heat_sources
) const
{
    using namespace constants;
    int myrank = mpi::rank();

    // local events of this material: on this rank, in an element of it, heat
    // sources (type 3) or the others
    const int offset = mesh.elem_offset[media_type];
    const int nelem_media = mesh.elem_counts[media_type];
    auto is_local = [&](int ie) {
        return evts_ranks[ie] == myrank && (seisrcs[ie].type == 3) == heat_sources &&
               evts_map[ie] >= offset && evts_map[ie] < offset + nelem_media;
    };
    int nevts_loc = 0;
    for(int ie = 0; ie < nevts; ie ++) nevts_loc += is_local(ie);

    // sanity check make sure extent(0) == nevts_loc
    if(nevts_loc != (int)evts_terms_out.extent(0) || 
       nevts_loc != (int)evts_map_out.extent(0)) {
        std::string info = "locate_sources_in_material: nevts_loc = "
                            + std::to_string(nevts_loc)
                            + " != evts_terms_out.extent(0) = "
                            + std::to_string(evts_terms_out.extent(0))
                            + " != evts_map_out.extent(0) = "
                            + std::to_string(evts_map_out.extent(0));
        mpi::abort_rank(myrank,info);
    }

    // copy the precomputed terms and element map to output
    int ieloc = 0;
    for(int ie = 0; ie < nevts; ie ++) {
        if(!is_local(ie)) continue;
        evts_map_out(ieloc) = evts_map[ie] - offset;
        for(int idim = 0; idim < NDIM; idim ++){
        for(int igll = 0; igll < NGLLEM; igll ++){
            evts_terms_out(ieloc,idim,igll) =
                evts_terms[((size_t)ie * NDIM + idim) * NGLLEM + igll];
        }}
        ieloc ++;
    }

    // get used sources for each material/proc
    int nevts_used;
    mpi::sum_all(&nevts_loc,&nevts_used,1);
    if(myrank == 0) {
        std::string name = IO::PHYSICS_NAMES[media_type];
        fmt::print("{} of {} sources are used in material {} ({})\n",
                   nevts_used, nevts, media_type, name);
    }
    mpi::barrier_all();

    // serialized output
    for(int irank = 0; irank < mpi::size(); irank ++) {
        if(irank == myrank) {
            if(nevts_loc > 0) {
                fmt::print("rank {} has {} sources\n", myrank, nevts_loc);
            }
        }
        mpi::barrier_all();
    }
    mpi::barrier_all();

    return nevts_loc;
}

/**
 * @brief subslice the precomputed receiver terms for a single material type, Views/vector<string> should be allocated before calling this function
 *
 * @param mesh Mesh class
 * @param media_type = 0 ac, = 1 el
 * @param recvs_map_out material element index for all local receivers, shape(nrecvs_loc)
 * @param recv_names network.station names for local receivers
 * @param recv_locs_out receiver coordinates, shape(nrecvs_loc,NDIM)
 * @param recv_terms_out receiver smoothing terms, shape(nrecvs_loc,NGLLEM)
 * @return int number of local receivers in this material
 */
int SeisOBS::
locate_receivers_in_material(
        const Mesh &mesh,int media_type,
        View<int,1> recvs_map_out,
        std::vector<std::string> &recv_names,
        View<double, 2> recv_locs_out,
        View<Real, 2> recv_terms_out
) const
{
    using namespace constants;
    int myrank = mpi::rank();

    // get offset and element counts
    int offset = mesh.elem_offset[media_type];
    int nelem_media = mesh.elem_counts[media_type];

    // collect local receivers of this material
    std::vector<int> recvs_index_glob, recvs_map_loc;
    recvs_index_glob.reserve(nrecvs);
    for(int ir = 0; ir < nrecvs; ir ++) {
        if(recv_ranks[ir] != myrank) continue;
        int ielem = recvs_map[ir];
        bool is_material = (ielem >= offset) && (ielem < offset + nelem_media);
        if(!is_material) continue;
        recvs_map_loc.push_back(ielem - offset);
        recvs_index_glob.push_back(ir);
    }

    // copy precomputed terms, names and locations to output
    int nrecvs_loc = recvs_map_loc.size();

    // sanity check make sure extent(0) == nrecvs_loc
    if(nrecvs_loc != (int)recv_terms_out.extent(0) ||
       nrecvs_loc != (int)recvs_map_out.extent(0) ||
       nrecvs_loc != (int)recv_locs_out.extent(0) ||
       nrecvs_loc != (int)recv_names.size()) {
        std::string info = "locate_receivers_in_material: nrecvs_loc = "
                            + std::to_string(nrecvs_loc)
                            + " != recv_terms_out.extent(0) = "
                            + std::to_string(recv_terms_out.extent(0))
                            + " != recvs_map_out.extent(0) = "
                            + std::to_string(recvs_map_out.extent(0))
                            + " != recv_locs_out.extent(0) = "
                            + std::to_string(recv_locs_out.extent(0))
                            + " != recv_names.size() = "
                            + std::to_string(recv_names.size());
        mpi::abort_rank(myrank,info);
    }

    for(int irloc = 0; irloc < nrecvs_loc; irloc ++) {
        int ir = recvs_index_glob[irloc];
        recvs_map_out(irloc) = recvs_map_loc[irloc];
        for(int igll = 0; igll < NGLLEM; igll ++){
            recv_terms_out(irloc,igll) = recv_terms[(size_t)ir * NGLLEM + igll];
        }
        recv_names[irloc] = network[ir] + "." + staname[ir];
        memcpy(&recv_locs_out(irloc,0),&recv_locs[ir*NDIM],NDIM * sizeof(double));
    }

    // get used receivers for each material/proc
    int nrecv_used;
    mpi::sum_all(&nrecvs_loc,&nrecv_used,1);
    if(myrank == 0) {
        std::string name = IO::PHYSICS_NAMES[media_type];
        fmt::print("{} of {} receivers are used in material {} ({})\n",
                   nrecv_used, nrecvs, media_type, name);
    }
    mpi::barrier_all();

    // serialized output
    for(int irank = 0; irank < mpi::size(); irank ++) {
        if(irank == myrank) {
            if(nrecvs_loc > 0) {
                fmt::print("rank {} has {} receivers\n", myrank, nrecvs_loc);
            }
        }
        mpi::barrier_all();
    }

    mpi::barrier_all();

    return nrecvs_loc;
}

} // namespace WaveSem3D
