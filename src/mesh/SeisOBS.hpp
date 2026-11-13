#ifndef _WSEM_SEISOBS_HPP
#define _WSEM_SEISOBS_HPP

#include <vector>
#include <cstdint>
#include <string>
#include "mesh/Mesh.hpp"

namespace WaveSem3D {

// Seismic point soure
struct SeismicSource {
    double f0; // main frequency 
    double timeshift; // time shift 
    double xs,ys,zs; // source location

    // source type
    int type; // =0 acoustic (pressure), =1 single force, =2 moment, =3 heat
    double fx,fy,fz; // single source
    double Mxx,Myy,Mzz,Myz,Mxz,Mxy; // moment source, voigt notation
    double pressure; // pressure source
    double heat_rate; // heat injection rate Q [W], type 3 only

    // stf
    int wavelet_type; // = -1 user defined =0 heaviside =1 gaussian =2 dgaussian =3 ricker
};

struct SeisOBS {
    int nevts = 0; // number of events
    std::vector<SeismicSource> seisrcs; // seismic sources

    int nrecvs = 0; // number of receivers
    std::vector<double> recv_locs; // shape(nrecvs,NDIM)
    std::vector<std::string> network,staname;

    // mpi info for sources
    std::vector<int> evts_ranks; // shape(nevts), mpi rank for each source
    std::vector<int> evts_map; // shape(nevts), global element index for each source
    std::vector<double> evts_terms; // shape(nevts,NDIM,NGLLEM)

    // mpi info for receivers
    std::vector<int> recv_ranks; // shape(nrecvs), mpi rank for each receiver
    std::vector<int> recvs_map; // shape(nrecvs), global element index for each receiver
    std::vector<double> recv_terms; // shape(nrecvs,NGLLEM)

    // local events/receivers 

    SeisOBS() = default;
    ~ SeisOBS()  = default;
    void read();
    void write() const;

    uint64_t get_hash() const;

    // locate all sources/receivers in the whole mesh and fill the member
    // arrays (evts_ranks/evts_map/evts_terms, recv_ranks/recvs_map/recv_terms)
    void locate(const Mesh &mesh,bool print_info=false);

    // functions to get nrecv_loc for a material type
    // Sources are partitioned by kind as well as by material: a heat source
    // (type 3) is a scalar injection into the temperature equation and is legal
    // in any element, so it must not be handed to the mechanical solvers, and
    // they must not hand their force/moment sources to the heat solver.
    // heat_sources selects which half is counted/returned, and must match
    // between get_local_evts_count() and locate_sources_in_material().
    int get_local_evts_count(const Mesh &mesh,int media_type,
                             bool heat_sources = false) const;
    int get_local_recvs_count(const Mesh &mesh,int media_type) const;


    // subslice the precomputed terms for a single material type
    int locate_sources_in_material(
        const Mesh &mesh,int media_type,
        View<int,1> evts_map_out,
        View<Real, 3> evts_terms_out,
        bool heat_sources = false) const;

    // reference time of the source time functions, the same on every rank (physical)
    Real get_stf_t0() const;

    // samples g0 .. g0+len-1 of the source time functions of the local events of a
    // material (as locate_sources_in_material() orders them), sample g at t0 + g*dt,
    // into stf(nevts_loc,NDIM,len). Any window, in any order; collective for an
    // external stf file, local for the built-in wavelets
    void get_stf_window(const Mesh &mesh, int media_type, Real dt, Real t0, int g0, int len,
                        View<Real,3> stf, bool heat_sources = false) const;

    // samples of the external stf file, 0 without one; collective
    int get_external_stf_nt() const;

    // true when the source time functions come from source.stf_file
    bool use_external_stf() const { return user_stf_; }

    int locate_receivers_in_material(
        const Mesh &mesh,int media_type,
        View<int,1> recvs_map_out,
        std::vector<std::string> &recv_names,
        View<double, 2> recv_locs_out,
        View<Real, 2> recv_terms_out) const;

private:
    std::string format_src_ = "ascii"; // h5 or ascii
    std::string format_recv_ = "ascii"; // h5 or ascii]
    bool user_stf_ = false; // source.use_external_stf
    std::string stf_file_;  // DATA_DIR + source.stf_file, when user_stf_

    void locate_sources_(const Mesh &mesh,bool print_info=false);
    void locate_receivers_(const Mesh &mesh,bool print_info=false);
};

} // namespace WaveSem3D
#endif
