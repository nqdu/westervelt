#include "solver/elastic/ElasticSolver.hpp"
#include "share/io/hdf5io.hpp"
#include "share/io/IO.hpp"
#include "share/io/VTKWriter.hpp"
#include "constants.hpp"

#include <fmt/core.h>

#include <set>

namespace WaveSem3D {

/**
 * @brief read adjoint source from a hdf5 file or a series of sac files
 */
void ElasticSolver :: 
read_adj_source()
{
    using namespace constants;

    std::string format = param.SEISMO_FORMAT_AS_H5 ? "h5" : "bin";

    // make sure format is in [sac,txt]
    if(format != "bin" && format != "h5"){
        fmt::print("{} should be one of [bin,h5]!\n", format);
        mpi::abort();
    }

    std::vector<Real> buffer(param.nt * 2);

    // host mirror to assemble the adjoint source on host before copying to device
    View<Real,3> h_stf_adj;
    if(gpu_mode_) {
        h_stf_adj = dm_host_.add<Real>("ElasticSolver/h_stf_adj",nrecvs,NDIM,param.nt);
    }
    else{
        h_stf_adj = View(stf_adj.data_handle(),nrecvs,NDIM,param.nt);
    }

    const std::vector<char> comp{'X','Y','Z'};
    if(format == "bin"){
        for(int ir = 0; ir < nrecvs; ir ++) {
            for(int idim = 0; idim < NDIM; idim ++){
                std::string filename = IO:: OUTPUT_DIR + "/" + recv_names[ir]
                            + ".BX" + comp[idim] + ".adj.bin";
                std::ifstream fp(filename,std::ios::binary);
                if(!fp.is_open()){
                    fmt::print("Cannot open adjoint source file {}\n", filename);
                    mpi::abort();
                }
                fp.read((char*)buffer.data(),buffer.size()*sizeof(Real));
                fp.close();

                // copy to adjoint source array, reverse the time series since the adjoint source is defined backward in time
                for(int it = 0; it < param.nt; it ++){
                    h_stf_adj(ir,idim,it) = buffer[(param.nt-1-it) * 2 + 1];
                }
            }
        }
        detail::deep_copy(stf_adj, h_stf_adj);

        // free the host mirror if gpu_mode_ is true
        if(gpu_mode_) dm_host_.erase("ElasticSolver/h_stf_adj");
        return;
    }

    // read h5 file
    int nprocs = mpi::size(), myrank = mpi::rank();
    HDF5File fs(IO::SEISMO_ADJ_H5_FILE,"r");
    for(int irank = 0; irank  < nprocs; irank ++){
        if(myrank == irank){
            for(int ir = 0; ir < nrecvs; ir ++){
                std::string base = recv_names[ir] + "/BX";
                for(int idim = 0; idim < NDIM; idim ++) {
                    fs.get_var(base + comp[idim],&h_stf_adj(ir,idim,0),{param.nt,1},myrank);
                }
            }
        }
        mpi::barrier_all();
    }
    fs.close();

    // reverse the time series since the adjoint source is defined backward in time
    for(int ir = 0; ir < nrecvs; ir ++) {
        for(int idim = 0; idim < NDIM; idim ++){
            for(int it = 0; it < param.nt/2; it ++){
                std::swap(h_stf_adj(ir,idim,it),h_stf_adj(ir,idim,param.nt-1-it));
            }
        }
    }

    // copy to device
    detail::deep_copy(stf_adj, h_stf_adj);

    // free the host mirror if gpu_mode_ is true
    if(gpu_mode_) dm_host_.erase("ElasticSolver/h_stf_adj");
}


/**
 * @brief assemble global field
 * @param name 
 * @param glob_field, shape(mesh->nelmnts,NGLLEM)
 */
void ElasticSolver ::
assemble_global_field(
    const std::string &name, 
    Real *glob_field
) const
{
    using namespace constants;

    const auto &valid_field_names_ = IO::VALID_FIELD_NAMES;

    // check if name is valid
    if(valid_field_names_.find(name) == valid_field_names_.end()){
        fmt::print("Field name {} is not valid!\n", name);
        mpi::abort();
    }

    for(int ispec = 0; ispec < nspec; ispec ++){
    for(int igll = 0; igll < NGLLEM; igll ++) {
        size_t idx_glob = (ispec + elem_offset_) * NGLLEM + igll;
        int inode = h_conn(ispec,igll);
        Real value;
        if(name == "displ_x") {
            value = h_displ_(inode,0);
        }
        else if(name == "displ_y") {
            value = h_displ_(inode,1);
        }
        else if(name == "displ_z") {
            value = h_displ_(inode,2);
        }
        else if(name == "veloc_x") {
            value = h_veloc_(inode,0);
        }
        else if(name == "veloc_y") {
            value = h_veloc_(inode,1);
        }
        else if(name == "veloc_z") {
            value = h_veloc_(inode,2);
        }
        else if(name == "accel_x") {
            value = h_accel_(inode,0);
        }
        else if(name == "accel_y") {
            value = h_accel_(inode,1);
        }
        else if(name == "accel_z") {
            value = h_accel_(inode,2);
        }
        else if(name == "displ_norm") {
            value = std::sqrt(
                h_displ_(inode,0) * h_displ_(inode,0) +
                h_displ_(inode,1) * h_displ_(inode,1) +
                h_displ_(inode,2) * h_displ_(inode,2)
            );
        }
        else if(name == "veloc_norm") {
            value = std::sqrt(
                h_veloc_(inode,0) * h_veloc_(inode,0) +
                h_veloc_(inode,1) * h_veloc_(inode,1) +
                h_veloc_(inode,2) * h_veloc_(inode,2)
            );
        }
        else if(name == "accel_norm") {
            value = std::sqrt(
                h_accel_(inode,0) * h_accel_(inode,0) +
                h_accel_(inode,1) * h_accel_(inode,1) +
                h_accel_(inode,2) * h_accel_(inode,2)
            );
        }
        else if(name == "strain_xx") {
            value = h_strain_(ispec,0,igll);
        }
        else if(name == "strain_yy") {
            value = h_strain_(ispec,1,igll);
        }
        else if(name == "strain_zz") {
            value = h_strain_(ispec,2,igll);
        }
        else if(name == "strain_xy" || name == "strain_yx") {
            value = h_strain_(ispec,5,igll);
        }
        else if(name == "strain_xz" || name == "strain_zx") {
            value = h_strain_(ispec,4,igll);
        }
        else if(name == "strain_yz" || name == "strain_zy") {
            value = h_strain_(ispec,3,igll);
        }
        else if(name == "pressure") {
            value = 0.0;
        }
        else {
            value = std::numeric_limits<Real>::quiet_NaN();
        }
        glob_field[idx_glob] = value;
    }}
}

/**
 * @brief write current snapshot to hdf5 file
 * 
 * @param mesh Mesh class
 * @param it current time step
 */
void ElasticSolver::
write_snapshot(int it)
{
    using constants::NGLLEM;
    using constants::NDIM;

    std::string filename;

    // allocate a buffer to assemble the global field, shape(mesh->nelmnts,NGLLEM)
    std::vector<Real> buffer_vec(mesh_->nelmnts * NGLLEM);
    View<Real,2> buffer(buffer_vec.data(), mesh_->nelmnts, NGLLEM);

    // first check what we need to sync from device
    bool need_sync[4] = {false,false,false,false}; // displ,veloc,accel,strain
    for(const auto &field_name : param.SNAPSHOT_FIELDS) {
        if(field_name.find("displ") != std::string::npos) need_sync[0] = true;
        if(field_name.find("veloc") != std::string::npos) need_sync[1] = true;
        if(field_name.find("accel") != std::string::npos) need_sync[2] = true;
        if(field_name.find("strain") != std::string::npos) need_sync[3] = true;
    }

    // sync required fields from device to host mirrors
    if(need_sync[0]) detail::deep_copy(h_displ_, displ);
    if(need_sync[1]) detail::deep_copy(h_veloc_, veloc);
    if(need_sync[2]) detail::deep_copy(h_accel_, accel);
    if(need_sync[3]) detail::deep_copy2D(h_strain_, strain);

    // set basename 
    int num = std::pow(10,6) + it;
    std::string app = std::to_string(num).erase(0,1);
    std::string basename = IO::OUTPUT_DIR + "/snap_it" + app;

    if(param.SAVE_SNAP_AS_VTK) {
        filename = basename  + ".vtkhdf";
        VTKWriter vtkwriter(mesh_->nelmnts, mesh_->ndof,
                            mesh_->conn.data_handle(),
                            mesh_->globcoord.data_handle(),
                            mesh_->SCALE_LENGTH);

        vtkwriter.write_header_volume(
            filename,
            param.SNAPSHOT_HIGH_RESOLUTION
        );
        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            // assemble global field
            this->assemble_global_field(
                field_name,
                buffer.data_handle()
            );

            // write to hdf5
            vtkwriter.write_data_volume(
                buffer.data_handle(),
                field_name,
                filename,
                param.SNAPSHOT_HIGH_RESOLUTION
            );
        }
    }
    else {
        filename = basename  + ".h5";
        
        HDF5File fs(filename,"w");
        for(const auto &field_name : param.SNAPSHOT_FIELDS) {
            // assemble global field
            this->assemble_global_field(
                field_name,
                buffer.data_handle()
            );

            // write to hdf5
            fs.put_var(
                field_name,
                buffer.data_handle(),
                {mesh_->nelmnts, NGLLEM}
            );
        }

        // close file
        fs.close();
    }
}


/**
 * @brief dump the arrays in the last time step
*/
void ElasticSolver::
write_final_slice() const 
{
    std::string filename = IO::OUTPUT_DIR + "/TMP/final.el.h5";

    HDF5File fs(filename,"w");

    using namespace constants;

    // sync from device to host mirrors
    detail::deep_copy(h_accel_, accel);
    detail::deep_copy(h_veloc_, veloc);
    detail::deep_copy(h_displ_, displ);

    // save elastic domain
    fs.put_var("accel",h_accel_.data_handle(),{ndof,NDIM});
    fs.put_var("veloc",h_veloc_.data_handle(),{ndof,NDIM});
    fs.put_var("displ",h_displ_.data_handle(),{ndof,NDIM});

    // close
    fs.close();
}

/**
 * @brief dump the arrays in the last time step
*/
void ElasticSolver::
read_final_slice()
{
    std::string filename = IO::OUTPUT_DIR + "/TMP/final.el.h5";

    HDF5File fs(filename,"r");
    using namespace constants;

    // read into host mirrors
    fs.get_var("accel",h_accel_.data_handle(),{ndof,NDIM});
    fs.get_var("veloc",h_veloc_.data_handle(),{ndof,NDIM});
    fs.get_var("displ",h_displ_.data_handle(),{ndof,NDIM});

    // close
    fs.close();

    // copy to device
    detail::deep_copy(accel, h_accel_);
    detail::deep_copy(veloc, h_veloc_);
    detail::deep_copy(displ, h_displ_);
}

/**
 * @brief finalize step, saving important things
 * @param mesh Mesh class
 */
void ElasticSolver:: 
finalize()
{
    // save last slice if required
    if(param.SAVE_ABS_FIELD) {
        this -> write_final_slice();
    }

    // close io handlers (only created when caching forward/abs fields)
    if(wfio_ptr) {
        wfio_ptr->close();
    }
}

void ElasticSolver::
sync_host()
{
    detail::deep_copy(h_displ_, displ);
    detail::deep_copy(h_veloc_, veloc);
    detail::deep_copy(h_accel_, accel);
    detail::deep_copy2D(h_strain_, strain);

    // copy seismograms
    #define COPYSEISMO(flag,name) if(param.flag) { \
        detail::deep_copy(h_##name##_, name); \
    }
    COPYSEISMO(SAVE_SEISMO_DISPL,seismo_d);
    COPYSEISMO(SAVE_SEISMO_VELOC,seismo_v);
    COPYSEISMO(SAVE_SEISMO_ACCEL,seismo_a);
    COPYSEISMO(SAVE_SEISMO_STRAIN,seismo_st);
    #undef COPYSEISMO
}

} // namespace WaveSem3D