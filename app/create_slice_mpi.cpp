#include "mesh/Mesh.hpp"
#include "share/io/hdf5io.hpp"
#include "share/quadrature/PolyTools.hpp"
#include "share/mpi/mpi.hpp"
#include "share/quadrature/libgll.hpp"
#include "mesh/MaterialType.hpp"

#include <fmt/base.h>
#include <fstream>

/**
 * @brief interpolate parameters at a give profile line
 * 
 * @param argc 
 * @param argv 
 * @return int 
 */

int main(int argc,char *argv[]){
    // initialize mpi
    using namespace WaveSem3D;
    using namespace constants;
    mpi::initialize(&argc,&argv);

    int myrank = mpi::rank();

    // initialize gll
    libgll:: initialize();

    if(argc != 3){
        if(myrank == 0){
            fmt::print("Usage: ./xget_profile meshfile profile\n");
            fmt::print("Example: ./xget_profile mesh.h5 profile.txt\n");
            mpi::abort();
        }
    }
    mpi::barrier_all();
    std::string meshfile = std::string(argv[1]);
    std::string profname = std::string(argv[2]);

    // read mesh
    int nprocs = mpi::size();
    Mesh mesh; mesh.read();
    std::vector<int> nspec_all(nprocs);
    mpi::gather(&mesh.nelmnts,nspec_all.data(),1,0);

    // first get # of lines for the profile
    int n = 0;
    if(myrank == 0){
        fmt::print("\nreading {} ... \n", profname);
        char line[8192];
        FILE *fp = fopen(profname.data(),"r");
        if(fp == NULL){
            fmt::print("cannot open {}\n", profname);
            mpi::abort();
        }
        while(fgets(line,sizeof(line),fp) != NULL){
            n += 1;
        }
        fclose(fp);
    }
    mpi::bcast(&n,1,0);

    // read profile 
    std::vector<double> x(n),y(n),z(n);
    std::vector<double> jaco_store(n*3), jaco1_store(n*3);
    std::vector<int> iflag(n), iflag_glob(n);
    View<double,2> jaco(jaco_store.data(),n,3), jaco1(jaco1_store.data(),n,3);

    // initialize
    for(int i = 0; i < n; i ++) {
        x[i] = 0.0; y[i] = 0.0; z[i] = 0.0;
        for(int j = 0; j < 3; j ++) {
            jaco(i,j) = 0.0;
            jaco1(i,j) = 0.0;
        }
        iflag[i] = 0;
    }
    if(myrank == 0){
        FILE *fp = fopen(profname.data(),"r");
        for(int i = 0; i < n; i++){
            double x0,y0,z0;
            if(fscanf(fp,"%lf%lf%lf",&x0,&y0,&z0) != 3) {
                fmt::print("cannot read {}\n", profname);
                fclose(fp);
                exit(1);
            }
            x[i] = x0; y[i] = y0; z[i] = z0;
        }
        fclose(fp);
    }
    mpi::bcast(x.data(),n,0);  mpi::bcast(y.data(),n,0); 
    mpi::bcast(z.data(),n,0);

    // interpolate 
    if(myrank == 0) fmt::print("\ncomputing local coordinates ...\n");
    std::vector<double> ielem_loc = mesh.locate_points(x.data(),y.data(),z.data(),n);
    for(int i = 0; i < n ;i ++) {
        int ielem = ielem_loc[i*6+0], irank = ielem_loc[i*6+1];
        if(ielem == -1){
            iflag[i] = 1;
            continue;
        }
        if(myrank == irank) {
            // if(mesh.is_abs[ielem]){
            //     iflag[i] = 1;
            //     continue;
            // }
            for(int j = 0; j < 3; j ++) jaco(i,j) = ielem_loc[i*6+2+j];
        }
    }
    mpi::barrier_all();

    // save element offset
    int nmat = static_cast<int>(MaterialType::SIZE);
    std::vector<int> ielem_offset_store(nprocs*nmat*2);
    std::vector<int> ielem_offset_tmp_store(nprocs*nmat*2);
    View<int,3> ielem_offset(ielem_offset_store.data(),nprocs,nmat,2);
    View<int,3> ielem_offset_tmp(ielem_offset_tmp_store.data(),nprocs,nmat,2);
    memset(ielem_offset.data_handle(),0,ielem_offset.size()*sizeof(int));
    memset(ielem_offset_tmp.data_handle(),0,ielem_offset_tmp.size()*sizeof(int));
    for(int imat = 0; imat < nmat; imat ++){
        const auto &layout = mesh.material_batches[imat];
        int startidx = layout.start_index;
        int counts = layout.cnt_reg_mpi + layout.cnt_pml_mpi + 
                    layout.cnt_reg_inner + layout.cnt_pml_inner;
        ielem_offset(myrank,imat,0) = startidx;
        ielem_offset(myrank,imat,1) = counts;
    }
    mpi::allreduce(ielem_offset.data_handle(),ielem_offset_tmp.data_handle(),
                    nprocs*nmat*2,MPI_SUM);
    ielem_offset = ielem_offset_tmp;

    // synchronize data
    if(myrank == 0) fmt::print("\nwriting filtered profiles ...\n");
    mpi::reduce(iflag.data(),iflag_glob.data(),n,0,MPI_SUM);
    mpi::reduce(jaco.data_handle(),jaco1.data_handle(),jaco.size(),0,MPI_SUM);

    int npts = 0;
    for(int i = 0; i < n; i++){
        if(iflag_glob[i] == 0) npts += 1;
    }

    if(myrank == 0){
        std::string outfile = profname + ".out.bin";
        std::ofstream fio(outfile,std::ios::binary);

        // write nelmnts for each proc
        fio.write((char*)&nprocs,sizeof(int));
        fio.write((char*)&npts,sizeof(int));
        fio.write((char*)ielem_offset.data_handle(),nprocs*nmat*2*sizeof(int));

        for(int i = 0; i < n; i++){
            if(iflag_glob[i] == 0) {
                fio.write((char*)&x[i],sizeof(double));
                fio.write((char*)&y[i],sizeof(double));
                fio.write((char*)&z[i],sizeof(double));
                int ielem = ielem_loc[i*6+0];
                int myrank = ielem_loc[i*6+1];
                
                // check which material this element belongs to
                int imat = 0;
                for(; imat < nmat; imat ++){
                    int startidx = ielem_offset(myrank,imat,0);
                    int counts = ielem_offset(myrank,imat,1);
                    if(ielem >= startidx && ielem < startidx + counts) break;
                }
                fio.write((char*)&ielem,sizeof(int));
                fio.write((char*)&myrank,sizeof(int));
                fio.write((char*)&imat,sizeof(int));
                fio.write((char*)&jaco1(i,0),3*sizeof(double));
            }
        }
        
        // close file
        fio.close();
    }
    mpi::barrier_all();

    // finalize

    mpi::finalize();
    return 0;
}