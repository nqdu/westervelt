#include "share/io/hdf5io.hpp"
#include "share/gll/PolyTools.hpp"
#include "share/gll/libgll.hpp"
#include "tensor.hpp"
#include "material/PhysicsType.hpp"

#include <fmt/core.h>
#include <fmt/format.h>

#include <iostream>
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

    Kokkos::initialize(argc,argv);
    {

        // initialize gll
        libgll:: initialize();

        if(argc != 4 ){
            fmt::print("Usage: ./xinterp_profile h5file profile param ... ...\n");
            fmt::print("Example: ./xinterp_profile snap.h5 profile.bin param ... .. \n");
            exit(1);
        }
        std::string name = std::string(argv[3]);
        std::string profname = std::string(argv[2]);
        std::string parafile = std::string(argv[1]);

        // read profile
        std::ifstream fio(profname,std::ios::binary);
        if(!fio.is_open()){
            fmt::print("cannot open {}\n", profname);
            exit(1);
        }
        int nprocs = 0, n = 0;
        int nmat = static_cast<int>(PhysicsType::SIZE);
        fio.read((char*)&nprocs,sizeof(int));
        fio.read((char*)&n,sizeof(int));
        HostArray<int,3> ielem_offset("ielem_offset",nprocs,nmat,2);
        fio.read((char*)ielem_offset.data(),ielem_offset.size()*sizeof(int));

        // allocate space
        HostArray<int,1> mat_types("mat_types",n);
        HostArray<double,1> x("x",n),y("y",n),z("z",n), param("param",n);
        HostArray<int,2> ielem_loc("ielem_loc",n,2);
        HostArray<double,2> jaco("jaco",n,3), jaco1("jaco1",n,3);
        for(int i = 0; i < n; i ++) {
            fio.read((char*)&x[i],sizeof(double));
            fio.read((char*)&y[i],sizeof(double));
            fio.read((char*)&z[i],sizeof(double));
            fio.read((char*)&ielem_loc(i,0),sizeof(int));
            fio.read((char*)&ielem_loc(i,1),sizeof(int));
            fio.read((char*)&mat_types[i],sizeof(int));
            fio.read((char*)&jaco(i,0),3*sizeof(double));
        }
        fio.close();

        // get nspec_all for each rank
        int matid = -1;
        std::vector<int> nspec_all(nprocs);
        if(name.find("Solid/") != std::string::npos){
            for(int iproc = 0; iproc < nprocs; iproc ++){
                nspec_all[iproc] = ielem_offset(iproc,static_cast<int>(PhysicsType::SOLID),1);
            }
            matid = static_cast<int>(PhysicsType::SOLID);
        }
        else if(name.find("Fluid/") != std::string::npos){
            for(int iproc = 0; iproc < nprocs; iproc ++){
                nspec_all[iproc] = ielem_offset(iproc,static_cast<int>(PhysicsType::FLUID),1);
            }
            matid = static_cast<int>(PhysicsType::FLUID);
        }
        else if (name.find("Porous/") != std::string::npos){
            for(int iproc = 0; iproc < nprocs; iproc ++){
                nspec_all[iproc] = ielem_offset(iproc,static_cast<int>(PhysicsType::POROUS),1);
            }
            matid = static_cast<int>(PhysicsType::POROUS);
        }
        else {
            // sum everything
            for(int iproc = 0; iproc < nprocs; iproc ++){
                int nspec = 0;
                for(int imat = 0; imat < nmat; imat ++){
                    nspec += ielem_offset(iproc,imat,1);
                }
                nspec_all[iproc] = nspec;
            }
            matid = -1;
        }

        // interpolating
        fmt::print("interpolating {} from {}\n", name, parafile);

        for(int irank = 0; irank < nprocs; irank ++){
            // read parameters
            int nelmnts = nspec_all[irank];
            std::vector<Real> myparam(nelmnts*NGLLEM);

            // open h5file
            hid_t plist_id = H5P_DEFAULT;
            auto file_id = H5Fopen(parafile.data(),H5F_ACC_RDONLY,plist_id);

            // get hyperslab
            herr_t status;

            // get space of dataset
            auto dset_id = H5Dopen2(file_id,name.c_str(),H5P_DEFAULT);
            auto dataspace = H5Dget_space(dset_id);

            // set data dim and offset for each proc
            hsize_t dims[2] = {(hsize_t)nelmnts,(hsize_t)NGLLEM};
            hsize_t offset[2] = {0,0};
            for(int i = 0;i < irank;i++){
                offset[0] += nspec_all[i];
            }

            // create sub space
            int ndims = 2;
            auto memspace = H5Screate_simple(ndims,dims,NULL);
            H5Sselect_hyperslab(dataspace,H5S_SELECT_SET,offset,NULL,dims,NULL);

            // read data
            auto hdtype = H5T_NATIVE_FLOAT;
            hid_t dxpl_id = H5Pcreate(H5P_DATASET_XFER);
            status = H5Dread(dset_id,hdtype,memspace,dataspace,dxpl_id,myparam.data());
            if(status < 0){
                fmt::print("cannot read {}\n", name);
                exit(1);
            }

            // close dataspace,dataset,group and file
            status = H5Dclose(dset_id);
            status = H5Sclose(dataspace);
            status = H5Sclose(memspace);
            status = H5Pclose(dxpl_id);
            H5Fclose(file_id);

            // interpolating
            using namespace libgll;
            for(int i = 0; i < n; i++) {
                int ielem = ielem_loc(i,0);
                int myrank = ielem_loc(i,1);

                if(myrank != irank || (matid != -1 && ielem_loc(i,2) != matid)) continue;

                // get interpolate weights
                double polyx[NGLLX],polyy[NGLLY],polyz[NGLLZ];
                lagrange_term(jaco(i,0),NGLLX,h_knots.data(),polyx);
                lagrange_term(jaco(i,1),NGLLX,h_knots.data(),polyy);
                lagrange_term(jaco(i,2),NGLLX,h_knots.data(),polyz);

                double s = 0.0;
                for(int iz = 0; iz < NGLLZ; iz ++){
                for(int iy = 0; iy < NGLLY; iy ++){
                for(int ix = 0; ix < NGLLX; ix ++){
                    int igll3 = iz * NGLLX * NGLLY + iy * NGLLX + ix;
                    s += myparam[ielem * NGLLEM + igll3] * polyx[ix] * polyy[iy] * polyz[iz];
                }}}
                param(i) = s;
            }

        }

        // save
        std::string outfile = name + ".out";
        std::ofstream fp(outfile);
        for(int i = 0; i < n; i++){
            fp << fmt::format("{} {} {} {}\n", x(i), y(i), z(i), (Real)param(i));
        }
        fp.close();
    }

    Kokkos::finalize();
    
    return 0;
}