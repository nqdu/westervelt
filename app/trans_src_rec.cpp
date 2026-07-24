#include "cube2sph/cube2sph.hpp"
#include "share/io/hdf5io.hpp"
#include "share/mpi/mpi.hpp"
#include "share/io/IO.hpp"
#include "mesh/SeisOBS.hpp"
#include "share/gpu/gpu.hpp"
#include "constants.hpp"


int main(int argc,char *argv[]){
    using namespace WaveSem3D;
    using namespace constants;
    mpi::initialize(&argc,&argv);
    gpu::initialize(false);
    {

        // transform mesh
        Cube2SphTransformer T;
        T.read_parameters();

        // read source/stations
        printf("==============================\n");
        printf("\n");
        SeisOBS seisobs;
        seisobs.read();

        // transform source
        int nevts = seisobs.nevts;
        for(int ie = 0; ie < nevts; ie ++) {
            auto &src = seisobs.seisrcs[ie];
            double lon = src.xs;
            double lat = src.ys;
            double depth = src.zs;

            if(src.type == 1) {
                T.rotate_force(
                    lon,lat,depth,
                    src.fx,src.fy,src.fz,
                    src.xs,src.ys,src.zs
                );
            }
            else if(src.type == 2) {
                double Mrr = src.Mzz * 1.;
                double Mtt = src.Myy * 1.;
                double Mpp = src.Mxx * 1.;
                double Mrt = src.Myz * 1.;
                double Mrp = src.Mxz * 1.;
                double Mtp = src.Mxy * 1.;
                T.rotate_moment(
                    lon,lat,depth,
                    Mrr,Mtt,Mpp,
                    Mrt,Mrp,Mtp,
                    src.Mxx,src.Myy,src.Mzz,
                    src.Myz,src.Mxz,src.Mxy
                );
            }
            else {
                // for acoustic source, we don't need to rotate the force/moment
            }
            // only rotate location
            double R[NDIM*NDIM];
            double theta,phi;
            T.rotate_point(
                lon,lat,depth,
                theta,phi,
                src.xs,src.ys,src.zs,
                R
            );
        }

        // open file to save rotation matrix
        HDF5File fio;
        fio.open(IO::DATA_DIR + "rot.h5","w");

        // now working on receivers
        int nrecvs = seisobs.nrecvs;
        for(int ir = 0; ir < nrecvs; ir ++) {
            auto &recv_locs = seisobs.recv_locs;
            double lon = recv_locs[ir * NDIM + 0];
            double lat = recv_locs[ir * NDIM + 1];
            double depth = recv_locs[ir * NDIM + 2];
            // printf("receiver %d: net = %s name = %s original coordinates = %f %f %f\n",
            //             ir, seisobs.network[ir].c_str(), seisobs.staname[ir].c_str(), lon, lat, depth);

            double R[NDIM*NDIM];
            double theta,phi;
            T.rotate_point(
                lon,lat,depth,
                theta,phi,
                recv_locs[ir * NDIM + 0],
                recv_locs[ir * NDIM + 1],
                recv_locs[ir * NDIM + 2],
                R
            );

            // save rotation matrix for receiver
            std::string name = seisobs.network[ir] + "." + seisobs.staname[ir];
            fio.put_var(name,R,{3,3});
        }
        fio.close();

        // write new source/station file
        seisobs.write();
    }

    mpi::finalize();
}
