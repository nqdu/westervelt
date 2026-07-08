#include "mesh/Mesh.hpp"
#include "share/mpi/mpi.hpp"
#include "constants.hpp"

namespace WaveSem3D {

/**
 * @brief assemble matrix in communication points by using non-blocking MPI, CPU version
 * 
 * @param data, input flatten array, shape(nptstot,nc)
 * @param ncs # size(data,1)
 */
void Mesh:: 
synchronize(Real* __restrict data,int nc) const
{
    // only work for multi-cpu case
    int nprocs = mpi::size();
    if(nprocs == 1) return;

    // get comm_size
    int comm_size = nbr_indices.size();

    // allocate buffer
    std::vector<Real> buffer_send(comm_size * nc);
    std::vector<Real> buffer_recv(comm_size * nc);

    // copy array to buffer
    for(int ineigh = 0; ineigh < num_nbrs; ineigh++){
        int istart = nbr_ptr[ineigh];
        int iend = nbr_ptr[ineigh + 1];
        for(int ipt = istart; ipt < iend; ipt++){
            int inode = nbr_indices[ipt];
            for(int ii = 0; ii < nc; ii++){
                buffer_send[ipt * nc + ii] = data[inode * nc + ii];
            }
        }
    }

    // send messages
    int tag = 214;
    MPI_Request *request_send = new MPI_Request[num_nbrs],
                *request_recv = new MPI_Request[num_nbrs];
    for(int ineigh = 0; ineigh < num_nbrs; ineigh++){
        int istart = nbr_ptr[ineigh];
        int iend = nbr_ptr[ineigh + 1];
        int neigh_rank = nbr_ranks[ineigh];
        int count = iend - istart;
        if(count == 0) neigh_rank = MPI_PROC_NULL; // if no points to send, set neighbor rank to MPI_PROC_NULL to avoid hanging
        mpi::isend(&buffer_send[istart * nc], count * nc,
                    neigh_rank, tag, &request_send[ineigh]);
        mpi::irecv(&buffer_recv[istart * nc], count * nc,
                    neigh_rank, tag, &request_recv[ineigh]);
    }

    //waiting for the receiving
    MPI_Status *status = new MPI_Status [num_nbrs];
    MPI_Waitall(num_nbrs,request_recv,status);

    // updating data
     for(int ineigh = 0; ineigh < num_nbrs; ineigh++){
        int istart = nbr_ptr[ineigh];
        int iend = nbr_ptr[ineigh + 1];
        for(int ipt = istart; ipt < iend; ipt++){
            int inode = nbr_indices[ipt];
            for(int ii = 0; ii < nc; ii++){
                data[inode * nc + ii] += buffer_recv[ipt * nc + ii];
            }
        }
    }

    // waiting for sending
    MPI_Waitall(num_nbrs,request_send,status);

    // free buffer
    delete[] status;
    delete[] request_send; delete[] request_recv;
}


} // wavesem3d
