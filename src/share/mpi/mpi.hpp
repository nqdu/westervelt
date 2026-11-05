#ifndef _WSEM_MPI_H
#define _WSEM_MPI_H

#include <string>
#include <vector>
#include <cstdint>

#include <mpi.h>

namespace WaveSem3D {
/**
 * MPI Wrapper for WaveSEM Project
 *
 * The typed wrappers below are templates defined in mpi.cpp and instantiated there
 * for char, bool, uint8_t, int, uint32_t, int64_t, size_t (= uint64_t), float and
 * double; any other type is a link error. Counts are int64_t: with MPI >= 4 they go
 * to the MPI_*_c calls, otherwise a count above INT_MAX is sent as one derived
 * datatype (point to point, bcast, gather) or reduced in chunks (reductions).
 */
namespace mpi {

// MPI formatted rank, rank 2 will be converted to 00002
const int FORMATTED_RANK_BASE = 5;

// initialize
void initialize(int *argc,char **argv[]);
void split(int nparts);

// abort function
void abort(const std::string &info = "");
void abort_rank(int rank,const std::string &info="");

// MPI global and subCommunicator
extern MPI_Comm GLOB_COMM;
extern MPI_Comm NODE_COMM, LEADER_COMM;

// rank and size
int size(MPI_Comm comm = GLOB_COMM);
int rank(MPI_Comm comm = GLOB_COMM);

// formatted rank
std::string rankstr(MPI_Comm comm = GLOB_COMM);

// bcast
template<typename T>
void bcast(T *value,int64_t count,int root,MPI_Comm comm = GLOB_COMM);

// broadcast one value of each argument from rank 0
template<typename T,typename ...Args>
void bcast_from_root(MPI_Comm comm,T &first,Args& ...args)
{
    mpi::bcast(&first,1,0,comm);
    if constexpr(sizeof ...(args) > 0){
        bcast_from_root(comm,args...);
    }
}

// send / recv
template<typename T>
void send(const T *buf,int64_t count,int dest,int tag,MPI_Comm comm = GLOB_COMM);

template<typename T>
void recv(T *buf,int64_t count,int source,int tag,MPI_Comm comm = GLOB_COMM);

// Isend / Irecv
template<typename T>
void isend(const T *buf,int64_t count,int dest,int tag,MPI_Request *request,
           MPI_Comm comm = GLOB_COMM);

template<typename T>
void irecv(T *buf,int64_t count,int source,int tag,MPI_Request *request,
           MPI_Comm comm = GLOB_COMM);

// Send_init / Recv_init: persistent counterparts of isend/irecv, for an exchange
// whose peer, count, buffer and tag never change. The request is built once and
// then armed with MPI_Start(all) per iteration, which skips the request
// allocation and envelope construction that Isend/Irecv redo every call.
//
// Two obligations the non-persistent versions do not have:
//   * `buf` is bound at init time and must stay live and at a fixed address
//     until the request is freed;
//   * the request must be released with MPI_Request_free, and that must happen
//     BEFORE the communicator it was created on is freed.
template<typename T>
void send_init(const T *buf,int64_t count,int dest,int tag,MPI_Request *request,
               MPI_Comm comm = GLOB_COMM);

template<typename T>
void recv_init(T *buf,int64_t count,int source,int tag,MPI_Request *request,
               MPI_Comm comm = GLOB_COMM);

// broadcast vector, resized on the other ranks
template<typename T>
void bcast(std::vector<T> &vec,int root=0,MPI_Comm comm = GLOB_COMM);

//broadcast std::string
void bcast(std::string &str,int root=0,MPI_Comm comm = GLOB_COMM);

// gather `count` values from each rank, rank i's block at recvbuff + i*count
template<typename T>
void gather(const T *sendbuff,T *recvbuff,int64_t count,int root,MPI_Comm comm = GLOB_COMM);

// reductions. value == out reduces in place (MPI_IN_PLACE): for the _all forms
// every rank must pass value == out, for the rooted forms the root's out holds
// its own input and the result
template<typename T>
void sum(const T *value,T *out,int64_t count,int root,MPI_Comm comm = GLOB_COMM);

template<typename T>
void sum_all(const T *value,T *out,int64_t count,MPI_Comm comm = GLOB_COMM);

template<typename T>
void max(const T *value,T *out,int64_t count,int root,MPI_Comm comm = GLOB_COMM);

template<typename T>
void max_all(const T *value,T *out,int64_t count,MPI_Comm comm = GLOB_COMM);

template<typename T>
void min(const T *value,T *out,int64_t count,int root,MPI_Comm comm = GLOB_COMM);

template<typename T>
void min_all(const T *value,T *out,int64_t count,MPI_Comm comm = GLOB_COMM);

template<typename T>
void allreduce(const T *value,T *out,int64_t count,MPI_Op op,MPI_Comm comm = GLOB_COMM);

template<typename T>
void reduce(const T *value,T *out,int64_t count,int rank,MPI_Op op,MPI_Comm comm = GLOB_COMM);

// element-wise min/max over the ranks, and the rank that holds it.
// Only for int, float and double (MPI_2INT, MPI_FLOAT_INT, MPI_DOUBLE_INT).
template<typename T>
void minloc_all(const T *value,T *out,int *out_rank,int64_t count,MPI_Comm comm = GLOB_COMM);

template<typename T>
void maxloc_all(const T *value,T *out,int *out_rank,int64_t count,MPI_Comm comm = GLOB_COMM);

void allocate_task(int ntasks,int &startid,int &endid);
void barrier_all();

// create shared memory window for communication buffer, only for procs on the same node
void create_shared_comm();

// finalize mpi
void finalize();

namespace detail {
// Tests only: lower the largest count passed to a single MPI call without the
// MPI-4 _c functions (default INT_MAX), so the large-count path can be run on
// small arrays. No effect with MPI >= 4.
void set_max_count(int64_t n);
}

} // end mpi

} // end WAVESEM3D

#endif
