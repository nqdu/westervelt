#ifndef _WAVESEM_MPI_H
#define _WAVESEM_MPI_H

#include <type_traits>
#include <string>
#include <vector>
#include <cstdint>

#include <mpi.h>

namespace WaveSem3D {
/**
 * MPI Wrapper for WaveSEM Project 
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

template<typename T> 
MPI_Datatype DataType()
{
    static_assert(std::is_arithmetic_v<T> || std::is_same_v<char, T>,
                "input type is not arithmetic/char!");
    MPI_Datatype mytype = MPI_INT;
    
    if constexpr (std::is_same_v<T, float>) {
        mytype = MPI_FLOAT;
    }
    else if constexpr (std::is_same_v<T, int>){
        mytype = MPI_INT;
    }
    else if constexpr (std::is_same_v<T, uint32_t>){
        mytype = MPI_UINT32_T;
    }
    else if constexpr (std::is_same_v<T, int64_t>){
        mytype = MPI_INT64_T;
    }
    else if constexpr (std::is_same_v<T, char>){
        mytype = MPI_CHAR;
    }
    else if constexpr (std::is_same_v<T, uint8_t>){ // uint8_t
        mytype = MPI_UINT8_T;
    }
    else if constexpr (std::is_same_v<T, bool>){
        mytype = MPI_CXX_BOOL;
    }
    else if constexpr (std::is_same_v<T, double>){
        mytype = MPI_DOUBLE;
    }
    else if constexpr (std::is_same_v<T, size_t>) {
        mytype = MPI_UINT64_T;
    }
    else {
        static_assert(std::is_arithmetic_v<T> || std::is_same_v<char, T>,"this type is not implemented!\n");
    }

    return mytype;
}

// bcast
template<typename T>
void bcast(T *value,int size,int root,MPI_Comm comm = GLOB_COMM)
{
    MPI_Bcast(value,size,DataType<T>(),root,comm);
}

#if __cplusplus < 201703L
void inline bcast_from_root(MPI_Comm comm)
{
    // do nothing, only to avoid zero packing
}
#endif

template<typename T,typename ...Args>
void bcast_from_root(MPI_Comm comm,T &first,Args& ...args)
{
    mpi::bcast(&first,1,0,comm);
    #if __cplusplus < 201703L
        bcast_from_root(comm,args...);
    #else 
        if constexpr(sizeof ...(args) > 0){
            bcast_from_root(comm,args...);
        }
    #endif
}

// send
template<typename T>
void send(const T *buf,int size,int dest,int tag, MPI_Comm comm = GLOB_COMM)
{
    MPI_Send(buf,size,DataType<T>(),dest,tag,comm);
}

// send
template<typename T>
void recv(T *buf,int size,int source,int tag,MPI_Comm comm = GLOB_COMM)
{
    MPI_Recv(buf,size,DataType<T>(),source,tag,comm,MPI_STATUS_IGNORE);
}

// Isend
template<typename T>
void isend(const T *buf,int size,int dest,int tag, MPI_Request *request,
            MPI_Comm comm = GLOB_COMM)
{
    MPI_Isend(buf,size,DataType<T>(),dest,tag,comm,request);
}

// Irecv
template<typename T>
void irecv(T *buf,int size,int source,int tag, MPI_Request *request,
            MPI_Comm comm = GLOB_COMM)
{
    MPI_Irecv(buf,size,DataType<T>(),source,tag,comm,request);
}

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
void send_init(const T *buf,int size,int dest,int tag, MPI_Request *request,
            MPI_Comm comm = GLOB_COMM)
{
    MPI_Send_init(buf,size,DataType<T>(),dest,tag,comm,request);
}

template<typename T>
void recv_init(T *buf,int size,int source,int tag, MPI_Request *request,
            MPI_Comm comm = GLOB_COMM)
{
    MPI_Recv_init(buf,size,DataType<T>(),source,tag,comm,request);
}

// broadcast vector
template<typename T>
void bcast(std::vector<T> &vec,int root=0, MPI_Comm comm = GLOB_COMM)
{
    int myrank = mpi::rank(comm);
    int size;
    if(myrank == root){
        size = vec.size();
    }
    mpi:: bcast(&size,1,root,comm);
    if(myrank != root){
        vec.resize(size);
    }
    MPI_Bcast(vec.data(),vec.size(),DataType<T>(),root,comm);
}

template<typename T>
void gather(const T *sendbuff,T *recvbuff,int size,int root,MPI_Comm comm = GLOB_COMM)
{
    MPI_Gather(sendbuff,size,DataType<T>(),recvbuff,size,DataType<T>(),root,comm);
}

//broadcast std::string
void bcast(std::string &str,int root=0, MPI_Comm comm = GLOB_COMM);

template<typename T>
void sum(const T *value,T *out,int size,int root,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Reduce(value,out,size,DataType<T>(),MPI_SUM,root,comm);
}

template<typename T>
void sum_all(const T *value,T *out,int size,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Allreduce(value,out,size,DataType<T>(),MPI_SUM,comm);
}

template<typename T>
void max(const T *value,T *out,int size,int root,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Reduce(value,out,size,DataType<T>(),MPI_MAX,root,comm);
}

template<typename T>
void max_all(const T *value,T *out,int size,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Allreduce(value,out,size,DataType<T>(),MPI_MAX,comm);
}

template<typename T>
void min(const T *value,T *out,int size,int root,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Reduce(value,out,size,DataType<T>(),MPI_MIN,root,comm);
}

template<typename T>
void min_all(const T *value,T *out,int size,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Allreduce(value,out,size,DataType<T>(),MPI_MIN,comm);
}

template<typename T>
void allreduce(const T *value,T *out,int size,MPI_Op op,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Allreduce(value,out,size,DataType<T>(),op,comm);
}

template<typename T>
void reduce(const T *value,T *out,int size,int rank,MPI_Op op,MPI_Comm comm = GLOB_COMM)
{   
    MPI_Reduce(value,out,size,DataType<T>(),op,rank,comm);
}


template<typename T>
void
minloc_all(const T *value,T *out,int *out_rank,int size,MPI_Comm comm = GLOB_COMM)
{   
    static_assert(std::is_floating_point<T>::value || std::is_integral<T>::value,
                 "input type is not arithmetic!");
    int myrank = mpi::rank(comm);
    typedef struct {
        T a;
        int rank;
    } newstruct;

    newstruct *buff = new newstruct[size];
    newstruct *outb = new newstruct[size];

    for(int i=0;i<size;i++){
        buff[i].a = value[i];
        buff[i].rank = myrank;
    }

    MPI_Datatype newtype;
    if constexpr (std::is_same_v<float, T>){
        newtype = MPI_FLOAT_INT;
    }
    else if constexpr (std::is_same_v<double, T>)
    {
        newtype = MPI_DOUBLE_INT;
    }
    else{
        newtype = MPI_2INT;
    }

    MPI_Allreduce(buff,outb,size,newtype,MPI_MINLOC,comm);

    for(int i=0;i<size;i++) {
        out[i] = outb[i].a;
        out_rank[i] = outb[i].rank;
    }

    delete[] buff; delete[] outb;;
}

template<typename T>
void
maxloc_all(const T *value,T *out,int *out_rank,int size,MPI_Comm comm = GLOB_COMM)
{   
    static_assert(std::is_floating_point<T>::value || std::is_same_v<T, int>,
                "input type is not arithmetic!");
    int myrank = mpi::rank(comm);
    typedef struct {
        T a;
        int rank;
    } newstruct;

    newstruct *buff = new newstruct[size];
    newstruct *outb = new newstruct[size];

    for(int i=0;i<size;i++){
        buff[i].a = value[i];
        buff[i].rank = myrank;
    }

    MPI_Datatype newtype;
    if constexpr (std::is_same_v<float, T>){
        newtype = MPI_FLOAT_INT;
    }
    else if constexpr (std::is_same_v<double, T>)
    {
        newtype = MPI_DOUBLE_INT;
    }
    else{
        newtype = MPI_2INT;
    }

    MPI_Allreduce(buff,outb,size,newtype,MPI_MAXLOC,comm);

    for(int i=0;i<size;i++) {
        out[i] = outb[i].a;
        out_rank[i] = outb[i].rank;
    }

    delete[] buff; delete[] outb;
}

/**
 * @brief non-blocking MPI routine to send/recv buffer zone 
 *         on the proc boundaries to other procs, support both cpu/gpu
 * 
 * @param nc data dimension
 * @param buf_sd/rv receive/send buffer tensor, shape(num_neighbors,max_contact_points)
 * @param req_sd/rv MPI_Request for isend and ireceive
 * @param tag information tag
 */
template<typename T> void
assemble_isendrecv(int nc,T* buf_sd,T* buf_rv,
                int num_neighs, int max_pnts,const int *neigh_ranks,
                const int *npts_neighbor,MPI_Request *req_sd, 
                MPI_Request *req_rv,int tag)
{
    // send contact vector
    int nprocs = mpi::size();
    if(nprocs == 1) return;

    // send messages
    for(int ineigh = 0;ineigh < num_neighs;ineigh++){
        int idx = ineigh * max_pnts * nc;
        int max_counts = nc * npts_neighbor[ineigh];
        mpi::isend(buf_sd + idx,max_counts,
                    neigh_ranks[ineigh],tag,&req_sd[ineigh]);
        mpi::irecv(buf_rv + idx,max_counts,
                    neigh_ranks[ineigh],tag,&req_rv[ineigh]);
    
    }
}

void allocate_task(int ntasks,int &startid,int &endid);
void barrier_all();

// create shared memory window for communication buffer, only for procs on the same node
void create_shared_comm();

// finalize mpi
void finalize();

} // end mpi

} // end WAVESEM3D

#endif