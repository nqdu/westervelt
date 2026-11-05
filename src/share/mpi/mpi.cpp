#include "share/mpi/mpi.hpp"

#include <algorithm>
#include <utility>
#include <climits>
#include <cmath>
#include <cstdio>

// MPI >= 4 has the large-count calls (MPI_Send_c, ...) taking an MPI_Count; below
// that, a count above INT_MAX goes through large_type() or for_chunks()

namespace WaveSem3D {

namespace mpi {

// MPI global and subCommunicator
MPI_Comm GLOB_COMM = MPI_COMM_NULL;
MPI_Comm NODE_COMM = MPI_COMM_NULL, LEADER_COMM = MPI_COMM_NULL;

namespace {

// MPI datatype of each instantiated type
template<typename T> MPI_Datatype type_of();
template<> MPI_Datatype type_of<char>()     { return MPI_CHAR; }
template<> MPI_Datatype type_of<bool>()     { return MPI_CXX_BOOL; }
template<> MPI_Datatype type_of<uint8_t>()  { return MPI_UINT8_T; }
template<> MPI_Datatype type_of<int>()      { return MPI_INT; }
template<> MPI_Datatype type_of<uint32_t>() { return MPI_UINT32_T; }
template<> MPI_Datatype type_of<int64_t>()  { return MPI_INT64_T; }
template<> MPI_Datatype type_of<size_t>()   { return MPI_UINT64_T; }
template<> MPI_Datatype type_of<float>()    { return MPI_FLOAT; }
template<> MPI_Datatype type_of<double>()   { return MPI_DOUBLE; }

static_assert(sizeof(size_t) == sizeof(uint64_t), "size_t is sent as MPI_UINT64_T");

// the (value, rank) pair of minloc/maxloc
template<typename T> MPI_Datatype pair_type_of();
template<> MPI_Datatype pair_type_of<int>()    { return MPI_2INT; }
template<> MPI_Datatype pair_type_of<float>()  { return MPI_FLOAT_INT; }
template<> MPI_Datatype pair_type_of<double>() { return MPI_DOUBLE_INT; }

void check_count(int64_t count,const char *fn)
{
    if(count < 0) {
        mpi::abort(std::string("mpi::") + fn + ": negative count " + std::to_string(count));
    }
}

#if MPI_VERSION < 4
// largest count of one MPI call, lowered by detail::set_max_count() in tests
int64_t max_count_ = INT_MAX;

/**
 * Count and datatype for one MPI call on n > max_count_ contiguous elements of
 * `base`: (1, a new committed datatype), q blocks of max_count_ elements plus r
 * single elements, resized to the extent of n elements, so a gather places rank
 * i's block at i*n elements. The caller frees it once the call is posted; MPI
 * lets a pending nonblocking or persistent operation outlive the free.
 */
std::pair<int,MPI_Datatype> large_type(MPI_Datatype base,int64_t n)
{
    MPI_Aint lb, ext;
    MPI_Type_get_extent(base,&lb,&ext);
    const int64_t q = n / max_count_, r = n % max_count_;
    if(q > INT_MAX) {
        mpi::abort("mpi: count " + std::to_string(n) + " too large for one message");
    }
    MPI_Datatype blk, body, type;
    MPI_Type_contiguous((int)max_count_,base,&blk);
    int lens[2] = {(int)q,(int)r};
    MPI_Aint disp[2] = {0,(MPI_Aint)(q * max_count_) * ext};
    MPI_Datatype types[2] = {blk,base};
    MPI_Type_create_struct(r > 0 ? 2 : 1,lens,disp,types,&body);
    MPI_Type_create_resized(body,0,(MPI_Aint)n * ext,&type);
    MPI_Type_commit(&type);
    MPI_Type_free(&body);
    MPI_Type_free(&blk);
    return {1,type};
}

// f(offset, len) over [0, n) in pieces of at most max_count_; once for n = 0, so
// a collective is still entered
template<typename F>
void for_chunks(int64_t n,F f)
{
    int64_t off = 0;
    do {
        const int64_t len = std::min(n - off,max_count_);
        f(off,(int)len);
        off += len;
    } while(off < n);
}
#endif

// p + off, keeping a null pointer null (the unused receive buffer of a reduce)
template<typename T> T *shift(T *p,int64_t off) { return p ? p + off : p; }

} // namespace

namespace detail {
void set_max_count(int64_t n)
{
#if MPI_VERSION < 4
    max_count_ = (n >= 1 && n <= INT_MAX) ? n : INT_MAX;
#else
    (void)n;
#endif
}
} // namespace detail

// ---------------------------------------------------------------------------
// typed wrappers
// ---------------------------------------------------------------------------

template<typename T>
void bcast(T *value,int64_t count,int root,MPI_Comm comm)
{
    check_count(count,"bcast");
#if MPI_VERSION >= 4
    MPI_Bcast_c(value,count,type_of<T>(),root,comm);
#else
    if(count <= max_count_) {
        MPI_Bcast(value,(int)count,type_of<T>(),root,comm);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Bcast(value,n,type,root,comm);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void send(const T *buf,int64_t count,int dest,int tag,MPI_Comm comm)
{
    check_count(count,"send");
#if MPI_VERSION >= 4
    MPI_Send_c(buf,count,type_of<T>(),dest,tag,comm);
#else
    if(count <= max_count_) {
        MPI_Send(buf,(int)count,type_of<T>(),dest,tag,comm);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Send(buf,n,type,dest,tag,comm);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void recv(T *buf,int64_t count,int source,int tag,MPI_Comm comm)
{
    check_count(count,"recv");
#if MPI_VERSION >= 4
    MPI_Recv_c(buf,count,type_of<T>(),source,tag,comm,MPI_STATUS_IGNORE);
#else
    if(count <= max_count_) {
        MPI_Recv(buf,(int)count,type_of<T>(),source,tag,comm,MPI_STATUS_IGNORE);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Recv(buf,n,type,source,tag,comm,MPI_STATUS_IGNORE);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void isend(const T *buf,int64_t count,int dest,int tag,MPI_Request *request,MPI_Comm comm)
{
    check_count(count,"isend");
#if MPI_VERSION >= 4
    MPI_Isend_c(buf,count,type_of<T>(),dest,tag,comm,request);
#else
    if(count <= max_count_) {
        MPI_Isend(buf,(int)count,type_of<T>(),dest,tag,comm,request);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Isend(buf,n,type,dest,tag,comm,request);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void irecv(T *buf,int64_t count,int source,int tag,MPI_Request *request,MPI_Comm comm)
{
    check_count(count,"irecv");
#if MPI_VERSION >= 4
    MPI_Irecv_c(buf,count,type_of<T>(),source,tag,comm,request);
#else
    if(count <= max_count_) {
        MPI_Irecv(buf,(int)count,type_of<T>(),source,tag,comm,request);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Irecv(buf,n,type,source,tag,comm,request);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void send_init(const T *buf,int64_t count,int dest,int tag,MPI_Request *request,MPI_Comm comm)
{
    check_count(count,"send_init");
#if MPI_VERSION >= 4
    MPI_Send_init_c(buf,count,type_of<T>(),dest,tag,comm,request);
#else
    if(count <= max_count_) {
        MPI_Send_init(buf,(int)count,type_of<T>(),dest,tag,comm,request);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Send_init(buf,n,type,dest,tag,comm,request);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void recv_init(T *buf,int64_t count,int source,int tag,MPI_Request *request,MPI_Comm comm)
{
    check_count(count,"recv_init");
#if MPI_VERSION >= 4
    MPI_Recv_init_c(buf,count,type_of<T>(),source,tag,comm,request);
#else
    if(count <= max_count_) {
        MPI_Recv_init(buf,(int)count,type_of<T>(),source,tag,comm,request);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Recv_init(buf,n,type,source,tag,comm,request);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void bcast(std::vector<T> &vec,int root,MPI_Comm comm)
{
    int64_t n = (int64_t)vec.size();
    mpi::bcast(&n,1,root,comm);
    if(mpi::rank(comm) != root) vec.resize(n);
    mpi::bcast(vec.data(),n,root,comm);
}

void bcast(std::string &str,int root,MPI_Comm comm)
{
    int64_t n = (int64_t)str.size();
    mpi::bcast(&n,1,root,comm);
    if(mpi::rank(comm) != root) str.resize(n);
    mpi::bcast(str.data(),n,root,comm);
}

template<typename T>
void gather(const T *sendbuff,T *recvbuff,int64_t count,int root,MPI_Comm comm)
{
    check_count(count,"gather");
#if MPI_VERSION >= 4
    MPI_Gather_c(sendbuff,count,type_of<T>(),recvbuff,count,type_of<T>(),root,comm);
#else
    if(count <= max_count_) {
        MPI_Gather(sendbuff,(int)count,type_of<T>(),recvbuff,(int)count,type_of<T>(),root,comm);
    }
    else {
        auto [n,type] = large_type(type_of<T>(),count);
        MPI_Gather(sendbuff,n,type,recvbuff,n,type,root,comm);
        MPI_Type_free(&type);
    }
#endif
}

template<typename T>
void reduce(const T *value,T *out,int64_t count,int rank,MPI_Op op,MPI_Comm comm)
{
    check_count(count,"reduce");
    // value == out: MPI forbids aliased buffers, so the root reduces in place and
    // the other ranks, whose receive buffer is not used, pass none
    const bool alias = value == out;
    const bool root = mpi::rank(comm) == rank;
    const void *send = alias && root ? MPI_IN_PLACE : value;
    T *recv = alias && !root ? nullptr : out;
#if MPI_VERSION >= 4
    MPI_Reduce_c(send,recv,count,type_of<T>(),op,rank,comm);
#else
    // the predefined ops do not apply to a derived type; element-wise, so chunked
    for_chunks(count,[&](int64_t off,int n) {
        MPI_Reduce(send == MPI_IN_PLACE ? MPI_IN_PLACE : value + off,shift(recv,off),n,
                   type_of<T>(),op,rank,comm);
    });
#endif
}

template<typename T>
void allreduce(const T *value,T *out,int64_t count,MPI_Op op,MPI_Comm comm)
{
    check_count(count,"allreduce");
    // value == out: MPI forbids aliased buffers, so reduce in place. MPI requires
    // MPI_IN_PLACE on every rank, so every rank has to pass value == out.
    const bool inplace = value == out;
#if MPI_VERSION >= 4
    MPI_Allreduce_c(inplace ? MPI_IN_PLACE : value,out,count,type_of<T>(),op,comm);
#else
    for_chunks(count,[&](int64_t off,int n) {
        MPI_Allreduce(inplace ? MPI_IN_PLACE : value + off,out + off,n,type_of<T>(),op,comm);
    });
#endif
}

template<typename T>
void sum(const T *value,T *out,int64_t count,int root,MPI_Comm comm)
{ mpi::reduce(value,out,count,root,MPI_SUM,comm); }

template<typename T>
void sum_all(const T *value,T *out,int64_t count,MPI_Comm comm)
{ mpi::allreduce(value,out,count,MPI_SUM,comm); }

template<typename T>
void max(const T *value,T *out,int64_t count,int root,MPI_Comm comm)
{ mpi::reduce(value,out,count,root,MPI_MAX,comm); }

template<typename T>
void max_all(const T *value,T *out,int64_t count,MPI_Comm comm)
{ mpi::allreduce(value,out,count,MPI_MAX,comm); }

template<typename T>
void min(const T *value,T *out,int64_t count,int root,MPI_Comm comm)
{ mpi::reduce(value,out,count,root,MPI_MIN,comm); }

template<typename T>
void min_all(const T *value,T *out,int64_t count,MPI_Comm comm)
{ mpi::allreduce(value,out,count,MPI_MIN,comm); }

namespace {
template<typename T>
void loc_all(const T *value,T *out,int *out_rank,int64_t count,MPI_Op op,
             MPI_Comm comm,const char *fn)
{
    check_count(count,fn);
    struct Pair { T a; int rank; };
    const int myrank = mpi::rank(comm);
    std::vector<Pair> buff(count), outb(count);
    for(int64_t i = 0; i < count; i++) buff[i] = {value[i],myrank};

#if MPI_VERSION >= 4
    MPI_Allreduce_c(buff.data(),outb.data(),count,pair_type_of<T>(),op,comm);
#else
    for_chunks(count,[&](int64_t off,int n) {
        MPI_Allreduce(buff.data() + off,outb.data() + off,n,pair_type_of<T>(),op,comm);
    });
#endif

    for(int64_t i = 0; i < count; i++) {
        out[i] = outb[i].a;
        out_rank[i] = outb[i].rank;
    }
}
} // namespace

template<typename T>
void minloc_all(const T *value,T *out,int *out_rank,int64_t count,MPI_Comm comm)
{ loc_all(value,out,out_rank,count,MPI_MINLOC,comm,"minloc_all"); }

template<typename T>
void maxloc_all(const T *value,T *out,int *out_rank,int64_t count,MPI_Comm comm)
{ loc_all(value,out,out_rank,count,MPI_MAXLOC,comm,"maxloc_all"); }

// ---------------------------------------------------------------------------
// explicit instantiation
// ---------------------------------------------------------------------------

#define WSEM_MPI_INSTANTIATE_PTR(T) \
    template void bcast<T>(T*,int64_t,int,MPI_Comm); \
    template void send<T>(const T*,int64_t,int,int,MPI_Comm); \
    template void recv<T>(T*,int64_t,int,int,MPI_Comm); \
    template void isend<T>(const T*,int64_t,int,int,MPI_Request*,MPI_Comm); \
    template void irecv<T>(T*,int64_t,int,int,MPI_Request*,MPI_Comm); \
    template void send_init<T>(const T*,int64_t,int,int,MPI_Request*,MPI_Comm); \
    template void recv_init<T>(T*,int64_t,int,int,MPI_Request*,MPI_Comm); \
    template void gather<T>(const T*,T*,int64_t,int,MPI_Comm); \
    template void sum<T>(const T*,T*,int64_t,int,MPI_Comm); \
    template void sum_all<T>(const T*,T*,int64_t,MPI_Comm); \
    template void max<T>(const T*,T*,int64_t,int,MPI_Comm); \
    template void max_all<T>(const T*,T*,int64_t,MPI_Comm); \
    template void min<T>(const T*,T*,int64_t,int,MPI_Comm); \
    template void min_all<T>(const T*,T*,int64_t,MPI_Comm); \
    template void allreduce<T>(const T*,T*,int64_t,MPI_Op,MPI_Comm); \
    template void reduce<T>(const T*,T*,int64_t,int,MPI_Op,MPI_Comm);

// std::vector<bool> has no data(), so no vector bcast for bool
#define WSEM_MPI_INSTANTIATE(T) \
    WSEM_MPI_INSTANTIATE_PTR(T) \
    template void bcast<T>(std::vector<T>&,int,MPI_Comm);

#define WSEM_MPI_INSTANTIATE_LOC(T) \
    template void minloc_all<T>(const T*,T*,int*,int64_t,MPI_Comm); \
    template void maxloc_all<T>(const T*,T*,int*,int64_t,MPI_Comm);

WSEM_MPI_INSTANTIATE(char)
WSEM_MPI_INSTANTIATE_PTR(bool)
WSEM_MPI_INSTANTIATE(uint8_t)
WSEM_MPI_INSTANTIATE(int)
WSEM_MPI_INSTANTIATE(uint32_t)
WSEM_MPI_INSTANTIATE(int64_t)
WSEM_MPI_INSTANTIATE(size_t)
WSEM_MPI_INSTANTIATE(float)
WSEM_MPI_INSTANTIATE(double)

WSEM_MPI_INSTANTIATE_LOC(int)
WSEM_MPI_INSTANTIATE_LOC(float)
WSEM_MPI_INSTANTIATE_LOC(double)

#undef WSEM_MPI_INSTANTIATE_LOC
#undef WSEM_MPI_INSTANTIATE
#undef WSEM_MPI_INSTANTIATE_PTR

// ---------------------------------------------------------------------------
// untyped functions, unchanged
// ---------------------------------------------------------------------------

// rank and size
void initialize(int *argc,char **argv[])
{
    MPI_Init(argc,argv);
    GLOB_COMM = MPI_COMM_WORLD;

    // create shared communicators
    create_shared_comm();
}

int size(MPI_Comm comm){
    int nproc;
    MPI_Comm_size(comm,&nproc);

    return nproc;
}

int rank(MPI_Comm comm){
    int myrank;
    MPI_Comm_rank(comm,&myrank);
    return myrank;
}

/**
 * @brief create shared memory communicator
 */
void create_shared_comm()
{
    MPI_Comm_split_type(GLOB_COMM, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &NODE_COMM);
    int node_rank = rank(NODE_COMM);
    bool is_leader = (node_rank == 0);
    MPI_Comm_split(GLOB_COMM, is_leader ? 0 : MPI_UNDEFINED, 0, &LEADER_COMM);
}

/**
 * @brief return MPI formatted rank string
 *
 * @param comm
 * @return std::string rank string, like "00001"
 */
std::string
rankstr(MPI_Comm comm)
{
    int myrank = mpi::rank(comm);
    int size = mpi::size(comm);
    std::string outstr = "";
    if(size > 0) {
        int num = std::pow(10,FORMATTED_RANK_BASE) + myrank;
        outstr =  std::to_string(num).erase(0,1);
    }

    return outstr;
}

/**
 * @brief allocate ntasks jobs to each proc
 *
 * @param ntasks
 * @param startid,endid  the tasks for each proc is [startid,endid]
 */
void allocate_task(int ntasks,int &startid,int &endid)
{
    int nprocs = mpi::size();
    int myrank = mpi::rank();

    int sub_n = ntasks / nprocs;
    int num_larger_procs = ntasks - nprocs * sub_n;
    if (myrank < num_larger_procs){
        sub_n = sub_n + 1;
        startid = 0 + myrank * sub_n;
    }
    else if (sub_n > 0){
        startid = 0 + num_larger_procs + myrank * sub_n;
    }
    else { // this process has only zero elements
        startid = -1;
        sub_n = 0;
    }
    endid = startid + sub_n - 1;
}


void abort(const std::string &info)
{
    int myrank = rank(GLOB_COMM);
    if(myrank == 0){
        printf("%s\n",info.c_str());
    }
    fflush(stdout);   // MPI_Abort does not flush, the message would be lost
    MPI_Abort(GLOB_COMM,1);
}

void abort_rank(int rank,const std::string &info)
{
    int myrank = mpi::rank(GLOB_COMM);
    if(myrank == rank){
        printf("%s\n",info.c_str());
    }
    fflush(stdout);   // MPI_Abort does not flush, the message would be lost
    MPI_Abort(GLOB_COMM,1);
}

void split(int nparts)
{
    int myrank = mpi::rank(GLOB_COMM);
    int color = myrank / nparts;
    int key = 0;
    MPI_Comm_split(GLOB_COMM,color,key,&GLOB_COMM);
}

void barrier_all()
{
    MPI_Barrier(MPI_COMM_WORLD);
}

void finalize()
{
    // free shared memory communicators if required
    if(NODE_COMM != MPI_COMM_NULL) {
        MPI_Comm_free(&NODE_COMM);
    }
    if(LEADER_COMM != MPI_COMM_NULL) {
        MPI_Comm_free(&LEADER_COMM);
    }

    // finalize MPI
    MPI_Finalize();
}

} // end mpi

} // end wavesem3d
