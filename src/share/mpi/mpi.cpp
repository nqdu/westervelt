#include "share/mpi/mpi.hpp"
#include "constants.hpp"
#include <cmath>

namespace WaveSem3D {

namespace mpi {

// MPI global and subCommunicator
MPI_Comm GLOB_COMM = MPI_COMM_NULL;
MPI_Comm NODE_COMM = MPI_COMM_NULL, LEADER_COMM = MPI_COMM_NULL;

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

void bcast(std::string &str,int root, MPI_Comm comm)
{
    std::vector<char> vchar;
    int myrank = mpi::rank(comm);
    if(myrank == root){
        vchar = std::vector<char>(str.begin(),str.end());
    }

    // bcast size to other procs
    int size = (int) vchar.size();
    mpi:: bcast(&size,1,root,comm);
    if(myrank != root){
        vchar.resize(size);
    }

    // bcast string data
    mpi:: bcast(vchar,root,comm);

    // receive
    if(myrank != root){
        str = std::string(vchar.begin(),vchar.end());
    }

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
    MPI_Abort(GLOB_COMM,1);
}

void abort_rank(int rank,const std::string &info)
{
    int myrank = mpi::rank(GLOB_COMM);
    if(myrank == rank){
        printf("%s\n",info.c_str());
    }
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