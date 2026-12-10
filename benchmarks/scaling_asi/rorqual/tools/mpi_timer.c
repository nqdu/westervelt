/*
 * mpi_timer.c -- a PMPI interposer that splits each rank's time-loop wall time
 * into "inside MPI" and "outside MPI" (compute, kernel launches, GPU syncs).
 * Diagnostic only: LD_PRELOAD it into xasi, nothing in the solver changes.
 *
 *   mpicc -O2 -shared -fPIC -o libmpi_timer.so mpi_timer.c
 *   mpirun -x LD_PRELOAD=$PWD/libmpi_timer.so ... xasi
 *
 * The window. MPI_Startall arms the persistent halo requests of PhysicsHalo,
 * a few times per time step. Every Startall takes a snapshot of the clock and
 * of the accumulated MPI times; the window runs from the snapshot at 2% of the
 * Startalls (which skips setup and the first steps, as collect.py skips the
 * warm-up) to the last one (which leaves out the final seismogram gather).
 * Rank 0 writes mpi_prof.txt ($MPI_TIMER_OUT), one line per rank:
 *
 *   rank t_loop t_mpi t_waitall n_waitall t_coll t_p2p t_compute n_steps_window
 *
 * t_loop    wall time in the window
 * t_mpi     all wrapped MPI time in the window
 * t_waitall halo waits (MPI_Waitall/Wait): transfer + waiting for a slower peer
 * t_coll    Allreduce/Reduce/Barrier/Bcast/Gather(v) (stability checks)
 * t_p2p     blocking Send/Recv (seismogram/snapshot output)
 * t_compute t_loop - t_mpi
 * n_startall Startalls in the window (proportional to the steps in it)
 *
 * MPI_TIMER_TRACE=1 also makes every rank write mpi_trace_<rank>.txt, one line
 * per Startall: "t wait" (clock and accumulated halo wait, both from MPI_Init's
 * first Startall). Consecutive lines give the compute between two exchanges,
 * so a phase or a single slow step on one rank shows up.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double t, wait, coll, p2p, nwait; } snap_t;

static double acc_wait = 0.0, acc_coll = 0.0, acc_p2p = 0.0, acc_nwait = 0.0;
static snap_t *snaps = NULL;
static size_t nsnap = 0, capsnap = 0;

int MPI_Startall(int count, MPI_Request reqs[])
{
    if (nsnap == capsnap) {
        capsnap = capsnap ? 2 * capsnap : 4096;
        snap_t *p = realloc(snaps, capsnap * sizeof(snap_t));
        if (!p) return PMPI_Startall(count, reqs);   /* keep running, lose resolution */
        snaps = p;
    }
    snaps[nsnap++] = (snap_t){PMPI_Wtime(), acc_wait, acc_coll, acc_p2p, acc_nwait};
    return PMPI_Startall(count, reqs);
}

#define TIMED(acc, call)                         \
    do {                                         \
        double t0_ = PMPI_Wtime();               \
        int rc_ = call;                          \
        acc += PMPI_Wtime() - t0_;               \
        return rc_;                              \
    } while (0)

int MPI_Waitall(int count, MPI_Request reqs[], MPI_Status st[])
{
    acc_nwait += 1.0;
    TIMED(acc_wait, PMPI_Waitall(count, reqs, st));
}

int MPI_Wait(MPI_Request *req, MPI_Status *st)
{
    acc_nwait += 1.0;
    TIMED(acc_wait, PMPI_Wait(req, st));
}

int MPI_Allreduce(const void *s, void *r, int n, MPI_Datatype d, MPI_Op op, MPI_Comm c)
{ TIMED(acc_coll, PMPI_Allreduce(s, r, n, d, op, c)); }

int MPI_Reduce(const void *s, void *r, int n, MPI_Datatype d, MPI_Op op, int root, MPI_Comm c)
{ TIMED(acc_coll, PMPI_Reduce(s, r, n, d, op, root, c)); }

int MPI_Barrier(MPI_Comm c)
{ TIMED(acc_coll, PMPI_Barrier(c)); }

int MPI_Bcast(void *b, int n, MPI_Datatype d, int root, MPI_Comm c)
{ TIMED(acc_coll, PMPI_Bcast(b, n, d, root, c)); }

int MPI_Gather(const void *s, int sn, MPI_Datatype sd, void *r, int rn, MPI_Datatype rd,
               int root, MPI_Comm c)
{ TIMED(acc_coll, PMPI_Gather(s, sn, sd, r, rn, rd, root, c)); }

int MPI_Gatherv(const void *s, int sn, MPI_Datatype sd, void *r, const int rn[],
                const int disp[], MPI_Datatype rd, int root, MPI_Comm c)
{ TIMED(acc_coll, PMPI_Gatherv(s, sn, sd, r, rn, disp, rd, root, c)); }

int MPI_Send(const void *b, int n, MPI_Datatype d, int dst, int tag, MPI_Comm c)
{ TIMED(acc_p2p, PMPI_Send(b, n, d, dst, tag, c)); }

int MPI_Recv(void *b, int n, MPI_Datatype d, int src, int tag, MPI_Comm c, MPI_Status *st)
{ TIMED(acc_p2p, PMPI_Recv(b, n, d, src, tag, c, st)); }

int MPI_Finalize(void)
{
    int rank, size;
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    PMPI_Comm_size(MPI_COMM_WORLD, &size);

    double mine[9] = {0};
    if (nsnap >= 2) {
        size_t i0 = nsnap / 50, i1 = nsnap - 1;
        if (i0 >= i1) i0 = 0;
        const snap_t *a = &snaps[i0], *b = &snaps[i1];
        double t_loop = b->t - a->t;
        double w = b->wait - a->wait, c = b->coll - a->coll, p = b->p2p - a->p2p;
        double t_mpi = w + c + p;
        mine[0] = t_loop; mine[1] = t_mpi; mine[2] = w; mine[3] = b->nwait - a->nwait;
        mine[4] = c; mine[5] = p; mine[6] = t_loop - t_mpi; mine[7] = (double)(i1 - i0);
    }
    /* rank with no halo (np = 1): no Startall, report nothing but the rank */
    double *all = NULL;
    if (rank == 0) all = malloc(sizeof(double) * 9 * (size_t)size);
    PMPI_Gather(mine, 9, MPI_DOUBLE, all, 9, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0 && all) {
        const char *path = getenv("MPI_TIMER_OUT");
        FILE *f = fopen(path ? path : "mpi_prof.txt", "w");
        if (f) {
            fprintf(f, "# rank t_loop t_mpi t_waitall n_waitall t_coll t_p2p t_compute n_startall\n");
            for (int r = 0; r < size; ++r) {
                const double *v = all + 9 * r;
                fprintf(f, "%d %.6f %.6f %.6f %.0f %.6f %.6f %.6f %.0f\n",
                        r, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            }
            fclose(f);
        }
    }
    free(all);

    const char *tr = getenv("MPI_TIMER_TRACE");
    if (tr && *tr && *tr != '0' && nsnap > 0) {
        char name[64];
        snprintf(name, sizeof name, "mpi_trace_%d.txt", rank);
        FILE *f = fopen(name, "w");
        if (f) {
            for (size_t i = 0; i < nsnap; ++i)
                fprintf(f, "%.9f %.9f\n", snaps[i].t - snaps[0].t, snaps[i].wait - snaps[0].wait);
            fclose(f);
        }
    }
    free(snaps);
    return PMPI_Finalize();
}
