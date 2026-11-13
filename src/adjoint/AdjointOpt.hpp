#ifndef _WSEM_ADJOINT_OPT_HPP_
#define _WSEM_ADJOINT_OPT_HPP_

#include "adjoint/PhysicsKernel.hpp"
#include "mesh/Mesh.hpp"
#include "mesh/SeisOBS.hpp"
#include "database/database.hpp"
#include "solver/utils/config.hpp"

#include <memory>
#include <vector>

namespace WaveSem3D
{

class ElasticSolver;
class AcousticSolver;
class ASISolver;
class TASISolver;
class GASISolver;
class WesterveltSolver;

/**
 * @brief which kernels a solver's adjoint run accumulates
 *
 * One specialisation per supported solver; collect() appends the kernels of each
 * physics the solver contains (a coupled solver's parts each bring their own), then the
 * interface kernels when adjoint.boundary_kernels is on. A solver without a
 * specialisation cannot run an adjoint.
 */
template<class Solver>
struct AdjointTraits {
    static_assert(sizeof(Solver) == 0, "no adjoint kernels for this solver");
};

template<> struct AdjointTraits<ElasticSolver> {
    static void collect(ElasticSolver &b, ElasticSolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

template<> struct AdjointTraits<AcousticSolver> {
    static void collect(AcousticSolver &b, AcousticSolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

template<> struct AdjointTraits<ASISolver> {
    static void collect(ASISolver &b, ASISolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

template<> struct AdjointTraits<TASISolver> {
    static void collect(TASISolver &b, TASISolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

// GASI: rho, kappa (both), mu; the density kernels hold the reference fields
// fixed (.claude/plans/gasi-adjoint.md, stage 3)
template<> struct AdjointTraits<GASISolver> {
    static void collect(GASISolver &b, GASISolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

// Westervelt (Westervelt.pdf (57)-(66)): ln(rho), ln(kappa0), beta of a lossless
// fluid; connects the 'A' run to the reconstruction for the mass (60)
template<> struct AdjointTraits<WesterveltSolver> {
    static void collect(WesterveltSolver &b, WesterveltSolver &a, const Mesh &mesh,
                        const MaterialDatabase &matdb, const SolverConfig &param,
                        std::vector<std::unique_ptr<PhysicsKernel>> &out);
};

/**
 * @brief whether AdjointOpt steps the reconstruction before the adjoint solver
 *
 * false (every solver but one): 'A' then 'C' within a step, as it always was. The
 * two are independent there, so the order changes nothing. true for a solver whose
 * 'A' step reads the reconstructed forward field of the same sample (the Westervelt
 * mass (60)); only valid where the reconstruction does not step back (no backward
 * save mode, which that solver refuses).
 */
template<class Solver>
struct AdjointStepOrder {
    static constexpr bool reconstruction_first = false;
};
template<> struct AdjointStepOrder<WesterveltSolver> {
    static constexpr bool reconstruction_first = true;
};

/**
 * @brief the adjoint run of any supported solver: sensitivity kernels from a
 *        reconstruction solver ('C') and an adjoint solver ('A') stepped together
 *
 * sol_b rebuilds the forward field the forward run saved (adjoint.save_state), walking
 * it back in time; sol_a runs the adjoint field driven by the adjoint sources in
 * OUTPUT_FILES. After step it the adjoint field stands for forward sample nt-1-it.
 * The kernels of AdjointTraits<Solver> are accumulated at every step where the forward
 * field of that sample is available, and written to IO::KERNEL_FILE by finalize().
 *
 *     AdjointOpt<ElasticSolver> adj;
 *     adj.build(&mesh, &matdb, param, seisobs);
 *     adj.initialize();
 *     adj.run();
 *     adj.finalize();
 *
 * Memory: two full solvers are resident, about twice a forward run.
 */
template<class Solver>
class AdjointOpt
{
    // instantiates AdjointTraits<Solver>, so an unsupported solver fails here with
    // the message of the primary template
    static_assert(sizeof(AdjointTraits<Solver>) > 0, "unsupported solver");

public:
    AdjointOpt();
    ~AdjointOpt();

    void build(const Mesh *mesh_in, const MaterialDatabase *matdb_in,
               const SolverConfig &param_in, const SeisOBS &seisobs);

    // set the simulation types, initialize both solvers, collect and allocate the kernels
    void initialize();

    // the time loop
    void run();

    // finish the kernels, write IO::KERNEL_FILE, finalize both solvers
    void finalize();

    std::unique_ptr<Solver> sol_b; // SIMU_TYPE 'C', the forward field rebuilt
    std::unique_ptr<Solver> sol_a; // SIMU_TYPE 'A', the adjoint field

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *matdb_ = nullptr;
    const SolverConfig *param_ = nullptr;
    std::vector<std::unique_ptr<PhysicsKernel>> kernels_;
};

} // namespace WaveSem3D

#endif // _WSEM_ADJOINT_OPT_HPP_
