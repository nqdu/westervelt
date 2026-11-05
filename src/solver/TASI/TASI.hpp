#ifndef _WSEM_TASI_SOLVER_H
#define _WSEM_TASI_SOLVER_H

#include "solver/spmat/spmat.hpp"
#include "solver/spmat/preconditioner.hpp"
#include "mesh/Mesh.hpp"
#include "database/database.hpp"
#include "mesh/SeisOBS.hpp"
#include "solver/utils/PhysicsHalo.hpp"
#include "solver/utils/config.hpp"
#include "solver/timescheme/TimeScheme.hpp"
#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/elastic/ElasticSolver.hpp"
#include "solver/heat/HeatSolver.hpp"

#include <memory>
#include <string>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief Diagonal block A_uu = a0*M_uu + K_uu of heat.pdf (32).
 *
 * Calls the elastic force kernels directly on the vector handed to Adotx, the
 * same way SpMatOpHeat calls the conduction kernel, rather than going through
 * ElasticSolver::compute_forces -- which reads the solver's own `displ` member
 * and would need the state swapped underneath it on every Krylov iteration.
 *
 * SCOPE, and it is a real restriction rather than an oversight: this covers the
 * REGULAR elements with the LINEAR ELASTIC law only. The PML and viscoelastic
 * force kernels are STATEFUL -- compute_pml_force_el advances the memory tensor
 * M, and ViscoElastic advances the anelastic strain, as they form the stress.
 * A Krylov solver applies its operator many times per step with arbitrary
 * vectors, so calling either from Adotx would march those memory variables once
 * per iteration on Krylov noise. The constructor refuses a material with
 * attenuation for that reason; a PML region simply contributes nothing here and
 * must be excluded by the element range the caller passes.
 */
class SpMatOpElasticBlock : public SpMatOpBase
{
public:
    /**
     * @param mesh        mesh, for jacodet/jacomat
     * @param mat         solid material; must not have ATTENUATION set
     * @param conn        SOLVER-local connectivity, shape(nspec, N)
     * @param rmass       lumped mass, shape(ndof, NDIM) -- the mass, not its inverse
     * @param elem_offset ielem = ispec + elem_offset
     * @param nspec_mpi   regular elements on the MPI boundary, processed first
     * @param nspec_inner regular elements in the interior
     * @param a0          Newmark constant of heat.pdf (27)
     * @param halo        halo for assembling y across ranks, and for counting
     *                    the ranks that share each dof; may be null
     */
    SpMatOpElasticBlock(const Mesh *mesh, const MaterialSolid *mat,
                        View<const int,2> conn, View<const Real,2> rmass,
                        int elem_offset, int nspec_mpi, int nspec_inner,
                        Real a0, PhysicsHalo *halo);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

private:
    const Mesh *mesh_;
    const MaterialSolid *mat_;
    View<const int,2> conn_;
    View<const Real,2> rmass_;
    int elem_offset_, nspec_mpi_, nspec_inner_;
    Real a0_;
    PhysicsHalo *halo_ = nullptr;

    MemoryPool pool_;
    mutable View<Real,3> strain_;   //!< shape(nspec, 6, N), rebuilt every apply
    mutable View<Real,2> mass_ws_;  //!< shape(ndof, NDIM)
};

/**
 * @brief Diagonal block A_chichi = a0*M_chichi + K_chichi of heat.pdf (32).
 *
 * The acoustic counterpart of SpMatOpElasticBlock, with the same scope and the
 * same reasoning: regular elements only, and no attenuation memory variables.
 */
class SpMatOpAcousticBlock : public SpMatOpBase
{
public:
    /**
     * @param rmass lumped mass, shape(ndof) -- the mass, not its inverse
     */
    SpMatOpAcousticBlock(const Mesh *mesh, const MaterialFluid *mat,
                         View<const int,2> conn, View<const Real,1> rmass,
                         int elem_offset, int nspec_mpi, int nspec_inner,
                         Real a0, PhysicsHalo *halo);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

private:
    const Mesh *mesh_;
    const MaterialFluid *mat_;
    View<const int,2> conn_;
    View<const Real,1> rmass_;
    int elem_offset_, nspec_mpi_, nspec_inner_;
    Real a0_;
    PhysicsHalo *halo_ = nullptr;

    MemoryPool pool_;
    mutable View<Real,3> displ_;    //!< shape(nspec, NDIM, N), gradient of chi
    mutable View<Real,1> mass_ws_;  //!< shape(ndof)
};

/**
 * @brief Diagonal block A_thetatheta = b0*C_thetatheta + K_thetatheta of heat.pdf (32).
 *
 * The thermal counterpart of the two blocks above. SpMatOpHeat already forms
 * C + dt/2 K, which is (dt/2) times this one -- but a diagonal block of a
 * monolithic system cannot be rescaled freely, since only the relative size of
 * the three blocks makes the assembled matrix the one heat.pdf (29) writes. So
 * this block carries b0 explicitly and shares the assembly itself through
 * accumulate_heat_stiffness().
 *
 * Unlike the mechanical blocks this one has no attenuation to refuse and no PML
 * to exclude: conduction has neither. It runs over whichever mechanical regions
 * `enable_phys` selects, exactly as the heat solver does.
 */
class SpMatOpHeatBlock : public SpMatOpBase
{
public:
    /**
     * @param mesh        mesh
     * @param db          material database, for the conductivity
     * @param enable_phys regions the heat operator acts on, shape(MaterialType::SIZE)
     * @param rmass       lumped heat capacity C_thetatheta, shape(ndof)
     * @param b0          Crank-Nicolson constant of heat.pdf (28)
     * @param halo        halo for assembling y across ranks; may be null
     *
     * Constrained dofs are not handled here: the monolithic operator and
     * SpMatOpConstrainedBlock impose them, see SpMatOpTASI.
     */
    SpMatOpHeatBlock(const Mesh *mesh, const MaterialDatabase *db,
                     const uint8_t *enable_phys, View<const Real,1> rmass,
                     Real b0, PhysicsHalo *halo);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

private:
    const Mesh *mesh_;
    const MaterialDatabase *db_;
    const uint8_t *enable_phys_;
    View<const Real,1> rmass_;
    Real b0_;
    PhysicsHalo *halo_ = nullptr;

    MemoryPool pool_;
    mutable View<Real,1> mass_ws_;  //!< shape(ndof)
};

/**
 * @brief A diagonal block with its constrained dofs eliminated symmetrically,
 *        P*A*P + (I - P), for the block-Jacobi preconditioner.
 *
 * P zeroes the dofs the BCManager constrains, fixed and Dirichlet alike
 * (BCManager::constrained_bc_nodes). The constrained rows become identity
 * rows and the constrained columns drop out, so the block stays symmetric and
 * its inner CG solve stays exact for ANY right-hand side -- which matters,
 * because block-Jacobi hands it Krylov residuals whose constrained entries are
 * not zero. Row identity alone would not be symmetric there.
 *
 * It is the monolithic operator's block up to the constrained COLUMNS, which the
 * monolithic operator keeps (see SpMatOpTASI). Dropping them only makes the
 * preconditioner approximate, never the solve.
 */
class SpMatOpConstrainedBlock : public SpMatOpBase
{
public:
    /**
     * @param inner  the unconstrained block; not owned
     * @param bc     its field's boundary conditions; not owned
     * @param ncomp  components per dof (NDIM for the solid, 1 otherwise)
     */
    SpMatOpConstrainedBlock(const SpMatOpBase *inner, BCManager *bc, int ncomp);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

private:
    const SpMatOpBase *inner_;
    BCManager *bc_;
    int ncomp_;
    mutable View<Real,1> xp_;   //!< P*x, shape(ncols)
};

/**
 * @brief Everything the TASI coupling blocks need, gathered in one place.
 *
 * The monolithic operator is assembled from the coupling kernels plus three
 * diagonal blocks it does not own, so it never needs to see the elastic,
 * acoustic or heat solver. That keeps it testable against synthetic blocks and
 * lets the real blocks arrive independently.
 *
 * The coupling coefficients are not precomputed: the views below are the
 * material arrays themselves, and the kernels form gamma = 3*kappa*alpha of
 * heat.pdf (5) at each point. An empty alpha_T switches every thermal term off
 * (Q_uchi, which carries no alpha, stays), so a solid-only thermoelastic problem
 * is expressed by leaving the fluid members unset rather than by a flag.
 *
 * Element ranges follow the force kernels: ispec is material-local and
 * ielem = ispec + offset indexes the mesh arrays.
 */
struct TASICouplingData {
    const Mesh *mesh = nullptr;

    /**
     * How many of each region's elements touch the MPI boundary. Those are
     * processed FIRST so the halo exchange of their contribution overlaps the
     * interior assembly, exactly as the force kernels and the diagonal blocks
     * split their work. They must be the leading elements of the range, which
     * is how the mesh orders a batch when there is no absorbing layer.
     *
     * 0 -- the default -- means "do not split": everything is interior, the
     * exchange simply happens with nothing to overlap. That is the right answer
     * on one rank and for a test that hands over a synthetic region.
     */
    //! MaterialHeat::xalpha_T, shape(nelmnts, N): mesh-indexed, unlike the
    //! material arrays below, because the heat model spans every element
    View<const Real,2> alpha_T;

    // --- solid volume, C_utheta ------------------------------------------------
    View<const Real,2> kappa_solid;      //!< MaterialSolid::xkappa, shape(nspec_s, N)
    int solid_start = 0, solid_count = 0, solid_offset = 0;
    int solid_count_mpi = 0;

    // --- fluid volume, C_chitheta and C_thetachi; kappa_fluid also Q_theta_u ---
    View<const Real,2> kappa_fluid;      //!< MaterialFluid::xkappa, shape(nspec_f, N)
    View<const Real,2> rho_fluid;        //!< MaterialFluid::xrho, shape(nspec_f, N)
    int fluid_start = 0, fluid_count = 0, fluid_offset = 0;
    int fluid_count_mpi = 0;

    // --- interface, Q_uchi and Q_theta_u --------------------------------------
    /**
     * The fluid-solid interface Gamma_I is the mesh's "acoustic_elastic" coupling
     * surface -- the only one this operator can use, so it is not a parameter.
     * The terms are active exactly when the mesh carries that surface, which
     * mirrors how ASISolver reaches for it. The face geometry is never copied
     * here: the mesher owns it, and a second copy could only drift.
     *
     * Two things follow from how MeshParams::get_coupling_surfaces() builds it,
     * and both are relied on below:
     *
     *  - It names surfaces phy_names[i1] + "_" + phy_names[i2] with i1 <= i2,
     *    and PHYSICS_NAMES is {acoustic, elastic, poroelastic}. So on this
     *    surface material a (side 1) is ALWAYS the fluid and material b (side 2)
     *    ALWAYS the solid -- the pairing cannot come out the other way round.
     *  - The normal is computed from side 1 (compute_jacobianSF is handed
     *    face_ielem1/gll_nodes1), so it points out of the fluid and into the
     *    solid. That is exactly the n of heat.pdf section 2, so the coupling
     *    terms take the mesh normal unmodified. There is deliberately no sign
     *    knob here: with the surface pinned, the orientation is a fact about the
     *    mesher rather than something a caller could get right or wrong.
     */
    static constexpr const char *COUPLING_SURFACE = "acoustic_elastic";

    // --- dof numbering --------------------------------------------------------
    /**
     * Each field's own connectivity, element -> that field's dof: the solvers'
     * `conn` members. conn_el and conn_ac cover their region and are indexed by
     * its ispec; conn_theta covers the whole mesh and is indexed by ielem.
     *
     * On the interface every field is therefore read through its own side of a
     * face pair: X through side 1 (the fluid element) and conn_ac, U through
     * side 2 (the solid element) and conn_el, and Theta through side 1 and
     * conn_theta -- side 1 because Q_theta_u's gamma_f is read there too.
     */
    View<const int,2> conn_el, conn_ac, conn_theta;

    // --- MPI assembly ---------------------------------------------------------
    /**
     * Halos for the three rows, or null for a single-rank run.
     *
     * The diagonal blocks assemble their own output, but the coupling terms are
     * added AFTER that, so on more than one rank they would be left with a
     * partial sum at every shared dof. When any of these is set, Adotx()
     * accumulates the coupling terms into a scratch vector, assembles that, and
     * only then adds it to y -- which keeps the blocks' own assembly from being
     * applied twice to the mass term they fold in.
     */
    PhysicsHalo *halo_el = nullptr, *halo_ac = nullptr, *halo_theta = nullptr;

    // --- constrained dofs -----------------------------------------------------
    /**
     * Boundary conditions of the three fields, or null for none. Every dof they
     * constrain (fixed or Dirichlet) becomes an identity row of the monolithic
     * operator, y_c = x_c, imposed after the coupling terms; the columns are
     * kept. A right-hand side holding the prescribed value at c (0 or g) then
     * yields exactly x_c = g, and the free rows see that value through the kept
     * columns, so no lifting is needed. The preconditioner uses the symmetric
     * form instead, see SpMatOpConstrainedBlock.
     */
    BCManager *bc_el = nullptr, *bc_ac = nullptr, *bc_theta = nullptr;
};

/**
 * @brief The fully discrete monolithic TASI operator of heat.pdf (29).
 *
 * Applies
 *
 *     [ A_uu              a0 Q_uchi         -C_utheta      ] [U]
 *     [ -Q_uchi^T         A_chichi           C_chitheta    ] [X]
 *     [ a1(T0 C_utheta^T - Q_theta_u)  -a1 C_thetachi  A_tt] [Theta]
 *
 * with the diagonal blocks
 *     A_uu = a0 M_uu + K_uu, A_chichi = a0 M_chichi + K_chichi,
 *     A_tt = b0 C_thetatheta + K_thetatheta
 * supplied by the caller (heat.pdf 32) -- they are the same three operators
 * BlockJacobiPrec preconditions with, so building them once serves both.
 *
 * a0 and a1 are the Newmark-beta constants of heat.pdf (27) and b0 the
 * Crank-Nicolson constant of (28); b0 is folded into A_tt by whoever builds it.
 *
 * The monolithic vector is laid out [U; X; Theta], with U component-fastest, so
 * the block offsets are ndof_el*NDIM and then ndof_ac. The blocks are NOT owned.
 *
 * The operator is non-symmetric by construction -- Q_uchi appears with opposite
 * signs above and below the diagonal, and the thermal row carries factors the
 * displacement row does not -- which is why heat.pdf reaches for GMRES rather
 * than CG.
 */
class SpMatOpTASI : public SpMatOpBase
{
public:
    /**
     * @param Auu  solid block, size ndof_el*NDIM; not owned
     * @param Axx  fluid block, size ndof_ac; not owned, may be null for a
     *             solid-only problem, in which case the X block is absent
     * @param Att  thermal block, size ndof_theta; not owned
     * @param data coupling geometry and coefficients
     * @param a0   Newmark constant of heat.pdf (27)
     * @param a1   Newmark constant of heat.pdf (27)
     * @param T0   reference temperature
     */
    SpMatOpTASI(SpMatOpBase *Auu, SpMatOpBase *Axx, SpMatOpBase *Att,
                TASICouplingData data, Real a0, Real a1, Real T0);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

    /** @brief start of each block in the monolithic vector */
    int64_t offset_u() const { return 0; }
    int64_t offset_x() const { return nu_; }
    int64_t offset_t() const { return nu_ + nx_; }

    int64_t size_u() const { return nu_; }
    int64_t size_x() const { return nx_; }
    int64_t size_t() const { return nt_; }

    /**
     * @brief the three diagonal blocks, in monolithic order, for BlockJacobiPrec
     *
     * With their constrained dofs eliminated symmetrically when the field has
     * boundary conditions, see SpMatOpConstrainedBlock.
     */
    std::vector<SpMatOpBase*> diagonal_blocks() const;

private:
    SpMatOpBase *Auu_, *Axx_, *Att_;
    std::unique_ptr<SpMatOpConstrainedBlock> Puu_, Pxx_, Ptt_;   // null without bcs
    TASICouplingData data_;
    Real a0_, a1_, T0_;
    int64_t nu_ = 0, nx_ = 0, nt_ = 0;

    // resolved once in the constructor from mesh->coupling_surfaces; null when
    // the interface terms are off
    const CouplingFaces *faces_ = nullptr;

    bool has_thermal_() const { return data_.alpha_T.extent(0) > 0; }
    bool has_solid_() const { return data_.solid_count > 0 && has_thermal_(); }
    bool has_fluid_() const { return data_.fluid_count > 0 && has_thermal_(); }
    bool has_interface_() const { return faces_ != nullptr && faces_->nfaces > 0; }

    // Scratch for the coupling terms when they have to be assembled across
    // ranks; empty (and unused) on a single rank. See TASICouplingData::halo_el.
    bool needs_assembly_ = false;
    MemoryPool pool_;
    mutable View<Real,1> coupl_ws_;

    /**
     * @brief accumulate the off-diagonal coupling terms for one element batch
     *
     * batch 0 is the MPI-boundary elements plus EVERY interface face; batch 1 is
     * the interior. The faces belong to batch 0 because a face contribution can
     * land on a shared dof, and the exchange that follows batch 0 is the only
     * one that will carry it.
     */
    void couple_(int batch,
                 View<const Real,2> xu2, View<const Real,1> xx,
                 View<const Real,1> xt,
                 View<Real,2> cu2, View<Real,1> cx, View<Real,1> ct) const;

    // start the halo exchange of the three rows of `v`, and finish it
    void exchange_send_(View<Real,1> v) const;
    void exchange_recv_(View<Real,1> v) const;
};

/**
 * @brief Thermo-Acoustic-Solid Interaction (TASI) solver, docs/theory/heat.pdf
 *
 * The thermal counterpart of ASISolver, and deliberately the same shape: it owns
 * the sub-solvers, delegates sources, receivers, seismograms and snapshots to
 * them, and exposes the same external API, so a driver written against one reads
 * like a driver written against the other.
 *
 * Where it differs is the time step. ASISolver advances the two wavefields
 * EXPLICITLY and exchanges tractions once per step; here the three fields are
 * solved TOGETHER, because heat.pdf's coupling is stiff -- conduction has no CFL
 * that resembles the elastic one, and the thermoelastic terms tie the two
 * together. Each step therefore assembles the monolithic matrix of heat.pdf (29)
 * as SpMatOpTASI, builds the effective loads of (30), and solves with
 * block-Jacobi preconditioned GMRES (31)-(33). The sub-solvers' own
 * iterate_time() is never called: their wavefield arrays ARE the state vector,
 * and this class writes them.
 *
 * The fluid is optional. With no acoustic region the X block is absent and the
 * system is the two-field thermoelastic one; with a fluid region the mesh's
 * "acoustic_elastic" surface supplies Gamma_I and the interface terms of (25)
 * switch on by themselves.
 *
 * RESTRICTIONS, all of them checked in build() rather than left to go wrong
 * quietly: no PML or sponge layer, and no attenuation -- those force kernels are
 * stateful, so they cannot live inside a Krylov operator (see
 * SpMatOpElasticBlock) -- and simulation.time_scheme must be "NewmarkImplicit".
 */
class TASISolver
{
public:

    // simulation type, 'F' forward, 'A' adjoint ('C' is not supported here); set before initialize()
    char SIMU_TYPE = 'F';

    // configs, owned by the caller and shared by every solver of the run
    const SolverConfig *param_ = nullptr;

    // dimensionless time step and source time origin, taken from the sub-solvers
    Real dt_ = 0, t0_ = 0;

    // sub-solvers. The solid and the temperature are always present; the fluid
    // only when the mesh has an acoustic region.
    std::unique_ptr<ElasticSolver> elsol;
    std::unique_ptr<AcousticSolver> acsol;
    std::unique_ptr<HeatSolver> htsol;

    // Newmark parameters, heat.pdf (27). The average-acceleration choice is
    // unconditionally stable for linear dynamics, which is the point of going
    // implicit; changing them is possible but not exposed through config.yaml.
    Real newmark_beta = 0.25, newmark_gamma = 0.5;

    // GMRES controls for the monolithic solve, and for the inner block solves of
    // the preconditioner
    Real gmres_rtol = 1e-6;
    int gmres_maxiter = 500, gmres_restart = 40;
    Real prec_rtol = 1e-4;
    int prec_maxiter = 300;

    // GMRES iterations taken by the last step, and the running total. The
    // monolithic solve is the whole cost of a step, so this is what to watch
    // when a run feels slow.
    int gmres_iters_last = 0;
    long gmres_iters_total = 0;

public:

    TASISolver() = default;

    TASISolver(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in);

    void build(
        const Mesh *mesh_in,
        const MaterialDatabase *matdb_in,
        const SolverConfig &param_in);

    void setup_sources_receivers(const SeisOBS &system) {
        elsol->setup_sources_receivers(system);
        htsol->setup_sources_receivers(system);
        if(acsol) acsol->setup_sources_receivers(system);
        t0_ = elsol->t0_;
    }

    void initialize();

    void finalize();
    void check_simu_parameters(); // check simulation parameters

    //IO
    void write_snapshot(int it);
    void sync_snapshot();

    /// true when any configured snapshot field needs the elastic strain
    bool strain_requested_() const;
    void write_seismograms(int it) const;

    // compute seismograms on stations
    void compute_seismograms(int it);

    void forward_simulation(); // forward simulation
    void iterate_time(int it,bool interp_seismograms = false); // one time step

    // the monolithic operator, for a driver that wants to inspect it
    const SpMatOpTASI *spmat() const { return spmat_ptr_.get(); }

private:
    const Mesh *mesh_ = nullptr;
    const MaterialDatabase *mat_db_ = nullptr;
    const MaterialSolid *mat_solid_ = nullptr;
    const MaterialFluid *mat_fluid_ = nullptr;
    const MaterialHeat *mat_heat_ = nullptr;

    // Solid and fluid element ranges: how many elements, the mesh offset they
    // start at, and how many of them touch the MPI boundary (those come first,
    // so the coupling terms can overlap their exchange with the interior).
    int nspec_el_ = 0, offset_el_ = 0, nspec_el_mpi_ = 0;
    int nspec_ac_ = 0, offset_ac_ = 0, nspec_ac_mpi_ = 0;

    // The time schemes, used for their CONSTANTS and update rules rather than
    // their storage: the state lives in the sub-solvers, so set_params()
    // allocates nothing. nk_ drives both U and X -- heat.pdf (26) applies to
    // each unchanged -- and cn_ drives Theta.
    NewmarkTimeImplicit nk_;
    CrankNicolsonScheme cn_;

    Real T0_ = 0;

    // Lumped mass matrices, the ones heat.pdf (30) multiplies the history by.
    // Built here rather than taken from the sub-solvers because those store the
    // INVERSE (and, with attenuation or injection, a modified mass); the same
    // arrays are handed to the diagonal blocks, so the operator and the load
    // cannot disagree about M.
    View<Real,2> mass_u_;   //!< shape(ndof_el, NDIM)
    View<Real,1> mass_x_;   //!< shape(ndof_ac)

    // operator, preconditioner and the diagonal blocks they share
    std::unique_ptr<SpMatOpElasticBlock> block_u_;
    std::unique_ptr<SpMatOpAcousticBlock> block_x_;
    std::unique_ptr<SpMatOpHeatBlock> block_t_;
    std::unique_ptr<SpMatOpTASI> spmat_ptr_;
    std::unique_ptr<BlockJacobiPrec> prec_ptr_;

    // Monolithic work vectors, [U; X; Theta]. `rhs_` is the effective load of
    // heat.pdf (30), rebuilt by assemble_rhs_() every step; `bar_` and `hat_` hold
    // the two Newmark history combinations (a1,a4,a5) and (a0,a2,a3) that several
    // terms share.
    View<Real,1> rhs_, sol_, bar_, hat_;

    // temperature rate, the Theta. of heat.pdf (28). The other two rates live in
    // the sub-solvers (veloc/accel, dchi/ddchi); the heat solver has no rate of
    // its own, because neither of its own schemes needs one.
    View<Real,1> theta_dot_;

    MemoryPool pool_;

    // functions
    void build_masses_();          //!< the lumped M_uu and M_chichi
    void build_operator_();        //!< blocks, monolithic operator, preconditioner
    void assemble_rhs_(Real t);    //!< the effective load vectors of heat.pdf (30)
    void apply_constraints_(View<Real,1> v); //!< prescribed values at the constrained dofs of all three fields
    void apply_state_constraints_();         //!< fixed/Dirichlet on u/v/a, chi/dchi/ddchi, theta/theta.
    void gather_state_(View<Real,1> v) const;  //!< sub-solver fields -> [U; X; Theta]
    void scatter_state_(View<const Real,1> v); //!< [U; X; Theta] -> sub-solver fields
};

} // namespace WaveSem3D

#endif
