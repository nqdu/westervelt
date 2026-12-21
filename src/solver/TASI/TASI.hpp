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
#include "share/io/WavefieldIO.hpp"
#include "share/io/IO.hpp"

#include <memory>
#include <string>
#include <vector>

namespace WaveSem3D
{

/**
 * @brief Diagonal block A_uu = a0*M_uu + K_uu of heat.pdf (43), divided by q.
 *
 * Calls the elastic force kernels directly on the vector handed to Adotx, the
 * same way SpMatOpHeat calls the conduction kernel, rather than going through
 * ElasticSolver::compute_forces -- which reads the solver's own `displ` member
 * and would need the state swapped underneath it on every Krylov iteration.
 *
 * SCOPE, and it is a real restriction rather than an oversight: this covers the
 * REGULAR elements with the LINEAR ELASTIC law only. The PML and viscoelastic
 * force kernels are STATEFUL -- compute_pml_internal_force_from_strain_el advances the memory tensor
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
     * @param a0          1/q = 1/(beta dt^2), heat.pdf (41)
     * @param halo        halo for assembling y across ranks, and for counting
     *                    the ranks that share each dof; may be null
     */
    SpMatOpElasticBlock(const Mesh *mesh, const MaterialSolid *mat,
                        View<const int,2> conn, View<const Real,2> rmass,
                        int elem_offset, int nspec_mpi, int nspec_inner,
                        Real a0, PhysicsHalo *halo);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

    //! y = K x alone, assembled: never obtained from Adotx by subtracting the mass
    //! term, which would cancel most digits at a small time step
    void apply_stiffness(View<const Real,1> x, View<Real,1> y) const;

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
 * @brief Diagonal block A_chichi = a0*M_chichi + K_chichi of heat.pdf (43), divided by q.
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

    //! y = K x alone, assembled: never obtained from Adotx by subtracting the mass
    //! term, which would cancel most digits at a small time step
    void apply_stiffness(View<const Real,1> x, View<Real,1> y) const;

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
 * @brief Diagonal block A_thetatheta = b0*C_thetatheta + K_thetatheta of heat.pdf (43), times b0.
 *
 * The thermal counterpart of the two blocks above. SpMatOpHeat already forms
 * C + dt/2 K, which is (dt/2) times this one -- but a diagonal block of a
 * monolithic system cannot be rescaled freely, since only the relative size of
 * the three blocks makes the assembled matrix the one heat.pdf (43) writes. So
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
     * @param b0          2/dt, the factor of the thermal row
     * @param halo        halo for assembling y across ranks; may be null
     *
     * Constrained dofs are not handled here: the monolithic operator and
     * SpMatOpConstrainedBlock impose them, see SpMatOpTASI.
     */
    SpMatOpHeatBlock(const Mesh *mesh, const MaterialDatabase *db,
                     const uint8_t *enable_phys, View<const Real,1> rmass,
                     Real b0, PhysicsHalo *halo);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

    //! y = K x alone, assembled: never obtained from Adotx by subtracting the mass
    //! term, which would cancel most digits at a small time step
    void apply_stiffness(View<const Real,1> x, View<Real,1> y) const;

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
 * heat.pdf (5) at each point (in the fluid only b = gamma/kappa = 3*alpha enters,
 * so no fluid material array is needed). An empty alpha_T switches every thermal
 * term off (Q, which carries no alpha, stays), so a solid-only thermoelastic
 * problem is expressed by leaving the fluid members unset rather than by a flag.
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

    // --- fluid volume, Bf and D = T0 Bf^T (both weighted by 3*alpha only) ------
    int fluid_start = 0, fluid_count = 0, fluid_offset = 0;
    int fluid_count_mpi = 0;

    // --- interface, Q ------------------------------------------------------------
    /**
     * The fluid-solid interface Gamma_I is the mesh's "fluid_solid" coupling
     * surface -- the only one this operator can use, so it is not a parameter.
     * The terms are active exactly when the mesh carries that surface, which
     * mirrors how ASISolver reaches for it. The face geometry is never copied
     * here: the mesher owns it, and a second copy could only drift.
     *
     * Two things follow from how MeshParams::get_coupling_surfaces() builds it,
     * and both are relied on below:
     *
     *  - It names surfaces IO::coupling_surface_name(i1, i2) with i1 <= i2,
     *    and MaterialType orders FLUID before SOLID. So on this
     *    surface material a (side 1) is ALWAYS the fluid and material b (side 2)
     *    ALWAYS the solid -- the pairing cannot come out the other way round.
     *  - The normal is computed from side 1 (compute_jacobianSF is handed
     *    face_ielem1/gll_nodes1), so it points out of the fluid and into the
     *    solid. That is exactly the n of heat.pdf section 2, so the coupling
     *    terms take the mesh normal unmodified. There is deliberately no sign
     *    knob here: with the surface pinned, the orientation is a fact about the
     *    mesher rather than something a caller could get right or wrong.
     */
    static const std::string &coupling_surface() { return IO::FLUID_SOLID; }

    // --- dof numbering --------------------------------------------------------
    /**
     * Each field's own connectivity, element -> that field's dof: the solvers'
     * `conn` members. conn_el and conn_ac cover their region and are indexed by
     * its ispec; conn_theta covers the whole mesh and is indexed by ielem.
     *
     * On the interface every field is therefore read through its own side of a
     * face pair: X through side 1 (the fluid element) and conn_ac, U through
     * side 2 (the solid element) and conn_el.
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
 * @brief The step matrix of the monolithic TASI system, heat.pdf (43),
 *        for the Newmark corrections.
 *
 * (43) with the unknowns A_u and A_chi replaced by the corrections q A_u and
 * q A_chi (q = beta dt^2 = 1/a0) and the thermal row multiplied by b0 = 2/dt:
 *
 *     [ A_uu        a0 Q          -Cs   ] [q A_u]
 *     [ -Q^T        A_chichi       Bf   ] [q A_chi]
 *     [ b0 Hs       a0 b0 D        A_tt ] [Theta]
 *
 * Hs = T0 Cs^T and D = T0 Bf^T (heat.pdf 33-34), with the diagonal blocks
 *     A_uu = a0 Ms + Ks, A_chichi = a0 Mf + Kf, A_tt = b0 C^ + K_theta
 * supplied by the caller -- they are the same three operators BlockJacobiPrec
 * preconditions with, so building them once serves both. C^ is the capacity
 * with the fluid's h^_f = h_f + gamma_f^2 T0 / kappa_f (heat.pdf 20, 34).
 *
 * b0 is folded into A_tt by whoever builds it.
 *
 * With `transpose` the operator applies the transpose of that matrix instead (the
 * diagonal blocks are symmetric), which is the step matrix (92) of the adjoint,
 * again with scaled rows and columns:
 *
 *     [ A_uu        -Q            b0 Hs^T  ] [q Lambda..]
 *     [ a0 Q^T      A_chichi      a0 b0 D^T] [M]
 *     [ -Cs^T       Bf^T          A_tt     ] [(dt/2) E.]
 *
 * The monolithic vector is laid out [U; X; Theta], with U component-fastest, so
 * the block offsets are ndof_el*NDIM and then ndof_ac. The blocks are NOT owned.
 *
 * The operator is non-symmetric by construction, which is why heat.pdf reaches
 * for GMRES rather than CG.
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
     * @param a0   1/q = 1/(beta dt^2)
     * @param b0   2/dt, the factor of the thermal row
     * @param T0   reference temperature
     * @param transpose apply the transposed matrix (SIMU_TYPE 'A')
     */
    SpMatOpTASI(SpMatOpBase *Auu, SpMatOpBase *Axx, SpMatOpBase *Att,
                TASICouplingData data, Real a0, Real b0, Real T0,
                bool transpose = false);

    void Adotx(View<const Real,1> x, View<Real,1> y) const override;

    /**
     * @brief apply S A S^-1 instead of A, S = diag(su I, sx I, st I)
     *
     * The Krylov solve stops on |b - A x| against |b|, and the three block rows
     * of a step differ by orders of magnitude: the thermal row's right-hand side,
     * which carries b0 C^ Theta^n, can be 10^3 times the fluid row's. The small
     * blocks would then be left converged far less than rtol.
     * The caller solves S A S^-1 (S x) = S b with s_i = 1/|b_i|, so that every
     * block is converged relative to its own size. A similarity: the diagonal
     * blocks, hence the preconditioner and the convergence rate, are unchanged,
     * and so are the identity rows of constrained dofs. (1, 1, 1) = A itself.
     */
    void set_block_scale(Real su, Real sx, Real st);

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
    Real a0_, b0_, T0_;
    bool transpose_ = false;
    int64_t nu_ = 0, nx_ = 0, nt_ = 0;
    Real s_[3] = {1, 1, 1};            // set_block_scale()
    bool scaled_ = false;
    mutable View<Real,1> xs_;          // S^-1 x, when scaled_

    void apply_(View<const Real,1> x, View<Real,1> y) const;   //!< A x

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
 * together. Each step solves heat.pdf (43) for the new accelerations and
 * temperature, with block-Jacobi preconditioned GMRES on SpMatOpTASI. The unknowns
 * are the Newmark corrections q A_u, q A_chi, so the accelerations (and the
 * pressure, -A_chi) carry the solver's relative error as it is; solving for the new
 * displacement and potential and differencing them would amplify it by 1/dt^2. The
 * sub-solvers' own iterate_time() is never called: their wavefield arrays ARE the
 * state vector, and this class writes them.
 *
 * The fluid heat equation is the selected one of heat.pdf section 3: heat
 * capacity h^_f = h_f + gamma_f^2 T0 / kappa_f and the acoustic acceleration
 * coupling D = T0 Bf^T, integrated over a step through the difference of the
 * Newmark accelerations (42), so no third time derivative and no fluid dilatation
 * flux appear.
 *
 * SIMU_TYPE 'A' integrates the adjoint (82)-(92) in reversed time
 * (advance_adjoint_step_()). The adjoint fields are Lambda, M (= mu) and E (= eta)
 * in the sub-solvers' displ, chi and theta; the fluid row's time derivatives act on
 * the assembled moment vector Z = Mf M + D^T E. + r, advanced by Newmark in place
 * of M, so the pressure residual r enters as it is, never differentiated: (85) with
 * the sign of the fields marched here, the opposite of the document's. For a run
 * from rest the result is the exact derivative of the discrete misfit.
 *
 * The fluid is optional. With no acoustic region the X block is absent and the
 * system is the two-field thermoelastic one; with a fluid region the mesh's
 * "fluid_solid" surface supplies Gamma_I and the interface terms switch on
 * by themselves.
 *
 * RESTRICTIONS, all of them checked in build() rather than left to go wrong
 * quietly: no PML or sponge layer, and no attenuation -- those force kernels are
 * stateful, so they cannot live inside a Krylov operator (see
 * SpMatOpElasticBlock) -- and simulation.time_scheme must be "NewmarkImplicit".
 */
class TASISolver
{
public:

    // simulation type, 'F' forward, 'C' reconstruct the forward field (save_state
    // subsample or checkpointing), 'A' adjoint; set before initialize()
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

    // Newmark parameters. The average-acceleration choice is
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

    void run(); // the whole time loop, as SIMU_TYPE asks for

    /**
     * @brief run step `it` as SIMU_TYPE and adjoint.save_state ask for
     *
     * 'F' advances the coupled system and saves what a 'C' run needs. 'C' restores
     * forward step f = nt-1-it: SUBSAMPLE reads the fields at the saved samples,
     * CKPOINTING replays a segment from its checkpoint on entering it. BACKWARD
     * is refused: the implicit step and conduction cannot be run backward in time.
     */
    void iterate_time(int it,bool interp_seismograms = false);

    // the monolithic operator, for a driver that wants to inspect it
    const SpMatOpTASI *spmat() const { return spmat_ptr_.get(); }

    // SIMU_TYPE 'A' only: the Crank-Nicolson rate E. of the thermal adjoint, with
    // respect to the reversed time; shape(ndof_theta). Read by ThermalKernel.
    View<const Real,1> adjoint_thermal_rate() const { return eta_dot_; }

    // the reference temperature T0, in the solver's units
    Real T0() const { return T0_; }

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
    // allocates nothing. nk_ drives U and X (Lambda and Z in 'A'); cn_ holds b0.
    NewmarkTimeImplicit nk_;
    CrankNicolsonScheme cn_;

    Real T0_ = 0;

    // Lumped mass matrices of the two mechanical blocks. Built here rather than taken
    // from the sub-solvers because those store the INVERSE (and, with attenuation or
    // injection, a modified mass).
    View<Real,2> mass_u_;   //!< shape(ndof_el, NDIM)
    View<Real,1> mass_x_;   //!< shape(ndof_ac)

    // the heat capacity C^ of heat.pdf (34): the heat solver's lumped capacity
    // plus gamma_f^2 T0/kappa_f w J on the fluid elements, shape(ndof_theta)
    View<Real,1> chat_;

    // operator, preconditioner and the diagonal blocks they share
    std::unique_ptr<SpMatOpElasticBlock> block_u_;
    std::unique_ptr<SpMatOpAcousticBlock> block_x_;
    std::unique_ptr<SpMatOpHeatBlock> block_t_;
    std::unique_ptr<SpMatOpTASI> spmat_ptr_;
    std::unique_ptr<BlockJacobiPrec> prec_ptr_;

    // Monolithic work vectors, [U; X; Theta]. `rhs_` is the right-hand side of the
    // step, `sol_` the unknowns: the corrections q A_u, q A_chi and the increment
    // Theta^{n+1} - Theta^n ('F'), or
    // q Lambda.., M and E./b0 ('A'). `bar_` and `hat_` are scratch.
    View<Real,1> rhs_, sol_, bar_, hat_;

    // 'F'/'C': Z. = F_theta - K_theta Theta at the last step, the rate of the heat
    // storage Z = C^ Theta + D A_chi + Hs U whose total derivative the thermal row
    // (38) carries. Storing it turns (42) into
    //     b0 Z^{n+1} + K Theta^{n+1} = F^{n+1} + b0 Z^n + Z.^n,
    // the same equation, without evaluating F^n and K Theta^n again. shape(ndof_theta)
    View<Real,1> zdot_;

    // 'A' only: the rate E. of the thermal adjoint (Crank-Nicolson), shape(ndof_theta),
    // and the Newmark state of the assembled moment vector Z = Mf M + D^T E. + r
    // (85), shape(ndof_ac). Z is a vector of weighted moments, not nodal
    // values: it is never divided by the mass.
    View<Real,1> eta_dot_, z_, z_dot_, z_ddot_;

    MemoryPool pool_;

    // functions
    void build_masses_();          //!< the lumped M_uu and M_chichi
    void build_operator_();        //!< blocks, monolithic operator, preconditioner
    void build_capacity_();        //!< C^ of heat.pdf (34)
    const CouplingFaces *coupling_faces_() const; //!< the fluid-solid surface, null without one
    void assemble_rhs_(Real t);    //!< the right-hand side (44), from the predictors
    void assemble_adjoint_rhs_(Real t); //!< the same for the adjoint step, (91)
    int solve_();                       //!< A sol_ = rhs_ by block-scaled FGMRES, returns the iterations
    void thermal_rate_(Real t);    //!< zdot_ = F_theta(t) - K_theta theta
    void moment_acceleration_();   //!< z_ddot_ = -Q^T Lambda.. - Kf M, assembled
    void apply_constraints_(View<Real,1> v); //!< the unknowns' prescribed values at the constrained dofs
    void apply_state_constraints_();         //!< fixed/Dirichlet on u/v/a, chi/dchi/ddchi, theta/theta.

    // ---- saved forward state, for SIMU_TYPE 'C' --------------------------------
    // The solid's and the fluid's state is saved by the sub-solvers themselves
    // (their u, v, a under NewmarkImplicit: no PML and no attenuation here). The
    // temperature is this solver's: the heat solver keeps no state file, and
    // zdot_ lives here. SUBSAMPLE stores theta every NT_SAMP steps, CKPOINTING
    // theta and zdot_ before each segment. Null when nothing is saved.
    std::unique_ptr<WavefieldIO> th_wfio_;

    // the temperature of every step of the segment a CKPOINTING replay has just
    // run, shape(NT_SAMP, ndof_theta), like the sub-solvers' buf_ckpt
    View<Real,2> theta_ckpt_;

    void advance_step_(int it);      //!< one coupled step, with nothing recorded or saved
    void advance_adjoint_step_(int it); //!< one step of the SIMU_TYPE 'A' run
    void reconstruct_step_(int it);  //!< SIMU_TYPE 'C': restore forward step nt-1-it
    void open_state_();              //!< open th_wfio_, from initialize()
    void write_state_(int it);       //!< SUBSAMPLE: theta after forward step it
    void read_state_(int it);        //!< SUBSAMPLE: theta of forward step nt-1-it
    void write_checkpoint_();        //!< CKPOINTING: theta, zdot_ before a segment
    void read_checkpoint_();
};

} // namespace WaveSem3D

#endif
