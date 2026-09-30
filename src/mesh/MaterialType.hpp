#ifndef _WAVESEM_PHYSICS_TYPE_HPP
#define _WAVESEM_PHYSICS_TYPE_HPP

namespace WaveSem3D
{

// Exclusive per-element material types: every element carries exactly one of
// these, and they partition the mesh into the element batches that the
// mechanical solvers iterate over.
//
// GRAVITY is the exterior/vacuum batch of a global model: it carries no
// mechanical properties (density zero) and is a real exclusive type, unlike
// heat, because it does own elements. It is the gravity MATERIAL only; the
// gravity PHYSICS (the potential phi and its Poisson operator) acts on all
// element types, solid, fluid and vacuum alike.
//
// Heat is deliberately NOT a member. Heat conduction owns no elements of its
// own: the heat operator is applied over whichever of the batches below the
// user selects at run time (config.yaml heat.physics), so its domain is a
// run-time mask rather than a property of the mesh. MaterialHeat therefore
// lives outside MaterialDatabase::map_, see database.hpp.
enum class MaterialType : int
{
    FLUID = 0,
    SOLID,
    POROUS,
    GRAVITY,
    SIZE = 4
};

// BCManager physics id for a solver whose domain is the union of every enabled
// material type rather than one exclusive type. Currently only the heat solver
// uses it: its boundary faces are those of the mechanical regions it acts on,
// and its fields are indexed globally (element offset 0).
inline constexpr int PHYSICS_ID_GLOBAL = static_cast<int>(MaterialType::SIZE);

} // namespace WaveSem3D


#endif
