#include "gtest/gtest.h"

#include "solver/acoustic/AcousticSolver.hpp"
#include "solver/utils/config.hpp"
#include "numerical.hpp"

using namespace WaveSem3D;

TEST(AcousticSolverSmoke, DefaultConstructor)
{
    AcousticSolver solver;
    EXPECT_EQ(solver.nspec, 0);
    EXPECT_EQ(solver.nspec_abs, 0);
    EXPECT_EQ(solver.ndof, 0);
    EXPECT_EQ(solver.nevts, 0);
    EXPECT_EQ(solver.nrecvs, 0);
}
