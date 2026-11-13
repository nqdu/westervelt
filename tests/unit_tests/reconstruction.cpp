#include "gtest/gtest.h"

#include "solver/utils/config.hpp"

#include <vector>

using namespace WaveSem3D;

namespace {

// The step arithmetic the solvers write out inline (time_evolution.cpp and
// checkpoint.cpp of each solver), gathered here so the tests can name it.

// a 'C' run walks it = 0..nt-1 while the forward field goes back in time
static int forward_step(const SolverConfig &p, int it) { return p.nt - 1 - it; }

// SUBSAMPLE: is forward step f one of the saved samples?
static bool is_subsample_step(const SolverConfig &p, int f) { return (f + 1) % p.NT_SAMP == 0; }

// CKPOINTING: segment k runs forward steps k*NT_SAMP .. min((k+1)*NT_SAMP,nt)-1 and is
// replayed on reaching its last step; f is row f % NT_SAMP of it
static int ckpt_segment_first(const SolverConfig &p, int f) { return f / p.NT_SAMP * p.NT_SAMP; }
static bool ckpt_enters_segment(const SolverConfig &p, int f)
{
    return f == p.nt - 1 || (f + 1) % p.NT_SAMP == 0;
}
static int ckpt_row(const SolverConfig &p, int f) { return f % p.NT_SAMP; }

// nstep the CKPOINTING file is opened with, one record per segment rounded up
static int ckpt_file_nstep(const SolverConfig &p)
{
    return (p.nt + p.NT_SAMP - 1) / p.NT_SAMP * p.NT_SAMP;
}

// time weight of reverse-walk step it in int f f^dagger dt: NT_SAMP*dt at a SUBSAMPLE
// sample, 0 between samples, dt in the modes that restore every step
static Real state_weight(const SolverConfig &p, int it, Real dt)
{
    if(p.SAVE_STATE != CheckpointOption::SUBSAMPLE) return dt;
    return is_subsample_step(p, forward_step(p, it)) ? p.NT_SAMP * dt : Real(0);
}

SolverConfig make_config(int nt, int nt_samp, CheckpointOption state)
{
    SolverConfig param;
    param.nt = nt;
    param.dt = 0.5;
    param.NT_SAMP = nt_samp;
    param.SAVE_STATE = state;
    return param;
}

// the (first,last) forward steps of the segments, in the order a 'C' run enters them
std::vector<std::pair<int,int>> walk_segments(const SolverConfig &param)
{
    std::vector<std::pair<int,int>> segments;
    for(int it = 0; it < param.nt; ++it) {
        const int f = forward_step(param, it);
        if(ckpt_enters_segment(param, f)) {
            segments.emplace_back(ckpt_segment_first(param, f), f);
        }
    }
    return segments;
}

} // namespace

TEST(Reconstruction, ForwardStepWalksBack)
{
    const auto param = make_config(7, 3, CheckpointOption::SUBSAMPLE);
    EXPECT_EQ(forward_step(param, 0), 6);
    EXPECT_EQ(forward_step(param, 6), 0);
}

TEST(Reconstruction, SubsampleReadsTheSavedSteps)
{
    // the forward run saves at (it+1) % NT_SAMP == 0
    for(int nt : {12, 14}) {
        const auto param = make_config(nt, 4, CheckpointOption::SUBSAMPLE);

        std::vector<int> saved, read;
        for(int it = 0; it < nt; ++it) {
            if((it + 1) % param.NT_SAMP == 0) saved.push_back(it);
            const int f = forward_step(param, it);
            if(is_subsample_step(param, f)) read.push_back(f);
        }

        // last to first, and each read lands on the record saved at that step
        std::vector<int> expect(saved.rbegin(), saved.rend());
        EXPECT_EQ(read, expect);
        EXPECT_EQ(saved.size(), static_cast<size_t>(nt / param.NT_SAMP));
    }
}

TEST(Reconstruction, SubsampleFirstReadComesAfterTheTrailingSteps)
{
    const auto param = make_config(14, 4, CheckpointOption::SUBSAMPLE);
    int first = -1;
    for(int it = 0; it < param.nt && first < 0; ++it) {
        if(is_subsample_step(param, forward_step(param, it))) first = it;
    }
    EXPECT_EQ(first, param.nt % param.NT_SAMP);
}

TEST(Reconstruction, SubsampleWeightsSumToTheCoveredTime)
{
    for(int nt : {12, 14}) {
        const auto param = make_config(nt, 4, CheckpointOption::SUBSAMPLE);
        Real sum = 0;
        for(int it = 0; it < nt; ++it) {
            const Real w = state_weight(param, it, param.dt);
            EXPECT_TRUE(w == 0 || w == param.NT_SAMP * param.dt);
            EXPECT_EQ(w != 0, is_subsample_step(param, forward_step(param, it)));
            sum += w;
        }
        EXPECT_DOUBLE_EQ(sum, (nt / param.NT_SAMP) * param.NT_SAMP * param.dt);
    }
}

TEST(Reconstruction, EveryStepWeighsDtInTheOtherModes)
{
    for(auto state : {CheckpointOption::BACKWARD, CheckpointOption::CKPOINTING}) {
        const auto param = make_config(10, 4, state);
        for(int it = 0; it < param.nt; ++it) {
            EXPECT_DOUBLE_EQ(state_weight(param, it, param.dt), param.dt);
        }
    }
}

TEST(Reconstruction, CheckpointRecordCount)
{
    // one record per segment, and WavefieldIO keeps floor(nstep/NT_SAMP) of them
    struct Case { int nt, nt_samp, nrecords; };
    for(const auto &c : {Case{12,4,3}, Case{14,4,4}, Case{13,4,4}, Case{3,4,1}, Case{1,1,1}}) {
        const auto param = make_config(c.nt, c.nt_samp, CheckpointOption::CKPOINTING);
        EXPECT_EQ(ckpt_file_nstep(param) / param.NT_SAMP, c.nrecords);
        EXPECT_EQ(walk_segments(param).size(), static_cast<size_t>(c.nrecords));

        // the forward run writes one at it % NT_SAMP == 0
        int nwrite = 0;
        for(int it = 0; it < c.nt; ++it) nwrite += (it % param.NT_SAMP == 0);
        EXPECT_EQ(nwrite, c.nrecords);
    }
}

TEST(Reconstruction, CheckpointSegmentsCoverEveryStep)
{
    for(int nt : {12, 14, 3}) {
        const auto param = make_config(nt, 4, CheckpointOption::CKPOINTING);
        const auto segments = walk_segments(param);

        // back to front with no gap or overlap, down to step 0
        int next_last = nt - 1;
        for(const auto &[first, last] : segments) {
            EXPECT_EQ(last, next_last);
            EXPECT_EQ(first % param.NT_SAMP, 0);
            EXPECT_LE(last - first + 1, param.NT_SAMP);
            next_last = first - 1;
        }
        EXPECT_EQ(next_last, -1);
    }
}

TEST(Reconstruction, CheckpointReplaysTheShortSegmentFirst)
{
    const auto param = make_config(14, 4, CheckpointOption::CKPOINTING);
    const auto segments = walk_segments(param);
    ASSERT_FALSE(segments.empty());
    EXPECT_EQ(segments.front(), std::make_pair(12, 13));
    EXPECT_EQ(segments.back(), std::make_pair(0, 3));
}

TEST(Reconstruction, CheckpointRowIsTheStepWithinItsSegment)
{
    const auto param = make_config(14, 4, CheckpointOption::CKPOINTING);
    for(int f = 0; f < param.nt; ++f) {
        EXPECT_EQ(ckpt_segment_first(param, f) + ckpt_row(param, f), f);
        EXPECT_LT(ckpt_row(param, f), param.NT_SAMP);
    }
}
