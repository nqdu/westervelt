#include "gtest/gtest.h"

#include "solver/utils/config.hpp"

#include <vector>

using namespace WaveSem3D;

namespace {

SolverConfig make_config(int nt, int nt_samp, CheckpointOption state)
{
    SolverConfig param;
    param.nt = nt;
    param.dt = 0.5;
    param.t0 = 0.0;
    param.NT_SAMP = nt_samp;
    param.SAVE_STATE = state;
    return param;
}

// the (first,last) forward steps of the segments, in the order a 'C' run enters them
std::vector<std::pair<int,int>> walk_segments(const SolverConfig &param)
{
    std::vector<std::pair<int,int>> segments;
    for(int it = 0; it < param.nt; ++it) {
        const int f = param.forward_step(it);
        if(param.ckpt_enters_segment(f)) {
            segments.emplace_back(param.ckpt_segment_first(f), f);
        }
    }
    return segments;
}

} // namespace

TEST(Reconstruction, ForwardStepWalksBack)
{
    const auto param = make_config(7, 3, CheckpointOption::SUBSAMPLE);
    EXPECT_EQ(param.forward_step(0), 6);
    EXPECT_EQ(param.forward_step(6), 0);
}

TEST(Reconstruction, SubsampleReadsTheSavedSteps)
{
    // the forward run saves at (it+1) % NT_SAMP == 0
    for(int nt : {12, 14}) {
        const auto param = make_config(nt, 4, CheckpointOption::SUBSAMPLE);

        std::vector<int> saved, read;
        for(int it = 0; it < nt; ++it) {
            if((it + 1) % param.NT_SAMP == 0) saved.push_back(it);
            const int f = param.forward_step(it);
            if(param.is_subsample_step(f)) read.push_back(f);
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
        if(param.is_subsample_step(param.forward_step(it))) first = it;
    }
    EXPECT_EQ(first, param.nt % param.NT_SAMP);
}

TEST(Reconstruction, SubsampleWeightsSumToTheCoveredTime)
{
    for(int nt : {12, 14}) {
        const auto param = make_config(nt, 4, CheckpointOption::SUBSAMPLE);
        Real sum = 0;
        for(int it = 0; it < nt; ++it) {
            const Real w = param.state_weight(it);
            EXPECT_TRUE(w == 0 || w == param.NT_SAMP * param.dt);
            EXPECT_EQ(w != 0, param.is_subsample_step(param.forward_step(it)));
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
            EXPECT_DOUBLE_EQ(param.state_weight(it), param.dt);
        }
    }
}

TEST(Reconstruction, CheckpointRecordCount)
{
    // one record per segment, and WavefieldIO keeps floor(nstep/NT_SAMP) of them
    struct Case { int nt, nt_samp, nrecords; };
    for(const auto &c : {Case{12,4,3}, Case{14,4,4}, Case{13,4,4}, Case{3,4,1}, Case{1,1,1}}) {
        const auto param = make_config(c.nt, c.nt_samp, CheckpointOption::CKPOINTING);
        EXPECT_EQ(param.ckpt_file_nstep() / param.NT_SAMP, c.nrecords);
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
        EXPECT_EQ(param.ckpt_segment_first(f) + param.ckpt_row(f), f);
        EXPECT_LT(param.ckpt_row(f), param.NT_SAMP);
    }
}
