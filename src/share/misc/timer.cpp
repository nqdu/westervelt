#include "timer.hpp"
#include <cstdio>
#include <mpi.h>

Timer::Timer() {}

Timer::~Timer() {}

void Timer::start(const std::string& tag) {
    auto& data = timings_[tag];
    if (data.is_running) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            fprintf(stderr, "Warning: Timer '%s' is already running!\n", tag.c_str());
        }
        return;
    }
    data.start_time = std::chrono::high_resolution_clock::now();
    data.is_running = true;
}

void Timer::end(const std::string& tag) {
    auto now = std::chrono::high_resolution_clock::now();
    
    auto it = timings_.find(tag);
    if (it == timings_.end()) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            fprintf(stderr, "Warning: Timer '%s' was never started!\n", tag.c_str());
        }
        return;
    }
    
    auto& data = it->second;
    if (!data.is_running) {
        int rank;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) {
            fprintf(stderr, "Warning: Timer '%s' is not running!\n", tag.c_str());
        }
        return;
    }
    
    std::chrono::duration<double> elapsed = now - data.start_time;
    data.total_time += elapsed.count();
    data.count++;
    data.is_running = false;
}

double Timer::get_time(const std::string& tag) const {
    auto it = timings_.find(tag);
    if (it == timings_.end()) {
        return 0.0;
    }
    return it->second.total_time;
}

int Timer::get_count(const std::string& tag) const {
    auto it = timings_.find(tag);
    if (it == timings_.end()) {
        return 0;
    }
    return it->second.count;
}

void Timer::log() const {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    
    // Only rank 0 prints
    if (rank != 0) return;
    
    if (timings_.empty()) {
        printf("No timing data available.\n");
        return;
    }
    
    printf("\n");
    printf("======================================================================\n");
    printf("Timer Statistics\n");
    printf("======================================================================\n");
    printf("%-25s %12s %15s %15s\n", 
           "Tag", "Count", "Total (s)", "Avg (s)");
    printf("----------------------------------------------------------------------\n");
    
    for (const auto& pair : timings_) {
        const std::string& tag = pair.first;
        const TimingData& data = pair.second;
        
        double avg_time = (data.count > 0) ? (data.total_time / data.count) : 0.0;
        
        printf("%-25s %12d %15.6f %15.6f\n",
               tag.c_str(), data.count, data.total_time, avg_time);
    }
    
    printf("======================================================================\n\n");
}

void Timer::reset() {
    timings_.clear();
}

void Timer::reset(const std::string& tag) {
    timings_.erase(tag);
}
