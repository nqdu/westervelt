#ifndef _WSEM_TIMER_HPP
#define _WSEM_TIMER_HPP

#include <chrono>
#include <string>
#include <unordered_map>

/**
 * @brief A simple timer class for performance measurement
 * 
 * This class allows timing different sections of code using string tags.
 * Multiple timings for the same tag are accumulated.
 * Only process 0 prints timing statistics.
 */
class Timer {
private:
    struct TimingData {
        std::chrono::high_resolution_clock::time_point start_time;
        double total_time;  // in seconds
        int count;
        bool is_running;
        
        TimingData() : total_time(0.0), count(0), is_running(false) {}
    };
    
    std::unordered_map<std::string, TimingData> timings_;
    
public:
    /**
     * @brief Constructor
     */
    Timer();
    
    /**
     * @brief Destructor
     */
    ~Timer();
    
    /**
     * @brief Start timing for a given tag
     * @param tag The identifier for this timing section
     */
    void start(const std::string& tag);
    
    /**
     * @brief End timing for a given tag
     * @param tag The identifier for this timing section
     */
    void end(const std::string& tag);
    
    /**
     * @brief Get the total accumulated time for a tag
     * @param tag The identifier for this timing section
     * @return Total time in seconds
     */
    double get_time(const std::string& tag) const;
    
    /**
     * @brief Get the count of timing measurements for a tag
     * @param tag The identifier for this timing section
     * @return Number of times the timer was run
     */
    int get_count(const std::string& tag) const;
    
    /**
     * @brief Print timing information to stdout
     * 
     * Only rank 0 prints the output showing:
     * - Tag name
     * - Count (number of times called)
     * - Total time in seconds
     * - Average time per call
     */
    void log() const;
    
    /**
     * @brief Reset all timing data
     */
    void reset();
    
    /**
     * @brief Reset timing data for a specific tag
     * @param tag The identifier for the timing section to reset
     */
    void reset(const std::string& tag);
};

#endif // _WSEM_TIMER_HPP
