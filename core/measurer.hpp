#pragma once
// The measurement of finds, the queue in front of it, a second opinion on the largest ones, and the files of a search.
#include "flood.hpp"
#include "target.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// CSV file that is only ever appended to, in whole lines; the header is written once. Lines that it cannot take, on a full disk
// for example, go to stderr.
class Table {
public:
    Table(const std::string &path, const char *header);
    ~Table() { fclose(file_); }
    void add(const std::string &line);
    static bool failed() { return failed_; }              // any table of this run
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;

private:
    const std::string path_;
    FILE *file_;
    static inline std::atomic<bool> failed_{false};
};

// The size in blocks^2 of the biome's patch at this point: its cells that are joined side by side, at the biome's height.
// Crossed cells join them and are not counted. 0 and a message if the point does not have the biome.
uint64_t measure(uint64_t seed, Point at);

// A measured place, in blocks.
struct Find {
    uint64_t seed;
    int x, z;
    uint64_t size;
    std::string describe() const;
};

// Has every find that is larger than all before it, also those of earlier runs in OUT.finds.csv, measured again by MC-Measure:
// a program by others, with a world generation of its own. Says whether both agree; both sizes go to OUT.confirmed.csv.
// It is much slower than measure(), so it runs on its own thread, and only the largest find waits for it. The destructor
// finishes that one.
class Confirmer {
public:
    explicit Confirmer(const std::string &out);
    ~Confirmer();
    void add(const Find &find);

private:
    uint64_t highest_;
    Table table_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Find next_{};                                         // size 0: none
    bool busy_ = false, finished_ = false;
    std::thread thread_;

    void loop();
};

// Measures finds one after the other on its own thread, the largest first: a fast computer can find them faster than they are
// measured. What the target has left behind meanwhile is dropped. The destructor finishes the queue.
class Measurer {
public:
    // Writes to OUT.finds.csv. tolerance: a flood fill of this share of a size is worth a measurement.
    Measurer(const std::string &out, const Target &target, double tolerance);
    ~Measurer();

    // The smallest flood fill that is worth a measurement now.
    double smallest() const { return tolerance_ * target_.worth_measuring(); }
    void add(uint64_t seed, Point at, double estimate);
    // The largest place of this run and its seed, by the flood fill's estimate until it is measured.
    std::string largest();
    size_t waiting();

private:
    struct Job { uint64_t seed; Point at; };

    const Target &target_;
    const double tolerance_;
    Confirmer confirmer_;                                 // before finds_: reads the file as earlier runs left it
    Table finds_;
    Find largest_{};
    std::mutex mutex_;
    std::condition_variable changed_;
    std::multimap<double, Job> queue_;                    // by the size of the last flood fill
    double measuring_ = 0;                                // the same for the place being measured, 0 if there is none
    Job current_{};
    bool finished_ = false;
    std::thread thread_;

    static Find find_at(const Job &job, uint64_t size) { return {job.seed, job.at.x * 4 + 2, job.at.z * 4 + 2, size}; }
    void drop_small() { queue_.erase(queue_.begin(), queue_.lower_bound(smallest())); }
    void loop();
};
