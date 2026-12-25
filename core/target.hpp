#pragma once
// Size to look for, in blocks^2. It starts where a slow processor finds something within minutes and rises to the goal at the
// pace of the finds, so it adapts to any computer. The larger the size, the more worlds are searched per second.
//   A find that came sooner than kPace after the one before raises the size, the more the sooner. While nothing is found
//   the size sinks again, but never below the third largest find so far.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>

class Target {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kPace = 1800;                 // seconds between finds that leave the size as it is
    static constexpr double kStep = 0.08;                 // part of the way from start to goal for each factor e sooner

    // start = goal: a fixed size.
    Target(double start, double goal, Clock::time_point now = Clock::now())
        : start_(start), goal_(goal), step_(kStep * std::log(goal / start)), last_(now) {}
    double start() const { return start_; }
    double goal() const { return goal_; }
    bool rising() const { return size() < goal_; }

    // What the search looks for.
    double size(Clock::time_point now = Clock::now()) const {
        std::lock_guard lock(mutex_);
        return size_at(now);
    }
    // What is worth measuring: the third largest find. Places found before the size rose past them still count.
    double worth_measuring() const {
        std::lock_guard lock(mutex_);
        return std::clamp(largest_.back(), start_, goal_);
    }

    void add(double find, Clock::time_point now = Clock::now()) {
        std::lock_guard lock(mutex_);
        const double size = size_at(now);
        if (!insert(find) || find < size) return;
        gap_ = std::chrono::duration<double>(now - last_).count();
        last_ = now;
        paced_ = size;
    }
    // Finds of earlier runs: lines "seed,x,z,size". What a full disk has cut off has fewer columns.
    void load(const std::string &path) {
        std::lock_guard lock(mutex_);
        std::ifstream file(path);
        for (std::string line; std::getline(file, line);)
            if (std::count(line.begin(), line.end(), ',') == 3) insert(strtod(line.c_str() + line.rfind(',') + 1, nullptr));
    }

private:
    const double start_, goal_, step_;
    std::array<double, 3> largest_{};
    double paced_ = 0, gap_ = 0;                          // the size at the last find, and how long that one took
    Clock::time_point last_;
    mutable std::mutex mutex_;

    double size_at(Clock::time_point now) const {
        const double wait = std::max({1., gap_, std::chrono::duration<double>(now - last_).count()});
        return std::clamp(std::max(largest_.back(), paced_ * std::pow(kPace / wait, step_)), start_, goal_);
    }
    // False for a find that is too small or already there.
    bool insert(double find) {
        if (find <= largest_.back() || std::find(largest_.begin(), largest_.end(), find) != largest_.end()) return false;
        largest_.back() = find;
        std::sort(largest_.rbegin(), largest_.rend());
        return true;
    }
};
