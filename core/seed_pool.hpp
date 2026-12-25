#pragma once
// Gated seeds waiting for a searcher. The pool balances the gate against the searchers without any tuning:
//   best first (default)  Searchers take the highest amplitude. The gate's cut is the amplitude of the kReserve-th best
//                         seed, so it rises while the gate is ahead; with fewer seeds waiting it sinks to the lowest cut.
//   fixed cut             First in, first out; a full pool blocks the gate and no seed is dropped. For repeatable runs.
#include "gate.hpp"
#include <condition_variable>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>

class SeedPool {
public:
    static constexpr size_t kReserve = 16384, kCapacity = 2 * kReserve;

    // cut: the fixed one, or where the balanced one starts; none is the lowest.
    explicit SeedPool(bool fixed, std::optional<float> cut = {}) : fixed_(fixed), cut_(cut.value_or(gate::kLowestCut)) {}

    // Cut for the gate's next batch.
    float next_cut() {
        std::lock_guard lock(mutex_);
        if (fixed_) return cut_;
        if (seeds_.size() >= kReserve) cut_ = std::max(cut_, std::next(seeds_.begin(), kReserve - 1)->second.amplitude);
        else cut_ = std::max(cut_ - gate::kCutStep, gate::kLowestCut);   // by one step per request
        return cut_;
    }
    float cut() const {
        std::lock_guard lock(mutex_);
        return cut_;
    }
    size_t size() const {
        std::lock_guard lock(mutex_);
        return seeds_.size();
    }

    // wait = false never blocks: for searchers that gate for themselves, since only searchers make room.
    void push(const std::vector<gate::Seed> &seeds, bool wait = true) {
        std::unique_lock lock(mutex_);
        for (const gate::Seed &s : seeds) {
            if (fixed_ && wait) room_.wait(lock, [&] { return seeds_.size() < kCapacity || stopped_; });
            if (stopped_) return;
            seeds_.emplace(fixed_ ? double(arrivals_++) : -double(s.amplitude), s);
            if (!fixed_ && seeds_.size() > kCapacity) seeds_.erase(std::prev(seeds_.end()));
            ready_.notify_one();
        }
    }

    // Takes the next seed. If there is none: returns false at once, or with `wait` only when no more will come.
    bool pop(gate::Seed &seed, bool wait) {
        std::unique_lock lock(mutex_);
        if (wait) ready_.wait(lock, [&] { return !seeds_.empty() || finished_ || stopped_; });
        if (seeds_.empty() || stopped_) return false;
        seed = seeds_.begin()->second;
        seeds_.erase(seeds_.begin());
        room_.notify_one();
        return true;
    }

    // Removes up to n seeds of at least this amplitude for another computer while more than `keep` are waiting. It gets the
    // next ones in line: the seeds behind them lie below the cut as soon as it has settled, so nothing would be left to share.
    std::vector<gate::Seed> take_surplus(size_t n, float min_amplitude, size_t keep) {
        std::vector<gate::Seed> out;
        std::lock_guard lock(mutex_);
        if (seeds_.size() <= keep) return out;
        n = std::min(n, seeds_.size() - keep);
        for (auto it = seeds_.begin(); it != seeds_.end() && out.size() < n;) {
            if (it->second.amplitude >= min_amplitude) {
                out.push_back(it->second);
                it = seeds_.erase(it);
            } else if (fixed_) ++it;
            else break;
        }
        room_.notify_all();
        return out;
    }

    void finish() { set(finished_); }                     // no more pushes: searchers empty the pool and end
    void stop() { set(stopped_); }                        // searchers end after their current seed

private:
    const bool fixed_;
    float cut_;
    uint64_t arrivals_ = 0;
    bool finished_ = false, stopped_ = false;
    mutable std::mutex mutex_;
    std::condition_variable ready_, room_;
    std::multimap<double, gate::Seed> seeds_;             // lowest key first

    void set(bool &flag) {
        std::lock_guard lock(mutex_);
        flag = true;
        ready_.notify_all();
        room_.notify_all();
    }
};
