// Looks for very large areas of one biome in random Minecraft worlds.
//
//   gate (graphics card, else the search threads)  ->  seed pool  ->  search threads  ->  measurer
//                                    other computers  <->
#include "gpu/backend.hpp"
#include "gpu/cards.hpp"
#include "measurer.hpp"
#include "network.hpp"
#include "options.hpp"
#include "searcher.hpp"
#include "system.hpp"
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fstream>
#include <thread>
#include <unordered_set>

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

volatile sig_atomic_t interrupted = 0;

// 1234567 -> "1.23M"
std::string brief(double value) {
    static const char *const units[] = {"", "k", "M", "B", "T", "Q"};
    int unit = 0;
    for (; value >= 999.5 && unit < 5; unit++) value /= 1000;
    char text[32];
    snprintf(text, sizeof text, "%.3g%s", value, units[unit]);
    return text;
}

// Million blocks^2
std::string millions(double size) {
    char text[32];
    snprintf(text, sizeof text, size < 9.995e6 ? "%.2fM" : "%.1fM", size / 1e6);
    return text;
}

std::vector<gate::Seed> load_seeds(const std::string &path) {
    std::ifstream in(path);
    if (!in) {
        fprintf(stderr, "%s: %s\n", path.c_str(), strerror(errno));
        exit(2);
    }
    std::vector<gate::Seed> seeds;
    std::unordered_set<uint64_t> known;                   // a list of finds can name a seed several times
    bool first = true;
    for (std::string line; std::getline(in, line); first = false) {
        if (line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);    // byte order mark of Windows editors
        char *end;
        errno = 0;
        const long long seed = strtoll(line.c_str(), &end, 10);
        if (line.find_first_not_of(" \t\r") == std::string::npos || (first && end == line.c_str())) continue;    // empty, or a header
        if (end == line.c_str() || errno || !strchr(", \t\r", *end)) {    // only the first column counts
            fprintf(stderr, "%s: not a seed: %s\n", path.c_str(), line.c_str());
            exit(2);
        }
        if (known.insert(uint64_t(seed)).second) seeds.push_back({uint64_t(seed), gate::kLowestCut});
    }
    if (seeds.empty()) {
        fprintf(stderr, "%s: no seeds\n", path.c_str());
        exit(2);
    }
    return seeds;
}

class Search {
public:
    explicit Search(const Options &options)
        : options_(options), target_(options.start_size * 1e6, options.min_size * 1e6),
          given_(options.seeds.empty() ? std::vector<gate::Seed>() : load_seeds(options.seeds)),
          gates_(options.seeds.empty() && !(options.gpu == "none" && !options.pull.empty())),
          pool_(!options.seeds.empty() || options.amp || !gate::kRanked, options.amp),
          sites_(options.out + ".sites.csv", Patch::kHeader),
          measurer_(options.out, target_, biome::kSizes.candidate) {
        target_.load(options.out + ".finds.csv");
    }

    void run() {
        if (!Searcher::prepare(threads_within_memory(), [this] { return stop_asked(); })) return report();
        open_hardware();
        const int listener = options_.serve.empty() ? -1 : listen_on(options_.serve);
        started_ = Clock::now();
        std::vector<std::thread> feeders, searchers;
        if (!options_.seeds.empty()) {
            feeders.emplace_back([this] {
                pool_.push(given_);
                pool_.finish();
            });
        }
        gates_left_ = int(gpu_gates_.size());
        for (const auto &gate : gpu_gates_) feeders.emplace_back([&] { on_card([&] { gate_on_gpu(*gate); }); });
        if (!options_.pull.empty()) feeders.emplace_back([this] { pull_seeds(options_.pull, pool_, stop_); });
        if (listener >= 0) feeders.emplace_back([this, listener] {
            serve_seeds(listener, pool_, threads_ ? SeedPool::kReserve : 0, stop_);
        });
        running_ = threads_;
        for (int i = 0; i < threads_; i++) searchers.emplace_back([this] { on_card([this] { search(); }); });

        while (!finished()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (seconds_since(reported_) >= 10) report();
        }
        stop_ = true;
        pool_.stop();
        unscored_.stop();
        for (auto &t : feeders) t.join();
        for (auto &t : searchers) t.join();
        report();
        signal(SIGINT, SIG_DFL);                          // from here on one Ctrl+C is enough
        signal(SIGTERM, SIG_DFL);
    }
    bool failed() const { return broken_ || Table::failed(); }

private:
    const Options &options_;
    const double free_memory_ = options_.default_threads ? free_memory() : 0;    // at the start; 0: no limit
    int threads_ = 0;                                     // for the search, set once the cards are open
    Target target_;
    const std::vector<gate::Seed> given_;                 // seeds=FILE
    const bool gates_;                                    // this computer gates seeds itself
    SeedPool pool_;
    SeedPool unscored_{true};                             // kScoreAfterCard: from the card, for the search threads to score
    Table sites_;
    Measurer measurer_;
    std::vector<std::unique_ptr<gpu::Gate>> gpu_gates_;
    Searcher::Cards scan_cards_;                          // place style: they scan the worlds of all search threads
    SearchCounters counters_;
    std::atomic<uint64_t> next_position_{0}, gated_{0}, passed_{0};
    std::atomic<int> running_{0}, gates_left_{0};
    std::atomic<bool> stop_{false}, broken_{false};
    const Clock::time_point began_ = Clock::now();
    Clock::time_point started_ = began_, reported_ = began_;    // started_: the search, after all preparations

    bool stop_asked() const {
        return interrupted || failed() || (options_.seconds > 0 && seconds_since(began_) >= options_.seconds);
    }
    bool finished() const {
        if (stop_asked()) return true;
        if (threads_) return running_ == 0;
        return !gates_left_ && pool_.size() == 0;          // other computers have fetched every seed
    }

    // A card that fails in the middle of the search ends it; what has been found is still measured.
    template <class Work> void on_card(Work &&work) {
        try {
            work();
        } catch (const std::runtime_error &e) {
            if (!broken_.exchange(true)) fprintf(stderr, "%s; the search ends\n", e.what());
        }
    }

    // The threads asked for; by default no more than the free memory allows. Cards that scan the worlds save much of it.
    int threads_within_memory() const {
        int threads = options_.threads;
        while (free_memory_ > 0 && threads > 1 && Searcher::memory(threads, !scan_cards_.empty()) > free_memory_) threads--;
        return threads;
    }

    void open_hardware() {
        const std::string &gpu = options_.gpu;
        std::string gates, scans;                         // names of the cards
        const auto list = [](std::string &names, const std::string &name) { names += (names.empty() ? "" : ", ") + name; };
        const auto opened = [&] { return !gpu_gates_.empty() || !scan_cards_.empty(); };
        if (gpu != "none" && (gates_ || (Searcher::kUsesCard && options_.threads))) {
            for (const gpu::Card &card : gpu::list_cards(gpu, options_.device)) {
                if (card.spare && opened()) break;
                if (gates_)
                    if (auto gate = card.cuda ? gpu::open_cuda_gate(card.number) : gpu::open_opencl_gate(card.number)) {
                        list(gates, gate->name());
                        gpu_gates_.push_back(std::move(gate));
                    }
                if (options_.threads)
                    if (const std::string name = Searcher::open(scan_cards_, card); !name.empty()) list(scans, name);
            }
            if (!opened() && (gpu != "auto" || options_.device >= 0)) {
                const std::string device = options_.device >= 0 ? " device=" + std::to_string(options_.device) : "";
                fprintf(stderr, "gpu=%s%s: not available\n", gpu.c_str(), device.c_str());
                exit(1);
            }
            if (!opened())
                printf("without a graphics card: %s\n", *gpu::kBuiltFor ? (std::string(gpu::kBuiltFor) + " found none that works").c_str()
                                                                       : "this build has no part for one, see core/README.md");
        }
        if (!options_.serve.empty() && gpu_gates_.empty()) {    // threads only gate what they search themselves
            fprintf(stderr,
                "serve= shares the seeds that a graphics card gates: it needs one, and works neither with gpu=none nor with seeds=\n");
            exit(1);
        }
        threads_ = threads_within_memory();
        if (threads_ < options_.threads) printf("threads=%d, since little memory is free\n", threads_);
        const std::string source =
            !options_.seeds.empty() ? options_.seeds : !gates_ ? options_.pull : gates.empty() ? "processor" : gates;
        printf("seeds from: %s; %d search threads\n", source.c_str(), threads_);
        if (!scans.empty()) printf("places from: %s\n", scans.c_str());
        if (gates_) printf("seed walk: start=%" PRIu64 "\n", options_.start);
        fflush(stdout);
    }

    // The next part of the seed walk, empty at its end.
    uint64_t claim(uint64_t wanted, uint64_t &start) {
        const uint64_t at = next_position_.fetch_add(wanted);
        start = options_.start + at;
        if (options_.count && at >= options_.count) return 0;
        if (!options_.count || options_.count - at > wanted) return wanted;
        return options_.count - at;
    }
    void pass_on(const std::vector<gate::Seed> &seeds, uint64_t gated, bool wait) {
        gated_ += gated;
        if (gate::kScoreAfterCard && !gpu_gates_.empty() && gated) return unscored_.push(seeds, wait);
        passed_ += seeds.size();
        pool_.push(seeds, wait);
    }

    static constexpr double kGateShare = .1;              // of a card's time, when it also scans the worlds
    static constexpr size_t kFewSeeds = 64;               // with no more than these waiting the gate does not rest

    void gate_on_gpu(gpu::Gate &gate) {
        constexpr uint64_t kGranule = 256 * gate::kRun;   // see gpu::Gate::run
        uint64_t batch = 1ULL << 24, start;               // a launch does not see a stop, so slow cards begin with a short one
        std::vector<gate::Seed> seeds;
        while (!stop_) {
            const uint64_t count = claim(batch, start);
            if (!count) break;
            const auto began = Clock::now();
            const uint64_t rounded = (count + kGranule - 1) / kGranule * kGranule;
            seeds.clear();
            gate.run(start, rounded, pool_.next_cut(), seeds);
            // Launches of 0.3 s and more keep the overhead small.
            if (seconds_since(began) < 0.3) batch = std::min(2 * batch, gate.max_batch());
            const double run = seconds_since(began);
            pass_on(seeds, rounded, true);
            // The place scan needs the same card: the gate rests while seeds are waiting, unless other computers want them too.
            const auto rested = Clock::now();
            while (!scan_cards_.empty() && options_.serve.empty() && !stop_ && pool_.size() + unscored_.size() > kFewSeeds &&
                   seconds_since(rested) < run * (1 / kGateShare - 1))
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (--gates_left_) return;                        // the last card ends the walk
        unscored_.finish();
        if (options_.pull.empty()) pool_.finish();
    }

    // Next seed for a search thread. A thread that finds the pool empty scores the card's seeds, or without a card gates some itself.
    bool next_seed(gate::Seed &seed) {
        if (gate::kScoreAfterCard && !gpu_gates_.empty()) {
            while (!pool_.pop(seed, false)) {
                if (!unscored_.pop(seed, true)) return pool_.pop(seed, true);
                if (gate::score(seed, pool_.next_cut())) pass_on({seed}, 0, false);
            }
            return true;
        }
        if (!gates_ || !gpu_gates_.empty()) return pool_.pop(seed, true);
        std::vector<gate::Seed> seeds;
        while (!stop_) {
            if (pool_.pop(seed, false)) return true;
            uint64_t start;
            const uint64_t count = (claim(1ULL << 18, start) + gate::kRun - 1) / gate::kRun * gate::kRun;
            if (!count) return !options_.pull.empty() && pool_.pop(seed, true);
            seeds.clear();
            gate::gate_on_cpu(start, count, pool_.next_cut(), seeds, [this] { return stop_.load(); });
            pass_on(seeds, count, false);
        }
        return false;
    }

    void search() {
        gate::Seed seed;
        Searcher searcher(&scan_cards_, counters_, [&] { return stop_ ? HUGE_VAL : target_.size(); }, [&](const Patch &p) {
            sites_.add(p.line(int64_t(seed.seed)));
            if (p.fine < measurer_.smallest()) return;
            target_.add(p.fine);
            measurer_.add(seed.seed, p.at, p.fine);
        });
        while (next_seed(seed)) searcher.search(seed.seed);
        running_--;
    }

    void report() {
        reported_ = Clock::now();
        const double seconds = seconds_since(started_);
        const auto total = [&](uint64_t n) { return brief(double(n)) + " (" + brief(double(n) / seconds) + "/s)"; };
        printf("%.0f s: seeds %s, passed %s, cut %.4f, waiting %s, searched %s, %s %s, flood fills %s\n", seconds, total(gated_).c_str(),
               total(passed_).c_str(), pool_.cut(), brief(double(pool_.size() + unscored_.size())).c_str(), total(counters_.seeds).c_str(),
               kAreas, brief(double(counters_.areas)).c_str(), brief(double(counters_.flood_fills)).c_str());
        printf("  looking for %s and more", millions(target_.size()).c_str());
        if (target_.rising()) printf(", up to %s as finds come in", millions(target_.goal()).c_str());
        if (const size_t waiting = measurer_.waiting()) printf("; %zu found and not measured yet", waiting);
        printf("\n  largest: %s\n", measurer_.largest().c_str());
        fflush(stdout);
    }
};

}  // namespace

int main(int argc, char **argv) {
    const Options options = read_options(argc, argv);
    on_stop([](int number) {
        interrupted = 1;
        signal(number, SIG_DFL);                          // a second Ctrl+C ends the program at once
    });
    bool failed;
    {
        Search search(options);
        search.run();
        failed = search.failed();
    }                                                     // measures what is still waiting before it ends
    return failed || Table::failed();
}
