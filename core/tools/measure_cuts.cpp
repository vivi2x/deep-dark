// Finds kFirstPass and kMinShare for a biome.hpp of the place style: those that find the most large patches per hour. Looks
// through the same worlds with several widths of the first pass and several share cuts, and takes the time of every step.
//   measure_cuts [WORLDS=100] [PART=.8] [WIDEST=.001] [THREADS=all] [SECONDS=600] [ALONE=1]
// PART: the size to look for, as part of the goal size. WIDEST: the widest first pass; the others are .3, .1, .03 and .01 of it.
// ALONE=0: only the rates with a graphics card. Timing the processor's own scans takes minutes in biomes of thin patches.
// The share cuts lie around the kMinShare of biome.hpp. After SECONDS, or at a stop signal, the finished worlds are evaluated.
#include "gate.hpp"
#include "searcher.hpp"
#include "system.hpp"
#include <array>
#include <csignal>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace {

using places::Place;
constexpr double kCuts[] = {.85, .9, .95, 1, 1.05, 1.1, 1.15, 1.2};    // times kMinShare
constexpr int kWidths = 5, kRows = std::size(kCuts);
constexpr int kTimedRows[] = {0, 3, kRows - 1};           // cuts at which the scans are timed; the others lie in between
constexpr int kTimed = std::size(kTimedRows);
constexpr uint64_t kStart = 1ULL << 50;                   // of the seed walk: not the worlds of the calibration
using Table = double[kRows][kWidths];

double share_cut(int row) { return kCuts[row] * double(biome::kMinShare); }

double clock_seconds(clockid_t clock) {
    timespec t;
    clock_gettime(clock, &t);
    return double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
}
// Seconds that f() takes: of this thread, or on the wall.
template <class F> double time_of(F &&f, clockid_t clock = CLOCK_THREAD_CPUTIME_ID) {
    const double began = clock_seconds(clock);
    f();
    return clock_seconds(clock) - began;
}

volatile std::sig_atomic_t stop_signal = 0;
double end_time;                                          // on the monotonic clock
double time_left() { return stop_signal ? 0 : end_time - clock_seconds(CLOCK_MONOTONIC); }
bool over() { return time_left() <= 0; }

template <class F> void on_threads(int threads, F &&f) {
    std::vector<std::jthread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back(f);
}

// What one world, or the sum of several, has at one width.
struct Result {
    double tables = 0, scan[kTimed] = {}, card[kTimed] = {};    // seconds, if timed. tables: what a thread prepares for the card; scan: of a thread
    double fills[kRows] = {}, found[kRows] = {};          // seconds of a thread, and large patches

    void operator+=(const Result &o) {
        tables += o.tables;
        for (int k = 0; k < kTimed; k++) scan[k] += o.scan[k], card[k] += o.card[k];
        for (int r = 0; r < kRows; r++) fills[r] += o.fills[r], found[r] += o.found[r];
    }
};

struct Width {
    const places::Calibration *first_pass;
    std::unique_ptr<places::CardScan> card;
    Result sum;
};

// One per thread.
class Worker {
public:
    Worker(double large, bool alone, std::mutex &card_mutex)
        : large_(large), alone_(alone), card_mutex_(card_mutex), searcher_(nullptr, counters_,
              [this] { return over() ? std::numeric_limits<double>::infinity() : large_; },
              [this](const Patch &p) { found_ += p.fine >= large_; }) {}

    // timed: takes the times of the scans too.
    Result run(worldgen::World &world, const Width &width, bool timed) {
        Result out;
        if (width.card && timed) time_card(world, width, out);
        std::vector<Place> places;                        // with the lowest cut; a card finds the same
        if (width.card) {
            std::lock_guard lock(card_mutex_);
            scan_.use(width.card.get(), *width.first_pass);
            places = scan_.run(world, share_cut(0), over);
        }
        scan_.use(nullptr, *width.first_pass);
        const bool time_scans = timed && alone_;
        if (!width.card || time_scans) {
            const double seconds = time_of([&] { places = scan_.run(world, share_cut(0), over); });
            if (time_scans) out.scan[0] = seconds;        // the sum is divided by the timed worlds
        }
        if (time_scans) {
            const auto time_scan = [&](int k) { out.scan[k] = time_of([&] { scan_.run(world, share_cut(kTimedRows[k]), over); }); };
            time_scan(2);
            if (out.scan[2] < .9 * out.scan[0]) time_scan(1);
            else out.scan[1] = (out.scan[0] + out.scan[2]) / 2;    // the cut hardly matters: spare the time
        }
        fill(world, places, out);
        return out;
    }

private:
    const double large_;
    const bool alone_;                                    // takes the times of the processor's scans
    std::mutex &card_mutex_;                              // one card for all widths
    int found_ = 0;                                       // large patches in this world
    SearchCounters counters_;
    Searcher searcher_;
    places::PlaceScan scan_;

    void time_card(worldgen::World &world, const Width &width, Result &out) {
        std::optional<places::WorldOctaves> octaves;
        out.tables = time_of([&] { octaves.emplace(world); });
        std::lock_guard lock(card_mutex_);
        for (int k = 0; k < kTimed; k++) {
            std::vector<Place> found;
            places::ScanCounts counts;
            const int32_t cut = int32_t(share_cut(kTimedRows[k]) * (1 << places::kShareBits));
            out.card[k] = time_of([&] { width.card->run(*octaves, cut, over, found, counts); }, CLOCK_MONOTONIC);
        }
    }

    // From the best places down. Those above a cut come first, so one pass gives the finds and the time for every cut.
    void fill(worldgen::World &world, const std::vector<Place> &places, Result &out) {
        found_ = 0;
        searcher_.start_world();
        auto from = places.begin();
        double seconds = 0;
        for (int r = kRows - 1; r >= 0; r--) {
            const auto to = std::find_if(from, places.end(), [&](const Place &p) {
                return std::ldexp(p.share, -places::kShareBits) < share_cut(r);
            });
            seconds += time_of([&] { searcher_.search_places(world, {from, to}); });
            from = to;
            out.fills[r] = seconds, out.found[r] = found_;
        }
    }
};

double between(const double (&at)[kTimed], int row) {
    int k = 1;
    while (kTimedRows[k] < row) k++;
    const double from = kCuts[kTimedRows[k - 1]], to = kCuts[kTimedRows[k]];
    return at[k - 1] + (at[k] - at[k - 1]) * (kCuts[row] - from) / (to - from);
}

struct Best { int row = 0, width = 0; };

Best print_table(const char *title, const Table &value, const std::vector<float> &parts) {
    Best best;
    printf("\n%s\nkMinShare  kFirstPass", title);
    for (const float part : parts) printf("%8g", double(part));
    printf("\n");
    for (int r = 0; r < kRows; r++) {
        printf("%9.4f            ", share_cut(r));
        for (int w = 0; w < kWidths; w++) {
            printf("%8.0f", value[r][w]);
            if (value[r][w] > value[best.row][best.width]) best = {r, w};
        }
        printf("\n");
    }
    return best;
}

}  // namespace

int main(int argc, char **argv) {
    const size_t count = argc > 1 ? strtoul(argv[1], nullptr, 10) : 100;
    const double large = (argc > 2 ? atof(argv[2]) : .8) * biome::kGoalSize * 1e6;
    const float widest = argc > 3 ? float(atof(argv[3])) : .001f;
    const int threads = argc > 4 ? atoi(argv[4]) : usable_threads();
    const double seconds = argc > 5 ? atof(argv[5]) : 600;
    if (!count || large <= 0 || widest <= 0 || widest >= 1 || threads < 1 || seconds <= 0) {
        fprintf(stderr, "measure_cuts [WORLDS=100] [PART=.8] [WIDEST=.001] [THREADS=all] [SECONDS=600] [ALONE=1]\n");
        return 2;
    }
    const double start = clock_seconds(CLOCK_MONOTONIC);
    end_time = start + seconds;
    const auto on_signal = [](int) {
        stop_signal = 1;
        signal(SIGINT, SIG_DFL), signal(SIGTERM, SIG_DFL);    // the second one ends the program at once
    };
    signal(SIGINT, on_signal), signal(SIGTERM, on_signal);

    const auto no_world = [&] {
        fprintf(stderr, "No world was finished in %.0f s: give more SECONDS.\n", clock_seconds(CLOCK_MONOTONIC) - start);
        return 1;
    };

    std::vector<uint64_t> seeds;
    double gate_seconds = time_of([&] { seeds = gate::first_worlds(kStart, 2 * kStart, count, threads, over); }, CLOCK_PROCESS_CPUTIME_ID);
    gate_seconds /= double(std::max<size_t>(1, seeds.size()));    // it can find more than asked for
    seeds.resize(std::min(count, seeds.size()));
    printf("%s: %zu worlds; finding one takes a thread %.2g s\n", biome::kName, seeds.size(), gate_seconds);
    fflush(stdout);

    const std::vector<float> parts{.01f * widest, .03f * widest, .1f * widest, .3f * widest, widest};
    const std::vector<places::Calibration> first_passes = places::calibrations(parts, threads, over);
    if (first_passes.empty()) return no_world();
    std::array<Width, kWidths> widths;
    for (int w = 0; w < kWidths; w++) {
        widths[w] = {&first_passes[w], places::open_best_scan(first_passes[w]), {}};
        if (!widths[w].card != !widths[0].card) {
            fprintf(stderr, "the graphics card could not be opened again\n");
            return 1;
        }
    }
    const std::string card_name = widths[0].card ? widths[0].card->name() : "";
    const bool alone_too = card_name.empty() || argc <= 6 || atoi(argv[6]);

    // Every thread takes one world after the other through all widths, so that each finished world counts for all of them.
    std::atomic<size_t> next{0};
    std::mutex mutex, card_mutex;
    size_t done = 0, timed_worlds = 0;
    double last_line = start;
    on_threads(threads, [&] {
        Worker worker(large, alone_too, card_mutex);
        bool timed = true;                                // the first world of every thread
        double needed = 0;                                // seconds for the last world, once known
        for (size_t i; time_left() > needed && (i = next++) < seeds.size(); timed = false) {
            const double began = clock_seconds(CLOCK_MONOTONIC);
            worldgen::World world(seeds[i]);
            std::array<Result, kWidths> own;
            for (int w = 0; w < kWidths && !over(); w++) own[w] = worker.run(world, widths[w], timed);
            // The tables are the same for all. Only at the first width are all threads as busy as in a search; later some wait for the card.
            for (Result &r : own) r.tables = own[0].tables;
            if (over()) return;
            const double now = clock_seconds(CLOCK_MONOTONIC);
            needed = timed ? 0 : now - began;         // the first world takes longer than the next one will
            std::lock_guard lock(mutex);
            for (int w = 0; w < kWidths; w++) widths[w].sum += own[w];
            done++, timed_worlds += timed;
            if (now < last_line + 30) continue;
            last_line = now;
            fprintf(stderr, "%zu worlds after %.0f s\n", done, now - start);
        }
    });
    if (!done) return no_world();
    printf("%zu worlds in %.0f s\n", done, clock_seconds(CLOCK_MONOTONIC) - start);

    Table found = {}, alone = {}, helped = {};
    for (int w = 0; w < kWidths; w++) {
        Result &sum = widths[w].sum;
        sum.tables /= double(timed_worlds);
        for (int k = 0; k < kTimed; k++) sum.scan[k] /= double(timed_worlds), sum.card[k] /= double(timed_worlds);
        for (int r = 0; r < kRows; r++) {
            sum.fills[r] /= double(done);
            found[r][w] = sum.found[r];
            const double per_world = found[r][w] / double(done) * 3600, other = gate_seconds + sum.fills[r];
            alone[r][w] = per_world * threads / (between(sum.scan, r) + other);
            const double on_card = between(sum.card, r);  // one world at a time
            if (widths[w].card) helped[r][w] = per_world * std::min(threads / (sum.tables + on_card + other), 1 / on_card);
        }
        printf("first pass %g: a thread takes %.2f to %.2f s for the fills of a world", double(parts[w]), sum.fills[kRows - 1],
               sum.fills[0]);
        if (alone_too) printf(" and %.2f to %.2f s for its scan", sum.scan[kTimed - 1], sum.scan[0]);
        if (widths[w].card) printf("; with the card %.2f s for the tables, and the card %.3f to %.3f s",
                                   sum.tables, sum.card[kTimed - 1], sum.card[0]);
        printf("\n");
    }

    char title[200];
    snprintf(title, sizeof title, "Patches of %.1f million blocks^2 and more in these worlds", large / 1e6);
    const Best most = print_table(title, found, parts);
    if (found[most.row][most.width] == 0) {
        printf("\nNone: take more worlds and SECONDS, or a smaller PART.\n");
        return 1;
    }
    snprintf(title, sizeof title, "Per hour, %d threads alone", threads);
    const Best best_alone = alone_too ? print_table(title, alone, parts) : Best{};
    Best best = best_alone;
    if (!card_name.empty()) {
        snprintf(title, sizeof title, "Per hour, %d threads and %s", threads, card_name.c_str());
        const Best best_helped = print_table(title, helped, parts);
        if (!alone_too) {
            best = best_helped;
        } else {
            // One pair for both: the one whose worse table comes closest to that table's best.
            const auto kept_alone = [&](int r, int w) { return alone[r][w] / alone[best_alone.row][best_alone.width]; };
            const auto kept_helped = [&](int r, int w) { return helped[r][w] / helped[best_helped.row][best_helped.width]; };
            const auto worse = [&](int r, int w) { return std::min(kept_alone(r, w), kept_helped(r, w)); };
            for (int r = 0; r < kRows; r++)
                for (int w = 0; w < kWidths; w++)
                    if (worse(r, w) > worse(best.row, best.width)) best = {r, w};
            const auto print_best = [&](const char *who, Best b) {
                printf("best %s: kFirstPass %g, kMinShare %.4f\n", who, double(parts[b.width]), share_cut(b.row));
            };
            printf("\n");
            print_best("alone", best_alone), print_best("with the card", best_helped);
            printf("The pair below has %.0f%% of the best rate alone and %.0f%% of the best with the card.\n",
                   100 * kept_alone(best.row, best.width), 100 * kept_helped(best.row, best.width));
        }
    }
    printf("\nkFirstPass = %gf, kMinShare = %.4ff (from %.0f patches)\n",
           double(parts[best.width]), share_cut(best.row), found[best.row][best.width]);
    if (const double patches = found[best.row][best.width]; patches < 30)
        printf("Fewer than 30 patches say little: take %.0f worlds, about %.0f minutes, or a smaller PART.\n",
               std::ceil(30 / patches * double(done)), std::ceil(30 / patches * (clock_seconds(CLOCK_MONOTONIC) - start) / 60));
    if (best.row == 0 || best.row == kRows - 1) printf("The cut is at the edge of the table: put it into biome.hpp and repeat.\n");
    if (best.width == 0 || best.width == kWidths - 1)
        printf("The first pass is at the edge of the table: repeat with WIDEST = %g.\n", double(widest) * (best.width ? 10 : .1));
}
