#include "measurer.hpp"
#include "biome.hpp"
#include "fast_cells.hpp"
#include "tile_flood.hpp"
#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <tuple>

Table::Table(const std::string &path, const char *header) : path_(path), file_(fopen(path.c_str(), "a+b")) {
    if (!file_) {
        fprintf(stderr, "%s: %s\n", path.c_str(), strerror(errno));
        exit(2);
    }
    const bool empty = fseek(file_, -1, SEEK_END) != 0;
    const int last = empty ? 0 : fgetc(file_);
    fseek(file_, 0, SEEK_END);                            // between reading and writing
    if (empty) add(header);
    else if (last != '\n') add("");                       // a full disk cut the last line off
}
void Table::add(const std::string &line) {
    const std::string text = line + '\n';
    if (fwrite(text.data(), 1, text.size(), file_) == text.size() && fflush(file_) == 0) return;
    if (!failed_.exchange(true))
        fprintf(stderr, "%s: %s; the search ends. Lines that are missing in the files:\n", path_.c_str(), strerror(errno));
    fputs(text.c_str(), stderr);
}

uint64_t measure(uint64_t seed, Point at) {
    worldgen::World world(seed);
    if (!world.counts(at.x, at.z)) {
        fprintf(stderr, "no %s at seed %" PRId64 ", %d %d\n", biome::kName, int64_t(seed), at.x * 4 + 2, at.z * 4 + 2);
        return 0;
    }
    const MeasureCells cells(world);
    // Tiles are made as the fill reaches them, so a radius that no patch can leave costs nothing.
    TileFlood flood(1);
    return flood.run(cells, at.x, at.z, 2 * worldgen::kBorder, Flood::Four).count * 16;
}

Measurer::Measurer(const std::string &out, const Target &target, double tolerance)
    : target_(target), tolerance_(tolerance), confirmer_(out), finds_(out + ".finds.csv", "seed,x,z,blocks2"),
      thread_([this] { loop(); }) {}
Measurer::~Measurer() {
    {
        std::lock_guard lock(mutex_);
        finished_ = true;
        drop_small();
        if (const size_t left = queue_.size() + (measuring_ > 0)) {
            printf("finishing %zu measurements; Ctrl+C ends at once\n", left);
            fflush(stdout);
        }
    }
    changed_.notify_one();
    thread_.join();
    if (largest_.size) printf("largest: %s\n", largest_.describe().c_str());
}

void Measurer::add(uint64_t seed, Point at, double estimate) {
    std::lock_guard lock(mutex_);
    queue_.emplace(estimate, Job{seed, at});
    changed_.notify_one();
}

std::string Measurer::largest() {
    std::lock_guard lock(mutex_);
    double estimate = measuring_;
    Job job = current_;
    if (!queue_.empty() && std::prev(queue_.end())->first > estimate) std::tie(estimate, job) = *std::prev(queue_.end());
    if (estimate > double(largest_.size)) return find_at(job, uint64_t(estimate)).describe() + " (estimate, not measured yet)";
    return largest_.size ? largest_.describe() : "none yet";
}

size_t Measurer::waiting() {
    std::lock_guard lock(mutex_);
    drop_small();
    return queue_.size() + (measuring_ > 0);
}

std::string Find::describe() const {
    char text[96];
    snprintf(text, sizeof text, "seed %" PRId64 " at %d %d, %.2f km^2", int64_t(seed), x, z, double(size) / 1e6);
    return text;
}

void Measurer::loop() {
    for (;;) {
        {
            std::unique_lock lock(mutex_);
            measuring_ = 0;
            changed_.wait(lock, [&] { return drop_small(), finished_ || !queue_.empty(); });
            if (queue_.empty()) return;
            const auto best = std::prev(queue_.end());
            std::tie(measuring_, current_) = *best;
            queue_.erase(best);
        }
        Find find = find_at(current_, 0);
        find.size = measure(find.seed, current_.at);
        if (double(find.size) < target_.start()) continue;
        char line[96];
        snprintf(line, sizeof line, "%" PRId64 ",%d,%d,%" PRIu64, int64_t(find.seed), find.x, find.z, find.size);
        finds_.add(line);
        printf("found: %s\n", find.describe().c_str());
        fflush(stdout);
        confirmer_.add(find);
        std::lock_guard lock(mutex_);
        if (find.size > largest_.size) largest_ = find;
    }
}
