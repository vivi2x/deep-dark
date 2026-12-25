#include "biome.hpp"
#include "measurer.hpp"
#include "system.hpp"
#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {

std::filesystem::path program_path() { return program_folder() / "mcmeasure"; }

// The size in blocks^2 that MC-Measure gives, 0 if it gives none.
uint64_t mc_measure(const Find &find) {
    const std::string text = output_of(program_path(), {std::to_string(int64_t(find.seed)), std::to_string(find.x),
                                                        std::to_string(find.z), std::to_string(biome::kHeight)});
    static const char kBefore[] = "Blocks^2 Size: ";
    const size_t at = text.find(kBefore);
    return at == std::string::npos ? 0 : strtoull(text.c_str() + at + strlen(kBefore), nullptr, 10);
}

// The largest size in a finds file, 0 without one.
uint64_t largest_in(const std::string &path) {
    uint64_t largest = 0;
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        if (std::count(line.begin(), line.end(), ',') != 3) continue;    // a full disk cut it off
        largest = std::max<uint64_t>(largest, strtoull(line.c_str() + line.rfind(',') + 1, nullptr, 10));
    }
    return largest;
}

}  // namespace

Confirmer::Confirmer(const std::string &out)
    : highest_(largest_in(out + ".finds.csv")), table_(out + ".confirmed.csv", "seed,x,z,blocks2,mc_measure"),
      thread_([this] { loop(); }) {}
Confirmer::~Confirmer() {
    {
        std::lock_guard lock(mutex_);
        finished_ = true;
        if (next_.size || busy_) {
            printf("waiting for MC-Measure to check the largest find; Ctrl+C ends at once\n");
            fflush(stdout);
        }
    }
    changed_.notify_one();
    thread_.join();
}

void Confirmer::add(const Find &find) {
    std::lock_guard lock(mutex_);
    if (find.size <= highest_) return;
    highest_ = find.size;
    next_ = find;
    changed_.notify_one();
}

void Confirmer::loop() {
    for (;;) {
        Find find;
        {
            std::unique_lock lock(mutex_);
            busy_ = false;
            changed_.wait(lock, [&] { return finished_ || next_.size; });
            if (!next_.size) return;
            find = std::exchange(next_, Find{});
            busy_ = true;
        }
        const uint64_t size = mc_measure(find);
        const std::string place = find.describe();
        if (size) {
            char line[128];
            snprintf(line, sizeof line, "%" PRId64 ",%d,%d,%" PRIu64 ",%" PRIu64, int64_t(find.seed), find.x, find.z,
                     find.size, size);
            table_.add(line);
        }
        if (!size)
            printf("NOT CONFIRMED: MC-Measure (%s) gave no size for %s\n", program_path().string().c_str(), place.c_str());
        else if (size == find.size)
            printf("confirmed by MC-Measure: %s, %" PRIu64 " blocks^2\n", place.c_str(), size);
        else
            printf("MC-MEASURE DISAGREES: %s, %" PRIu64 " blocks^2 here, %" PRIu64 " there\n", place.c_str(), find.size, size);
        fflush(stdout);
    }
}
