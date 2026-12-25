// The seed pool's order, cut and limits, handing seeds to another pool over a local connection, the rising size, and what the
// measurer writes down.
//   test_pool SEED X Z SIZE     a known place in blocks, and its size in blocks^2
#include "measurer.hpp"
#include "network.hpp"
#include "options.hpp"
#include "target.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

#define CHECK(condition) \
    do { \
        if (!(condition)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); exit(1); } \
    } while (0)

// lowest and highest: amplitudes above the lowest cut
constexpr float above(float amplitude) { return gate::kLowestCut + amplitude; }
static std::vector<gate::Seed> make_seeds(size_t n, float lowest, float highest) {
    std::vector<gate::Seed> seeds(n);
    for (size_t i = 0; i < n; i++) seeds[i] = {i * 7919 % n, above(lowest + (highest - lowest) * float(i * 7919 % n) / float(n))};
    return seeds;
}

static void best_first() {
    SeedPool pool(false, Options{}.amp);
    CHECK(pool.next_cut() == gate::kLowestCut);           // also where a biome's world scores are negative
    pool.push(make_seeds(SeedPool::kCapacity + 1000, .30f, .40f));
    CHECK(pool.size() == SeedPool::kCapacity);
    const float cut = pool.next_cut();                    // the kReserve-th best of kCapacity + 1000 evenly spread seeds
    CHECK(cut > above(.3505f) && cut < above(.3525f));
    gate::Seed first, next;
    CHECK(pool.pop(first, true) && first.amplitude > above(.3999f));
    for (int i = 0; i < 100; i++, first = next) CHECK(pool.pop(next, true) && next.amplitude <= first.amplitude);

    const size_t size = pool.size();
    CHECK(pool.take_surplus(50, above(.39f), SeedPool::kReserve).size() == 50 && pool.size() == size - 50);
    CHECK(pool.take_surplus(50, above(.41f), SeedPool::kReserve).empty());
    CHECK(pool.take_surplus(SeedPool::kCapacity, gate::kLowestCut, SeedPool::kReserve).size() == size - 50 - SeedPool::kReserve);
    CHECK(pool.take_surplus(50, gate::kLowestCut, SeedPool::kReserve).empty());

    while (pool.size() > 10) pool.pop(next, true);
    CHECK(pool.next_cut() < cut);                         // sinks while seeds are short ...
    for (int i = 0; i < 1000; i++) pool.next_cut();
    CHECK(pool.cut() == gate::kLowestCut);                // ... down to the lowest cut
    pool.finish();
    int left = 0;
    while (pool.pop(next, true)) left++;
    CHECK(left == 10);
}

static void fixed_cut() {
    SeedPool pool(true, above(.32f));
    const std::vector<gate::Seed> seeds = make_seeds(SeedPool::kCapacity + 5000, .32f, .40f);
    std::thread gate([&] {
        pool.push(seeds);                                 // blocks until the searcher has made room
        pool.finish();
    });
    gate::Seed seed;
    size_t n = 0;
    for (; pool.pop(seed, true); n++) CHECK(seed.seed == seeds[n].seed);
    CHECK(n == seeds.size() && pool.next_cut() == above(.32f));
    gate.join();

    SeedPool full(true, above(.32f));
    full.push(make_seeds(SeedPool::kCapacity, .32f, .40f));
    full.push(make_seeds(100, .32f, .40f), false);        // a searcher's own seeds: neither blocked nor dropped
    CHECK(full.size() == SeedPool::kCapacity + 100);
}

static void network() {
    constexpr size_t kSeeds = 5000, kKeep = 1000;
    SeedPool here(false), there(false);
    here.push(make_seeds(kSeeds, .29f, .39f));            // a tenth lies below the other side's cut
    std::atomic<bool> stop{false};
    const std::string address = "127.0.0.1:" + std::to_string(20000 + std::random_device()() % 20000);
    const int socket = listen_on(address);
    std::thread server([&] { serve_seeds(socket, here, kKeep, stop); });
    std::thread client([&] { pull_seeds(address, there, stop); });
    for (int i = 0; i < 50 && here.size() > kKeep; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    stop = true;
    server.join();
    client.join();
    CHECK(here.size() == kKeep && there.size() == kSeeds - kKeep);
    gate::Seed seed;
    float lowest = above(1);
    for (there.finish(); there.pop(seed, true);) lowest = std::min(lowest, seed.amplitude);
    CHECK(lowest >= gate::kLowestCut);
    CHECK(here.pop(seed, true) && seed.amplitude < lowest);   // the best ones went over
}

static void rising_size() {
    using std::chrono::seconds;
    const Target::Clock::time_point start{};
    Target target(60, 100, start);
    CHECK(target.size(start) == 60 && target.size(start + seconds(100000)) == 60);
    target.add(50, start + seconds(5));                   // smaller than the size: no rise
    CHECK(target.size(start + seconds(5)) == 60);
    target.add(62, start + seconds(10));                  // a quick find raises the size, but what is worth measuring stays
    const double risen = target.size(start + seconds(10));
    CHECK(risen > 70 && risen < 100 && target.worth_measuring() == 60);
    CHECK(target.size(start + seconds(600)) < risen);     // it sinks while nothing is found ...
    CHECK(target.size(start + seconds(100000)) == 60);
    target.add(80, start + seconds(100000));              // a slow find does not raise it
    CHECK(target.size(start + seconds(100000)) == 60);
    target.add(81, start + seconds(200000));
    CHECK(target.worth_measuring() == 62 && target.size(start + seconds(900000)) == 62);    // ... down to the third largest
    for (int i = 0; i < 9; i++) target.add(101 + i, start + seconds(900000 + i));
    CHECK(!Target(100, 100).rising() && target.size(start + seconds(9000000)) == 100);

    Target fixed(80, 80, start);
    fixed.add(95, start + seconds(1));
    CHECK(fixed.size(start + seconds(1)) == 80 && fixed.worth_measuring() == 80);
}

static void files_and_measurements(uint64_t seed, Point place, uint64_t size) {
    const std::filesystem::path folder = std::filesystem::temp_directory_path() / ("test_pool_" + std::to_string(std::random_device()()));
    CHECK(std::filesystem::create_directory(folder));
    const std::string list = (folder / "finds.csv").string(), out = (folder / "out").string();
    std::ofstream(list) << "seed,x,z,blocks2\n1,0,90\n2,0,91\n3,0,92\n4,0,0,70\n5,0,0,71\n6,0,0,72\n";    // three lines cut off after z
    Target target(60, 100);
    target.load(list);
    CHECK(target.worth_measuring() == 70);

    Point outside = place;                                // the first cell east of the place without the biome
    worldgen::World world(seed);
    while (world.counts(outside.x, outside.z)) outside.x++;
    CHECK(measure(seed, outside) == 0);
    {
        Measurer measurer(out, target, 1);
        measurer.add(seed, outside, 2.0 * double(size));    // first, as its estimate is larger; it gives no find
        measurer.add(seed, place, double(size));
    }                                                     // finishes the queue
    std::string header, line, more;
    std::ifstream in(out + ".finds.csv");
    CHECK(std::getline(in, header) && std::getline(in, line) && !std::getline(in, more));
    CHECK(line.ends_with("," + std::to_string(size)));
    in.close();                                           // Windows removes no open file
    if (std::filesystem::exists("bin/mcmeasure") || std::filesystem::exists("bin/mcmeasure.exe")) {    // both programs agree on the known place
        std::ifstream confirmed(out + ".confirmed.csv");
        CHECK(std::getline(confirmed, header) && std::getline(confirmed, line) && !std::getline(confirmed, more));
        CHECK(line.ends_with("," + std::to_string(size) + "," + std::to_string(size)));
    } else {
        puts("no bin/mcmeasure: not compared with MC-Measure");
    }
    std::filesystem::remove_all(folder);
}

int main(int argc, char **argv) {
    CHECK(argc == 5);
    best_first();
    fixed_cut();
    network();
    rising_size();
    files_and_measurements(uint64_t(std::stoll(argv[1])), {std::stoi(argv[2]) >> 2, std::stoi(argv[3]) >> 2}, std::stoull(argv[4]));
    printf("seed pool, network, rising size and measurer: all checks passed\n");
}
