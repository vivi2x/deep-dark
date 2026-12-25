// The calibration must end the program with a message if hardly any world passes, and come back empty when it is stopped.
#include "calibration.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

#define CHECK(condition) \
    do { \
        if (!(condition)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #condition); exit(1); } \
    } while (0)

int main(int argc, char **argv) {
    const std::span<const float> part(&biome::kFirstPass, 1);
    if (argc > 1) {                                       // no time at all stands for limits that let nothing pass
        places::calibrations(part, 1, [] { return false; }, std::chrono::minutes(0));
        return 0;
    }
    const std::string output = "build/calibration.txt";
    CHECK(std::system(('"' + std::string(argv[0]) + "\" fail 2> " + output).c_str()) != 0);
    std::ifstream in(output);
    const std::string message(std::istreambuf_iterator<char>(in), {});
    CHECK(message.starts_with("found only 0 of the 4 worlds"));

    CHECK(places::calibrations(part, 1, [] { return true; }).empty());
    int asked = 0;                                        // stopped while it looks for worlds or takes its samples
    CHECK(places::calibrations(part, 1, [&] { return ++asked > 3; }).empty());
    printf("calibration: ok\n");
}
