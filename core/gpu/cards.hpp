#pragma once
// Which graphics cards a search uses.
#include <string>
#include <vector>

namespace gpu {

struct Card {
    bool cuda;                                            // else OpenCL
    int number;                                           // for open_cuda_*() or open_opencl_*()
    bool spare;                                           // only for a search that could open none of the cards before it
};
// Best first. gpu and device as in Options.
std::vector<Card> list_cards(const std::string &gpu, int device);
int count_cuda_cards();                                   // says on stderr if CUDA is there but does not work

// "CUDA, OpenCL", or empty if this build has no part for graphics cards.
extern const char *const kBuiltFor;

}  // namespace gpu
