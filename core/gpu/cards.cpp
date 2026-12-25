#include "cards.hpp"
#include <algorithm>
#ifdef WITH_OPENCL
#include "opencl.hpp"
#endif

namespace gpu {

#if defined WITH_CUDA && defined WITH_OPENCL
const char *const kBuiltFor = "CUDA, OpenCL";
#elif defined WITH_CUDA
const char *const kBuiltFor = "CUDA";
#elif defined WITH_OPENCL
const char *const kBuiltFor = "OpenCL";
#else
const char *const kBuiltFor = "";
#endif

std::vector<Card> list_cards(const std::string &gpu, [[maybe_unused]] int device) {
    std::vector<Card> cards;
    [[maybe_unused]] const bool cuda = gpu == "auto" || gpu == "cuda", opencl = gpu == "auto" || gpu == "opencl";
#ifdef WITH_CUDA
    for (int i = 0, count = cuda ? count_cuda_cards() : 0; i < count; i++)
        if (device < 0 || device == i) cards.push_back({true, i, false});
#endif
#ifdef WITH_OPENCL
    if (opencl) {
        constexpr cl_uint kNvidia = 0x10DE;
        const std::vector<cl_device_id> devices = opencl::list_devices();
        std::vector<int> order;
        for (int i = 0; i < int(devices.size()); i++)
            if (device < 0 || device == i) order.push_back(i);
        const auto device_of = [&](int i) { return devices[size_t(i)]; };
        std::ranges::stable_sort(order, std::greater(), [&](int i) { return opencl::rank(device_of(i)); });
        // A processor's own graphics would only slow a real card's search threads down, and two drivers can list the same card.
        struct Used { cl_uint vendor; cl_platform_id platform; };
        std::vector<Used> used;
        if (!cards.empty()) used.push_back({kNvidia, nullptr});
        for (const int i : order) {
            const cl_device_id d = device_of(i);
            const Used self{opencl::device_info<cl_uint>(d, CL_DEVICE_VENDOR_ID), opencl::device_info<cl_platform_id>(d, CL_DEVICE_PLATFORM)};
            const bool spare = device >= 0 ? !cards.empty() : opencl::unsuitable(d) || opencl::device_info<cl_bool>(d, CL_DEVICE_HOST_UNIFIED_MEMORY) ||
                std::ranges::any_of(used, [&](const Used &u) { return u.vendor == self.vendor && u.platform != self.platform; });
            cards.push_back({false, i, spare});
            if (!spare) used.push_back(self);
        }
    }
#endif
    std::ranges::stable_partition(cards, [](const Card &c) { return !c.spare; });
    return cards;
}

}  // namespace gpu
