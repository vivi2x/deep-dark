#pragma once
// Set of squares of the world, each named by any point in it. It can be emptied without touching its memory.
#include "flood.hpp"
#include <bit>
#include <vector>

class PointSet {
public:
    // square: quarts along an edge, a power of two. It is coarser than the points put in.
    explicit PointSet(unsigned square) : shift_(std::countr_zero(square)) {}

    void clear() { generation_++, size_ = 0; }
    bool contains(Point p) const { return slots_[find(key(p))].generation == generation_; }
    void insert(Point p) {
        Slot &slot = slots_[find(key(p))];
        if (slot.generation == generation_) return;
        slot = {key(p), generation_};
        if (++size_ * 2 <= slots_.size()) return;
        std::vector<Slot> old(slots_.size() * 2);
        old.swap(slots_);
        for (const Slot &s : old)
            if (s.generation == generation_) slots_[find(s.key)] = s;
    }

private:
    struct Slot { uint64_t key = 0; uint32_t generation = 0; };
    const int shift_;
    std::vector<Slot> slots_ = std::vector<Slot>(1 << 14);
    uint32_t generation_ = 1;
    size_t size_ = 0;

    uint64_t key(Point p) const { return uint64_t(uint32_t(p.x >> shift_)) << 32 | uint32_t(p.z >> shift_); }
    size_t find(uint64_t key) const {
        const size_t mask = slots_.size() - 1;
        size_t i = ((key * worldgen::kGolden) >> 40) & mask;
        while (slots_[i].generation == generation_ && slots_[i].key != key) i = (i + 1) & mask;
        return i;
    }
};
