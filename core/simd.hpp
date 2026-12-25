#pragma once
// Eight points at a time with the compiler's vector types: one source for processors with and without AVX2.
#include <cstdint>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace simd {

constexpr int kLanes = 8;
using Floats = float __attribute__((vector_size(32)));
using Ints = int32_t __attribute__((vector_size(32)));
using Doubles = double __attribute__((vector_size(64)));

// table[index] of each lane. Up to 3 bytes behind the entry are read too.
inline Ints gather(const uint8_t *table, Ints index) {
#ifdef __AVX2__
    return Ints(_mm256_i32gather_epi32(reinterpret_cast<const int *>(table), __m256i(index), 1)) & 255;
#else
    Ints out;
    for (int i = 0; i < kLanes; i++) out[i] = table[index[i]];
    return out;
#endif
}
inline Floats gather(const float *table, Ints index) {
#ifdef __AVX2__
    return Floats(_mm256_i32gather_ps(table, __m256i(index), sizeof(float)));
#else
    Floats out;
    for (int i = 0; i < kLanes; i++) out[i] = table[index[i]];
    return out;
#endif
}
inline Ints gather(const uint32_t *table, Ints index) {
#ifdef __AVX2__
    return Ints(_mm256_i32gather_epi32(reinterpret_cast<const int *>(table), __m256i(index), sizeof(uint32_t)));
#else
    Ints out;
    for (int i = 0; i < kLanes; i++) out[i] = int32_t(table[index[i]]);
    return out;
#endif
}
// table[index] in the lowest byte of each lane, the entry behind it in the next one. The bytes above are undefined.
inline Ints gather_run(const uint8_t *table, Ints index) {
#ifdef __AVX2__
    return Ints(_mm256_i32gather_epi32(reinterpret_cast<const int *>(table), __m256i(index), 1));
#else
    Ints out;
    for (int i = 0; i < kLanes; i++) out[i] = table[index[i]] | table[index[i] + 1] << 8;
    return out;
#endif
}
// table[index] for a table of 16 floats.
inline Floats pick(const float *table, Ints index) {
    Floats low, high;
    __builtin_memcpy(&low, table, sizeof low);
    __builtin_memcpy(&high, table + kLanes, sizeof high);
    return __builtin_shuffle(low, high, index);
}
inline Floats pick(const Floats &table, Ints index) { return __builtin_shuffle(table, index); }
// Bit i is set where the comparison `lanes` holds (all bits of the lane are set).
inline int mask_of(Ints lanes) {
#ifdef __AVX2__
    return _mm256_movemask_ps(__m256(lanes));
#else
    int bits = 0;
    for (int i = 0; i < kLanes; i++) bits |= (lanes[i] & 1) << i;
    return bits;
#endif
}
// All bits of lane i are set where bit i of `bits` is.
inline Ints lanes_of(int bits) {
    constexpr Ints kBit = {1, 2, 4, 8, 16, 32, 64, 128};
    return ((Ints{} + bits) & kBit) != 0;
}
inline Floats all(float value) { return Floats{} + value; }
// a where all bits of the lane are set, else b. Templates need it: nvcc 13 cannot compile ?: on a vector type that depends on one.
inline Floats choose(const Ints &lanes, const Floats &a, const Floats &b) { return lanes ? a : b; }

// The same names for one value and for eight, so that a formula can be written once.
inline float larger(float a, float b) { return a > b ? a : b; }
inline float smaller(float a, float b) { return a < b ? a : b; }
inline float magnitude(float v) { return __builtin_fabsf(v); }
inline float root(float v) { return __builtin_sqrtf(v); }
inline Floats larger(const Floats &a, const Floats &b) { return a > b ? a : b; }
inline Floats smaller(const Floats &a, const Floats &b) { return a < b ? a : b; }
inline Floats magnitude(const Floats &v) { return Floats(Ints(v) & 0x7fffffff); }
inline Floats root(const Floats &v) {
#ifdef __AVX2__
    return Floats(_mm256_sqrt_ps(__m256(v)));
#else
    Floats out;
    for (int i = 0; i < kLanes; i++) out[i] = root(v[i]);
    return out;
#endif
}

// Tables of 16 scores for 32 small numbers at a time.
constexpr int kBytes = 32;
using Shorts = int16_t __attribute__((vector_size(32)));
using Bytes = int8_t __attribute__((vector_size(32)));

template <class T> T load(const void *from) {
    T out;
    __builtin_memcpy(&out, from, sizeof out);
    return out;
}
inline Ints widen(const int16_t *from) {
    using Eight = int16_t __attribute__((vector_size(16)));
    return __builtin_convertvector(load<Eight>(from), Ints);
}
// low and high one after the other; values beyond a byte become its smallest or largest number.
inline Bytes narrow(Shorts low, Shorts high) {
#ifdef __AVX2__
    return Bytes(_mm256_permute4x64_epi64(_mm256_packs_epi16(__m256i(low), __m256i(high)), 0b11011000));
#else
    Bytes out;
    for (int i = 0; i < kBytes; i++) {
        const int16_t v = i < kBytes / 2 ? low[i] : high[i - kBytes / 2];
        out[i] = int8_t(v < -128 ? -128 : v > 127 ? 127 : v);
    }
    return out;
#endif
}
// table[index], index 0 to 15.
inline Bytes pick(const int8_t (&table)[16], Bytes index) {
#ifdef __AVX2__
    return Bytes(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(load<__m128i>(table)), __m256i(index)));
#else
    Bytes out;
    for (int i = 0; i < kBytes; i++) out[i] = table[index[i]];
    return out;
#endif
}
// The sum, but not beyond the smallest and largest number of the type.
inline Bytes add_limited(Bytes a, Bytes b) {
#ifdef __AVX2__
    return Bytes(_mm256_adds_epi8(__m256i(a), __m256i(b)));
#else
    Bytes out;
    for (int i = 0; i < kBytes; i++) {
        const int sum = a[i] + b[i];
        out[i] = int8_t(sum < -128 ? -128 : sum > 127 ? 127 : sum);
    }
    return out;
#endif
}
inline Shorts add_limited(Shorts a, Shorts b) {
#ifdef __AVX2__
    return Shorts(_mm256_adds_epi16(__m256i(a), __m256i(b)));
#else
    Shorts out;
    for (int i = 0; i < kBytes / 2; i++) {
        const int sum = a[i] + b[i];
        out[i] = int16_t(sum < -32768 ? -32768 : sum > 32767 ? 32767 : sum);
    }
    return out;
#endif
}
// Bit i is set where the comparison `lanes` holds.
inline uint32_t mask_of(Bytes lanes) {
#ifdef __AVX2__
    return uint32_t(_mm256_movemask_epi8(__m256i(lanes)));
#else
    uint32_t bits = 0;
    for (int i = 0; i < kBytes; i++) bits |= uint32_t(lanes[i] & 1) << i;
    return bits;
#endif
}

}  // namespace simd
